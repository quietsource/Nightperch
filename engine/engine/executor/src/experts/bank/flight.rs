//! Single-owner generation/slot flight contract and executable wave mode
//! for unified 3-tier streamed decode (`DecodeFront -> DMA -> DecodeBack`).
//!
//! This module is the sole authority for:
//! 1. **Producer/consumer source-table port semantics** ([`UnifiedDecodeFlight`]):
//!    - `front_sources`: device-VRAM mirror (`front_sources_dev`) on discrete
//!      backends so `routed_route_streamed`, `DecodeHits` (`late == 2`), and
//!      `routed_down_project` run strictly in GPU L2/VRAM.
//!    - `front_sources_host`: host-mapped pinned snapshot written by
//!      `routed_stage_host` ONLY when waking `DecodeReactor` for DMA/file work
//!      (`READY_FLAG_FILE_PENDING | READY_FLAG_CE_DMA`), ordered before
//!      `__threadfence_system()` + `st.release.sys` of `READY_RING_READY_GEN`.
//!    - `back_sources`: Wave 1 (`DecodeBack_Host` / unmasked `back_sources_dev`).
//!    - `file_sources`: Wave 2 (`DecodeBack_File` when `FlightMode::SplitWave`,
//!      reusing Wave 1 VRAM slots after `host_done`) or misses-only VRAM sources
//!      (`late == 3` when `FlightMode::SingleWave`, eliminating `late == 4`).
//!    - `ready_slot`: per-slot host-mapped descriptor header published by
//!      `routed_stage_host` and consumed by `DecodeReactor`.
//! 2. **Executable per-flight wave mode & hardware gates** ([`FlightMode`],
//!    [`FlightGates`]): directly drives `ready_slot` gate binding, zero-DMA
//!    signaling, Wave 1 `host_done` reclamation, and final-gate observation —
//!    propagating every timeline error rather than swallowing it.
//! 3. **Monotonic generation & ring-slot ownership** ([`FlightSlotRing`]):
//!    enforces wrap-safe completion retirement (`unwrap_completed_gen`),
//!    slot reuse strictly gated on `Ok(true)` from `completed_gen.reached`,
//!    and atomic cancellation of failed partial issues without clobbering
//!    live slots.

use seismic::{Device, Tensor, Timeline};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Bound per-flight tensors and timeline handles for one unified streamed
/// decode block (`RunStage::Whole` on `Placer::Tier` backends with async tier DMA).
pub(crate) struct UnifiedDecodeFlight {
    pub front_sources: Tensor,
    pub front_sources_host: Tensor,
    pub back_sources: Tensor,
    pub file_sources: Tensor,
    pub ready_slot: Tensor,
    /// Boundary-parked (`!parks_in_kernels`, Vulkan) `DecodeFront` completion
    /// timeline signalled immediately before `land_gate`: proves `DecodeFront`
    /// and its trailing `SHADER_WRITE -> HOST_READ` barrier have completed
    /// before `DecodeReactor` reads `ready_slot`, `front_sources_host`, or
    /// exposes `file` to `Look::look`. `None` on in-kernel-parked backends (CUDA).
    pub front_done: Option<Timeline<seismic::timeline::Reached>>,
    pub land_gate: Timeline<seismic::timeline::Gate>,
    pub host_done: Timeline<seismic::timeline::Reached>,
    pub file_gate: Timeline<seismic::timeline::Gate>,
    pub completed_gen: Timeline<seismic::timeline::Reached>,
    pub gen: u64,
}

/// Executable wave structure of one unified streamed decode flight.
/// Directly drives descriptor binding, zero-DMA gate signaling, Wave 1
/// `host_done` reclamation, and final-gate completion tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlightMode {
    /// Single-wave `DecodeBack` (`late == 3` reading misses-only `file_sources_dev`):
    /// `land_gate` -> `DecodeBack` -> `completed_gen`.
    SingleWave,
    /// Bounded two-wave split-hits:
    /// `land_gate` -> `DecodeBack_Host` -> `host_done` -> Wave 2 reclaiming
    /// Wave 1 VRAM slots -> `file_gate` -> `DecodeBack_File` -> `completed_gen`.
    SplitWave,
}

impl FlightMode {
    pub(crate) const fn from_mask_hits_back(mask_hits_back: bool) -> Self {
        if mask_hits_back {
            Self::SplitWave
        } else {
            Self::SingleWave
        }
    }

    pub(crate) const fn mask_hits_word(self) -> i32 {
        match self {
            Self::SingleWave => 0,
            Self::SplitWave => 1,
        }
    }

    /// Device address of `file_gate` written into `READY_RING_FILE_GATE_ADDR`
    /// (`0` for single-wave flights or backends without device-addressable gates).
    pub(crate) const fn file_gate_dev_addr(self, gates: &FlightGates) -> u64 {
        match self {
            Self::SingleWave => 0,
            Self::SplitWave => gates.file_gate_dev_addr,
        }
    }

    /// The final GPU-side gate whose opening releases the last `DecodeBack`
    /// pass of this flight.
    pub(crate) fn final_gate<'a>(
        self,
        gates: &'a FlightGates,
    ) -> &'a Timeline<seismic::timeline::Gate> {
        match self {
            Self::SingleWave => &gates.land_gate,
            Self::SplitWave => &gates.file_gate,
        }
    }

    /// Whether host wait latency finishes when Wave 1 (`land_gate`) opens.
    pub(crate) const fn completes_host_wait_on_wave1(self) -> bool {
        matches!(self, Self::SingleWave)
    }

    /// Signal the gate(s) required on the successful zero-DMA fast path
    /// (Vulkan `flags == 0` / `CPU_SITED`-only), propagating any timeline error.
    pub(crate) fn signal_zero_dma(self, gates: &FlightGates, gen: u64) -> Result<(), String> {
        signal_zero_dma_with(
            self,
            gen,
            |g| {
                gates
                    .land_gate
                    .signal(g)
                    .map_err(|err| format!("land_gate signal failed for gen {g}: {err}"))
            },
            |g| {
                gates
                    .file_gate
                    .signal(g)
                    .map_err(|err| format!("file_gate signal failed for gen {g}: {err}"))
            },
        )
    }

    /// Wait until Wave 1 (`DecodeBack_Host`) has signaled `host_done >= gen`,
    /// proving every Wave 1 VRAM slot has zero remaining GPU readers and is
    /// safe to reclaim and reuse for Wave 2 (`file_sources`).
    pub(crate) fn wait_wave1_release(
        self,
        gates: &FlightGates,
        gen: u64,
        spin_budget: Duration,
        is_ended: impl Fn() -> bool,
    ) -> Result<(), String> {
        match self {
            Self::SplitWave => gates.wait_host_done(gen, spin_budget, is_ended),
            Self::SingleWave => {
                Err(format!("invariant violated: wait_wave1_release called on SingleWave gen {gen}"))
            }
        }
    }
}

/// Signal the gate(s) for `mode` on the successful zero-DMA path, propagating
/// errors from either gate rather than discarding them.
pub(crate) fn signal_zero_dma_with(
    mode: FlightMode,
    gen: u64,
    signal_land: impl FnOnce(u64) -> Result<(), String>,
    signal_file: impl FnOnce(u64) -> Result<(), String>,
) -> Result<(), String> {
    signal_land(gen)?;
    if mode == FlightMode::SplitWave {
        signal_file(gen)?;
    }
    Ok(())
}

/// Hardware timeline handles owned by one unified streamed decode bank.
#[derive(Clone)]
pub(crate) struct FlightGates {
    /// Boundary-parked (`!parks_in_kernels`, Vulkan) `DecodeFront` completion
    /// timeline signalled on `DecodeFront`'s existing submission right before
    /// `land_gate`. `None` on in-kernel-parked backends (CUDA), where
    /// `__threadfence_system()` + `st.release.sys` orders host visibility.
    pub front_done: Option<Timeline<seismic::timeline::Reached>>,
    pub land_gate: Timeline<seismic::timeline::Gate>,
    pub land_gate_dev_addr: u64,
    pub host_done: Timeline<seismic::timeline::Reached>,
    pub file_gate: Timeline<seismic::timeline::Gate>,
    pub file_gate_dev_addr: u64,
    pub completed_gen: Timeline<seismic::timeline::Reached>,
}

impl FlightGates {
    /// Allocate the hardware timelines for `device`. Backends that expose
    /// device-addressable 32-bit gate words (CUDA) enable GPU self-gating;
    /// boundary-parked backends (`!parks_in_kernels`, Vulkan) additionally
    /// allocate `front_done` so `DecodeReactor` waits for `DecodeFront`'s
    /// submission and trailing host-read barrier before reading `ready_slot`
    /// or `front_sources_host`.
    pub(crate) fn new(device: &Device) -> Result<Self, String> {
        let front_done = (!device.backend().parks_in_kernels())
            .then(|| {
                Timeline::<seismic::timeline::Reached>::new(device)
                    .map_err(|err| format!("failed to create decode front_done timeline: {err}"))
            })
            .transpose()?;
        let land_gate = Timeline::<seismic::timeline::Gate>::new(device)
            .map_err(|err| format!("failed to create decode land gate timeline: {err}"))?;
        let land_gate_dev_addr = land_gate.device_address().unwrap_or(0);
        let host_done = Timeline::<seismic::timeline::Reached>::new(device)
            .map_err(|err| format!("failed to create decode host_done timeline: {err}"))?;
        let file_gate = Timeline::<seismic::timeline::Gate>::new(device)
            .map_err(|err| format!("failed to create decode file gate timeline: {err}"))?;
        let file_gate_dev_addr = file_gate.device_address().unwrap_or(0);
        let completed_gen = Timeline::<seismic::timeline::Reached>::new(device)
            .map_err(|err| format!("failed to create decode completed_gen timeline: {err}"))?;
        Ok(Self {
            front_done,
            land_gate,
            land_gate_dev_addr,
            host_done,
            file_gate,
            file_gate_dev_addr,
            completed_gen,
        })
    }

    /// Best-effort unblock of BOTH `land_gate` and `file_gate` after a terminal
    /// flight error has already been recorded, so the GPU compute stream never
    /// deadlocks on `WAIT_VALUE_32`.
    pub(crate) fn signal_error_unblock(&self, gen: u64) {
        let _ = self.land_gate.signal(gen);
        let _ = self.file_gate.signal(gen);
    }

    /// Wait until GPU `DecodeBack_Host(gen)` has signaled `host_done >= gen`,
    /// proving every Wave 1 VRAM demand slot has zero remaining GPU readers and
    /// is safe to reclaim and reuse for Wave 2 (`file_sources`). Propagates any
    /// timeline query error instead of authorizing reclamation.
    pub(crate) fn wait_host_done(
        &self,
        gen: u64,
        spin_budget: Duration,
        is_ended: impl Fn() -> bool,
    ) -> Result<(), String> {
        wait_host_done_with(
            gen,
            spin_budget,
            is_ended,
            || {
                self.host_done
                    .reached(gen)
                    .map_err(|err| format!("host_done timeline query failed for gen {gen}: {err}"))
            },
            || self.host_done.current().unwrap_or(0),
        )
    }
}

/// Core polling loop for `host_done` that propagates timeline query errors
/// instead of treating a failed query as reached.
pub(crate) fn wait_host_done_with(
    gen: u64,
    spin_budget: Duration,
    is_ended: impl Fn() -> bool,
    mut check_reached: impl FnMut() -> Result<bool, String>,
    current_for_warn: impl Fn() -> u64,
) -> Result<(), String> {
    const YIELD_LIMIT: u32 = 64;
    let started = Instant::now();
    let mut yields = 0u32;
    let mut warned = false;
    loop {
        if check_reached()? {
            return Ok(());
        }
        if is_ended() {
            return Err("serving ended while waiting for Wave 1 host_done".to_string());
        }
        let elapsed = started.elapsed();
        if elapsed < spin_budget {
            std::hint::spin_loop();
        } else {
            if !warned && elapsed >= Duration::from_secs(5) {
                warned = true;
                tracing::warn!(
                    gen,
                    host_done = current_for_warn(),
                    elapsed_s = elapsed.as_secs_f64(),
                    "FlightGates::wait_host_done stalled >5s waiting for Wave 1 DecodeBack_Host"
                );
            }
            if yields < YIELD_LIMIT {
                yields += 1;
                std::thread::yield_now();
            } else {
                let pause = if elapsed >= Duration::from_millis(5) {
                    Duration::from_micros(500)
                } else {
                    Duration::from_micros(100)
                };
                std::thread::sleep(pause);
            }
        }
    }
}

/// Unwrap a hardware timeline `current()` reading into a monotonic 64-bit
/// generation in `[prev_completed, submitted]`, handling both full 64-bit
/// timelines (Vulkan/Metal/CPU) and 32-bit low-word wrapping timelines (CUDA).
pub(crate) fn unwrap_completed_gen(prev_completed: u64, raw_current: u64, submitted: u64) -> u64 {
    if raw_current >= prev_completed && raw_current <= submitted {
        return raw_current;
    }
    let delta = (raw_current as u32).wrapping_sub(prev_completed as u32) as i32;
    if delta > 0 {
        prev_completed.saturating_add(delta as u64).min(submitted)
    } else {
        prev_completed
    }
}

/// Single owner of monotonic flight generations and ring-slot reuse safety.
pub(crate) struct FlightSlotRing {
    next_gen: AtomicU64,
    slot_last_gen: Box<[AtomicU64]>,
    slot_direct_tier: Box<[AtomicBool]>,
    slot_mask_hits: Box<[AtomicBool]>,
    slot_needs_pace: Box<[AtomicBool]>,
    /// Packed `(submitted_gen << 2) | (u64::from(submitted_needs_pace) << 1) | u64::from(submitted_mask_hits)`.
    ///
    /// Binding `mask_hits_back` and `needs_pace` atomically to `submitted_gen`
    /// prevents ring-slot aliasing when a later uncommitted flight overwrites
    /// the same ring slot without advancing `submitted_gen`.
    submitted_state: AtomicU64,
}

impl FlightSlotRing {
    pub(crate) fn new(slot_count: usize) -> Self {
        let slot_count = slot_count.max(1);
        Self {
            next_gen: AtomicU64::new(1),
            slot_last_gen: (0..slot_count).map(|_| AtomicU64::new(0)).collect(),
            slot_direct_tier: (0..slot_count).map(|_| AtomicBool::new(false)).collect(),
            slot_mask_hits: (0..slot_count).map(|_| AtomicBool::new(false)).collect(),
            slot_needs_pace: (0..slot_count).map(|_| AtomicBool::new(false)).collect(),
            submitted_state: AtomicU64::new(0),
        }
    }

    pub(crate) fn slot_count(&self) -> usize {
        self.slot_last_gen.len()
    }

    pub(crate) fn slot_for(&self, gen: u64) -> usize {
        ((gen - 1) as usize) % self.slot_last_gen.len()
    }

    pub(crate) fn allocate_generation(&self) -> (u64, usize) {
        let gen = self.next_gen.fetch_add(1, Ordering::Relaxed);
        (gen, self.slot_for(gen))
    }

    pub(crate) fn prev_gen_in_slot(&self, slot: usize) -> u64 {
        self.slot_last_gen[slot].load(Ordering::Acquire)
    }

    /// Whether `slot` has no live GPU reader: either unused (`prev_gen == 0`)
    /// or `completed_gen` has reached `prev_gen`. Propagates timeline errors
    /// so a failed query never authorizes reusing a live ring slot.
    pub(crate) fn slot_reusable(
        &self,
        slot: usize,
        completed_gen: &Timeline<seismic::timeline::Reached>,
    ) -> Result<bool, String> {
        self.slot_reusable_with(slot, |prev| {
            completed_gen
                .reached(prev)
                .map_err(|err| format!("completed_gen timeline query failed for gen {prev}: {err}"))
        })
    }

    pub(crate) fn slot_reusable_with(
        &self,
        slot: usize,
        check_reached: impl FnOnce(u64) -> Result<bool, String>,
    ) -> Result<bool, String> {
        let prev = self.prev_gen_in_slot(slot);
        if prev == 0 {
            return Ok(true);
        }
        check_reached(prev)
    }

    /// Record `gen` and its graph-emitted `direct_tier` / `mask_hits_back` /
    /// `needs_pace` contract as the live owner of `slot`. Caller MUST have
    /// verified [`Self::slot_reusable`] returned `Ok(true)` and completed all
    /// fallible lookups first.
    pub(crate) fn publish_slot(
        &self,
        slot: usize,
        gen: u64,
        direct_tier: bool,
        mask_hits_back: bool,
        needs_pace: bool,
    ) {
        self.slot_direct_tier[slot].store(direct_tier, Ordering::Release);
        self.slot_mask_hits[slot].store(mask_hits_back, Ordering::Release);
        self.slot_needs_pace[slot].store(needs_pace, Ordering::Release);
        self.slot_last_gen[slot].store(gen, Ordering::Release);
    }

    pub(crate) fn slot_direct_tier(&self, slot: usize) -> bool {
        self.slot_direct_tier[slot].load(Ordering::Acquire)
    }

    /// Release `gen`'s slot reservation if and only if `gen` is still the
    /// slot's published owner (never clobbers a live prior or newer flight).
    pub(crate) fn release_cancelled_slot(&self, gen: u64) -> bool {
        if gen == 0 {
            return false;
        }
        let slot = self.slot_for(gen);
        let released = self.slot_last_gen[slot]
            .compare_exchange(gen, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_ok();
        if released {
            self.slot_direct_tier[slot].store(false, Ordering::Release);
            self.slot_mask_hits[slot].store(false, Ordering::Release);
            self.slot_needs_pace[slot].store(false, Ordering::Release);
        }
        released
    }

    pub(crate) fn commit(&self, gen: u64) {
        assert!(
            gen < (1u64 << 62),
            "flight generation exceeds 62-bit packed submitted state"
        );
        let (mask_hits, needs_pace) = if gen > 0 {
            let slot = self.slot_for(gen);
            (
                self.slot_mask_hits[slot].load(Ordering::Acquire),
                self.slot_needs_pace[slot].load(Ordering::Acquire),
            )
        } else {
            (false, false)
        };
        let packed = (gen << 2) | (u64::from(needs_pace) << 1) | u64::from(mask_hits);
        self.submitted_state.fetch_max(packed, Ordering::SeqCst);
    }

    pub(crate) fn submitted(&self, order: Ordering) -> u64 {
        self.submitted_state.load(order) >> 2
    }

    /// Atomically return `(submitted_gen, submitted_mask_hits, submitted_needs_pace)`
    /// for the highest committed flight without consulting any reusable ring slot.
    pub(crate) fn submitted_with_flags(&self, order: Ordering) -> (u64, bool, bool) {
        let packed = self.submitted_state.load(order);
        (packed >> 2, (packed & 1) != 0, (packed & 2) != 0)
    }

    pub(crate) fn next_gen_peek(&self) -> u64 {
        self.next_gen.load(Ordering::Acquire)
    }

}
