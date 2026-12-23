//! Persistent zero-switch 3-tier decode DMA reactor (`DecodeReactor`).
//!
//! Serves ONLY residual `HOST_WORK` (`FILE_PENDING`, `CPU_SITED`, or `CE_DMA`
//! overflow when `N_host_misses >= N_ce_min`) for unified streamed decode
//! graphs (`RunStage::Whole` on `Placer::Tier` backends with async tier DMA),
//! layered cleanly on the single-owner [`FlightMode`] / [`FlightGates`] /
//! [`FlightSlotRing`] contract in [`super::flight`]:
//!
//! 1. On the fast path (`VRAM_HIT` + `HOST_STAGE` only, `flags == 0`):
//!    - On device-addressable backends (CUDA), `routed_stage_host` self-signals
//!      `land_gate = g_L` (+ `file_gate = g_L`) on the GPU via
//!      `st.release.sys.global.u32` and never writes `ready_ring[slot].ready_gen`.
//!    - On `vk::Semaphore` backends (Vulkan, `land_gate_dev_addr == 0`),
//!      `routed_stage_host` publishes `ready_slot` with `flags == 0` and
//!      `DecodeReactor` signals the flight's gates via `FlightMode::signal_zero_dma`
//!      (propagating any gate-signal failure as a terminal flight error).
//! 2. On the residual `HOST_WORK` path (`flags != 0`), `routed_stage_host`
//!    mirrors `front_sources` to `front_sources_host` when `FILE_PENDING | CE_DMA`
//!    is set, writes `READY_RING_STAGE_COUNT` and `READY_RING_FLAGS`, and
//!    publishes `ready_ring[slot].ready_gen = g_L` after `__threadfence_system()`.
//!    `DecodeReactor` services Wave 1 (`land_gate`), waits on `host_done` when
//!    bounded multi-wave reuse is needed, services Wave 2 (`file_gate`), and
//!    retires pending landings ONLY after `completed_gen` proves the GPU's final
//!    reader has finished.
//! 3. On any error, `DecodeReactor` records the error strictly for `g_L`,
//!    wakes waiters, best-effort unblocks `land_gate` + `file_gate` so the GPU
//!    compute stream never deadlocks, and keeps affected staging leased until
//!    quiescence.

use super::flight::{
    unwrap_completed_gen, FlightGates, FlightMode, FlightSlotRing, UnifiedDecodeFlight,
};
use super::ExpertBank;
use crate::experts::transport::{DecodeLanding, ExpertTransport};
use perchcore_kernels::constants::{
    READY_FLAG_CE_DMA, READY_FLAG_CPU_SITED, READY_FLAG_FILE_PENDING, READY_RING_FILE_GATE_ADDR,
    READY_RING_FLAGS, READY_RING_GATE_ADDR, READY_RING_GEN, READY_RING_LAYER, READY_RING_MASK_HITS,
    READY_RING_READY_GEN, READY_RING_ROWS, READY_RING_SEQUENCE, READY_RING_SLOT,
    READY_RING_STAGE_BASE, READY_RING_STAGE_COUNT,
};
use seismic::Device;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

struct ReactorState {
    /// Highest generation `g` that the reactor has either serviced or observed
    /// completed (self-gated) on the GPU.
    settled_gen: u64,
    /// Highest generation `g` proven finished by the GPU's `completed_gen`
    /// timeline (unwrapped monotonically across 32-bit CUDA wrap). Pending
    /// landings are NEVER retired past `completed_gen_observed`.
    completed_gen_observed: u64,
    /// Reserved flight generations cancelled before GPU submission committed
    /// (e.g. bind/attach/flush failure), skipped immediately if `reactor_loop`
    /// reaches them so refusal drain never hangs on an unsubmitted GPU gate.
    cancelled_gens: BTreeSet<u64>,
    /// Landings from `HOST_WORK` flights whose `DecodeBack(g)` is still in
    /// flight on GPU, retired in FIFO order strictly as `completed_gen_observed`
    /// advances past each landing's generation.
    pending_landings: VecDeque<(u64, DecodeLanding)>,
    /// Terminal reactor errors keyed strictly by the failed generation so
    /// `drain_through(target_gen)` only surfaces errors with `gen <= target_gen`.
    errors: BTreeMap<u64, String>,
    /// Persistent terminal progress/completion fault `(fault_gen, message)`.
    /// Unlike per-generation `errors`, this is NEVER consumed by a single
    /// `drain_through` caller, so every concurrent or subsequent drainer of an
    /// affected or unfinished generation observes the fault.
    terminal_error: Option<(u64, String)>,
    /// Generations of completed landings popped from `pending_landings` that
    /// are currently undergoing host lease/slot retirement outside `state`.
    /// `drain_through(target_gen)` waits only while any entry has
    /// `gen <= target_gen`, letting unrelated later generations retire
    /// concurrently without blocking earlier barriers.
    retiring_generations: Vec<u64>,
}

pub(super) struct CompletedLandings<'a> {
    landings: Vec<DecodeLanding>,
    _retiring: RetiringGuard<'a>,
}

impl<'a> CompletedLandings<'a> {
    fn take_landings(&mut self) -> Vec<DecodeLanding> {
        std::mem::take(&mut self.landings)
    }

    /// Release transport leases/deferred syncs for every landing in this batch
    /// and convert their slots into watcher finishes. Callers must drop this
    /// bundle immediately after the watcher finishes updating residency so
    /// `retiring_generations` clears before follow-on `FILE_ANSWER`/host waits.
    pub(super) fn release_into_finishes(
        &mut self,
        transport: &ExpertTransport,
    ) -> Vec<crate::experts::watcher::DemandLandingToFinish> {
        self.take_landings()
            .into_iter()
            .filter_map(|prev| {
                let (layer, sequence, slots) = prev.release_transport(transport);
                (!slots.is_empty()).then_some(crate::experts::watcher::DemandLandingToFinish {
                    layer,
                    sequence,
                    slots,
                })
            })
            .collect()
    }
}

struct RetiringGuard<'a> {
    shared: &'a ReactorShared,
    gens: Vec<u64>,
}

impl Drop for RetiringGuard<'_> {
    fn drop(&mut self) {
        if self.gens.is_empty() {
            return;
        }
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for &gen in &self.gens {
            if let Some(pos) = state.retiring_generations.iter().position(|&g| g == gen) {
                state.retiring_generations.swap_remove(pos);
            }
        }
        self.shared.cv.notify_all();
    }
}

impl ReactorState {
    /// Advance `completed_gen_observed` from a raw hardware timeline reading.
    fn observe_completed(&mut self, raw_completed: u64, submitted: u64) -> u64 {
        self.completed_gen_observed =
            unwrap_completed_gen(self.completed_gen_observed, raw_completed, submitted);
        self.completed_gen_observed
    }

    /// Whether any popped landing with `gen <= target_gen` is currently
    /// undergoing host-side lease/directory retirement outside `state`.
    fn has_retiring_through(&self, target_gen: u64) -> bool {
        self.retiring_generations.iter().any(|&gen| gen <= target_gen)
    }

    /// Whether any pending landing with `gen <= target_gen` still has an
    /// unproven GPU reader (`gen > completed_gen_observed`).
    fn has_uncompleted_landing_through(&self, target_gen: u64) -> bool {
        self.pending_landings
            .front()
            .is_some_and(|(gen, _)| *gen <= target_gen && *gen > self.completed_gen_observed)
    }
}

struct ReactorShared {
    ring: FlightSlotRing,
    /// Diagnostic & park-state phase of `reactor_loop`:
    /// 0=init, 1=parked_idle, 2=polling_ready, 3=in_land_decode_misses,
    /// 4=in_signal_decode_gate, 5=retiring_completed.
    phase: std::sync::atomic::AtomicU32,
    cursor_gen: AtomicU64,
    /// Measured per-layer GPU flight duration `t_layer_compute` in nanoseconds
    /// (`0` before the first active flight completes), tracked as a 3-sample
    /// sliding median so a single cold graph-record or OS stall never poisons
    /// adaptive spin/yield/wait quanta.
    layer_compute_ns: AtomicU64,
    recent_layer_ns: [AtomicU64; 3],
    recent_layer_idx: AtomicU64,
    /// Lock-free shutdown flag checked in the hot spin loop without taking
    /// `state`.
    closed: AtomicBool,
    bank: OnceLock<Weak<ExpertBank>>,
    transport: Arc<ExpertTransport>,
    state: Mutex<ReactorState>,
    cv: Condvar,
}

impl ReactorShared {
    /// Update `layer_compute_ns` with an observed flight duration (in ns)
    /// using a 3-sample sliding median so single warm-up / graph-record
    /// outliers are rejected immediately.
    fn observe_layer_compute(&self, observed: Duration) {
        let obs_ns = observed.as_nanos().min(u64::MAX as u128) as u64;
        if obs_ns == 0 {
            return;
        }
        let idx = self.recent_layer_idx.fetch_add(1, Ordering::Relaxed);
        self.recent_layer_ns[(idx % 3) as usize].store(obs_ns, Ordering::Relaxed);
        let count = (idx + 1).min(3) as usize;
        let mut buf = [0u64; 3];
        for (i, slot) in buf.iter_mut().enumerate().take(count) {
            *slot = self.recent_layer_ns[i].load(Ordering::Relaxed);
        }
        buf[..count].sort_unstable();
        let median = buf[(count - 1) / 2];
        self.layer_compute_ns.store(median.max(1), Ordering::Relaxed);
    }

    /// Adaptive active-spin budget bounded by measured `t_layer_compute / 4`
    /// (capped at 200 µs so the reactor never steals a CPU core on low-core
    /// hosts while still catching fast GPU completions in <1 µs). On macOS
    /// (Apple Silicon UMA), returns zero so the CPU never steals shared SoC
    /// power budget from the active Metal GPU.
    fn spin_budget(&self) -> Duration {
        #[cfg(target_os = "macos")]
        {
            Duration::ZERO
        }
        #[cfg(not(target_os = "macos"))]
        {
            Duration::from_nanos((self.layer_compute_ns.load(Ordering::Relaxed) / 4).min(200_000))
        }
    }

    /// Adaptive condvar wait quantum when polling GPU completion:
    /// `t_layer_compute / 16` clamped to `[1 µs, 20 µs]` so the reactor never
    /// enters a self-amplifying multi-millisecond sleep feedback loop when
    /// `t_layer_compute` includes PCIe `ce_tail` latency.
    fn poll_quantum(&self) -> Duration {
        let ns = self.layer_compute_ns.load(Ordering::Relaxed);
        Duration::from_nanos((ns / 16).clamp(1_000, 20_000))
    }

    /// Pop all pending landings proven complete (`gen <= max_gen.min(completed_gen_observed)`)
    /// and register their generations in `state.retiring_generations` under one
    /// [`CompletedLandings`] guard. Every caller (`reactor_loop`, `drain_through`,
    /// follow-on landing harvest, and `Drop`) enters this single path so host
    /// retirement always participates in the generation-scoped capacity barrier.
    fn take_completed_landings_locked<'a>(
        &'a self,
        state: &mut ReactorState,
        max_gen: u64,
    ) -> CompletedLandings<'a> {
        let retire_through = max_gen.min(state.completed_gen_observed);
        let mut landings = Vec::new();
        let mut gens = Vec::new();
        while state
            .pending_landings
            .front()
            .is_some_and(|(gen, _)| *gen <= retire_through)
        {
            if let Some((gen, landing)) = state.pending_landings.pop_front() {
                state.retiring_generations.push(gen);
                gens.push(gen);
                landings.push(landing);
            }
        }
        CompletedLandings {
            landings,
            _retiring: RetiringGuard { shared: self, gens },
        }
    }
}

pub(crate) struct DecodeReactor {
    gates: FlightGates,
    shared: Arc<ReactorShared>,
    worker: Option<std::thread::JoinHandle<()>>,
    release_worker: Option<std::thread::JoinHandle<()>>,
}

impl DecodeReactor {
    /// Start a persistent zero-switch decode DMA reactor for `device`.
    pub(crate) fn start(device: &Device, transport: Arc<ExpertTransport>) -> Result<Self, String> {
        let gates = FlightGates::new(device)?;
        Self::start_with_gates(gates, transport)
    }

    fn start_with_gates(gates: FlightGates, transport: Arc<ExpertTransport>) -> Result<Self, String> {
        let slot_count = transport.decode_source_slot_count().max(1);
        let shared = Arc::new(ReactorShared {
            ring: FlightSlotRing::new(slot_count),
            phase: std::sync::atomic::AtomicU32::new(0),
            cursor_gen: AtomicU64::new(1),
            layer_compute_ns: AtomicU64::new(0),
            recent_layer_ns: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            recent_layer_idx: AtomicU64::new(0),
            closed: AtomicBool::new(false),
            bank: OnceLock::new(),
            transport,
            state: Mutex::new(ReactorState {
                settled_gen: 0,
                completed_gen_observed: 0,
                cancelled_gens: BTreeSet::new(),
                pending_landings: VecDeque::new(),
                errors: BTreeMap::new(),
                terminal_error: None,
                retiring_generations: Vec::new(),
            }),
            cv: Condvar::new(),
        });
        let (release_tx, release_rx) =
            std::sync::mpsc::channel::<crate::experts::transport::DecodeDropGarbage>();
        shared.transport.install_decode_drop_sink(release_tx);
        let release_worker = seismic::threads::spawn("decode-dma-release", move || {
            while let Ok(garbage) = release_rx.recv() {
                drop(garbage);
            }
        })
        .map_err(|err| {
            shared.transport.clear_decode_drop_sink();
            format!("failed to spawn decode-dma-release thread: {err}")
        })?;
        let worker_shared = Arc::clone(&shared);
        let worker_gates = gates.clone();
        let worker = match seismic::threads::spawn("decode-dma-reactor", move || {
            seismic_io::waited_on();
            reactor_loop(worker_shared, worker_gates);
        }) {
            Ok(worker) => worker,
            Err(err) => {
                shared.transport.clear_decode_drop_sink();
                let _ = release_worker.join();
                return Err(format!("failed to spawn decode-dma-reactor thread: {err}"));
            }
        };
        {
            // Hold a `Weak<ReactorShared>` so `ExpertTransport::decode_reactor_probe`
            // never forms a strong `ReactorShared <-> ExpertTransport` cycle by
            // construction, even before `DecodeReactor::drop` clears the probe.
            let probe_shared = Arc::downgrade(&shared);
            let probe_completed = gates.completed_gen.clone();
            shared.transport.install_decode_reactor_probe(Arc::new(move || {
                let Some(probe_shared) = probe_shared.upgrade() else {
                    return crate::experts::transport::DecodeReactorProgress {
                        submitted: 0,
                        settled: 0,
                        completed: probe_completed.current().unwrap_or(0),
                        cursor: 0,
                        phase: 0,
                    };
                };
                let submitted = probe_shared.ring.submitted(Ordering::Acquire);
                let settled = probe_shared
                    .state
                    .try_lock()
                    .map(|s| s.settled_gen)
                    .unwrap_or(0);
                let completed = probe_completed.current().unwrap_or(0);
                let cursor = probe_shared.cursor_gen.load(Ordering::Acquire);
                let phase = probe_shared.phase.load(Ordering::Acquire);
                crate::experts::transport::DecodeReactorProgress {
                    submitted,
                    settled,
                    completed,
                    cursor,
                    phase,
                }
            }));
        }
        Ok(Self {
            gates,
            shared,
            worker: Some(worker),
            release_worker: Some(release_worker),
        })
    }

    /// Attach the owning [`ExpertBank`] weak reference once `Arc::new(bank)`
    /// is constructed in `ExpertBank::open`.
    pub(crate) fn attach_bank(&self, bank: Weak<ExpertBank>) {
        let _ = self.shared.bank.set(bank);
    }

    /// Lock-free preparation of one unified streamed decode flight:
    /// - Validates `stage_base` before allocating a generation.
    /// - Allocates monotonic generation `g_L` and ring slot via [`FlightSlotRing`],
    ///   guarded by an RAII rollback guard so any early failure cancels `g_L`
    ///   without leaving a generation hole or clobbering a live slot.
    /// - Waits lock-free until `completed_gen` proves (`Ok(true)`) the slot's
    ///   previous final reader has finished (`FlightSlotRing::slot_reusable`),
    ///   propagating any timeline query error without reusing the slot.
    /// - Performs all fallible slot/view lookups before publishing `slot`
    ///   or writing `ready_words`.
    /// - Caller commits via `commit_flight(g_L)` after GPU submission succeeds,
    ///   or `cancel_flight(g_L)` on refusal.
    pub(crate) fn prepare_flight(
        &self,
        group: usize,
        layer: usize,
        sequence: u64,
        rows: u64,
        mask_hits_back: bool,
        direct_tier: bool,
        layer_resolved: bool,
    ) -> Result<UnifiedDecodeFlight, String> {
        let stage_base = self.shared.transport.stage_base(group)?;
        if self.shared.closed.load(Ordering::Acquire) {
            return Err("decode reactor closed after terminal fault".to_string());
        }
        // On device-addressable backends (CUDA, `land_gate_dev_addr != 0`),
        // never queue a new layer graph while the previous submitted layer may
        // still have a host-gated `WAIT_VALUE_32` parked on `dma.transfer` on
        // `compute_stream` (`prev_needs_pace == true`, i.e. `!direct_tier` CE
        // DMA or `!layer_resolved` where file misses can occur). When the prior
        // flight is guaranteed self-gated (`direct_tier && layer_resolved` ->
        // `!prev_needs_pace`), it never invokes `dma.transfer` and cannot
        // Hyper-Q deadlock, so layers pipeline freely into the CUDA pushbuffer
        // without per-layer CPU-GPU synchronization stalls.
        let needs_pace = !direct_tier || !layer_resolved;
        if self.gates.land_gate_dev_addr != 0 {
            let (prev_submitted, prev_mask_hits, prev_needs_pace) =
                self.shared.ring.submitted_with_flags(Ordering::Acquire);
            if prev_submitted > 0 && prev_needs_pace {
                let prev_done = self
                    .gates
                    .completed_gen
                    .reached(prev_submitted)
                    .map_err(|err| {
                        format!(
                            "completed_gen query failed while pacing flight behind gen {prev_submitted}: {err}"
                        )
                    })?;
                if !prev_done {
                    let prev_mode = FlightMode::from_mask_hits_back(prev_mask_hits);
                    let prev_gate = prev_mode.final_gate(&self.gates);
                    let started = Instant::now();
                    let spin_budget = self.shared.spin_budget();
                    let mut yields = 0u32;
                    let mut warned = false;
                    loop {
                        match prev_gate.signalled(prev_submitted) {
                            Ok(true) => break,
                            Ok(false) => {}
                            Err(err) => {
                                return Err(format!(
                                    "final gate query failed while pacing flight behind gen {prev_submitted}: {err}"
                                ));
                            }
                        }
                        if self.shared.closed.load(Ordering::Acquire) {
                            return Err(
                                "decode reactor closed while waiting for prior flight gate"
                                    .to_string(),
                            );
                        }
                        if self.shared.transport.is_ended() {
                            return Err(
                                "serving ended while waiting for prior flight gate".to_string(),
                            );
                        }
                        let elapsed = started.elapsed();
                        if elapsed < spin_budget {
                            std::hint::spin_loop();
                        } else {
                            if !warned && elapsed >= Duration::from_secs(5) {
                                warned = true;
                                tracing::warn!(
                                    prev_submitted,
                                    completed = self.gates.completed_gen.current().unwrap_or(0),
                                    reactor_phase = self.shared.phase.load(Ordering::Acquire),
                                    reactor_cursor =
                                        self.shared.cursor_gen.load(Ordering::Acquire),
                                    elapsed_s = elapsed.as_secs_f64(),
                                    "DecodeReactor::prepare_flight stalled >5s waiting for prior flight final gate"
                                );
                            }
                            if yields < 64 {
                                yields += 1;
                                std::thread::yield_now();
                            } else {
                                let guard =
                                    self.shared.state.lock().expect("decode reactor state");
                                if !self.shared.closed.load(Ordering::Acquire)
                                    && !self.shared.transport.is_ended()
                                {
                                    let _ = self
                                        .shared
                                        .cv
                                        .wait_timeout(guard, self.shared.poll_quantum())
                                        .expect("decode reactor state");
                                }
                            }
                        }
                    }
                }
            }
        }
        let mode = FlightMode::from_mask_hits_back(mask_hits_back);

        let (gen, slot) = self.shared.ring.allocate_generation();

        struct CancelOnDrop<'a> {
            reactor: &'a DecodeReactor,
            gen: u64,
            armed: bool,
        }
        impl Drop for CancelOnDrop<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.reactor.cancel_flight(self.gen);
                }
            }
        }
        let mut cancel_guard = CancelOnDrop {
            reactor: self,
            gen,
            armed: true,
        };

        // Wait lock-free until the GPU's top-level `WRITE_VALUE_32(completed_gen)`
        // proves the previous flight using `slot` has finished `DecodeBack`.
        // A failed timeline query propagates immediately without reusing `slot`.
        let prev_gen = self.shared.ring.prev_gen_in_slot(slot);
        if prev_gen > 0 {
            let started = Instant::now();
            let spin_budget = self.shared.spin_budget();
            let mut yields = 0u32;
            let mut warned = false;
            loop {
                match self.shared.ring.slot_reusable(slot, &self.gates.completed_gen) {
                    Ok(true) => break,
                    Ok(false) => {}
                    Err(err) => return Err(err),
                }
                if self.shared.closed.load(Ordering::Acquire) {
                    return Err("decode reactor closed while waiting for decode ring slot reuse".to_string());
                }
                if self.shared.transport.is_ended() {
                    return Err("serving ended while waiting for decode ring slot reuse".to_string());
                }
                let elapsed = started.elapsed();
                if elapsed < spin_budget {
                    std::hint::spin_loop();
                } else {
                    if !warned && elapsed >= Duration::from_secs(5) {
                        warned = true;
                        let ready_words = self.shared.transport.decode_ready_slot_words(slot).ok();
                        let ready_gen = ready_words.map(|w| w.load_u64(READY_RING_READY_GEN as usize));
                        let flags = ready_words.map(|w| w.load(READY_RING_FLAGS as usize));
                        let slot_layer = ready_words.map(|w| w.load(READY_RING_LAYER as usize));
                        let slot_rows = ready_words.map(|w| w.load(READY_RING_ROWS as usize));
                        let slot_stage_base = ready_words.map(|w| w.load(READY_RING_STAGE_BASE as usize));
                        let gate_signalled = self.gates.land_gate.signalled(prev_gen).ok();
                        let (settled, err) = {
                            let st = self.shared.state.lock().expect("decode reactor state");
                            (
                                st.settled_gen,
                                st.errors.first_key_value().map(|(&g, e)| (g, e.clone())),
                            )
                        };
                        tracing::warn!(
                            slot,
                            prev_gen,
                            current = self.gates.completed_gen.current().unwrap_or(0),
                            gate_signalled = ?gate_signalled,
                            ready_gen = ?ready_gen,
                            flags = ?flags,
                            slot_layer = ?slot_layer,
                            slot_rows = ?slot_rows,
                            slot_stage_base = ?slot_stage_base,
                            settled,
                            reactor_phase = self.shared.phase.load(Ordering::Acquire),
                            reactor_cursor = self.shared.cursor_gen.load(Ordering::Acquire),
                            reactor_err = ?err,
                            elapsed_s = elapsed.as_secs_f64(),
                            "DecodeReactor::prepare_flight stalled >5s waiting for slot reuse"
                        );
                    }
                    if yields < 64 {
                        yields += 1;
                        std::thread::yield_now();
                    } else {
                        let guard = self.shared.state.lock().expect("decode reactor state");
                        if !self.shared.closed.load(Ordering::Acquire)
                            && !self.shared.transport.is_ended()
                        {
                            let _ = self
                                .shared
                                .cv
                                .wait_timeout(guard, self.shared.poll_quantum())
                                .expect("decode reactor state");
                        }
                    }
                }
            }
        }

        // Complete all fallible lookups BEFORE publishing `slot` or writing
        // `ready_words`. Any early `?` above or here drops `cancel_guard`,
        // which cancels `gen` cleanly without mutating the slot.
        let ready_words = self.shared.transport.decode_ready_slot_words(slot)?;
        let (front_sources, front_sources_host, back_sources, file_sources, ready_slot) =
            self.shared.transport.decode_slot_views(layer, slot, rows)?;
        self.shared
            .transport
            .mark_unified_decode_sequence(layer, sequence)?;

        self.shared
            .ring
            .publish_slot(slot, gen, direct_tier, mask_hits_back, needs_pace);
        ready_words.store_u64(READY_RING_READY_GEN as usize, 0);
        ready_words.store_u64(READY_RING_GEN as usize, gen);
        ready_words.store(READY_RING_LAYER as usize, layer as i32);
        ready_words.store(READY_RING_ROWS as usize, rows as i32);
        ready_words.store_u64(READY_RING_SEQUENCE as usize, sequence);
        ready_words.store(READY_RING_FLAGS as usize, 0);
        ready_words.store(READY_RING_STAGE_COUNT as usize, 0);
        ready_words.store(READY_RING_SLOT as usize, slot as i32);
        ready_words.store_u64(READY_RING_GATE_ADDR as usize, self.gates.land_gate_dev_addr);
        ready_words.store_u64(
            READY_RING_FILE_GATE_ADDR as usize,
            mode.file_gate_dev_addr(&self.gates),
        );
        ready_words.store(READY_RING_STAGE_BASE as usize, stage_base as i32);
        ready_words.store(READY_RING_MASK_HITS as usize, mode.mask_hits_word());
        std::sync::atomic::fence(Ordering::Release);

        // From here to return is infallible; caller assumes ownership of `gen`
        // via `UnifiedDecodeFlight` (`commit_flight` / `cancel_flight`).
        cancel_guard.armed = false;

        Ok(UnifiedDecodeFlight {
            front_sources,
            front_sources_host,
            back_sources,
            file_sources,
            ready_slot,
            front_done: self.gates.front_done.clone(),
            land_gate: self.gates.land_gate.clone(),
            host_done: self.gates.host_done.clone(),
            file_gate: self.gates.file_gate.clone(),
            completed_gen: self.gates.completed_gen.clone(),
            gen,
        })
    }

    /// Commit a reserved flight after its GPU submission succeeded: publishes
    /// `submitted_gen` (`SeqCst`) and wakes `reactor_loop` only if it is parked
    /// (`phase == 1`), giving zero lost wakeups and zero mutex contention while
    /// the reactor is active. If the reactor has already closed on a terminal
    /// fault, immediately unblocks `land_gate` and `file_gate` through `gen` so
    /// the already-submitted GPU wave cannot park behind a dead worker.
    pub(crate) fn commit_flight(&self, gen: u64) {
        self.shared.ring.commit(gen);
        if self.shared.closed.load(Ordering::SeqCst) {
            self.gates.signal_error_unblock(gen);
            return;
        }
        if self.shared.phase.load(Ordering::SeqCst) == 1 {
            let _guard = self.shared.state.lock().expect("decode reactor state");
            self.shared.cv.notify_all();
        }
    }

    /// Cancel a reserved flight that was never submitted to the GPU (bind,
    /// attach, park registration, or flush failed), releasing its slot
    /// reservation iff `gen` is still its owner and recording `gen` so later
    /// commits skip it cleanly.
    pub(crate) fn cancel_flight(&self, gen: u64) {
        if gen == 0 {
            return;
        }
        let slot = ((gen - 1) as usize) % self.shared.ring.slot_count();
        if let Ok(ready_words) = self.shared.transport.decode_ready_slot_words(slot) {
            if ready_words.load_u64(READY_RING_GEN as usize) == gen {
                let layer = ready_words.load(READY_RING_LAYER as usize) as usize;
                let sequence = ready_words.load_u64(READY_RING_SEQUENCE as usize);
                self.shared
                    .transport
                    .clear_unified_decode_sequence(layer, sequence);
            }
        }
        let _ = self.shared.ring.release_cancelled_slot(gen);
        let mut state = self.shared.state.lock().expect("decode reactor state");
        state.cancelled_gens.insert(gen);
        self.shared.cv.notify_all();
    }

    /// Record a terminal submission fault through `max_gen` and immediately
    /// raise both `land_gate` and `file_gate` so any GPU prefix that reached
    /// `WAIT_VALUE_32` cannot hang while trailing unissued flights never block
    /// `drain()`.
    pub(crate) fn fail_flights(&self, max_gen: u64, err: &str) {
        let mut state = self.shared.state.lock().expect("decode reactor state");
        close_and_unblock_locked(
            &self.shared,
            &self.gates,
            &mut state,
            max_gen,
            max_gen,
            Some(err.to_string()),
        );
    }

    /// Wait until all unified decode flights through `target_gen` have settled
    /// in the reactor AND every pending landing with `gen <= target_gen` has
    /// proven GPU completion (`completed_gen >= gen`) before retiring it,
    /// returning any reactor error for `gen <= target_gen`.
    pub(crate) fn drain_through(&self, target_gen: u64) -> Result<(), String> {
        self.drain_through_with_retire(target_gen, |shared, retired| {
            retire_landings(shared, retired, false);
        })
    }

    fn drain_through_with_retire(
        &self,
        target_gen: u64,
        retire: impl FnOnce(&ReactorShared, Vec<DecodeLanding>),
    ) -> Result<(), String> {
        let (to_retire, retire_guard, err) = {
            let mut state = self.shared.state.lock().expect("decode reactor state");
            let started = Instant::now();
            let mut warned = false;
            while state.settled_gen < target_gen && !self.shared.closed.load(Ordering::Acquire) {
                if !warned {
                    let remaining = Duration::from_secs(5).saturating_sub(started.elapsed());
                    let (guard, timeout) = self
                        .shared
                        .cv
                        .wait_timeout(state, remaining)
                        .expect("decode reactor state");
                    state = guard;
                    if timeout.timed_out()
                        && state.settled_gen < target_gen
                        && !self.shared.closed.load(Ordering::Acquire)
                    {
                        warned = true;
                        tracing::warn!(
                            target_gen,
                            settled_gen = state.settled_gen,
                            completed = self.gates.completed_gen.current().unwrap_or(0),
                            elapsed_s = started.elapsed().as_secs_f64(),
                            "DecodeReactor::drain_through stalled >5s"
                        );
                    }
                } else {
                    state = self.shared.cv.wait(state).expect("decode reactor state");
                }
            }

            // Before retiring any pending landing with `gen <= target_gen`, require
            // hardware evidence (`completed_gen >= gen`) that the GPU's final
            // `DecodeBack` reader has finished reading those VRAM slots.
            while state.has_uncompleted_landing_through(target_gen)
                && !self.shared.closed.load(Ordering::Acquire)
            {
                let submitted_now = self.shared.ring.submitted(Ordering::Acquire).max(target_gen);
                match self.gates.completed_gen.current() {
                    Ok(raw) => {
                        state.observe_completed(raw, submitted_now);
                        if !state.has_uncompleted_landing_through(target_gen) {
                            break;
                        }
                    }
                    Err(err) => {
                        let msg = format!(
                            "completed_gen timeline query failed while draining through gen {target_gen}: {err}"
                        );
                        close_and_unblock_locked(
                            &self.shared,
                            &self.gates,
                            &mut state,
                            target_gen,
                            submitted_now,
                            Some(msg),
                        );
                        break;
                    }
                }
                if self.shared.transport.is_ended() {
                    let msg = format!(
                        "serving ended before completed_gen proved final GPU use through gen {target_gen}"
                    );
                    close_and_unblock_locked(
                        &self.shared,
                        &self.gates,
                        &mut state,
                        target_gen,
                        submitted_now,
                        Some(msg),
                    );
                    break;
                }
                if !warned && started.elapsed() >= Duration::from_secs(5) {
                    warned = true;
                    tracing::warn!(
                        target_gen,
                        settled_gen = state.settled_gen,
                        completed = state.completed_gen_observed,
                        elapsed_s = started.elapsed().as_secs_f64(),
                        "DecodeReactor::drain_through waiting >5s for GPU completed_gen"
                    );
                }
                let (guard, _) = self
                    .shared
                    .cv
                    .wait_timeout(state, self.shared.poll_quantum())
                    .expect("decode reactor state");
                state = guard;
            }

            // Wait until any in-flight host retirement with `gen <= target_gen`
            // (from `reactor_loop`, another `drain_through`, or a follow-on
            // landing harvest) completes outside the lock before returning.
            while state.has_retiring_through(target_gen) {
                state = self.shared.cv.wait(state).expect("decode reactor state");
            }

            let unfinished =
                state.settled_gen < target_gen || state.has_uncompleted_landing_through(target_gen);
            let per_gen_err = {
                let later = state.errors.split_off(&(target_gen.saturating_add(1)));
                let matching = std::mem::replace(&mut state.errors, later);
                matching.into_values().next()
            };
            // Persistent terminal fault is NEVER consumed: every concurrent or
            // subsequent drainer of an affected or unfinished generation gets Err.
            let terminal_err = state.terminal_error.as_ref().and_then(|(fault_gen, msg)| {
                (*fault_gen <= target_gen || unfinished).then(|| msg.clone())
            });
            let err = per_gen_err.or(terminal_err).or_else(|| {
                unfinished.then(|| {
                    format!(
                        "decode reactor closed before completing gen {target_gen} (settled={}, completed={})",
                        state.settled_gen, state.completed_gen_observed
                    )
                })
            });
            // Atomically pop remaining proven-complete landings through
            // `target_gen` and register them in `retiring_generations` before
            // dropping `state`, so concurrent `drain_through(<= target_gen)`
            // callers wait until `retire_guard` drops.
            let mut to_retire = self
                .shared
                .take_completed_landings_locked(&mut state, target_gen);
            let landings = to_retire.take_landings();
            (landings, to_retire, err)
        };

        if !to_retire.is_empty() {
            retire(&self.shared, to_retire);
        }
        drop(retire_guard);
        match err {
            Some(msg) => Err(msg),
            None => Ok(()),
        }
    }

    /// Highest flight generation reserved/issued by this reactor (`0` before
    /// the first flight), including all-hit flights and cancelled generations.
    pub(crate) fn last_issued_gen(&self) -> u64 {
        self.shared.ring.next_gen_peek().saturating_sub(1)
    }

    /// Highest flight generation settled on this reactor (`0` before the first
    /// settled flight).
    pub(crate) fn settled_gen(&self) -> u64 {
        self.shared
            .state
            .lock()
            .expect("decode reactor state")
            .settled_gen
    }

    /// Wait until all submitted unified decode flights have settled, retire
    /// all completed pending landings, and return any reactor error.
    pub(crate) fn drain(&self) -> Result<(), String> {
        let target = self.shared.ring.submitted(Ordering::Acquire);
        if target == 0 {
            return Ok(());
        }
        self.drain_through(target)
    }
}

impl Drop for DecodeReactor {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().expect("decode reactor state");
            close_and_unblock_locked(&self.shared, &self.gates, &mut state, 0, 0, None);
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let (proven_complete, _proven_retiring, unproven) = {
            let mut state = self.shared.state.lock().expect("decode reactor state");
            let submitted = self.shared.ring.submitted(Ordering::Acquire);
            if let Ok(raw) = self.gates.completed_gen.current() {
                state.observe_completed(raw, submitted);
            }
            let mut proven = self
                .shared
                .take_completed_landings_locked(&mut state, u64::MAX);
            // Any remaining landings have `gen > completed_gen_observed` (their
            // GPU reader was not proven finished, e.g. after a failed completion
            // query or aborted shutdown). Explicitly quarantine them with their
            // syncs (preserving `BackSubmitted` joined reader pins in Registry)
            // and NEVER return their VRAM slots to `Residency::Free`.
            let unproven: Vec<DecodeLanding> = state
                .pending_landings
                .drain(..)
                .map(|(_, landing)| landing)
                .collect();
            if !unproven.is_empty() {
                tracing::warn!(
                    quarantined = unproven.len(),
                    completed = state.completed_gen_observed,
                    "DecodeReactor::drop quarantining unproven pending landings until device teardown"
                );
            }
            let proven_complete = proven.take_landings();
            (proven_complete, proven, unproven)
        };
        for landing in unproven {
            landing.quarantine("decode reactor dropped before GPU completed_gen");
        }
        retire_landings(&self.shared, proven_complete, false);
        self.shared.transport.clear_decode_reactor_probe();
        self.shared.transport.clear_decode_drop_sink();
        if let Some(release_worker) = self.release_worker.take() {
            let _ = release_worker.join();
        }
    }
}

/// Single owner for closing the reactor and unblocking any GPU waves waiting on
/// `land_gate` or `file_gate`. Paired with `commit_flight`'s `SeqCst` order
/// (`ring.commit(gen)` -> `closed.load(SeqCst)` vs `closed.store(true, SeqCst)`
/// -> `ring.submitted(SeqCst)`), neither already-submitted nor late-committing
/// GPU waves can park behind a dead worker.
fn close_and_unblock_locked(
    shared: &ReactorShared,
    gates: &FlightGates,
    state: &mut ReactorState,
    fault_gen: u64,
    submitted: u64,
    err: Option<String>,
) {
    if let Some(msg) = err {
        state.terminal_error.get_or_insert((fault_gen, msg.clone()));
        state.errors.entry(fault_gen).or_insert(msg);
    }
    shared.closed.store(true, Ordering::SeqCst);
    shared.transport.revoke_all_unified_decode_sequences();
    shared.cv.notify_all();
    let release_to = submitted
        .max(shared.ring.submitted(Ordering::SeqCst))
        .max(fault_gen);
    if release_to > 0 {
        gates.signal_error_unblock(release_to);
    }
}

fn record_terminal_progress_fault(
    shared: &ReactorShared,
    gates: &FlightGates,
    cursor: u64,
    submitted: u64,
    err: String,
) {
    let mut state = shared.state.lock().expect("decode reactor state");
    close_and_unblock_locked(shared, gates, &mut state, cursor, submitted, Some(err));
}

fn retire_landings(shared: &ReactorShared, retired: Vec<DecodeLanding>, deferred: bool) {
    if retired.is_empty() {
        return;
    }
    if let Some(bank) = shared.bank.get().and_then(Weak::upgrade) {
        for landing in retired {
            if deferred {
                bank.complete_decode_landing_deferred(landing);
            } else {
                bank.complete_decode_landing(landing);
            }
        }
    } else {
        for landing in retired {
            let _ = landing.release_transport(&shared.transport);
        }
    }
}

fn retire_completed_landings(shared: &ReactorShared, retired: Vec<DecodeLanding>) {
    retire_landings(shared, retired, true);
}

fn query_front_done(gates: &FlightGates, gen: u64) -> Result<bool, String> {
    match &gates.front_done {
        Some(front_done) => front_done
            .reached(gen)
            .map_err(|err| format!("front_done timeline query failed for gen {gen}: {err}")),
        None => Ok(true),
    }
}

fn reactor_loop(shared: Arc<ReactorShared>, gates: FlightGates) {
    reactor_loop_with(
        shared,
        gates,
        |g| {
            g.completed_gen
                .current()
                .map_err(|err| format!("completed_gen timeline query failed: {err}"))
        },
        |g, gen| {
            g.land_gate
                .signalled(gen)
                .map_err(|err| format!("land_gate signalled query failed for gen {gen}: {err}"))
        },
    );
}

fn reactor_loop_with(
    shared: Arc<ReactorShared>,
    gates: FlightGates,
    query_completed: impl FnMut(&FlightGates) -> Result<u64, String>,
    query_land_gate: impl FnMut(&FlightGates, u64) -> Result<bool, String>,
) {
    reactor_loop_with_retire(shared, gates, query_completed, query_land_gate, retire_completed_landings);
}

fn reactor_loop_with_retire(
    shared: Arc<ReactorShared>,
    gates: FlightGates,
    mut query_completed: impl FnMut(&FlightGates) -> Result<u64, String>,
    mut query_land_gate: impl FnMut(&FlightGates, u64) -> Result<bool, String>,
    mut retire: impl FnMut(&ReactorShared, Vec<DecodeLanding>),
) {
    let slot_count = shared.ring.slot_count();
    seismic_io::waited_on();
    let mut cursor: u64 = 1;
    let mut completed_u64: u64 = 0;
    let mut wait_started: Option<Instant> = None;

    // Lock-free per-layer GPU timeline tracking (zero GPU overhead).
    let mut prev_gen: u64 = 0;
    let mut prev_is_reactor: bool = false;
    let mut prev_had_file: bool = false;
    let mut prev_mode: FlightMode = FlightMode::SingleWave;
    let mut prev_sig_at: Option<Instant> = None;
    let mut prev_gate_open_at: Option<Instant> = None;
    let mut prev_completed_at: Option<Instant> = None;
    let mut self_gated_start_at: Option<Instant> = None;
    let mut last_tl_epoch: u64 = 0;

    let add_tl = |idx: usize, delta: u64| {
        if delta > 0 {
            if let Some(bank) = shared.bank.get().and_then(Weak::upgrade) {
                bank.add_decode_timeline(idx, delta);
            }
        }
    };

    loop {
        if let Some(bank) = shared.bank.get().and_then(Weak::upgrade) {
            let epoch = bank.decode_timeline_epoch();
            if epoch != last_tl_epoch {
                last_tl_epoch = epoch;
                prev_gen = 0;
                prev_sig_at = None;
                prev_gate_open_at = None;
                prev_completed_at = None;
                self_gated_start_at = None;
            }
        }
        // 1. Check GPU completion cursor (modularly unwrapping 32-bit CUDA
        //    low-word wrap) and retire any completed landings. A timeline query
        //    error is terminal: record it, wake all waiters, and stop.
        let submitted_now = shared.ring.submitted(Ordering::Acquire);
        let raw_completed = match query_completed(&gates) {
            Ok(raw) => raw,
            Err(err) => {
                record_terminal_progress_fault(&shared, &gates, cursor, submitted_now, err);
                break;
            }
        };
        completed_u64 = unwrap_completed_gen(completed_u64, raw_completed, submitted_now);
        let completed = completed_u64;

        // 0. Sample lock-free transitions for `prev_gen` (final gate open & `completed_gen`).
        if prev_gen > 0 {
            let final_gate = prev_mode.final_gate(&gates);
            if prev_is_reactor
                && prev_gate_open_at.is_none()
                && final_gate.signalled(prev_gen).unwrap_or(false)
            {
                let now = Instant::now();
                prev_gate_open_at = Some(now);
                if let Some(sig) = prev_sig_at {
                    let ns = now.saturating_duration_since(sig).as_nanos().min(u64::MAX as u128) as u64;
                    add_tl(if prev_had_file { 0 } else { 1 }, ns);
                }
            }
            if prev_completed_at.is_none() && completed >= prev_gen {
                let now = Instant::now();
                prev_completed_at = Some(now);
                if prev_is_reactor {
                    let gate_at = match prev_gate_open_at {
                        Some(t) => t,
                        None => {
                            prev_gate_open_at = Some(now);
                            if let Some(sig) = prev_sig_at {
                                let ns = now.saturating_duration_since(sig).as_nanos().min(u64::MAX as u128) as u64;
                                add_tl(if prev_had_file { 0 } else { 1 }, ns);
                            }
                            now
                        }
                    };
                    let back_ns = now.saturating_duration_since(gate_at).as_nanos().min(u64::MAX as u128) as u64;
                    add_tl(2, back_ns);
                } else if let Some(sg_start) = self_gated_start_at {
                    let sg_ns = now.saturating_duration_since(sg_start).as_nanos().min(u64::MAX as u128) as u64;
                    add_tl(4, sg_ns);
                }
            }
        }
        if completed > 0 {
            let (retired, _retiring, cursor_advanced) = {
                let mut state = shared.state.lock().expect("decode reactor state");
                state.completed_gen_observed = state.completed_gen_observed.max(completed);
                let mut batch = shared.take_completed_landings_locked(&mut state, completed);
                let retired = batch.take_landings();
                let cursor_advanced = completed >= cursor;
                if cursor_advanced {
                    cursor = completed + 1;
                    state.settled_gen = state.settled_gen.max(completed);
                    state.cancelled_gens.retain(|&g| g > completed);
                }
                if cursor_advanced || !retired.is_empty() {
                    shared.cv.notify_all();
                }
                (retired, batch, cursor_advanced)
            };
            if cursor_advanced {
                if let Some(started) = wait_started.take() {
                    shared.observe_layer_compute(started.elapsed());
                }
            }
            if !retired.is_empty() {
                shared.phase.store(5, Ordering::Release);
                retire(&shared, retired);
            }
        }

        shared.cursor_gen.store(cursor, Ordering::Release);
        let submitted = shared.ring.submitted(Ordering::Acquire);
        if cursor > submitted {
            shared.phase.store(1, Ordering::SeqCst);
            let state = shared.state.lock().expect("decode reactor state");
            if shared.closed.load(Ordering::SeqCst) {
                break;
            }
            if cursor > shared.ring.submitted(Ordering::SeqCst) {
                if state.pending_landings.is_empty() {
                    // Pure event-driven wait when idle with no pending landings:
                    // woken immediately by `commit_flight` or `Drop`.
                    let _guard = shared.cv.wait(state).expect("decode reactor state");
                } else {
                    // Retire pending landings as `completed_gen` advances,
                    // bounded by measured `t_layer_compute`.
                    let (_guard, _) = shared
                        .cv
                        .wait_timeout(state, shared.poll_quantum())
                        .expect("decode reactor state");
                }
            }
            shared.phase.store(2, Ordering::Release);
            wait_started = None;
            continue;
        }
        // Skip any reserved generation cancelled before GPU submission committed.
        {
            let mut state = shared.state.lock().expect("decode reactor state");
            if state.cancelled_gens.remove(&cursor) {
                state.settled_gen = state.settled_gen.max(cursor);
                cursor += 1;
                shared.cv.notify_all();
                wait_started = None;
                continue;
            }
        }

        // 2. Check GPU self-gate fast path first, then poll `ready_ring[slot].ready_gen` (Acquire) for `cursor`.
        shared.phase.store(2, Ordering::Release);
        let self_gated_before = match query_land_gate(&gates, cursor) {
            Ok(signalled) => signalled,
            Err(err) => {
                record_terminal_progress_fault(&shared, &gates, cursor, submitted_now, err);
                break;
            }
        };
        if self_gated_before {
            // Fast path: `routed_stage_host(cursor)` self-gated on GPU (`flags == 0`).
            if let Some(started) = wait_started.take() {
                shared.observe_layer_compute(started.elapsed());
            }
            let mut state = shared.state.lock().expect("decode reactor state");
            state.settled_gen = state.settled_gen.max(cursor);
            cursor += 1;
            shared.cv.notify_all();
            continue;
        }
        // On boundary-parked backends (Vulkan, `gates.front_done.is_some()`),
        // `routed_stage_host`'s `gl_ScopeDevice` barrier does NOT flush GPU L2
        // to host RAM; only `DecodeFront`'s trailing `SHADER_WRITE -> HOST_READ`
        // barrier + `front_done` timeline signal proves `ready_slot`,
        // `front_sources_host`, and `file` are host-visible (#663).
        let front_ready = match query_front_done(&gates, cursor) {
            Ok(ready) => ready,
            Err(err) => {
                record_terminal_progress_fault(&shared, &gates, cursor, submitted_now, err);
                break;
            }
        };
        let slot = ((cursor - 1) as usize) % slot_count;
        let ready_words = match shared.transport.decode_ready_slot_words(slot) {
            Ok(w) => w,
            Err(err) => {
                record_terminal_progress_fault(&shared, &gates, cursor, submitted_now, err);
                break;
            }
        };
        let ready_gen = if front_ready {
            let gen = ready_words.load_u64(READY_RING_READY_GEN as usize);
            std::sync::atomic::fence(Ordering::Acquire);
            gen
        } else {
            0
        };

        if front_ready && ready_gen == cursor {
            if let Some(started) = wait_started.take() {
                shared.observe_layer_compute(started.elapsed());
            }
            let wait_start = Instant::now();
            let layer = ready_words.load(READY_RING_LAYER as usize) as usize;
            let rows = ready_words.load(READY_RING_ROWS as usize) as u64;
            let sequence = ready_words.load_u64(READY_RING_SEQUENCE as usize);
            let mask_hits_back = ready_words.load(READY_RING_MASK_HITS as usize) != 0;
            let mode = FlightMode::from_mask_hits_back(mask_hits_back);
            let flags = ready_words.load(READY_RING_FLAGS as usize);
            let direct_tier = shared.ring.slot_direct_tier(slot);
            let stage_count = ready_words.load(READY_RING_STAGE_COUNT as usize);
            let needs_dma_or_file = (flags
                & ((READY_FLAG_FILE_PENDING | READY_FLAG_CE_DMA) as i32))
                != 0;
            if !needs_dma_or_file {
                let staged_n = validate_sm_stage_count(stage_count, direct_tier, layer);
                // Fast path when `routed_stage_host` already classified all
                // GPU-executed misses as VRAM hits, direct-tier zero-copy
                // reads, or SM-staged: wake the CPU site noticer if inline
                // CPU-sited experts were emitted, expose the completed
                // `DecodeFront` boundary on boundary-parked backends (Vulkan,
                // `land_gate_dev_addr == 0`) BEFORE releasing `land_gate` so
                // `Prefetch::read_rings` observes `decode_front_visible`
                // strictly before any subsequent layer can enter, then open
                // this mode's gate(s) with zero DMA — propagating any gate
                // signal error as a terminal flight error.
                let cpu_sited = (flags & (READY_FLAG_CPU_SITED as i32)) != 0;
                if cpu_sited || gates.land_gate_dev_addr == 0 {
                    if let Some(bank) = shared.bank.get().and_then(Weak::upgrade) {
                        if cpu_sited {
                            bank.wake_site_noticer();
                        }
                        if gates.land_gate_dev_addr == 0 {
                            bank.mark_decode_front_visible_if_kept(layer, sequence);
                        }
                    }
                }
                if let Err(err) = mode.signal_zero_dma(&gates, cursor) {
                    shared
                        .transport
                        .clear_unified_decode_sequence(layer, sequence);
                    gates.signal_error_unblock(cursor);
                    let mut state = shared.state.lock().expect("decode reactor state");
                    state.errors.entry(cursor).or_insert(err);
                    state.settled_gen = state.settled_gen.max(cursor);
                    cursor += 1;
                    shared.cv.notify_all();
                    continue;
                }
                let now = Instant::now();
                add_tl(8, 1);
                add_tl(9, staged_n);
                self_gated_start_at = if layer == 0 {
                    if let Some(t_comp) = prev_completed_at {
                        let gap_ns = now.saturating_duration_since(t_comp).as_nanos().min(u64::MAX as u128) as u64;
                        add_tl(5, gap_ns);
                    }
                    Some(now)
                } else {
                    Some(prev_completed_at.unwrap_or(now))
                };
                prev_gen = cursor;
                prev_is_reactor = false;
                prev_had_file = false;
                prev_mode = mode;
                prev_sig_at = None;
                prev_gate_open_at = Some(now);
                prev_completed_at = None;
                let mut state = shared.state.lock().expect("decode reactor state");
                state.settled_gen = state.settled_gen.max(cursor);
                cursor += 1;
                shared.cv.notify_all();
                continue;
            }
            assert_eq!(
                stage_count, 0,
                "HOST_WORK flight (flags={flags:#x}) published non-zero SM stage_count ({stage_count}) on layer {layer}"
            );
            let had_file = (flags & (READY_FLAG_FILE_PENDING as i32)) != 0;
            if let Some(t_comp) = prev_completed_at {
                let gap_ns = wait_start.saturating_duration_since(t_comp).as_nanos().min(u64::MAX as u128) as u64;
                if layer == 0 {
                    add_tl(5, gap_ns);
                } else {
                    add_tl(3, gap_ns);
                }
            }
            add_tl(if had_file { 6 } else { 7 }, 1);

            // Harvest any completed prior landings to fold into this layer's residency lock.
            match query_completed(&gates) {
                Ok(raw_completed) => {
                    let submitted_now = shared.ring.submitted(Ordering::Acquire);
                    completed_u64 = unwrap_completed_gen(completed_u64, raw_completed, submitted_now);
                }
                Err(err) => {
                    record_terminal_progress_fault(&shared, &gates, cursor, submitted_now, err);
                    break;
                }
            }
            let done_now = completed_u64;
            let host_sig_at = std::cell::Cell::new(None::<Instant>);
            let sig_done_at = std::cell::Cell::new(None::<Instant>);
            let outcome: Result<DecodeLanding, String> = (|| {
                let bank = shared
                    .bank
                    .get()
                    .and_then(Weak::upgrade)
                    .ok_or_else(|| "decode reactor bank dropped while flight active".to_string())?;
                let prev_landings = {
                    let mut state = shared.state.lock().expect("decode reactor state");
                    state.completed_gen_observed = state.completed_gen_observed.max(done_now);
                    shared.take_completed_landings_locked(&mut state, done_now)
                };
                shared.phase.store(3, Ordering::Release);
                let landing = bank.land_decode_misses_unified(
                    layer,
                    sequence,
                    rows,
                    prev_landings,
                    mask_hits_back,
                    direct_tier,
                    slot,
                    |has_own_dma, joined_syncs| {
                        shared.phase.store(4, Ordering::Release);
                        let res = bank.transport().signal_decode_gate(
                            &gates.land_gate,
                            cursor,
                            has_own_dma,
                            joined_syncs,
                        );
                        let now = Instant::now();
                        host_sig_at.set(Some(now));
                        if mode.completes_host_wait_on_wave1() {
                            sig_done_at.set(Some(now));
                            bank.record_dma_host_wait(wait_start.elapsed());
                        }
                        res
                    },
                    || {
                        mode.wait_wave1_release(&gates, cursor, shared.spin_budget(), || {
                            shared.closed.load(Ordering::Acquire) || shared.transport.is_ended()
                        })
                    },
                    |has_own_dma, joined_syncs| {
                        shared.phase.store(4, Ordering::Release);
                        let res = bank.transport().signal_decode_gate(
                            &gates.file_gate,
                            cursor,
                            has_own_dma,
                            joined_syncs,
                        );
                        let now = Instant::now();
                        sig_done_at.set(Some(now));
                        if had_file {
                            if let Some(h_at) = host_sig_at.get() {
                                let overlap_us = now.saturating_duration_since(h_at).as_micros();
                                tracing::trace!(
                                    layer,
                                    sequence,
                                    gen = cursor,
                                    overlap_window_us = overlap_us,
                                    "chunked DecodeBack_Host overlapped with Phase-B NVMe+H2D"
                                );
                            }
                        }
                        bank.record_dma_host_wait(wait_start.elapsed());
                        res
                    },
                )?;
                Ok(landing)
            })();

            let mut state = shared.state.lock().expect("decode reactor state");
            match outcome {
                Ok(landing) => {
                    state.pending_landings.push_back((cursor, landing));
                }
                Err(err) => {
                    // Drop any staged `RawFileEntry` holds so `StagingPool`
                    // slots are never trapped on a faulted flight, and always
                    // raise BOTH `land_gate` and `file_gate` so
                    // `DecodeBack_Host` and `DecodeBack_File` on the GPU compute
                    // stream never deadlock on `WAIT_VALUE_32`.
                    shared
                        .transport
                        .clear_unified_decode_sequence(layer, sequence);
                    gates.signal_error_unblock(cursor);
                    state.errors.entry(cursor).or_insert(err);
                }
            }
            state.settled_gen = state.settled_gen.max(cursor);
            prev_gen = cursor;
            prev_is_reactor = true;
            prev_had_file = had_file;
            prev_mode = mode;
            prev_sig_at = sig_done_at.get().or_else(|| Some(Instant::now()));
            prev_gate_open_at = None;
            prev_completed_at = None;
            cursor += 1;
            shared.cv.notify_all();
        } else {
            let self_gated_after = match query_land_gate(&gates, cursor) {
                Ok(signalled) => signalled,
                Err(err) => {
                    record_terminal_progress_fault(&shared, &gates, cursor, submitted_now, err);
                    break;
                }
            };
            if self_gated_after {
                // Fast path: `routed_stage_host(cursor)` self-gated on GPU (`flags == 0`).
                if let Some(started) = wait_started.take() {
                    shared.observe_layer_compute(started.elapsed());
                }
                let now = Instant::now();
                let layer = ready_words.load(READY_RING_LAYER as usize) as usize;
                let mode = FlightMode::from_mask_hits_back(
                    ready_words.load(READY_RING_MASK_HITS as usize) != 0,
                );
                // `s_flags == 0` skips mirroring `front_sources` to
                // `front_sources_host`, so never read stale host-mirror words here.
                add_tl(8, 1);
                self_gated_start_at = if layer == 0 {
                    if let Some(t_comp) = prev_completed_at {
                        let gap_ns = now.saturating_duration_since(t_comp).as_nanos().min(u64::MAX as u128) as u64;
                        add_tl(5, gap_ns);
                    }
                    Some(now)
                } else {
                    Some(prev_completed_at.unwrap_or(now))
                };
                prev_gen = cursor;
                prev_is_reactor = false;
                prev_had_file = false;
                prev_mode = mode;
                prev_sig_at = None;
                prev_gate_open_at = Some(now);
                prev_completed_at = None;
                let mut state = shared.state.lock().expect("decode reactor state");
                state.settled_gen = state.settled_gen.max(cursor);
                cursor += 1;
                shared.cv.notify_all();
            } else {
                // Either `routed_stage_host(cursor)` has not finished yet, or it
                // self-gated (`flags == 0`) and `DecodeBack(cursor)` is running.
                // Adaptive wait bounded by measured `t_layer_compute`, with
                // lock-free shutdown check on the hot path.
                if shared.closed.load(Ordering::Acquire) {
                    break;
                }
                let started = *wait_started.get_or_insert_with(Instant::now);
                let elapsed = started.elapsed();
                if elapsed < shared.spin_budget() {
                    std::hint::spin_loop();
                } else {
                    let state = shared.state.lock().expect("decode reactor state");
                    if shared.closed.load(Ordering::Acquire) {
                        break;
                    }
                    let (_guard, _) = shared
                        .cv
                        .wait_timeout(state, shared.poll_quantum())
                        .expect("decode reactor state");
                }
            }
        }
    }
}

/// Validate `READY_RING_STAGE_COUNT` published by `routed_stage_host` on a
/// zero-DMA flight:
/// - Under `direct_tier`, host-RAM misses are read zero-copy directly from
///   mapped `tier_*`, so `stage_count` must be `0`.
/// - Under SM staging (`!direct_tier`), `stage_count` must lie within
///   `0..=DECODE_STAGE_SLOTS_MAX`.
fn validate_sm_stage_count(stage_count: i32, direct_tier: bool, layer: usize) -> u64 {
    const CAP: i32 = perchcore_cost_model::DECODE_STAGE_SLOTS_MAX as i32;
    assert!(
        !direct_tier || stage_count == 0,
        "direct-tier flight published non-zero SM stage_count ({stage_count}) on layer {layer}"
    );
    assert!(
        (0..=CAP).contains(&stage_count),
        "SM host-RAM stage_count ({stage_count}) out of bounds 0..={CAP} on layer {layer}"
    );
    stage_count as u64
}
