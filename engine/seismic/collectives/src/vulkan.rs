//! Vulkan and cross-backend (`CUDA + Vulkan`) `HostStaged` collective group.
//!
//! One unified host-visible coherent staging ring (`HostStagedCollectiveGroup`)
//! serves both homogeneous `P >= 2` Vulkan GPUs and mixed-vendor `CUDA + Vulkan`
//! rigs with zero extra abstractions:
//!
//! - **Device-local `TransferSync`:** Each participant owns only its own
//!   device-local transfer synchronization (Vulkan `VK_KHR_timeline_semaphore` /
//!   `TransferQueue` or CUDA `PeerStream` + `PeerEvent`). Cross-device arrival,
//!   deterministic FP32 rank-order reduction, and all-participant drain live
//!   strictly in [`HostStagedCollectiveGroup`].
//! - **Sealed flight layout & cancel safety:** Backed by [`CollectiveRing`],
//!   guaranteeing all `P` ranks share identical `(ordinal, dtype, count, steps)`,
//!   cancelled staged flights never advance hardware epochs, and a ring slot is
//!   released only after every participant drains.
//! - **Cyclic `u32` epoch rollover:** 64-byte-aligned per-rank atomic epoch
//!   words wrap cleanly across `u32::MAX -> 0` under [`cyclic_geq`].
//! - **`P == 1` zero overhead:** Single-rank Vulkan or cross-backend requests
//!   collapse directly to [`crate::CollectiveGroup::Local`] with zero staging
//!   buffers, zero waits, zero host threads, and zero graph nodes.

use crate::dtype::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits_rn, f32_to_f16_bits_rn,
    reduce_allreduce_sum_into, CollectiveDType,
};
use crate::group::{
    CollectiveError, CollectiveTransport, HostSyncMode, ReduceWriteMode, LOW_LATENCY_THRESHOLD_BYTES,
};
use crate::ring::{
    cyclic_geq, CollectiveRing, CommittedFlight, StagedFlight, DEFAULT_RING_SLOTS,
};
use seismic_cuda::peer::{PeerContext, PeerEvent, PeerStream};
use seismic_topology::BackendName;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU32, Ordering};

/// Ping-pong sub-buffers per ring slot so multi-step recorded replays
/// (`steps_per_graph > 1`) alternate cleanly without extra host barriers.
const PING_PONG_SUBSLOTS: usize = 2;

/// Configuration for a `P >= 2` Vulkan or cross-backend `HostStaged`
/// [`crate::CollectiveGroup`].
#[derive(Clone, Debug)]
pub struct HostStagedConfig {
    /// Maximum low-latency decode payload per collective in bytes (default 128 KB).
    pub max_decode_bytes: usize,
    /// Number of pipelined ring slots (default 4).
    pub ring_slots: usize,
    /// Initial epoch word value (default 0; set near `u32::MAX` to test rollover).
    pub initial_epoch: u32,
}

impl HostStagedConfig {
    /// Default configuration (`128 KB` decode staging, 4 ring slots, epoch 0).
    pub const fn new() -> Self {
        Self {
            max_decode_bytes: LOW_LATENCY_THRESHOLD_BYTES,
            ring_slots: DEFAULT_RING_SLOTS,
            initial_epoch: 0,
        }
    }
}

impl Default for HostStagedConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Static identity and backend metadata for one participant in a
/// [`HostStagedCollectiveGroup`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HostStagedParticipantInfo {
    /// Backend executing this participant (`BackendName::Vulkan` or `BackendName::Cuda`).
    pub backend: BackendName,
    /// Stable per-backend device identifier (e.g. Vulkan UUID hex or CUDA ordinal).
    pub device_id: String,
    /// Whether this participant synchronizes via Vulkan `VK_KHR_timeline_semaphore`.
    pub uses_timeline_semaphore: bool,
}

impl HostStagedParticipantInfo {
    /// Construct a Vulkan participant descriptor (timeline-semaphore synced).
    pub fn vulkan(device_id: impl Into<String>) -> Self {
        Self {
            backend: BackendName::Vulkan,
            device_id: device_id.into(),
            uses_timeline_semaphore: true,
        }
    }

    /// Construct a CUDA participant descriptor (stream/event synced).
    pub fn cuda(device_id: impl Into<String>) -> Self {
        Self {
            backend: BackendName::Cuda,
            device_id: device_id.into(),
            uses_timeline_semaphore: false,
        }
    }

    /// Construct a Metal participant descriptor.
    pub fn metal(device_id: impl Into<String>) -> Self {
        Self {
            backend: BackendName::Metal,
            device_id: device_id.into(),
            uses_timeline_semaphore: false,
        }
    }

    /// Construct a CPU participant descriptor.
    pub fn cpu(device_id: impl Into<String>) -> Self {
        Self {
            backend: BackendName::Cpu,
            device_id: device_id.into(),
            uses_timeline_semaphore: false,
        }
    }

    /// Construct a participant descriptor for any [`BackendName`].
    pub fn for_backend(backend: BackendName, device_id: impl Into<String>) -> Self {
        match backend {
            BackendName::Vulkan => Self::vulkan(device_id),
            BackendName::Cuda => Self::cuda(device_id),
            BackendName::Metal => Self::metal(device_id),
            BackendName::Cpu => Self::cpu(device_id),
        }
    }
}

/// Device-local transfer endpoint participating in a shared host-visible
/// coherent staging collective.
///
/// Implementations own only device-local transfer synchronization (e.g. Vulkan
/// `TransferQueue` + `VK_KHR_timeline_semaphore` or CUDA `PeerStream` +
/// `PeerEvent`); cross-device ordering and drain ownership belong solely to
/// [`HostStagedCollectiveGroup`].
pub trait HostStagedEndpoint: Send {
    /// Static participant identity and backend metadata.
    fn info(&self) -> &HostStagedParticipantInfo;

    /// Copy `host_dst.len()` bytes from this rank's `device_buffer` into the
    /// shared host-visible staging slice `host_dst` for `(slot, sub)` at
    /// `epoch`, ensuring host visibility before returning.
    fn gather_to_host(
        &mut self,
        slot: usize,
        sub: usize,
        epoch: u32,
        device_buffer: u64,
        host_dst: &mut [u8],
    ) -> Result<(), CollectiveError>;

    /// Copy the reduced payload `host_src` back into this rank's `device_buffer`
    /// for `(slot, sub)` at `epoch`. May enqueue asynchronously; completion is
    /// guaranteed once [`Self::drain_slot`] returns for `slot`.
    fn scatter_from_host(
        &mut self,
        slot: usize,
        sub: usize,
        epoch: u32,
        host_src: &[u8],
        device_buffer: u64,
    ) -> Result<(), CollectiveError>;

    /// Wait until all queued work for `slot` (up to `epoch`) has retired on
    /// this device so the shared staging slice can safely be reused.
    fn drain_slot(&mut self, slot: usize, epoch: u32) -> Result<(), CollectiveError>;
}

/// Outcome of a Vulkan transfer submission attempt, distinguishing definite
/// pre-submission failure from an uncertain submission where GPU DMA may have
/// been enqueued against host staging memory.
#[derive(Debug)]
pub enum VulkanSubmitError {
    /// Failed before `vkQueueSubmit2`; no GPU transfer was submitted and no
    /// host staging memory can be accessed by the device.
    NotSubmitted(CollectiveError),
    /// Submission status is uncertain (e.g. `vkQueueSubmit2` error or device
    /// loss); GPU DMA may still access host staging memory, so quiescence
    /// cannot be proven and the slot must be quarantined.
    Uncertain(CollectiveError),
}

impl VulkanSubmitError {
    /// Extract the underlying [`CollectiveError`].
    pub fn into_collective_error(self) -> CollectiveError {
        match self {
            Self::NotSubmitted(err) | Self::Uncertain(err) => err,
        }
    }
}

/// Device-local Vulkan staging + `VK_KHR_timeline_semaphore` bridge.
///
/// Implemented by `seismic-vulkan` callers on Linux/Windows to plug a Vulkan
/// `Device` / `TransferQueue` (and optional secondary-command-buffer replay)
/// into [`VulkanTimelineEndpoint`] without coupling `seismic-collectives` to
/// Vulkan shader compilation crates.
pub trait VulkanHostStagedBridge: Send {
    /// Stable Vulkan device identifier (e.g. physical device UUID hex).
    fn device_id(&self) -> &str;

    /// Enqueue a copy of `host_dst.len()` bytes from `device_buffer` into
    /// `host_dst` via the device's host-visible coherent staging path,
    /// signalling `timeline_value` upon completion.
    ///
    /// Returns [`VulkanSubmitError::NotSubmitted`] only if the failure occurred
    /// strictly before queue submission; otherwise returns
    /// [`VulkanSubmitError::Uncertain`].
    fn stage_from_device(
        &mut self,
        slot: usize,
        sub: usize,
        device_buffer: u64,
        host_dst: &mut [u8],
        timeline_value: u64,
    ) -> Result<(), VulkanSubmitError>;

    /// Enqueue a copy of `host_src` into `device_buffer` via the device's
    /// host-visible coherent staging path, signalling `timeline_value` on the
    /// device-local timeline semaphore upon completion.
    ///
    /// Returns [`VulkanSubmitError::NotSubmitted`] only if the failure occurred
    /// strictly before queue submission; otherwise returns
    /// [`VulkanSubmitError::Uncertain`].
    fn scatter_to_device(
        &mut self,
        slot: usize,
        sub: usize,
        host_src: &[u8],
        device_buffer: u64,
        timeline_value: u64,
    ) -> Result<(), VulkanSubmitError>;

    /// Wait on the device-local `VK_KHR_timeline_semaphore` until it reaches
    /// at least `timeline_value`.
    fn wait_timeline(&mut self, timeline_value: u64) -> Result<(), CollectiveError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotTimelineState {
    Idle,
    Pending(u64),
    Uncertain,
}

/// Vulkan [`HostStagedEndpoint`] that tracks monotonic `VK_KHR_timeline_semaphore`
/// values per ring slot for both gather and scatter transfers so
/// [`HostStagedEndpoint::drain_slot`] never releases a staging slot before the
/// device's timeline semaphore has reached its pending value.
pub struct VulkanTimelineEndpoint<B: VulkanHostStagedBridge> {
    info: HostStagedParticipantInfo,
    bridge: B,
    next_timeline: u64,
    slot_timeline: Vec<SlotTimelineState>,
}

impl<B: VulkanHostStagedBridge> VulkanTimelineEndpoint<B> {
    /// Wrap a [`VulkanHostStagedBridge`] for a collective with `ring_slots` slots.
    pub fn new(bridge: B, ring_slots: usize) -> Self {
        let info = HostStagedParticipantInfo::vulkan(bridge.device_id().to_owned());
        Self {
            info,
            bridge,
            next_timeline: 1,
            slot_timeline: vec![SlotTimelineState::Idle; ring_slots.max(1)],
        }
    }

    /// Access the underlying Vulkan bridge.
    pub fn bridge(&self) -> &B {
        &self.bridge
    }

    /// Mutable access to the underlying Vulkan bridge.
    pub fn bridge_mut(&mut self) -> &mut B {
        &mut self.bridge
    }

    fn alloc_timeline(&mut self) -> u64 {
        let value = self.next_timeline;
        self.next_timeline = self
            .next_timeline
            .checked_add(1)
            .expect("64-bit Vulkan timeline semaphore counter cannot overflow");
        value
    }

    fn set_slot_state(&mut self, slot: usize, state: SlotTimelineState) {
        if slot >= self.slot_timeline.len() {
            self.slot_timeline.resize(slot + 1, SlotTimelineState::Idle);
        }
        self.slot_timeline[slot] = state;
    }

    fn slot_state(&self, slot: usize) -> SlotTimelineState {
        self.slot_timeline
            .get(slot)
            .copied()
            .unwrap_or(SlotTimelineState::Idle)
    }
}

impl<B: VulkanHostStagedBridge> HostStagedEndpoint for VulkanTimelineEndpoint<B> {
    fn info(&self) -> &HostStagedParticipantInfo {
        &self.info
    }

    fn gather_to_host(
        &mut self,
        slot: usize,
        sub: usize,
        _epoch: u32,
        device_buffer: u64,
        host_dst: &mut [u8],
    ) -> Result<(), CollectiveError> {
        let value = self.alloc_timeline();
        match self
            .bridge
            .stage_from_device(slot, sub, device_buffer, host_dst, value)
        {
            Ok(()) => {
                // Record the pending timeline value BEFORE waiting so a failed
                // wait still leaves the exact pending gather drainable.
                self.set_slot_state(slot, SlotTimelineState::Pending(value));
                self.bridge.wait_timeline(value)?;
                self.set_slot_state(slot, SlotTimelineState::Idle);
                Ok(())
            }
            Err(VulkanSubmitError::NotSubmitted(err)) => Err(err),
            Err(VulkanSubmitError::Uncertain(err)) => {
                self.set_slot_state(slot, SlotTimelineState::Uncertain);
                Err(err)
            }
        }
    }

    fn scatter_from_host(
        &mut self,
        slot: usize,
        sub: usize,
        _epoch: u32,
        host_src: &[u8],
        device_buffer: u64,
    ) -> Result<(), CollectiveError> {
        let value = self.alloc_timeline();
        match self
            .bridge
            .scatter_to_device(slot, sub, host_src, device_buffer, value)
        {
            Ok(()) => {
                self.set_slot_state(slot, SlotTimelineState::Pending(value));
                Ok(())
            }
            Err(VulkanSubmitError::NotSubmitted(err)) => Err(err),
            Err(VulkanSubmitError::Uncertain(err)) => {
                self.set_slot_state(slot, SlotTimelineState::Uncertain);
                Err(err)
            }
        }
    }

    fn drain_slot(&mut self, slot: usize, _epoch: u32) -> Result<(), CollectiveError> {
        match self.slot_state(slot) {
            SlotTimelineState::Idle => Ok(()),
            SlotTimelineState::Pending(target) => {
                self.bridge.wait_timeline(target)?;
                self.set_slot_state(slot, SlotTimelineState::Idle);
                Ok(())
            }
            SlotTimelineState::Uncertain => Err(CollectiveError::Backend(format!(
                "vulkan slot {slot} submission status uncertain; quiescence cannot be proven"
            ))),
        }
    }
}

/// CUDA [`HostStagedEndpoint`] enabling mixed-backend (`CUDA + Vulkan`)
/// `AllReduce(SUM)` over the exact same shared host-pinned staging ring.
pub struct CudaHostStagedEndpoint {
    info: HostStagedParticipantInfo,
    context: PeerContext,
    stream: PeerStream,
    gather_event: PeerEvent,
    done_events: Vec<PeerEvent>,
    /// Set whenever an async copy (`DtoH` or `HtoD`) was enqueued on `stream`
    /// but the subsequent event record/wait failed, forcing `drain_slot` to
    /// synchronize the entire stream instead of trusting an unrecorded event.
    slot_needs_stream_sync: Vec<bool>,
}

impl CudaHostStagedEndpoint {
    /// Open a CUDA endpoint on device `ordinal` for a collective with
    /// `ring_slots` ring slots.
    pub fn new(ordinal: u32, ring_slots: usize) -> Result<Self, CollectiveError> {
        let context = PeerContext::retain(ordinal)?;
        let stream = context.create_stream()?;
        let gather_event = context.create_event(false)?;
        let slots = ring_slots.max(1);
        let mut done_events = Vec::with_capacity(slots);
        for _ in 0..slots {
            done_events.push(context.create_event(false)?);
        }
        Ok(Self {
            info: HostStagedParticipantInfo::cuda(format!("cuda:{ordinal}")),
            context,
            stream,
            gather_event,
            done_events,
            slot_needs_stream_sync: vec![false; slots],
        })
    }

    /// Underlying CUDA peer context.
    pub fn context(&self) -> &PeerContext {
        &self.context
    }

    /// Underlying CUDA stream.
    pub fn stream(&self) -> &PeerStream {
        &self.stream
    }

    fn ensure_done_event(&mut self, slot: usize) -> Result<(), CollectiveError> {
        while self.done_events.len() <= slot {
            self.done_events.push(self.context.create_event(false)?);
            self.slot_needs_stream_sync.push(false);
        }
        Ok(())
    }
}

impl HostStagedEndpoint for CudaHostStagedEndpoint {
    fn info(&self) -> &HostStagedParticipantInfo {
        &self.info
    }

    fn gather_to_host(
        &mut self,
        slot: usize,
        _sub: usize,
        _epoch: u32,
        device_buffer: u64,
        host_dst: &mut [u8],
    ) -> Result<(), CollectiveError> {
        if host_dst.is_empty() {
            return Ok(());
        }
        self.ensure_done_event(slot)?;
        unsafe {
            self.context.memcpy_dtoh_async(
                host_dst.as_mut_ptr(),
                device_buffer,
                host_dst.len(),
                &self.stream,
            )?;
        }
        if let Err(err) = self
            .context
            .event_record(&self.gather_event, &self.stream)
            .and_then(|()| self.context.event_synchronize(&self.gather_event))
        {
            self.slot_needs_stream_sync[slot] = true;
            return Err(err.into());
        }
        Ok(())
    }

    fn scatter_from_host(
        &mut self,
        slot: usize,
        _sub: usize,
        _epoch: u32,
        host_src: &[u8],
        device_buffer: u64,
    ) -> Result<(), CollectiveError> {
        self.ensure_done_event(slot)?;
        if !host_src.is_empty() {
            unsafe {
                self.context.memcpy_htod_async(
                    device_buffer,
                    host_src.as_ptr(),
                    host_src.len(),
                    &self.stream,
                )?;
            }
        }
        if let Err(err) = self
            .context
            .event_record(&self.done_events[slot], &self.stream)
        {
            // HtoD may already be queued on `self.stream`; force full stream
            // sync on drain so staging is never released while DMA is active.
            self.slot_needs_stream_sync[slot] = true;
            return Err(err.into());
        }
        Ok(())
    }

    fn drain_slot(&mut self, slot: usize, _epoch: u32) -> Result<(), CollectiveError> {
        if self.slot_needs_stream_sync.get(slot).copied().unwrap_or(false) {
            self.context.stream_synchronize(&self.stream)?;
            self.slot_needs_stream_sync[slot] = false;
            return Ok(());
        }
        if let Some(event) = self.done_events.get(slot) {
            self.context.event_synchronize(event)?;
        }
        Ok(())
    }
}

/// 64-byte-aligned atomic epoch word preventing false sharing between ranks.
#[repr(align(64))]
struct CacheLineEpoch(AtomicU32);

impl CacheLineEpoch {
    fn new(value: u32) -> Self {
        Self(AtomicU32::new(value))
    }

    fn store(&self, value: u32) {
        self.0.store(value, Ordering::Release);
    }

    fn load(&self) -> u32 {
        self.0.load(Ordering::Acquire)
    }
}

/// Per-slot host-visible coherent staging backing buffers. Held per slot so
/// a quarantined slot whose device quiescence cannot be proven on [`Drop`] can
/// be individually retained (`std::mem::forget`) without leaking idle slots.
struct SlotStagingBuffer {
    /// Per-rank staging slices for this slot: `[sub][rank][..slot_stride_bytes]`.
    rank_stage: Vec<u8>,
    /// Reduced output slices for this slot: `[sub][..slot_stride_bytes]`.
    reduced_stage: Vec<u8>,
}

impl SlotStagingBuffer {
    fn new(ranks: usize, slot_stride_bytes: usize) -> Self {
        Self {
            rank_stage: vec![0u8; PING_PONG_SUBSLOTS * ranks * slot_stride_bytes],
            reduced_stage: vec![0u8; PING_PONG_SUBSLOTS * slot_stride_bytes],
        }
    }

    fn empty() -> Self {
        Self {
            rank_stage: Vec::new(),
            reduced_stage: Vec::new(),
        }
    }

    fn resize(&mut self, ranks: usize, new_stride: usize) {
        self.rank_stage
            .resize(PING_PONG_SUBSLOTS * ranks * new_stride, 0);
        self.reduced_stage
            .resize(PING_PONG_SUBSLOTS * new_stride, 0);
    }
}

/// Shared host-visible coherent staging ring + 64B-aligned cyclic `u32` epoch
/// words shared by all `P` participants in a [`HostStagedCollectiveGroup`].
struct HostStagingRing {
    ranks: usize,
    slot_stride_bytes: usize,
    /// Per-slot staging backing buffers (`len == ring_slots`).
    slots: Vec<SlotStagingBuffer>,
    /// Per-rank 64B-aligned epoch flags: `[slot][sub][rank]`.
    epoch_flags: Vec<CacheLineEpoch>,
}

impl HostStagingRing {
    fn new(ring_slots: usize, ranks: usize, max_decode_bytes: usize, initial_epoch: u32) -> Self {
        let slot_stride_bytes = align_up(max_decode_bytes.max(64), 64);
        let slots = (0..ring_slots)
            .map(|_| SlotStagingBuffer::new(ranks, slot_stride_bytes))
            .collect();
        let flag_count = ring_slots * PING_PONG_SUBSLOTS * ranks;
        let epoch_flags = (0..flag_count)
            .map(|_| CacheLineEpoch::new(initial_epoch))
            .collect();
        Self {
            ranks,
            slot_stride_bytes,
            slots,
            epoch_flags,
        }
    }

    fn ensure_capacity(&mut self, payload_bytes: usize) {
        if payload_bytes <= self.slot_stride_bytes {
            return;
        }
        let new_stride = align_up(payload_bytes, 4096);
        self.slot_stride_bytes = new_stride;
        for slot in &mut self.slots {
            slot.resize(self.ranks, new_stride);
        }
    }

    /// Permanently retain (leak) `slot`'s staging backing buffer so host memory
    /// is never freed while GPU DMA may still access it.
    fn retain_slot_backing(&mut self, slot: usize) {
        if let Some(entry) = self.slots.get_mut(slot) {
            let leaked = std::mem::replace(entry, SlotStagingBuffer::empty());
            std::mem::forget(leaked);
        }
    }

    fn rank_slice_offset(&self, sub: usize, rank: usize) -> usize {
        (sub * self.ranks + rank) * self.slot_stride_bytes
    }

    fn reduced_slice_offset(&self, sub: usize) -> usize {
        sub * self.slot_stride_bytes
    }

    fn flag_index(&self, slot: usize, sub: usize, rank: usize) -> usize {
        (slot * PING_PONG_SUBSLOTS + sub) * self.ranks + rank
    }

    fn rank_slice_mut(&mut self, slot: usize, sub: usize, rank: usize, len: usize) -> &mut [u8] {
        let off = self.rank_slice_offset(sub, rank);
        &mut self.slots[slot].rank_stage[off..off + len]
    }

    fn publish_epoch(&self, slot: usize, sub: usize, rank: usize, epoch: u32) {
        let idx = self.flag_index(slot, sub, rank);
        self.epoch_flags[idx].store(epoch);
    }

    fn all_ranks_reached(&self, slot: usize, sub: usize, epoch: u32) -> bool {
        (0..self.ranks).all(|rank| {
            let idx = self.flag_index(slot, sub, rank);
            cyclic_geq(self.epoch_flags[idx].load(), epoch)
        })
    }

    /// Deterministically reduce `rank_stage[slot][sub][0..P]` in FP32 rank
    /// order `0..P-1` into `reduced_stage[slot][sub][..payload_bytes]` and
    /// return the reduced slice.
    fn reduce_slot_in_rank_order(
        &mut self,
        slot: usize,
        sub: usize,
        dtype: CollectiveDType,
        payload_bytes: usize,
    ) -> &[u8] {
        let base_off = self.rank_slice_offset(sub, 0);
        let stride = self.slot_stride_bytes;
        let ranks = self.ranks;
        let reduced_off = self.reduced_slice_offset(sub);
        let slot_buf = &mut self.slots[slot];

        let inputs: Vec<&[u8]> = (0..ranks)
            .map(|rank| {
                let off = base_off + rank * stride;
                &slot_buf.rank_stage[off..off + payload_bytes]
            })
            .collect();
        let out = &mut slot_buf.reduced_stage[reduced_off..reduced_off + payload_bytes];
        reduce_allreduce_sum_into(dtype, &inputs, out);
        &slot_buf.reduced_stage[reduced_off..reduced_off + payload_bytes]
    }
}

/// Sealed replay descriptor for repeated low-latency decode `AllReduce(SUM)`
/// steps over a [`HostStagedCollectiveGroup`] (corresponding to Vulkan
/// secondary-command-buffer replay and mixed `CUDA + Vulkan` replay).
#[derive(Clone, Debug)]
pub struct HostStagedCollectiveGraph {
    ranks: usize,
    dtype: CollectiveDType,
    count: usize,
    payload_bytes: usize,
    device_ptrs: Vec<u64>,
    steps_per_graph: u32,
    nodes_per_rank: usize,
}

impl HostStagedCollectiveGraph {
    /// Number of logical collective ops per rank per replay (`3 * steps_per_graph`:
    /// stage-to-host, epoch barrier + FP32 rank-order reduce, scatter-to-device).
    pub fn nodes_per_rank(&self) -> usize {
        self.nodes_per_rank
    }

    /// Number of `AllReduce(SUM)` steps executed per launch.
    pub fn steps_per_graph(&self) -> u32 {
        self.steps_per_graph
    }
}

/// Validate a slice of `HostStagedEndpoint` participants before constructing a
/// collective group.
pub(crate) fn validate_participants(
    endpoints: &[Box<dyn HostStagedEndpoint>],
    require_vulkan_only: bool,
) -> Result<(), CollectiveError> {
    let mut seen = BTreeSet::new();
    for (rank, ep) in endpoints.iter().enumerate() {
        let info = ep.info();
        if info.device_id.trim().is_empty() {
            return Err(CollectiveError::InvalidParticipant(format!(
                "rank {rank} has empty device_id"
            )));
        }
        if require_vulkan_only && info.backend != BackendName::Vulkan {
            return Err(CollectiveError::InvalidParticipant(format!(
                "rank {rank} ({}) uses unsupported backend {:?} (expected Vulkan)",
                info.device_id, info.backend
            )));
        }
        let key = (info.backend, info.device_id.clone());
        if !seen.insert(key) {
            return Err(CollectiveError::DuplicateParticipant {
                backend: info.backend,
                device_id: info.device_id.clone(),
            });
        }
    }
    Ok(())
}

/// Native `P >= 2` Vulkan and cross-backend (`CUDA + Vulkan`) `HostStaged`
/// collective group.
pub struct HostStagedCollectiveGroup {
    endpoints: Vec<Box<dyn HostStagedEndpoint>>,
    ring: CollectiveRing,
    staging: HostStagingRing,
    max_decode_bytes: usize,
    slot_flights: Vec<Option<CommittedFlight>>,
    slot_drained_mask: Vec<u64>,
    /// Slots permanently quarantined after a drain failure: never marked
    /// drained, never reused, and blocking staging reallocation while any
    /// GPU DMA could still access host staging memory.
    slot_quarantined: Vec<bool>,
}

impl HostStagedCollectiveGroup {
    /// Construct a `P >= 2` cross-backend `HostStaged` collective group
    /// supporting any ordered mix of `Vulkan` and `CUDA` endpoints.
    pub fn new(
        config: HostStagedConfig,
        endpoints: Vec<Box<dyn HostStagedEndpoint>>,
    ) -> Result<Self, CollectiveError> {
        Self::new_inner(config, endpoints, false)
    }

    /// Construct a `P >= 2` Vulkan-only `HostStaged` collective group,
    /// rejecting any non-Vulkan participant.
    pub fn vulkan_only(
        config: HostStagedConfig,
        endpoints: Vec<Box<dyn HostStagedEndpoint>>,
    ) -> Result<Self, CollectiveError> {
        Self::new_inner(config, endpoints, true)
    }

    fn new_inner(
        config: HostStagedConfig,
        endpoints: Vec<Box<dyn HostStagedEndpoint>>,
        require_vulkan_only: bool,
    ) -> Result<Self, CollectiveError> {
        validate_participants(&endpoints, require_vulkan_only)?;
        let ranks = endpoints.len();
        let ring = CollectiveRing::with_initial_epoch(
            ranks,
            config.ring_slots,
            config.initial_epoch,
        )?;
        let staging = HostStagingRing::new(
            config.ring_slots,
            ranks,
            config.max_decode_bytes,
            config.initial_epoch,
        );
        Ok(Self {
            endpoints,
            ring,
            staging,
            max_decode_bytes: config.max_decode_bytes,
            slot_flights: vec![None; config.ring_slots],
            slot_drained_mask: vec![0; config.ring_slots],
            slot_quarantined: vec![false; config.ring_slots],
        })
    }

    /// Number of participating ranks (`P >= 2`).
    pub fn ranks(&self) -> usize {
        self.endpoints.len()
    }

    /// Number of pipelined ring slots.
    pub fn slot_count(&self) -> usize {
        self.ring.slot_count()
    }

    /// Active collective transport (`HostStaged { sync: TimelineSemaphore }`).
    pub fn transport(&self) -> CollectiveTransport {
        CollectiveTransport::HostStaged {
            sync: HostSyncMode::TimelineSemaphore,
        }
    }

    /// Ordered participant descriptors (`0..P-1`).
    pub fn participants(&self) -> Vec<&HostStagedParticipantInfo> {
        self.endpoints.iter().map(|ep| ep.info()).collect()
    }

    /// True when this group spans more than one backend (e.g. `CUDA + Vulkan`).
    pub fn is_mixed_backend(&self) -> bool {
        let first = self.endpoints[0].info().backend;
        self.endpoints
            .iter()
            .skip(1)
            .any(|ep| ep.info().backend != first)
    }

    /// Last committed epoch value.
    pub fn last_committed_epoch(&self) -> u32 {
        self.ring.last_committed_epoch()
    }

    /// Begin a two-phase staged flight (exposing cancel safety before any
    /// device transfer is enqueued).
    pub fn begin_staged(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        steps: u32,
    ) -> Result<StagedFlight, CollectiveError> {
        if steps == 0 {
            return Err(CollectiveError::ZeroSteps);
        }
        self.drain_next_slot_if_busy()?;
        Ok(self.ring.begin_staged(dtype, count, steps)?)
    }

    /// Cancel an uncommitted staged flight without advancing hardware epochs.
    pub fn cancel_staged(&mut self, staged: StagedFlight) {
        self.ring.cancel_staged(staged);
    }

    /// Whether `slot` has been permanently quarantined due to a drain failure.
    pub fn is_slot_quarantined(&self, slot: usize) -> bool {
        self.slot_quarantined.get(slot).copied().unwrap_or(false)
    }

    /// Whether any ring slot is permanently quarantined (blocking staging
    /// reallocation so no live GPU DMA can hit a freed buffer).
    pub fn has_quarantined_slots(&self) -> bool {
        self.slot_quarantined.iter().any(|&q| q)
    }

    fn first_quarantined_slot(&self) -> Option<usize> {
        self.slot_quarantined.iter().position(|&q| q)
    }

    fn validate_active_flight(&self, flight: CommittedFlight) -> Result<(), CollectiveError> {
        self.ring.validate_active_flight(flight)?;
        if self.slot_flights.get(flight.slot) != Some(&Some(flight)) {
            return Err(CollectiveError::Ring(crate::ring::RingError::UnknownFlight {
                slot: flight.slot,
                ordinal: flight.layout.ordinal,
            }));
        }
        Ok(())
    }

    fn drain_next_slot_if_busy(&mut self) -> Result<(), CollectiveError> {
        let slot = self.ring.next_slot();
        if self.slot_quarantined[slot] {
            return Err(CollectiveError::SlotQuarantined { slot });
        }
        if self.ring.next_slot_free() {
            return Ok(());
        }
        if let Some(flight) = self.slot_flights[slot] {
            self.drain(flight)?;
        }
        Ok(())
    }

    /// Drain a single participant `rank` for `flight`. Releases the ring slot
    /// ONLY once ALL `P` ranks have drained. Returns `true` if this call
    /// completed the drain of all participants and freed the slot.
    pub fn drain_rank(
        &mut self,
        flight: CommittedFlight,
        rank: usize,
    ) -> Result<bool, CollectiveError> {
        if rank >= self.ranks() {
            return Err(CollectiveError::Ring(crate::ring::RingError::RankOutOfBounds {
                rank,
                ranks: self.ranks(),
            }));
        }
        // Validate the full current ticket (slot + ordinal + layout) BEFORE
        // touching endpoints or mutating `slot_drained_mask` so a stale drain
        // after slot reuse can never poison the current flight.
        self.validate_active_flight(flight)?;
        let slot = flight.slot;
        if self.slot_quarantined[slot] {
            return Err(CollectiveError::SlotQuarantined { slot });
        }
        let bit = 1u64 << rank;
        if (self.slot_drained_mask[slot] & bit) == 0 {
            if let Err(err) = self.endpoints[rank].drain_slot(slot, flight.end_epoch) {
                // Quarantine the slot permanently: GPU DMA may still access
                // this staging memory, so never mark drained or reuse it.
                self.slot_quarantined[slot] = true;
                return Err(err);
            }
            self.slot_drained_mask[slot] |= bit;
        }
        let all_done = self.ring.mark_rank_drained(flight, rank)?;
        if all_done {
            if self.slot_flights[slot] == Some(flight) {
                self.slot_flights[slot] = None;
            }
            self.slot_drained_mask[slot] = 0;
        }
        Ok(all_done)
    }

    /// Synchronize ALL `P` participants for `flight` and release its ring slot.
    pub fn drain(&mut self, flight: CommittedFlight) -> Result<(), CollectiveError> {
        self.validate_active_flight(flight)?;
        let slot = flight.slot;
        if self.slot_quarantined[slot] {
            return Err(CollectiveError::SlotQuarantined { slot });
        }
        let ranks = self.ranks();
        for rank in 0..ranks {
            let bit = 1u64 << rank;
            if (self.slot_drained_mask[slot] & bit) == 0 {
                let done = self.drain_rank(flight, rank)?;
                if done {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Drain every currently in-flight collective across all slots and ranks.
    pub fn drain_all(&mut self) -> Result<(), CollectiveError> {
        if let Some(slot) = self.first_quarantined_slot() {
            return Err(CollectiveError::SlotQuarantined { slot });
        }
        let active: Vec<CommittedFlight> = self
            .slot_flights
            .iter()
            .filter_map(|opt| *opt)
            .collect();
        for flight in active {
            self.drain(flight)?;
        }
        Ok(())
    }

    /// Drain every possibly-submitted rank `0..ranks_to_drain` after a
    /// mid-flight failure. Releases the slot ONLY if every drain succeeds;
    /// if ANY drain fails, permanently quarantines the slot so staging is
    /// never reused or reallocated while GPU DMA could still access it.
    fn abort_failed_flight(
        &mut self,
        flight: CommittedFlight,
        epoch: u32,
        ranks_to_drain: usize,
        err: CollectiveError,
    ) -> CollectiveError {
        let slot = flight.slot;
        let mut all_drained = true;
        for rank in 0..ranks_to_drain {
            if self.endpoints[rank].drain_slot(slot, epoch).is_err() {
                all_drained = false;
            }
        }
        if all_drained {
            let _ = self.ring.mark_all_drained(flight);
            self.slot_flights[slot] = None;
            self.slot_drained_mask[slot] = 0;
        } else {
            self.slot_quarantined[slot] = true;
        }
        err
    }

    /// Execute one collective step. On error, returns `(err, touched_ranks)`
    /// where `0..touched_ranks` covers every rank (including the failing rank)
    /// that may have enqueued GPU DMA against `slot`'s staging memory.
    fn execute_step(
        &mut self,
        slot: usize,
        sub: usize,
        epoch: u32,
        dtype: CollectiveDType,
        payload_bytes: usize,
        device_ptrs: &[u64],
    ) -> Result<(), (CollectiveError, usize)> {
        let ranks = self.ranks();
        if payload_bytes == 0 {
            for rank in 0..ranks {
                self.staging.publish_epoch(slot, sub, rank, epoch);
            }
            return Ok(());
        }

        // Phase 1: each participant stages its local buffer into host-coherent memory
        // and publishes its cyclic u32 epoch word.
        for (rank, &device_buf) in device_ptrs.iter().enumerate() {
            let host_dst = self.staging.rank_slice_mut(slot, sub, rank, payload_bytes);
            if let Err(err) =
                self.endpoints[rank].gather_to_host(slot, sub, epoch, device_buf, host_dst)
            {
                return Err((err, rank + 1));
            }
            self.staging.publish_epoch(slot, sub, rank, epoch);
        }

        // Phase 2: cyclic_geq arrival invariant check across all P ranks, followed by
        // deterministic FP32 rank-order 0..P-1 reduction into the shared output slice.
        assert!(
            self.staging.all_ranks_reached(slot, sub, epoch),
            "invariant violated: all ranks published epoch {epoch} before reduction"
        );
        let reduced = self
            .staging
            .reduce_slot_in_rank_order(slot, sub, dtype, payload_bytes);

        // Phase 3: scatter the reduced result back to every participant's device buffer.
        for (rank, &device_buf) in device_ptrs.iter().enumerate() {
            if let Err(err) = self.endpoints[rank]
                .scatter_from_host(slot, sub, epoch, reduced, device_buf)
            {
                return Err((err, rank + 1));
            }
        }
        Ok(())
    }

    /// Execute one in-place deterministic FP32 rank-order `AllReduce(SUM)`
    /// across `device_ptrs` (`len == P`).
    pub fn all_reduce_sum(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        device_ptrs: &[u64],
    ) -> Result<CommittedFlight, CollectiveError> {
        let ranks = self.ranks();
        if device_ptrs.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: device_ptrs.len(),
            });
        }
        let _count_u32 =
            u32::try_from(count).map_err(|_| CollectiveError::CountOverflow { count })?;
        let payload_bytes = dtype
            .payload_bytes(count)
            .ok_or(CollectiveError::CountOverflow { count })?;

        // Grow staging capacity for prefill payloads (> max_decode_bytes) only
        // after draining all in-flight slots (and refusing if any slot is
        // quarantined) so no live transfer can see a reallocated buffer.
        if payload_bytes > self.staging.slot_stride_bytes {
            self.drain_all()?;
            self.staging.ensure_capacity(payload_bytes);
        } else {
            self.drain_next_slot_if_busy()?;
        }

        let mut staged = self.ring.begin_staged(dtype, count, 1)?;
        let layout = staged.layout();
        for rank in 0..ranks {
            staged.bind_rank(rank, layout)?;
        }
        let flight = self.ring.commit_staged(staged)?;
        self.slot_flights[flight.slot] = Some(flight);
        self.slot_drained_mask[flight.slot] = 0;

        if let Err((err, touched_ranks)) =
            self.execute_step(flight.slot, 0, flight.start_epoch, dtype, payload_bytes, device_ptrs)
        {
            return Err(self.abort_failed_flight(flight, flight.start_epoch, touched_ranks, err));
        }
        Ok(flight)
    }

    /// Execute one deterministic FP32 rank-order `0..P-1` `AllReduce(SUM)`
    /// over caller-supplied host byte slices, writing into `dsts` according to
    /// `mode` (`OverwriteDst` or `AddResidual`).
    ///
    /// Reuses this group's host staging buffer so repeated decode/prefill steps
    /// perform zero per-call heap allocations once sized.
    pub fn all_reduce_slices_with_mode(
        &mut self,
        dtype: CollectiveDType,
        count: usize,
        partials: &[&[u8]],
        dsts: &mut [&mut [u8]],
        mode: ReduceWriteMode,
    ) -> Result<(), CollectiveError> {
        let ranks = self.ranks();
        if partials.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: partials.len(),
            });
        }
        if dsts.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: dsts.len(),
            });
        }
        let payload_bytes = dtype
            .payload_bytes(count)
            .ok_or(CollectiveError::CountOverflow { count })?;
        for (rank, slice) in partials.iter().enumerate() {
            if slice.len() != payload_bytes {
                return Err(CollectiveError::InvalidShape(format!(
                    "rank {rank} partial byte length {} != expected {payload_bytes}",
                    slice.len()
                )));
            }
        }
        for (rank, slice) in dsts.iter().enumerate() {
            if slice.len() != payload_bytes {
                return Err(CollectiveError::InvalidShape(format!(
                    "rank {rank} dst byte length {} != expected {payload_bytes}",
                    slice.len()
                )));
            }
        }
        if payload_bytes == 0 {
            return Ok(());
        }

        // Ensure all in-flight DMA slots are quiescent before reusing or
        // growing the shared staging buffer.
        self.drain_all()?;
        self.staging.ensure_capacity(payload_bytes);

        let reduced = &mut self.staging.slots[0].reduced_stage[..payload_bytes];
        reduce_allreduce_sum_into(dtype, partials, reduced);
        for dst in dsts.iter_mut() {
            apply_reduce_write_mode(dtype, reduced, dst, mode);
        }
        Ok(())
    }

    /// Build a reusable low-latency decode replay descriptor capturing
    /// `steps_per_graph` `AllReduce(SUM)` steps across all `P` participants.
    pub fn build_decode_graph(
        &self,
        dtype: CollectiveDType,
        count: usize,
        device_ptrs: &[u64],
        steps_per_graph: u32,
    ) -> Result<HostStagedCollectiveGraph, CollectiveError> {
        let ranks = self.ranks();
        if device_ptrs.len() != ranks {
            return Err(CollectiveError::RankCountMismatch {
                expected: ranks,
                actual: device_ptrs.len(),
            });
        }
        if steps_per_graph == 0 {
            return Err(CollectiveError::ZeroSteps);
        }
        let _count_u32 =
            u32::try_from(count).map_err(|_| CollectiveError::CountOverflow { count })?;
        let payload_bytes = dtype
            .payload_bytes(count)
            .ok_or(CollectiveError::CountOverflow { count })?;
        if payload_bytes > self.max_decode_bytes {
            return Err(CollectiveError::DecodePayloadTooLarge {
                bytes: payload_bytes,
                max: self.max_decode_bytes,
            });
        }
        Ok(HostStagedCollectiveGraph {
            ranks,
            dtype,
            count,
            payload_bytes,
            device_ptrs: device_ptrs.to_vec(),
            steps_per_graph,
            nodes_per_rank: (steps_per_graph as usize) * 3,
        })
    }

    /// Launch one replay of `graph` on the next ring slot, advancing cyclic
    /// `u32` epochs across each step with ping-pong sub-slots.
    pub fn launch_decode_graph(
        &mut self,
        graph: &HostStagedCollectiveGraph,
    ) -> Result<CommittedFlight, CollectiveError> {
        let ranks = self.ranks();
        if graph.ranks != ranks {
            return Err(CollectiveError::GraphMismatch);
        }
        self.drain_next_slot_if_busy()?;
        let mut staged =
            self.ring
                .begin_staged(graph.dtype, graph.count, graph.steps_per_graph)?;
        let layout = staged.layout();
        for rank in 0..ranks {
            staged.bind_rank(rank, layout)?;
        }
        let flight = self.ring.commit_staged(staged)?;
        self.slot_flights[flight.slot] = Some(flight);
        self.slot_drained_mask[flight.slot] = 0;

        for step_idx in 0..graph.steps_per_graph {
            let sub = (step_idx as usize) % PING_PONG_SUBSLOTS;
            let epoch = flight.start_epoch.wrapping_add(step_idx);
            if let Err((err, touched_ranks)) = self.execute_step(
                flight.slot,
                sub,
                epoch,
                graph.dtype,
                graph.payload_bytes,
                &graph.device_ptrs,
            ) {
                let ranks_to_drain = if step_idx > 0 { ranks } else { touched_ranks };
                return Err(self.abort_failed_flight(flight, epoch, ranks_to_drain, err));
            }
        }
        Ok(flight)
    }
}

impl Drop for HostStagedCollectiveGroup {
    /// Drain every active or quarantined ring slot to proven device quiescence
    /// before releasing host staging memory. If quiescence cannot be proven on
    /// any slot, permanently retain (`std::mem::forget`) that slot's backing
    /// buffer rather than freeing host memory while GPU DMA may still access it.
    fn drop(&mut self) {
        let ranks = self.endpoints.len();
        let slot_count = self.slot_flights.len();
        let fallback_epoch = self.ring.last_committed_epoch();

        for slot in 0..slot_count {
            let quarantined = self.slot_quarantined[slot];
            let active = self.slot_flights[slot];
            if !quarantined && active.is_none() {
                continue;
            }
            let epoch = active.map_or(fallback_epoch, |f| f.end_epoch);
            let mut quiescent = true;
            for rank in 0..ranks {
                let bit = 1u64 << rank;
                if quarantined || (self.slot_drained_mask[slot] & bit) == 0 {
                    if self.endpoints[rank].drain_slot(slot, epoch).is_err() {
                        quiescent = false;
                    } else {
                        self.slot_drained_mask[slot] |= bit;
                    }
                }
            }
            if !quiescent {
                self.staging.retain_slot_backing(slot);
            }
        }
    }
}

/// Apply `mode` (`OverwriteDst`, `AddResidual`, `OverwriteDstRounded`, or
/// `AddResidualRounded`) of `reduced` into `dst` in FP32 precision.
pub(crate) fn apply_reduce_write_mode(
    dtype: CollectiveDType,
    reduced: &[u8],
    dst: &mut [u8],
    mode: ReduceWriteMode,
) {
    debug_assert_eq!(reduced.len(), dst.len());
    match mode {
        ReduceWriteMode::OverwriteDst => {
            dst.copy_from_slice(reduced);
        }
        ReduceWriteMode::OverwriteDstRounded(rounding) => match dtype {
            CollectiveDType::F32 => {
                let count = dst.len() / 4;
                for i in 0..count {
                    let off = i * 4;
                    let r = f32::from_le_bytes(reduced[off..off + 4].try_into().unwrap());
                    let rounded = rounding.round_f32(r);
                    dst[off..off + 4].copy_from_slice(&rounded.to_le_bytes());
                }
            }
            CollectiveDType::F16 | CollectiveDType::Bf16 => {
                dst.copy_from_slice(reduced);
            }
        },
        ReduceWriteMode::AddResidual | ReduceWriteMode::AddResidualRounded(_) => {
            let rounding = mode.rounding();
            let elem_bytes = dtype.element_bytes();
            let count = dst.len() / elem_bytes;
            match dtype {
                CollectiveDType::F32 => {
                    for i in 0..count {
                        let off = i * 4;
                        let r = f32::from_le_bytes(reduced[off..off + 4].try_into().unwrap());
                        let r = match rounding {
                            Some(rnd) => rnd.round_f32(r),
                            None => r,
                        };
                        let d = f32::from_le_bytes(dst[off..off + 4].try_into().unwrap());
                        dst[off..off + 4].copy_from_slice(&(d + r).to_le_bytes());
                    }
                }
                CollectiveDType::F16 => {
                    for i in 0..count {
                        let off = i * 2;
                        let r = f16_bits_to_f32(u16::from_le_bytes(
                            reduced[off..off + 2].try_into().unwrap(),
                        ));
                        let d = f16_bits_to_f32(u16::from_le_bytes(
                            dst[off..off + 2].try_into().unwrap(),
                        ));
                        let out = f32_to_f16_bits_rn(d + r);
                        dst[off..off + 2].copy_from_slice(&out.to_le_bytes());
                    }
                }
                CollectiveDType::Bf16 => {
                    for i in 0..count {
                        let off = i * 2;
                        let r = bf16_bits_to_f32(u16::from_le_bytes(
                            reduced[off..off + 2].try_into().unwrap(),
                        ));
                        let d = bf16_bits_to_f32(u16::from_le_bytes(
                            dst[off..off + 2].try_into().unwrap(),
                        ));
                        let out = f32_to_bf16_bits_rn(d + r);
                        dst[off..off + 2].copy_from_slice(&out.to_le_bytes());
                    }
                }
            }
        }
    }
}

#[inline]
const fn align_up(value: usize, align: usize) -> usize {
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}
