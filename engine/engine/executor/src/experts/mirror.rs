//! Single-owner device-VRAM mirror of step-boundary-synced expert-streaming
//! control tables (`policy` and `map` words `0..5`) on discrete CUDA.
//!
//! Host-tier landing maps (`tier`, `BankPart::TierMap`) are intentionally NOT
//! mirrored: `HostRecords` mutates `tier` mid-step during park reclamation
//! (`take_victim` / `release`), so GPU resolves read the live host-shared
//! `tier` table directly on VRAM misses (zero PCIe reads on VRAM hits).
//!
//! # Ownership & Happens-Before Protocol
//! - Host readers (`MapView`, `Residency`, `Directory`, `Telemetry`) continue
//!   reading their host-pinned `Words` (`Tensor::shared`).
//! - GPU kernels (`routed_route_streamed`, `routed_select_streamed`,
//!   `routed_stage_host`, etc.) bind the device-VRAM mirror tensors exclusively
//!   through `ExpertBank::part`.
//! - Word ownership in `map_dev[group]` (`[GM, MAP_WORDS]` i32, 24 B/entry) is
//!   strictly disjoint by construction:
//!   - Words `0..5` (`MAP_FROM`, `MAP_UNTIL`, `MAP_RECORD` = 20 contiguous
//!     bytes) are owned exclusively by `StampedMap`, patched at step boundaries
//!     via `Device::submit_fill_copies` on `NativeQueue::Fill` (ordered before
//!     subsequent `NativeQueue::Compute` work by Seismic's allocation hazards).
//!   - Word `5` (`MAP_STAGE` = 4 bytes) is owned exclusively by `LinkMover`'s
//!     Copy-Engine `TransferItem::Signal`, written directly into `map_dev` and
//!     never overwritten by host patches.
//! - Dirty tracking uses monotonic atomic epochs (`dirty_epoch` vs
//!   `flushed_epoch`) so steady-state decode (`0` mutations) executes a single
//!   lock-free `AtomicU64::load(Acquire)` comparison and issues zero H2D copies,
//!   zero locks, and zero synchronization.
//! - Incremental `map` patches snapshot into a pre-allocated ring of
//!   pinned host staging buffers (`StagingSlot`) and submit non-blocking
//!   `Device::submit_fill_copies` (`NativeQueue::Fill`); previous slot
//!   completions are reaped without stalling unless all 8 slots remain active.

use crate::planning::{BankLayout, ExpertBankPlan};
use crate::residency::WeightImportError;
use perchcore_kernels::constants::{MAP_STAGE, MAP_WORDS};
use seismic::{CallError, Charges, Contract, Device, Element, NativeGraphCompletion, Tensor, TransferRun};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const STAGING_SLOTS: usize = 8;
const STAGING_CAP_WORDS: u64 = 16_384; // 64 KiB/slot -> at most 512 KiB host ring for normal models

/// Number of leading bytes in each `map` entry owned by `StampedMap`
/// (`MAP_FROM` [0..2], `MAP_UNTIL` [2..4], `MAP_RECORD` [4..5] = 20 bytes).
/// Word `5` (`MAP_STAGE`) is owned exclusively by `LinkMover`'s Copy-Engine
/// signal and is never touched by host patches.
pub(in crate::experts) const MAP_HOST_PREFIX_BYTES: u64 = MAP_STAGE * 4;
const _: () = assert!(MAP_STAGE == 5, "MAP_STAGE must immediately follow MAP_FROM, MAP_UNTIL, MAP_RECORD");
const _: () = assert!(MAP_WORDS == 6, "map entry layout must be 6 i32 words");

/// Immutable host-shadow snapshot of one `StampedMap` row's words `0..5`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) struct MapRowSnapshot {
    pub(in crate::experts) from: u64,
    pub(in crate::experts) until: u64,
    pub(in crate::experts) record: i32,
}

/// Coordinates of one `StampedMap`'s slice inside [`DeviceTableMirror`].
#[derive(Clone)]
pub(in crate::experts) struct MapMirror {
    mirror: Arc<DeviceTableMirror>,
    group: usize,
    home: u64,
}

impl MapMirror {
    pub(in crate::experts) fn new(mirror: Arc<DeviceTableMirror>, group: usize, home: u64) -> Self {
        Self { mirror, group, home }
    }

    /// Record that `expert`'s words `0..5` changed on the host shadow and must
    /// be patched into `map_dev` with the given coherent row `snapshot` before
    /// the next step launches.
    pub(in crate::experts) fn mark_dirty(&self, expert: usize, snapshot: MapRowSnapshot) {
        self.mirror.mark_map_dirty(self.group, self.home + expert as u64, snapshot);
    }

    /// Device-VRAM slice of this stack's map for `LinkMover`'s Copy-Engine
    /// `MAP_STAGE` signal (`TransferItem::Signal`).
    pub(in crate::experts) fn signal_tensor(&self, layer_rep: usize) -> Tensor {
        self.mirror.slot_map_dev(layer_rep).clone()
    }
}

enum SyncError {
    /// Unsubmitted error or proven-fenced partial issue failure: unsubmitted
    /// dirty state is restored and a later sync may safely retry.
    Retryable(String),
    /// `CallError::Unfenced` or an unproven completion drain failure: async
    /// DMA may still be reading staging/host buffers, so both the staging slot
    /// and mirror are permanently poisoned rather than retrying or mutating
    /// `shared_words()`.
    Unfenced(String),
}

impl SyncError {
    fn into_message(self) -> String {
        match self {
            Self::Retryable(msg) | Self::Unfenced(msg) => msg,
        }
    }

    fn is_unfenced(&self) -> bool {
        matches!(self, Self::Unfenced(_))
    }
}

struct SyncBatch {
    completion: NativeGraphCompletion,
    issue_failed: bool,
}

impl SyncBatch {
    fn from_completion(completion: NativeGraphCompletion) -> Self {
        let issue_failed = completion.has_issue_failure();
        Self { completion, issue_failed }
    }
}

struct SlotCompletion {
    completion: NativeGraphCompletion,
    /// `submit_fill_copies` returns `Ok(completion)` with `has_issue_failure()`
    /// when a prefix was submitted to `NativeQueue::Fill` before encoding
    /// failed. Retain it so the staging buffer is not freed or reused early,
    /// while ignoring the already-reported issue error on later slot drain
    /// (unless the prefix's own fence failed via `CallError::Unfenced`).
    reported_issue_failure: bool,
}

impl SlotCompletion {
    fn is_complete(&self) -> bool {
        self.completion.is_complete()
    }

    fn classify_wait(
        reported_issue_failure: bool,
        context: &str,
        result: Result<(), CallError>,
    ) -> Result<(), SyncError> {
        match result {
            Ok(()) => Ok(()),
            Err(error) if reported_issue_failure && !matches!(error, CallError::Unfenced { .. }) => Ok(()),
            Err(error) => Err(SyncError::Unfenced(format!("{context}: {error}"))),
        }
    }

    fn wait_drained(self, context: &str) -> Result<(), SyncError> {
        Self::classify_wait(self.reported_issue_failure, context, self.completion.wait())
    }
}

struct StagingSlot {
    /// Declared before `tensor` so Drop awaits any active `NativeQueue::Fill`
    /// transfer before releasing the pinned host staging buffer.
    inflight: Option<SlotCompletion>,
    /// Set before awaiting `inflight` and cleared only after quiescence is
    /// proven, permanently retiring this slot on any unproven drain failure or
    /// `CallError::Unfenced`.
    poisoned: bool,
    tensor: Tensor,
}

impl Drop for StagingSlot {
    fn drop(&mut self) {
        if let Some(slot) = self.inflight.take() {
            let _ = slot.completion.wait();
        }
    }
}

struct StagingRing {
    slots: Vec<StagingSlot>,
    cursor: usize,
}

impl StagingRing {
    fn open(charges: &Charges, largest_words: u64, total_words: u64) -> Result<Self, WeightImportError> {
        let slot_words = if total_words == 0 {
            0
        } else {
            total_words.min(STAGING_CAP_WORDS).max(largest_words)
        };
        let mut slots = Vec::with_capacity(STAGING_SLOTS);
        if slot_words > 0 {
            for _ in 0..STAGING_SLOTS {
                let tensor = Tensor::shared(charges, Element::i32(), &[slot_words])
                    .map_err(|error| WeightImportError::of_allocation(Contract::Words, crate::resources::AllocationError::Tensor(error)))?;
                slots.push(StagingSlot {
                    inflight: None,
                    poisoned: false,
                    tensor,
                });
            }
        }
        Ok(Self { slots, cursor: 0 })
    }

    fn acquire(&mut self) -> Result<usize, SyncError> {
        self.acquire_with(|done| done.wait_drained("device mirror fill wait failed"))
    }

    fn acquire_with(
        &mut self,
        wait: impl FnOnce(SlotCompletion) -> Result<(), SyncError>,
    ) -> Result<usize, SyncError> {
        let len = self.slots.len();
        debug_assert!(len > 0, "acquire called on empty staging ring");
        let drain_idx = (0..len)
            .map(|offset| (self.cursor + offset) % len)
            .find(|&idx| {
                !self.slots[idx].poisoned
                    && self.slots[idx]
                        .inflight
                        .as_ref()
                        .is_none_or(SlotCompletion::is_complete)
            })
            .or_else(|| {
                (0..len)
                    .map(|offset| (self.cursor + offset) % len)
                    .find(|&idx| !self.slots[idx].poisoned)
            })
            .ok_or_else(|| {
                SyncError::Unfenced("all device mirror staging slots are poisoned".into())
            })?;
        if self.slots[drain_idx].inflight.is_some() {
            // Retire the slot until drain quiescence is proven so an unproven
            // failure can never return this staging buffer for `shared_words()` reuse.
            self.slots[drain_idx].poisoned = true;
            let done = self.slots[drain_idx]
                .inflight
                .take()
                .expect("checked is_some above");
            wait(done)?;
            self.slots[drain_idx].poisoned = false;
        }
        self.cursor = (drain_idx + 1) % len;
        Ok(drain_idx)
    }

    fn slot_words_cap(&self) -> usize {
        self.slots.first().map_or(0, |s| (s.tensor.byte_len() / 4) as usize)
    }
}

/// Single-owner device-VRAM mirror for `policy` and `map` tables.
pub(in crate::experts) struct DeviceTableMirror {
    device: Device,
    dirty_epoch: AtomicU64,
    flushed_epoch: AtomicU64,
    /// Latched on `CallError::Unfenced` or an unproven slot drain failure so no
    /// subsequent `sync` mutates staging buffers or issues behind unfenced DMA.
    poisoned: AtomicBool,
    sync_lock: Mutex<()>,
    policy_host: Vec<Tensor>,
    policy_dev: Vec<Tensor>,
    policy_dirty: Vec<AtomicBool>,
    map_host: Vec<Tensor>,
    map_dev: Vec<Tensor>,
    slot_maps_dev: Vec<Tensor>,
    map_dirty: Mutex<BTreeMap<(usize, u64), MapRowSnapshot>>,
    /// Keeps staging tensors accessible to `visit_storage` without locking.
    staging_tensors: Vec<Tensor>,
    staging: Mutex<StagingRing>,
}

impl DeviceTableMirror {
    pub(in crate::experts) fn from_parts(
        charges: &Charges,
        policy_host: Vec<Tensor>,
        policy_dev: Vec<Tensor>,
        policy_dirty: Vec<AtomicBool>,
        map_host: Vec<Tensor>,
        map_dev: Vec<Tensor>,
        slot_maps_dev: Vec<Tensor>,
    ) -> Result<Arc<Self>, WeightImportError> {
        let mut largest_words: u64 = 0;
        let mut total_words: u64 = 0;
        for map in &map_host {
            let rows = map.byte_len() / (MAP_WORDS * 4);
            let patch_words = rows.saturating_mul(MAP_STAGE);
            if patch_words > 0 {
                largest_words = largest_words.max(MAP_STAGE);
                total_words = total_words.saturating_add(patch_words);
            }
        }
        // Reserve one staging slot for `policy`-only submissions when no map exists so
        // `NativeGraphCompletion` is still retained in the ring without synchronous `.wait()`.
        let ring = StagingRing::open(charges, largest_words.max(1), total_words.max(1))?;
        let staging_tensors: Vec<Tensor> = ring.slots.iter().map(|slot| slot.tensor.clone()).collect();
        Ok(Arc::new(Self {
            device: charges.device().clone(),
            dirty_epoch: AtomicU64::new(1),
            flushed_epoch: AtomicU64::new(0),
            poisoned: AtomicBool::new(false),
            sync_lock: Mutex::new(()),
            policy_host,
            policy_dev,
            policy_dirty,
            map_host,
            map_dev,
            slot_maps_dev,
            map_dirty: Mutex::new(BTreeMap::new()),
            staging_tensors,
            staging: Mutex::new(ring),
        }))
    }

    /// Allocate device-VRAM mirrors for every streamed layer's `policy` and
    /// group's `map`, reusing the exact geometry of `layout`.
    pub(in crate::experts) fn open(
        charges: &Charges,
        plan: &ExpertBankPlan,
        layout: &BankLayout<Tensor>,
    ) -> Result<Arc<Self>, WeightImportError> {
        let alloc = |shape: &[u64]| -> Result<Tensor, WeightImportError> {
            Tensor::zeros(charges, Element::i32(), shape)
                .map_err(|error| WeightImportError::of_allocation(Contract::Words, crate::resources::AllocationError::Tensor(error)))
        };
        let alloc_mirrored = |host: &Tensor| -> Result<Tensor, WeightImportError> {
            Tensor::mirrored(charges, host)
                .map_err(|error| WeightImportError::of_allocation(Contract::Words, crate::resources::AllocationError::Tensor(error)))
        };
        let mut policy_host = Vec::with_capacity(layout.layers.len());
        let mut policy_dev = Vec::with_capacity(layout.layers.len());
        let mut policy_dirty = Vec::with_capacity(layout.layers.len());
        for layer in &layout.layers {
            let p_dev = alloc_mirrored(&layer.policy)?;
            policy_host.push(layer.policy.clone());
            policy_dev.push(p_dev);
            policy_dirty.push(AtomicBool::new(true));
        }
        let mut map_host = Vec::with_capacity(layout.groups.len());
        let mut map_dev = Vec::with_capacity(layout.groups.len());
        for group in &layout.groups {
            map_host.push(group.map.clone());
            map_dev.push(alloc(group.map.extents())?);
        }
        let mut slot_maps_dev = Vec::with_capacity(plan.layers().len());
        for (index, layer) in plan.layers().iter().enumerate() {
            let home = plan.home(index);
            let slice = map_dev[layer.group]
                .slice_leading(home, home + layer.experts)
                .map_err(|error| format!("a layer's mirrored slot map view failed: {error}"))?;
            slot_maps_dev.push(slice);
        }
        Self::from_parts(
            charges,
            policy_host,
            policy_dev,
            policy_dirty,
            map_host,
            map_dev,
            slot_maps_dev,
        )
    }

    /// Initial full-table sync at bank open (before any step or `LinkMover`
    /// signal runs), publishing initialized `policy` and `map` words
    /// (`MAP_RECORD = -1`, `MAP_STAGE = 0`, `MAP_FROM = 0`, `MAP_UNTIL = 0`).
    pub(in crate::experts) fn sync_initial(&self) -> Result<(), String> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err("device mirror permanently poisoned after unfenced DMA".into());
        }
        let _sync_guard = self.sync_lock.lock().expect("mirror sync lock");
        if self.poisoned.load(Ordering::Acquire) {
            return Err("device mirror permanently poisoned after unfenced DMA".into());
        }
        let target_epoch = self.dirty_epoch.load(Ordering::Acquire);
        let mut runs = Vec::new();
        for (index, flag) in self.policy_dirty.iter().enumerate() {
            flag.store(false, Ordering::Relaxed);
            runs.push(TransferRun {
                source: &self.policy_host[index],
                source_offset: 0,
                destination: &self.policy_dev[index],
                destination_offset: 0,
                bytes: self.policy_host[index].byte_len(),
            });
        }
        for group in 0..self.map_host.len() {
            runs.push(TransferRun {
                source: &self.map_host[group],
                source_offset: 0,
                destination: &self.map_dev[group],
                destination_offset: 0,
                bytes: self.map_host[group].byte_len(),
            });
        }
        self.map_dirty.lock().expect("mirror map dirty").clear();
        if !runs.is_empty() {
            let completion = match self.device.submit_fill_copies(&runs) {
                Ok(completion) => completion,
                Err(error @ CallError::Unfenced { .. }) => {
                    self.poisoned.store(true, Ordering::Release);
                    return Err(format!("initial device mirror sync unfenced: {error}"));
                }
                Err(error) => return Err(format!("initial device mirror sync failed: {error}")),
            };
            if let Err(error) = completion.wait() {
                self.poisoned.store(true, Ordering::Release);
                return Err(format!("initial device mirror sync wait failed: {error}"));
            }
        }
        self.flushed_epoch.store(target_epoch, Ordering::Release);
        Ok(())
    }

    pub(in crate::experts) fn mark_policy_dirty(&self, layer: usize) {
        self.policy_dirty[layer].store(true, Ordering::Release);
        self.dirty_epoch.fetch_add(1, Ordering::Release);
    }

    pub(in crate::experts) fn mark_map_dirty(&self, group: usize, global_row: u64, snapshot: MapRowSnapshot) {
        let mut guard = self.map_dirty.lock().expect("mirror map dirty");
        guard.insert((group, global_row), snapshot);
        self.dirty_epoch.fetch_add(1, Ordering::Release);
    }

    /// Flush every dirty host-shadow mutation into device VRAM asynchronously
    /// via `Device::submit_fill_copies` (`NativeQueue::Fill` with automatic
    /// allocation-hazard ordering before subsequent `NativeQueue::Compute`
    /// launches), returning the number of `TransferRun`s submitted (`0` in
    /// steady-state decode with zero locks and zero H2D traffic).
    ///
    /// Incremental `tier` and `map` slices snapshot into `StagingSlot`s under
    /// atomic/tear-free reads so concurrent CPU updates never race with async
    /// DMA. On error, unsubmitted dirty state is restored and `flushed_epoch`
    /// is left untouched so a subsequent retry publishes everything cleanly.
    pub(in crate::experts) fn sync(&self) -> Result<usize, String> {
        self.sync_classified(|runs| match self.device.submit_fill_copies(runs) {
            Ok(completion) => Ok(SyncBatch::from_completion(completion)),
            Err(error @ CallError::Unfenced { .. }) => {
                Err(SyncError::Unfenced(format!("device mirror sync unfenced: {error}")))
            }
            Err(error) => Err(SyncError::Retryable(format!("device mirror sync failed: {error}"))),
        })
        .map_err(SyncError::into_message)
    }

    fn sync_classified(
        &self,
        mut submit: impl FnMut(&[TransferRun<'_>]) -> Result<SyncBatch, SyncError>,
    ) -> Result<usize, SyncError> {
        if self.poisoned.load(Ordering::Acquire) {
            return Err(SyncError::Unfenced(
                "device mirror permanently poisoned after unfenced DMA".into(),
            ));
        }
        if self.dirty_epoch.load(Ordering::Acquire) == self.flushed_epoch.load(Ordering::Acquire) {
            return Ok(0);
        }
        let _sync_guard = self.sync_lock.lock().expect("mirror sync lock");
        if self.poisoned.load(Ordering::Acquire) {
            return Err(SyncError::Unfenced(
                "device mirror permanently poisoned after unfenced DMA".into(),
            ));
        }
        let target_epoch = self.dirty_epoch.load(Ordering::Acquire);
        if target_epoch == self.flushed_epoch.load(Ordering::Acquire) {
            return Ok(0);
        }

        let mut taken_policies = Vec::new();
        for (index, flag) in self.policy_dirty.iter().enumerate() {
            if flag.swap(false, Ordering::AcqRel) {
                taken_policies.push(index);
            }
        }
        let dirty_entries: Vec<((usize, u64), MapRowSnapshot)> = {
            let mut guard = self.map_dirty.lock().expect("mirror map dirty");
            std::mem::take(&mut *guard).into_iter().collect()
        };

        if taken_policies.is_empty() && dirty_entries.is_empty() {
            self.flushed_epoch.store(target_epoch, Ordering::Release);
            return Ok(0);
        }

        let restore_dirty = |remaining_policies: &[usize],
                             remaining_maps: &[((usize, u64), MapRowSnapshot)]| {
            for &index in remaining_policies {
                self.policy_dirty[index].store(true, Ordering::Release);
            }
            if !remaining_maps.is_empty() {
                let mut guard = self.map_dirty.lock().expect("mirror map dirty");
                for &(key, snapshot) in remaining_maps {
                    // Preserve any newer `StampedMap` snapshot published after `sync_with` drained `map_dirty`.
                    guard.entry(key).or_insert(snapshot);
                }
            }
        };

        let mut ring = self.staging.lock().expect("mirror staging ring");
        let cap_words = ring.slot_words_cap();
        let mut submitted_runs = 0usize;
        let mut policy_pos = 0usize;
        let mut map_pos = 0usize;

        while policy_pos < taken_policies.len() || map_pos < dirty_entries.len() {
            let slot_idx = match ring.acquire() {
                Ok(idx) => idx,
                Err(error) => {
                    if error.is_unfenced() {
                        self.poisoned.store(true, Ordering::Release);
                    } else {
                        restore_dirty(
                            &taken_policies[policy_pos..],
                            &dirty_entries[map_pos..],
                        );
                    }
                    return Err(error);
                }
            };
            let batch_policy_start = policy_pos;
            let batch_map_start = map_pos;
            let mut staged_words = 0usize;
            // (source_offset_bytes, dst_tensor, dst_offset_bytes, bytes)
            let mut staged_ops: Vec<(u64, &Tensor, u64, u64)> = Vec::new();
            let policy_batch_end = taken_policies.len();

            {
                let dst_words = ring.slots[slot_idx]
                    .tensor
                    .shared_words()
                    .map_err(|error| SyncError::Retryable(format!("mirror staging words failed: {error}")))?;

                while map_pos < dirty_entries.len() {
                    let patch_words = MAP_STAGE as usize;
                    if staged_words > 0 && staged_words + patch_words > cap_words {
                        break;
                    }
                    let ((group, row), snapshot) = dirty_entries[map_pos];
                    let row_word_base = row * MAP_WORDS;
                    let slice = &dst_words[staged_words..staged_words + patch_words];
                    slice[0].store(snapshot.from as u32, Ordering::Relaxed);
                    slice[1].store((snapshot.from >> 32) as u32, Ordering::Relaxed);
                    slice[2].store(snapshot.until as u32, Ordering::Relaxed);
                    slice[3].store((snapshot.until >> 32) as u32, Ordering::Relaxed);
                    slice[4].store(snapshot.record as u32, Ordering::Relaxed);
                    staged_ops.push((
                        (staged_words as u64) * 4,
                        &self.map_dev[group],
                        row_word_base * 4,
                        MAP_HOST_PREFIX_BYTES,
                    ));
                    staged_words += patch_words;
                    map_pos += 1;
                }
            }

            if staged_words > 0 {
                std::sync::atomic::fence(Ordering::Release);
            }

            let staging_tensor = &ring.slots[slot_idx].tensor;
            let mut runs = Vec::with_capacity((policy_batch_end - batch_policy_start) + staged_ops.len());
            for &index in &taken_policies[batch_policy_start..policy_batch_end] {
                runs.push(TransferRun {
                    source: &self.policy_host[index],
                    source_offset: 0,
                    destination: &self.policy_dev[index],
                    destination_offset: 0,
                    bytes: self.policy_host[index].byte_len(),
                });
            }
            for (src_off, dst, dst_off, bytes) in staged_ops {
                runs.push(TransferRun {
                    source: staging_tensor,
                    source_offset: src_off,
                    destination: dst,
                    destination_offset: dst_off,
                    bytes,
                });
            }
            policy_pos = policy_batch_end;

            let batch_count = runs.len();
            let batch = match submit(&runs) {
                Ok(batch) => batch,
                Err(error) => {
                    if error.is_unfenced() {
                        ring.slots[slot_idx].poisoned = true;
                        self.poisoned.store(true, Ordering::Release);
                    } else {
                        restore_dirty(
                            &taken_policies[batch_policy_start..],
                            &dirty_entries[batch_map_start..],
                        );
                    }
                    return Err(error);
                }
            };
            let issue_failed = batch.issue_failed;
            ring.slots[slot_idx].inflight = Some(SlotCompletion {
                completion: batch.completion,
                reported_issue_failure: issue_failed,
            });
            if issue_failed {
                restore_dirty(
                    &taken_policies[batch_policy_start..],
                    &dirty_entries[batch_map_start..],
                );
                return Err(SyncError::Retryable(
                    "device mirror sync failed after partial submission".into(),
                ));
            }
            submitted_runs += batch_count;
        }

        self.flushed_epoch.store(target_epoch, Ordering::Release);
        Ok(submitted_runs)
    }

    pub(in crate::experts) fn policy_dev(&self, layer: usize) -> &Tensor {
        &self.policy_dev[layer]
    }

    pub(in crate::experts) fn map_dev(&self, group: usize) -> &Tensor {
        &self.map_dev[group]
    }

    pub(in crate::experts) fn slot_map_dev(&self, layer: usize) -> &Tensor {
        &self.slot_maps_dev[layer]
    }

    pub(in crate::experts) fn visit_storage(&self, visit: &mut dyn FnMut(&Tensor)) {
        for tensor in &self.policy_dev {
            visit(tensor);
        }
        for tensor in &self.map_dev {
            visit(tensor);
        }
        for tensor in &self.staging_tensors {
            visit(tensor);
        }
    }
}
