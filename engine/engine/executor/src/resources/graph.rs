//! Bounded Seismic graph storage owned by the executor resource plan.

use crate::{CapacityError, GraphSlots, InvariantError, ResourceDomainId, ResourceKind, planning::class_bytes};
use seismic::{
    NativeExecutionArena, NativeGraphFamily, NativeGraphFamilyOutputSlot, NativeGraphFamilySlot,
    NativeGraphOutputs, NativeGraphPlan, Tensor, WorkflowTensor,
};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_SLOT_ID: AtomicU64 = AtomicU64::new(1);

/// One family's graph storage. Activations cover the launches of the family
/// in flight at once; each holds its upload regions and binds the device's
/// one workspace arena. Output slots outlive their launches (a request
/// retains its last published features), so their count follows the live
/// requests: they grow one slot at a time under a heap claim. Both start at
/// the floor of a prompt group of one place and grow to the class a group is
/// granted (`hold`); what idles beyond the held class is released as
/// surplus, and the held class itself down to the floor in Reclaim.
pub struct NativeGraphPool {
    domain: ResourceDomainId,
    family: NativeGraphFamily,
    arena: NativeExecutionArena,
    /// Workspace bytes required of `arena` by every slot created in this pool
    /// (startup floor workspace for target; full family workspace otherwise).
    workspace_bytes: u64,
    sync_bytes: u64,
    upload_regions: Vec<u64>,
    mirrors_upload: bool,
    /// Sync and upload regions of one activation (including VRAM mirror when
    /// `mirrors_upload` is true).
    activation_bytes: u64,
    output_bytes: u64,
    /// Who reads its outputs ([`Outputs`]).
    outputs: Outputs,
    /// The slots of a group of one place, never released.
    floor: GraphSlots,
    /// The slots of the class held now: the floor or more.
    held: Cell<GraphSlots>,
    /// Activations and output slots allocated now, lent or free.
    allocated: Cell<GraphSlots>,
    /// Peak activation slots ever allocated in this pool: recorded device
    /// graphs live in the device's replay cache across `release_idle_slots`
    /// and remain charged to the device's committed entry, so reopening a
    /// prompt-group class up to this width adds no new graph budget.
    high_water_activations: Cell<usize>,
    workspace: FreeSlots<NativeGraphFamilySlot>,
    output: FreeSlots<NativeGraphFamilyOutputSlot>,
}

/// Who reads a family's outputs. The host reads a selection as its step
/// completes, with the next step already queued: read from device memory, it
/// would queue a copy behind that step and hold the host until it ends, so
/// no step would ever be queued ahead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outputs {
    /// Device work reads them: `DeviceOnly`.
    Device,
    /// The host reads them: `Shared`.
    Host,
}

impl NativeGraphPool {
    /// The startup slots of `charge`: its activations in `arena`, each with
    /// its upload regions, and its startup output slots. Each activation's
    /// slot is a launch in flight of its family's graph hold
    /// (`seismic::NativeGraphFamily::graphs`).
    pub(crate) fn new(
        domain: ResourceDomainId,
        family: &NativeGraphFamily,
        charge: &crate::NativeGraphCharge,
        arena: &NativeExecutionArena,
        charges: &seismic::Charges,
        outputs: Outputs,
        decode_copies: usize,
    ) -> Result<Self, super::AllocationError> {
        assert_eq!(
            family.mirrors_upload(),
            charge.mirrors_upload,
            "invariant violated: graph family upload mirroring differs from admitted charge"
        );
        let floor = GraphSlots {
            activations: charge.activations,
            output: charge.output_slots,
        };
        let pool = Self {
            domain,
            family: family.clone(),
            arena: arena.clone(),
            workspace_bytes: charge.workspace_bytes,
            sync_bytes: charge.sync_bytes,
            upload_regions: charge.upload_regions.clone(),
            mirrors_upload: charge.mirrors_upload,
            activation_bytes: charge.activation_bytes(),
            output_bytes: charge.output_bytes,
            outputs,
            floor,
            held: Cell::new(floor),
            allocated: Cell::new(GraphSlots {
                activations: 0,
                output: 0,
            }),
            high_water_activations: Cell::new(0),
            workspace: Rc::new(RefCell::new(Vec::new())),
            output: Rc::new(RefCell::new(Vec::new())),
        };
        // Cap decode-capable flights at the floor's activations: extra slots
        // grown later for prompt-group chains (`grow_class`) serve prefill
        // chains only and never run decode or pin further copies of decode
        // graphs.
        pool.family
            .cap_decode_flights(floor.activations)
            .map_err(super::AllocationError::Tensor)?;
        pool.grow_with_floor(charges, floor, true)?;
        // Record each floor flight's decode graphs at load time while memory
        // serves them so no decode step records a graph (including a bank
        // shrink's under pressure). Extra slots grown later for prompt-group
        // chains (`grow_class`) serve prefill chains only and never run decode.
        if floor.activations > 0 {
            if decode_copies > 1 {
                pool.family.try_set_decode_copies(decode_copies);
            }
            pool.family.record_decode().map_err(super::AllocationError::Tensor)?;
        }
        Ok(pool)
    }

    /// Additional `GraphCensus` required to pin one extra decode-class copy
    /// per floor decode flight (`pinned * floor.activations`).
    pub(crate) fn decode_extra_census(&self) -> Option<seismic::GraphCensus> {
        if self.floor.activations == 0 {
            return None;
        }
        self.family
            .graphs()
            .pinned
            .times(u64::try_from(self.floor.activations).ok()?)
    }

    /// Enable `copies` pinned decode-class copies when post-load headroom
    /// covers them, falling back cleanly to `1` copy if recording fails.
    pub(crate) fn try_enable_decode_copies(&self, copies: usize) -> bool {
        if self.floor.activations == 0 || copies <= 1 {
            return false;
        }
        if !self.family.try_set_decode_copies(copies) {
            return false;
        }
        if self.family.record_decode().is_err() {
            self.family.try_set_decode_copies(1);
            return false;
        }
        true
    }

    /// Construct a single-activation, single-output-slot [`NativeGraphPool`]
    /// backed by a tallied [`NativeExecutionArena`] for a standalone component
    /// (such as rank-0 `ShardedDrafterRuntime`).
    pub(crate) fn single_tallied(
        domain: ResourceDomainId,
        family: &NativeGraphFamily,
        charges: &seismic::Charges,
        outputs: Outputs,
    ) -> Result<Self, super::AllocationError> {
        let workspace_bytes = family.workspace_bytes();
        let arena = NativeExecutionArena::new(charges, workspace_bytes)
            .map_err(super::AllocationError::Tensor)?;
        let charge = crate::NativeGraphCharge {
            workspace_bytes,
            sync_bytes: family.sync_bytes(),
            output_bytes: family.output_bytes(),
            upload_regions: vec![family.upload_bytes()],
            mirrors_upload: family.mirrors_upload(),
            activations: 1,
            output_slots: 1,
            committed_bytes: 0,
            graphs: family.graphs(),
        };
        Self::new(domain, family, &charge, &arena, charges, outputs, 1)
    }

    /// Per-contract claim demand [`Self::grow`] of `slots` allocates, from
    /// the single runtime footprint authority (`seismic::UploadRegionFootprint`),
    /// routing output arenas to `DeviceOnly` or `Shared` according to `self.outputs`.
    pub(crate) fn hold_demand(&self, slots: GraphSlots) -> Result<crate::memory::ClaimDemand, &'static str> {
        let allocated = self.allocated.get();
        let added_activations = u64::try_from(slots.activations.saturating_sub(allocated.activations))
            .map_err(|_| OVERFLOW)?;
        let added_outputs = u64::try_from(slots.output.saturating_sub(allocated.output))
            .map_err(|_| OVERFLOW)?;
        let footprint = seismic::UploadRegionFootprint::of(&self.upload_regions, self.mirrors_upload)
            .ok_or(OVERFLOW)?;
        let per_activation_device = self
            .sync_bytes
            .checked_add(footprint.device)
            .ok_or(OVERFLOW)?;
        let acts_device = per_activation_device
            .checked_mul(added_activations)
            .ok_or(OVERFLOW)?;
        let output = self
            .output_bytes
            .checked_mul(added_outputs)
            .ok_or(OVERFLOW)?;
        let upload = footprint
            .upload
            .checked_mul(added_activations)
            .ok_or(OVERFLOW)?;
        Ok(match self.outputs {
            Outputs::Device => crate::memory::ClaimDemand {
                device: acts_device.checked_add(output).ok_or(OVERFLOW)?,
                upload,
                ..Default::default()
            },
            Outputs::Host => crate::memory::ClaimDemand {
                device: acts_device,
                upload,
                shared: output,
                ..Default::default()
            },
        })
    }

    /// What the activations up to `slots`' count beyond the peak activations
    /// already allocated in this pool add to the device's graph budget:
    /// recorded device graphs persist in the device's replay cache across
    /// `release_idle_slots`, so re-growing tensor slots up to
    /// `self.high_water_activations` requires no new graph budget.
    pub(crate) fn hold_graphs(&self, slots: GraphSlots) -> Option<seismic::GraphCensus> {
        let graphs = self.family.graphs();
        let decode = u64::try_from(self.floor.activations).ok()?;
        let allocated = self.allocated.get().activations;
        let high_water = self.high_water_activations.get();
        let held = u64::try_from(high_water.max(allocated)).ok()?;
        let grown = u64::try_from(slots.activations.max(high_water).max(allocated)).ok()?;
        graphs
            .held_with_decode(grown, decode.min(grown))?
            .minus(graphs.held_with_decode(held, decode.min(held))?)
    }

    /// Allocate activations and output slots up to `slots`' counts, held
    /// only by [`Self::hold`]. The caller holds a heap claim for
    /// [`Self::hold_demand`] across this call. On a failure what was
    /// allocated idles until released.
    pub(crate) fn grow(&self, charges: &seismic::Charges, slots: GraphSlots) -> Result<(), super::AllocationError> {
        self.grow_with_floor(charges, slots, false)
    }

    fn grow_with_floor(
        &self,
        charges: &seismic::Charges,
        slots: GraphSlots,
        floor: bool,
    ) -> Result<(), super::AllocationError> {
        while self.allocated.get().activations < slots.activations {
            let slot = self
                .family
                .new_slot_in_bounded(charges, &self.arena, &self.upload_regions, self.workspace_bytes)
                .map_err(super::AllocationError::Workflow)?;
            let claimed = if floor { Claimed::floor(slot) } else { Claimed::under_class(slot) };
            self.workspace.borrow_mut().push(claimed);
            let mut allocated = self.allocated.get();
            allocated.activations += 1;
            self.allocated.set(allocated);
            self.high_water_activations
                .set(self.high_water_activations.get().max(allocated.activations));
        }
        while self.allocated.get().output < slots.output {
            let slot = self.new_output(charges).map_err(super::AllocationError::Tensor)?;
            let claimed = if floor { Claimed::floor(slot) } else { Claimed::under_class(slot) };
            self.push_output(claimed);
        }
        Ok(())
    }

    /// Whether the pool already holds at least `slots` allocated activations
    /// and output slots (so re-holding requires zero new allocations).
    pub(crate) fn has_allocated(&self, slots: GraphSlots) -> bool {
        let allocated = self.allocated.get();
        allocated.activations >= slots.activations && allocated.output >= slots.output
    }

    /// Hold `slots`' class, which [`Self::grow`] allocated: its slots are
    /// kept until Reclaim releases the class.
    pub(crate) fn hold(&self, slots: GraphSlots) {
        let held = self.held.get();
        self.held.set(GraphSlots {
            activations: held.activations.max(slots.activations),
            output: held.output.max(slots.output),
        });
    }

    /// Hold the floor's slots alone again: those beyond idle until
    /// released.
    pub(crate) fn hold_floor(&self) {
        self.held.set(self.floor);
    }

    pub fn domain(&self) -> &ResourceDomainId {
        &self.domain
    }

    /// The slots of a group of one place, never released.
    pub(crate) fn floor(&self) -> GraphSlots {
        self.floor
    }

    /// Physical arenas owned by this pool, including slots currently lent
    /// to a submission or a published output view.
    pub fn committed_bytes(&self) -> Result<u64, &'static str> {
        let allocated = self.allocated.get();
        class_bytes(
            self.activation_bytes,
            allocated.activations,
            self.output_bytes,
            allocated.output,
        )
    }

    /// The charge of one more output slot.
    pub fn output_slot_bytes(&self) -> u64 {
        self.output_bytes
    }

    pub fn available_workspace(&self) -> usize {
        self.workspace.borrow().len()
    }

    pub fn available_output(&self) -> usize {
        self.output.borrow().len()
    }

    /// Allocate one more output slot under `held`, the claim of its
    /// [`Self::output_slot_bytes`], kept until the slot is released.
    pub(crate) fn grow_claimed_output(&self, device: &seismic::Device, held: crate::memory::ledger::Held) -> Result<(), seismic::TensorError> {
        let slot = Claimed::allocate(device, held, |charges| self.new_output(charges))?;
        self.push_output(slot);
        Ok(())
    }

    fn new_output(&self, charges: &seismic::Charges) -> Result<NativeGraphFamilyOutputSlot, seismic::TensorError> {
        match self.outputs {
            Outputs::Device => self.family.new_output_slot(charges),
            Outputs::Host => self.family.new_host_output_slot(charges),
        }
    }

    fn push_output(&self, slot: Claimed<NativeGraphFamilyOutputSlot>) {
        self.output.borrow_mut().push(slot);
        let mut allocated = self.allocated.get();
        allocated.output += 1;
        self.allocated.set(allocated);
    }

    /// Take the free non-floor activations and output slots beyond the held
    /// class's counts into `idle`, which releases them where it drops. Floor
    /// slots (charged to `ArenaClaim`) are never dropped in place of class
    /// slots (charged to `GroupClass`/`CacheKind::GraphSlots`), even after
    /// acquisition/recycling reorders `free`. Lent slots stay until their last
    /// view drops.
    pub(crate) fn release_idle(&self, idle: &mut IdleSlots) {
        fn release<S>(free: &mut Vec<Claimed<S>>, allocated: &mut usize, kept: usize, into: &mut Vec<Claimed<S>>) {
            let mut releasable = allocated.saturating_sub(kept);
            let mut i = free.len();
            while releasable > 0 && i > 0 {
                i -= 1;
                if !free[i].floor {
                    into.push(free.swap_remove(i));
                    *allocated -= 1;
                    releasable -= 1;
                }
            }
        }
        let mut allocated = self.allocated.get();
        let held = self.held.get();
        release(&mut self.workspace.borrow_mut(), &mut allocated.activations, held.activations, &mut idle.activations);
        release(&mut self.output.borrow_mut(), &mut allocated.output, held.output, &mut idle.outputs);
        self.allocated.set(allocated);
    }

    pub fn acquire_workspace(&self) -> Result<NativeGraphWorkspaceLease, CapacityError> {
        let slot = self
            .workspace
            .borrow_mut()
            .pop()
            .ok_or_else(|| CapacityError::new(ResourceKind::Workspace, 1, 0))?;
        Ok(NativeGraphWorkspaceLease {
            domain: self.domain.clone(),
            slot: Some(slot),
            free: self.workspace.clone(),
        })
    }

    pub fn acquire_output(&self) -> Result<NativeGraphOutputLease, CapacityError> {
        let slot = self
            .output
            .borrow_mut()
            .pop()
            .ok_or_else(|| CapacityError::new(ResourceKind::Output, 1, 0))?;
        let Claimed { slot_id, slot, claims, floor } = slot;
        Ok(NativeGraphOutputLease {
            domain: self.domain.clone(),
            slot_id,
            slot: LeaseSlot::Free(slot),
            claims: claims.into_committed(),
            floor,
            free: self.output.clone(),
        })
    }
}

/// Vision storage, one family per class: an encode's workspace and its
/// image's output slot are of its image's class, so a small image never holds
/// the largest class's storage. Vision holds nothing until an image arrives;
/// an encode claims an activation and an output slot of its class under the
/// heap, the image holds its slot until its features are released, and free
/// slots are released when idle.
pub struct VisionGraphPool {
    domain: ResourceDomainId,
    classes: Vec<VisionGraphClass>,
}

struct VisionGraphClass {
    patch_rows: u64,
    family: NativeGraphFamily,
    activations: Cell<usize>,
    outputs: Cell<usize>,
    workspace: FreeSlots<NativeGraphFamilySlot>,
    output: FreeSlots<NativeGraphFamilyOutputSlot>,
}

impl VisionGraphClass {
    /// An encode runs one graph at a time to completion.
    fn upload_regions(&self) -> Vec<u64> {
        crate::planning::serial_upload_regions(self.family.upload_bytes())
    }

    /// Per-contract claim demand of one activation's own workspace, sync
    /// region, and upload regions (including VRAM mirror when
    /// `self.family.mirrors_upload()` is true).
    fn activation_demand(&self) -> crate::memory::ClaimDemand {
        let footprint =
            seismic::UploadRegionFootprint::of(&self.upload_regions(), self.family.mirrors_upload())
                .expect("vision activation upload regions fit u64");
        let device = self
            .family
            .workspace_bytes()
            .checked_add(self.family.sync_bytes())
            .and_then(|bytes| bytes.checked_add(footprint.device))
            .expect("vision activation device bytes fit u64");
        crate::memory::ClaimDemand {
            device,
            upload: footprint.upload,
            ..Default::default()
        }
    }

    /// One activation's own workspace, sync region and upload regions.
    fn activation_bytes(&self) -> u64 {
        self.activation_demand()
            .checked_bytes()
            .expect("vision activation bytes fit u64")
    }
}

impl VisionGraphPool {
    pub(crate) fn new<'a>(
        domain: ResourceDomainId,
        classes: impl IntoIterator<Item = (u64, &'a NativeGraphFamily)>,
    ) -> Self {
        Self {
            domain,
            classes: classes
                .into_iter()
                .map(|(patch_rows, family)| VisionGraphClass {
                    patch_rows,
                    family: family.clone(),
                    activations: Cell::new(0),
                    outputs: Cell::new(0),
                    workspace: Rc::new(RefCell::new(Vec::new())),
                    output: Rc::new(RefCell::new(Vec::new())),
                })
                .collect(),
        }
    }

    fn class(&self, patch_rows: u64) -> Result<&VisionGraphClass, CapacityError> {
        self.classes
            .iter()
            .find(|class| class.patch_rows == patch_rows)
            .ok_or_else(|| CapacityError::new(ResourceKind::Workspace, 1, 0))
    }

    /// Per-contract claim demand of one activation of the class of `patch_rows`:
    /// its own workspace, sync region, and upload regions.
    pub fn activation_demand(&self, patch_rows: u64) -> Result<crate::memory::ClaimDemand, CapacityError> {
        Ok(self.class(patch_rows)?.activation_demand())
    }

    /// The charge of one activation of the class of `patch_rows`: its own
    /// workspace, sync region, and upload regions.
    pub fn activation_bytes(&self, patch_rows: u64) -> Result<u64, CapacityError> {
        Ok(self.class(patch_rows)?.activation_bytes())
    }

    /// What the next activation of the class of `patch_rows` adds to the
    /// device's graph budget: the class family's hold at one activation more
    /// beyond its hold now (`seismic::LaunchGraphs::held`).
    pub fn activation_graphs(&self, patch_rows: u64) -> Result<seismic::GraphCensus, CapacityError> {
        let class = self.class(patch_rows)?;
        let graphs = class.family.graphs();
        let held = class.activations.get() as u64;
        Ok(graphs
            .held(held + 1)
            .and_then(|grown| grown.minus(graphs.held(held)?))
            .expect("a vision class's graph census fits u64"))
    }

    /// The charge of one output slot of the class of `patch_rows`.
    pub fn output_bytes(&self, patch_rows: u64) -> Result<u64, CapacityError> {
        Ok(self.class(patch_rows)?.family.output_bytes())
    }

    pub fn available_workspace(&self, patch_rows: u64) -> usize {
        self.class(patch_rows)
            .map_or(0, |class| class.workspace.borrow().len())
    }

    pub fn available_output(&self, patch_rows: u64) -> usize {
        self.class(patch_rows)
            .map_or(0, |class| class.output.borrow().len())
    }

    /// Allocate one more activation of the class of `patch_rows` under
    /// `held`, the claim of its [`Self::activation_bytes`] and graphs, kept
    /// until the activation is released.
    pub(crate) fn grow_activation(&self, device: &seismic::Device, patch_rows: u64, held: crate::memory::ledger::Held) -> Result<(), VisionGrowth> {
        let class = self.class(patch_rows).map_err(VisionGrowth::Class)?;
        let slot = Claimed::allocate(device, held, |charges| class.family.new_slot(charges, &class.upload_regions()).map_err(VisionGrowth::Device))?;
        class.workspace.borrow_mut().push(slot);
        class.activations.set(class.activations.get() + 1);
        Ok(())
    }

    /// Allocate one more output slot of the class of `patch_rows` under
    /// `held`, the claim of its [`Self::output_bytes`], kept until the slot
    /// is released.
    pub(crate) fn grow_output(&self, device: &seismic::Device, patch_rows: u64, held: crate::memory::ledger::Held) -> Result<(), VisionGrowth> {
        let class = self.class(patch_rows).map_err(VisionGrowth::Class)?;
        let slot = Claimed::allocate(device, held, |charges| class.family.new_output_slot(charges).map_err(VisionGrowth::Device))?;
        class.output.borrow_mut().push(slot);
        class.outputs.set(class.outputs.get() + 1);
        Ok(())
    }

    /// Allocate one more activation slot of the class of `patch_rows` directly
    /// under `charges` (for sharded rank-0 vision runtime without a host ledger).
    pub(crate) fn grow_activation_tallied(
        &self,
        charges: &seismic::Charges,
        patch_rows: u64,
    ) -> Result<(), VisionGrowth> {
        let class = self.class(patch_rows).map_err(VisionGrowth::Class)?;
        let slot = class
            .family
            .new_slot(charges, &class.upload_regions())
            .map_err(VisionGrowth::Device)?;
        class.workspace.borrow_mut().push(Claimed::under_class(slot));
        class.activations.set(class.activations.get() + 1);
        Ok(())
    }

    /// Allocate one more output slot of the class of `patch_rows` directly
    /// under `charges` (for sharded rank-0 vision runtime without a host ledger).
    pub(crate) fn grow_output_tallied(
        &self,
        charges: &seismic::Charges,
        patch_rows: u64,
    ) -> Result<(), VisionGrowth> {
        let class = self.class(patch_rows).map_err(VisionGrowth::Class)?;
        let slot = class
            .family
            .new_output_slot(charges)
            .map_err(VisionGrowth::Device)?;
        class.output.borrow_mut().push(Claimed::under_class(slot));
        class.outputs.set(class.outputs.get() + 1);
        Ok(())
    }

    pub fn acquire_workspace(
        &self,
        patch_rows: u64,
    ) -> Result<NativeGraphWorkspaceLease, CapacityError> {
        let class = self.class(patch_rows)?;
        let slot = class
            .workspace
            .borrow_mut()
            .pop()
            .ok_or_else(|| CapacityError::new(ResourceKind::Workspace, 1, 0))?;
        debug_assert!(
            slot.claims.is_committed(),
            "vision workspace slot must be kept committed before acquisition"
        );
        Ok(NativeGraphWorkspaceLease {
            domain: self.domain.clone(),
            slot: Some(slot),
            free: class.workspace.clone(),
        })
    }

    pub fn acquire_output(&self, patch_rows: u64) -> Result<NativeGraphOutputLease, CapacityError> {
        let class = self.class(patch_rows)?;
        let slot = class
            .output
            .borrow_mut()
            .pop()
            .ok_or_else(|| CapacityError::new(ResourceKind::Output, 1, 0))?;
        let Claimed { slot_id, slot, claims, floor } = slot;
        Ok(NativeGraphOutputLease {
            domain: self.domain.clone(),
            slot_id,
            slot: LeaseSlot::Free(slot),
            claims: claims.into_committed(),
            floor,
            free: class.output.clone(),
        })
    }

    /// Whether any class holds a free (unlent) activation or output slot.
    pub(crate) fn has_idle_slots(&self) -> bool {
        self.classes
            .iter()
            .any(|class| !class.workspace.borrow().is_empty() || !class.output.borrow().is_empty())
    }

    /// Bytes currently held by free (unlent) activation and output slots in `store`.
    pub(crate) fn idle_bytes_in(&self, store: &seismic::StoreIdentity) -> u64 {
        self.classes
            .iter()
            .map(|class| {
                let ws: u64 = class
                    .workspace
                    .borrow()
                    .iter()
                    .map(|slot| slot.claims.bytes_in(store))
                    .sum();
                let out: u64 = class
                    .output
                    .borrow()
                    .iter()
                    .map(|slot| slot.claims.bytes_in(store))
                    .sum();
                ws.saturating_add(out)
            })
            .sum()
    }

    /// Whether any free (unlent) cached slot has bytes logically taken by an
    /// in-flight relief pass (`Cached::releasing() > 0`).
    pub(crate) fn has_taken_idle_slots(&self) -> bool {
        self.classes.iter().any(|class| {
            class
                .workspace
                .borrow()
                .iter()
                .any(|slot| slot.claims.is_taken())
                || class
                    .output
                    .borrow()
                    .iter()
                    .any(|slot| slot.claims.is_taken())
        })
    }

    /// Transition every free (unlent) committed activation and output slot's
    /// claims into evictable `CacheKind::GraphSlots` backed by the given
    /// reclaimers so ledger admission and relief can reclaim idle vision slots
    /// synchronously without leaking `CommittedKind::Component`.
    pub(crate) fn idle_free_slots(
        &self,
        device_store: &seismic::StoreIdentity,
        device_reclaim: &crate::memory::ledger::Reclaim,
        host_reclaim: &crate::memory::ledger::Reclaim,
    ) {
        for class in &self.classes {
            for slot in class.workspace.borrow_mut().iter_mut() {
                slot.claims.idle_as_cache(
                    crate::memory::ledger::CacheKind::GraphSlots,
                    device_store,
                    device_reclaim,
                    host_reclaim,
                );
            }
            for slot in class.output.borrow_mut().iter_mut() {
                slot.claims.idle_as_cache(
                    crate::memory::ledger::CacheKind::GraphSlots,
                    device_store,
                    device_reclaim,
                    host_reclaim,
                );
            }
        }
    }

    /// Re-commit free cached slots for `patch_rows` in a change's keep phase
    /// before `provision_vision` checks availability and `reserve` acquires
    /// them. Any slot whose cached claim was logically taken by an earlier
    /// in-flight yield is moved into `taken` for immediate release.
    pub(crate) fn keep_class_slots(
        &self,
        patch_rows: u64,
        keeping: &crate::memory::ledger::Keeping,
        taken: &mut IdleSlots,
    ) {
        let Ok(class) = self.class(patch_rows) else {
            return;
        };
        fn keep_top<S>(
            free: &mut Vec<Claimed<S>>,
            allocated: &Cell<usize>,
            keeping: &crate::memory::ledger::Keeping,
            out: &mut Vec<Claimed<S>>,
        ) {
            while let Some(slot) = free.last_mut() {
                if slot.claims.keep(keeping, crate::memory::ledger::CommittedKind::Component) {
                    break;
                }
                if let Some(discarded) = free.pop() {
                    out.push(discarded);
                    allocated.set(allocated.get().saturating_sub(1));
                }
            }
        }
        keep_top(
            &mut class.workspace.borrow_mut(),
            &class.activations,
            keeping,
            &mut taken.activations,
        );
        keep_top(
            &mut class.output.borrow_mut(),
            &class.outputs,
            keeping,
            &mut taken.outputs,
        );
    }

    /// Take every free activation and output slot of every class *other* than
    /// `keep_patch_rows` into `idle` so switching image resolutions never
    /// accumulates idle slots across multiple classes (vision encodes are
    /// serial: at most one image encodes at a time).
    pub(crate) fn release_idle_except(&self, keep_patch_rows: u64, idle: &mut IdleSlots) {
        for class in &self.classes {
            if class.patch_rows == keep_patch_rows {
                continue;
            }
            let (activations, outputs) = (idle.activations.len(), idle.outputs.len());
            idle.activations.extend(class.workspace.borrow_mut().drain(..));
            idle.outputs.extend(class.output.borrow_mut().drain(..));
            class.activations.set(class.activations.get() - (idle.activations.len() - activations));
            class.outputs.set(class.outputs.get() - (idle.outputs.len() - outputs));
        }
    }

    /// Take every free activation and output slot into `idle`, which
    /// releases them where it drops. A lent activation stays until its
    /// encode completes, a lent output slot until its image's features are
    /// released.
    pub(crate) fn release_idle(&self, idle: &mut IdleSlots) {
        for class in &self.classes {
            let (activations, outputs) = (idle.activations.len(), idle.outputs.len());
            idle.activations.extend(class.workspace.borrow_mut().drain(..));
            idle.outputs.extend(class.output.borrow_mut().drain(..));
            class.activations.set(class.activations.get() - (idle.activations.len() - activations));
            class.outputs.set(class.outputs.get() - (idle.outputs.len() - outputs));
        }
    }

    /// Storage allocated now, lent or free.
    pub fn committed_bytes(&self) -> Result<u64, &'static str> {
        self.classes.iter().try_fold(0u64, |bytes, class| {
            class_bytes(
                class.activation_bytes(),
                class.activations.get(),
                class.family.output_bytes(),
                class.outputs.get(),
            )?
            .checked_add(bytes)
            .ok_or(OVERFLOW)
        })
    }
}

const OVERFLOW: &str = "a graph pool's bytes overflow";

/// Free graph slots the pools gave up, which release their storage (each
/// slot's upload regions and record tables, and its family's graphs beyond
/// the slots left) as they are released ([`Self::release`]): on the load's
/// release thread (`AllocatedResources::release_idle_slots`).
#[derive(Default)]
pub(crate) struct IdleSlots {
    activations: Vec<Claimed<NativeGraphFamilySlot>>,
    outputs: Vec<Claimed<NativeGraphFamilyOutputSlot>>,
}

impl IdleSlots {
    pub(crate) fn len(&self) -> usize {
        self.activations.len() + self.outputs.len()
    }

    /// Release every slot: the bytes the device is no longer charged.
    pub(crate) fn release(self) -> u64 {
        let activations = self.activations.into_iter().map(|slot| slot.release(NativeGraphFamilySlot::release));
        activations.chain(self.outputs.into_iter().map(|slot| slot.release(NativeGraphFamilyOutputSlot::release))).sum()
    }
}

/// A pool's free slots.
type FreeSlots<S> = Rc<RefCell<Vec<Claimed<S>>>>;

/// Ledger holdings attached to a pooled graph slot: committed while lent or
/// freshly provisioned, or turned in place into evictable cache while idle in
/// `VisionGraphPool`.
enum SlotClaims {
    Committed(Vec<crate::memory::ledger::Claim>),
    Cached(Vec<crate::memory::ledger::Cached>),
}

impl SlotClaims {
    fn is_committed(&self) -> bool {
        matches!(self, Self::Committed(_))
    }

    fn into_committed(self) -> Vec<crate::memory::ledger::Claim> {
        match self {
            Self::Committed(claims) => claims,
            Self::Cached(_) => {
                panic!("invariant violated: cached graph slot acquired without being kept committed")
            }
        }
    }

    fn bytes_in(&self, store: &seismic::StoreIdentity) -> u64 {
        match self {
            Self::Committed(claims) => claims
                .iter()
                .filter(|claim| claim.store() == *store)
                .map(crate::memory::ledger::Claim::bytes)
                .sum(),
            Self::Cached(cached) => cached
                .iter()
                .filter(|cached| cached.store() == *store)
                .map(|cached| cached.bytes().saturating_add(cached.releasing()))
                .sum(),
        }
    }

    fn is_taken(&self) -> bool {
        match self {
            Self::Committed(_) => false,
            Self::Cached(cached) => cached.iter().any(|c| c.releasing() > 0),
        }
    }

    fn idle_as_cache(
        &mut self,
        kind: crate::memory::ledger::CacheKind,
        device_store: &seismic::StoreIdentity,
        device_reclaim: &crate::memory::ledger::Reclaim,
        host_reclaim: &crate::memory::ledger::Reclaim,
    ) {
        let Self::Committed(claims) = self else {
            return;
        };
        if claims.is_empty() {
            return;
        }
        let has_unbacked_allocated = claims.iter().any(|claim| {
            let reclaim = if claim.store() == *device_store {
                device_reclaim
            } else {
                host_reclaim
            };
            matches!(reclaim, crate::memory::ledger::Reclaim::Unbacked) && claim.allocated_bytes() > 0
        });
        if has_unbacked_allocated {
            return;
        }
        let claims = std::mem::take(claims);
        let cached = claims
            .into_iter()
            .filter_map(|mut claim| {
                claim.fit_allocated();
                if claim.bytes() == 0 {
                    drop(claim);
                    return None;
                }
                let reclaim = if claim.store() == *device_store {
                    device_reclaim.clone()
                } else {
                    host_reclaim.clone()
                };
                Some(claim.into_cache(kind, reclaim))
            })
            .collect();
        *self = Self::Cached(cached);
    }

    fn keep(
        &mut self,
        keeping: &crate::memory::ledger::Keeping,
        kind: crate::memory::ledger::CommittedKind,
    ) -> bool {
        let Self::Cached(cached) = self else {
            return true;
        };
        let cached = std::mem::take(cached);
        match keeping.keep(cached, kind) {
            Ok(claims) => {
                *self = Self::Committed(claims);
                true
            }
            Err(taken) => {
                *self = Self::Cached(taken);
                false
            }
        }
    }
}

/// A slot and the claims of its storage, which go where it goes and are
/// released with it: a slot grown one at a time holds its own; one of a
/// held class holds none, its class's claim paying for it.
pub(crate) struct Claimed<S> {
    slot_id: u64,
    slot: S,
    claims: SlotClaims,
    /// Floor slot charged to `ArenaClaim`: never released by `release_idle`.
    floor: bool,
}

impl<S> Claimed<S> {
    /// A slot allocated by `make` under `held`, as one change with its
    /// record (`memory::ledger::Held::allocate`).
    fn allocate<E>(
        device: &seismic::Device,
        mut held: crate::memory::ledger::Held,
        make: impl FnOnce(&seismic::Charges) -> Result<S, E>,
    ) -> Result<Self, E> {
        let slot = held.allocate(device, make)?;
        Ok(Self {
            slot_id: NEXT_SLOT_ID.fetch_add(1, Ordering::Relaxed),
            slot,
            claims: SlotClaims::Committed(held.into_claims()),
            floor: false,
        })
    }

    /// A permanent floor slot charged to `ArenaClaim`.
    fn floor(slot: S) -> Self {
        Self {
            slot_id: NEXT_SLOT_ID.fetch_add(1, Ordering::Relaxed),
            slot,
            claims: SlotClaims::Committed(Vec::new()),
            floor: true,
        }
    }

    /// A slot of a held class, under its class's claim.
    fn under_class(slot: S) -> Self {
        Self {
            slot_id: NEXT_SLOT_ID.fetch_add(1, Ordering::Relaxed),
            slot,
            claims: SlotClaims::Committed(Vec::new()),
            floor: false,
        }
    }

    /// Release the slot's storage by `release`, then its claims, within
    /// the change its release runs in (`AllocatedResources::release_idle_slots`).
    fn release(self, release: impl FnOnce(S) -> u64) -> u64 {
        let Self { slot_id: _, slot, claims, floor: _ } = self;
        let released = release(slot);
        drop(claims);
        released
    }
}


/// A failed vision slot growth: a class the load did not prepare, or the
/// device's refusal.
pub(crate) enum VisionGrowth {
    Class(CapacityError),
    Device(seismic::TensorError),
}

pub struct NativeGraphWorkspaceLease {
    domain: ResourceDomainId,
    slot: Option<Claimed<NativeGraphFamilySlot>>,
    free: FreeSlots<NativeGraphFamilySlot>,
}

impl NativeGraphWorkspaceLease {
    pub fn domain(&self) -> &ResourceDomainId {
        &self.domain
    }

    /// Stable allocator-issued identity of the leased workspace slot,
    /// preserved across pool checkout/return moves.
    pub fn slot_id(&self) -> u64 {
        self.slot.as_ref().expect("graph workspace lease is live").slot_id
    }

    pub fn slot_mut(&mut self) -> &mut NativeGraphFamilySlot {
        &mut self.slot.as_mut().expect("graph workspace lease is live").slot
    }
}

impl Drop for NativeGraphWorkspaceLease {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            self.free.borrow_mut().push(slot);
        }
    }
}

enum LeaseSlot {
    Free(NativeGraphFamilyOutputSlot),
    Active(NativeGraphOutputs),
    Empty,
}

/// An output reservation owns one family arena. Activation transfers it into
/// an RAII [`ActiveGraphOutput`] guard that recycles the arena back to its
/// pool on drop unless explicitly held back in a lease or published into a
/// [`GraphOutputOwner`].
pub struct NativeGraphOutputLease {
    domain: ResourceDomainId,
    slot_id: u64,
    slot: LeaseSlot,
    /// The slot's claims, kept while it is free or held active.
    claims: Vec<crate::memory::ledger::Claim>,
    floor: bool,
    free: FreeSlots<NativeGraphFamilyOutputSlot>,
}

/// RAII guard for an activated [`NativeGraphOutputs`] slot. Dropping it
/// without publishing or parking it back in a lease recycles the output arena
/// directly back into its admitted pool.
pub struct ActiveGraphOutput {
    slot_id: u64,
    outputs: Option<NativeGraphOutputs>,
    claims: Vec<crate::memory::ledger::Claim>,
    floor: bool,
    free: FreeSlots<NativeGraphFamilyOutputSlot>,
}

impl ActiveGraphOutput {
    /// Pass the active outputs through a fallible execution step that returns
    /// them alongside a secondary value (such as a completion or timing spans).
    pub fn run<T, E>(
        mut self,
        f: impl FnOnce(NativeGraphOutputs) -> Result<(NativeGraphOutputs, T), E>,
    ) -> Result<(Self, T), E> {
        let outputs = self.outputs.take().expect("active graph output is live");
        let (outputs, value) = f(outputs)?;
        self.outputs = Some(outputs);
        Ok((self, value))
    }

    /// Pass the active outputs through a fallible execution step that returns
    /// them directly.
    pub fn run_outputs<E>(
        mut self,
        f: impl FnOnce(NativeGraphOutputs) -> Result<NativeGraphOutputs, E>,
    ) -> Result<Self, E> {
        let outputs = self.outputs.take().expect("active graph output is live");
        let outputs = f(outputs)?;
        self.outputs = Some(outputs);
        Ok(self)
    }

    /// Publish a completed graph's outputs. Every exported tensor returned
    /// through this owner retains the physical output arena. Final drop
    /// recycles it into the same admitted pool.
    pub fn publish(mut self) -> GraphOutputOwner {
        let outputs = self.outputs.take().expect("active graph output is live");
        GraphOutputOwner {
            claim: Rc::new(GraphOutputClaim {
                slot_id: self.slot_id,
                outputs: Some(outputs),
                claims: std::mem::take(&mut self.claims),
                floor: self.floor,
                free: self.free.clone(),
            }),
        }
    }
}

impl Drop for ActiveGraphOutput {
    fn drop(&mut self) {
        let Some(outputs) = self.outputs.take() else {
            return;
        };
        let slot = outputs
            .recycle()
            .expect("an active graph output was dropped while exported tensor views were still live");
        self.free.borrow_mut().push(Claimed {
            slot_id: self.slot_id,
            slot,
            claims: SlotClaims::Committed(std::mem::take(&mut self.claims)),
            floor: self.floor,
        });
    }
}

impl NativeGraphOutputLease {
    pub fn domain(&self) -> &ResourceDomainId {
        &self.domain
    }

    pub fn activate(
        &mut self,
        plan: &NativeGraphPlan,
    ) -> Result<ActiveGraphOutput, InvariantError> {
        let LeaseSlot::Free(slot) = std::mem::replace(&mut self.slot, LeaseSlot::Empty) else {
            panic!("graph output lease is live");
        };
        let claims = std::mem::take(&mut self.claims);
        let outputs = slot.activate(plan).map_err(|error| InvariantError {
            context: "target graph output",
            detail: error.to_string(),
        })?;
        Ok(ActiveGraphOutput {
            slot_id: self.slot_id,
            outputs: Some(outputs),
            claims,
            floor: self.floor,
            free: self.free.clone(),
        })
    }

    /// Park an activated output back into this empty lease so the lease owns
    /// its recycling until [`Self::recycle_active`] or drop.
    pub fn hold(&mut self, mut active: ActiveGraphOutput) {
        assert!(
            matches!(self.slot, LeaseSlot::Empty),
            "graph output lease already holds a slot"
        );
        debug_assert!(
            Rc::ptr_eq(&self.free, &active.free),
            "active graph output belongs to a different pool"
        );
        let outputs = active.outputs.take().expect("active graph output is live");
        self.slot_id = active.slot_id;
        self.slot = LeaseSlot::Active(outputs);
        self.claims = std::mem::take(&mut active.claims);
        self.floor = active.floor;
    }

    pub fn active_outputs(&self) -> Option<&NativeGraphOutputs> {
        match &self.slot {
            LeaseSlot::Active(outputs) => Some(outputs),
            LeaseSlot::Free(_) | LeaseSlot::Empty => None,
        }
    }

    pub fn is_active(&self) -> bool {
        matches!(self.slot, LeaseSlot::Active(_))
    }

    pub fn recycle_active(&mut self) -> Result<(), InvariantError> {
        let LeaseSlot::Active(outputs) = std::mem::replace(&mut self.slot, LeaseSlot::Empty) else {
            return Err(InvariantError {
                context: "target graph output",
                detail: "output arena is not active".into(),
            });
        };
        self.slot = LeaseSlot::Free(outputs.recycle().map_err(|error| InvariantError {
            context: "target graph output",
            detail: error.to_string(),
        })?);
        Ok(())
    }
}

impl Drop for NativeGraphOutputLease {
    fn drop(&mut self) {
        let slot = match std::mem::replace(&mut self.slot, LeaseSlot::Empty) {
            LeaseSlot::Free(slot) => slot,
            LeaseSlot::Active(outputs) => outputs
                .recycle()
                .expect("an active graph output lease was dropped while exported tensor views were still live"),
            LeaseSlot::Empty => return,
        };
        self.free.borrow_mut().push(Claimed {
            slot_id: self.slot_id,
            slot,
            claims: SlotClaims::Committed(std::mem::take(&mut self.claims)),
            floor: self.floor,
        });
    }
}

struct GraphOutputClaim {
    slot_id: u64,
    outputs: Option<NativeGraphOutputs>,
    claims: Vec<crate::memory::ledger::Claim>,
    floor: bool,
    free: FreeSlots<NativeGraphFamilyOutputSlot>,
}

impl Drop for GraphOutputClaim {
    fn drop(&mut self) {
        let Some(outputs) = self.outputs.take() else {
            return;
        };
        let slot = outputs
            .recycle()
            .expect("a graph output view outlived its last ownership claim");
        self.free.borrow_mut().push(Claimed {
            slot_id: self.slot_id,
            slot,
            claims: SlotClaims::Committed(std::mem::take(&mut self.claims)),
            floor: self.floor,
        });
    }
}

#[derive(Clone)]
pub struct GraphOutputOwner {
    claim: Rc<GraphOutputClaim>,
}

impl GraphOutputOwner {
    pub fn tensor(&self, result: &WorkflowTensor) -> Option<GraphOutputTensor> {
        let tensor = self.claim.outputs.as_ref()?.exported(result)?;
        Some(GraphOutputTensor {
            tensor,
            claim: self.claim.clone(),
        })
    }
}

pub struct GraphOutputTensor {
    // Rust drops fields in declaration order. Release this tensor handle
    // before the final claim attempts to recycle the output arena.
    tensor: Tensor,
    claim: Rc<GraphOutputClaim>,
}

impl Clone for GraphOutputTensor {
    fn clone(&self) -> Self {
        Self {
            tensor: self.tensor.clone(),
            claim: self.claim.clone(),
        }
    }
}

impl GraphOutputTensor {
    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    pub(crate) fn standalone(tensor: Tensor) -> Self {
        Self {
            tensor,
            claim: Rc::new(GraphOutputClaim {
                slot_id: 0,
                outputs: None,
                claims: Vec::new(),
                floor: false,
                free: Rc::new(RefCell::new(Vec::new())),
            }),
        }
    }

    pub fn slice_leading(&self, start: u64, end: u64) -> Result<Self, seismic::TensorError> {
        Ok(Self {
            tensor: self.tensor.slice_leading(start, end)?,
            claim: self.claim.clone(),
        })
    }
}

pub type TargetGraphPool = NativeGraphPool;
pub type TargetGraphWorkspaceLease = NativeGraphWorkspaceLease;
pub type TargetGraphOutputLease = NativeGraphOutputLease;
