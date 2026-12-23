//! One allocation-free, checked numerical startup decision.

use super::{
    ArtifactComponent, ArtifactComponentKind, AssessmentMemoryCharge, CapabilityPlan,
    ComponentPlan, ComponentSelection, HostTier, MAX_DRAFT_PROPOSALS, ModelLoadPlan, PassLaunches, PlannedMethod,
    ProgramPlan, ReadoutClassChoice, ResourceLimits, ResourcePlan, WeightPlan,
};
use crate::{
    ExecutionPath, UnstreamedExperts,
    assessment::{Priced, stage_timer},
    error::PlanError,
    platform::{FitReading, SelectedDevice},
};
use crate::experts::derived::slots_within;
use perchcore_artifacts::PackageManifest;
use perchcore_family_contracts::ModelDefinition;
use perchcore_state::KvCodec;
use seismic::{BackendName, ExecutorSelector};
use std::num::{NonZeroU64, NonZeroUsize};

/// The planned device by Seismic identity. The selector, not a name or
/// ordinal, is what the executing process resolves and opens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedDevice {
    selector: ExecutorSelector,
    backend: BackendName,
    name: String,
    tensor_operations: bool,
    /// Its largest single allocation, as discovery reports it: every single
    /// device/upload allocation (workspace arena, prefill arena, weight tensor,
    /// state slab, graph slot buffer, and bank lent/pool allocation) must fit.
    max_allocation_bytes: u64,
    /// How its host tier is held, where it has one
    /// (`SelectedDevice::host_tier`).
    host: Option<HostTier>,
    /// The executor and what its selection's fit questions read
    /// (`SelectedDevice::reading`): what the assessment's room asks of `Fit`
    /// ([`StableRoom::of`]).
    executor: seismic::Executor,
    reading: FitReading,
    /// What its recorded graphs are priced at for their census, and
    /// whether that is the device's own cost or its backend's bound
    /// (`SelectedDevice::graph_cost`).
    graph_pricing: crate::platform::GraphPricing,
}

impl PlannedDevice {
    /// How it makes its native allocations, as discovery reports them
    /// (`seismic::Limits::allocations`): what its pools' blocks are.
    pub fn allocations(&self) -> seismic::NativeAllocations {
        self.executor.limits().allocations()
    }

    /// Maximum single device allocation size reported by the executor.
    pub fn max_allocation_bytes(&self) -> u64 {
        self.max_allocation_bytes
    }

    pub fn selector(&self) -> ExecutorSelector {
        self.selector
    }

    pub fn backend(&self) -> BackendName {
        self.backend
    }

    pub fn properties(&self) -> Option<seismic::device::DeviceProperties> {
        self.executor.properties()
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether the device forms Metal tensor operations
    /// (`Executor::forms_tensor_operations`).
    pub fn tensor_operations(&self) -> bool {
        self.tensor_operations
    }

    /// Whether large compute-heavy prefill runs bypass CUDA graph replay
    /// (`Executor::prefers_direct_prefill`).
    pub fn prefers_direct_prefill(&self) -> bool {
        self.executor.prefers_direct_prefill()
    }

    /// How its host tier is held, where it has one
    /// (`SelectedDevice::host_tier`).
    pub fn host_tier(&self) -> Option<HostTier> {
        self.host
    }

    /// What its recorded graphs hold for their census.
    pub fn graph_cost(&self) -> seismic::GraphCost {
        self.graph_pricing.cost()
    }

    /// Whether its graphs are priced at the device's own cost or its
    /// backend's bound.
    pub fn graph_pricing(&self) -> crate::platform::GraphPricing {
        self.graph_pricing
    }

    pub fn topology(&self) -> &seismic::DeviceTopology {
        &self.reading.topology
    }

    pub fn executor(&self) -> &seismic::Executor {
        &self.executor
    }

    pub fn status(&self) -> &seismic::Status {
        &self.reading.status
    }
}

/// Strictly smaller drafting-slot row classes below `max_drafting_slots`,
/// largest first (down to 1), derived from `perchcore_batching::row_classes`
/// so every step shrinks the drafter's maximum batched readout class.
fn drafting_slots_ladder(max_drafting_slots: usize) -> Vec<usize> {
    let mut classes = perchcore_batching::row_classes(max_drafting_slots);
    classes.retain(|&slots| slots < max_drafting_slots);
    classes.reverse();
    classes
}

/// Strictly smaller prefill row classes below `max_prefill_rows` down to
/// `VERIFY_ROWS` (inclusive), largest first, derived from
/// `perchcore_batching::row_classes` so single-allocation shortfalls on
/// `prefill_arena` step prefill rows down before rejecting.
fn prefill_rows_ladder(max_prefill_rows: usize) -> Vec<usize> {
    let floor = perchcore_kernels::constants::VERIFY_ROWS as usize;
    let mut classes = perchcore_batching::row_classes(max_prefill_rows);
    classes.retain(|&rows| rows < max_prefill_rows && rows >= floor);
    classes.reverse();
    classes
}

/// The most launches a prompt group chains for `context_limit` under `limits`:
/// every chunk of a whole-context prompt. Single owner shared by execution
/// planning, assessment tier sizing, and group-class reservation.
pub fn prompt_places_at(limits: ResourceLimits, context_limit: u64) -> u64 {
    context_limit.div_ceil(limits.max_launch_rows as u64)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedPolicy {
    path: ExecutionPath,
    method: PlannedMethod,
    codec: KvCodec,
    selection: ComponentSelection,
    limits: ResourceLimits,
}

impl ResolvedPolicy {
    pub fn path(&self) -> ExecutionPath {
        self.path
    }

    pub fn method(&self) -> PlannedMethod {
        self.method
    }

    pub fn codec(&self) -> KvCodec {
        self.codec
    }

    pub fn selection(&self) -> ComponentSelection {
        self.selection
    }

    pub fn limits(&self) -> ResourceLimits {
        self.limits
    }
}

/// The only startup value a program factory and allocator should consume.
/// Every field is immutable after the checked constructor returns.
///
/// Its device, load, program and resource plans are boxed, the draft's
/// boxes kept as it is admitted ([`ExecutionPlanDraft::admit`]): they are
/// nearly all of a plan's bytes, which every frame that moves or clones a
/// plan would otherwise hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlan {
    device: Box<PlannedDevice>,
    components: ComponentPlan,
    load: Box<ModelLoadPlan>,
    programs: Box<ProgramPlan>,
    resources: Box<ResourcePlan>,
    capabilities: CapabilityPlan,
    policy: ResolvedPolicy,
}

/// Model topology on a backend: everything planning derives without a
/// device. A load's [`ExecutionPlanDraft`] is this plan on its selected
/// device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendPlan {
    backend: BackendName,
    components: ComponentPlan,
    load: ModelLoadPlan,
    programs: ProgramPlan,
    capabilities: CapabilityPlan,
    policy: ResolvedPolicy,
}

impl BackendPlan {
    pub fn backend(&self) -> BackendName {
        self.backend
    }

    pub fn programs(&self) -> &ProgramPlan {
        &self.programs
    }

    pub fn policy(&self) -> &ResolvedPolicy {
        &self.policy
    }

    pub fn load(&self) -> &ModelLoadPlan {
        &self.load
    }
}

/// Model topology and device choice before physical storage admission. Native
/// programs and their Seismic-owned graph storage can be prepared from this
/// value; only `admit` constructs an executable plan with resource ownership.
///
/// Its device, load and program plans are boxed: they are nine tenths of a
/// draft's bytes, which every frame that moves, clones or compares a draft
/// (each candidate of a placement search) would otherwise hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionPlanDraft {
    device: Box<PlannedDevice>,
    components: ComponentPlan,
    load: Box<ModelLoadPlan>,
    programs: Box<ProgramPlan>,
    capabilities: CapabilityPlan,
    policy: ResolvedPolicy,
    /// Sharded multi-GPU ranks (`ShardedMeshExecutor`) do not park a drafter
    /// in host RAM during prefill, so `settle_bank` must never size `pass`
    /// assuming `parks_drafter_for_prefill`.
    forbid_drafter_parking: bool,
}

impl ExecutionPlanDraft {
    /// The draft of a load that traces its routes: the bank it streams
    /// through records each decode-form step's choices and keys, which every
    /// layer's route writes (`ExpertBankPlan::recording`).
    pub fn recording_routes(mut self) -> Self {
        self.load.recorded_routes = true;
        self
    }

    pub fn device(&self) -> &PlannedDevice {
        &self.device
    }

    pub fn programs(&self) -> &ProgramPlan {
        &self.programs
    }

    pub fn policy(&self) -> &ResolvedPolicy {
        &self.policy
    }

    pub fn load(&self) -> &ModelLoadPlan {
        &self.load
    }

    /// Derive a rank-sharded [`ExecutionPlanDraft`] by replacing its load plan
    /// with `sharded_load` and recomputing its [`ProgramPlan`] for
    /// `sharded_definition`.
    pub fn with_sharded_load(
        mut self,
        sharded_definition: &ModelDefinition,
        sharded_load: ModelLoadPlan,
    ) -> Result<Self, PlanError> {
        *self.programs = sharded_load.program_plan(sharded_definition, self.policy.codec)?;
        self.load = Box::new(sharded_load);
        self.forbid_drafter_parking = true;
        Ok(self)
    }

    /// Store each readout scope in its prepared form (planes where its
    /// readers certify classes) before graph resources or persistent
    /// residency are admitted; a load `room` does not hold them in keeps
    /// every scope packed.
    pub fn finalize_readout(
        mut self,
        definition: &ModelDefinition,
        choices: &[ReadoutClassChoice],
        budget: &super::MemoryBudget,
    ) -> Result<Self, PlanError> {
        let canonical = self.clone();
        self.load = Box::new(
            self.load
                .finalize_readout(choices)
                .map_err(PlanError::InvalidDefinition)?,
        );
        *self.programs = self.load.program_plan(definition, self.policy.codec)?;
        let check_budget = if self.load.bank.as_ref().is_none_or(|bank| bank.whole())
            && super::bank::routed_experts(definition).unwrap_or(0) > 0
        {
            budget.for_streamable_whole()
        } else {
            *budget
        };
        if !choices.is_empty()
            && check_budget
                .fit_whole(&self, &self.memory_charge_for_budget(definition, &check_budget)?)?
                .short
                .is_some()
        {
            return canonical.finalize_readout(definition, &[], budget);
        }
        Ok(self)
    }

    /// The draft whose expert bank, where it has one, holds a CPU site's
    /// words and buffers for exactly the streamed layers its qualification
    /// admitted one for or holds one awaiting its verdict (`sited` of the
    /// bank, `ExpertBankPlan::with_sites`),
    /// before graph resources or persistent residency are admitted: the
    /// charge follows admission.
    pub fn finalize_sites(
        mut self,
        sited: impl FnOnce(&super::ExpertBankPlan) -> Result<Vec<super::LayerSite>, String>,
    ) -> Result<Self, PlanError> {
        if let Some(bank) = self.load.bank.take() {
            let sited = sited(&bank).map_err(PlanError::ResourcePlanning)?;
            self.load.bank = Some(bank.with_sites(sited).map_err(PlanError::ResourcePlanning)?);
        }
        Ok(self)
    }

    /// Each streamed layer's request of its CPU site's verdict of the
    /// measurement job, where it holds a site: what a load prices the site
    /// on, and what a tool asks the job for before a load. The one
    /// derivation of the plan's sites: the kernels of the load's backend
    /// that serve one (`BankSite::served`), its form, and `profile`'s
    /// requirement of it (`site_requirement`: none where it approves no CPU
    /// site). By layer of the bank; none without one.
    pub fn site_requests(
        &self,
        profile: &crate::ResolvedNumericalProfile,
    ) -> Result<Vec<Option<crate::assessment::SiteRequest>>, String> {
        let Some(bank) = self.load.expert_bank() else {
            return Ok(Vec::new());
        };
        (0..bank.layers().len())
            .map(|layer| {
                let scope = bank.layers()[layer].scope;
                let index = bank.layers()[layer].sublayer();
                let (slot, binding) = match scope {
                    perchcore_family_contracts::WeightScope::DraftSublayer(_) => {
                        match self.programs.drafter() {
                            Some(crate::DrafterProgramPlan::Draft(draft)) => draft
                                .blocks()
                                .get(index.block as usize)
                                .and_then(|block| block.bank())
                                .ok_or_else(|| format!("{scope:?} has no bank entries"))?,
                            _ => return Err(format!("{scope:?} has no draft program")),
                        }
                    }
                    perchcore_family_contracts::WeightScope::HeadSublayer(_) => {
                        match self.programs.drafter() {
                            Some(crate::DrafterProgramPlan::Head(head)) => head
                                .bank(index.block as usize)
                                .ok_or_else(|| format!("{scope:?} has no bank entries"))?,
                            _ => return Err(format!("{scope:?} has no head program")),
                        }
                    }
                    _ => self
                        .programs
                        .target()
                        .blocks()
                        .get(index.block as usize)
                        .and_then(|block| block.bank())
                        .ok_or_else(|| format!("{scope:?} has no bank entries"))?,
                };
                if !bank.sited(layer) || !crate::native::BankSite::served(slot, binding, self.device.backend)? {
                    return Ok(None);
                }
                let form = crate::native::SiteForm::of(slot);
                let weights = binding
                    .record
                    .gate
                    .map(|t| t.resident)
                    .into_iter()
                    .chain([binding.record.up.resident, binding.record.down.resident]);
                Ok(profile
                    .site_requirement(form.activation.dtype(), weights)
                    .map(|requirement| crate::assessment::SiteRequest::of(&binding, form, requirement)))
            })
            .collect()
    }

    /// The draft's assessment charge at the model's context under structural capacity.
    fn memory_charge(&self, definition: &ModelDefinition) -> Result<AssessmentMemoryCharge, PlanError> {
        crate::assessment::execution_memory_charge(definition, self).map_err(charge_error)
    }

    /// The draft's assessment charge at the model's context priced against `budget`.
    fn memory_charge_for_budget(
        &self,
        definition: &ModelDefinition,
        budget: &super::MemoryBudget,
    ) -> Result<AssessmentMemoryCharge, PlanError> {
        crate::assessment::execution_memory_charge_for_budget(definition, self, budget).map_err(charge_error)
    }

    /// What the draft allocates in the device's allocation domain at the
    /// model's context, derived from the single [`StoreDemands`] owner.
    pub(crate) fn allocation_bytes(&self, definition: &ModelDefinition) -> Result<u64, PlanError> {
        self.memory_charge(definition)?
            .store_demands(self.device.topology(), self.device.executor())
            .map(|demands| demands.allocation_bytes())
            .map_err(PlanError::ResourcePlanning)
    }

    /// The draft with its linked host tier (its records in host storage)
    /// sized at load: the most host slots' records
    /// (`ExpertBankPlan::host_charge`, the steps where it rises, up to every
    /// expert, `ExpertBankPlan::host_ceiling`) the room host RAM holds beside
    /// the load's charge at the tier's floor
    /// (`room`'s [`SettleRoom::host_left`]: the load's held reading, the
    /// assessment's stable fit); none past its floor beside a bank
    /// of every expert, which misses nothing. The tier's
    /// size is this load-time decision. A tier of every expert is read in at
    /// load behind every step's reads (`Prefetch::cover`); a smaller one
    /// starts empty and fills by use (file misses, the hints' reads and a
    /// prompt's seeds land into it).
    ///
    /// `charge` is the draft's, which holds the tier at its floor, as the
    /// bank commits it at load: a size's charge is it with the tier's growth
    /// past the floor in host storage beside it, the one term the size
    /// moves.
    ///
    /// Every file miss lands in a tier record, so the tier's floor, its
    /// landing reserve (`ExpertBankPlan::host_records` at no host slot: a
    /// request's misses and the hints' records, every staging record's
    /// landing at once), is what makes a step live: a reading that admits
    /// not even the floor fails with a typed `HostStaging` capacity shortfall,
    /// never as an unsupported model.
    fn with_host_tier(
        mut self,
        charge: &AssessmentMemoryCharge,
        budget: &super::MemoryBudget,
    ) -> Result<Result<Self, crate::CapacityError>, PlanError> {
        if self.device.host != Some(HostTier::Linked) {
            return Ok(Ok(self));
        }
        let Some(ceiling) = self.bank().host_ceiling().filter(|&ceiling| ceiling > 0 && !self.bank().whole()) else {
            return Ok(Ok(self));
        };
        if let Some((required, available, _)) = budget.host_shortfall(&self, charge, 0)? {
            return Ok(Err(crate::CapacityError::new(
                crate::ResourceKind::HostStaging,
                required,
                available,
            )));
        }
        let bank = self.bank();
        let host_charge = |slots: u64| bank.host_charge(slots).map_err(PlanError::ResourcePlanning);
        let prefill_host = bank.prefill_idle_host_bytes;
        let left = |slots: u64| -> Result<i64, PlanError> {
            let growth = bank
                .host_cache(slots)
                .map_err(PlanError::ResourcePlanning)?
                .saturating_add(prefill_host);
            budget.host_left(&self, charge, growth)
        };
        // The most host memory admits.
        let points = rising(0, ceiling, &host_charge)?;
        let mut most = points[0];
        for &host in &points {
            if left(host)? < 0 {
                break;
            }
            most = host;
        }
        self.bank_mut().host_slots = most;
        Ok(Ok(self))
    }

    /// Clone only the draft's `ExpertBankPlan` resized to `slots` (preserving
    /// its unallocated-KV device-capacity `ceiling`) at `PassLaunches::FLOOR`
    /// and size its linked host tier against `budget` beside `charge`, without
    /// cloning `ModelLoadPlan` or `ProgramPlan`.
    pub(crate) fn bank_at_slots_with_host_tier(
        &self,
        slots: u64,
        charge: &AssessmentMemoryCharge,
        budget: &super::MemoryBudget,
    ) -> Result<Result<super::ExpertBankPlan, crate::CapacityError>, PlanError> {
        let mut bank = self.bank().clone();
        if slots < bank.floor() || slots > bank.max_slots() {
            return Err(PlanError::Topology(
                "an expert bank holds from its floor to its ceiling, at most every expert of each layer",
            ));
        }
        bank.slots = slots;
        bank.ceiling = bank.ceiling.max(slots).min(bank.max_slots());
        bank.resident = bank.whole_at(slots);
        bank.pass = PassLaunches::FLOOR;
        if self.device.host != Some(HostTier::Linked) {
            return Ok(Ok(bank));
        }
        let Some(ceiling) = bank.host_ceiling().filter(|&ceiling| ceiling > 0 && !bank.whole()) else {
            return Ok(Ok(bank));
        };
        if let Some((required, available, _)) = budget.host_shortfall(self, charge, 0)? {
            return Ok(Err(crate::CapacityError::new(
                crate::ResourceKind::HostStaging,
                required,
                available,
            )));
        }
        let host_charge = |host_slots: u64| bank.host_charge(host_slots).map_err(PlanError::ResourcePlanning);
        let left = |host_slots: u64| -> Result<i64, PlanError> {
            let growth = bank.host_cache(host_slots).map_err(PlanError::ResourcePlanning)?;
            budget.host_left(self, charge, growth)
        };
        let points = rising(0, ceiling, &host_charge)?;
        let mut most = points[0];
        for &host in &points {
            if left(host)? < 0 {
                break;
            }
            most = host;
        }
        bank.host_slots = most;
        Ok(Ok(bank))
    }

    /// The host RAM `charge`, the draft's with its tier at its floor, leaves
    /// in `budget` beside a tier of `slots`: negative where it does not fit.
    fn host_left(&self, charge: &AssessmentMemoryCharge, budget: &super::MemoryBudget, slots: u64) -> Result<i64, PlanError> {
        let growth = self.bank().host_cache(slots).map_err(PlanError::ResourcePlanning)?;
        budget.host_left(self, charge, growth)
    }

    /// Whether host memory fails to admit even the linked host tier's landing
    /// reserve beside `charge` (its tier at its floor): returns a typed
    /// `NoBank::Short` on `ResourceKind::HostStaging` rather than
    /// `UnstreamedExperts::Untiered`, since the device supports a host tier
    /// and is simply short of host RAM.
    fn host_short(&self, charge: &AssessmentMemoryCharge, budget: &super::MemoryBudget) -> Result<Option<NoBank>, PlanError> {
        let tiered = self.bank().host_ceiling().is_some_and(|ceiling| ceiling > 0) && !self.bank().whole();
        if self.device.host != Some(HostTier::Linked) || !tiered {
            return Ok(None);
        }
        Ok(budget.host_shortfall(self, charge, 0)?.map(|(required, available, deficit_bytes)| NoBank::Short {
            resource: crate::ResourceKind::HostStaging,
            deficit_bytes,
            required,
            available,
            single_allocation: false,
        }))
    }

    /// The draft's expert bank, which a streamed plan holds.
    fn bank_mut(&mut self) -> &mut super::ExpertBankPlan {
        self.load.bank.as_mut().expect("a streamed plan holds its bank")
    }

    /// The draft of an elastic load as its assessment plans it, in the
    /// stable fit's room ([`StableRoom`]), with its charge: its experts
    /// placed whole where they fit ([`Self::placed`]), else streamed at the
    /// pass the plan's `prices` settle ([`Unplaced::streamed`]). A load no
    /// plan holds is refused with why.
    pub fn with_bank<C: HeldCharge>(
        self,
        definition: &ModelDefinition,
        bound: Option<WeightBound>,
        prices: &Priced<super::PlanPrices>,
    ) -> Result<ChargedDraft<C>, PlanError> {
        let budget = super::MemoryBudget::of_stable(&self.device)?;
        match self.placed(definition, bound, prices, &budget)? {
            Placed::Whole(whole) => Ok(whole),
            Placed::Short(short) => short.streamed(definition, prices, &budget),
        }
    }

    /// A load's first stage, its placement: its experts whole, in a whole
    /// bank or as their own allocations, wherever `budget` holds them under
    /// the load's own `bound` ([`Self::place`]), decided from memory alone;
    /// or what streaming them starts from ([`Unplaced`]). The figures it
    /// decided on are reported (`the load's experts are placed`).
    pub fn placed<C: HeldCharge>(
        self,
        definition: &ModelDefinition,
        bound: Option<WeightBound>,
        prices: &Priced<super::PlanPrices>,
        budget: &super::MemoryBudget,
    ) -> Result<Placed<C>, PlanError> {
        let mut held = HeldCharges::default();
        let capacity = budget.capacity();
        let held_bound = HeldBound::of(bound, capacity);
        let Placement { figures, outcome } = self.place(definition, held_bound, prices, &mut held, budget, &mut load_confirm(budget))?;
        figures.report();
        Ok(match outcome {
            Placing::Whole { draft, charge, found: () } => Placed::Whole(ChargedDraft { draft, charge }),
            Placing::Short { ceiling, short } => Placed::Short(Unplaced { draft: self, ceiling, bound, held, short }),
            Placing::None(no) => return Err(refusal(no)),
        })
    }

    /// A load's experts streamed, whatever whole form `budget` holds them
    /// in: what a `PlanForm::Streamed` load streams from ([`Unplaced::streamed`]).
    /// A load whose experts cannot stream is refused with why.
    pub fn streaming<C: HeldCharge>(
        self,
        definition: &ModelDefinition,
        bound: Option<WeightBound>,
        budget: &super::MemoryBudget,
    ) -> Result<Unplaced<C>, PlanError> {
        let draft = self.with_streamed_embedding(definition)?.unwrap_or(self);
        let capacity = budget.capacity();
        match draft.bank_ceiling(definition, HeldBound::of(bound, capacity), None)? {
            Ok(ceiling) => Ok(Unplaced { draft, ceiling, bound, held: HeldCharges::default(), short: None }),
            Err(no) => Err(refusal(no)),
        }
    }

    /// How a load holds its experts under `bound` ([`HeldBound`]), the one
    /// decision a load and its assessment share, in two stages: placed
    /// whole where `budget` holds them so ([`Self::place`]), from memory
    /// alone; else streamed, in the bank and host tier `budget` holds beside
    /// the plan's mandatory part, its arena among it, at the pass `prices`
    /// settle ([`Self::streamed_in`]). Each way of holding the
    /// experts is charged once ([`HeldCharges`]), and each plan confirmed by
    /// `confirm`, which judges a plan by its charge, giving what it found or
    /// the bytes the plan is short. The draft held comes with the charge it
    /// admitted.
    pub fn with_held_experts<T, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        bound: HeldBound,
        prices: &Priced<super::PlanPrices>,
        budget: &super::MemoryBudget,
        mut confirm: impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(ChargedDraft, T), NoBank>, E> {
        let mut held = HeldCharges::<AssessmentMemoryCharge>::default();
        let ceiling = match self.place(definition, bound, prices, &mut held, budget, &mut confirm)?.outcome {
            Placing::Whole { draft, charge, found } => return Ok(Ok((ChargedDraft { draft, charge }, found))),
            Placing::Short { ceiling, .. } => ceiling,
            Placing::None(no) => return Ok(Err(no)),
        };
        Ok(self.streamed_in(ceiling, bound, definition, prices, &mut held, budget, &mut confirm)?
            .map(|(draft, charge, found)| (ChargedDraft { draft, charge }, found)))
    }

    fn place<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        bound: HeldBound,
        prices: &Priced<super::PlanPrices>,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Placement<C, T>, E> {
        let mut figures = PlacementFigures { pricing: self.device.graph_pricing, form: None, bank: None, resident: None };
        let placed = |figures, outcome| Ok(Placement { figures, outcome });
        let ceiling = match self.bank_ceiling(definition, bound, Some(prices))? {
            Ok(ceiling) => ceiling,
            Err(NoBank::Unstreamed(reason)) => {
                let mut outcome = self.place_whole_resident(definition, bound, held, budget, confirm, &mut figures, &reason)?;
                if matches!(outcome, Err(NoBank::Short { .. }))
                    && self.policy.method.drafts()
                    && self.policy.limits.max_drafting_slots > 1
                {
                    for slots in drafting_slots_ladder(self.policy.limits.max_drafting_slots) {
                        let stepped = self.with_drafting_slots_cap(slots);
                        match stepped.place_whole_resident(definition, bound, held, budget, confirm, &mut figures, &reason)? {
                            Ok(found) => {
                                outcome = Ok(found);
                                break;
                            }
                            Err(short @ NoBank::Short { deficit_bytes, .. }) => {
                                if let Err(NoBank::Short { deficit_bytes: least, .. }) = &outcome {
                                    if deficit_bytes < *least {
                                        outcome = Err(short);
                                    }
                                }
                            }
                            Err(_) => {}
                        }
                    }
                }
                if matches!(
                    outcome,
                    Err(NoBank::Short { single_allocation: true, .. })
                ) && self.policy.limits.max_prefill_rows > perchcore_kernels::constants::VERIFY_ROWS as usize
                {
                    for rows in prefill_rows_ladder(self.policy.limits.max_prefill_rows) {
                        let stepped = self.with_prefill_rows_cap(rows);
                        match stepped.place_whole_resident(definition, bound, held, budget, confirm, &mut figures, &reason)? {
                            Ok(found) => {
                                outcome = Ok(found);
                                break;
                            }
                            Err(short @ NoBank::Short { deficit_bytes, .. }) => {
                                if let Err(NoBank::Short { deficit_bytes: least, .. }) = &outcome {
                                    if deficit_bytes < *least {
                                        outcome = Err(short);
                                    }
                                }
                            }
                            Err(_) => {}
                        }
                    }
                }
                if matches!(outcome, Err(NoBank::Short { .. })) && self.bank_decode_rows() > 8 {
                    let stepped = self.with_decode_rows_cap(8);
                    match stepped.place_whole_resident(definition, bound, held, budget, confirm, &mut figures, &reason)? {
                        Ok(found) => outcome = Ok(found),
                        Err(short @ NoBank::Short { deficit_bytes, .. }) => {
                            if let Err(NoBank::Short { deficit_bytes: least, .. }) = &outcome {
                                if deficit_bytes < *least {
                                    outcome = Err(short);
                                }
                            }
                        }
                        Err(_) => {}
                    }
                }
                if matches!(outcome, Err(NoBank::Short { .. })) {
                    if let Some(streamed) = self.with_streamed_embedding(definition)? {
                        let retry = streamed.place(definition, bound, prices, held, budget, confirm)?;
                        if matches!(retry.outcome, Placing::Whole { .. }) {
                            return Ok(retry);
                        }
                    }
                }
                return match outcome {
                    Ok((draft, charge, found)) => placed(figures, Placing::Whole { draft, charge, found }),
                    Err(no) => placed(figures, Placing::None(no)),
                };
            }
            Err(no @ NoBank::Bound { .. }) => {
                if let Some(streamed) = self.with_streamed_embedding(definition)? {
                    return streamed.place(definition, bound, prices, held, budget, confirm);
                }
                return placed(figures, Placing::None(no));
            }
            Err(no) => return placed(figures, Placing::None(no)),
        };
        if self.load.bank.as_ref().is_some_and(|bank| !bank.reaches_whole()) {
            return placed(figures, Placing::Short { ceiling, short: None });
        }
        let whole_budget = budget.for_streamable_whole();
        let mut last_short = match self.try_place_whole_streamable(
            &ceiling,
            definition,
            bound,
            held,
            &whole_budget,
            confirm,
            &mut figures,
        )? {
            Ok((draft, charge, found)) => return placed(figures, Placing::Whole { draft, charge, found }),
            Err(short) => short,
        };
        let keep_closer = |last: &mut Option<(u64, u64)>, next: Option<(u64, u64)>| {
            if let Some(short) = next {
                if last.is_none_or(|(req, avail)| short.0.saturating_sub(short.1) < req.saturating_sub(avail)) {
                    *last = Some(short);
                }
            }
        };
        // Step down `max_drafting_slots` (preserving full proposal width and
        // full prefill rows) before giving up on Whole/Resident placement for
        // a streamable MoE model with a drafter: avoids letting 16-32x batched
        // draft readout workspace (~130-240 MB) push a fitting model off the
        // cliff into Streamed.
        if self.policy.method.drafts() && self.policy.limits.max_drafting_slots > 1 {
            for slots in drafting_slots_ladder(self.policy.limits.max_drafting_slots) {
                let stepped = self.with_drafting_slots_cap(slots);
                let stepped_ceiling = BankCeiling {
                    whole: ceiling.whole.with_drafting_slots_cap(slots),
                    ceiling: ceiling.ceiling,
                    places: ceiling.places,
                };
                let mut stepped_figures = PlacementFigures {
                    pricing: self.device.graph_pricing,
                    form: None,
                    bank: None,
                    resident: None,
                };
                match stepped.try_place_whole_streamable(
                    &stepped_ceiling,
                    definition,
                    bound,
                    held,
                    &whole_budget,
                    confirm,
                    &mut stepped_figures,
                )? {
                    Ok((draft, charge, found)) => {
                        return placed(stepped_figures, Placing::Whole { draft, charge, found });
                    }
                    Err(short) => keep_closer(&mut last_short, short),
                }
            }
        }
        // If Whole/Resident is still slightly short due to the elastic
        // `prefill_arena` (e.g. 240 MB at 1024 rows), step `max_prefill_rows`
        // down to `WHOLE_PREFILL_ROWS_FLOOR` (256 rows, still GEMM-saturated)
        // before falling into Streamed.
        const WHOLE_PREFILL_ROWS_FLOOR: usize = 256;
        if self.policy.limits.max_prefill_rows > WHOLE_PREFILL_ROWS_FLOOR {
            let (base, base_whole) = if self.policy.method.drafts() && self.policy.limits.max_drafting_slots > 1 {
                (self.with_drafting_slots_cap(1), ceiling.whole.with_drafting_slots_cap(1))
            } else {
                (self.clone(), ceiling.whole.clone())
            };
            for rows in prefill_rows_ladder(base.policy.limits.max_prefill_rows)
                .into_iter()
                .filter(|&rows| rows >= WHOLE_PREFILL_ROWS_FLOOR)
            {
                let stepped = base.with_prefill_rows_cap(rows);
                let places = prompt_places_at(stepped.policy.limits, definition.decoder.context_limit).max(1);
                let stepped_whole = base_whole.with_prefill_rows_cap(rows).with_chain(places)?;
                let stepped_ceiling = BankCeiling {
                    whole: stepped_whole,
                    ceiling: ceiling.ceiling,
                    places: NonZeroUsize::new(usize::try_from(places).unwrap_or(usize::MAX))
                        .map_or(ceiling.places, PassLaunches::new),
                };
                let mut stepped_figures = PlacementFigures {
                    pricing: self.device.graph_pricing,
                    form: None,
                    bank: None,
                    resident: None,
                };
                match stepped.try_place_whole_streamable(
                    &stepped_ceiling,
                    definition,
                    bound,
                    held,
                    &whole_budget,
                    confirm,
                    &mut stepped_figures,
                )? {
                    Ok((draft, charge, found)) => {
                        return placed(stepped_figures, Placing::Whole { draft, charge, found });
                    }
                    Err(short) => keep_closer(&mut last_short, short),
                }
            }
        }
        if let Some(streamed) = self.with_streamed_embedding(definition)? {
            let retry = streamed.place(definition, bound, prices, held, budget, confirm)?;
            if matches!(retry.outcome, Placing::Whole { .. }) {
                return Ok(retry);
            }
        }
        placed(figures, Placing::Short { ceiling, short: last_short })
    }

    #[allow(clippy::too_many_arguments)]
    fn try_place_whole_streamable<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        ceiling: &BankCeiling,
        definition: &ModelDefinition,
        bound: HeldBound,
        held: &mut HeldCharges<C>,
        whole_budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
        figures: &mut PlacementFigures,
    ) -> Result<Result<(Self, C, T), Option<(u64, u64)>>, E> {
        let mut last_short = None;
        let experts = ceiling.whole.bank().max_slots();
        let whole_cap = self.whole_pass_cap(definition)?;
        if ceiling.whole.bank().whole_at(ceiling.ceiling) {
            let mut fitting = Vec::new();
            for pass in super::pass_ladder(ceiling.places.min(whole_cap)) {
                let draft = ceiling.whole.resized(experts, experts, pass)?;
                let charge = held.charge(definition, &draft, whole_budget)?;
                let fit = whole_budget.fit_whole(&draft, charge.charge())?;
                figures.bank = Some(Need { fit: Some(fit), terms: NeedTerms::of(&draft, charge.charge())? });
                if fit.short.is_some() {
                    last_short = Some((fit.limiting_required, fit.limiting_available));
                    break;
                }
                fitting.push((draft, charge, fit));
            }
            for (draft, charge, fit) in fitting.into_iter().rev() {
                match confirm(&draft, charge.charge())? {
                    Ok(found) => {
                        debug_assert!(draft.bank().whole());
                        figures.form = Some(WholeForm::Bank);
                        return Ok(Ok((draft, charge, found)));
                    }
                    Err(_) => {
                        last_short = Some((fit.limiting_required, fit.limiting_available));
                    }
                }
            }
        }
        // Inelastic `WholeForm::Resident` holds zero elastic expert-bank cache
        // (`dev_bank_cache == 0`). When a streamable MoE falls back here after
        // elastic `WholeForm::Bank` missed (or was ineligible), require the
        // inelastic operating cushion (`for_streamable_resident()`) with no
        // startup-only fallback so tight loads choose elastic
        // `PlanForm::Streamed` instead of crashing with `FloorShort` on
        // Request 1 at the first OS RAM jitter or `dev_guarantee` rise.
        let resident_budget = whole_budget.for_streamable_resident();
        for places in self.whole_chains(definition, bound)?.into_iter().flatten() {
            let resident = self.held_whole_at(definition, places)?;
            let charge = held.charge(definition, &resident, &resident_budget)?;
            let fit = resident_budget.fit_whole_resident(&resident, charge.charge(), places)?;
            figures.resident = Some(Need { fit: Some(fit), terms: NeedTerms::of(&resident, charge.charge())? });
            if fit.short.is_some() {
                last_short = Some((fit.limiting_required, fit.limiting_available));
            } else {
                match confirm(&resident, charge.charge())? {
                    Ok(found) => {
                        figures.form = Some(WholeForm::Resident);
                        return Ok(Ok((resident, charge, found)));
                    }
                    Err(_) => {
                        last_short = Some((fit.limiting_required, fit.limiting_available));
                    }
                }
            }
        }
        Ok(Err(last_short))
    }

    /// The second stage, for experts no whole plan holds: the bank the room
    /// holds beside the arena from `ceiling`, at the pass `prices` settle
    /// ([`Self::settle_bank`]), with the free records its model store's
    /// path needs at the slots it settles at ([`Self::with_paths`]), and
    /// its host tier ([`Self::with_host_tier`]),
    /// whose size leaves the charge as it is: the charge holds the tier at
    /// its floor. Experts the host cannot stream beside their tier are held
    /// as their own allocations within `bound`, whether the device holds
    /// them `confirm`'s, as experts that cannot stream are
    /// ([`Self::place`]).
    fn streamed_in<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        ceiling: BankCeiling,
        bound: HeldBound,
        definition: &ModelDefinition,
        prices: &Priced<super::PlanPrices>,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(Self, C, T), NoBank>, E> {
        // Once experts stream from storage, reclaim any untied target
        // embedding opportunistically held whole on Metal (`Layout::Rows32`):
        // keeping a ~500 MB embedding table whole steals resident expert slots
        // (~7 slots on Qwen4-35B-A3B), costing far more in expert SSD misses
        // than streaming the embedding costs under Metal's host-held `HoldQueue`.
        if let Some(streamed) = self.with_streamed_embedding(definition)? {
            let streamed_ceiling = match streamed.bank_ceiling(definition, bound, Some(prices))? {
                Ok(c) => c,
                Err(no) => return Ok(Err(no)),
            };
            return streamed.streamed_in(streamed_ceiling, bound, definition, prices, held, budget, confirm);
        }
        // `AdaptiveWidened` extends linear verify capacity (e.g. `M = 16` for
        // zero-cost PLD leaf-grafting) for resident/whole-bank loads where
        // wider verify rows carry zero streaming tax. Once experts stream from
        // storage (`streamed_in`), widening `decode_rows` past `proposals + 1`
        // doubles conveyor/staging VRAM (stealing resident expert slots) and
        // multiplies distinct SSD misses per verify pass, so collapse back to
        // the drafter's native width before settling the streamed bank.
        if let crate::PlannedMethod::DFlash {
            proposals,
            widths: crate::DraftWidths::AdaptiveWidened { .. },
        } = self.policy.method
        {
            let native_rows = u64::from(proposals).saturating_add(1);
            if ceiling.whole.bank().decode_rows() > native_rows {
                let narrowed = self.with_decode_rows_cap(native_rows);
                let narrow_ceiling = match narrowed.bank_ceiling_at(native_rows, definition, bound, Some(prices))? {
                    Ok(c) => c,
                    Err(no) => return Ok(Err(no)),
                };
                return narrowed.streamed_in(narrow_ceiling, bound, definition, prices, held, budget, confirm);
            }
        }
        // On a streamed MoE bank, target verify launches are bounded by
        // `decode_rows` (`<= VERIFY_ROWS = 16`). Keeping `max_drafting_slots`
        // at 16–32 for a block drafter (DFlash/DSpark) inflates the shared
        // readout workspace (`slots * proposals * vocab`) and recorded draft
        // graphs by ~160–240 MB, stealing resident expert slots for concurrent
        // draft batches that a streamed bank can never verify at once. Cap to 4
        // concurrent drafting slots while preserving full proposal width.
        const STREAMED_BLOCK_DRAFTING_SLOTS_CAP: usize = 4;
        if matches!(self.policy.method, crate::PlannedMethod::DFlash { .. })
            && self.policy.limits.max_drafting_slots > STREAMED_BLOCK_DRAFTING_SLOTS_CAP
        {
            let capped = self.with_drafting_slots_cap(STREAMED_BLOCK_DRAFTING_SLOTS_CAP);
            let capped_ceiling = BankCeiling {
                whole: ceiling.whole.with_drafting_slots_cap(STREAMED_BLOCK_DRAFTING_SLOTS_CAP),
                ceiling: ceiling.ceiling,
                places: ceiling.places,
            };
            return capped.streamed_in(capped_ceiling, bound, definition, prices, held, budget, confirm);
        }
        let (ceiling, settled) = match self.with_paths(ceiling, bound, definition, prices, held, budget, confirm)? {
            Ok(settled) => settled,
            Err(no) => return Ok(Err(no)),
        };
        let fallback_err = match settled {
            Ok((draft, charge, found)) => match draft.with_host_tier(charge.charge(), budget)? {
                Ok(draft) => return Ok(Ok((draft, charge, found))),
                Err(short) => {
                    let deficit_bytes = NonZeroU64::new(short.lacks())
                        .expect("invariant violated: host-tier shortfall has zero deficit");
                    NoBank::Short {
                        resource: short.resource,
                        deficit_bytes,
                        required: short.required,
                        available: short.available,
                        single_allocation: false,
                    }
                }
            },
            Err(err @ NoBank::Unstreamed(_)) => err,
            Err(no) => return Ok(Err(no)),
        };
        let Some(chains) = ceiling.whole.whole_chains(definition, bound)? else {
            return Ok(Err(fallback_err));
        };
        for places in chains {
            let resident = ceiling.whole.held_whole_at(definition, places)?;
            let charge = held.charge(definition, &resident, budget)?;
            if let Ok(found) = confirm(&resident, charge.charge())? {
                return Ok(Ok((resident, charge, found)));
            }
        }
        Ok(Err(fallback_err))
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn with_paths<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        mut ceiling: BankCeiling,
        bound: HeldBound,
        definition: &ModelDefinition,
        prices: &Priced<super::PlanPrices>,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(BankCeiling, Result<(Self, C, T), NoBank>), NoBank>, E> {
        let mut bank_prices = super::prices::measured(match prices {
            Priced::Measured(prices) => prices.of_bank(&ceiling.whole, definition)?,
            Priced::Pending(reason) => Priced::Pending(reason.clone()),
            Priced::Unavailable(reason) => Priced::Unavailable(reason.clone()),
        })?;
        if ceiling.whole.bank().paths == super::BankPaths::Unpriced {
            let places = ceiling.places;
            // Re-run `bank_ceiling` under `Some(prices)` — the single owner of
            // `with_bank_residency`, `window_ladder` stepdown, and `decode_rows`
            // fallback — so priced staging/reserve bytes that push the unpriced
            // window's floor past `bound` step down `window_slots` cleanly
            // instead of refusing a feasible `WeightBound`.
            ceiling = match self.bank_ceiling(definition, bound, Some(prices))? {
                Ok(mut priced) => {
                    priced.places = priced.places.min(places);
                    priced
                }
                Err(no) => return Ok(Err(no)),
            };
            bank_prices = super::prices::measured(match prices {
                Priced::Measured(prices) => prices.of_bank(&ceiling.whole, definition)?,
                Priced::Pending(reason) => Priced::Pending(reason.clone()),
                Priced::Unavailable(reason) => Priced::Unavailable(reason.clone()),
            })?;
        }
        let initial = bank_paths(&bank_prices, ceiling.whole.bank(), ceiling.ceiling)?;
        let base_whole = ceiling.whole.clone();
        let base_slots = ceiling.ceiling;
        let mut current_places = ceiling.places;
        loop {
            ceiling.places = current_places;
            let mut max_pass: Option<PassLaunches> = None;
            let (settled_paths, outcome, settles) = settle_bank_paths::<_, E>(initial, |paths| {
                if ceiling.whole.bank().paths != paths {
                    let whole = ceiling.whole.clone();
                    match self.rebuilt_from(&whole, definition, bound, CeilingPaths::Fixed, |load| {
                        load.with_bank_paths(paths)
                    })? {
                        Ok(mut rebuilt) => {
                            rebuilt.places = rebuilt.places.min(current_places);
                            ceiling = rebuilt;
                        }
                        Err(no) => return Ok((Err(no), None)),
                    }
                }
                let settled = self.settled_in(&ceiling, bound, definition, prices, held, budget, confirm)?;
                let next = match &settled {
                    Ok((draft, ..)) => {
                        let pass = draft.bank().pass;
                        max_pass = Some(max_pass.map_or(pass, |prev| prev.max(pass)));
                        Some(bank_paths(&bank_prices, draft.bank(), draft.bank().slots)?)
                    }
                    Err(_) => None,
                };
                Ok((Ok(settled), next))
            })?;
            let short = matches!(
                &outcome,
                Err(NoBank::Short { .. }) | Ok(Err(NoBank::Short { .. }))
            );
            if short {
                if let Some(tried) = max_pass.filter(|&tried| tried > PassLaunches::FLOOR) {
                    if let Some(smaller) = super::pass_ladder(current_places)
                        .into_iter()
                        .take_while(|&p| p < tried)
                        .last()
                    {
                        tracing::info!(
                            tried = tried.get(),
                            next_max_pass = smaller.get(),
                            settles,
                            "backing off bank pass after path settlement shortfall"
                        );
                        current_places = smaller;
                        ceiling = BankCeiling {
                            whole: base_whole.clone(),
                            ceiling: base_slots,
                            places: current_places,
                        };
                        continue;
                    }
                }
            }
            match outcome {
                Err(no) => return Ok(Err(no)),
                Ok(settled) => {
                    if let Ok((draft, ..)) = &settled {
                        let records = settled_paths.records();
                        tracing::info!(
                            slots = draft.bank().slots,
                            ahead = records.ahead,
                            reserve = records.reserve,
                            conveyor = draft.bank().conveyor_records(),
                            settles,
                            pass = draft.bank().pass.get(),
                            direct_prefill_once = draft.bank().direct_prefill_once,
                            pass_chunk_div = draft.bank().pass_chunk_div,
                            pass_experts_shared = draft.bank().pass_experts_shared,
                            "the bank's path records are settled"
                        );
                    }
                    return Ok(Ok((ceiling, settled)));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_with_ladder<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        ceiling: &BankCeiling,
        bound: HeldBound,
        definition: &ModelDefinition,
        prices: &Priced<super::PlanPrices>,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(Self, C, T), NoBank>, E> {
        let mut settled = Self::settle_bank(ceiling, bound, definition, prices, held, budget, confirm)?;
        if matches!(settled, Err(NoBank::Short { .. })) {
            for &w in &ceiling.whole.bank().window_ladder()[1..] {
                let candidate = match self.with_window(&ceiling.whole, definition, bound, w, CeilingPaths::Fixed)? {
                    Ok(mut c) => {
                        c.places = c.places.min(ceiling.places);
                        Self::settle_bank(&c, bound, definition, prices, held, budget, confirm)?
                    }
                    Err(no) => Err(no),
                };
                match candidate {
                    Ok(found) => {
                        settled = Ok(found);
                        break;
                    }
                    Err(short @ NoBank::Short { deficit_bytes, .. }) => {
                        if let Err(NoBank::Short { deficit_bytes: least, .. }) = &settled {
                            if deficit_bytes < *least {
                                settled = Err(short);
                            }
                        }
                    }
                    Err(_) => {}
                }
            }
        }
        Ok(settled)
    }

    #[allow(clippy::too_many_arguments)]
    fn place_whole_resident<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        bound: HeldBound,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
        figures: &mut PlacementFigures,
        reason: &UnstreamedExperts,
    ) -> Result<Result<(Self, C, T), NoBank>, E> {
        let Some(chains) = self.whole_chains(definition, bound)? else {
            return Ok(Err(NoBank::Unstreamed(reason.clone())));
        };
        // The longest tile-saturated chain the budget holds, each as `confirm` decides it.
        // When live headroom sits below structural capacity (e.g. an idle
        // 16 GB Mac whose OS leaves 8.9-10.7 GB below Metal's working set),
        // elastic KV history is allocated on demand after load: if no chain
        // holds full-context KV upfront, admit the longest chain whose full
        // workload fits structural capacity and whose actual startup demand
        // (`fit_startup`) fits live headroom.
        let mut last_short = None;
        let mut startup_fallback: Option<Box<(Self, C, super::WholeFit)>> = None;
        for places in chains {
            let resident = self.held_whole_at(definition, places)?;
            let charge = held.charge(definition, &resident, budget)?;
            let fit = budget.fit_whole_resident(&resident, charge.charge(), places)?;
            figures.resident = Some(Need { fit: Some(fit), terms: NeedTerms::of(&resident, charge.charge())? });
            if let Some(deficit_bytes) = fit.short {
                if budget.live_below_capacity()
                    && budget.fits_resident_capacity(&resident, charge.charge(), places)?
                {
                    let startup_fit = budget.fit_startup(&resident, charge.charge())?;
                    if let Some(startup_deficit) = startup_fit.short {
                        last_short = Some(NoBank::Short {
                            resource: limiting_resource(startup_fit.limiting),
                            deficit_bytes: startup_deficit,
                            required: startup_fit.limiting_required,
                            available: startup_fit.limiting_available,
                            single_allocation: startup_fit.single_allocation_short,
                        });
                    } else if startup_fallback.is_none() {
                        startup_fallback = Some(Box::new((resident, charge, startup_fit)));
                    }
                } else {
                    last_short = Some(NoBank::Short {
                        resource: limiting_resource(fit.limiting),
                        deficit_bytes,
                        required: fit.limiting_required,
                        available: fit.limiting_available,
                        single_allocation: fit.single_allocation_short,
                    });
                }
            } else {
                match confirm(&resident, charge.charge())? {
                    Ok(found) => {
                        figures.form = Some(WholeForm::Resident);
                        return Ok(Ok((resident, charge, found)));
                    }
                    Err(deficit_bytes) => {
                        last_short = Some(NoBank::Short {
                            resource: limiting_resource(fit.limiting),
                            deficit_bytes,
                            required: fit.limiting_required,
                            available: fit.limiting_available,
                            single_allocation: false,
                        });
                    }
                }
            }
        }
        if let Some(fallback) = startup_fallback {
            let (resident, charge, fit) = *fallback;
            figures.resident = Some(Need { fit: Some(fit), terms: NeedTerms::of(&resident, charge.charge())? });
            match confirm(&resident, charge.charge())? {
                Ok(found) => {
                    figures.form = Some(WholeForm::Resident);
                    return Ok(Ok((resident, charge, found)));
                }
                Err(deficit_bytes) => {
                    last_short = Some(NoBank::Short {
                        resource: limiting_resource(fit.limiting),
                        deficit_bytes,
                        required: fit.limiting_required,
                        available: fit.limiting_available,
                        single_allocation: false,
                    });
                }
            }
        }
        Ok(Err(last_short.unwrap_or_else(|| NoBank::Unstreamed(reason.clone()))))
    }

    #[allow(clippy::too_many_arguments)]
    fn settled_in<C: HeldCharge, T, E: From<PlanError>>(
        &self,
        ceiling: &BankCeiling,
        bound: HeldBound,
        definition: &ModelDefinition,
        prices: &Priced<super::PlanPrices>,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(Self, C, T), NoBank>, E> {
        let mut settled = self.settle_with_ladder(ceiling, bound, definition, prices, held, budget, confirm)?;
        if matches!(settled, Err(NoBank::Short { .. }))
            && self.policy.method.drafts()
            && self.policy.limits.max_drafting_slots > 1
        {
            for slots in drafting_slots_ladder(self.policy.limits.max_drafting_slots) {
                let stepped = self.with_drafting_slots_cap(slots);
                let stepped_ceiling = BankCeiling {
                    whole: ceiling.whole.with_drafting_slots_cap(slots),
                    ceiling: ceiling.ceiling,
                    places: ceiling.places,
                };
                match stepped.settle_with_ladder(&stepped_ceiling, bound, definition, prices, held, budget, confirm)? {
                    Ok(found) => {
                        settled = Ok(found);
                        break;
                    }
                    Err(short @ NoBank::Short { deficit_bytes, .. }) => {
                        if let Err(NoBank::Short { deficit_bytes: least, .. }) = &settled {
                            if deficit_bytes < *least {
                                settled = Err(short);
                            }
                        }
                    }
                    Err(_) => {}
                }
            }
        }
        if matches!(
            settled,
            Err(NoBank::Short { single_allocation: true, .. })
        ) && self.policy.limits.max_prefill_rows > perchcore_kernels::constants::VERIFY_ROWS as usize
        {
            for rows in prefill_rows_ladder(self.policy.limits.max_prefill_rows) {
                let stepped = self.with_prefill_rows_cap(rows);
                let places = prompt_places_at(stepped.policy.limits, definition.decoder.context_limit).max(1);
                let whole = ceiling.whole.with_prefill_rows_cap(rows).with_chain(places)?;
                let stepped_ceiling = BankCeiling {
                    whole,
                    ceiling: ceiling.ceiling,
                    places: NonZeroUsize::new(usize::try_from(places).unwrap_or(usize::MAX))
                        .map_or(ceiling.places, PassLaunches::new),
                };
                match stepped.settle_with_ladder(&stepped_ceiling, bound, definition, prices, held, budget, confirm)? {
                    Ok(found) => {
                        settled = Ok(found);
                        break;
                    }
                    Err(short @ NoBank::Short { deficit_bytes, .. }) => {
                        if let Err(NoBank::Short { deficit_bytes: least, .. }) = &settled {
                            if deficit_bytes < *least {
                                settled = Err(short);
                            }
                        }
                    }
                    Err(_) => {}
                }
            }
        }
        if matches!(settled, Err(NoBank::Short { .. })) && ceiling.whole.bank().decode_rows() > 8 {
            let stepped = self.with_decode_rows_cap(8);
            if let Ok(mut c8) = stepped.bank_ceiling_at(8, definition, bound, Some(prices))? {
                c8.places = c8.places.min(ceiling.places);
                match stepped.settle_with_ladder(&c8, bound, definition, prices, held, budget, confirm)? {
                    Ok(found) => settled = Ok(found),
                    Err(short @ NoBank::Short { deficit_bytes, .. }) => {
                        if let Err(NoBank::Short { deficit_bytes: least, .. }) = &settled {
                            if deficit_bytes < *least {
                                settled = Err(short);
                            }
                        }
                    }
                    Err(_) => {}
                }
            }
        }
        Ok(settled)
    }

    /// The structure every plan of the draft's bank is granted from: its
    /// bank built once, of every expert, and its ceiling, the most slots
    /// whose weights the device holds under `bound` (at most a banked
    /// draft's ceiling, which re-planning never raises), where the bank's
    /// curve ends, and its host tier's cap, which only a weight cap sets (at
    /// most a banked draft's, which re-planning never raises either); or
    /// why no bank streams under `bound`. Its floor, its program plan and
    /// everything but its slots and pass are of its structure alone, so each
    /// bank is that one resized ([`Self::resized`]), and its weights at any
    /// slots are that bank's less what its record reservations release
    /// (`ExpertBankPlan::resident_charge`). Its record tensors are reserved
    /// for every expert and commit their slots, each within the device's
    /// single allocation. Its prompt groups chain every chunk of a
    /// whole-context prompt (`with_chain`): a group's places are granted
    /// when it opens.
    /// The widest decode step (rows) this draft's expert bank needs decode
    /// reserves for: `1..=VERIFY_ROWS`, derived from actual decode concurrency
    /// (`conversations` bounded by `max_selected_rows` and `max_launch_slots`)
    /// and the active drafting width so plain decode or narrower drafters never
    /// pay a `VERIFY_ROWS = 16` residency tax.
    fn bank_decode_rows(&self) -> u64 {
        let decode_slots = self
            .policy
            .limits
            .conversations
            .get()
            .min(self.policy.limits.max_selected_rows)
            .min(self.policy.limits.max_launch_slots) as u64;
        let rows = if self.policy.method.drafts() {
            decode_slots
                .min(self.policy.limits.max_drafting_slots as u64)
                .saturating_mul(self.policy.method.draft_rows() as u64 + 1)
                .max(decode_slots)
        } else {
            decode_slots
        };
        rows.clamp(1, perchcore_kernels::constants::VERIFY_ROWS)
    }

    /// Clone this draft with `max_drafting_slots` capped to `max_drafting_slots`
    /// (`1..=self.policy.limits.max_drafting_slots`), preserving full proposal
    /// width while shrinking the drafter's batched readout workspace arena
    /// (`slots * proposals * vocab`) on tight `max_allocation_bytes` devices.
    fn with_drafting_slots_cap(&self, max_drafting_slots: usize) -> Self {
        let mut policy = self.policy.clone();
        policy.limits.max_drafting_slots = policy
            .limits
            .max_drafting_slots
            .min(max_drafting_slots.max(1));
        Self {
            policy,
            ..self.clone()
        }
    }

    /// Clone this draft with `max_prefill_rows` and `max_launch_rows` capped to
    /// `max_prefill_rows` (down to `VERIFY_ROWS`), shrinking the target prefill
    /// workspace arena on devices whose `max_allocation_bytes` cannot hold a
    /// wider prefill class.
    pub(crate) fn with_prefill_rows_cap(&self, max_prefill_rows: usize) -> Self {
        let mut policy = self.policy.clone();
        let floor = perchcore_kernels::constants::VERIFY_ROWS as usize;
        let min_launch = policy.limits.exported_logits_rows.max(floor);
        let cap = max_prefill_rows.clamp(min_launch, policy.limits.max_prefill_rows);
        policy.limits.max_prefill_rows = cap;
        policy.limits.max_launch_rows = policy.limits.max_launch_rows.min(cap).max(min_launch);
        policy.limits.max_launch_slots = policy
            .limits
            .max_launch_slots
            .min(policy.limits.max_launch_rows);
        policy.limits.max_selected_rows = policy
            .limits
            .max_selected_rows
            .min(policy.limits.max_launch_rows);
        policy.limits.max_drafting_slots = policy
            .limits
            .max_drafting_slots
            .min(policy.limits.max_launch_slots);
        Self {
            policy,
            ..self.clone()
        }
    }

    /// Clone this draft with its policy capped so no decode or verify launch
    /// exceeds `decode_rows` rows (used when stepping down from `VERIFY_ROWS`
    /// to fit tight memory budgets).
    fn with_decode_rows_cap(&self, decode_rows: u64) -> Self {
        let mut policy = self.policy.clone();
        let cap = decode_rows.clamp(1, perchcore_kernels::constants::VERIFY_ROWS) as usize;
        policy.method = policy.method.capped_to_decode_rows(decode_rows);
        policy.limits.max_launch_slots = policy.limits.max_launch_slots.min(cap);
        let min_selected = policy.limits.exported_logits_rows.min(policy.limits.max_selected_rows);
        policy.limits.max_selected_rows = policy.limits.max_selected_rows.min(cap).max(min_selected);
        policy.limits.max_drafting_slots = policy.limits.max_drafting_slots.min(policy.limits.max_launch_slots);
        if policy.method.drafts() {
            let rows_per_slot = policy.method.draft_rows() + 1;
            policy.limits.max_drafting_slots = policy.limits.max_drafting_slots.min((cap / rows_per_slot).max(1));
        }
        Self {
            policy,
            ..self.clone()
        }
    }

    fn bank_ceiling(&self, definition: &ModelDefinition, bound: HeldBound, prices: Option<&Priced<super::PlanPrices>>) -> Result<Result<BankCeiling, NoBank>, PlanError> {
        let decode_rows = self.bank_decode_rows();
        let res = self.bank_ceiling_at(decode_rows, definition, bound, prices)?;
        if matches!(res, Err(NoBank::Bound { .. } | NoBank::Unstreamed(UnstreamedExperts::Allocation { .. }))) && decode_rows > 8 {
            let stepped = self.with_decode_rows_cap(8);
            if let Ok(found) = stepped.bank_ceiling_at(8, definition, bound, prices)? {
                return Ok(Ok(found));
            }
        }
        Ok(res)
    }

    fn bank_ceiling_at(&self, decode_rows: u64, definition: &ModelDefinition, bound: HeldBound, prices: Option<&Priced<super::PlanPrices>>) -> Result<Result<BankCeiling, NoBank>, PlanError> {
        let substrate = match bank_substrate(
            self.device.backend,
            self.device.executor.limits().allocations(),
            self.device.host_tier(),
            self.device.executor.has_side_queue(),
            self.device.executor.is_wddm(),
            definition,
        ) {
            Ok(substrate) => substrate
                .with_site_workers(crate::experts::Machine::site_worker_bound(
                    self.device.topology(),
                    &self.device.executor,
                    None,
                ))
                .with_mapped_bank(
                    self.device
                        .topology()
                        .upload_covers_device_memory(&self.device.executor),
                ),
            Err(error) => return unstreamed(error),
        };
        let places = self.prompt_places(definition);
        let whole = match self
            .load
            .clone()
            .unbanked()
            .with_decode_rows(decode_rows)
            .with_head_steps(self.policy.method.head_steps())
            .with_whole_expert_bank(
            definition,
            None,
            places,
            self.policy.limits.flights(),
            substrate,
        ).and_then(|load| {
            let load = match prices {
                Some(Priced::Measured(prices)) => match load.expert_bank().and_then(|bank| prices.layer_miss_s_per_byte(bank)) {
                    Some(costs) => load.with_bank_residency(&costs)?,
                    None => load,
                },
                _ => load,
            };
            let programs = load.program_plan(definition, self.policy.codec)?;
            self.with_load_and_programs(load, programs).with_chain(places)
        }) {
            Ok(whole) => whole,
            Err(error) => return unstreamed(error),
        };
        let bank_prices = match prices {
            Some(Priced::Measured(prices)) => match prices.of_bank(&whole, definition)? {
                Priced::Measured(bank_prices) => Some(bank_prices),
                Priced::Pending(_) | Priced::Unavailable(_) => None,
            },
            _ => None,
        };
        let mode = bank_prices.as_ref().map_or(CeilingPaths::Fixed, CeilingPaths::Priced);
        let w_hi = self.load.bank.as_ref().map_or(whole.bank().window_slots(), |bank| bank.window_slots());
        let w_lo = whole.bank().round_records();
        let (whole, mut res) = match w_hi == whole.bank().window_slots() {
            true => match self.ceiling_of(whole, definition, bound, places, mode)? {
                Ok(found) => return Ok(Ok(found)),
                Err((whole, no)) => (whole, Err(no)),
            },
            false => {
                let res = self.with_window(&whole, definition, bound, w_hi, mode)?;
                (whole, res)
            }
        };
        if matches!(res, Err(NoBank::Bound { .. } | NoBank::Unstreamed(UnstreamedExperts::Allocation { .. }))) {
            for &w in &window_ladder(w_hi, w_lo)[1..] {
                match self.with_window(&whole, definition, bound, w, mode)? {
                    Ok(found) => {
                        res = Ok(found);
                        break;
                    }
                    Err(next) => res = Err(next),
                }
            }
        }
        Ok(res)
    }

    /// Clone this draft's metadata with a replacement `load` and `programs`,
    /// avoiding cloning and immediately dropping `self.load` and `self.programs`.
    fn with_load_and_programs(&self, load: ModelLoadPlan, programs: ProgramPlan) -> Self {
        Self {
            device: self.device.clone(),
            components: self.components.clone(),
            load: Box::new(load),
            programs: Box::new(programs),
            capabilities: self.capabilities,
            policy: self.policy.clone(),
            forbid_drafter_parking: self.forbid_drafter_parking,
        }
    }

    /// Re-stream the target's untied embedding table when this draft carries a
    /// streamed fallback (opportunistically whole on Metal `Layout::Rows32`),
    /// rebuilding its target program plan to match.
    fn with_streamed_embedding(&self, definition: &ModelDefinition) -> Result<Option<Self>, PlanError> {
        let Some(load) = (*self.load).clone().with_streamed_embedding() else {
            return Ok(None);
        };
        let programs = load.program_plan(definition, self.policy.codec)?;
        Ok(Some(self.with_load_and_programs(load, programs)))
    }

    /// Clone this draft's metadata and programs with a replacement `load`,
    /// avoiding cloning and immediately dropping `self.load`.
    fn with_load(&self, load: ModelLoadPlan) -> Self {
        Self {
            device: self.device.clone(),
            components: self.components.clone(),
            load: Box::new(load),
            programs: self.programs.clone(),
            capabilities: self.capabilities,
            policy: self.policy.clone(),
            forbid_drafter_parking: self.forbid_drafter_parking,
        }
    }

    /// Rebuild `whole` with `window_slots` and compute its [`BankCeiling`]
    /// under `bound`, keeping its target program plan in sync.
    fn with_window(&self, whole: &Self, definition: &ModelDefinition, bound: HeldBound, window_slots: u64, mode: CeilingPaths<'_>) -> Result<Result<BankCeiling, NoBank>, PlanError> {
        self.rebuilt_from(whole, definition, bound, mode, |load| load.banked_as(definition, whole.bank(), window_slots))
    }

    /// Prior bank ceiling applicable to `target` when re-planning a banked
    /// draft: omitted when the prior bank already reached whole (so switching
    /// residency schedules never turns an uncapped whole bank into a partial
    /// coordinate cap) or when the residency schedule changed.
    fn prior_ceiling_for(&self, target: &super::ExpertBankPlan) -> Option<u64> {
        self.load.bank.as_ref().and_then(|prior| {
            (!prior.reaches_whole() && prior.residency() == target.residency())
                .then_some(prior.ceiling)
        })
    }

    /// `whole` with its load plan changed by `change` and its target
    /// program plan and chain planned again, and its [`BankCeiling`] under
    /// `bound`.
    fn rebuilt_from(
        &self,
        whole: &Self,
        definition: &ModelDefinition,
        bound: HeldBound,
        mode: CeilingPaths<'_>,
        change: impl FnOnce(ModelLoadPlan) -> Result<ModelLoadPlan, PlanError>,
    ) -> Result<Result<BankCeiling, NoBank>, PlanError> {
        let prior_ceiling = self.prior_ceiling_for(whole.bank());
        let prior_host_cap = self.load.bank.as_ref().and_then(|bank| bank.host_cap);
        whole.rebuilt_under(definition, bound, mode, prior_ceiling, prior_host_cap, change)
    }

    /// Rebuild `self` (a banked draft) with `window_slots` at `experts` total
    /// slots and compute its [`BankCeiling`] under `bound`, respecting any
    /// prior ceiling/host_cap.
    fn with_window_from_experts(
        &self,
        definition: &ModelDefinition,
        experts: u64,
        bound: HeldBound,
        window_slots: u64,
        prior_ceiling: Option<u64>,
        prior_host_cap: Option<u64>,
    ) -> Result<Result<BankCeiling, NoBank>, PlanError> {
        let bank = self.bank();
        let (places, head_steps, flights, substrate, paths, residency) = (
            bank.places,
            bank.head_steps,
            bank.flights,
            bank.substrate(),
            bank.paths,
            bank.residency().clone(),
        );
        self.rebuilt_under(definition, bound, CeilingPaths::Fixed, prior_ceiling, prior_host_cap, |load| {
            let mut load = load
                .unbanked()
                .with_head_steps(head_steps)
                .with_whole_expert_bank(definition, Some(window_slots), places, flights, substrate)?;
            load.bank.as_mut().expect("the load was just banked").set_residency(residency);
            load.with_bank_slots(experts, experts)?
                .with_bank_paths(paths)
        })
    }

    /// Rebuild `self` (a whole-bank draft) with its load plan changed by
    /// `change`, its target program plan and chain planned again, and its
    /// [`BankCeiling`] under `bound`, respecting any prior ceiling/host_cap.
    fn rebuilt_under(
        &self,
        definition: &ModelDefinition,
        bound: HeldBound,
        mode: CeilingPaths<'_>,
        prior_ceiling: Option<u64>,
        prior_host_cap: Option<u64>,
        change: impl FnOnce(ModelLoadPlan) -> Result<ModelLoadPlan, PlanError>,
    ) -> Result<Result<BankCeiling, NoBank>, PlanError> {
        let places = self.bank().places;
        let load = change((*self.load).clone())?;
        let programs = load.program_plan(definition, self.policy.codec)?;
        let rebuilt = self.with_load_and_programs(load, programs).with_chain(places)?;
        Ok(rebuilt
            .ceiling_of_under(definition, bound, places, mode, prior_ceiling, prior_host_cap)?
            .map_err(|(_, no)| no))
    }

    /// Compute the [`BankCeiling`] of `whole` under `bound`, pricing each
    /// slot count's path records per `mode` so both refusal (`needed`) and
    /// admission (`ceiling`) evaluate the same function. Returns `whole` on
    /// failure so callers can retry smaller scratch windows without cloning
    /// on the happy path.
    fn ceiling_of(
        &self,
        whole: Self,
        definition: &ModelDefinition,
        bound: HeldBound,
        places: u64,
        mode: CeilingPaths<'_>,
    ) -> Result<Result<BankCeiling, (Self, NoBank)>, PlanError> {
        let prior_ceiling = self.prior_ceiling_for(whole.bank());
        let prior_host_cap = self.load.bank.as_ref().and_then(|bank| bank.host_cap);
        whole.ceiling_of_under(definition, bound, places, mode, prior_ceiling, prior_host_cap)
    }

    /// Compute the [`BankCeiling`] of `self` (a whole-bank draft) under
    /// `bound`, respecting any prior ceiling/host_cap.
    fn ceiling_of_under(
        mut self,
        definition: &ModelDefinition,
        bound: HeldBound,
        places: u64,
        mode: CeilingPaths<'_>,
        prior_ceiling: Option<u64>,
        prior_host_cap: Option<u64>,
    ) -> Result<Result<BankCeiling, (Self, NoBank)>, PlanError> {
        debug_assert!(self.bank().whole(), "ceiling_of_under expects a whole-bank draft");
        let (experts, floor) = (self.bank().max_slots(), self.bank().floor());
        // A banked draft's re-planning never raises its ceiling.
        let top = prior_ceiling.unwrap_or(experts).min(experts);
        // Its pooled records are granules of blocks the backend sizes within
        // its allocations; each lent allocation is one allocation.
        let (lent, most) = (self.bank().largest_lent().map_err(PlanError::ResourcePlanning)?, self.device.max_allocation_bytes);
        if lent > most {
            return Ok(Err((self, NoBank::Unstreamed(UnstreamedExperts::Allocation { lent, most }))));
        }
        // The load's own bound (a cap or a device room) below the floor's
        // weights holds no bank. The machine's room below them refuses
        // nothing here: the plan's settle finds it short.
        // The ceiling: the most slots whose weights fit under `bound`, where
        // the bank's curve ends, the floor at least: the bank grows to it as
        // memory frees, whatever the room at the load (`settle_bank`).
        // Device room (`bound.room` / `WeightBound::Room`) bounds only device
        // VRAM (`device_weight_bytes`), never host-RAM `shared`/`upload` on
        // discrete GPUs; `WeightBound::Cap` bounds total `weight_bytes`.
        let split_host = matches!(self.device.host, Some(HostTier::Linked));
        let whole_at_top = top >= floor && self.bank().whole_at(top);
        let base_prices = |load: &ModelLoadPlan, bank: &super::ExpertBankPlan| -> Result<CeilingPrice, PlanError> {
            let resident = bank.resident_charge(experts).map_err(PlanError::ResourcePlanning)?;
            let stage = bank.shared_decode_stage_bytes().map_err(PlanError::ResourcePlanning)?;
            let sub_bank = |bytes: u64| -> Result<u64, PlanError> {
                bytes
                    .checked_sub(resident)
                    .and_then(|bytes| bytes.checked_sub(stage))
                    .ok_or(PlanError::Arithmetic("a bank's weights hold less than its record reservations' charge"))
            };
            Ok(CeilingPrice {
                device: sub_bank(device_weight_bytes(load, split_host)?)?,
                total: sub_bank(weight_bytes(load)?)?,
            })
        };
        let add_bank = |base: CeilingPrice, bank: &super::ExpertBankPlan, slots: u64| -> Result<CeilingPrice, PlanError> {
            let reserved = bank.resident_charge(slots).map_err(PlanError::ResourcePlanning)?;
            let stage = bank
                .shared_decode_stage_bytes_at(bank.whole_at(slots))
                .map_err(PlanError::ResourcePlanning)?;
            let add = |bytes: u64| -> Result<u64, PlanError> {
                bytes
                    .checked_add(reserved)
                    .and_then(|bytes| bytes.checked_add(stage))
                    .ok_or(PlanError::Arithmetic("a bank's weights overflow"))
            };
            Ok(CeilingPrice { device: add(base.device)?, total: add(base.total)? })
        };
        let (ceiling, ceiling_price, ceiling_paths) = match mode {
            CeilingPaths::Fixed => {
                // Paths are fixed at `self.bank().paths`, so borrow `self.load`
                // directly without cloning `ModelLoadPlan` or `ExpertBankPlan`,
                // and binary-search the monotone partial `resident_charge` curve.
                let bank = self.bank();
                let paths = bank.paths;
                let base = base_prices(&self.load, bank)?;
                let bytes_at = |slots: u64| -> Result<(CeilingPrice, super::BankPaths), PlanError> {
                    Ok((add_bank(base, bank, slots)?, paths))
                };
                match resolve_ceiling(floor, top, whole_at_top, bound, true, bytes_at)? {
                    Ok(found) => found,
                    Err(no) => return Ok(Err((self, no))),
                }
            }
            CeilingPaths::Priced(prices) => {
                // The weights of the bank at `slots` with its path records at those
                // slots, cached per distinct `BankPaths` (which varies monotonically
                // across only a handful of levels). Borrow `self.load` when `paths`
                // matches `self.bank().paths` to avoid cloning `ModelLoadPlan`.
                let mut cached: Option<(super::BankPaths, Option<super::ExpertBankPlan>, CeilingPrice)> = None;
                let weights_at = |slots: u64| -> Result<(CeilingPrice, super::BankPaths), PlanError> {
                    let paths = bank_paths(prices, self.bank(), slots)?;
                    if cached.as_ref().is_none_or(|(of, _, _)| *of != paths) {
                        if paths == self.bank().paths {
                            let base = base_prices(&self.load, self.bank())?;
                            cached = Some((paths, None, base));
                        } else {
                            let load = (*self.load).clone().with_bank_paths(paths)?;
                            let loaded_bank = load.bank.as_ref().expect("a streamed plan holds its bank");
                            let base = base_prices(&load, loaded_bank)?;
                            let bank = load.bank.expect("a streamed plan holds its bank");
                            cached = Some((paths, Some(bank), base));
                        }
                    }
                    let (_, bank, base) = cached.as_ref().expect("just populated");
                    let bank = bank.as_ref().unwrap_or_else(|| self.bank());
                    Ok((add_bank(*base, bank, slots)?, paths))
                };
                match resolve_ceiling(floor, top, whole_at_top, bound, false, weights_at)? {
                    Ok(found) => found,
                    Err(no) => return Ok(Err((self, no))),
                }
            }
        };
        if self.bank().paths != ceiling_paths {
            let load = (*self.load).clone().with_bank_paths(ceiling_paths)?;
            let programs = load.program_plan(definition, self.policy.codec)?;
            self.load = Box::new(load);
            self.programs = Box::new(programs);
        }
        let bank = self.bank();
        // A cap bounds every weight byte the load holds: a host tier holds
        // what it leaves beside the bank at its ceiling, its landing
        // reserve (the tier at no slots) aside, as staging is. A banked
        // draft's re-planning never raises the cap it was planned under.
        let capped = match (bound, bank.tiered()) {
            (HeldBound { limit: Some(WeightBound::Cap(cap)), .. }, true) => {
                let left = cap - ceiling_price.total;
                let device_ref = if bank.whole_at(ceiling) { 0 } else { ceiling };
                let host = |slots: u64| {
                    bank.host_charge_at_with_paths(device_ref, slots, bank.paths)
                        .map_err(PlanError::ResourcePlanning)
                };
                let (empty, sat) = (host(0)?, bank.host_saturation_at(device_ref));
                let cap = if sat == 0 || host(sat)? - empty <= left {
                    sat
                } else {
                    let (mut lo, mut hi) = (0, sat);
                    while lo + 1 < hi {
                        let mid = lo + (hi - lo) / 2;
                        if host(mid)? - empty <= left {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    lo
                };
                Some(cap)
            }
            _ => None,
        };
        let host_cap = match (capped, prior_host_cap) {
            (Some(capped), Some(planned)) => Some(capped.min(planned)),
            (capped, planned) => capped.or(planned),
        };
        self.bank_mut().host_cap = host_cap;
        let places = usize::try_from(places)
            .ok()
            .and_then(NonZeroUsize::new)
            .map(PassLaunches::new)
            .ok_or(PlanError::Arithmetic("a group's places exceed usize"))?;
        Ok(Ok(BankCeiling { whole: self, ceiling, places }))
    }

    /// The draft's bank (of every expert, [`Self::bank_ceiling`]) at
    /// `slots` under `ceiling`, its passes of `pass` launches.
    fn resized(&self, slots: u64, ceiling: u64, pass: PassLaunches) -> Result<Self, PlanError> {
        let mut draft = self.with_load(self.load.clone().with_bank_slots(slots, ceiling)?);
        let bank = draft.bank_mut();
        bank.pass = pass;
        bank.direct_prefill_once = false;
        bank.pass_chunk_div = 1;
        bank.pass_experts_shared = false;
        Ok(draft)
    }

    /// [`Self::resized`], also setting `direct_prefill_once`, `pass_chunk_div`,
    /// `pass_experts_shared`, and optional `elide_shortlist`.
    #[allow(clippy::too_many_arguments)]
    fn resized_with(
        &self,
        slots: u64,
        ceiling: u64,
        pass: PassLaunches,
        direct_prefill_once: bool,
        pass_chunk_div: u64,
        pass_experts_shared: bool,
        elide_shortlist: bool,
        definition: &ModelDefinition,
    ) -> Result<Self, PlanError> {
        let mut load = self.load.clone().with_bank_slots(slots, ceiling)?;
        let mut draft = if elide_shortlist && load.has_draft_shortlist() {
            load = load.without_draft_shortlist();
            let programs = load.program_plan(definition, self.policy.codec)?;
            self.with_load_and_programs(load, programs)
        } else {
            self.with_load(load)
        };
        let bank = draft.bank_mut();
        bank.pass = pass;
        bank.direct_prefill_once = direct_prefill_once;
        bank.pass_chunk_div = pass_chunk_div.max(1);
        bank.pass_experts_shared = pass_experts_shared;
        Ok(draft)
    }

    /// Consume this draft and resize its bank in place, avoiding a `ModelLoadPlan` clone.
    fn into_resized(mut self, slots: u64, ceiling: u64, pass: PassLaunches) -> Result<Self, PlanError> {
        let load = (*self.load).with_bank_slots(slots, ceiling)?;
        self.load = Box::new(load);
        self.bank_mut().pass = pass;
        Ok(self)
    }

    /// The draft with its routed experts streamed through an expert bank
    /// (the same slots per layer in every group, at least the bank's floor
    /// and at most each layer's experts, or a banked draft's ceiling) beside
    /// its arena, at the pass its prices settle, with its charge and what
    /// `confirm` found of it; or why no bank's does.
    ///
    /// A pass's buffers are held from the load, beside the bank, so each
    /// pass size of the ladder up to the whole chain's places
    /// ([`super::pass_ladder`]) holds the bank its room leaves: a larger
    /// pass merges more launches, each prompt's routed reads fewer, and
    /// leaves fewer slots, each decode step missing more. Each pass size is
    /// priced by its mandatory part's charge: the smallest pass's structure,
    /// certified once, with the target family certified at that pass
    /// (`StructuralCharge::at_pass`), the one term a pass moves; the bank
    /// the most slots the room beside it holds. The plan holds the pass whose bank
    /// serves the workload prior in the least time a second: its decode
    /// steps a second times a step's seconds at the bank's slots, beside
    /// its requests a second times a prompt's routed seconds in passes of
    /// that size, its misses read at the most slots any pass leaves
    /// (`BankPrices`). Of passes priced alike, the larger, as fewer
    /// submissions of the same work. Only that pass is certified
    /// ([`Self::settle_bank_at`]), its mandatory part charged as priced.
    /// The plan, its certified family and its bound graphs all take the
    /// pass the plan holds (`ModelLoadPlan::pass`). Short at the smallest
    /// pass, the load is short.
    /// Evaluate the `(direct_prefill_once, chunk_div, experts_shared)` ladder
    /// for one `pass` width in [`Self::settle_bank`], keeping each function's
    /// stack frame well under the workspace 64 KiB `large_stack_frames` limit.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn fit_bank_pass_candidates(
        whole: &Self,
        floor_slots: u64,
        ceiling: u64,
        pass: PassLaunches,
        candidates: &[(bool, u64, bool)],
        definition: &ModelDefinition,
        structure: &crate::assessment::StructuralCharge,
        floor_charge: &AssessmentMemoryCharge,
        budget: &super::MemoryBudget,
        graph_cost: seismic::GraphCost,
        linked_host: bool,
        fits_within: u64,
        slot_margin: u64,
        whole_cap: PassLaunches,
        short_whole_reserve: Option<u64>,
    ) -> Result<Option<FittedPassCandidate>, PlanError> {
        let mut fitted: Option<FittedPassCandidate> = None;
        for &(direct, chunk_div, experts_shared) in candidates {
            // Always retain `Store::Device` wherever it fits.
            if experts_shared && fitted.as_ref().is_some_and(|f| !f.experts_shared) {
                break;
            }
            let candidate = whole.resized_with(
                floor_slots,
                ceiling,
                pass,
                direct,
                chunk_div,
                experts_shared,
                false,
                definition,
            )?;
            let mirrors = seismic::mirrors_upload_to_device(
                candidate.device.topology(),
                candidate.device.executor(),
            );
            let (charge, idle_demand, idle_class, one_place_idle, chained_window, idle_host) = match pass == PassLaunches::FLOOR {
                true => (floor_charge.clone(), crate::memory::ClaimDemand::default(), 0u64, 0u64, 0u64, 0u64),
                false => {
                    let pass_structure = structure.at_pass(definition, &candidate).map_err(charge_error)?;
                    let charge = pass_structure.charge(definition, &candidate).map_err(charge_error)?;
                    let demand = pass_structure
                        .idle_class_demand(
                            pass,
                            candidate.policy().limits(),
                            candidate.load(),
                            mirrors,
                            graph_cost,
                        )
                        .map_err(charge_error)?;
                    let idle = pass_structure
                        .idle_class_bytes(
                            pass,
                            candidate.policy().limits(),
                            candidate.load(),
                            graph_cost,
                            candidate.device.topology(),
                            candidate.device.executor(),
                        )
                        .map_err(charge_error)?;
                    let one_place = if short_whole_reserve.is_some() {
                        pass_structure
                            .idle_class_bytes(
                                PassLaunches::FLOOR,
                                candidate.policy().limits(),
                                candidate.load(),
                                graph_cost,
                                candidate.device.topology(),
                                candidate.device.executor(),
                            )
                            .map_err(charge_error)?
                    } else {
                        0
                    };
                    let chained_window = pass_structure
                        .chained_window_state_bytes(definition.decoder.context_limit, pass)
                        .map_err(charge_error)?;
                    let host = demand.upload.saturating_add(demand.shared);
                    (charge, demand, idle, one_place, chained_window, host)
                }
            };
            let demands = charge
                .store_demands(candidate.device.topology(), candidate.device.executor())
                .map_err(PlanError::ResourcePlanning)?;
            let mandatory_bytes = demands.allocation_bytes();
            if mandatory_bytes > fits_within
                || charge.largest_single_allocation_bytes > budget.max_allocation_bytes
            {
                continue;
            }
            let free = budget.room(&candidate, &charge)?;
            let elastic_budget = budget.for_elastic_bank();
            let elastic_free = elastic_budget.room(&candidate, &charge)?;
            let slack = charge
                .bank_growth_slack(candidate.device.topology(), candidate.device.executor())
                .map_err(PlanError::ResourcePlanning)?;
            // Preserve short-context whole-bank residency (`RunStage::Resident`)
            // when the floor pass can hold all experts beside startup state and
            // 1-place prefill: reject multi-place pass forms whose 1-place
            // device prefill buffers would overflow `elastic_budget` and evict
            // the whole bank, letting the candidate ladder step into
            // `pass_experts_shared` (host-mapped shared `merged.experts`) or a
            // smaller pass instead.
            if let Some(whole_above) = short_whole_reserve.filter(|_| pass > PassLaunches::FLOOR) {
                let short_budget = elastic_budget.for_streamable_whole();
                let short_steady = charge
                    .short_context_decode_steady_bytes(
                        whole_above,
                        candidate.device.topology(),
                        candidate.device.executor(),
                    )
                    .map_err(PlanError::ResourcePlanning)?;
                let short_headroom = short_budget.device.available.saturating_sub(short_steady);
                let short_margin = whole
                    .bank()
                    .tier_block_bytes(crate::planning::BankTier::Bank)
                    .saturating_mul(2);
                let required_short_idle = if pass > whole_cap {
                    // Beyond `whole_cap`, wider passes only exist to amortize
                    // streamed misses; when the bank runs whole at short
                    // contexts, require the full `pass`-place `idle_class` to
                    // fit beside the whole bank so multi-place prefill never
                    // bloats into a 2-4 GB arena that evicts `RunStage::Resident`.
                    one_place_idle.max(idle_class)
                } else {
                    one_place_idle
                };
                if required_short_idle.saturating_add(short_margin) > short_headroom {
                    continue;
                }
            }
            // Serving-phase elastic bank room above the bank floor once
            // transient startup upload slack is released, bounded by
            // `budget.for_elastic_bank()` so pass selection, shortlist elision,
            // and boundary pruning match `settle_bank_at`'s settled slots.
            let serving_room = if mandatory_bytes <= elastic_budget.device.available {
                elastic_free.saturating_add(slack)
            } else {
                0
            };
            // On split discrete devices (`HostTier::Linked`), post-open
            // driver/module overhead absorbs transient startup upload
            // `slack`, whereas lazy unloaded `B2-Vision` excess is physically
            // free at `open_group`; on unified memory (`host == None`),
            // `serving_room` applies.
            let vision_slack = charge
                .vision_only_slack(candidate.device.topology(), candidate.device.executor())
                .map_err(PlanError::ResourcePlanning)?;
            let pass_room = if linked_host {
                free.saturating_add(vision_slack)
            } else {
                serving_room
            };
            // Prefill-phase hard safety invariant: opening a `pass`-place
            // prompt group claims `idle_class` additional allocation-store
            // bytes (and `idle_host` host upload/shared bytes on split devices)
            // beyond the 1-place startup slots. On split discrete devices
            // (`linked_host`), a whole (non-streamed) drafter can be parked
            // in host RAM during single-stream target prefill, freeing its
            // unique device weight bytes (`head_device`) while requiring
            // `head_device` additional host RAM.
            let head_parkable = linked_host
                && !candidate.forbid_drafter_parking
                && candidate
                    .load()
                    .head()
                    .is_some_and(|w| !w.is_empty() && w.iter().all(|p| p.streamed().is_none()));
            let parkable_head_device = if head_parkable {
                candidate
                    .load()
                    .weight_demands()
                    .map_err(PlanError::ResourcePlanning)?[1]
                    .device
            } else {
                0
            };
            let effective_pass_room = pass_room.saturating_add(parkable_head_device);
            let pass_working_set = idle_class.saturating_add(chained_window);
            if pass_working_set > effective_pass_room {
                continue;
            }
            let parks_drafter = pass_working_set > pass_room;
            let park_host = if parks_drafter { parkable_head_device } else { 0 };
            let total_idle_host = idle_host.saturating_add(park_host);
            if linked_host
                && total_idle_host > 0
                && budget.host_left(&candidate, &charge, total_idle_host)? < 0
            {
                continue;
            }
            let idle_demands = crate::StoreDemands::from_claim_demand(
                candidate.device.topology(),
                candidate.device.executor(),
                idle_demand,
            )
            .map_err(PlanError::ResourcePlanning)?;
            let total_host = demands
                .host_store_bytes()
                .unwrap_or(0)
                .checked_add(idle_demands.host_store_bytes().unwrap_or(0))
                .and_then(|bytes| bytes.checked_add(park_host));
            if pass > PassLaunches::FLOOR {
                if let Some(host_budget) = budget.host {
                    if total_host.is_none_or(|need| need > host_budget.available) {
                        continue;
                    }
                }
            }
            tracing::info!(
                pass = pass.get(),
                direct,
                chunk_div,
                experts_shared,
                idle_class,
                chained_window,
                idle_host,
                pass_room,
                effective_pass_room,
                parks_drafter,
                park_host,
                serving_room,
                mandatory_bytes,
                fits_within,
                "settle_bank pass candidate fitted"
            );
            fitted = Some(FittedPassCandidate {
                direct,
                chunk_div,
                experts_shared,
                charge,
                mandatory_bytes,
                serving_room,
                parks_drafter,
                park_host,
                idle_class,
                chained_window,
                total_idle_host,
                total_host,
            });
            // Keep stepping `chunk_div` while headroom above `pass_working_set` is
            // tighter than one bank slot, while keeping `(false, 1, false)`
            // on ample VRAM and never stepping into `experts_shared` once
            // `Store::Device` already fits.
            if !direct || effective_pass_room.saturating_sub(pass_working_set) >= slot_margin {
                break;
            }
        }
        Ok(fitted)
    }

    /// Derive the mandatory floor charge and tighten `ceiling` against the
    /// device's structural elastic room beside the irreducible short-context
    /// steady-state footprint (zero elastic KV, zero `others`, zero
    /// `idle_class`, zero yieldable drafter).
    ///
    /// A weight-only ceiling can claim `whole_at(ceiling)` (`may_hold_homes()
    /// == true`) even when non-weight fixed overhead (`startup_state_bytes +
    /// prepared + graphs + process`) makes holding all experts physically
    /// impossible on this device — which would falsely seal unused
    /// `RunStage::Resident` graphs, omit `shared_decode_stage`, inflate
    /// `reserved_serving_device_bytes`, and suppress prefill row promotion.
    #[inline(never)]
    fn tighten_reachable_ceiling(
        whole: &Self,
        initial_ceiling: u64,
        bound: HeldBound,
        definition: &ModelDefinition,
        budget: &super::MemoryBudget,
    ) -> Result<Box<TightenedBankFloor>, PlanError> {
        let bank = whole.bank();
        let reserved = |slots| bank.resident_charge(slots).map_err(PlanError::ResourcePlanning);
        let floor_direct = !whole.device.backend().graphs_update_in_flight();
        let make_floor = |slots: u64, ceiling: u64| {
            whole.resized_with(slots, ceiling, PassLaunches::FLOOR, floor_direct, 1, false, false, definition)
        };
        let mut effective_ceiling = initial_ceiling;
        let mut points = rising(bank.floor(), effective_ceiling, &reserved)?;
        let mut mandatory = make_floor(points[0], effective_ceiling)?;
        let mut structure = crate::assessment::StructuralCharge::of_for_budget(definition, &mandatory, budget)
            .map_err(charge_error)?;
        let mut floor_charge = structure.charge(definition, &mandatory).map_err(charge_error)?;
        let topology = whole.device.topology();
        let executor = whole.device.executor();
        let structural_room = if whole.device.host == Some(HostTier::Linked)
            && budget.elastic_bank_reserve_bytes() > 0
        {
            let policy = crate::memory::supply::DiscreteCacheReservePolicy::for_discrete_executor(
                executor,
            );
            bound.room.min(policy.safe_occupancy(bound.room, 0, bound.room, 0))
        } else {
            bound.room
        };
        let reachable_in = |charge: &AssessmentMemoryCharge, top: u64, floor_slot: u64| -> Result<u64, PlanError> {
            let floor_min_steady = charge
                .min_reachable_bank_steady_bytes(0, topology, executor)
                .map_err(PlanError::ResourcePlanning)?;
            let steady_room = structural_room.saturating_sub(floor_min_steady);
            slots_within(steady_room, (floor_slot, top), &reserved)
        };
        let reachable = reachable_in(&floor_charge, effective_ceiling, points[0])?;
        if reachable < effective_ceiling {
            let dropped_homes = bank.whole_at(effective_ceiling) && !bank.whole_at(reachable);
            effective_ceiling = reachable;
            points = rising(bank.floor(), effective_ceiling, &reserved)?;
            mandatory = make_floor(points[0], effective_ceiling)?;
            if dropped_homes {
                // Dropping below `max_slots` flips `may_hold_homes()` from
                // `true` to `false`, removing unused `RunStage::Resident`
                // graphs and enabling `shared_decode_stage_bytes`. Rebuild
                // `structure` (reusing non-target families and target layout
                // cache) and `floor_charge` so every pass candidate and
                // `settle_bank_at` match bit-for-bit.
                structure = structure.at_pass(definition, &mandatory).map_err(charge_error)?;
                floor_charge = structure.charge(definition, &mandatory).map_err(charge_error)?;
                let reclamped = reachable_in(&floor_charge, effective_ceiling, points[0])?;
                if reclamped < effective_ceiling {
                    effective_ceiling = reclamped;
                    points = rising(bank.floor(), effective_ceiling, &reserved)?;
                    mandatory = make_floor(points[0], effective_ceiling)?;
                    floor_charge = structure.charge(definition, &mandatory).map_err(charge_error)?;
                }
            } else {
                // Re-derive `floor_charge` against the tightened `mandatory`
                // load (e.g., if `vram_stage_bytes()` dropped to 0 when
                // `effective_ceiling` fell below the staging threshold).
                // `StructuralCharge::charge` keys its cached load terms on
                // `PreparedLoadKey` (including `ceiling`), and
                // `StructuralCharge::at_pass` rebuilds every load/process term
                // through `StructuralCharge::with_graph`, so pass pricing and
                // `settle_bank_at` match bit-for-bit by construction.
                floor_charge = structure.charge(definition, &mandatory).map_err(charge_error)?;
            }
        }
        Ok(Box::new(TightenedBankFloor {
            ceiling: effective_ceiling,
            points,
            mandatory,
            structure,
            floor_charge,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_bank<C: HeldCharge, T, E: From<PlanError>>(
        bank_ceiling: &BankCeiling,
        bound: HeldBound,
        definition: &ModelDefinition,
        prices: &Priced<super::PlanPrices>,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(Self, C, T), NoBank>, E> {
        let (stage_rates, device_weight_bps) = match prices {
            Priced::Measured(p) => (p.prefill_stage_rates(), p.device_weight_bytes_per_s()),
            _ => (None, None),
        };
        let park_restore_s = |bytes: u64| match prices {
            Priced::Measured(p) => p.park_restore_seconds(bytes),
            _ => 0.0,
        };
        let raw_prices = prices;
        let mut whole_with_rates = bank_ceiling.whole.clone();
        whole_with_rates.bank_mut().prefill_stage = stage_rates;
        let tightened = Self::tighten_reachable_ceiling(
            &whole_with_rates,
            bank_ceiling.ceiling,
            bound,
            definition,
            budget,
        )?;
        let TightenedBankFloor {
            ceiling: effective_ceiling,
            points,
            mandatory,
            structure,
            floor_charge,
        } = &*tightened;
        let effective_ceiling = *effective_ceiling;
        let bank_ceiling = BankCeiling {
            whole: whole_with_rates,
            ceiling: effective_ceiling,
            places: bank_ceiling.places,
        };
        let bank_ceiling = &bank_ceiling;
        let BankCeiling { whole, ceiling, places } = bank_ceiling;
        let bank = whole.bank();
        let reserved = |slots| bank.resident_charge(slots).map_err(PlanError::ResourcePlanning);
        if let Some(short) = mandatory.host_short(floor_charge, budget)? {
            return Ok(Err(short));
        }
        if let Some(deficit_bytes) = budget.single_allocation_shortfall(floor_charge) {
            return Ok(Err(NoBank::Short {
                resource: crate::ResourceKind::DeviceMemory,
                deficit_bytes,
                required: floor_charge.largest_single_allocation_bytes,
                available: budget.max_allocation_bytes,
                single_allocation: true,
            }));
        }
        let prices = super::prices::measured(match prices {
            Priced::Measured(prices) => prices.of_bank(whole, definition)?,
            Priced::Pending(reason) => Priced::Pending(reason.clone()),
            Priced::Unavailable(reason) => Priced::Unavailable(reason.clone()),
        })?;
        let rates = prices.rates();
        let floor_bytes = floor_charge
            .store_demands(mandatory.device.topology(), mandatory.device.executor())
            .map_err(PlanError::ResourcePlanning)?
            .allocation_bytes();
        let floor_room = budget.room(mandatory, floor_charge)?;
        let fits_within = floor_bytes.saturating_add(floor_room);
        let whole_cap = whole.whole_pass_cap(definition)?;
        let streamed_tile_floor = whole.streamed_tile_pass_floor(definition)?;
        let current_paths_host = match budget.host {
            Some(_) => host_bytes_for_paths(
                bank,
                mandatory.device.topology(),
                mandatory.device.executor(),
                bank.paths,
            )?,
            None => 0,
        };
        let backend = mandatory.device.backend();
        let linked_host = mandatory.device.host == Some(HostTier::Linked);
        let graph_cost = mandatory.device.graph_cost();
        let short_whole_reserve = if *ceiling >= whole.bank().max_slots() {
            let whole_above = reserved(whole.bank().max_slots())?.saturating_sub(reserved(points[0])?);
            let short_budget = budget.for_elastic_bank().for_streamable_whole();
            let short_steady = floor_charge
                .short_context_decode_steady_bytes(
                    whole_above,
                    mandatory.device.topology(),
                    mandatory.device.executor(),
                )
                .map_err(PlanError::ResourcePlanning)?;
            let short_headroom = short_budget.device.available.saturating_sub(short_steady);
            let floor_one_place = structure
                .idle_class_bytes(
                    PassLaunches::FLOOR,
                    mandatory.policy().limits(),
                    mandatory.load(),
                    graph_cost,
                    mandatory.device.topology(),
                    mandatory.device.executor(),
                )
                .map_err(charge_error)?;
            (floor_one_place <= short_headroom).then_some(whole_above)
        } else {
            None
        };
        let mut chosen: Option<ChosenPassCandidate> = None;
        let floor_direct = !backend.graphs_update_in_flight();
        for pass in super::pass_ladder(*places) {
            // On backends whose graphs cannot update in flight (CUDA), always
            // submit streamed prefill plans directly (`direct_prefill_once = true`,
            // including `PassLaunches::FLOOR`) rather than recording per-slot
            // device graph executables: prefill kernels (M >= 65) run orders of
            // magnitude longer than a direct launch, while recording/updating/
            // evicting prefill graphs triggers repeated `device.drain()` and
            // `cuGraphInstantiate` stalls, wastes graph-pool VRAM, and would
            // otherwise make `PassLaunches::FLOOR` cost more mandatory VRAM than
            // `pass > 1`.
            // Only when headroom cannot hold unchunked device-resident
            // `merged.experts` (`(true, 1, false)`) do we step `pass_chunk_div`
            // (`2`, `4`) on CUDA and finally fall back to host-mapped shared
            // memory (`pass_experts_shared = true`) on split discrete devices
            // with spare host RAM.
            let candidates: &[(bool, u64, bool)] = if pass == PassLaunches::FLOOR {
                if floor_direct {
                    &[(true, 1, false)]
                } else {
                    &[(false, 1, false)]
                }
            } else if backend.supports_prefill_chunk_div() && linked_host {
                &[
                    (true, 1, false),
                    (true, 2, false),
                    (true, 4, false),
                    (true, 1, true),
                    (true, 2, true),
                    (true, 4, true),
                ]
            } else if backend.supports_prefill_chunk_div() {
                &[(true, 1, false), (true, 2, false), (true, 4, false)]
            } else if !backend.graphs_update_in_flight() {
                &[(true, 1, false)]
            } else {
                &[(false, 1, false)]
            };
            let slot_margin = bank.slot_bytes().unwrap_or(0);
            let fitted = Self::fit_bank_pass_candidates(
                whole,
                points[0],
                *ceiling,
                pass,
                candidates,
                definition,
                structure,
                floor_charge,
                budget,
                graph_cost,
                linked_host,
                fits_within,
                slot_margin,
                whole_cap,
                short_whole_reserve,
            )?;
            let Some(FittedPassCandidate {
                direct,
                chunk_div,
                experts_shared,
                charge,
                mandatory_bytes,
                serving_room,
                parks_drafter,
                park_host,
                idle_class,
                chained_window,
                total_idle_host,
                total_host,
            }) = fitted
            else {
                // A larger pass leaves no more room.
                break;
            };
            // Settled bank ceiling when no prompt group is open (matching
            // `settle_bank_at`'s `room + slack` bank sizing): used for the
            // whole-bank pass cap and settled host-path projection.
            let bank_slots = slots_within(serving_room, (points[0], *ceiling), &reserved)?;
            // On split (discrete GPU) topologies, a larger pass leaves fewer
            // VRAM bank slots, raising the miss rate and inflating `ahead`
            // (and thus the host-tier landing reserve) on the next `with_paths`
            // iteration. Gate passes beyond `FLOOR` against the host demand
            // projected at `bank_slots`'s settled `BankPaths` so higher live
            // host headroom never lures the ladder into a pass whose settled
            // `ahead` blows past `host_budget.available`.
            if pass > PassLaunches::FLOOR {
                if let Some(host_budget) = budget.host {
                    let target_paths = bank_paths(&prices, whole.bank(), bank_slots)?;
                    if target_paths != bank.paths {
                        let target_paths_host = host_bytes_for_paths(
                            bank,
                            mandatory.device.topology(),
                            mandatory.device.executor(),
                            target_paths,
                        )?;
                        let projected_host = total_host.and_then(|need| {
                            need.saturating_sub(current_paths_host)
                                .checked_add(target_paths_host)
                        });
                        if projected_host.is_none_or(|need| need > host_budget.available) {
                            break;
                        }
                    }
                }
            }
            // A bank that holds every expert whole (`bank_slots >= max_slots()`)
            // has zero streamed prompt misses to amortize; once passes saturate
            // one grouped-GEMM tile per expert (`whole_cap`), larger passes only
            // grow the workspace arena linearly with context length. Under
            // marginal-value residency, `widest()` is smaller than `max_slots()`,
            // so comparing against `widest()` falsely capped streamed banks.
            if bank_slots >= whole.bank().max_slots() && pass > whole_cap {
                break;
            }
            // Price the true decode + prefill cost of `pass_working_set`
            // (`idle_class + chained_window`):
            // 1. Keeping `IdleClass` (`CacheKind::GraphSlots`) warm across decode
            //    permanently leaves `serving_room - idle_class` for the expert
            //    bank (`warm_decode_slots`), since bank growth does not
            //    cannibalize warm `GraphSlots` (and WDDM `prefill_commit_reserve`
            //    holds `idle_class` out of VRAM bank headroom).
            // 2. Evicting `IdleClass` and regrowing the bank after each prompt
            //    recovers `bank_slots` eventually, but pays `refill_seconds`
            //    plus degraded decode while the `evicted_slots` cold slots
            //    re-populate after prefill.
            // Take the faster of the two regimes so oversized `pass` widths
            // (e.g. `pass=8..16` eating 2.8–4.9 GB of VRAM on a 100%-RAM
            // partial bank) are priced honestly against their decode cost.
            let decode_host = whole.bank().host_ceiling_at(bank_slots).unwrap_or(0);
            let decode_held = whole.bank().held_slots(bank_slots, decode_host);
            let warm_decode_slots = slots_within(
                serving_room.saturating_sub(idle_class),
                (points[0], *ceiling),
                &reserved,
            )?;
            let warm_decode_host = whole.bank().host_ceiling_at(warm_decode_slots).unwrap_or(0);
            let warm_decode_held = whole.bank().held_slots(warm_decode_slots, warm_decode_host);
            let pass_working_set = idle_class.saturating_add(chained_window);
            let prefill_room = serving_room
                .saturating_add(park_host)
                .saturating_sub(pass_working_set)
                .min(serving_room);
            let prefill_slots = slots_within(prefill_room, (points[0], *ceiling), &reserved)?;
            let prefill_host = whole.bank().host_ceiling_at(prefill_slots).unwrap_or(0);
            let prefill_held = whole.bank().held_slots(prefill_slots, prefill_host);
            let evicted_bytes = reserved(bank_slots)?.saturating_sub(reserved(prefill_slots)?);
            // Above the tile-saturation pass floor (`streamed_tile_floor`),
            // wider passes continue reducing cold-expert storage I/O as
            // `1 / pass` across long prompts (32K-128K+). Admit them only while
            // `pass_working_set` stays within 30% of `serving_room` (retaining
            // >= 70% of settled bank slots), never parks the drafter, and
            // obeys the I/O conservation bound `2 * evicted_bytes <= unresident_bytes`
            // (1x extra prefill misses + 1x post-prefill refill <= 1x eliminated
            // unresident pass read). This prevents 1M-context prompt arenas
            // from cannibalizing the bank (#378) while letting high-memory
            // hosts (128-512 GB) prefill long prompts in 1-2 passes instead of
            // 3-5 (#645).
            if pass > streamed_tile_floor {
                let unresident_bytes = reserved(whole.bank().max_slots())?
                    .saturating_sub(reserved(bank_slots)?);
                let exceeds_working_set_share =
                    u128::from(pass_working_set) * 10 > u128::from(serving_room) * 3;
                let starves_bank =
                    u128::from(prefill_slots) * 10 < u128::from(bank_slots) * 7;
                let exceeds_unresident_amortization =
                    u128::from(evicted_bytes) * 2 > u128::from(unresident_bytes);
                if parks_drafter
                    || exceeds_working_set_share
                    || starves_bank
                    || exceeds_unresident_amortization
                {
                    break;
                }
            }
            let refill_seconds = prices.refill_seconds(evicted_bytes, whole.bank().tiered());
            let park_seconds = park_restore_s(park_host);
            let pass_form = perchcore_cost_model::PassForm {
                chunk_div,
                experts_shared,
            };
            let prompt_seconds = prices.prompt_seconds_for(
                charge.held_pass.get() as u64,
                &prefill_held,
                pass_form,
            );
            let decode_step_full = prices.step_seconds(&decode_held);
            let decode_step_warm = prices.step_seconds(&warm_decode_held);
            let decode_step_prefill = prices.step_seconds(&prefill_held);
            let seconds_keep_warm = rates.decode_steps_per_s * decode_step_warm
                + rates.requests_per_s * (prompt_seconds + park_seconds);
            let evicted_slots = bank_slots.saturating_sub(prefill_slots);
            let selected = whole.bank().selected().max(1) as f64;
            let decode_per_req = (rates.decode_steps_per_s / rates.requests_per_s.max(1e-9)).max(0.0);
            let cold_steps = ((evicted_slots as f64) / (0.5 * selected)).min(decode_per_req);
            let cold_decode_penalty =
                cold_steps * 0.5 * (decode_step_prefill - decode_step_full).max(0.0);
            let seconds_evict_regrow = rates.decode_steps_per_s * decode_step_full
                + rates.requests_per_s
                    * (prompt_seconds + refill_seconds + cold_decode_penalty + park_seconds);
            let seconds = seconds_keep_warm.min(seconds_evict_regrow);
            if chosen.as_ref().is_none_or(|best| seconds <= best.seconds) {
                chosen = Some(ChosenPassCandidate {
                    pass,
                    direct_prefill_once: direct,
                    pass_chunk_div: chunk_div,
                    pass_experts_shared: experts_shared,
                    mandatory_bytes,
                    serving_room,
                    parks_drafter,
                    idle_class,
                    idle_host: total_idle_host,
                    seconds,
                });
            }
        }
        let ChosenPassCandidate {
            pass,
            direct_prefill_once,
            pass_chunk_div,
            pass_experts_shared,
            mandatory_bytes: mut priced,
            serving_room: mut chosen_serving_room,
            parks_drafter: parks_drafter_for_prefill,
            idle_class: chosen_idle_class,
            idle_host: chosen_idle_host,
            ..
        } = chosen.expect("invariant violated: the ladder holds the smallest pass");
        // Single-owner mandatory allocation pricing for post-selection mutations
        // (`elide_shortlist`, `prune_boundary_sited_layers`) so `priced` stays
        // exact against `settle_bank_at`'s certification invariant.
        let price_mandatory = |candidate: &Self, floor_slots: u64, elide: bool| -> Result<u64, PlanError> {
            let mandatory = candidate.resized_with(
                floor_slots,
                *ceiling,
                pass,
                direct_prefill_once,
                pass_chunk_div,
                pass_experts_shared,
                elide,
                definition,
            )?;
            let charge = crate::assessment::StructuralCharge::of_for_budget(definition, &mandatory, budget)
                .and_then(|s| s.charge(definition, &mandatory))
                .map_err(charge_error)?;
            charge
                .store_demands(mandatory.device.topology(), mandatory.device.executor())
                .map_err(PlanError::ResourcePlanning)
                .map(|demands| demands.allocation_bytes())
        };
        // Physics-priced `DraftOutput` shortlist admission on streamed banks:
        // when the expert bank is streamed (`bank_slots < max_slots`), compare
        // the marginal decode-step miss time saved by returning `DraftOutput`'s
        // bytes to the bank against the maximum DRAM readout speedup of reading
        // `DraftOutput` instead of `Target::Output`. Elide `DraftOutput` when
        // displaced bank residency costs more per step than it saves.
        let mut elide_shortlist = false;
        if whole.load().has_draft_shortlist() {
            let bank_slots = slots_within(chosen_serving_room, (points[0], *ceiling), &reserved)?;
            if bank_slots < whole.bank().max_slots() {
                let shortlist_bytes = whole
                    .load()
                    .draft_shortlist_bytes()
                    .map_err(PlanError::ResourcePlanning)?;
                let target_output_bytes = whole
                    .load()
                    .target_output_bytes()
                    .map_err(PlanError::ResourcePlanning)?;
                if let (Some(next_slots), Some(dram_bps)) = (
                    points.iter().copied().find(|&s| s > bank_slots),
                    device_weight_bps,
                ) {
                    let slot_delta = reserved(next_slots)?.saturating_sub(reserved(bank_slots)?);
                    if shortlist_bytes > 0 && slot_delta > 0 {
                        let host_cur = whole.bank().host_ceiling_at(bank_slots).unwrap_or(0);
                        let host_next = whole.bank().host_ceiling_at(next_slots).unwrap_or(0);
                        let held_cur = whole.bank().held_slots(bank_slots, host_cur);
                        let held_next = whole.bank().held_slots(next_slots, host_next);
                        let marginal_step_saving = (prices.step_seconds(&held_cur) - prices.step_seconds(&held_next)).max(0.0);
                        let residency_penalty = marginal_step_saving * (shortlist_bytes as f64 / slot_delta as f64);
                        // Block drafters (`DFlash`/`DSpark`) read `DraftOutput` once per
                        // batched block pass (amortizing the weight read across `proposals`
                        // rows), while sequential MTP reads it once per drafted token.
                        let tokens_per_readout = match whole.policy().method {
                            crate::PlannedMethod::DFlash { proposals, .. } => f64::from(proposals.max(1)),
                            _ => 1.0,
                        };
                        let shortlist_saving =
                            target_output_bytes.saturating_sub(shortlist_bytes) as f64 / dram_bps / tokens_per_readout;
                        if residency_penalty > shortlist_saving {
                            let elided_bytes = price_mandatory(whole, points[0], true)?;
                            if elided_bytes <= fits_within {
                                tracing::info!(
                                    shortlist_bytes,
                                    residency_penalty_ms = residency_penalty * 1e3,
                                    shortlist_saving_ms = shortlist_saving * 1e3,
                                    bank_slots,
                                    max_slots = whole.bank().max_slots(),
                                    "eliding DraftOutput shortlist: displaced streamed bank residency outweighs readout speedup"
                                );
                                elide_shortlist = true;
                                chosen_serving_room =
                                    chosen_serving_room.saturating_add(priced.saturating_sub(elided_bytes));
                                priced = elided_bytes;
                            }
                        }
                    }
                }
            }
        }
        let mut settle_ceiling = BankCeiling {
            whole: bank_ceiling.whole.clone(),
            ceiling: bank_ceiling.ceiling,
            places: bank_ceiling.places,
        };
        if let Priced::Measured(p) = raw_prices {
            let settled_slots = slots_within(chosen_serving_room, (points[0], *ceiling), &reserved)?;
            if p.prune_boundary_sited_layers(settle_ceiling.whole.bank_mut(), settled_slots) > 0 {
                let pruned_bank = settle_ceiling.whole.bank();
                let pruned_reserved = |slots| pruned_bank.resident_charge(slots).map_err(PlanError::ResourcePlanning);
                let pruned_points = rising(pruned_bank.floor(), *ceiling, &pruned_reserved)?;
                let pruned_bytes = price_mandatory(&settle_ceiling.whole, pruned_points[0], elide_shortlist)?;
                if pruned_bytes <= fits_within {
                    priced = pruned_bytes;
                } else {
                    settle_ceiling.whole = bank_ceiling.whole.clone();
                }
            }
        }
        let settled = Self::settle_bank_at(
            &settle_ceiling,
            pass,
            direct_prefill_once,
            pass_chunk_div,
            pass_experts_shared,
            elide_shortlist,
            chosen_idle_host,
            priced,
            definition,
            held,
            budget,
            confirm,
        )?;
        Ok(settled.map(|(mut draft, charge, confirmed)| {
            draft.load.parks_drafter_for_prefill = parks_drafter_for_prefill;
            draft.bank_mut().prefill_idle_class_bytes = chosen_idle_class;
            draft.bank_mut().prefill_idle_host_bytes = chosen_idle_host;
            (draft, charge, confirmed)
        }))
    }

    /// Remaining allocation-store headroom above a full whole-expert bank
    /// (`max_slots`) and `startup_state_bytes` inside
    /// `budget.for_elastic_bank().for_streamable_whole()` for an elastic
    /// streamed bank that can settle to `max_slots` (`may_hold_homes()`).
    /// Returns `None` for non-banked, already-whole, or capped banks.
    pub fn short_context_whole_headroom_bytes(
        &self,
        charge: &AssessmentMemoryCharge,
        budget: &super::MemoryBudget,
    ) -> Option<u64> {
        let bank = self.load.expert_bank()?;
        if bank.whole() || !bank.may_hold_homes() {
            return None;
        }
        let whole_bytes = bank.resident_charge(bank.max_slots()).ok()?;
        let settled_bytes = bank.resident_charge(bank.slots).ok()?;
        let extra_to_whole = whole_bytes.saturating_sub(settled_bytes);
        let short_budget = budget.for_elastic_bank().for_streamable_whole();
        let short_steady = charge
            .short_context_decode_steady_bytes(
                extra_to_whole,
                self.device.topology(),
                self.device.executor(),
            )
            .ok()?;
        Some(short_budget.device.available.saturating_sub(short_steady))
    }

    /// Post-settlement, capacity-neutral conveyor widening across both unified
    /// memory (`HostTier::Unified`) and discrete devices (`HostTier::Linked`):
    /// widens the settled bank's conveyor strictly without changing `slots`,
    /// growing device VRAM allocation bytes by even 1 byte, displacing any
    /// settled `HostTier` slot, consuming elastic prefill host headroom
    /// (`idle_host`), or exceeding `budget.max_allocation_bytes`. Falls back
    /// cleanly to `(draft, charge)` if certification violates any invariant;
    /// planning/invariant errors propagate.
    fn widen_conveyor_capacity_neutral<C: HeldCharge>(
        draft: Self,
        charge: C,
        idle_host: u64,
        definition: &ModelDefinition,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
    ) -> Result<(Self, C), PlanError> {
        let linked = draft.device.host == Some(HostTier::Linked);
        let (base_host_slots, host_slack_bytes) = if linked {
            match budget.host {
                Some(_) => {
                    if draft.host_left(charge.charge(), budget, 0)? <= 0 {
                        (0, Some(0))
                    } else {
                        let base_host_slots = match draft
                            .bank()
                            .host_ceiling()
                            .filter(|&ceiling| ceiling > 0 && !draft.bank().whole())
                        {
                            Some(ceiling) => {
                                let bank = draft.bank();
                                let host_charge = |slots: u64| {
                                    bank.host_charge(slots).map_err(PlanError::ResourcePlanning)
                                };
                                let points = rising(0, ceiling, &host_charge)?;
                                let mut most = points[0];
                                for &host in &points {
                                    if draft.host_left(charge.charge(), budget, host)? < 0 {
                                        break;
                                    }
                                    most = host;
                                }
                                most
                            }
                            None => 0,
                        };
                        let left_above_tier = draft.host_left(charge.charge(), budget, base_host_slots)?;
                        let left_above_prefill = budget.host_left(&draft, charge.charge(), idle_host)?;
                        (base_host_slots, Some(left_above_tier.min(left_above_prefill).max(0) as u64))
                    }
                }
                None => (0, None),
            }
        } else if !draft.bank().mapped_bank {
            let topology = draft.device.topology();
            let executor = &draft.device.executor;
            let heap_bytes = |contract| {
                let mut seen = Vec::new();
                executor
                    .placement(contract)
                    .iter()
                    .filter_map(|&id| match topology.kind(id)?.memory() {
                        seismic::KindMemory::Heap { index, bytes, .. } if !seen.contains(&index) => {
                            seen.push(index);
                            Some(bytes)
                        }
                        _ => None,
                    })
                    .sum::<u64>()
            };
            let upload_heap_bytes = heap_bytes(seismic::Contract::Upload);
            let slack = if upload_heap_bytes > 0 {
                let upload_cap = (upload_heap_bytes * 9 / 10).min(budget.device.available);
                let device_heap_bytes = heap_bytes(seismic::Contract::DeviceOnly);
                let unmapped_device_cap = device_heap_bytes.saturating_sub(upload_heap_bytes);
                let c = charge.charge();
                let mapped_used = c
                    .weight_demand
                    .upload
                    .saturating_add(c.weight_demand.shared)
                    .saturating_add(c.idle_class_demand.upload)
                    .saturating_add(c.idle_class_demand.shared);
                let device_spill = c
                    .weight_demand
                    .device
                    .saturating_add(c.state_bytes)
                    .saturating_add(c.idle_class_demand.device)
                    .saturating_sub(unmapped_device_cap * 85 / 100);
                upload_cap
                    .saturating_sub(mapped_used)
                    .saturating_sub(device_spill)
                    .min(upload_cap / 2)
            } else {
                0
            };
            (0, Some(slack))
        } else {
            (0, None)
        };
        let widened_bank = draft
            .bank()
            .with_capacity_neutral_conveyor(host_slack_bytes, Some(budget.max_allocation_bytes));
        if widened_bank.conveyor_records() == draft.bank().conveyor_records() {
            return Ok((draft, charge));
        }
        let base_bytes = charge
            .charge()
            .store_demands(draft.device.topology(), draft.device.executor())
            .map_err(PlanError::ResourcePlanning)?
            .allocation_bytes();
        let places = draft.bank().places;
        let mut load = (*draft.load).clone();
        load.bank = Some(widened_bank);
        let programs = load.program_plan(definition, draft.policy.codec)?;
        let widened_draft = draft.with_load_and_programs(load, programs).with_chain(places)?;
        let widened_charge = held.charge(definition, &widened_draft, budget)?;
        let widened_bytes = widened_charge
            .charge()
            .store_demands(widened_draft.device.topology(), widened_draft.device.executor())
            .map_err(PlanError::ResourcePlanning)?
            .allocation_bytes();
        let vram_ok = widened_bytes <= base_bytes && widened_draft.bank().slots == draft.bank().slots;
        let alloc_ok = budget.single_allocation_shortfall(widened_charge.charge()).is_none();
        let host_ok = if linked {
            widened_draft.host_left(widened_charge.charge(), budget, base_host_slots)? >= 0
                && budget.host_left(&widened_draft, widened_charge.charge(), idle_host)? >= 0
        } else {
            true
        };
        if vram_ok && alloc_ok && host_ok {
            Ok((widened_draft, widened_charge))
        } else {
            Ok((draft, charge))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn settle_bank_at<C: HeldCharge, T, E: From<PlanError>>(
        bank_ceiling: &BankCeiling,
        pass: PassLaunches,
        direct_prefill_once: bool,
        pass_chunk_div: u64,
        pass_experts_shared: bool,
        elide_shortlist: bool,
        idle_host: u64,
        priced: u64,
        definition: &ModelDefinition,
        held: &mut HeldCharges<C>,
        budget: &super::MemoryBudget,
        confirm: &mut impl FnMut(&Self, &AssessmentMemoryCharge) -> Result<Result<T, NonZeroU64>, E>,
    ) -> Result<Result<(Self, C, T), NoBank>, E> {
        let BankCeiling { whole, ceiling, .. } = bank_ceiling;
        let ceiling = *ceiling;
        let bank = whole.bank();
        let reserved = |slots| bank.resident_charge(slots).map_err(PlanError::ResourcePlanning);
        let points = rising(bank.floor(), ceiling, &reserved)?;
        // The mandatory part: what the load holds whatever it releases.
        let mandatory = whole.resized_with(
            points[0],
            ceiling,
            pass,
            direct_prefill_once,
            pass_chunk_div,
            pass_experts_shared,
            elide_shortlist,
            definition,
        )?;
        let floor_charge = held.charge(definition, &mandatory, budget)?.charge().clone();
        // Host memory that admits not even the tier's floor streams nothing,
        // whatever the device holds.
        if let Some(short) = mandatory.host_short(&floor_charge, budget)? {
            return Ok(Err(short));
        }
        if let Some(deficit_bytes) = budget.single_allocation_shortfall(&floor_charge) {
            return Ok(Err(NoBank::Short {
                resource: crate::ResourceKind::DeviceMemory,
                deficit_bytes,
                required: floor_charge.largest_single_allocation_bytes,
                available: budget.max_allocation_bytes,
                single_allocation: true,
            }));
        }
        let mandatory_bytes = floor_charge
            .store_demands(mandatory.device.topology(), mandatory.device.executor())
            .map_err(PlanError::ResourcePlanning)?
            .allocation_bytes();
        assert_eq!(mandatory_bytes, priced, "invariant violated: a pass of {pass:?} certifies to other bytes than it is priced at");
        let room = budget.room(&mandatory, &floor_charge)?;
        let elastic_budget = budget.for_elastic_bank();
        let elastic_room = elastic_budget.room(&mandatory, &floor_charge)?;
        let elastic_fits_floor = mandatory_bytes <= elastic_budget.device.available;
        let short_error = |draft: &Self, charge: &AssessmentMemoryCharge, deficit_bytes: NonZeroU64| -> Result<NoBank, PlanError> {
            let fit = if budget.live_below_capacity() && budget.fits_capacity(draft, charge)? {
                budget.fit_startup(draft, charge)?
            } else {
                budget.fit_whole(draft, charge)?
            };
            Ok(NoBank::Short {
                resource: limiting_resource(fit.limiting),
                deficit_bytes,
                required: fit.limiting_required,
                available: fit.limiting_available,
                single_allocation: fit.single_allocation_short,
            })
        };
        // A draft of `slots` under `ceiling`, its charge, and what it leaves
        // of the room (`Ok`) or how far it exceeds it (`Err`). Mandatory bank
        // floor (`points[0]`) is admitted against full `budget`; elastic slots
        // above the floor are bounded by `budget.for_elastic_bank()`.
        let charged = |held: &mut HeldCharges<C>, slots: u64, ceiling: u64| -> Result<_, E> {
            let draft = whole.resized_with(
                slots,
                ceiling,
                pass,
                direct_prefill_once,
                pass_chunk_div,
                pass_experts_shared,
                elide_shortlist,
                definition,
            )?;
            let charge = held.charge(definition, &draft, budget)?;
            let grown = charge
                .charge()
                .store_demands(draft.device.topology(), draft.device.executor())
                .map_err(PlanError::ResourcePlanning)?
                .allocation_bytes()
                .saturating_sub(mandatory_bytes);
            let left = if slots == points[0] {
                match room.checked_sub(grown) {
                    Some(left) => Ok(left),
                    None => Err(grown - room),
                }
            } else if !elastic_fits_floor {
                Err(mandatory_bytes
                    .saturating_add(grown)
                    .saturating_sub(elastic_budget.device.available))
            } else {
                match elastic_room.checked_sub(grown) {
                    Some(left) => Ok(left),
                    None => Err(grown - elastic_room),
                }
            };
            Ok((draft, charge, left))
        };
        // The most slots whose reservation the elastic bank room holds
        // (including any slack where Phase A or Phase B1 exceeds Phase B2 at
        // the bank's floor), each found short by its real charge giving up a step.
        let slack = floor_charge
            .bank_growth_slack(mandatory.device.topology(), mandatory.device.executor())
            .map_err(PlanError::ResourcePlanning)?;
        let most = if elastic_fits_floor {
            slots_within(elastic_room.saturating_add(slack), (points[0], ceiling), &reserved)?
        } else {
            points[0]
        };
        let mut at = points
            .iter()
            .position(|&slots| slots == most)
            .expect("invariant violated: the most slots a room holds end a charge level");
        loop {
            let slots = points[at];
            let (draft, charge) = match charged(held, slots, ceiling)? {
                (draft, charge, Ok(_)) => (draft, charge),
                (draft, charge, Err(excess)) if at == 0 => {
                    let deficit = NonZeroU64::new(excess).expect("a nonzero excess");
                    return Ok(Err(short_error(&draft, charge.charge(), deficit)?));
                }
                (_, _, Err(_)) => {
                    at -= 1;
                    continue;
                }
            };
            let (draft, charge) =
                Self::widen_conveyor_capacity_neutral(draft, charge, idle_host, definition, held, budget)?;
            let deficit = match confirm(&draft, charge.charge())? {
                Ok(found) => return Ok(Ok((draft, charge, found))),
                Err(deficit) if at == 0 => {
                    return Ok(Err(short_error(&draft, charge.charge(), deficit)?));
                }
                Err(deficit) => deficit,
            };
            // The bank gives up at least the bytes the plan is short.
            let kept = reserved(slots)?.saturating_sub(deficit.get());
            let mut fewer = 0;
            for (index, &slots) in points[..at].iter().enumerate() {
                if reserved(slots)? <= kept {
                    fewer = index;
                }
            }
            at = fewer;
        }
    }

    /// The tile-saturated prompt-group pass ceiling for a whole (non-streamed)
    /// plan, as a [`PassLaunches`].
    fn whole_pass_cap(&self, definition: &ModelDefinition) -> Result<PassLaunches, PlanError> {
        let max = usize::try_from(self.whole_places(definition)?)
            .ok()
            .and_then(std::num::NonZeroUsize::new)
            .expect("invariant violated: whole_places is at least one launch");
        Ok(PassLaunches::new(max))
    }

    /// The tile-saturation prompt-group pass floor for a streamed (partial)
    /// expert bank: enough launches to amortize grouped-GEMM tile padding
    /// across 8 tiles per expert (`8 * whole_places`, clamped to `[16, 32]`
    /// launches, never below `whole_places`, and capped by
    /// `prompt_places(definition)`). Passes up to this floor are evaluated
    /// purely by the cost model; passes above it are additionally gated on
    /// `serving_room` working-set share, bank slot retention, and
    /// `2 * evicted_bytes <= unresident_bytes` so high-memory hosts amortize
    /// cold-expert storage I/O over long prompts without letting 1M-context
    /// arenas cannibalize the resident expert bank (#378, #645).
    fn streamed_tile_pass_floor(&self, definition: &ModelDefinition) -> Result<PassLaunches, PlanError> {
        let whole = self.whole_places(definition)?;
        let cap = whole
            .saturating_mul(8)
            .clamp(16, 32)
            .max(whole)
            .min(self.prompt_places(definition))
            .max(1);
        let max = usize::try_from(cap)
            .ok()
            .and_then(std::num::NonZeroUsize::new)
            .expect("invariant violated: streamed_tile_pass_floor is at least one launch");
        Ok(PassLaunches::new(max))
    }

    /// The chains a plan holding its experts whole may run, longest first,
    /// starting from its tile-saturated [`Self::whole_places`] and halving
    /// down to one launch, where `bound.limit` holds its unbanked weights.
    fn whole_chains(&self, definition: &ModelDefinition, bound: HeldBound) -> Result<Option<Vec<u64>>, PlanError> {
        if let Some(limit) = bound.limit {
            let split_host = matches!(self.device.host, Some(HostTier::Linked));
            let measure = |load: &ModelLoadPlan| match limit {
                WeightBound::Cap(_) => weight_bytes(load),
                WeightBound::Room(_) => device_weight_bytes(load, split_host),
            };
            let bytes = if self.load.bank.is_some() {
                measure(&self.load.clone().unbanked())?
            } else {
                measure(&self.load)?
            };
            if bytes > limit.bytes() {
                return Ok(None);
            }
        }
        let mut places = vec![self.whole_places(definition)?];
        while let Some(&last) = places.last().filter(|&&last| last > 1) {
            places.push(last.div_ceil(2));
        }
        Ok(Some(places))
    }

    /// The draft with its experts held whole: its prompt groups chain up to
    /// [`Self::whole_places`] launches.
    pub(crate) fn held_whole(&self, definition: &ModelDefinition) -> Result<Self, PlanError> {
        self.held_whole_at(definition, self.whole_places(definition)?)
    }

    /// The most launches a prompt group of a whole (non-streamed) plan chains:
    /// enough launches to fill one grouped-GEMM tile
    /// ([`perchcore_cost_model::ROUTED_TILE_ROWS`]) per expert at the sparsest
    /// routed layer (`ceil(experts * ROUTED_TILE_ROWS / (selected * max_launch_rows))`),
    /// capped by `prompt_places(definition)`. Beyond one tile per expert, a
    /// whole model has zero streaming misses to amortize, so larger passes
    /// only grow the workspace arena linearly with context length.
    fn whole_places(&self, definition: &ModelDefinition) -> Result<u64, PlanError> {
        let launch_rows = (self.policy.limits.max_launch_rows as u64).max(1);
        let needed = super::bank::routed_layers(definition)
            .map(|(_, _, routed)| super::bank::whole_tile_launches(routed.experts, routed.selected, launch_rows))
            .max();
        Ok(match needed {
            Some(launches) => launches.min(self.prompt_places(definition)).max(1),
            None => 1,
        })
    }

    /// The draft with its experts held whole, its prompt groups chaining up
    /// to `places` launches.
    fn held_whole_at(&self, definition: &ModelDefinition, places: u64) -> Result<Self, PlanError> {
        if self.load.bank.is_none() {
            return self.clone().with_chain(places);
        }
        let load = self.load.clone().unbanked();
        let programs = load.program_plan(definition, self.policy.codec)?;
        self.with_load_and_programs(load, programs).with_chain(places)
    }

    /// The draft holding its experts as `held` does, a plan of the same
    /// target that differs from this one only in its drafter (this one the
    /// target's plain plan, `held` the plan that drafts): through the same
    /// bank at the same slots, ceiling and host tier, or whole beside it. A
    /// bank is of the target's weights alone, so the bank built here is
    /// `held`'s, which is asserted. The one way to price a drafter: the two
    /// plans' charges at one holding of the experts.
    pub fn holding_as(&self, definition: &ModelDefinition, held: &Self) -> Result<Self, PlanError> {
        let draft = match held.load.bank.as_ref() {
            None => self.held_whole_at(definition, held.policy.limits.chain_capacity.get() as u64)?,
            Some(bank) => {
                let load = self.load.clone().banked_as(definition, bank, bank.window_slots())?;
                let programs = load.program_plan(definition, self.policy.codec)?;
                self.with_load_and_programs(load, programs).with_chain(bank.places)?
            }
        };
        assert_eq!(draft.load.bank, held.load.bank, "a plain plan's bank differs from its drafted plan's");
        assert_eq!(
            draft.policy.limits, held.policy.limits,
            "a plain plan's limits differ from its drafted plan's"
        );
        Ok(draft)
    }

    /// This drafted plan stripped of its drafter component, policy, and
    /// program slots, keeping its target weights, expert bank (if any), and
    /// limits intact: identical to `ExecutionPlanner::prepare` on the plain
    /// definition followed by [`Self::holding_as`], without re-planning every
    /// target weight from scratch.
    pub fn without_drafter(&self, plain_definition: &ModelDefinition) -> Result<Self, PlanError> {
        if plain_definition.draft.is_some() {
            return Err(PlanError::Topology(
                "without_drafter requires a plain model definition without a drafter",
            ));
        }
        let mut load = (*self.load).clone();
        load.head = None;
        load.target
            .retain(|weight| weight.component.kind != ArtifactComponentKind::Draft);
        load.unplaced_output.retain(|weight| {
            weight.component.kind != ArtifactComponentKind::Draft
                && !matches!(
                    weight.role.scope,
                    perchcore_family_contracts::WeightScope::HeadBlock(_)
                )
        });
        for weight in &mut load.target {
            if let super::Holding::Streamed(rows) = &mut weight.holding {
                if matches!(rows.fill, super::TableFill::Imported(_)) {
                    let slots = weight
                        .shape
                        .first()
                        .copied()
                        .and_then(|total| total.checked_sub(rows.landing_rows))
                        .ok_or(PlanError::Arithmetic("streamed table slots underflow"))?;
                    let plain_selected_rows =
                        perchcore_batching::row_class(self.policy.limits.max_selected_rows)
                            .ok_or_else(|| {
                                PlanError::InvalidDefinition(format!(
                                    "{} selected rows have no row class",
                                    self.policy.limits.max_selected_rows
                                ))
                            })? as u64;
                    let tile = weight.resident.tile_rows();
                    let landing_rows = plain_selected_rows.div_ceil(tile) * tile;
                    weight.shape[0] = slots + landing_rows;
                    weight.resident_bytes =
                        super::weights::representation_bytes(weight.resident, &weight.shape)
                            .map_err(PlanError::InvalidDefinition)?;
                    rows.landing_rows = landing_rows;
                    rows.fill = super::TableFill::Imported(super::TableFlights {
                        flights: self.policy.limits.flights(),
                        lanes: 1,
                        fronts: false,
                    });
                }
            }
        }
        load.readout_candidates.clear();
        load.rebuild_role_index();
        if self.policy.path == ExecutionPath::Native
            && crate::programs::graph::readout::reads_progressive_heads(self.device.backend)
                .map_err(PlanError::ResourcePlanning)?
        {
            load = load
                .with_readout_candidates(plain_definition)
                .map_err(PlanError::InvalidDefinition)?;
        }
        let programs = load.program_plan(plain_definition, self.policy.codec)?;
        Ok(Self {
            device: self.device.clone(),
            components: ComponentPlan {
                target: self.components.target,
                head: None,
                vision: self.components.vision,
            },
            load: Box::new(load),
            programs: Box::new(programs),
            capabilities: CapabilityPlan {
                max_draft_proposals: None,
                vision: self.capabilities.vision,
            },
            policy: ResolvedPolicy {
                path: self.policy.path,
                method: PlannedMethod::Plain,
                codec: self.policy.codec,
                selection: ComponentSelection {
                    head: false,
                    vision: self.policy.selection.vision,
                },
                limits: self.policy.limits,
            },
            forbid_drafter_parking: self.forbid_drafter_parking,
        })
    }

    /// A test draft whose target weights load through `substrate`'s expert
    /// bank at `slots` under `ceiling` (with `host_slots`, `host_cap`, and no
    /// CPU sites), keeping its resident `ProgramPlan` so CPU tests exercise
    /// banked residency (`import_whole`, empty and populated host-tier
    /// slices, and multi-slab home views) without needing a GPU.
    #[cfg(any(test, feature = "fixtures"))]
    pub(crate) fn test_bank_substrate(
        backend: seismic::BackendName,
        host: super::bank::HostTier,
    ) -> super::bank::BankSubstrate {
        super::bank::BankSubstrate {
            backend,
            allocations: seismic::NativeAllocations::EXACT,
            host,
            has_side_queue: backend.fills_beside_compute(),
            wddm: false,
            site_workers: 1,
            mapped_bank: matches!(host, super::bank::HostTier::Unified(_)),
        }
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub(crate) fn with_test_bank(
        &self,
        definition: &ModelDefinition,
        substrate: super::bank::BankSubstrate,
        slots: u64,
        ceiling: u64,
        host_slots: u64,
        host_cap: Option<u64>,
    ) -> Result<Self, PlanError> {
        let mut load = self
            .load
            .clone()
            .unbanked()
            .with_decode_rows(self.bank_decode_rows())
            .with_head_steps(self.policy.method.head_steps())
            .with_expert_bank(definition, ceiling, None, 1, self.policy.limits.flights(), substrate)?
            .with_bank_slots(slots, ceiling)?;
        let bank = load.bank.as_mut().expect("the load was just banked");
        bank.host_slots = host_slots;
        bank.host_cap = host_cap;
        let refused = (0..bank.layers().len())
            .map(|_| super::bank::LayerSite::Refused("test".into()))
            .collect();
        *bank = bank
            .clone()
            .with_sites(refused)
            .map_err(PlanError::ResourcePlanning)?;
        let programs = load.program_plan(definition, self.policy.codec)?;
        Ok(Self {
            load: Box::new(load),
            programs: Box::new(programs),
            ..self.clone()
        })
    }

    /// The draft with prompt groups of up to `chain` launches.
    fn with_chain(mut self, chain: u64) -> Result<Self, PlanError> {
        self.policy.limits.chain_capacity = usize::try_from(chain)
            .ok()
            .and_then(NonZeroUsize::new)
            .ok_or(PlanError::Arithmetic("a prompt group's chain exceeds usize"))?;
        Ok(self)
    }

    /// The most launches a prompt group chains: every chunk of a
    /// whole-context prompt.
    fn prompt_places(&self, definition: &ModelDefinition) -> u64 {
        definition
            .decoder
            .context_limit
            .div_ceil(self.policy.limits.max_launch_rows as u64)
    }

    /// The bank of a draft that streams its experts.
    fn bank(&self) -> &super::ExpertBankPlan {
        self.load.bank.as_ref().expect("a streamed plan holds its bank")
    }

    /// The draft committing `slots` of its expert bank and `host_slots` of its
    /// host tier at the load, its ceiling kept ([`ModelLoadPlan::with_load_slots`]):
    /// what the target import's claim admits of the slots planned.
    pub fn with_load_slots(self, slots: u64, host_slots: u64) -> Result<Self, PlanError> {
        Ok(Self {
            load: Box::new(self.load.with_load_slots(slots, host_slots)?),
            ..self
        })
    }

    /// Cap physically backed tail decode-stage scratch slots per group to `cap`.
    pub fn with_decode_stage_cap(self, cap: u64) -> Result<Self, PlanError> {
        Ok(Self {
            load: Box::new(self.load.with_decode_stage_cap(cap)?),
            ..self
        })
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn with_load_for_test(self, load: ModelLoadPlan) -> Self {
        Self { load: Box::new(load), ..self }
    }

    pub fn admit(self, resources: ResourcePlan) -> Result<ExecutionPlan, PlanError> {
        let planned_weight_bytes = resources
            .bytes()
            .target_weights
            .checked_add(resources.bytes().head_weights)
            .and_then(|bytes| bytes.checked_add(resources.bytes().vision_weights))
            .ok_or(PlanError::Arithmetic("resident weight byte count overflow"))?;
        if planned_weight_bytes == 0 {
            return Err(PlanError::Topology(
                "resource plan has no resident target weights",
            ));
        }
        let largest_allocation = resources
            .largest_single_allocation()
            .map_err(PlanError::ResourcePlanning)?
            .max(
                self.load
                    .largest_single_device_allocation()
                    .map_err(PlanError::ResourcePlanning)?,
            );
        if largest_allocation > self.device.max_allocation_bytes {
            return Err(PlanError::Resource(crate::CapacityError::new(
                crate::ResourceKind::DeviceMemory,
                largest_allocation,
                self.device.max_allocation_bytes,
            )));
        }
        Ok(ExecutionPlan {
            device: self.device,
            components: self.components,
            load: self.load,
            programs: self.programs,
            resources: Box::new(resources),
            capabilities: self.capabilities,
            policy: self.policy,
        })
    }
}

impl ExecutionPlan {
    /// The plan of a component that opens no expert bank
    /// ([`ModelLoadPlan::without_expert_bank`]).
    pub fn without_expert_bank(self) -> Self {
        Self { load: Box::new(self.load.without_expert_bank()), ..self }
    }

    /// The plan committing `slots` of its expert bank and `host_slots` of its
    /// host tier at the load, its ceiling kept ([`ModelLoadPlan::with_load_slots`]).
    pub fn with_load_slots(self, slots: u64, host_slots: u64) -> Result<Self, PlanError> {
        Ok(Self { load: Box::new(self.load.with_load_slots(slots, host_slots)?), ..self })
    }

    /// Cap physically backed tail decode-stage scratch slots per group to `cap`.
    pub fn with_decode_stage_cap(self, cap: u64) -> Result<Self, PlanError> {
        Ok(Self { load: Box::new(self.load.with_decode_stage_cap(cap)?), ..self })
    }

    pub fn device(&self) -> &PlannedDevice {
        &self.device
    }

    pub fn components(&self) -> &ComponentPlan {
        &self.components
    }

    pub fn weights(&self) -> impl Iterator<Item = &WeightPlan> {
        self.load.weights()
    }

    pub fn load(&self) -> &ModelLoadPlan {
        &self.load
    }

    pub fn programs(&self) -> &ProgramPlan {
        &self.programs
    }

    pub fn resources(&self) -> &ResourcePlan {
        &self.resources
    }

    pub fn capabilities(&self) -> CapabilityPlan {
        self.capabilities
    }

    pub fn policy(&self) -> &ResolvedPolicy {
        &self.policy
    }

    /// Upper bound on uncompleted command buffers this load can keep live on
    /// the device's ordered command queue at once.
    pub fn command_buffer_capacity(&self) -> usize {
        command_buffer_capacity(&self.programs, &self.load, self.policy.limits())
    }
}

/// Exact upper bound on uncompleted command buffers a load can keep live on a
/// device's single ordered command queue at once.
///
/// Derived from the plan's own owners with zero chosen constants:
/// - Per-step target decode: `SubmissionChunks::count(blocks + 2)` base
///   submissions (entry + blocks + exit) + `host_tables` gate cuts + per
///   streamed layer `2` cuts (`1` host-gate `wait_event` cut + `1` AGX
///   indirect-dispatch cut) + `1` site-gate cut per CPU-sited layer.
/// - Pipelined target decode: `decode_step_cbs * limits.flights().groups()`.
/// - Streamed/chained prefill: `SubmissionChunks::count(places * (blocks + 2))`
///   base submissions + `places * host_tables` gate cuts + per streamed layer
///   `windows * (1 + 2 * window_rounds + 1 + has_host_tier) + 1` fill/cut CBs +
///   `(groups - 1) * decode_step_cbs` for any concurrent pipelined step.
/// - Concurrent non-target submissions from `limits.class_slots(places,
///   fronts)`: readout + drafter (if enabled) + vision (if enabled) + state +
///   `1` synchronous staging/service CB.
fn command_buffer_capacity(
    programs: &ProgramPlan,
    load: &ModelLoadPlan,
    limits: ResourceLimits,
) -> usize {
    use crate::programs::native_target::SubmissionChunks;

    let groups = limits.flights().groups();
    let blocks = programs.target().blocks().len();
    let host_tables = load.host_tables().len();
    let bank = load.expert_bank();
    let places = bank.map_or(limits.chain_capacity.get(), |bank| {
        usize::try_from(bank.places).unwrap_or(usize::MAX)
    });

    let runs_per_step = blocks.saturating_add(2);
    let decode_chunks = SubmissionChunks::count(runs_per_step);
    let streamed_decode_cuts = bank.map_or(0, |bank| {
        let layers = bank.layers().len();
        let sited = (0..layers).filter(|&layer| bank.sited(layer)).count();
        layers.saturating_mul(2).saturating_add(sited)
    });
    let decode_step_cbs = decode_chunks
        .saturating_add(host_tables)
        .saturating_add(streamed_decode_cuts);
    let decode_in_flight = decode_step_cbs.saturating_mul(groups);

    let chain_runs = places.saturating_mul(runs_per_step);
    let chain_chunks = SubmissionChunks::count_prefill(chain_runs);
    let streamed_chain_cuts = bank.map_or(0, |bank| {
        let layers = bank.layers().len();
        let windows = usize::try_from(bank.windows()).unwrap_or(usize::MAX);
        let rounds = usize::try_from(bank.window_rounds()).unwrap_or(usize::MAX);
        let tier_indirect = usize::from(bank.host_slots > 0);
        let per_window = 1usize
            .saturating_add(rounds.saturating_mul(2))
            .saturating_add(1)
            .saturating_add(tier_indirect);
        let per_layer = windows.saturating_mul(per_window).saturating_add(1);
        layers.saturating_mul(per_layer)
    });
    let chain_in_flight = chain_chunks
        .saturating_add(places.saturating_mul(host_tables))
        .saturating_add(streamed_chain_cuts)
        .saturating_add(decode_step_cbs.saturating_mul(groups.saturating_sub(1)));

    let target_cbs = decode_in_flight.max(chain_in_flight);

    let slots = limits.class_slots(places, load.chains_front());
    let readout_cbs = slots.readout.activations;
    let drafter_cbs = if programs.head().is_some() || programs.draft().is_some() {
        slots.head.activations
    } else {
        0
    };
    let vision_cbs = usize::from(programs.vision().is_some());
    let state_cbs = slots.state.activations;
    let service_cbs = 1;

    target_cbs
        .saturating_add(readout_cbs)
        .saturating_add(drafter_cbs)
        .saturating_add(vision_cbs)
        .saturating_add(state_cbs)
        .saturating_add(service_cbs)
}

/// Structural key for a cached banked charge: every field of a draft's bank
/// and policy that [`AssessmentMemoryCharge::at_bank_slots`] cannot derive
/// from a previously certified charge.
#[derive(Clone, Debug, PartialEq, Eq)]
struct BankChargeKey {
    pass: PassLaunches,
    direct_prefill_once: bool,
    pass_chunk_div: u64,
    pass_experts_shared: bool,
    has_draft_shortlist: bool,
    streamed_embedding: bool,
    resident: bool,
    may_hold_homes: bool,
    places: u64,
    mapped_bank: bool,
    vram_stage_bytes: u64,
    window_slots: u64,
    decode_rows: u64,
    paths: super::BankPaths,
    sites: super::BankSites,
    limits: ResourceLimits,
    method: PlannedMethod,
}

/// Structural key for a cached whole-plan charge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WholeChargeKey {
    limits: ResourceLimits,
    method: PlannedMethod,
    device_available: u64,
    streamed_embedding: bool,
}

/// The charge of each way [`ExecutionPlanDraft::with_held_experts`] holds
/// a draft's experts, once charged: through a bank, at whatever slots, or
/// whole. A bank search's plans differ only in their slots, whose charges
/// follow from any one's ([`AssessmentMemoryCharge::at_bank_slots`]), and a
/// whole plan is the one its draft's experts held whole make at one chain,
/// so each way is charged from its structure
/// ([`crate::assessment::StructuralCharge`]) once in a search, as a `C` ([`HeldCharge`]).
#[derive(Clone, Debug)]
pub struct HeldCharges<C = AssessmentMemoryCharge> {
    /// A bank's, by the structural inputs its certification depended on.
    banked: Option<(BankChargeKey, C)>,
    /// A whole plan's, by the policy limits (including chain launches) and
    /// method it was certified at.
    whole: Option<(WholeChargeKey, C)>,
}

impl<C> Default for HeldCharges<C> {
    fn default() -> Self {
        Self { banked: None, whole: None }
    }
}

/// What a search keeps of each way's charge ([`HeldCharges`]): the charge,
/// and what else its structure's one certification gives.
pub trait HeldCharge: Clone {
    /// The charge of `draft`, from its structure, priced against `budget`.
    fn of(definition: &ModelDefinition, draft: &ExecutionPlanDraft, budget: &super::MemoryBudget) -> Result<Self, PlanError>;

    fn charge(&self) -> &AssessmentMemoryCharge;

    /// This, of a draft of the same structure whose charge is `charge`.
    fn at(self, charge: AssessmentMemoryCharge) -> Self;
}

impl HeldCharge for AssessmentMemoryCharge {
    fn of(definition: &ModelDefinition, draft: &ExecutionPlanDraft, budget: &super::MemoryBudget) -> Result<Self, PlanError> {
        draft.memory_charge_for_budget(definition, budget)
    }

    fn charge(&self) -> &AssessmentMemoryCharge {
        self
    }

    fn at(self, charge: AssessmentMemoryCharge) -> Self {
        charge
    }
}

impl<C: HeldCharge> HeldCharges<C> {
    /// The charge of `draft`, of its way of holding its experts, priced against `budget`.
    fn charge(&mut self, definition: &ModelDefinition, draft: &ExecutionPlanDraft, budget: &super::MemoryBudget) -> Result<C, PlanError> {
        let Some(bank) = draft.load.bank.as_ref() else {
            let structure = WholeChargeKey {
                limits: draft.policy.limits,
                method: draft.policy.method,
                device_available: budget.available(),
                streamed_embedding: draft.load.has_streamed_embedding(),
            };
            return match &self.whole {
                Some((of, whole)) if *of == structure => Ok(whole.clone()),
                _ => Ok(self.whole.insert((structure, C::of(definition, draft, budget)?)).1.clone()),
            };
        };
        let structure = BankChargeKey {
            pass: bank.pass,
            direct_prefill_once: bank.direct_prefill_once,
            pass_chunk_div: bank.pass_chunk_div,
            pass_experts_shared: bank.pass_experts_shared,
            has_draft_shortlist: draft.load.has_draft_shortlist(),
            streamed_embedding: draft.load.has_streamed_embedding(),
            resident: bank.resident,
            may_hold_homes: bank.may_hold_homes(),
            places: bank.places,
            mapped_bank: bank.mapped_bank,
            vram_stage_bytes: bank.vram_stage_bytes().map_err(PlanError::ResourcePlanning)?,
            window_slots: bank.window_slots(),
            decode_rows: bank.decode_rows(),
            paths: bank.paths,
            sites: bank.sites.clone(),
            limits: draft.policy.limits,
            method: draft.policy.method,
        };
        match &self.banked {
            Some((of, held)) if *of == structure => {
                let charge = held
                    .charge()
                    .clone()
                    .at_bank_slots(&draft.load, draft.device.backend(), budget)
                    .map_err(PlanError::ResourcePlanning)?;
                Ok(held.clone().at(charge))
            }
            _ => Ok(self.banked.insert((structure, C::of(definition, draft, budget)?)).1.clone()),
        }
    }
}

/// A charge's refusal as planning's: a kernel domain the graphs violate is
/// the plan's.
fn charge_error(error: crate::assessment::AssessmentError) -> PlanError {
    match error {
        crate::assessment::AssessmentError::Graph(crate::GraphError::KernelDomain(violation)) => {
            PlanError::KernelDomain(violation)
        }
        error => PlanError::ResourcePlanning(error.to_string()),
    }
}

/// A draft and the checked memory charge of it at the model's context
/// (`assessment::execution_memory_charge`): what planning confirmed of it,
/// which a load reads rather than charging it again.
#[derive(Clone, Debug)]
pub struct ChargedDraft<C = AssessmentMemoryCharge> {
    draft: ExecutionPlanDraft,
    charge: C,
}

impl ChargedDraft {
    /// `draft` with its charge (`assessment::execution_memory_charge`).
    pub fn of(definition: &ModelDefinition, draft: ExecutionPlanDraft) -> Result<Self, PlanError> {
        let charge = draft.memory_charge(definition)?;
        Ok(Self { draft, charge })
    }

}

impl<C: HeldCharge> ChargedDraft<C> {
    pub fn draft(&self) -> &ExecutionPlanDraft {
        &self.draft
    }

    pub fn charge(&self) -> &AssessmentMemoryCharge {
        self.charge.charge()
    }

    pub fn into_draft(self) -> ExecutionPlanDraft {
        self.draft
    }
}

/// Why a load's experts are held in no plan ([`ExecutionPlanDraft::with_held_experts`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoBank {
    /// The plan's experts cannot stream.
    Unstreamed(UnstreamedExperts),
    /// The load's own `bound` is below the weights the plan `needed` at the
    /// bank's floor.
    Bound { bound: WeightBound, needed: u64 },
    /// The plan at the bank's floor is still `deficit_bytes` short (`required`
    /// against live `available` room in `resource`).
    Short {
        resource: crate::ResourceKind,
        deficit_bytes: NonZeroU64,
        required: u64,
        available: u64,
        single_allocation: bool,
    },
}

/// A planning refusal that the experts cannot stream as [`NoBank`]; any
/// other as the failure it is.
fn unstreamed<T, E: From<PlanError>>(error: PlanError) -> Result<Result<T, NoBank>, E> {
    match error {
        PlanError::Unstreamed(reason) => Ok(Err(NoBank::Unstreamed(reason))),
        error => Err(error.into()),
    }
}

/// A load's own bound on its weights, one kind at once
/// (`ModelPolicy::weight_bound`): a weight cap bounds every weight byte the
/// load holds, wherever it lies, its host tier's among them; a device room
/// bounds only what the device holds, so a discrete GPU's host tier is left
/// to host memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightBound {
    /// A cap on every weight byte the load holds, in bytes.
    Cap(u64),
    /// A bound on the weight bytes the device holds, in bytes.
    Room(u64),
}

impl WeightBound {
    /// The bound's bytes, whichever its kind.
    pub fn bytes(self) -> u64 {
        match self {
            Self::Cap(bytes) | Self::Room(bytes) => bytes,
        }
    }
}

impl std::fmt::Display for WeightBound {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cap(bytes) => write!(formatter, "a weight cap of {bytes} bytes"),
            Self::Room(bytes) => write!(formatter, "a device room of {bytes} bytes"),
        }
    }
}

/// What bounds the weights a plan holds its experts in: always the
/// device's room for them, which no plan's bank exceeds, and the load's own
/// bound where it has one ([`WeightBound`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldBound {
    /// The device's room for the load's weights, in bytes.
    room: u64,
    /// The load's own bound (`ModelPolicy::weight_bound`).
    limit: Option<WeightBound>,
}

/// Weight footprint priced at one bank slot count for [`resolve_ceiling`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CeilingPrice {
    /// Bytes in the device's own memory store (`DeviceRam` on split GPUs,
    /// unified memory on unified hosts), bounded by `HeldBound::room` and
    /// `WeightBound::Room`.
    device: u64,
    /// Total weight bytes held by the load (`device + upload + shared`),
    /// bounded by `WeightBound::Cap`.
    total: u64,
}

impl HeldBound {
    /// The bound of a load under its own `limit`, when it has one, on a
    /// device of `room` bytes for its weights.
    pub fn of(limit: Option<WeightBound>, room: u64) -> Self {
        Self { room, limit }
    }

    /// The bound of `room` bytes of the device for a load's weights alone.
    pub fn room(room: u64) -> Self {
        Self { room, limit: None }
    }

    /// Whether `price` fits within both `self.room` and any explicit `self.limit`.
    fn admits(self, price: CeilingPrice) -> bool {
        price.device <= self.room && self.admits_limit(price)
    }

    /// Whether `price` satisfies the load's explicit `self.limit` (if any).
    fn admits_limit(self, price: CeilingPrice) -> bool {
        match self.limit {
            None => true,
            Some(WeightBound::Room(limit)) => price.device <= limit,
            Some(WeightBound::Cap(limit)) => price.total <= limit,
        }
    }

    /// The byte measure compared against `self.limit` when reporting `NoBank::Bound`.
    fn needed_for_limit(self, price: CeilingPrice) -> u64 {
        match self.limit {
            Some(WeightBound::Cap(_)) => price.total,
            _ => price.device,
        }
    }
}

/// The whole form a placement holds the experts in
/// ([`ExecutionPlanDraft::place`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WholeForm {
    /// A bank of every expert, which sheds slots under a memory press, as
    /// a streamed bank does while it serves.
    Bank,
    /// Each expert in its own allocation, where only that fits.
    Resident,
}

/// What a placement decided ([`ExecutionPlanDraft::place`]) and the figures
/// it decided on.
struct Placement<C, T> {
    figures: PlacementFigures,
    outcome: Placing<C, T>,
}

/// A placement's outcome: a whole plan, which holds no price; what a
/// streamed plan settles from; or why no plan holds the experts.
enum Placing<C, T> {
    Whole { draft: ExecutionPlanDraft, charge: C, found: T },
    Short { ceiling: BankCeiling, short: Option<(u64, u64)> },
    None(NoBank),
}

/// The figures a placement decided on: how the device's graphs are
/// priced, the form held, and, for each whole form tried (the bank at the
/// last pass tried, its smallest), its fit as the verdict that decided it
/// reads it and the terms of the charge that fit was of.
struct PlacementFigures {
    pricing: crate::platform::GraphPricing,
    form: Option<WholeForm>,
    bank: Option<Need>,
    resident: Option<Need>,
}

/// A whole form's fit, where `budget` judged it (none where `confirm` alone
/// did), and its charge's terms.
struct Need {
    fit: Option<super::WholeFit>,
    terms: NeedTerms,
}

/// The terms of a whole plan's charge (`AssessmentMemoryCharge`): its
/// weights and what of them lies in device storage, its state at the fit
/// depth, at startup and once loaded, its graph pools at its prompt groups'
/// chain places, its recorded
/// graphs in device and upload storage, its prepared resources, the
/// worker's device bytes, the startup and component import peaks, and the
/// allocation they compose to.
struct NeedTerms {
    weights: u64,
    weights_device: u64,
    state: u64,
    startup_state: u64,
    graph_pools: u64,
    chain_places: usize,
    recorded_graphs_device: u64,
    recorded_graphs_upload: u64,
    prepared: u64,
    process: u64,
    qualification_peak: u64,
    target_upload_peak: u64,
    head_upload_peak: u64,
    component_upload: u64,
    host_bytes: u64,
    allocation: u64,
}

impl NeedTerms {
    fn of(draft: &ExecutionPlanDraft, charge: &AssessmentMemoryCharge) -> Result<Self, PlanError> {
        let bounds = &charge.bounds;
        let allocation = charge
            .store_demands(draft.device.topology(), draft.device.executor())
            .map_err(PlanError::ResourcePlanning)?
            .allocation_bytes();
        let resource = |result: Result<u64, String>| result.map_err(PlanError::ResourcePlanning);
        Ok(Self {
            weights: charge.weight_demand.checked_bytes().ok_or(PlanError::Arithmetic("weight demand overflows"))?,
            weights_device: charge.weight_demand.device,
            state: charge.state_bytes,
            startup_state: charge.startup_state_bytes,
            graph_pools: bounds.graph_bytes,
            chain_places: draft.policy.limits.chain_capacity.get(),
            recorded_graphs_device: bounds.recorded_graph_bytes - bounds.recorded_graph_upload_bytes,
            recorded_graphs_upload: bounds.recorded_graph_upload_bytes,
            prepared: resource(bounds.prepared_resource_bytes())?,
            process: resource(bounds.device_process.bytes())?,
            qualification_peak: bounds.qualification_peak_bytes,
            target_upload_peak: bounds.target_upload_peak_bytes,
            head_upload_peak: bounds.head_upload_peak_bytes,
            component_upload: bounds.component_upload_bytes,
            host_bytes: resource(charge.host_bytes())?,
            allocation,
        })
    }
}

impl std::fmt::Display for NeedTerms {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            weights,
            weights_device,
            state,
            startup_state,
            graph_pools,
            chain_places,
            recorded_graphs_device,
            recorded_graphs_upload,
            prepared,
            process,
            qualification_peak,
            target_upload_peak,
            head_upload_peak,
            component_upload,
            host_bytes,
            allocation,
        } = self;
        write!(
            formatter,
            "weights {weights} ({weights_device} in device storage), state {state} (startup {startup_state}), \
             graph pools {graph_pools} at {chain_places} chain places, \
             recorded graphs {recorded_graphs_device} device and {recorded_graphs_upload} upload, prepared {prepared}, process {process}, \
             qualification {qualification_peak}, target import {target_upload_peak}, head import {head_upload_peak}, component import {component_upload}, host {host_bytes}, allocation {allocation}"
        )
    }
}

impl PlacementFigures {
    /// One event of a load's placement.
    fn report(&self) {
        let fit = |need: &Option<Need>| need.as_ref().and_then(|need| need.fit);
        let available = fit(&self.bank).or(fit(&self.resident)).map(|fit| fit.available);
        tracing::info!(
            budget_available = ?available,
            whole_bank_bytes = ?fit(&self.bank).map(|fit| fit.needed),
            whole_bank_short = ?fit(&self.bank).and_then(|fit| fit.short).map(NonZeroU64::get),
            whole_bank_limiting = ?fit(&self.bank).and_then(|fit| fit.limiting),
            whole_bank_terms = %self.bank.as_ref().map_or("none".to_owned(), |need| need.terms.to_string()),
            resident_bytes = ?fit(&self.resident).map(|fit| fit.needed),
            resident_short = ?fit(&self.resident).and_then(|fit| fit.short).map(NonZeroU64::get),
            resident_limiting = ?fit(&self.resident).and_then(|fit| fit.limiting),
            resident_terms = %self.resident.as_ref().map_or("none".to_owned(), |need| need.terms.to_string()),
            graph_pricing = ?self.pricing,
            form = ?self.form,
            "the load's experts are placed"
        );
    }
}

/// A load's placement ([`ExecutionPlanDraft::placed`]): a whole plan, which
/// holds no price, or what streaming its experts settles from.
pub enum Placed<C = AssessmentMemoryCharge> {
    Whole(ChargedDraft<C>),
    Short(Unplaced<C>),
}

/// A load whose experts no whole plan holds: what its second stage
/// streams them from, on the machine's prices ([`Self::streamed`]).
pub struct Unplaced<C = AssessmentMemoryCharge> {
    draft: ExecutionPlanDraft,
    ceiling: BankCeiling,
    bound: Option<WeightBound>,
    held: HeldCharges<C>,
    /// The limiting store's `(required, available)` from whole placement when
    /// it did not fit, for `PlanForm::Whole` capacity errors.
    short: Option<(u64, u64)>,
}

impl<C: HeldCharge> Unplaced<C> {
    /// The load's plan before its bank.
    pub fn draft(&self) -> &ExecutionPlanDraft {
        &self.draft
    }

    /// Capacity error when a `PlanForm::Whole` load cannot fit the budget.
    pub fn whole_short_error(&self) -> PlanError {
        let (required, available) = self.short.unwrap_or((1, 0));
        PlanError::Resource(crate::CapacityError::new(
            crate::ResourceKind::DeviceMemory,
            required,
            available,
        ))
    }

    /// The load's second stage: its experts streamed through the bank and
    /// host tier `budget` holds beside its mandatory part, each plan
    /// confirmed by `budget`, at the pass the machine's `prices` settle. A
    /// load no plan holds is refused with why.
    pub fn streamed(
        self,
        definition: &ModelDefinition,
        prices: &Priced<super::PlanPrices>,
        budget: &super::MemoryBudget,
    ) -> Result<ChargedDraft<C>, PlanError> {
        let Self { draft, ceiling, bound, mut held, .. } = self;
        let capacity = budget.capacity();
        let streamed = draft.streamed_in(
            ceiling,
            HeldBound::of(bound, capacity),
            definition,
            prices,
            &mut held,
            budget,
            &mut load_confirm(budget),
        )?;
        match streamed {
            Ok((draft, charge, ())) => Ok(ChargedDraft { draft, charge }),
            Err(no) => Err(refusal(no)),
        }
    }
}

/// A load's confirm of each plan against `budget`: every plan, banked or
/// resident, must fit `budget` — either its full served-context workload, or
/// (when live headroom is below structural capacity and the full workload fits
/// structural capacity) its actual startup demand, since KV history grows
/// elastically on demand after load.
fn load_confirm<'a>(
    budget: &'a super::MemoryBudget,
) -> impl FnMut(&ExecutionPlanDraft, &AssessmentMemoryCharge) -> Result<Result<(), NonZeroU64>, PlanError> + 'a {
    move |draft: &ExecutionPlanDraft, charge: &AssessmentMemoryCharge| {
        let whole = budget.fit_whole(draft, charge)?;
        if whole.short.is_none() {
            return Ok(Ok(()));
        }
        if budget.live_below_capacity() && budget.fits_capacity(draft, charge)? {
            return Ok(budget.fit_startup(draft, charge)?.short.map_or(Ok(()), Err));
        }
        Ok(Err(whole.short.expect("whole.short is Some")))
    }
}

/// Map a `WholeFit`'s limiting domain role to its [`crate::ResourceKind`].
fn limiting_resource(limiting: Option<crate::platform::DomainRole>) -> crate::ResourceKind {
    match limiting {
        Some(crate::platform::DomainRole::Staging) => crate::ResourceKind::HostStaging,
        _ => crate::ResourceKind::DeviceMemory,
    }
}

/// A load's refusal where no plan holds its experts.
fn refusal(no: NoBank) -> PlanError {
    match no {
        NoBank::Unstreamed(reason) => PlanError::Unstreamed(reason),
        NoBank::Bound { bound, needed } => PlanError::WeightBound { bound, needed },
        NoBank::Short { resource, required, available, .. } => PlanError::Resource(crate::CapacityError::new(
            resource,
            required,
            available,
        )),
    }
}

/// The ways an assessment holds a draft's experts, each at its floor of
/// places (a pass of one launch, groups of one place): every place a load
/// adds beside the floor's is a group's class the load grants only when a
/// group opens, so a draft fits at some plan exactly when it fits at its
/// floor. Each form's structure is charged once
/// ([`crate::assessment::StructuralCharge`], an outline of every graph a
/// load prepares); every slot count, context and verdict is arithmetic over
/// it (`assessment::assess_execution_fit`). `T` is what else a form's
/// outline gives (a drafted plan's target alone).
///
/// Each form is boxed: a form carries a whole execution plan draft, and a
/// load passes its forms by value through deep frames, whose stacks hold
/// every by-value copy (`seismic_threads::STACK_BYTES`).
pub enum FloorForms<T = ()> {
    /// The experts streamed through a bank of every expert at the floor
    /// pass, at the most slots the load's own bound holds, and held whole
    /// as their own allocations at groups of one launch where that bound
    /// holds them so.
    Banked { bank: Box<BankForm<T>>, resident: Option<Box<HeldForm>> },
    /// Experts that cannot stream, held whole as their own allocations.
    Resident(Box<HeldForm<T>>),
}

/// One way of holding a draft's experts and its charge's structure.
pub struct HeldForm<T = ()> {
    pub draft: ExecutionPlanDraft,
    pub structure: crate::assessment::StructuralCharge,
    pub more: T,
}

/// A bank form ([`FloorForms::Banked`]): its draft at its ceiling, whose
/// charge at any slots is its structure's charge of [`Self::at_slots`],
/// beside smaller scratch-window rungs (`window_ladder`) materialized and
/// assessed lazily only when the full-layer scratch window's floor does not
/// fit.
pub struct BankForm<T = ()> {
    pub form: HeldForm<T>,
    /// The bank's experts: a bank of all of them holds them whole.
    pub experts: u64,
    /// The sizes the bank's charge steps through, its floor first and its
    /// ceiling last.
    pub points: Vec<u64>,
    /// Smaller `window_slots` rungs (`window_ladder`), descending down to
    /// `round_records`, each materialized lazily on demand.
    pub(crate) windowed: Vec<WindowedBankForm>,
}

/// Shared inputs for lazily materializing smaller `window_slots` rungs of a
/// [`BankForm`] only when the widest window's floor does not fit.
struct WindowedBankContext {
    bound: HeldBound,
    prior_ceiling: Option<u64>,
    prior_host_cap: Option<u64>,
}

/// Materialized rung of [`WindowedBankForm`].
pub(crate) struct WindowedBankRung {
    pub(crate) draft: ExecutionPlanDraft,
    pub(crate) points: Vec<u64>,
}

/// A smaller `window_slots` rung of [`BankForm`], materialized (`with_window`
/// + `rising`) and its target-family structure certified lazily
/// (`StructuralCharge::reusing_non_target`) only when needed.
pub(crate) struct WindowedBankForm {
    context: std::sync::Arc<WindowedBankContext>,
    window_slots: u64,
    rung: std::sync::OnceLock<Option<WindowedBankRung>>,
    structure: std::sync::OnceLock<crate::assessment::StructuralCharge>,
}

impl WindowedBankForm {
    pub(crate) fn materialize_from(
        &self,
        bank_draft: &ExecutionPlanDraft,
        experts: u64,
        definition: &ModelDefinition,
    ) -> Result<Option<&WindowedBankRung>, PlanError> {
        if let Some(rung) = self.rung.get() {
            return Ok(rung.as_ref());
        }
        let ctx = &*self.context;
        let materialized = match bank_draft.with_window_from_experts(
            definition,
            experts,
            ctx.bound,
            self.window_slots,
            ctx.prior_ceiling,
            ctx.prior_host_cap,
        )? {
            Ok(BankCeiling { whole: win_whole, ceiling: win_ceiling, .. }) => {
                let win_bank = win_whole.bank();
                let win_reserved = |slots| win_bank.resident_charge(slots).map_err(PlanError::ResourcePlanning);
                let win_points = rising(win_bank.floor(), win_ceiling, &win_reserved)?;
                let win_draft = win_whole.into_resized(win_ceiling, win_ceiling, PassLaunches::FLOOR)?;
                Some(WindowedBankRung {
                    draft: win_draft,
                    points: win_points,
                })
            }
            Err(_) => None,
        };
        let _ = self.rung.set(materialized);
        Ok(self.rung.get().expect("just initialized").as_ref())
    }

    pub(crate) fn structure(
        &self,
        bank_draft: &ExecutionPlanDraft,
        experts: u64,
        prepared_definition: &ModelDefinition,
        base: &crate::assessment::StructuralCharge,
    ) -> Result<Option<(&WindowedBankRung, &crate::assessment::StructuralCharge)>, crate::assessment::AssessmentError> {
        let Some(rung) = self.materialize_from(bank_draft, experts, prepared_definition)? else {
            return Ok(None);
        };
        if let Some(structure) = self.structure.get() {
            return Ok(Some((rung, structure)));
        }
        let mut certified = base.reusing_non_target(prepared_definition, &rung.draft)?;
        certified.release_target_cache();
        let _ = self.structure.set(certified);
        Ok(Some((rung, self.structure.get().expect("just initialized"))))
    }
}

impl<T> BankForm<T> {
    /// The form's draft with `slots` slots, a bank of at most that many.
    pub fn at_slots(&self, slots: u64) -> Result<ExecutionPlanDraft, PlanError> {
        self.form.draft.resized(slots, slots, PassLaunches::FLOOR)
    }

    /// The bank at `slots` with its linked host tier as host memory beside
    /// `charge` holds it (`ExecutionPlanDraft::with_host_tier`, sized by
    /// memory alone), or the host-memory capacity shortfall when host RAM
    /// admits not even the landing reserve.
    pub fn with_host_tier(
        &self,
        slots: u64,
        charge: &AssessmentMemoryCharge,
        budget: &super::MemoryBudget,
    ) -> Result<Result<ExecutionPlanDraft, crate::CapacityError>, PlanError> {
        self.at_slots(slots)?.with_host_tier(charge, budget)
    }

    /// Minimum mandatory bank floor (`floor_allocation_bytes`) and paired
    /// banked device overhead (`device_overhead_bytes`) across the primary
    /// bank form and its smaller `window_slots` rungs (`self.windowed`),
    /// minimizing `floor_bytes + banked_overhead` — matching the tightest
    /// rung [`ExecutionPlanDraft::settle_with_ladder`] can step down to at
    /// load time.
    pub fn minimum_floor_and_overhead(
        &self,
        definition: &ModelDefinition,
        context_limit: u64,
        topology: &seismic::DeviceTopology,
        executor: &seismic::Executor,
        pricing: crate::platform::GraphPricing,
    ) -> Option<(u64, u64)> {
        let eval = |draft: &ExecutionPlanDraft,
                    structure: &crate::assessment::StructuralCharge|
         -> Option<(u64, u64)> {
            let bank = draft.load().expert_bank()?;
            let floor = bank.floor_allocation_bytes(topology, executor).ok()?;
            let overhead = structure
                .charge_at_context_with_pricing(definition, context_limit, draft, pricing)
                .ok()
                .and_then(|charge| charge.device_overhead_bytes(topology, executor).ok())?;
            Some((floor, overhead))
        };
        let mut best = eval(&self.form.draft, &self.form.structure)?;
        let mut best_total = best.0.saturating_add(best.1);
        for win in &self.windowed {
            let Ok(Some((rung, structure))) =
                win.structure(&self.form.draft, self.experts, definition, &self.form.structure)
            else {
                continue;
            };
            if let Some(cand) = eval(&rung.draft, structure) {
                let total = cand.0.saturating_add(cand.1);
                if total < best_total {
                    best = cand;
                    best_total = total;
                }
            }
        }
        Some(best)
    }
}

impl<T> FloorForms<T> {
    /// Drop certified target-family layout caches on all forms once
    /// preparation has finished.
    pub fn release_target_cache(&mut self) {
        match self {
            Self::Banked { bank, resident } => {
                bank.form.structure.release_target_cache();
                if let Some(resident) = resident {
                    resident.structure.release_target_cache();
                }
            }
            Self::Resident(resident) => {
                resident.structure.release_target_cache();
            }
        }
    }

    /// The forms without what else their outlines gave.
    pub fn structures(self) -> FloorForms {
        let form = |HeldForm { draft, structure, .. }: HeldForm<T>| HeldForm { draft, structure, more: () };
        match self {
            Self::Banked { bank, resident } => {
                let BankForm { form: held, experts, points, windowed } = *bank;
                FloorForms::Banked {
                    bank: Box::new(BankForm { form: form(held), experts, points, windowed }),
                    resident,
                }
            }
            Self::Resident(resident) => FloorForms::Resident(Box::new(form(*resident))),
        }
    }

    /// The form the plan's structure and demand are read from: its bank,
    /// else its experts whole.
    pub fn primary(&self) -> &HeldForm<T> {
        match self {
            Self::Banked { bank, .. } => &bank.form,
            Self::Resident(resident) => &**resident,
        }
    }

    /// Consume these forms, returning the primary form ([`Self::primary`]).
    pub fn into_primary(self) -> HeldForm<T> {
        match self {
            Self::Banked { bank, .. } => bank.form,
            Self::Resident(resident) => *resident,
        }
    }

    /// The bank form, where the experts stream.
    pub fn bank(&self) -> Option<&BankForm<T>> {
        match self {
            Self::Banked { bank, .. } => Some(&**bank),
            Self::Resident(_) => None,
        }
    }
}

impl FloorForms {
    /// The experts held whole as their own allocations, where the load's
    /// own bound holds them so.
    pub fn resident(&self) -> Option<&HeldForm> {
        match self {
            Self::Banked { resident, .. } => resident.as_deref(),
            Self::Resident(resident) => Some(&**resident),
        }
    }
}

impl ExecutionPlanDraft {
    /// The draft with its recorded graphs priced at `pricing`: the one
    /// term of its charge the machine's graph cost records move
    /// (`AssessmentMemoryBounds::recorded_graph_bytes`, a group's class).
    pub fn with_graph_pricing(mut self, pricing: crate::platform::GraphPricing) -> Self {
        self.device.graph_pricing = pricing;
        self
    }

    /// The draft's [`FloorForms`] under the load's own `limit`, its primary
    /// form's structure charged by `structure` (any secondary resident form
    /// reuses non-target family bounds from the bank form); or why no form
    /// holds its experts, as a load's placement refuses them.
    pub fn floor_forms<T: Sync, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        limit: Option<WeightBound>,
        structure: impl Fn(&Self) -> Result<(crate::assessment::StructuralCharge, T), E>,
    ) -> Result<FloorForms<T>, E> {
        let (forms, _) = self.floor_forms_inner(
            definition,
            limit,
            structure,
            None::<fn(&HeldForm<T>)>,
        )?;
        Ok(forms)
    }

    /// [`Self::floor_forms`], also running `after_primary` against the primary
    /// form as soon as it is ready: for a banked model with a secondary
    /// resident form, `after_primary` overlaps with certifying that resident
    /// form (`reusing_non_target`) on the assessment pool.
    pub fn floor_forms_with_primary<T: Sync, U: Send, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        limit: Option<WeightBound>,
        structure: impl Fn(&Self) -> Result<(crate::assessment::StructuralCharge, T), E>,
        after_primary: impl FnOnce(&HeldForm<T>) -> U + Send,
    ) -> Result<(FloorForms<T>, U), E> {
        let (forms, out) = self.floor_forms_inner(definition, limit, structure, Some(after_primary))?;
        Ok((forms, out.expect("Some(after_primary) always produces Some(U)")))
    }

    fn floor_forms_inner<T: Sync, U: Send, E: From<PlanError>>(
        &self,
        definition: &ModelDefinition,
        limit: Option<WeightBound>,
        structure: impl Fn(&Self) -> Result<(crate::assessment::StructuralCharge, T), E>,
        after_primary: Option<impl FnOnce(&HeldForm<T>) -> U + Send>,
    ) -> Result<(FloorForms<T>, Option<U>), E> {
        let bound = HeldBound::of(limit, super::MemoryBudget::of_stable(&self.device)?.capacity());
        let form = |draft: Self| -> Result<HeldForm<T>, E> {
            let (structure, more) = structure(&draft)?;
            Ok(HeldForm { draft, structure, more })
        };
        let bank = match stage_timer::time_stage(
            |t, ns| t.ff_bank_ceiling_ns += ns,
            || self.bank_ceiling(definition, bound, None),
        )? {
            Ok(BankCeiling { whole, ceiling, .. }) => {
                let bank = whole.bank();
                let reserved = |slots| bank.resident_charge(slots).map_err(PlanError::ResourcePlanning);
                let points = stage_timer::time_stage(
                    |t, ns| t.ff_rising_ns += ns,
                    || rising(bank.floor(), ceiling, &reserved),
                )?;
                let experts = bank.max_slots();
                let ladder = bank.window_ladder();
                let prior_ceiling = self.prior_ceiling_for(bank);
                let prior_host_cap = self.load.bank.as_ref().and_then(|bank| bank.host_cap);
                let (draft, windowed) = if ladder.len() > 1 {
                    let (draft, context) = {
                        let draft = whole.into_resized(ceiling, ceiling, PassLaunches::FLOOR)?;
                        let context = std::sync::Arc::new(WindowedBankContext {
                            bound,
                            prior_ceiling,
                            prior_host_cap,
                        });
                        (draft, context)
                    };
                    let windowed = ladder[1..]
                        .iter()
                        .map(|&window_slots| WindowedBankForm {
                            context: std::sync::Arc::clone(&context),
                            window_slots,
                            rung: std::sync::OnceLock::new(),
                            structure: std::sync::OnceLock::new(),
                        })
                        .collect();
                    (draft, windowed)
                } else {
                    (whole.into_resized(ceiling, ceiling, PassLaunches::FLOOR)?, Vec::new())
                };
                Ok(BankForm { form: form(draft)?, experts, points, windowed })
            }
            Err(NoBank::Bound { bound, needed }) => return Err(PlanError::WeightBound { bound, needed }.into()),
            Err(NoBank::Unstreamed(reason)) => Err(reason),
            Err(no @ NoBank::Short { .. }) => unreachable!("a bank's ceiling asks no room, so it is never {no:?}"),
        };
        let has_resident = stage_timer::time_stage(
            |t, ns| t.ff_whole_chains_ns += ns,
            || self.whole_chains(definition, bound),
        )?
        .is_some();
        match (bank, has_resident) {
            (Ok(bank), true) => {
                let certify_resident = || -> Result<(Self, crate::assessment::StructuralCharge), E> {
                    let resident_draft = self.held_whole_at(definition, 1)?;
                    let resident_structure = bank
                        .form
                        .structure
                        .reusing_non_target(definition, &resident_draft)
                        .map_err(|error| E::from(charge_error(error)))?;
                    Ok((resident_draft, resident_structure))
                };
                let (primary_out, resident_res) = match after_primary {
                    Some(after_primary) => {
                        let bank_form = &bank.form;
                        let device_props = bank_form.draft.device().properties();
                        let (out, res) = crate::assessment::pool::join(
                            move || {
                                let _sizing =
                                    crate::programs::graph::sizing::SizingScope::enter_with_device(
                                        device_props,
                                    );
                                after_primary(bank_form)
                            },
                            certify_resident,
                        );
                        (Some(out), res)
                    }
                    None => (None, certify_resident()),
                };
                let (resident_draft, resident_structure) = resident_res?;
                Ok((
                    FloorForms::Banked {
                        bank: Box::new(bank),
                        resident: Some(Box::new(HeldForm {
                            draft: resident_draft,
                            structure: resident_structure,
                            more: (),
                        })),
                    },
                    primary_out,
                ))
            }
            (Ok(bank), false) => {
                let primary_out = after_primary.map(|f| f(&bank.form));
                Ok((FloorForms::Banked { bank: Box::new(bank), resident: None }, primary_out))
            }
            (Err(_), true) => {
                let resident = form(self.held_whole_at(definition, 1)?)?;
                let primary_out = after_primary.map(|f| f(&resident));
                Ok((FloorForms::Resident(Box::new(resident)), primary_out))
            }
            (Err(reason), false) => Err(PlanError::Unstreamed(reason).into()),
        }
    }
}

/// Resolve a bank's `(ceiling, ceiling_bytes, ceiling_paths)` over `[floor, top]`
/// under `bound`, evaluating an admissible whole endpoint (`whole_at_top`) with
/// its own paths before rejecting the staged floor or searching the partial
/// interval. Because `shared_decode_stage_bytes_at` drops to zero at `whole`
/// while `resident_charge` is block-rounded, `whole` can cost less than partial
/// candidates (including `floor` on a final block plateau).
fn resolve_ceiling<P>(
    floor: u64,
    top: u64,
    whole_at_top: bool,
    bound: HeldBound,
    binary_partial: bool,
    mut price: P,
) -> Result<Result<(u64, CeilingPrice, super::BankPaths), NoBank>, PlanError>
where
    P: FnMut(u64) -> Result<(CeilingPrice, super::BankPaths), PlanError>,
{
    let whole = if whole_at_top {
        let (whole_price, whole_paths) = price(top)?;
        if bound.admits(whole_price) {
            return Ok(Ok((top, whole_price, whole_paths)));
        }
        Some((whole_price, whole_paths))
    } else {
        None
    };
    if floor >= top {
        let (entry_price, paths) = match whole {
            Some(whole) => whole,
            None => price(floor)?,
        };
        if let Some(limit) = bound.limit.filter(|_| !bound.admits_limit(entry_price)) {
            return Ok(Err(NoBank::Bound { bound: limit, needed: bound.needed_for_limit(entry_price) }));
        }
        return Ok(Ok((floor, entry_price, paths)));
    }
    let partial_top = if whole.is_some() { top - 1 } else { top };
    if binary_partial {
        let (floor_price, floor_paths) = price(floor)?;
        if let Some(limit) = bound.limit.filter(|_| !bound.admits_limit(floor_price)) {
            if let Some((whole_price, whole_paths)) = whole {
                if bound.admits_limit(whole_price) {
                    return Ok(Ok((top, whole_price, whole_paths)));
                }
                let needed = bound
                    .needed_for_limit(floor_price)
                    .min(bound.needed_for_limit(whole_price));
                return Ok(Err(NoBank::Bound { bound: limit, needed }));
            }
            return Ok(Err(NoBank::Bound { bound: limit, needed: bound.needed_for_limit(floor_price) }));
        }
        if floor >= partial_top || !bound.admits(floor_price) {
            return Ok(Ok((floor, floor_price, floor_paths)));
        }
        let (mut lo, mut lo_price, mut lo_paths, mut hi) = (floor, floor_price, floor_paths, partial_top + 1);
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let (mid_price, mid_paths) = price(mid)?;
            if bound.admits(mid_price) {
                lo = mid;
                lo_price = mid_price;
                lo_paths = mid_paths;
            } else {
                hi = mid;
            }
        }
        Ok(Ok((lo, lo_price, lo_paths)))
    } else {
        // In `Priced` mode, path reserve can decrease across a resident-charge
        // plateau, so partial cost is not monotone: scan `[floor, partial_top]`
        // to find the highest feasible candidate before rejecting or falling back.
        let mut floor_entry = None;
        let mut best_device = None;
        let mut first_limit = None;
        let mut min_needed = whole.map_or(u64::MAX, |(p, _)| bound.needed_for_limit(p));
        for slots in floor..=partial_top {
            let (entry_price, paths) = price(slots)?;
            if floor_entry.is_none() {
                floor_entry = Some((entry_price, paths));
            }
            min_needed = min_needed.min(bound.needed_for_limit(entry_price));
            if bound.admits(entry_price) {
                best_device = Some((slots, entry_price, paths));
            }
            if bound.limit.is_some() && first_limit.is_none() && bound.admits_limit(entry_price) {
                first_limit = Some((slots, entry_price, paths));
            }
        }
        if let Some(found) = best_device {
            return Ok(Ok(found));
        }
        if let Some(limit) = bound.limit {
            if let Some(found) = first_limit {
                return Ok(Ok(found));
            }
            if let Some((whole_price, whole_paths)) = whole {
                if bound.admits_limit(whole_price) {
                    return Ok(Ok((top, whole_price, whole_paths)));
                }
            }
            return Ok(Err(NoBank::Bound { bound: limit, needed: min_needed }));
        }
        let (floor_price, floor_paths) = floor_entry.expect("floor <= partial_top");
        Ok(Ok((floor, floor_price, floor_paths)))
    }
}

/// The path `bank` carries, priced on `prices` at `slots` held of each
/// layer (`BankPrices::paths`): its least move's stored bytes along the
/// stored read line.
fn bank_paths(prices: &perchcore_cost_model::BankPrices, bank: &super::ExpertBankPlan, slots: u64) -> Result<super::BankPaths, PlanError> {
    let bytes = bank.least_move_bytes().map_err(PlanError::ResourcePlanning)?;
    let held = bank.held_slots(slots, 0);
    let saturation_bytes = seismic_io::disk::FULL_DEPTH * seismic_io::disk::FULL_READ;
    let records = prices
        .paths(bytes, &held, saturation_bytes)
        .unwrap_or(perchcore_cost_model::PathRecords::NONE);
    Ok(super::BankPaths::Priced { line: prices.read(), records })
}

/// Host-store bytes attributable to `bank`'s path-dependent allocations
/// (staging buffers, commit tables, and the linked host tier's landing
/// reserve) at `paths`.
fn host_bytes_for_paths(
    bank: &super::ExpertBankPlan,
    topology: &seismic::DeviceTopology,
    executor: &seismic::Executor,
    paths: super::BankPaths,
) -> Result<u64, PlanError> {
    let mut demand = bank
        .paths_layout_demand(paths)
        .map_err(PlanError::ResourcePlanning)?;
    if bank.tiered() {
        let host_floor = bank
            .host_charge_with_paths(0, paths)
            .map_err(PlanError::ResourcePlanning)?;
        demand = demand
            .checked_plus(crate::memory::ClaimDemand::pooled(
                super::BankTier::Host,
                host_floor,
            ))
            .ok_or(PlanError::Arithmetic("bank path host demand overflows"))?;
    }
    Ok(crate::StoreDemands::from_claim_demand(topology, executor, demand)
        .map_err(PlanError::ResourcePlanning)?
        .host_store_bytes()
        .unwrap_or(0))
}

/// Componentwise covering envelope (`max` of `ahead` and `reserve`) over all
/// states in a detected `BankPaths` cycle (`cycle` plus `current`).
fn cycle_envelope(cycle: &[super::BankPaths], current: super::BankPaths) -> super::BankPaths {
    let mut ahead = current.records().ahead;
    let mut reserve = current.records().reserve;
    for path in cycle {
        let records = path.records();
        ahead = ahead.max(records.ahead);
        reserve = reserve.max(records.reserve);
    }
    match current {
        super::BankPaths::Priced { line, .. } => super::BankPaths::Priced {
            line,
            records: perchcore_cost_model::PathRecords { ahead, reserve },
        },
        super::BankPaths::Unpriced => super::BankPaths::Unpriced,
    }
}

fn covers(paths: super::BankPaths, next: super::BankPaths) -> bool {
    let a = paths.records();
    let b = next.records();
    a.ahead >= b.ahead && a.reserve >= b.reserve
}

fn with_records(base: super::BankPaths, ahead: u64, reserve: u64) -> super::BankPaths {
    match base {
        super::BankPaths::Priced { line, .. } => super::BankPaths::Priced {
            line,
            records: perchcore_cost_model::PathRecords {
                ahead,
                reserve: reserve.max(ahead),
            },
        },
        super::BankPaths::Unpriced => super::BankPaths::Unpriced,
    }
}

/// Settle `paths` to a fixed point of `step`.
///
/// Runs Picard iteration while `reserve` moves monotonically (settling the
/// common 1–2 step case with no extra probes). On a direction reversal in
/// `reserve` (anti-monotone negative feedback between `reserve` and settled
/// slots), switches to a bracketed binary search over `lo..=hi` that finds
/// either an exact fixed point or the tightest self-covering integer pair
/// (`paths >= step(paths)`) in `O(log(hi - lo))` steps. Any remaining cycle
/// (such as `ahead`-only oscillation at constant `reserve`) falls back to the
/// componentwise covering envelope over the cycle.
pub(crate) fn settle_bank_paths<T, E>(
    initial: super::BankPaths,
    mut step: impl FnMut(super::BankPaths) -> Result<(T, Option<super::BankPaths>), E>,
) -> Result<(super::BankPaths, T, usize), E> {
    let mut paths = initial;
    let mut seen = Vec::new();
    let mut settles = 0usize;
    let mut prev: Option<(super::BankPaths, super::BankPaths)> = None;
    let mut best: Option<(super::BankPaths, T)> = None;

    let bracket = loop {
        let (value, next) = step(paths)?;
        settles += 1;
        let Some(next) = next else {
            return Ok((paths, value, settles));
        };
        if next == paths {
            return Ok((paths, value, settles));
        }

        let r = paths.records().reserve;
        let r_next = next.records().reserve;
        if let Some((prev_p, prev_next)) = prev {
            let prev_r = prev_p.records().reserve;
            let prev_r_next = prev_next.records().reserve;
            // A direction reversal in `reserve` brackets a self-covering
            // transition: `lo` under-covers (`f(lo) > lo`) and `hi` covers
            // `reserve` (`f(hi) <= hi`), with `lo < hi`.
            if prev_r_next < prev_r && r_next > r {
                // DOWN then UP: `prev_p` is `hi`, `paths` is `lo`.
                if !best.as_ref().is_some_and(|(p, _)| *p == prev_p) {
                    best = None;
                }
                let ahead = paths.records().ahead.max(next.records().ahead);
                break (r, prev_r, ahead);
            }
            if prev_r_next > prev_r && r_next < r {
                // UP then DOWN: `prev_p` is `lo`, `paths` is `hi`.
                best = covers(paths, next).then_some((paths, value));
                let ahead = paths.records().ahead.max(next.records().ahead);
                break (prev_r, r, ahead);
            }
        }

        if let Some(cycle_start) = seen.iter().position(|&p| p == next) {
            let envelope = cycle_envelope(&seen[cycle_start..], paths);
            if envelope == paths {
                return Ok((paths, value, settles));
            }
            let (value, _) = step(envelope)?;
            settles += 1;
            return Ok((envelope, value, settles));
        }

        best = covers(paths, next).then_some((paths, value));
        prev = Some((paths, next));
        seen.push(paths);
        paths = next;
    };

    let (mut lo, mut hi, mut ahead) = bracket;
    lo = lo.max(ahead.saturating_sub(1));
    if hi <= ahead {
        hi = ahead;
    }

    while hi.saturating_sub(lo) > 1 {
        let mid = lo + (hi - lo) / 2;
        let probe = with_records(paths, ahead, mid);
        let (value, next) = step(probe)?;
        settles += 1;
        let Some(next) = next else {
            return Ok((probe, value, settles));
        };
        if next == probe {
            return Ok((probe, value, settles));
        }
        let next_rec = next.records();
        if next_rec.ahead > ahead {
            ahead = next_rec.ahead;
            if next_rec.reserve > probe.records().reserve {
                lo = probe.records().reserve;
            }
            lo = lo.max(ahead.saturating_sub(1));
            if hi <= ahead {
                hi = ahead;
                break;
            }
            continue;
        }
        if next_rec.reserve <= probe.records().reserve {
            best = Some((probe, value));
            hi = probe.records().reserve;
        } else {
            lo = probe.records().reserve;
        }
    }

    if let Some((best_paths, best_value)) = best {
        if best_paths.records().reserve <= hi.max(ahead) {
            return Ok((best_paths, best_value, settles));
        }
    }
    let envelope = with_records(paths, ahead, hi.max(ahead));
    let (value, _) = step(envelope)?;
    settles += 1;
    Ok((envelope, value, settles))
}

/// How [`ExecutionPlanDraft::ceiling_of`] prices a bank's path records at
/// each slot count.
#[derive(Clone, Copy)]
enum CeilingPaths<'a> {
    /// Held fixed at the bank's own `paths` (an unpriced plan, or one
    /// iteration of [`ExecutionPlanDraft::with_paths`]).
    Fixed,
    /// Priced at each slot count from the machine's measured bank prices.
    Priced(&'a perchcore_cost_model::BankPrices),
}

/// What every plan of a bank is granted from ([`ExecutionPlanDraft::bank_ceiling`]).
struct BankCeiling {
    /// The draft with its bank of every expert.
    whole: ExecutionPlanDraft,
    /// The most slots its weights' bound holds.
    ceiling: u64,
    /// Its prompt groups' places: the most launches a pass covers.
    places: PassLaunches,
}

/// Reachable bank ceiling and floor charge produced by
/// [`ExecutionPlanDraft::tighten_reachable_ceiling`], boxed so `settle_bank`
/// keeps its stack frame compact.
struct TightenedBankFloor {
    ceiling: u64,
    points: Vec<u64>,
    mandatory: ExecutionPlanDraft,
    structure: crate::assessment::StructuralCharge,
    floor_charge: AssessmentMemoryCharge,
}

/// Fitted `(direct_prefill_once, chunk_div, experts_shared)` candidate for one
/// `pass` width returned by [`ExecutionPlanDraft::fit_bank_pass_candidates`].
struct FittedPassCandidate {
    direct: bool,
    chunk_div: u64,
    experts_shared: bool,
    charge: AssessmentMemoryCharge,
    mandatory_bytes: u64,
    serving_room: u64,
    parks_drafter: bool,
    park_host: u64,
    idle_class: u64,
    chained_window: u64,
    total_idle_host: u64,
    total_host: Option<u64>,
}

/// Best-priced pass candidate selected across the pass ladder in
/// [`ExecutionPlanDraft::settle_bank`].
struct ChosenPassCandidate {
    pass: PassLaunches,
    direct_prefill_once: bool,
    pass_chunk_div: u64,
    pass_experts_shared: bool,
    mandatory_bytes: u64,
    serving_room: u64,
    parks_drafter: bool,
    idle_class: u64,
    idle_host: u64,
    seconds: f64,
}

/// Geometric scratch-window ladder from `widest` (`P = 1`) down to `floor`
/// (`round_records`), halving `ceil(widest / P)` across `P = 2, 4, 8, ...`:
/// shared identically by runtime planning (`bank_ceiling`, `streamed_in`)
/// and assessment (`floor_forms`, `assess_execution_fit`).
fn window_ladder(widest: u64, floor: u64) -> Vec<u64> {
    let floor = floor.min(widest);
    let mut ladder = vec![widest];
    let mut p = 2u64;
    while *ladder.last().expect("ladder begins with widest") > floor {
        let next = widest.div_ceil(p).max(floor);
        if ladder.last() != Some(&next) {
            ladder.push(next);
        }
        p = p.saturating_mul(2);
    }
    ladder
}

impl super::ExpertBankPlan {
    /// The scratch-window ladder (`window_ladder`) from the bank's window
    /// down to its round's records: the rungs a load and its assessment
    /// walk below the bank, its own window first.
    pub fn window_ladder(&self) -> Vec<u64> {
        window_ladder(self.window_slots(), self.round_records())
    }
}

/// The sizes of `from..=to` a holding steps through: the most of each
/// `charge` level, `from`'s first and `to` last. A size whose charge is
/// its predecessor's costs nothing more, so it is held with it.
///
/// `charge` is monotonically non-decreasing on `from..=to`; each distinct
/// charge plateau is jumped in $O(\log(\text{to} - \text{cur}))$ queries.
fn rising(from: u64, to: u64, charge: &impl Fn(u64) -> Result<u64, PlanError>) -> Result<Vec<u64>, PlanError> {
    let mut points = Vec::new();
    let mut cur = from;
    let mut level = charge(cur)?;
    if from >= to {
        points.push(to);
        return Ok(points);
    }
    let top = charge(to)?;
    while level < top {
        let next_charge = charge(cur + 1)?;
        if next_charge > level {
            points.push(cur);
            cur += 1;
            level = next_charge;
            continue;
        }
        // Invariant: `charge(lo) <= level` and `charge(hi) == hi_charge > level`.
        let mut lo = cur + 1;
        let mut hi = to;
        let mut hi_charge = top;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let mid_charge = charge(mid)?;
            if mid_charge <= level {
                lo = mid;
            } else {
                hi = mid;
                hi_charge = mid_charge;
            }
        }
        points.push(lo);
        cur = hi;
        level = hi_charge;
    }
    points.push(to);
    Ok(points)
}

fn weight_bytes(load: &ModelLoadPlan) -> Result<u64, PlanError> {
    load.weight_bytes().map_err(PlanError::ResourcePlanning)
}

fn device_weight_bytes(load: &ModelLoadPlan, split_host: bool) -> Result<u64, PlanError> {
    load.device_weight_bytes(split_host).map_err(PlanError::ResourcePlanning)
}

/// Single-owner check for whether `selected` can stream routed experts of
/// `definition` through an [`ExpertBank`](crate::experts::ExpertBank)
/// (requires a host tier beside device storage and backend bank kernels for
/// every routed form in `definition`). Opens no device.
pub fn device_supports_streamed_experts(
    selected: &SelectedDevice,
    definition: &ModelDefinition,
) -> bool {
    let host = crate::platform::host_tier(&selected.reading.topology, &selected.info);
    bank_substrate(
        selected.info.backend(),
        selected.info.limits().allocations(),
        host,
        selected.info.has_side_queue(),
        selected.info.is_wddm(),
        definition,
    )
    .is_ok()
}

/// What a bank of `definition`'s experts streams on, of a device of
/// `backend` making its allocations as `allocations` and holding its host
/// tier `host`, or why they cannot stream: the
/// backend's entries ([`streams_experts`]) and a host tier, which every
/// miss lands in, so a bank streams only beside one.
pub(crate) fn bank_substrate(
    backend: BackendName,
    allocations: seismic::NativeAllocations,
    host: Option<HostTier>,
    has_side_queue: bool,
    wddm: bool,
    definition: &ModelDefinition,
) -> Result<super::BankSubstrate, PlanError> {
    streams_experts(backend, definition)?;
    let Some(host) = host else {
        return Err(PlanError::Unstreamed(UnstreamedExperts::Untiered {
            backend,
            reason: "its backend places no host storage beside its device's own".to_owned(),
        }));
    };
    Ok(super::BankSubstrate {
        backend,
        allocations,
        host,
        has_side_queue,
        wddm,
        site_workers: 1,
        mapped_bank: matches!(host, HostTier::Unified(_)),
    })
}

/// Refuse a backend without every entry of the bank of each routed form
/// the model has, or, beside a fused layer, without the shared-route decode
/// form its bank-served decode takes.
fn streams_experts(
    backend: BackendName,
    definition: &ModelDefinition,
) -> Result<(), PlanError> {
    use crate::native::{BankRouteForm, ExpertBankKernels};
    use crate::operators::routed::{fused_graph::DecodeForm, is_fused, routed_ffn};
    let refused = || PlanError::Unstreamed(crate::UnstreamedExperts::Backend(backend));
    let (mut has_fused, mut has_general) = (false, false);
    for (_, sublayer) in definition.decoder.sublayers() {
        if let Some(routed) = routed_ffn(&sublayer.op) {
            let plain_input = matches!(
                crate::operators::sublayer_source(&sublayer.input),
                Ok(crate::operators::SublayerSource::Mix(_))
            );
            if is_fused(routed) || plain_input {
                has_fused = true;
            } else {
                has_general = true;
            }
            if has_fused && has_general {
                break;
            }
        }
    }
    for (present, form) in [
        (has_fused, BankRouteForm::Fused),
        (has_general, BankRouteForm::General),
    ] {
        if !present {
            continue;
        }
        let declared = ExpertBankKernels::declared(backend, form)
            .map_err(|error| PlanError::ResourcePlanning(error.to_string()))?;
        let decodes = match form {
            BankRouteForm::Fused => {
                DecodeForm::of(backend).map_err(PlanError::ResourcePlanning)?
                    == DecodeForm::SharedRoute
            }
            BankRouteForm::General => true,
        };
        if !(declared && decodes) {
            return Err(refused());
        }
    }
    Ok(())
}

pub struct ExecutionPlanner;

impl ExecutionPlanner {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        device: &SelectedDevice,
        manifest: &PackageManifest,
        definition: &ModelDefinition,
        selection: ComponentSelection,
        path: ExecutionPath,
        method: PlannedMethod,
        codec: KvCodec,
        limits: ResourceLimits,
    ) -> Result<ExecutionPlanDraft, PlanError> {
        let BackendPlan {
            backend,
            components,
            load,
            programs,
            capabilities,
            policy,
        } = Self::backend_plan(
            device.info.backend(),
            manifest,
            definition,
            selection,
            path,
            method,
            codec,
            limits,
        )?;
        let load = load.with_prefill_submission(
            crate::programs::graph::PrefillSubmission::for_device(
                device.info.prefers_direct_prefill(),
            ),
        );
        Ok(ExecutionPlanDraft {
            device: Box::new(PlannedDevice {
                selector: device.info.selector(),
                backend,
                name: device.info.name().to_owned(),
                tensor_operations: device.info.forms_tensor_operations(),
                max_allocation_bytes: device.info.limits().max_allocation.bytes(),
                host: device.host_tier,
                executor: device.info.clone(),
                reading: device.reading.clone(),
                graph_pricing: device.graph_cost,
            }),
            components,
            load: Box::new(load),
            programs: Box::new(programs),
            capabilities,
            policy,
            forbid_drafter_parking: false,
        })
    }

    /// The model's plan on `backend`, which is all the planner reads of a
    /// device: [`Self::prepare`] adds the selected device to it.
    #[allow(clippy::too_many_arguments)]
    pub fn backend_plan(
        backend: BackendName,
        manifest: &PackageManifest,
        definition: &ModelDefinition,
        selection: ComponentSelection,
        path: ExecutionPath,
        method: PlannedMethod,
        codec: KvCodec,
        limits: ResourceLimits,
    ) -> Result<BackendPlan, PlanError> {
        if path == ExecutionPath::Native && codec == KvCodec::RotatedK4V4 {
            return Err(PlanError::Unsupported("native rotated K4/V4 KV codec"));
        }
        if selection.head != method.drafts() {
            return Err(PlanError::Topology("method and head selection disagree"));
        }
        match method {
            PlannedMethod::Mtp { .. }
                if definition.head.is_none() || definition.draft.is_some() =>
            {
                return Err(PlanError::Topology(
                    "MTP drafts with the definition's head alone",
                ));
            }
            PlannedMethod::DFlash { .. }
                if definition.draft.is_none() || definition.head.is_some() =>
            {
                return Err(PlanError::Topology(
                    "DFlash drafts with the definition's separate draft alone",
                ));
            }
            _ => {}
        }
        let layout = super::resident_layout(path, backend);
        let load = stage_timer::time_stage(
            |t, ns| t.pr_load_derive_ns += ns,
            || ModelLoadPlan::derive(manifest, definition, selection, layout, method, limits),
        )
        .map_err(PlanError::InvalidDefinition)?;
        // Native entries import the weights, through record ports.
        let load = match path {
            ExecutionPath::Native => stage_timer::time_stage(
                |t, ns| t.pr_record_ports_ns += ns,
                || load.with_record_ports(backend),
            ),
            ExecutionPath::Planned => load,
        };
        // The head in progressive planes, where the backend reads them.
        let load = if path == ExecutionPath::Native
            && crate::programs::graph::readout::reads_progressive_heads(backend)
                .map_err(PlanError::ResourcePlanning)?
        {
            stage_timer::time_stage(
                |t, ns| t.pr_readout_candidates_ns += ns,
                || load.with_readout_candidates(definition),
            )
            .map_err(PlanError::InvalidDefinition)?
        } else {
            load
        };
        let programs = stage_timer::time_stage(
            |t, ns| t.pr_program_plan_ns += ns,
            || load.program_plan(definition, codec),
        )?;
        let target = ArtifactComponent {
            kind: ArtifactComponentKind::Target,
            identity: manifest.target.identity,
        };
        let vision = if selection.vision {
            manifest
                .projector
                .as_ref()
                .map(|projector| ArtifactComponent {
                    kind: ArtifactComponentKind::Projector,
                    identity: projector.identity,
                })
        } else {
            None
        };
        if selection.vision && vision.is_none() {
            return Err(PlanError::Topology(
                "enabled vision has no projector component",
            ));
        }
        // The head block chains on the device, so the draft width is bounded
        // by the sealed head graphs, not by the head's depth.
        let max_draft_proposals = match method {
            PlannedMethod::Plain => None,
            PlannedMethod::Mtp {
                greedy_proposals,
                sampled_proposals,
                ..
            } => {
                if greedy_proposals == 0
                    || sampled_proposals == 0
                    || greedy_proposals.max(sampled_proposals) > MAX_DRAFT_PROPOSALS
                    || method.widest() > greedy_proposals.max(sampled_proposals)
                {
                    return Err(PlanError::Unsupported("MTP proposal width"));
                }
                Some(greedy_proposals.max(sampled_proposals))
            }
            // One block pass drafts every neural proposal, so `proposals` is
            // bounded by the draft's block, while `AdaptiveWidened` may extend
            // linear verification up to `MAX_DRAFT_PROPOSALS` (`VERIFY_ROWS - 1`)
            // for zero-cost PLD leaf-grafting.
            PlannedMethod::DFlash { proposals, widths } => {
                let most = definition.draft.as_ref().map_or(0, super::draft_proposals);
                let max_verify = match widths {
                    crate::DraftWidths::AdaptiveWidened { max_verify } => max_verify,
                    _ => proposals,
                };
                if proposals == 0
                    || proposals > most
                    || method.widest() > proposals
                    || max_verify < proposals
                    || max_verify > MAX_DRAFT_PROPOSALS
                {
                    return Err(PlanError::Unsupported("DFlash proposal width"));
                }
                Some(max_verify)
            }
        };
        if programs.drafts_with_head() != matches!(method, PlannedMethod::Mtp { .. })
            || programs.draft().is_some() != matches!(method, PlannedMethod::DFlash { .. })
            || programs.vision().is_some() != selection.vision
        {
            return Err(PlanError::Topology(
                "enabled components and program slots disagree",
            ));
        }
        // The drafter's component: the target's embedded head, or the
        // separate draft.
        let head = match method {
            PlannedMethod::Plain => None,
            PlannedMethod::Mtp { .. } => Some(target),
            PlannedMethod::DFlash { .. } => Some(ArtifactComponent {
                kind: ArtifactComponentKind::Draft,
                identity: manifest
                    .draft
                    .as_ref()
                    .ok_or(PlanError::Topology("DFlash has no draft component"))?
                    .identity,
            }),
        };
        Ok(BackendPlan {
            backend,
            components: ComponentPlan {
                target,
                head,
                vision,
            },
            load,
            programs,
            capabilities: CapabilityPlan {
                max_draft_proposals,
                vision: selection.vision,
            },
            policy: ResolvedPolicy {
                path,
                method,
                codec,
                selection,
                limits,
            },
        })
    }
}
