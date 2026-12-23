//! Device-free numerical planning.
//!
//! Component, weight, program, capability, and resource authorities are
//! separated below; this module only reexports their stable contracts.

mod assessment;
mod bank;
mod budget;
mod capabilities;
mod components;
mod execution_plan;
mod imports;
pub(crate) use imports::ImportPlan;
mod programs;
mod prices;
pub use prices::{PlanForms, PlanPrices, PlanSteps, StreamedPrefillCosts};
pub(crate) use prices::{prefill_stage_rates_of, prior};
mod prompt_room;
pub(crate) use prompt_room::pass_ladder;
mod resources;
mod weights;

pub use assessment::{
    AssessmentFit, AssessmentFitVerdict, AssessmentGraphResourceBounds, AssessmentHeaderBounds,
    AssessmentMemoryBounds, AssessmentMemoryCharge, AssessmentMemoryTerms, CONVERSATION_CHECKPOINTS,
    VisionGraphRuntimeBounds,
    ComponentDemands, DeviceProcessBytes, HostProcessBytes, SealedGraphHostBytes, StoreDemands, TargetGraphBounds, UndraftedBounds, VisionGraphBounds, bank_growth_device_claim_bytes, device_claim_bytes_for_allocations, measurement_process_bytes,
};
pub(crate) use assessment::{deferred_bank_bytes, deferred_bank_bytes_of_bank, fit_depth};
pub(crate) use resources::{DomainRows, HeadHistoryGeometry};
pub use bank::{
    BankAllocation, BankBinding, BankCounts, BankPaths, BankTable, BankLayout, BankPart, ConveyorCarrier,
    Lender,
    PlacedAllocations, RegionWords,
    ExpertBankPlan, RecordTensor, RecordTensors, RoutedTensor, StagingPool, StoredPart, StoredStack,
    growth_target, BankSubstrate, BankTier, HostTier, LayerSite, Parking, Placer, PoolSlab, PREFILL_STAGE_SLOTS, PrefillStageRates,
};
pub(crate) use bank::{BankSites, banked_weight_artifact, layer_homes, releasing};
pub use capabilities::{
    CapabilityPlan, DraftWidths, MAX_DRAFT_PROPOSALS, PlannedMethod, draft_ladder, draft_proposals,
};
pub use components::{ArtifactComponent, ArtifactComponentKind, ComponentPlan, ComponentSelection};
pub(crate) use execution_plan::settle_bank_paths;
pub use budget::{MemoryBudget, MeshBudget, PlanForm, StoreBudget, WholeFit};
pub use execution_plan::{
    BackendPlan, BankForm, ChargedDraft, ExecutionPlan, ExecutionPlanDraft, ExecutionPlanner, FloorForms, HeldForm, HeldBound, HeldCharge, NoBank, Placed, Unplaced, WeightBound, PlannedDevice,
    ResolvedPolicy, device_supports_streamed_experts, prompt_places_at,
};
pub use programs::{
    BankedFeedForward, ConvolutionBinding, ConvolvedLayerBinding, CorrectorBinding, CorrectorLayerBinding,
    DraftBlockBinding, DraftProgramPlan, DrafterProgramPlan, FeedForwardProgramSlot, HeadProgramPlan,
    ImportProgramSlot, MarkovBinding, MixerProgramSlot, ProgramPlan, SelectorBinding,
    SharedHeadProgramPlan, StateProgramPlan, TapProgramPlan, TargetBlockProgramSlot,
    TargetProgramPlan, VisionProgramPlan,
};
pub use resources::{
    ByPass, CPU_IMAGE_CELLS, EVALUATION_PREFILL_ROWS, FlightDepth, StepAllowances, GraphSlots, MAX_IMAGE_CELLS, NativeGraphCharge, PrefillAllowance, ResourceBytes,
    PassLaunches, ResourceCapacity, ResourceLimits, ResourcePlan, ResourcePlanner, StartupSlots,
    StateCapacityPlan, StateResourcePlan, StateStorePlan, TensorOperations, image_cell_limit,
    max_image_cells, reads_decoded_history,
};
pub(crate) use resources::{class_bytes, graph_demand, serial_upload_regions, state_granule, state_pool_granule};
pub(crate) use weights::{
    AttentionForm, AttentionWidths, GateSpec, KeyValueSpec, RoundingArguments, RoundingWords,
    SeparateGate, ValueSpec, axis,
};
pub use weights::{
    AttentionBinding, AttentionShape, CandidatePool, CandidatesBinding,
    DenseBinding, DenseBranchBinding, DenseScales,
    AbsorbedQueryBinding, AbsorbedQueryShape, DirectoryForm, EmbeddingBinding, FeaturesBinding, GroupedOutputBinding, GroupedOutputShape,
    HeadBinding, Holding, HostPeak, HostTablePlan, IndexerBinding, LowRankQueryBinding,
    ModelLoadPlan, PickedBinding, PooledBinding,
    NGramBinding, NGramGateForm, NGramRowRule, NGramTaps, ParallelBinding, PerLayerBinding, PerLayerEntryBinding,
    ReadoutBinding,
    ReadoutClassChoice, ReadoutHead, RecurrentBinding, RecurrentForm, RoundingArgs, RoutedBinding, ScalableWeight,
    SelectionBinding, SelectionKeysBinding, SelectionShape, StreamedRows, SublayerTail, TableFill, TableFlights, WeightPlacement, WeightPlan, WeightScalePlan, WeightStorageIdentity,
    held_storage, resident_element, resident_elements, resident_layout, scaled_source_element,
    rounding_args, source_element, stored_weights,
};

pub(crate) use weights::{
    activation_dtype, elements, leading_bytes, packing_run, resident_activations, resident_storage,
    stored_row_ranges, value_packets,
};
use weights::{
    planned_element, planned_readout, planned_scalable,
    weight_bytes_by_component,
};

#[cfg(any(test, feature = "fixtures"))]
pub(crate) mod fixtures;
