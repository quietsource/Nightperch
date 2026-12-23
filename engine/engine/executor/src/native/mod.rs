mod attestation;
mod draft;
mod glue;
mod head;
mod import;
mod preparation;
mod qualification;
mod readout;
mod shared_head;
mod specialization;
mod target;
mod tuning;
mod vision;

pub(crate) use attestation::{AttestedImport, AttestedLanding};
pub use attestation::{AttestedPrograms, ReloadableComponents};
pub(crate) use attestation::QualificationPeakModel;
pub(crate) use attestation::{
    AttestedDraft, AttestedDrafter, AttestedFeedForward, AttestedHead, AttestedHeadBlock,
    AttestedMixer, AttestedSharedHead, AttestedState, AttestedTarget, AttestedTargetBlock,
    AttestedVision, OutputScales, output_tails, reads_layer_scale,
};
use draft::DraftKernels;
pub(crate) use draft::{
    AttestedConvolved, AttestedCorrector, AttestedSelector, ConvolvedGateUpKernels,
    ConvolvedKernels, ConvolvedQkvKernels, CorrectorKernels, DraftBlockKernels, MarkovKernels,
    SelectorKernels,
};
use glue::GlueKernels;
use head::HeadKernels;
pub(crate) use head::ShortlistReadoutKernels;
pub(crate) use import::ImportKernels;
use preparation::{NativePreparationCache, PreparedDrafter};
pub(crate) use specialization::entry_statics;
pub(crate) use preparation::kernel_requests;
pub(crate) use qualification::admit_site;
use qualification::QualificationView;
pub use readout::ProjectionKernels;
pub(crate) use shared_head::ClusteredReadoutKernels;
use shared_head::SharedHeadKernels;
use target::TargetKernels;
pub(crate) use target::{
    AttentionHistoryKernels, AttentionKernels, BankCombine, BankExpansionPart, DenseDecodeKernels, BankRouteForm, BankRouteKernels, DevicePlacement,
    BankSite, SiteAdmission, SiteForm,
    DenseExpansionKernel, DenseKernels, ExpertBankKernels, ExpertKernels, ExpertOutputNormKernels,
    GatedPostNormKernels, GeneralRoutedKernels, GeneralRoutedSelectKernel, GeneralRoutedTailKernel,
    NGramKernels,
    NGramOutputKernel, ParallelKernels, PerLayerEntryKernels, PerLayerKernels,
    PostNormKernels, ProgressiveReadoutKernels, ReadoutHeadKernels, ReadoutKernels,
    DeltaProductStepKernels, KimiKernels, RecurrentFormKernels, RecurrentKernels,
    RecurrentStepKernels, RoutedDecodeKernels,
    RoutedKernels,
    CandidateKernels, IndexerKernels, IndexerPreNormKernels, LowRankQueryKernels, PickedKernels, PoolKernel, PooledKernels, ProjectRowsKey, ProjectSegmentsKey, RangedKernels,
    SelectedPrefillKernel, SelectionKernels, SelectionKeyKernels, SelectionKeyPoolKernel,
    MixingKernels, ShortConvKernels, SinkhornKernels, StateSpaceKernels, StaticStreamKernels,
    StreamsEntryKernels, StreamsKernels,
    SublayerOutput, TableConversion,
    TapKernels,
};
pub use tuning::pinned as pinned_tuning;
#[cfg(feature = "tuning-survey")]
pub use tuning::survey as tuning_survey;
pub(crate) use tuning::workload as tuning_workload;
pub use tuning::{
    MIN_SAMPLE_SECONDS, NumericalProfile, PinnedChoice, PointShape, ROTATION_LAYERS, Receipt,
    ResolvedNumericalProfile, SEARCH_SETTINGS, SEARCH_VERSION, STANDARD_TUNING_BUDGET,
    SearchProgress, TRACE_SCHEMA, TUNING_CONTEXTS, TUNING_ROWS, TracedWork, TunedEntry,
    TuningContext, TuningEvent, TuningLimits, TuningObserver, TuningOrigin, TuningRoom, RoomNow,
    TuningSettings, TuningTrace, TuningWeightSource, UnpreparedUnits, UnreportedTuning,
    ZeroTuningWeights, attention_points, row_points,
};
pub(crate) use vision::VisionKernels;

use crate::{
    AttentionBinding, ExecutionPath, FeedForwardProgramSlot, ImportProgramSlot, MixerProgramSlot,
    ProgramPlan, RecurrentBinding, RoutedBinding, SublayerTail, VisionEntry,
};
use perchcore_kernels::{
    attention_append_k8v4, attention_decode, attention_decode_k8v4, attention_output,
    attention_prefill, attention_prefill_k8v4, attention_project, conditioning_overlay, copy_rows,
    dense_expand, dense_output, dense_up, delta_product_chunk, delta_product_project,
    delta_product_project_convolved, delta_product_step, delta_product_step_convolved,
    draft_rows, embedding_rows, feature_copy,
    gated_delta_chunk, gated_delta_project, gated_delta_project_convolved, gated_delta_step,
    gated_delta_step_convolved, import_dense, kimi_delta_chunk, kimi_delta_step, moe_tail,
    per_layer_gate,
    per_layer_inputs,
    post_norm_residual, project_rows, readout_exact_rows, readout_features_rows, readout_head_rows,
    readout_planes_rows, readout_project_rows, readout_refine_rows, readout_selected_rows,
    readout_top_rows, repack_weight, routed_combine, routed_down, routed_expand, routed_experts,
    routed_experts_up, routed_gate_up, routed_group, routed_output, routed_route,
    routed_route_shared, routed_scatter, routed_select, routed_up, sample_rows, shape_rows,
    short_conv_project, short_conv_rows, state_space_chunk, state_space_gate, state_space_step,
    vision_attention, vision_clamp, vision_frame, vision_gated_convolution, vision_linear,
    vision_norm, vision_patch_stem, vision_pool, vision_position, widen_rows,
};
use seismic::{BackendName, DType, Device, Element, NativeKernel, Tensor};
use std::{collections::HashMap, fmt};

/// A failure of the native program catalog, reported with the execution
/// path and the backend of the opened device it was preparing for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogError {
    pub path: ExecutionPath,
    pub backend: BackendName,
    pub failure: CatalogFailure,
}

impl CatalogError {
    pub(crate) fn native(backend: BackendName, failure: CatalogFailure) -> Self {
        Self {
            path: ExecutionPath::Native,
            backend,
            failure,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CatalogFailure {
    Preparation {
        entry: &'static str,
        bindings: String,
        outcome: String,
    },
    Tuning {
        entry: &'static str,
        bindings: String,
        outcome: String,
    },
    Qualification {
        entry: &'static str,
        bindings: String,
        outcome: String,
    },
    /// The model's statics or bound elements for an entry lie outside its
    /// kernel's domain on the backend: no configuration of the implementation
    /// executes them.
    KernelDomain {
        entry: &'static str,
        elements: Vec<(String, String)>,
        statics: Vec<(String, u64)>,
    },
    /// Not a failure of the model or the device: a load asked to report
    /// tuning units without a stored record
    /// ([`UnpreparedUnits::Report`](tuning::UnpreparedUnits)) met this one
    /// and stopped before placing anything.
    Unprepared {
        entry: &'static str,
        bindings: String,
    },
}

impl fmt::Display for CatalogError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let path = self.path;
        let backend = self.backend.as_str();
        match &self.failure {
            CatalogFailure::Preparation {
                entry,
                bindings,
                outcome,
            } => write!(
                formatter,
                "failed to prepare {entry} on {path} ({backend}) with {bindings}: {outcome}"
            ),
            CatalogFailure::Tuning {
                entry,
                bindings,
                outcome,
            } => write!(
                formatter,
                "failed to tune {entry} on {path} ({backend}) with {bindings}: {outcome}"
            ),
            CatalogFailure::Qualification {
                entry,
                bindings,
                outcome,
            } => write!(
                formatter,
                "failed to qualify {entry} on {path} ({backend}) with {bindings}: {outcome}"
            ),
            CatalogFailure::KernelDomain {
                entry,
                elements,
                statics,
            } => {
                write!(formatter, "{entry} has no admissible {backend} configuration")?;
                if !elements.is_empty() {
                    formatter.write_str(" for [")?;
                    for (index, (name, repr)) in elements.iter().enumerate() {
                        if index > 0 {
                            formatter.write_str(", ")?;
                        }
                        write!(formatter, "{name}={repr}")?;
                    }
                    formatter.write_str("]")?;
                }
                let statics = statics
                    .iter()
                    .map(|(name, value)| format!("{name}={value}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(formatter, " at {statics}")
            }
            CatalogFailure::Unprepared { entry, bindings } => write!(
                formatter,
                "{entry} on {path} ({backend}) with {bindings} has no stored tuning record"
            ),
        }
    }
}

impl std::error::Error for CatalogError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QualificationCase {
    Import,
    State,
    TargetEmbedding,
    TargetAttention,
    TargetRecurrent,
    TargetStateSpace,
    TargetShortConv,
    TargetDense,
    TargetRouted,
    TargetGeneralRouted,
    Readout,
    Sampling,
    Head,
    Vision,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QualificationReport {
    cases: Vec<QualificationCase>,
}

impl QualificationReport {
    pub fn cases(&self) -> &[QualificationCase] {
        &self.cases
    }

    pub(super) fn clear(&mut self) {
        self.cases = Vec::new();
    }
}

fn dense_binding_name(source: DType, resident: DType) -> String {
    format!("E={},U={}", source.name(), resident.name())
}

fn element_binding_name(source: Element, resident: Element) -> String {
    format!("E={},U={}", source.name(), resident.name())
}
