//! Live execution of `ResidualForm::BlockAttention` (Inkling 2) decoders inside
//! `PreparedTargetGraphs` / `BoundTargetGraphs` / `NativeTargetProgram`.
//!
//! All residual sources (`blocks`, `partial`, `prelude`, `bank`) stay in F32
//! to prevent correlated rounding error accumulation across looped core passes.
//! Supports resident weights (BF16/F16/Q8/NVFP4 with `weight_scale`/`weight_bound`/
//! `expert_scale`) and `ExpertBank` (both whole-home and streamed with Lane B's
//! decoupled `physical_stack` vs `visit_layer`).

use crate::native::{AttestedFeedForward, AttestedTarget, RangedKernels};
pub(super) use crate::native::{ProjectRowsKey, ProjectSegmentsKey};
use crate::operators::{
    block_attn_res::BlockAttnResPlan,
    routed::{
        GeneralRoutedShape,
        fused_graph::decodes,
        graph::{
            GeneralRoutedGraphEntries, GeneralRoutedOptions, RoutedSum, RoutedTarget,
            general_pass, general_routed,
            split as general_split,
        },
        split::{PassPorts, RunStage, SplitBuild, SplitPorts, split as split_shape},
        streamed::{
            BankGraph, BankGraphEntries, LayerBank, StepInputs, UnifiedDecodePorts, scratch_fill,
        },
    },
};
use crate::programs::graph::{
    GraphError,
    draft::GraphDraft,
    facts::{Numbers, constant},
};
use crate::programs::native_constants::{ConstantTensors, GraphConstant};
use crate::{ModelLoadPlan, ResidentTarget, ResidentWeight};
use perchcore_family_contracts::{
    AttentionSinks, BlockAttentionStream, CrossPassInput, Decoder, EntryNorm, InputNorm, Operator,
    SublayerIndex, TapPoint, WeightKind, WeightRole, WeightScope,
};
use perchcore_kernels::{
    attention_rel_bias, block_attn_res_mix, block_attn_res_mix_norm, causal_short_conv,
    embedding_rows, feature_copy, head_l2_clip, inkling_head_prep, message_gate_mix,
    message_gate_mix_norm, post_norm_residual, project_rows, project_segments,
    readout_features_rows, rel_bias_project, rms_concat, rms_concat_project, stream_join,
    tap_rows, vision_norm,
};
use seismic::{
    Argument, BoundNativeGraphPlan, Charges, Device, Dim, Element, NativeGraphPlan, NativeKernel,
    NativePort, NativeSpecialization, NativeTimelinePort, Tensor,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Bound weight tensor with optional NVFP4 second-level scale and packing bound.
#[derive(Clone)]
pub(crate) struct BoundWeight {
    pub tensor: Tensor,
    pub scale: Option<Tensor>,
    pub bound: Option<Tensor>,
}

impl std::ops::Deref for BoundWeight {
    type Target = Tensor;
    fn deref(&self) -> &Tensor {
        &self.tensor
    }
}

impl BoundWeight {

    pub(crate) fn from_resident(w: &ResidentWeight) -> Self {
        Self {
            tensor: w.tensor().clone(),
            scale: w.scale().cloned(),
            bound: w.bound().cloned(),
        }
    }

    pub(crate) fn element(&self) -> Element {
        self.tensor.element()
    }

    pub(crate) fn scale_extent(&self) -> u64 {
        self.scale.as_ref().map_or(0, |t| t.extents()[0])
    }

    pub(crate) fn bound_extent(&self) -> u64 {
        self.bound.as_ref().map_or(0, |t| t.extents()[0])
    }
}

/// Per-layer persistent KV history and causal short-conv state arenas.
#[derive(Clone)]
pub(crate) struct BlockAttnResLayerState {
    pub history_key: Tensor,
    pub history_value: Tensor,
    pub key_conv_window: Option<Tensor>,
    pub value_conv_window: Option<Tensor>,
    pub attn_post_conv_window: Option<Tensor>,
    pub ffn_post_conv_window: Option<Tensor>,
    pub slab_rows: u32,
    pub slab_banks: u32,
}

/// A single sealed streamed-routed graph stage (decode, grouped front/pass/back,
/// or scratch fill) built via `operators::routed` so `BlockAttnRes` shares the
/// exact streaming/landing protocol with `NativeTargetGraph`.
#[derive(Clone)]
pub(super) struct PreparedStreamedStage {
    pub(super) plan: NativeGraphPlan,
    pub(super) residual: Option<NativePort>,
    pub(super) output: Option<NativePort>,
    pub(super) weights: Vec<(super::WeightPort, NativePort)>,
    pub(super) banks: Vec<(super::BankPort, NativePort)>,
    pub(super) parks: Vec<(
        super::GraphTimeline,
        NativeTimelinePort<seismic::timeline::Parks>,
    )>,
    pub(super) constants: Vec<GraphConstant>,
    pub(super) step_inputs: Option<StepInputs>,
    pub(super) split: Option<SplitPorts>,
    pub(super) pass_ports: Option<PassPorts>,
    pub(super) unified_decode: Option<UnifiedDecodePorts>,
}

/// Prepared `operators::routed` FFN graphs for one `BlockAttnRes` block
/// (either streamed `ExpertBank`, whole-bank `Home`, or resident `Held`).
#[derive(Clone)]
pub(super) struct PreparedStreamedRoutedBlock {
    pub(super) decode: BTreeMap<u64, PreparedStreamedStage>,
    pub(super) resident: BTreeMap<u64, PreparedStreamedStage>,
    pub(super) grouped: BTreeMap<
        u64,
        (
            PreparedStreamedStage,
            PreparedStreamedStage,
            PreparedStreamedStage,
        ),
    >,
    pub(super) fill: Option<PreparedStreamedStage>,
}

/// Statically bound `operators::routed` FFN plans for one `BlockAttnRes` block.
pub(super) struct BoundStreamedRoutedBlock {
    pub(super) decode: BTreeMap<u64, BoundNativeGraphPlan>,
    pub(super) resident: BTreeMap<u64, BoundNativeGraphPlan>,
    pub(super) grouped: BTreeMap<
        u64,
        (
            BoundNativeGraphPlan,
            BoundNativeGraphPlan,
            BoundNativeGraphPlan,
        ),
    >,
    pub(super) fill: Option<BoundNativeGraphPlan>,
}

/// Active `ExpertBank` step context for one `BlockAttnRes` launch.
pub(crate) struct BlockAttnResBankRun<'a> {
    pub bank: &'a Arc<crate::experts::ExpertBank>,
    pub sequence: u64,
    pub front: u32,
    pub place: usize,
    pub group_reads: Option<usize>,
    pub guesses: Option<&'a Tensor>,
    pub host_guesses: &'a [[i32; 2]],
    pub serving: &'a crate::experts::ChainServing,
}

impl BlockAttnResBankRun<'_> {
    /// Whether block `index`'s streamed layer runs its fused `Home` resident
    /// graph in this chain, matching [`super::bound::BankRun::block_decode_resident`].
    pub(crate) fn block_decode_resident(&self, index: usize) -> bool {
        let Some(layer) = self.bank.plan().block_layer(index) else {
            return false;
        };
        self.serving.decode_resident(layer, self.bank.plan().sets_step(layer))
    }

    /// Whether block `index`'s streamed layer is whole (`POLICY_WHOLE == 1`)
    /// in this chain, so a grouped prompt skips `routed_scratch_request`,
    /// `FlushFront`, `Fill`, and `DmaPass` on it, matching
    /// [`super::bound::BankRun::block_whole`].
    pub(crate) fn block_whole(&self, index: usize) -> bool {
        let Some(layer) = self.bank.plan().block_layer(index) else {
            return false;
        };
        self.serving.layer_whole(layer)
    }
}

/// Prepared kernels for live execution of a `ResidualForm::BlockAttention`
/// decoder on any Seismic device (Metal, CUDA, Vulkan, CPU).
#[derive(Clone)]
pub(crate) struct PreparedBlockAttnRes {
    pub(super) hidden: u64,
    pub(super) activation: Element,
    pub(super) fuse_controller_gates: bool,
    pub(super) prefill_submission: crate::programs::graph::PrefillSubmission,
    pub(super) limits: crate::ResourceLimits,
    pub(crate) plan: BlockAttnResPlan,
    pub(super) schedule: super::block_attn_res_graph::BarSchedule,
    pub(crate) tap_points: Vec<TapPoint>,
    pub(super) mix: NativeKernel<block_attn_res_mix::Entry>,
    pub(super) mix_norm: NativeKernel<block_attn_res_mix_norm::Entry>,
    pub(super) mix_norm_elem: Element,
    pub(super) rms_concat: NativeKernel<rms_concat::Entry>,
    pub(super) rms_concat_project: Option<NativeKernel<rms_concat_project::Entry>>,
    pub(super) message_gate_mix: HashMap<Element, NativeKernel<message_gate_mix::Entry>>,
    pub(super) message_gate_mix_norm:
        HashMap<(Element, Element), NativeKernel<message_gate_mix_norm::Entry>>,
    pub(super) conv_aa: NativeKernel<causal_short_conv::Entry>,
    pub(super) conv_af: NativeKernel<causal_short_conv::Entry>,
    pub(super) conv_ff: NativeKernel<causal_short_conv::Entry>,
    pub(super) head_l2_clip: NativeKernel<head_l2_clip::Entry>,
    pub(super) inkling_head_prep: NativeKernel<inkling_head_prep::Entry>,
    pub(super) attention_rel_bias: NativeKernel<attention_rel_bias::Entry>,
    pub(super) stream_join: NativeKernel<stream_join::Entry>,
    pub(super) entry_norm: Option<NativeKernel<post_norm_residual::Entry>>,
    pub(super) out_norm: NativeKernel<post_norm_residual::Entry>,
    pub(super) embedding: NativeKernel<embedding_rows::Entry>,
    pub(super) norm_rows: NativeKernel<readout_features_rows::Entry>,
    pub(super) f32_copy: NativeKernel<feature_copy::Entry>,
    pub(super) tap_rows: HashMap<Element, NativeKernel<tap_rows::Entry>>,
    pub(super) rel_bias_projects: HashMap<(Element, Element), NativeKernel<rel_bias_project::Entry>>,
    pub(super) v_norms: HashMap<(u64, u64), NativeKernel<vision_norm::Entry>>,
    /// Tuned ranged `project_rows` kernels keyed by `(A, W, Y, G, K, N, WS, WB)`.
    pub(super) projects: HashMap<ProjectRowsKey, RangedKernels<project_rows::Entry>>,
    /// Tuned ranged segmented projections (`gain + forget`, `Q + G + R`, `K + V`).
    pub(super) project_segments:
        HashMap<ProjectSegmentsKey, RangedKernels<project_segments::Entry>>,
    /// Sealed streamed-`ExpertBank` routed FFN graphs, keyed by target block index.
    pub(super) streamed_routed: BTreeMap<usize, PreparedStreamedRoutedBlock>,
    /// Unique `(SplitLayer, SplitForm)` pairs across banked routed blocks, used
    /// by `PreparedTargetGraphs::group_bytes` to reserve prefill crossing and
    /// merged buffer headroom on elastic bank admission.
    pub(super) split_shapes: HashMap<
        crate::operators::routed::split::SplitLayer<u64>,
        crate::operators::routed::split::SplitForm,
    >,
    /// Deduplicated static fused-weight specifications eagerly materialized at
    /// `BoundBlockAttnRes::bind` and budgeted in `binding_constant_allocations`.
    pub(super) fused_weight_specs: Vec<super::block_attn_res_graph::BarFusedWeightSpec>,
    /// Exact pre-allocated shared `workspace_arena` size (bytes) computed by
    /// `bar_workspace_arena_bytes` at `limits.max_launch_rows`.
    pub(super) workspace_arena_bytes: u64,
}

/// Weight-bound `ResidualForm::BlockAttention` executor owned by `BoundTargetGraphs`.
pub(crate) struct BoundBlockAttnRes {
    pub(crate) prepared: Arc<PreparedBlockAttnRes>,
    pub(crate) weights: HashMap<WeightRole, BoundWeight>,
    pub(super) streamed_routed: BTreeMap<usize, BoundStreamedRoutedBlock>,
    _streamed_constants: Vec<Tensor>,
    pub(super) prefill_rows: u64,
    pub(super) prefill_bufs: Vec<super::block_attn_res_graph::BarStepBuffers>,
    /// Pre-allocated 1-place floor streamed grouped-prefill buffers at
    /// `prefill_rows` (committed in `CommittedKind::Arena` so single-place
    /// prefill never lazily OOMs against elastic expert-bank growth).
    pub(super) prefill_floor_grouped: HashMap<
        crate::operators::routed::split::SplitLayer<u64>,
        super::block_attn_res_graph::GroupedStepBuf,
    >,
    pub(super) prefill_floor_merged: HashMap<
        crate::operators::routed::split::SplitLayer<u64>,
        super::block_attn_res_graph::GroupedMergedBuf,
    >,
    /// Single pre-allocated workspace arena shared by every prefill, tail, and
    /// decode `BoundBarFamily` slot via `NativeGraphFamily::new_slot_in` so
    /// `queue_sealed_chain` never lazily allocates device workspaces at
    /// request time.
    pub(super) workspace_arena: seismic::NativeExecutionArena,
    /// Pre-allocated decode row capacity (`prefill_rows.min(VERIFY_ROWS)`) and
    /// 2 reusable decode `BarStepBuffers` shared via zero-copy prefix views
    /// across all decode widths and KV generations.
    pub(super) decode_rows: u64,
    pub(super) decode_bufs: Vec<super::block_attn_res_graph::BarStepBuffers>,
    /// Unique eagerly materialized fused static weight tensors (visited once
    /// each by `constant_tensors()` to match `binding_constant_bytes()`).
    pub(super) fused_proj_tensors: Vec<Tensor>,
    /// Elastic `places - 1` streamed grouped-prefill `Crossing` + `Merged`
    /// buffers at `prefill_rows`, allocated in `hold_group` against the
    /// `GroupClass` `Charges` and released in `take_group`.
    pub(super) prefill_group_split: std::sync::Mutex<
        Option<Arc<super::block_attn_res_graph::BarGroupSplitBuffers>>,
    >,
    pub(super) families: std::sync::Mutex<super::block_attn_res_graph::BarFamilyCache>,
    pub(super) fused_proj_cache: std::sync::Mutex<
        HashMap<Vec<super::block_attn_res_graph::FusedWeightKey>, Tensor>,
    >,
    pub(super) empty_tensor_cache: std::sync::Mutex<HashMap<(Element, Vec<u64>), Tensor>>,
    pub(crate) charges: Charges,
}

/// Shared 1-node `NativeGraphFamily` builder for `BlockAttnRes` target and
/// RNN DSpark draft programs so they satisfy `NativeGraphFamily`'s non-empty
/// family invariant without sealing per-block graphs.
pub(crate) fn minimal_stream_join_family(
    device: &Device,
    hidden: u64,
) -> Result<seismic::NativeGraphFamily, String> {
    let join = prepare_kernel(
        device,
        stream_join::native_entry(),
        &[("H", hidden), ("SN", 1), ("IN", 0)],
    )?;
    let mut graph = device.native_graph();
    let dims = [("M", 1u64), ("H", hidden), ("SN", 1u64), ("IN", 0u64)];
    let residual = graph
        .input_for(&join, "residual", &dims)
        .map_err(|e| e.to_string())?;
    let y = graph
        .input_for(&join, "y", &dims)
        .map_err(|e| e.to_string())?;
    let inject = graph
        .input_for(&join, "inject", &dims)
        .map_err(|e| e.to_string())?;
    let _ = graph
        .enqueue::<stream_join::Entry>(
            &join,
            stream_join::WorkflowArgs {
                residual: residual.tensor().into(),
                y: y.tensor().into(),
                inject: inject.tensor().into(),
            },
        )
        .map_err(|e| e.to_string())?;
    let plan = graph.seal().map_err(|e| e.to_string())?;
    seismic::NativeGraphFamily::with_launches(
        std::slice::from_ref(&plan),
        &[vec![plan.clone()]],
        1,
        &[],
    )
    .map_err(|e| e.to_string())
}

pub(crate) fn prepare_kernel<E: seismic::Entry>(
    device: &Device,
    entry: seismic::BoundEntry<E>,
    statics: &[(&str, u64)],
) -> Result<NativeKernel<E>, String> {
    let implementation = entry
        .offered(device)
        .map_err(|e| format!("offered {}: {e}", E::NAME))?
        .ok_or_else(|| format!("no implementation for {} on device", E::NAME))?;
    let mut spec = NativeSpecialization::new();
    for name in &implementation.statics {
        let value = statics
            .iter()
            .find(|(candidate, _)| *candidate == name.as_str())
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("prepare {}: missing required static `{name}`", E::NAME))?;
        spec = spec.with_static(name.clone(), value);
    }
    let full_spec = implementation
        .default_specialization(&spec)
        .map_err(|e| format!("default_specialization {}: {e}", E::NAME))?;
    entry
        .prepare(device, &full_spec)
        .map_err(|error| format!("prepare {}: {error}", E::NAME))
}

/// Weight metadata used at preparation time (either from `ModelLoadPlan` or
/// directly from uploaded test tensors).
#[derive(Clone, Copy)]
struct WeightMeta {
    element: Element,
    n: u64,
    k: u64,
    scale_extent: u64,
    bound_extent: u64,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_non_streamed_routed_block(
    device: &Device,
    load: &ModelLoadPlan,
    limits: crate::ResourceLimits,
    ffn_scope: WeightScope,
    hidden: u64,
    ffn_eps: f32,
    is_whole: bool,
    shape: &GeneralRoutedShape,
    input_basis: Option<perchcore_family_contracts::RoutedInputBasis>,
    gr_entries: GeneralRoutedGraphEntries<'_, seismic::NativeGraph>,
    row_classes: &[u64],
) -> Result<PreparedStreamedRoutedBlock, GraphError> {
    let (topology, numbers) = {
        let bank: LayerBank<'_, '_, seismic::NativeGraph> =
            if is_whole { LayerBank::Home } else { LayerBank::Held };
        let (top, nums) = general_split(load, ffn_scope, shape, input_basis, None, &bank)?;
        (Numbers::map(top, &mut Argument::from), constant(nums))
    };
    let mut decode_map = BTreeMap::new();
    for &m in row_classes {
        let rows_dim = Dim::from(m);
        let mut graph = device.native_graph();
        let residual = GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?;
        let out_port = GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?;
        let mut weights = Vec::new();
        let mut constants = Vec::new();
        let bank: LayerBank<'_, '_, seismic::NativeGraph> =
            if is_whole { LayerBank::Home } else { LayerBank::Held };
        let (output, step_inputs) = general_routed(
            &mut graph,
            gr_entries,
            bank,
            &topology,
            &numbers,
            load,
            ffn_scope,
            &mut weights,
            &mut constants,
            Some(residual.tensor()),
            RoutedTarget::Full(RoutedSum::Branch),
            &rows_dim,
            Argument::from(ffn_eps),
            GeneralRoutedOptions::default(),
        )?;
        // Non-streamed (`Home`/`Held`) routed layers never call `graph.share`
        // on `output`, so `graph.store` writes directly into `out_port` with
        // zero copy launches.
        graph
            .store(&output, &out_port)
            .map_err(|e| GraphError::from(e.to_string()))?;
        let plan = crate::programs::graph::seal_plan_with_mode(
            graph,
            load.target_prefill_submission(m, limits),
        )
        .map_err(|e| GraphError::from(e.to_string()))?;
        decode_map.insert(
            m,
            PreparedStreamedStage {
                plan,
                residual: Some(residual),
                output: Some(out_port),
                weights,
                banks: Vec::new(),
                parks: Vec::new(),
                constants,
                step_inputs,
                split: None,
                pass_ports: None,
                unified_decode: None,
            },
        );
    }
    Ok(PreparedStreamedRoutedBlock {
        decode: decode_map,
        resident: BTreeMap::new(),
        grouped: BTreeMap::new(),
        fill: None,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_streamed_fill_stage(
    device: &Device,
    load: &ModelLoadPlan,
    ffn_scope: WeightScope,
    bank_entries: BankGraphEntries<'_, seismic::NativeGraph>,
    bank_form: &crate::operators::routed::streamed::BankForm,
    bank_numbers: Option<&crate::operators::routed::streamed::BankNumbers>,
) -> Result<PreparedStreamedStage, GraphError> {
    let mut graph = device.native_graph();
    let mut weights = Vec::new();
    let mut banks = Vec::new();
    let mut parks = Vec::new();
    let mut constants = Vec::new();
    let bank = LayerBank::Streamed(BankGraph {
        entries: bank_entries,
        ports: &mut banks,
        parks: &mut parks,
        unified: None,
    });
    let _ = scratch_fill(
        &mut graph,
        bank,
        bank_form,
        bank_numbers,
        load,
        ffn_scope,
        &mut weights,
        &mut constants,
    )?;
    let plan = graph.seal().map_err(|e| GraphError::from(e.to_string()))?;
    Ok(PreparedStreamedStage {
        plan,
        residual: None,
        output: None,
        weights,
        banks,
        parks,
        constants,
        step_inputs: None,
        split: None,
        pass_ports: None,
        unified_decode: None,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_streamed_decode_stage<'a>(
    device: &Device,
    load: &ModelLoadPlan,
    ffn_scope: WeightScope,
    m: u64,
    hidden: u64,
    ffn_eps: f32,
    gr_entries: GeneralRoutedGraphEntries<'a, seismic::NativeGraph>,
    bank_entries: BankGraphEntries<'a, seismic::NativeGraph>,
    topology: &crate::operators::routed::graph::GeneralRoutedTopology,
    numbers: &crate::operators::routed::graph::GeneralRoutedLayer,
    f32_copy: &NativeKernel<perchcore_kernels::feature_copy::Entry>,
) -> Result<PreparedStreamedStage, GraphError> {
    let rows_dim = Dim::from(m);
    let mut graph = device.native_graph();
    let residual = GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?;
    let mut out_port = GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?;
    let mut weights = Vec::new();
    let mut banks = Vec::new();
    let mut parks = Vec::new();
    let mut constants = Vec::new();
    let mut unified_decode = None;
    let use_unified = decodes(m)
        && load
            .expert_bank()
            .is_some_and(|b| b.decode_dma(device.backend()));
    let bank = LayerBank::Streamed(BankGraph {
        entries: bank_entries,
        ports: &mut banks,
        parks: &mut parks,
        unified: use_unified.then_some(&mut unified_decode),
    });
    let (output, step_inputs) = general_routed(
        &mut graph,
        gr_entries,
        bank,
        topology,
        numbers,
        load,
        ffn_scope,
        &mut weights,
        &mut constants,
        Some(residual.tensor()),
        RoutedTarget::Full(RoutedSum::Branch),
        &rows_dim,
        Argument::from(ffn_eps),
        GeneralRoutedOptions::default(),
    )?;
    // Streamed routed decode calls `graph.share(&summed, &resident)` on
    // `output`, so `graph.store(&output, &out_port)` cannot alias it directly;
    // keep `feature_copy` to copy into `out_port`.
    graph
        .enqueue(
            f32_copy,
            perchcore_kernels::feature_copy::WorkflowArgs {
                input: (&output).into(),
                out: out_port.tensor_mut().into(),
            },
        )
        .map_err(|e| GraphError::from(e.to_string()))?;
    if let Some(unified) = &mut unified_decode {
        unified.completed_gen = Some(graph.timeline(seismic::timeline::Signal));
    }
    let plan = graph.seal().map_err(|e| GraphError::from(e.to_string()))?;
    Ok(PreparedStreamedStage {
        plan,
        residual: Some(residual),
        output: Some(out_port),
        weights,
        banks,
        parks,
        constants,
        step_inputs,
        split: None,
        pass_ports: None,
        unified_decode,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_streamed_grouped_front_stage<'a>(
    device: &Device,
    load: &ModelLoadPlan,
    ffn_scope: WeightScope,
    m: u64,
    hidden: u64,
    ffn_eps: f32,
    submission: crate::programs::graph::SubmissionMode,
    split_form: &crate::operators::routed::split::SplitForm,
    split_layer_dim: &crate::operators::routed::split::SplitLayer<Dim>,
    gr_entries: GeneralRoutedGraphEntries<'a, seismic::NativeGraph>,
    bank_entries: BankGraphEntries<'a, seismic::NativeGraph>,
    topology: &crate::operators::routed::graph::GeneralRoutedTopology,
    numbers: &crate::operators::routed::graph::GeneralRoutedLayer,
) -> Result<PreparedStreamedStage, GraphError> {
    let rows_dim = Dim::from(m);
    let mut graph = device.native_graph();
    let residual = GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?;
    let mut split_build = SplitPorts::of(
        &mut graph,
        RunStage::Front,
        Some((split_form, split_layer_dim)),
        &rows_dim,
        &rows_dim,
    )?
    .ok_or("expected Front SplitBuild")?;
    let mut weights = Vec::new();
    let mut banks = Vec::new();
    let mut parks = Vec::new();
    let mut constants = Vec::new();
    let bank = LayerBank::Streamed(BankGraph {
        entries: bank_entries,
        ports: &mut banks,
        parks: &mut parks,
        unified: None,
    });
    let (_, step_inputs) = general_routed(
        &mut graph,
        gr_entries,
        bank,
        topology,
        numbers,
        load,
        ffn_scope,
        &mut weights,
        &mut constants,
        Some(residual.tensor()),
        RoutedTarget::Full(RoutedSum::Branch),
        &rows_dim,
        Argument::from(ffn_eps),
        GeneralRoutedOptions {
            split: Some(split_build.split()),
            ..Default::default()
        },
    )?;
    let plan = crate::programs::graph::seal_plan_with_mode(graph, submission)
        .map_err(|e| GraphError::from(e.to_string()))?;
    Ok(PreparedStreamedStage {
        plan,
        residual: Some(residual),
        output: None,
        weights,
        banks,
        parks,
        constants,
        step_inputs,
        split: Some(split_build.into_ports()),
        pass_ports: None,
        unified_decode: None,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_streamed_grouped_pass_stage<'a>(
    device: &Device,
    load: &ModelLoadPlan,
    ffn_scope: WeightScope,
    m: u64,
    submission: crate::programs::graph::SubmissionMode,
    split_form: &crate::operators::routed::split::SplitForm,
    split_layer_dim: &crate::operators::routed::split::SplitLayer<Dim>,
    gr_entries: GeneralRoutedGraphEntries<'a, seismic::NativeGraph>,
    bank_entries: BankGraphEntries<'a, seismic::NativeGraph>,
    topology: &crate::operators::routed::graph::GeneralRoutedTopology,
    numbers: &crate::operators::routed::graph::GeneralRoutedLayer,
) -> Result<PreparedStreamedStage, GraphError> {
    let rows_dim = Dim::from(m);
    let mut graph = device.native_graph();
    let (mut pass_ports, blocks_dim) = PassPorts::of(
        &mut graph,
        split_form,
        split_layer_dim,
        &rows_dim,
        &rows_dim,
    )?;
    let mut weights = Vec::new();
    let mut banks = Vec::new();
    let mut parks = Vec::new();
    let mut constants = Vec::new();
    let bank = LayerBank::Streamed(BankGraph {
        entries: bank_entries,
        ports: &mut banks,
        parks: &mut parks,
        unified: None,
    });
    let _ = general_pass(
        &mut graph,
        gr_entries,
        bank,
        topology,
        numbers,
        load,
        ffn_scope,
        &mut weights,
        &mut constants,
        &mut pass_ports,
        &blocks_dim,
        &rows_dim,
    )?;
    let plan = crate::programs::graph::seal_plan_with_mode(graph, submission)
        .map_err(|e| GraphError::from(e.to_string()))?;
    Ok(PreparedStreamedStage {
        plan,
        residual: None,
        output: None,
        weights,
        banks,
        parks,
        constants,
        step_inputs: None,
        split: None,
        pass_ports: Some(pass_ports),
        unified_decode: None,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_streamed_grouped_back_stage<'a>(
    device: &Device,
    load: &ModelLoadPlan,
    ffn_scope: WeightScope,
    m: u64,
    hidden: u64,
    ffn_eps: f32,
    has_shared: bool,
    submission: crate::programs::graph::SubmissionMode,
    split_form: &crate::operators::routed::split::SplitForm,
    split_layer_dim: &crate::operators::routed::split::SplitLayer<Dim>,
    gr_entries: GeneralRoutedGraphEntries<'a, seismic::NativeGraph>,
    bank_entries: BankGraphEntries<'a, seismic::NativeGraph>,
    topology: &crate::operators::routed::graph::GeneralRoutedTopology,
    numbers: &crate::operators::routed::graph::GeneralRoutedLayer,
) -> Result<PreparedStreamedStage, GraphError> {
    let rows_dim = Dim::from(m);
    let mut graph = device.native_graph();
    let residual_port = if has_shared {
        Some(GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?)
    } else {
        None
    };
    let out_port = GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?;
    let mut split_build = SplitPorts::of(
        &mut graph,
        RunStage::Combine,
        Some((split_form, split_layer_dim)),
        &rows_dim,
        &rows_dim,
    )?
    .ok_or("expected Combine SplitBuild")?;
    let residual_tensor = match &residual_port {
        Some(port) => port.tensor().clone(),
        None => match &split_build {
            SplitBuild::Back(bp, _) => bp.crossing.weights.tensor().clone(),
            _ => unreachable!(),
        },
    };
    let mut weights = Vec::new();
    let mut banks = Vec::new();
    let mut parks = Vec::new();
    let mut constants = Vec::new();
    let bank = LayerBank::Streamed(BankGraph {
        entries: bank_entries,
        ports: &mut banks,
        parks: &mut parks,
        unified: None,
    });
    let (output, step_inputs) = general_routed(
        &mut graph,
        gr_entries,
        bank,
        topology,
        numbers,
        load,
        ffn_scope,
        &mut weights,
        &mut constants,
        Some(&residual_tensor),
        RoutedTarget::Full(RoutedSum::Branch),
        &rows_dim,
        Argument::from(ffn_eps),
        GeneralRoutedOptions {
            split: Some(split_build.split()),
            ..Default::default()
        },
    )?;
    GraphDraft::store(&mut graph, &output, &out_port)?;
    let plan = crate::programs::graph::seal_plan_with_mode(graph, submission)
        .map_err(|e| GraphError::from(e.to_string()))?;
    Ok(PreparedStreamedStage {
        plan,
        residual: residual_port,
        output: Some(out_port),
        weights,
        banks,
        parks,
        constants,
        step_inputs,
        split: Some(split_build.into_ports()),
        pass_ports: None,
        unified_decode: None,
    })
}

fn prepare_streamed_routed_blocks(
    device: &Device,
    load: &ModelLoadPlan,
    limits: crate::ResourceLimits,
    decoder: &Decoder,
    handles: &AttestedTarget,
    row_classes: &[u64],
) -> Result<BTreeMap<usize, PreparedStreamedRoutedBlock>, GraphError> {
    let bank_plan = load.expert_bank();
    let hidden = decoder.hidden;
    let f32_copy = prepare_kernel(
        device,
        perchcore_kernels::feature_copy::native_entry_with(
            perchcore_kernels::feature_copy::Elements { A: Element::f32() },
        ),
        &[],
    )
    .map_err(GraphError::from)?;
    let mut blocks = BTreeMap::new();
    for (b_idx, block) in decoder.blocks.iter().enumerate() {
        let Some(ffn_sub) = block.sublayers.get(1) else {
            continue;
        };
        let Operator::RoutedFfn(routed) = &ffn_sub.op else {
            continue;
        };
        let ffn_scope = WeightScope::TargetSublayer(SublayerIndex {
            block: b_idx as u32,
            sublayer: 1,
        });
        let has_bank = bank_plan.is_some_and(|b| b.layer(ffn_scope).is_some());
        let has_homes = bank_plan.is_some_and(|b| b.may_hold_homes() && b.layer(ffn_scope).is_some());
        let gr_kernels = match handles
            .blocks
            .get(b_idx)
            .and_then(|b| b.feed_forward.as_ref())
        {
            Some(AttestedFeedForward::GeneralRouted(k)) => k,
            _ => {
                return Err(format!(
                    "missing GeneralRoutedKernels for routed block {b_idx}"
                )
                .into());
            }
        };
        let ffn_eps = match &ffn_sub.input {
            InputNorm::BlockAttention(ba) => ba.norm.epsilon() as f32,
            InputNorm::Rms(r) => r.epsilon as f32,
            InputNorm::RmsUnweighted(r) => r.epsilon as f32,
            InputNorm::HyperConnectionMix(_) | InputNorm::None => 1e-6,
        };
        let shape = GeneralRoutedShape::of(hidden, routed)
            .map_err(|e| GraphError::from(e.to_string()))?;
        let gr_entries = GeneralRoutedGraphEntries::from(gr_kernels);

        if !has_bank {
            // Resident (`Held`) routed FFN with no expert bank.
            let built = prepare_non_streamed_routed_block(
                device,
                load,
                limits,
                ffn_scope,
                hidden,
                ffn_eps,
                false,
                &shape,
                routed.input_basis,
                gr_entries,
                row_classes,
            )?;
            blocks.insert(b_idx, built);
            continue;
        }

        // Elastic expert banks can start whole (`has_homes`) and shrink below
        // `whole()` at runtime when KV cache grows. Always seal the streamed
        // graphs so runtime shrink works seamlessly, and also seal `Home`
        // fast-path graphs when the bank has home views (`has_homes`).
        let resident_map = if has_homes {
            prepare_non_streamed_routed_block(
                device,
                load,
                limits,
                ffn_scope,
                hidden,
                ffn_eps,
                true,
                &shape,
                routed.input_basis,
                gr_entries,
                row_classes,
            )?
            .decode
        } else {
            BTreeMap::new()
        };

        let bank_kernels = handles
            .blocks
            .get(b_idx)
            .and_then(|b| b.bank.as_ref())
            .ok_or_else(|| {
                GraphError::from(format!(
                    "missing ExpertBankKernels for streamed block {b_idx}"
                ))
            })?;
        let (split_form, split_layer) = split_shape(routed, decoder);
        let split_layer_dim = constant(split_layer);
        let bank_entries = BankGraphEntries::for_backend(bank_kernels, device.backend());

        // Compute topology & numbers once per block.
        let (topology, numbers) = {
            let mut dummy_ports = Vec::new();
            let mut dummy_parks = Vec::new();
            let bank = LayerBank::Streamed(BankGraph {
                entries: bank_entries,
                ports: &mut dummy_ports,
                parks: &mut dummy_parks,
                unified: None,
            });
            let (top, nums) =
                general_split(load, ffn_scope, &shape, routed.input_basis, None, &bank)?;
            (Numbers::map(top, &mut Argument::from), constant(nums))
        };

        // 1. Scratch fill graph (independent of row count).
        let fill = prepare_streamed_fill_stage(
            device,
            load,
            ffn_scope,
            bank_entries,
            &topology.bank,
            numbers.bank.as_ref(),
        )?;

        // 2. Decode (m <= VERIFY_ROWS) and Grouped (m > VERIFY_ROWS) graphs per row class.
        let mut decode_map = BTreeMap::new();
        let mut grouped_map = BTreeMap::new();
        for &m in row_classes {
            if decodes(m) {
                let stage = prepare_streamed_decode_stage(
                    device,
                    load,
                    ffn_scope,
                    m,
                    hidden,
                    ffn_eps,
                    gr_entries,
                    bank_entries,
                    &topology,
                    &numbers,
                    &f32_copy,
                )?;
                decode_map.insert(m, stage);
            } else {
                let submission = load.target_prefill_submission(m, limits);
                let front = prepare_streamed_grouped_front_stage(
                    device,
                    load,
                    ffn_scope,
                    m,
                    hidden,
                    ffn_eps,
                    submission,
                    &split_form,
                    &split_layer_dim,
                    gr_entries,
                    bank_entries,
                    &topology,
                    &numbers,
                )?;
                let pass = prepare_streamed_grouped_pass_stage(
                    device,
                    load,
                    ffn_scope,
                    m,
                    submission,
                    &split_form,
                    &split_layer_dim,
                    gr_entries,
                    bank_entries,
                    &topology,
                    &numbers,
                )?;
                let back = prepare_streamed_grouped_back_stage(
                    device,
                    load,
                    ffn_scope,
                    m,
                    hidden,
                    ffn_eps,
                    routed.shared.is_some(),
                    submission,
                    &split_form,
                    &split_layer_dim,
                    gr_entries,
                    bank_entries,
                    &topology,
                    &numbers,
                )?;
                grouped_map.insert(m, (front, pass, back));
            }
        }
        blocks.insert(
            b_idx,
            PreparedStreamedRoutedBlock {
                decode: decode_map,
                resident: resident_map,
                grouped: grouped_map,
                fill: Some(fill),
            },
        );
    }
    Ok(blocks)
}

impl PreparedBlockAttnRes {
    /// Prepare all kernels required for live `ResidualForm::BlockAttention`
    /// execution from `ModelLoadPlan` and `AttestedTarget`.
    pub(crate) fn prepare_from_load(
        device: &Device,
        load: &ModelLoadPlan,
        limits: crate::ResourceLimits,
        decoder: &Decoder,
        handles: &AttestedTarget,
        row_classes: &[u64],
        tap_points: Vec<TapPoint>,
    ) -> Result<Self, String> {
        Self::prepare_from_load_inner(
            device,
            load,
            limits,
            decoder,
            handles,
            row_classes,
            tap_points,
            false,
        )
    }

    /// Sharded multi-GPU variant that also compiles F32-output `AttentionOutput`
    /// projections for `post_conv` layers (so `AllReduce` sums exact F32 partials).
    pub(crate) fn prepare_from_load_sharded(
        device: &Device,
        load: &ModelLoadPlan,
        limits: crate::ResourceLimits,
        decoder: &Decoder,
        handles: &AttestedTarget,
        row_classes: &[u64],
        tap_points: Vec<TapPoint>,
    ) -> Result<Self, String> {
        Self::prepare_from_load_inner(
            device,
            load,
            limits,
            decoder,
            handles,
            row_classes,
            tap_points,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_from_load_inner(
        device: &Device,
        load: &ModelLoadPlan,
        limits: crate::ResourceLimits,
        decoder: &Decoder,
        handles: &AttestedTarget,
        row_classes: &[u64],
        tap_points: Vec<TapPoint>,
        sharded_f32_attn_out: bool,
    ) -> Result<Self, String> {
        let streamed_routed =
            prepare_streamed_routed_blocks(device, load, limits, decoder, handles, row_classes)
                .map_err(|e| e.to_string())?;
        let meta = |role: WeightRole| -> Result<WeightMeta, String> {
            if let Some(wp) = load.weight_by_role(role) {
                let scale_extent = wp.scale_extent();
                let (n, k) = match wp.shape.as_slice() {
                    [rows, cols] => (*rows, *cols),
                    [_, rows, cols] => (*rows, *cols),
                    [len] => (*len, 1),
                    _ => (0, 0),
                };
                return Ok(WeightMeta {
                    element: wp.resident,
                    n,
                    k,
                    scale_extent,
                    bound_extent: wp.bound,
                });
            }
            // Streamed expert weights live in `ExpertBankPlan` rather than target_weights.
            if let Some(bank) = load.expert_bank() {
                if let Some((_, layer)) = bank.layer(role.scope) {
                    let kind = match role.kind {
                        WeightKind::ExpertGate => Some(crate::planning::RoutedTensor::Gate),
                        WeightKind::ExpertUp => Some(crate::planning::RoutedTensor::Up),
                        WeightKind::ExpertDown => Some(crate::planning::RoutedTensor::Down),
                        _ => None,
                    };
                    if let Some(rt) = kind {
                        if let Some(wp) = layer.resident.get(rt) {
                            let scale_extent = wp.scale_extent();
                            let (n, k) = match wp.shape.as_slice() {
                                [_, rows, cols] => (*rows, *cols),
                                [rows, cols] => (*rows, *cols),
                                _ => (0, 0),
                            };
                            return Ok(WeightMeta {
                                element: wp.resident,
                                n,
                                k,
                                scale_extent,
                                bound_extent: wp.bound,
                            });
                        }
                    }
                }
            }
            Err(format!("missing planned weight {role:?}"))
        };
        let has_attention = decoder.blocks.iter().any(|b| {
            b.sublayers
                .first()
                .is_some_and(|s| matches!(s.op, Operator::Attention(_)))
        });
        let attested_rel_bias = if has_attention {
            Some(
                handles
                    .attention_rel_bias
                    .clone()
                    .ok_or_else(|| "missing attested attention_rel_bias kernel".to_owned())?,
            )
        } else {
            handles.attention_rel_bias.clone()
        };
        let mut prepared = Self::prepare_with(
            device,
            load.prefill_submission(),
            limits,
            decoder,
            &meta,
            streamed_routed,
            tap_points,
            attested_rel_bias,
            Some(&handles.block_attn_res_projects),
            Some(&handles.block_attn_res_segments),
            sharded_f32_attn_out,
        )?;
        prepared.fused_weight_specs = super::block_attn_res_graph::bar_fused_weight_specs(
            load,
            decoder,
            &prepared.schedule,
        );
        Ok(prepared)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_with(
        device: &Device,
        prefill_submission: crate::programs::graph::PrefillSubmission,
        limits: crate::ResourceLimits,
        decoder: &Decoder,
        weight_meta: &dyn Fn(WeightRole) -> Result<WeightMeta, String>,
        streamed_routed: BTreeMap<usize, PreparedStreamedRoutedBlock>,
        tap_points: Vec<TapPoint>,
        attested_rel_bias: Option<NativeKernel<attention_rel_bias::Entry>>,
        attested_projects: Option<&HashMap<ProjectRowsKey, RangedKernels<project_rows::Entry>>>,
        attested_segments: Option<
            &HashMap<ProjectSegmentsKey, RangedKernels<project_segments::Entry>>,
        >,
        sharded_f32_attn_out: bool,
    ) -> Result<Self, String> {
        let plan = BlockAttnResPlan::of(decoder).map_err(|e| e.to_string())?;
        let schedule = super::block_attn_res_graph::BarSchedule::of(decoder, &plan)?;
        let activation = Element::dense(crate::planning::activation_dtype(decoder.activation_dtype));
        let hidden = decoder.hidden;

        let emb_elem = weight_meta(WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::Embedding,
        })?
        .element;
        let out_norm_elem = weight_meta(WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::OutputNorm,
        })?
        .element;
        let out_meta = weight_meta(WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::Output,
        })?;

        let mix = prepare_kernel(device, block_attn_res_mix::native_entry(), &[])?;
        let mix_norm = prepare_kernel(
            device,
            block_attn_res_mix_norm::native_entry_with(block_attn_res_mix_norm::Elements {
                NW: out_norm_elem,
                A: activation,
            }),
            &[],
        )?;
        let rms_concat = prepare_kernel(
            device,
            rms_concat::native_entry_with(rms_concat::Elements { A: activation }),
            &[],
        )?;
        let fuse_controller_gates = device.backend() == seismic::BackendName::Cuda;
        let rms_concat_project = if fuse_controller_gates && activation == Element::bf16() {
            Some(prepare_kernel(
                device,
                rms_concat_project::native_entry_with(rms_concat_project::Elements {
                    A: activation,
                    W: activation,
                }),
                &[],
            )?)
        } else {
            None
        };
        let mut message_gate_mix_map = HashMap::new();
        let mut message_gate_mix_norm_map = HashMap::new();
        let mut ensure_message_gate_mix = |w_elem: Element| -> Result<(), String> {
            let eff_w = if w_elem.logical_group().is_some() {
                activation
            } else {
                w_elem
            };
            if !message_gate_mix_map.contains_key(&eff_w) {
                let k = prepare_kernel(
                    device,
                    message_gate_mix::native_entry_with(message_gate_mix::Elements {
                        A: activation,
                        W: eff_w,
                    }),
                    &[],
                )?;
                message_gate_mix_map.insert(eff_w, k);
            }
            Ok(())
        };
        let mut ensure_message_gate_mix_norm =
            |nw_elem: Element, w_elem: Element| -> Result<(), String> {
                let eff_w = if w_elem.logical_group().is_some() {
                    activation
                } else {
                    w_elem
                };
                if !message_gate_mix_norm_map.contains_key(&(nw_elem, eff_w)) {
                    let k = prepare_kernel(
                        device,
                        message_gate_mix_norm::native_entry_with(message_gate_mix_norm::Elements {
                            NW: nw_elem,
                            A: activation,
                            W: eff_w,
                        }),
                        &[],
                    )?;
                    message_gate_mix_norm_map.insert((nw_elem, eff_w), k);
                }
                Ok(())
            };
        ensure_message_gate_mix(activation)?;
        ensure_message_gate_mix_norm(out_norm_elem, activation)?;
        let conv_aa = prepare_kernel(
            device,
            causal_short_conv::native_entry_with(causal_short_conv::Elements {
                A: activation,
                Y: activation,
            }),
            &[],
        )?;
        let conv_af = prepare_kernel(
            device,
            causal_short_conv::native_entry_with(causal_short_conv::Elements {
                A: activation,
                Y: Element::f32(),
            }),
            &[],
        )?;
        let conv_ff = prepare_kernel(
            device,
            causal_short_conv::native_entry_with(causal_short_conv::Elements {
                A: Element::f32(),
                Y: Element::f32(),
            }),
            &[],
        )?;
        let head_l2_clip = prepare_kernel(
            device,
            head_l2_clip::native_entry_with(head_l2_clip::Elements {
                A: activation,
                Y: activation,
            }),
            &[],
        )?;
        let inkling_head_prep = prepare_kernel(
            device,
            inkling_head_prep::native_entry_with(inkling_head_prep::Elements {
                A: activation,
                Y: activation,
            }),
            &[],
        )?;
        let attention_rel_bias = match attested_rel_bias {
            Some(kernel) => kernel,
            None => prepare_kernel(
                device,
                attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
                    A: activation,
                }),
                &[],
            )?,
        };
        let stream_join = prepare_kernel(
            device,
            stream_join::native_entry(),
            &[("H", hidden), ("SN", 1), ("IN", 0)],
        )?;
        let entry_norm = match &decoder.entry.norm {
            Some(EntryNorm::Rms { .. }) => {
                let nw = weight_meta(WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::EntryNorm,
                })?
                .element;
                Some(prepare_kernel(
                    device,
                    post_norm_residual::native_entry_with(post_norm_residual::Elements { NW: nw }),
                    &[],
                )?)
            }
            _ => None,
        };
        let out_norm = prepare_kernel(
            device,
            post_norm_residual::native_entry_with(post_norm_residual::Elements {
                NW: out_norm_elem,
            }),
            &[],
        )?;
        let embedding = prepare_kernel(
            device,
            embedding_rows::native_entry_with(embedding_rows::Elements {
                EW: emb_elem,
                A: activation,
            }),
            &[("D", hidden)],
        )?;
        let norm_rows = prepare_kernel(
            device,
            readout_features_rows::native_entry_with(readout_features_rows::Elements {
                NW: out_norm_elem,
                A: activation,
            }),
            &[("D", hidden), ("PT", 1), ("NM", hidden)],
        )?;
        let f32_copy = prepare_kernel(
            device,
            feature_copy::native_entry_with(feature_copy::Elements { A: Element::f32() }),
            &[],
        )?;
        let mut tap_rows_map = HashMap::new();
        for tap_elem in [activation, Element::f32()] {
            if !tap_rows_map.contains_key(&tap_elem) {
                if let Ok(k) = prepare_kernel(
                    device,
                    tap_rows::native_entry_with(tap_rows::Elements { A: tap_elem }),
                    &[],
                ) {
                    tap_rows_map.insert(tap_elem, k);
                }
            }
        }
        let mut rel_bias_projects = HashMap::new();

        let mut v_norms = HashMap::new();
        let mut projects: HashMap<ProjectRowsKey, RangedKernels<project_rows::Entry>> =
            HashMap::new();
        let mut project_segments_map: HashMap<
            ProjectSegmentsKey,
            RangedKernels<project_segments::Entry>,
        > = HashMap::new();

        let mut ensure_project_g =
            |a: Element, w: WeightMeta, y: Element, g: u64| -> Result<(), String> {
                let key = ProjectRowsKey {
                    activation: a,
                    weight: w.element,
                    output: y,
                    groups: g,
                    k: w.k,
                    n: w.n,
                    scale_extent: w.scale_extent,
                    bound_extent: w.bound_extent,
                };
                if projects.contains_key(&key) {
                    return Ok(());
                }
                let ranged = match attested_projects {
                    Some(map) => map
                        .get(&key)
                        .cloned()
                        .ok_or_else(|| format!("missing attested project_rows kernel for {key:?}"))?,
                    None => RangedKernels::new(vec![(
                        1..u64::MAX,
                        prepare_kernel(
                            device,
                            project_rows::native_entry_with(project_rows::Elements {
                                A: a,
                                W: w.element,
                                Y: y,
                            }),
                            &[
                                ("G", g),
                                ("K", w.k),
                                ("N", w.n),
                                ("WS", w.scale_extent),
                                ("WB", w.bound_extent),
                            ],
                        )?,
                    )]),
                };
                projects.insert(key, ranged);
                Ok(())
            };
        let mut ensure_project_segments =
            |a: Element, segs: &[WeightMeta], y: Element| -> Result<(), String> {
                if segs.len() < 2 || segs.len() > 4 {
                    return Ok(());
                }
                let k_dim = segs[0].k;
                if !segs.iter().all(|w| w.k == k_dim && w.n > 0) {
                    return Ok(());
                }
                let pad_elem = segs[0].element;
                let mut slot = [(pad_elem, 0u64, 0u64, 0u64); 4];
                for (i, w) in segs.iter().enumerate() {
                    slot[i] = (w.element, w.n, w.scale_extent, w.bound_extent);
                }
                let key = ProjectSegmentsKey {
                    activation: a,
                    output: y,
                    k: k_dim,
                    segments: slot,
                };
                if project_segments_map.contains_key(&key) {
                    return Ok(());
                }
                match attested_segments {
                    Some(map) => {
                        let ranged = map.get(&key).cloned().ok_or_else(|| {
                            format!("missing attested project_segments kernel for {key:?}")
                        })?;
                        project_segments_map.insert(key, ranged);
                    }
                    None => {
                        if let Ok(kernel) = prepare_kernel(
                            device,
                            project_segments::native_entry_with(project_segments::Elements {
                                A: a,
                                W0: slot[0].0,
                                W1: slot[1].0,
                                W2: slot[2].0,
                                W3: slot[3].0,
                                Y: y,
                            }),
                            &[
                                ("K", k_dim),
                                ("N0", slot[0].1),
                                ("N1", slot[1].1),
                                ("N2", slot[2].1),
                                ("N3", slot[3].1),
                                ("WS0", slot[0].2),
                                ("WS1", slot[1].2),
                                ("WS2", slot[2].2),
                                ("WS3", slot[3].2),
                                ("WB0", slot[0].3),
                                ("WB1", slot[1].3),
                                ("WB2", slot[2].3),
                                ("WB3", slot[3].3),
                            ],
                        ) {
                            project_segments_map
                                .insert(key, RangedKernels::new(vec![(1..u64::MAX, kernel)]));
                        }
                    }
                }
                Ok(())
            };
        ensure_project_g(activation, out_meta, Element::f32(), 1)?;

        for (b_idx, block) in decoder.blocks.iter().enumerate() {
            let b_u32 = b_idx as u32;
            for (s_idx, sublayer) in block.sublayers.iter().enumerate() {
                let scope = WeightScope::TargetSublayer(SublayerIndex {
                    block: b_u32,
                    sublayer: s_idx as u32,
                });
                // Cross-pass message controller projections
                if let InputNorm::BlockAttention(input) = &sublayer.input {
                    let streams: &[BlockAttentionStream] = match &input.cross_pass {
                        CrossPassInput::None => &[],
                        CrossPassInput::Single(_) => &[BlockAttentionStream::Shared],
                        CrossPassInput::SplitQkv { .. } => &[
                            BlockAttentionStream::Query,
                            BlockAttentionStream::Key,
                            BlockAttentionStream::Value,
                        ],
                    };
                    let mut split_metas: Vec<(WeightMeta, WeightMeta, WeightMeta)> =
                        Vec::with_capacity(streams.len());
                    for &stream in streams {
                        let down_w = weight_meta(WeightRole {
                            scope,
                            kind: WeightKind::MessageController {
                                stream,
                                part: perchcore_family_contracts::MessageControllerPart::Down,
                            },
                        })?;
                        let gain_w = weight_meta(WeightRole {
                            scope,
                            kind: WeightKind::MessageController {
                                stream,
                                part: perchcore_family_contracts::MessageControllerPart::Gain,
                            },
                        })?;
                        let forget_w = weight_meta(WeightRole {
                            scope,
                            kind: WeightKind::MessageController {
                                stream,
                                part: perchcore_family_contracts::MessageControllerPart::Forget,
                            },
                        })?;
                        ensure_project_g(activation, down_w, activation, 1)?;
                        ensure_project_g(activation, gain_w, Element::f32(), 1)?;
                        ensure_project_g(activation, forget_w, Element::f32(), 1)?;
                        ensure_project_segments(activation, &[gain_w, forget_w], Element::f32())?;
                        let stream_norm_elem = match &input.norm {
                            perchcore_family_contracts::BlockAttentionNorm::Shared(_) => {
                                weight_meta(WeightRole {
                                    scope,
                                    kind: WeightKind::InputNorm,
                                })
                                .map(|w| w.element)
                                .unwrap_or(out_norm_elem)
                            }
                            perchcore_family_contracts::BlockAttentionNorm::SplitQkv { .. } => {
                                weight_meta(WeightRole {
                                    scope,
                                    kind: WeightKind::BlockAttentionInputNorm(stream),
                                })
                                .map(|w| w.element)
                                .unwrap_or(out_norm_elem)
                            }
                        };
                        ensure_message_gate_mix(gain_w.element)?;
                        ensure_message_gate_mix_norm(stream_norm_elem, gain_w.element)?;
                        ensure_message_gate_mix_norm(out_norm_elem, gain_w.element)?;
                        split_metas.push((down_w, gain_w, forget_w));
                    }
                    // Prepare `G = 3` grouped `project_rows` kernels for `SplitQkv` cross-pass
                    // controllers (`W_down` and stacked `[gain; forget]`) when all 3 streams
                    // share unscaled, unbounded, group-compatible (dense or quantized) weights.
                    if split_metas.len() == 3 {
                        let resolved = |w: WeightMeta| {
                            crate::operators::block_attn_res::ResolvedWeightMeta {
                                element: w.element,
                                rank: 2,
                                rows: w.n,
                                cols: w.k,
                                unscaled_unbounded: w.scale_extent == 0 && w.bound_extent == 0,
                            }
                        };
                        let down_metas: Vec<_> =
                            split_metas.iter().map(|(d, _, _)| resolved(*d)).collect();
                        if crate::operators::block_attn_res::dense_unscaled_group_compat(&down_metas) {
                            ensure_project_g(activation, split_metas[0].0, activation, 3)?;
                        }
                        let gf_metas: Vec<_> = split_metas
                            .iter()
                            .flat_map(|(_, g, f)| [resolved(*g), resolved(*f)])
                            .collect();
                        if crate::operators::block_attn_res::dense_unscaled_group_compat(&gf_metas) {
                            let g0 = split_metas[0].1;
                            let gf_meta = WeightMeta { n: g0.n * 2, ..g0 };
                            ensure_project_g(activation, gf_meta, Element::f32(), 3)?;
                        }
                    }
                }
                match &sublayer.op {
                    Operator::Attention(attn) => {
                        let v_key = (attn.kv_heads, attn.width);
                        if !v_norms.contains_key(&v_key) {
                            let vn = prepare_kernel(
                                device,
                                vision_norm::native_entry_with(vision_norm::Elements {
                                    NWE: Element::f32(),
                                    NBE: Element::f32(),
                                    Y: activation,
                                }),
                                &[
                                    ("G", attn.kv_heads),
                                    ("H", attn.width),
                                    ("NW", 0),
                                    ("NB", 0),
                                    ("NO", 0),
                                ],
                            )?;
                            v_norms.insert(v_key, vn);
                        }
                        for kind in [
                            WeightKind::Query,
                            WeightKind::Key,
                            WeightKind::Value,
                            WeightKind::AttentionGate,
                            WeightKind::RelativeQuery,
                        ] {
                            if let Ok(w) = weight_meta(WeightRole { scope, kind }) {
                                ensure_project_g(activation, w, activation, 1)?;
                            }
                        }
                        if let Ok(w) = weight_meta(WeightRole {
                            scope,
                            kind: WeightKind::AttentionOutput,
                        }) {
                            let out_elem = if sublayer.post_conv.is_some() && !sharded_f32_attn_out {
                                activation
                            } else {
                                Element::f32()
                            };
                            ensure_project_g(activation, w, out_elem, 1)?;
                        }
                        // Prepare segmented attention input projections (`Q + Gate + RelQuery`
                        // reused across all passes, plus `Key + Value` on Pass 1) for all M and
                        // weight encodings (including scaled weights and bounds).
                        if let (Ok(wq), Ok(wg), Ok(wr)) = (
                            weight_meta(WeightRole { scope, kind: WeightKind::Query }),
                            weight_meta(WeightRole { scope, kind: WeightKind::AttentionGate }),
                            weight_meta(WeightRole { scope, kind: WeightKind::RelativeQuery }),
                        ) {
                            ensure_project_segments(activation, &[wq, wg, wr], activation)?;
                        }
                        if let (Ok(wk), Ok(wv)) = (
                            weight_meta(WeightRole { scope, kind: WeightKind::Key }),
                            weight_meta(WeightRole { scope, kind: WeightKind::Value }),
                        ) {
                            ensure_project_segments(activation, &[wk, wv], activation)?;
                        }
                        if matches!(attn.sinks, AttentionSinks::Dynamic(_)) {
                            if let Ok(w) = weight_meta(WeightRole {
                                scope,
                                kind: WeightKind::AttentionSinks,
                            }) {
                                ensure_project_g(activation, w, Element::f32(), 1)?;
                            }
                        }
                        for kind in [
                            WeightKind::KeyShortConvDynamic,
                            WeightKind::ValueShortConvDynamic,
                        ] {
                            if let Ok(w) = weight_meta(WeightRole { scope, kind }) {
                                ensure_project_g(activation, w, Element::f32(), 1)?;
                            }
                        }
                        if let Ok(w) = weight_meta(WeightRole {
                            scope,
                            kind: WeightKind::RelativeBiasProjection,
                        }) {
                            let rb_key = (activation, w.element);
                            if !rel_bias_projects.contains_key(&rb_key) {
                                let k = prepare_kernel(
                                    device,
                                    rel_bias_project::native_entry_with(rel_bias_project::Elements {
                                        A: activation,
                                        W: w.element,
                                    }),
                                    &[],
                                )?;
                                rel_bias_projects.insert(rb_key, k);
                            }
                            if attested_projects.is_none() {
                                let _ = ensure_project_g(activation, w, Element::f32(), 1);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        drop(ensure_project_g);

        let mut split_shapes = HashMap::new();
        for (&b_idx, block) in &streamed_routed {
            if block.fill.is_some() {
                if let Some(sub) = decoder.blocks.get(b_idx).and_then(|b| b.sublayers.get(1)) {
                    if let Operator::RoutedFfn(routed) = &sub.op {
                        let (sf, sl) = split_shape(routed, decoder);
                        split_shapes.entry(sl).or_insert(sf);
                    }
                }
            }
        }

        let workspace_arena_bytes = super::block_attn_res_graph::bar_workspace_arena_bytes(
            device.backend(),
            decoder,
            limits.max_launch_rows as u64,
            &|role| {
                weight_meta(role)
                    .ok()
                    .map(|m| (m.element, m.scale_extent == 0 && m.bound_extent == 0))
            },
        )?;

        Ok(Self {
            hidden: decoder.hidden,
            activation,
            fuse_controller_gates,
            prefill_submission,
            limits,
            plan,
            schedule,
            tap_points,
            mix,
            mix_norm,
            mix_norm_elem: out_norm_elem,
            rms_concat,
            rms_concat_project,
            message_gate_mix: message_gate_mix_map,
            message_gate_mix_norm: message_gate_mix_norm_map,
            conv_aa,
            conv_af,
            conv_ff,
            head_l2_clip,
            inkling_head_prep,
            attention_rel_bias,
            stream_join,
            entry_norm,
            out_norm,
            embedding,
            norm_rows,
            f32_copy,
            tap_rows: tap_rows_map,
            rel_bias_projects,
            v_norms,
            projects,
            project_segments: project_segments_map,
            streamed_routed,
            split_shapes,
            fused_weight_specs: Vec::new(),
            workspace_arena_bytes,
        })
    }

    /// Stored target-prefill submission mode for `m` rows under the load's
    /// limits.
    pub(super) fn prefill_submission_for(&self, m: u64) -> crate::programs::graph::SubmissionMode {
        self.prefill_submission
            .mode_for_target_prefill(m, self.limits)
    }

    /// Build a `NativeGraphFamily` covering all sealed entry + streamed-routed
    /// plans (or a minimal 1-node `stream_join` fallback when empty) so
    /// `TargetGraphWorkspaceLease` is sized to activate any entry or routed stage.
    pub(crate) fn minimal_family(
        &self,
        device: &Device,
        hidden: u64,
        entries: &BTreeMap<(u64, super::EntryTokens), super::entry::PreparedTargetEntryGraph>,
    ) -> Result<seismic::NativeGraphFamily, String> {
        if self.streamed_routed.is_empty() && entries.is_empty() {
            return minimal_stream_join_family(device, hidden);
        }
        let mut plans = Vec::new();
        let mut by_m_decode: BTreeMap<u64, Vec<NativeGraphPlan>> = BTreeMap::new();
        let mut by_m_resident_decode: BTreeMap<u64, Vec<NativeGraphPlan>> = BTreeMap::new();
        let mut by_m_prefill: BTreeMap<u64, Vec<NativeGraphPlan>> = BTreeMap::new();
        let mut by_m_resident_prefill: BTreeMap<u64, Vec<NativeGraphPlan>> = BTreeMap::new();
        let mut fill_plans: Vec<NativeGraphPlan> = Vec::new();
        for (&(m, _), entry) in entries {
            plans.push(entry.plan.clone());
            if crate::operators::routed::fused_graph::decodes(m) {
                by_m_decode.entry(m).or_default().push(entry.plan.clone());
                by_m_resident_decode.entry(m).or_default().push(entry.plan.clone());
            } else {
                by_m_prefill.entry(m).or_default().push(entry.plan.clone());
                by_m_resident_prefill.entry(m).or_default().push(entry.plan.clone());
            }
        }
        for block in self.streamed_routed.values() {
            if let Some(fill) = &block.fill {
                plans.push(fill.plan.clone());
                fill_plans.push(fill.plan.clone());
            }
            for (&m, stage) in &block.decode {
                plans.push(stage.plan.clone());
                if crate::operators::routed::fused_graph::decodes(m) {
                    by_m_decode.entry(m).or_default().push(stage.plan.clone());
                } else {
                    by_m_prefill.entry(m).or_default().push(stage.plan.clone());
                }
            }
            for (&m, stage) in &block.resident {
                plans.push(stage.plan.clone());
                if crate::operators::routed::fused_graph::decodes(m) {
                    by_m_resident_decode.entry(m).or_default().push(stage.plan.clone());
                } else {
                    by_m_resident_prefill.entry(m).or_default().push(stage.plan.clone());
                }
            }
            for (&m, (front, pass, back)) in &block.grouped {
                plans.push(front.plan.clone());
                plans.push(pass.plan.clone());
                plans.push(back.plan.clone());
                let entry = by_m_prefill.entry(m).or_default();
                entry.push(front.plan.clone());
                entry.push(pass.plan.clone());
                entry.push(back.plan.clone());
            }
        }
        let mut sequences: Vec<Vec<NativeGraphPlan>> = by_m_decode.into_values().collect();
        sequences.extend(by_m_resident_decode.into_values());
        let decodes_count = sequences.len();
        sequences.extend(by_m_prefill.into_values());
        sequences.extend(by_m_resident_prefill.into_values());
        if !fill_plans.is_empty() {
            sequences.push(fill_plans);
        }
        seismic::NativeGraphFamily::with_launches(&plans, &sequences, decodes_count, &[])
            .map_err(|e| e.to_string())
    }

}

fn bind_streamed_stage(
    stage: &PreparedStreamedStage,
    b_idx: usize,
    resident: &ResidentTarget,
    charges: &Charges,
    constants: &mut ConstantTensors,
) -> Result<BoundNativeGraphPlan, String> {
    let constant_tensors = stage
        .constants
        .iter()
        .map(|c| Ok((c.port(), constants.tensor(c)?)))
        .collect::<Result<Vec<_>, String>>()?;
    let fixed = stage
        .weights
        .iter()
        .map(|(w, port)| Ok((port, resident.bound(w.role, w.part)?)))
        .chain(
            stage
                .banks
                .iter()
                .filter(|(b, _)| !b.part.placed() && !b.part.windowed())
                .map(|(b, port)| Ok((port, resident.bank_part(*b)?))),
        )
        .chain(constant_tensors.iter().map(|(port, t)| Ok((*port, t))))
        .collect::<Result<Vec<_>, String>>()?;
    stage
        .plan
        .bind_static(charges, &fixed)
        .map_err(|e| format!("BlockAttnRes streamed routed binding block {b_idx}: {e}"))
}

impl BoundBlockAttnRes {
    /// Bind `prepared` to the live `ResidentTarget` (zero-copy `Tensor::clone`
    /// handles + optional `ExpertBank` + statically bound streamed routed plans).
    pub(crate) fn bind(
        prepared: Arc<PreparedBlockAttnRes>,
        charges: &Charges,
        resident: &ResidentTarget,
        prefill_rows: u64,
        prefill_places: usize,
    ) -> Result<Self, String> {
        let mut weights = HashMap::new();
        weights.insert(
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Embedding,
            },
            BoundWeight::from_resident(&resident.embedding),
        );
        for (&role, w) in resident.sublayers.iter() {
            weights.insert(role, BoundWeight::from_resident(w));
        }
        if let Some(out_norm) = &resident.output_norm {
            weights.insert(
                WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::OutputNorm,
                },
                BoundWeight::from_resident(out_norm),
            );
        }
        if let crate::ResidentOutput::Packed(out_w) = &resident.output {
            weights.insert(
                WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::Output,
                },
                BoundWeight::from_resident(out_w),
            );
        }
        let mut constants = ConstantTensors::new(charges);
        let mut streamed_routed = BTreeMap::new();
        for (&b_idx, block) in &prepared.streamed_routed {
            let fill = block
                .fill
                .as_ref()
                .map(|f| bind_streamed_stage(f, b_idx, resident, charges, &mut constants))
                .transpose()?;
            let mut decode = BTreeMap::new();
            for (&m, stage) in &block.decode {
                decode.insert(
                    m,
                    bind_streamed_stage(stage, b_idx, resident, charges, &mut constants)?,
                );
            }
            let mut resident_bound = BTreeMap::new();
            for (&m, stage) in &block.resident {
                resident_bound.insert(
                    m,
                    bind_streamed_stage(stage, b_idx, resident, charges, &mut constants)?,
                );
            }
            let mut grouped = BTreeMap::new();
            for (&m, (front, pass, back)) in &block.grouped {
                grouped.insert(
                    m,
                    (
                        bind_streamed_stage(front, b_idx, resident, charges, &mut constants)?,
                        bind_streamed_stage(pass, b_idx, resident, charges, &mut constants)?,
                        bind_streamed_stage(back, b_idx, resident, charges, &mut constants)?,
                    ),
                );
            }
            streamed_routed.insert(
                b_idx,
                BoundStreamedRoutedBlock {
                    decode,
                    resident: resident_bound,
                    grouped,
                    fill,
                },
            );
        }
        let mut prefill_bufs = Vec::with_capacity(prefill_places);
        for _ in 0..prefill_places {
            prefill_bufs.push(super::block_attn_res_graph::BarStepBuffers::allocate(
                charges,
                &prepared.schedule,
                prefill_rows,
                prepared.hidden,
            )?);
        }
        let floor_split = super::block_attn_res_graph::allocate_bar_split_buffers(
            charges,
            &prepared.split_shapes,
            prefill_rows,
            1,
        )
        .map_err(|e| format!("bar floor split buffers(m={prefill_rows}): {e}"))?;
        let prefill_floor_grouped: HashMap<_, _> = floor_split
            .grouped
            .into_iter()
            .filter_map(|(k, mut v)| v.pop().map(|b| (k, b)))
            .collect();
        let prefill_floor_merged: HashMap<_, _> = floor_split
            .merged
            .into_iter()
            .filter_map(|(k, mut v)| v.pop().map(|b| (k, b)))
            .collect();
        let (fused_proj_tensors, fused_proj_cache_map) =
            super::block_attn_res_graph::materialize_fused_weights(
                charges,
                &prepared.fused_weight_specs,
                &weights,
            )?;
        let workspace_arena_bytes = prepared.workspace_arena_bytes;
        let workspace_arena = seismic::NativeExecutionArena::new(charges, workspace_arena_bytes)
            .map_err(|e| format!("bar workspace_arena({workspace_arena_bytes} B): {e}"))?;
        let decode_rows = prefill_rows.min(perchcore_kernels::constants::VERIFY_ROWS);
        let mut decode_bufs = Vec::with_capacity(if decode_rows > 0 { 2 } else { 0 });
        if decode_rows > 0 {
            for _ in 0..2 {
                decode_bufs.push(super::block_attn_res_graph::BarStepBuffers::allocate(
                    charges,
                    &prepared.schedule,
                    decode_rows,
                    prepared.hidden,
                )?);
            }
        }
        Ok(Self {
            prepared,
            weights,
            streamed_routed,
            _streamed_constants: constants.into_tensors(),
            prefill_rows,
            prefill_bufs,
            prefill_floor_grouped,
            prefill_floor_merged,
            workspace_arena,
            decode_rows,
            decode_bufs,
            fused_proj_tensors,
            prefill_group_split: std::sync::Mutex::new(None),
            families: std::sync::Mutex::new(super::block_attn_res_graph::BarFamilyCache::new()),
            fused_proj_cache: std::sync::Mutex::new(fused_proj_cache_map),
            empty_tensor_cache: std::sync::Mutex::new(HashMap::new()),
            charges: charges.share(),
        })
    }

    /// Hold the elastic `places - 1` streamed grouped-prefill `Crossing` +
    /// `Merged` buffers and the extra `places - prefill_bufs.len()` prefill
    /// `BarStepBuffers` at `prefill_rows`, charged to the prompt group's
    /// `GroupClass` `charges`. A failure leaves any previously held buffers
    /// untouched.
    pub(super) fn hold_group(
        &self,
        charges: &Charges,
        places: std::num::NonZeroUsize,
    ) -> Result<(), crate::resources::AllocationError> {
        let extra_step_bufs = if self.prefill_rows > 0 {
            places.get().saturating_sub(self.prefill_bufs.len())
        } else {
            0
        };
        let need_split = places.get() > 1
            && self.prefill_rows > 0
            && !self.prepared.split_shapes.is_empty();
        let next = if need_split || extra_step_bufs > 0 {
            let mut group = if need_split {
                super::block_attn_res_graph::allocate_bar_split_buffers(
                    charges,
                    &self.prepared.split_shapes,
                    self.prefill_rows,
                    places.get() - 1,
                )?
            } else {
                super::block_attn_res_graph::BarGroupSplitBuffers {
                    grouped: HashMap::new(),
                    merged: HashMap::new(),
                    step_bufs: Vec::new(),
                }
            };
            group.step_bufs.reserve(extra_step_bufs);
            for _ in 0..extra_step_bufs {
                group.step_bufs.push(
                    super::block_attn_res_graph::BarStepBuffers::allocate_checked(
                        charges,
                        &self.prepared.schedule,
                        self.prefill_rows,
                        self.prepared.hidden,
                    )?,
                );
            }
            Some(Arc::new(group))
        } else {
            None
        };
        *self
            .prefill_group_split
            .lock()
            .expect("bar prefill_group_split lock") = next;
        Ok(())
    }

    /// Detach the held elastic group split buffers so the caller can drop them
    /// asynchronously on `Releases`.
    pub(super) fn take_group(
        &self,
    ) -> Option<Arc<super::block_attn_res_graph::BarGroupSplitBuffers>> {
        self.prefill_group_split
            .lock()
            .expect("bar prefill_group_split lock")
            .take()
    }

    pub(super) fn constant_tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.prefill_bufs
            .iter()
            .flat_map(|b| b.tensors())
            .chain(self.prefill_floor_grouped.values().flat_map(|c| c.iter()))
            .chain(
                self.prefill_floor_merged
                    .values()
                    .flat_map(|(experts, inverse, table)| [experts, inverse, table]),
            )
            .chain(self.fused_proj_tensors.iter())
            .chain(self.decode_bufs.iter().flat_map(|b| b.tensors()))
    }

    pub(super) fn workspace_arena_bytes(&self) -> u64 {
        self.workspace_arena.bytes()
    }

}
