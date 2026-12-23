//! State-space (Mamba-2) block graph: the normed `z | x | B | C | dt`
//! projection row, the in-place state advance over the layer's bank, the
//! gated group norm and the output projection plus residual
//! (`operators::state_space`). The bank and its per-slot tables follow the
//! recurrent contract, so the block binds the recurrent state and control
//! ports.

use crate::operators::gated_delta::graph::{
    RecurrentControlPorts, RecurrentStatePorts, chunked, slab_banks,
};
use crate::operators::{InputForm, Join, RecurrentBank, split_bank};
use crate::programs::graph::facts::Numbers;
use seismic::Argument;
use crate::programs::graph::{
    GraphError,
    draft::{ControlSource, GraphDraft},
};
use crate::programs::native_constants::GraphConstant;
use crate::programs::native_target_graph::{
    PackingBound, PlannedWeights, WeightPort, scaled_weight, weight,
};
use crate::{StateResourcePlan, StateSpaceBinding, StateSpaceShape, native::StateSpaceKernels};
use perchcore_family_contracts::{StateSpace, WeightKind, WeightRole, WeightScope};
use perchcore_kernels::{
    attention_output, attention_project, state_space_chunk, state_space_gate, state_space_step,
};
use seismic::{Dim, Element, NativeGraph, NativePort, WorkflowTensor};

/// A state-space block's entries; each projection's by row range.
pub(crate) struct StateSpaceGraphEntries<'a, G: GraphDraft + 'a> {
    pub project: G::Ranged<'a, attention_project::Entry>,
    pub step: G::Binding<'a, state_space_step::Entry>,
    pub chunk: G::Binding<'a, state_space_chunk::Entry>,
    pub gate: G::Binding<'a, state_space_gate::Entry>,
    pub output: G::Ranged<'a, attention_output::Entry>,
}

impl<'a> From<&'a StateSpaceKernels> for StateSpaceGraphEntries<'a, NativeGraph> {
    fn from(kernels: &'a StateSpaceKernels) -> Self {
        Self {
            project: &kernels.project,
            step: &kernels.step,
            chunk: &kernels.chunk,
            gate: &kernels.gate,
            output: &kernels.output,
        }
    }
}

/// Entry element assignments from the program binding. The projection's
/// empty segments are views of the projection weight.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CheckedStateSpaceEntries {
    project: [(&'static str, Element); 10],
    activation: [(&'static str, Element); 1],
    output: [(&'static str, Element); 2],
}

impl CheckedStateSpaceEntries {
    pub(crate) fn new(binding: StateSpaceBinding) -> Self {
        Self {
            project: [
                ("NW", binding.norm),
                ("QW", binding.projection),
                ("GW", binding.projection),
                ("KW", binding.projection),
                ("VW", binding.projection),
                ("IQW", binding.projection),
                ("IKW", binding.projection),
                ("A", binding.activation),
                ("Y", binding.activation),
                ("IY", binding.activation),
            ],
            activation: [("A", binding.activation)],
            output: [("OW", binding.output), ("A", binding.activation)],
        }
    }

    pub(crate) fn entries<G: crate::programs::graph::draft::ElementBoundDraft>(
        &self,
    ) -> StateSpaceGraphEntries<'_, G> {
        StateSpaceGraphEntries {
            project: G::bind_ranged(&self.project),
            step: G::bind(&self.activation),
            chunk: G::bind(&self.activation),
            gate: G::bind(&self.activation),
            output: G::bind_ranged(&self.output),
        }
    }
}

/// What decides a state-space block's graph beside its entries: no model
/// number. Its reals `R` (`RecurrentTopology`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StateSpaceTopology<R = Argument<f64>> {
    /// The input norm's epsilon.
    pub epsilon: R,
    /// The output group norm's epsilon.
    pub norm_epsilon: R,
    /// The elements of the layer's window, state and tape components.
    pub bank: [Element; 3],
    /// How the graph takes its launch's slot tables.
    pub controls: ControlSource,
}

impl<R> Numbers<R> for StateSpaceTopology<R> {
    type Of<E> = StateSpaceTopology<E>;
    fn map<E>(self, f: &mut impl FnMut(R) -> E) -> StateSpaceTopology<E> {
        StateSpaceTopology {
            epsilon: f(self.epsilon),
            norm_epsilon: f(self.norm_epsilon),
            bank: self.bank,
            controls: self.controls,
        }
    }
}

/// The numbers of one state-space block at one graph class.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StateSpaceBlock<D = Dim> {
    pub rows: D,
    pub slots: D,
    pub shape: StateSpaceShape<D>,
    pub bank: RecurrentBank<D, 3>,
}

impl<D> Numbers<D> for StateSpaceBlock<D> {
    type Of<E> = StateSpaceBlock<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> StateSpaceBlock<E> {
        StateSpaceBlock {
            rows: f(self.rows),
            slots: f(self.slots),
            shape: self.shape.map(f),
            bank: self.bank.map(f),
        }
    }
}

/// The topology and numbers of the state-space block of `space` over a
/// `hidden`-wide residual at a class of `rows` rows and `slots` slots, its
/// bank `state`'s components from `component_index` on.
pub(crate) fn split(
    space: &StateSpace,
    hidden: u64,
    rows: u64,
    slots: u64,
    epsilon: f32,
    state: &StateResourcePlan,
    component_index: usize,
    controls: ControlSource,
) -> Result<(StateSpaceTopology<f64>, StateSpaceBlock<u64>), GraphError> {
    let (elements, bank) = split_bank(state, component_index)?;
    Ok((
        StateSpaceTopology {
            epsilon: f64::from(epsilon),
            norm_epsilon: space.norm.epsilon,
            bank: elements,
            controls,
        },
        StateSpaceBlock {
            rows,
            slots,
            shape: StateSpaceShape::of(hidden, space).map_err(|error| error.to_string())?,
            bank,
        },
    ))
}

pub(crate) fn state_space<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    kernels: StateSpaceGraphEntries<'a, G>,
    topology: &StateSpaceTopology,
    block: &StateSpaceBlock,
    weights: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    ports: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    hidden: &WorkflowTensor,
    join: &Join,
) -> Result<(WorkflowTensor, RecurrentStatePorts, RecurrentControlPorts), GraphError> {
    let shape = &block.shape;
    let mut bound = |graph: &mut G, kind| {
        PackingBound::planned(graph, weights, WeightRole { scope, kind }, ports, constants)
    };
    let projection_bound = bound(graph, WeightKind::StateSpaceProjection)?;
    let output_bound = bound(graph, WeightKind::RecurrentOutput)?;
    // The projection's other segments are absent, and so are their bounds
    // and scales.
    let absent = PackingBound::absent(graph, constants)?;
    let projection_weight =
        scaled_weight(graph, weights, scope, WeightKind::StateSpaceProjection, ports, constants)?;
    let output_weight =
        scaled_weight(graph, weights, scope, WeightKind::RecurrentOutput, ports, constants)?;
    let mut weight = |graph: &mut G, kind| weight(graph, weights, scope, kind, ports);
    let input_norm = weight(graph, WeightKind::InputNorm)?;
    let convolution = weight(graph, WeightKind::RecurrentConvolution)?;
    let convolution_bias = weight(graph, WeightKind::RecurrentConvolutionBias)?;
    let time_bias = weight(graph, WeightKind::RecurrentTimeBias)?;
    let rate = weight(graph, WeightKind::RecurrentDecay)?;
    let skip = weight(graph, WeightKind::StateSpaceSkip)?;
    let state_norm = weight(graph, WeightKind::StateSpaceNorm)?;

    let (mut bank, tape_rows) = RecurrentStatePorts::of(graph, &topology.bank, &block.bank)?;
    let slab_banks = slab_banks(&block.bank)?;
    // The projection has only its query segment: the others read zero rows
    // of the projection weight.
    let empty = projection_weight.weight.slice_leading(0, 0);
    let none = || Dim::from(0u64);
    let projection = graph
        .enqueue(
            G::pick(kernels.project, &block.rows),
            &[
                shape.project_dimensions(&block.rows).as_slice(),
                &[
                    ("QS", projection_weight.scale.extent.clone()),
                    ("GS", none()),
                    ("KS", none()),
                    ("VS", none()),
                    ("QB", projection_bound.extent.clone()),
                    ("GB", none()),
                    ("KB", none()),
                    ("VB", none()),
                ],
                &InputForm::SINGLE.dimensions(shape.hidden.clone()),
            ]
            .concat(),
            attention_project::WorkflowArgs {
                hidden: hidden.into(),
                input_norm: (&input_norm).into(),
                query_weight: (&projection_weight.weight).into(),
                gate_weight: (&empty).into(),
                key_weight: (&empty).into(),
                value_weight: (&empty).into(),
                indexer_query_weight: (&empty).into(),
                indexer_key_weight: (&empty).into(),
                epsilon: topology.epsilon.f32(),
                project_mode: 0.into(),
                query_scale: (&projection_weight.scale.tensor).into(),
                gate_scale: (&absent.tensor).into(),
                key_scale: (&absent.tensor).into(),
                value_scale: (&absent.tensor).into(),
                query_bound: (&projection_bound.tensor).into(),
                gate_bound: (&absent.tensor).into(),
                key_bound: (&absent.tensor).into(),
                value_bound: (&absent.tensor).into(),
            },
        )?
        .r0;
    let dimensions =
        shape.state_dimensions(&block.rows, &block.slots, &block.bank.banks, &tape_rows);
    // The step and chunk entries share one contract, so their inputs have the
    // same geometry whichever advances this class.
    let input = |graph: &mut G, name: &str| {
        graph.control_for(topology.controls, kernels.step, name, &dimensions)
    };
    let controls = RecurrentControlPorts {
        segments: input(graph, "segments")?,
        stop: input(graph, "stop")?,
        previous_bank: input(graph, "previous_bank")?,
        previous_tape: input(graph, "previous_tape")?,
        following_bank: input(graph, "following_bank")?,
    };
    macro_rules! advance {
        ($module:ident, $entry:expr) => {
            graph
                .enqueue(
                    $entry,
                    &dimensions,
                    $module::WorkflowArgs {
                        projection: (&projection).into(),
                        convolution: (&convolution).into(),
                        convolution_bias: (&convolution_bias).into(),
                        rate: (&rate).into(),
                        time_bias: (&time_bias).into(),
                        skip: (&skip).into(),
                        segments: controls.segments.tensor().into(),
                        stop: controls.stop.tensor().into(),
                        previous_bank: controls.previous_bank.tensor().into(),
                        previous_tape: controls.previous_tape.tensor().into(),
                        following_bank: controls.following_bank.tensor().into(),
                        window: bank.window.tensor_mut().into(),
                        state: bank.delta.tensor_mut().into(),
                        tape: bank.tape.tensor_mut().into(),
                        slab_banks,
                    },
                )?
                .value
        };
    }
    let mixed = if chunked(&block.rows) {
        advance!(state_space_chunk, kernels.chunk)
    } else {
        advance!(state_space_step, kernels.step)
    };
    // The stored `[groups, group width]` norm, flattened by the family, is
    // the gate's `[G, U, P]`.
    let state_norm = state_norm.reshape(&[
        shape.norm_groups(),
        shape.norm_heads.clone(),
        shape.head_width.clone(),
    ]);
    let gated = graph
        .enqueue(
            kernels.gate,
            &shape.gate_dimensions(&block.rows),
            state_space_gate::WorkflowArgs {
                mixed: (&mixed).into(),
                projection: (&projection).into(),
                state_norm: (&state_norm).into(),
                epsilon: topology.norm_epsilon.f32(),
            },
        )?
        .value;
    let inject = join.inject(graph, &block.rows, constants)?;
    let output = graph
        .enqueue(
            G::pick(kernels.output, &block.rows),
            &[
                shape.output_dimensions(&block.rows).as_slice(),
                &[
                    ("OS", output_weight.scale.extent.clone()),
                    ("OB", output_bound.extent.clone()),
                ],
            ]
            .concat(),
            attention_output::WorkflowArgs {
                hidden: hidden.into(),
                inject: (&inject).into(),
                gated: (&gated).into(),
                output_weight: (&output_weight.weight).into(),
                unrounded: join.unrounded_arg(),
                output_scale: (&output_weight.scale.tensor).into(),
                output_bound: (&output_bound.tensor).into(),
            },
        )?
        .value;
    Ok((output, bank, controls))
}
