//! Short-convolution (LFM2, LFM3) block graph: the normed `u = B⊙X | C`
//! projection rows, the gated convolution over the layer's window with its
//! publication, and the output projection plus residual, or for a post-norm
//! sublayer the projection normalized into the residual
//! (`operators::short_conv`). Slots and versions follow the recurrent
//! contract, so the block binds the recurrent control ports; its bank is the
//! window alone.

use crate::operators::gated_delta::graph::{RecurrentControlPorts, bank_ports, slab_banks};
use crate::operators::{Join, RecurrentBank, split_bank};
use crate::programs::graph::facts::Numbers;
use seismic::Argument;
use crate::operators::output::{CheckedTailEntries, PostNorm, PostNormShape, TailEntries, gated_post_norm, post_norm};
use crate::programs::graph::{
    GraphError,
    draft::{ControlSource, GraphDraft},
};
use crate::programs::native_constants::GraphConstant;
use crate::programs::native_target_graph::{
    PlannedWeights, WeightPort, packed_weight, scaled_weight, weight,
};
use crate::{
    ShortConvBinding, ShortConvShape, StateResourcePlan, native::ShortConvKernels,
};
use perchcore_family_contracts::{ShortConv, WeightKind, WeightScope};
use perchcore_kernels::{attention_output, short_conv_project, short_conv_rows};
use seismic::{Dim, Element, NativeGraph, NativePort, WorkflowTensor};

/// A short-convolution block's entries; each projection's by row range.
pub(crate) struct ShortConvGraphEntries<'a, G: GraphDraft + 'a> {
    pub project: G::Ranged<'a, short_conv_project::Entry>,
    pub rows: G::Binding<'a, short_conv_rows::Entry>,
    pub output: TailEntries<'a, G, attention_output::Entry>,
}

impl<'a> From<&'a ShortConvKernels> for ShortConvGraphEntries<'a, NativeGraph> {
    fn from(kernels: &'a ShortConvKernels) -> Self {
        Self {
            project: &kernels.project,
            rows: &kernels.rows,
            output: (&kernels.output).into(),
        }
    }
}

/// Entry element assignments from the program binding.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CheckedShortConvEntries {
    project: [(&'static str, Element); 5],
    rows: [(&'static str, Element); 1],
    output: [(&'static str, Element); 2],
    tail: Option<CheckedTailEntries>,
}

impl CheckedShortConvEntries {
    pub(crate) fn new(binding: ShortConvBinding) -> Self {
        Self {
            project: [
                ("NW", binding.norm),
                ("BW", binding.input_gate),
                ("CW", binding.output_gate),
                ("XW", binding.value),
                ("A", binding.activation),
            ],
            rows: [("A", binding.activation)],
            output: [("OW", binding.output), ("A", binding.activation)],
            tail: CheckedTailEntries::from_tail(binding.tail, binding.output, binding.activation),
        }
    }

    pub(crate) fn entries<G: crate::programs::graph::draft::ElementBoundDraft>(
        &self,
    ) -> ShortConvGraphEntries<'_, G> {
        ShortConvGraphEntries {
            project: G::bind_ranged(&self.project),
            rows: G::bind(&self.rows),
            output: CheckedTailEntries::tail_entries(&self.tail, &self.output[..]),
        }
    }
}

/// What decides a short-convolution block's graph beside its entries: no
/// model number. Its reals `R` (`RecurrentTopology`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ShortConvTopology<R = Argument<f64>> {
    /// The input norm's epsilon.
    pub epsilon: R,
    /// The post-norm tail's reals; none for a residual tail.
    pub post_norm: Option<PostNorm<R>>,
    /// The element of the layer's window.
    pub window: [Element; 1],
    /// How the graph takes its launch's slot tables.
    pub controls: ControlSource,
}

impl<R> Numbers<R> for ShortConvTopology<R> {
    type Of<E> = ShortConvTopology<E>;
    fn map<E>(self, f: &mut impl FnMut(R) -> E) -> ShortConvTopology<E> {
        ShortConvTopology {
            epsilon: f(self.epsilon),
            post_norm: self.post_norm.map(|post_norm| post_norm.map(&mut *f)),
            window: self.window,
            controls: self.controls,
        }
    }
}

/// The numbers of one short-convolution block at one graph class.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ShortConvBlock<D = Dim> {
    pub rows: D,
    pub slots: D,
    pub shape: ShortConvShape<D>,
    /// The layer's window, also its tape.
    pub bank: RecurrentBank<D, 1>,
}

impl<D> Numbers<D> for ShortConvBlock<D> {
    type Of<E> = ShortConvBlock<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> ShortConvBlock<E> {
        ShortConvBlock {
            rows: f(self.rows),
            slots: f(self.slots),
            shape: self.shape.map(f),
            bank: self.bank.map(f),
        }
    }
}

/// The topology and numbers of the short-convolution block of `conv` over a
/// `hidden`-wide residual at a class of `rows` rows and `slots` slots, its
/// window `state`'s component `component_index`, with `post_norm`'s reals
/// where its output joins the residual through a post-norm.
pub(crate) fn split(
    conv: &ShortConv,
    hidden: u64,
    rows: u64,
    slots: u64,
    epsilon: f32,
    post_norm: Option<PostNorm<f64>>,
    state: &StateResourcePlan,
    component_index: usize,
    controls: ControlSource,
) -> Result<(ShortConvTopology<f64>, ShortConvBlock<u64>), GraphError> {
    let (window, bank) = split_bank(state, component_index)?;
    Ok((
        ShortConvTopology {
            epsilon: f64::from(epsilon),
            post_norm,
            window,
            controls,
        },
        ShortConvBlock {
            rows,
            slots,
            shape: ShortConvShape::of(hidden, conv).map_err(|error| error.to_string())?,
            bank,
        },
    ))
}

pub(crate) fn short_conv<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    kernels: ShortConvGraphEntries<'a, G>,
    topology: &ShortConvTopology,
    block: &ShortConvBlock,
    weights: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    ports: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    hidden: &WorkflowTensor,
    join: &Join,
) -> Result<(WorkflowTensor, NativePort, RecurrentControlPorts), GraphError> {
    let shape = &block.shape;
    let mut scaled =
        |graph: &mut G, kind| scaled_weight(graph, weights, scope, kind, ports, constants);
    let input_gate = scaled(graph, WeightKind::ShortConvInputGate)?;
    let output_gate = scaled(graph, WeightKind::ShortConvOutputGate)?;
    let value = scaled(graph, WeightKind::ShortConvValue)?;
    let output = packed_weight(
        graph,
        weights,
        scope,
        WeightKind::RecurrentOutput,
        ports,
        constants,
    )?;
    let mut weight = |graph: &mut G, kind| weight(graph, weights, scope, kind, ports);
    let input_norm = weight(graph, WeightKind::InputNorm)?;
    let convolution = weight(graph, WeightKind::RecurrentConvolution)?;

    let [mut window] = bank_ports(graph, &topology.window, &block.bank)?;
    let [window_extents] = &block.bank.components;
    let tape_rows = window_extents
        .first()
        .and_then(|rows| shape.tape_rows(rows))
        .ok_or("short convolution window is narrower than its taps")?;
    let slab_banks = slab_banks(&block.bank)?;

    let projection = graph
        .enqueue(
            G::pick(kernels.project, &block.rows),
            &[
                shape.project_dimensions(&block.rows).as_slice(),
                &[
                    ("BS", input_gate.scale.extent.clone()),
                    ("CS", output_gate.scale.extent.clone()),
                    ("XS", value.scale.extent.clone()),
                ],
            ]
            .concat(),
            short_conv_project::WorkflowArgs {
                residual: hidden.into(),
                norm: (&input_norm).into(),
                b_weight: (&input_gate.weight).into(),
                c_weight: (&output_gate.weight).into(),
                x_weight: (&value.weight).into(),
                eps: topology.epsilon.f32(),
                b_scale: (&input_gate.scale.tensor).into(),
                c_scale: (&output_gate.scale.tensor).into(),
                x_scale: (&value.scale.tensor).into(),
            },
        )?
        .value;
    let dimensions =
        shape.rows_dimensions(&block.rows, &block.slots, &block.bank.banks, &tape_rows);
    let input = |graph: &mut G, name: &str| {
        graph.control_for(topology.controls, kernels.rows, name, &dimensions)
    };
    let controls = RecurrentControlPorts {
        segments: input(graph, "segments")?,
        stop: input(graph, "stop")?,
        previous_bank: input(graph, "previous_bank")?,
        previous_tape: input(graph, "previous_tape")?,
        following_bank: input(graph, "following_bank")?,
    };
    let gated = graph
        .enqueue(
            kernels.rows,
            &dimensions,
            short_conv_rows::WorkflowArgs {
                projection: (&projection).into(),
                convolution: (&convolution).into(),
                segments: controls.segments.tensor().into(),
                stop: controls.stop.tensor().into(),
                previous_bank: controls.previous_bank.tensor().into(),
                previous_tape: controls.previous_tape.tensor().into(),
                following_bank: controls.following_bank.tensor().into(),
                window: window.tensor_mut().into(),
                slab_banks,
            },
        )?
        .value;
    let mixed = match (kernels.output, &topology.post_norm) {
        (TailEntries::Residual(entry), None) => {
            // One output head of every channel.
            let gated = gated.reshape(&[block.rows.clone(), Dim::from(1u64), shape.channels.clone()]);
            let inject = join.inject(graph, &block.rows, constants)?;
            graph
                .enqueue(
                    G::pick(entry, &block.rows),
                    &[
                        shape.output_dimensions(&block.rows).as_slice(),
                        &[
                            ("OS", output.operands.scale.extent.clone()),
                            ("OB", output.operands.bound.extent.clone()),
                        ],
                    ]
                    .concat(),
                    attention_output::WorkflowArgs {
                        hidden: hidden.into(),
                        inject: (&inject).into(),
                        gated: (&gated).into(),
                        output_weight: (&output.weight).into(),
                        unrounded: join.unrounded_arg(),
                        output_scale: (&output.operands.scale.tensor).into(),
                        output_bound: (&output.operands.bound.tensor).into(),
                    },
                )?
                .value
        }
        (TailEntries::PostNorm(entries), Some(PostNorm::Scaled { epsilon, scale })) => {
            let norm = weight(graph, WeightKind::PostNorm)?;
            let out_rows = GraphConstant::row_identity(graph, &block.rows, Some("M"))?;
            let mixed = post_norm(
                graph,
                entries,
                hidden,
                (&gated).into(),
                &output,
                &norm,
                out_rows.port().tensor(),
                PostNormShape {
                    rows: block.rows.clone(),
                    out: block.rows.clone(),
                    inputs: shape.channels.clone(),
                    outputs: shape.hidden.clone(),
                },
                epsilon.f32(),
                scale.f32(),
            )?;
            constants.push(out_rows);
            mixed
        }
        (TailEntries::GatedPostNorm(entries), Some(PostNorm::Gated { epsilon })) => {
            let norm = weight(graph, WeightKind::PostNorm)?;
            let gate = weight(graph, WeightKind::ResidualScale)?;
            let out_rows = GraphConstant::row_identity(graph, &block.rows, Some("M"))?;
            let mixed = gated_post_norm(
                graph,
                entries,
                hidden,
                (&gated).into(),
                &output,
                &norm,
                &gate,
                out_rows.port().tensor(),
                PostNormShape {
                    rows: block.rows.clone(),
                    out: block.rows.clone(),
                    inputs: shape.channels.clone(),
                    outputs: shape.hidden.clone(),
                },
                epsilon.f32(),
            )?;
            constants.push(out_rows);
            mixed
        }
        _ => return Err("a short convolution's output entries disagree with its post-norm tail".into()),
    };
    Ok((mixed, window, controls))
}
