//! Sublayer output tails (the contract's `OutputForm`). A residual tail is the
//! operator's own output entry, which projects and adds in one. A post-norm
//! tail projects into F32 rows (`project_rows`) and adds them through the
//! row op that normalizes each row first (`post_norm_residual`), since the
//! norm spans a whole output row that a column-tiled epilogue cannot form.

use crate::native::{GatedPostNormKernels, PostNormKernels, RangedKernels, SublayerOutput};
use crate::programs::graph::facts::Numbers;
use crate::programs::graph::{GraphError, draft::GraphDraft};
use crate::programs::native_target_graph::{PackedWeight, WeightOperands};
use crate::SublayerTail;
use perchcore_kernels::{gated_post_norm_residual, post_norm_residual, project_rows};
use seismic::{
    Argument, Dim, Element, EntryContract, NativeGraph, WorkflowTensor, WorkflowTensorRef,
};

/// A sublayer's output entries, with `E` the operator's own output entry;
/// each projection's by row range.
pub(crate) enum TailEntries<'a, G: GraphDraft + 'a, E: EntryContract + 'a> {
    Residual(G::Ranged<'a, E>),
    PostNorm(PostNormEntries<'a, G>),
    GatedPostNorm(GatedPostNormEntries<'a, G>),
}

impl<'a, G: GraphDraft + 'a, E: EntryContract + 'a> Copy for TailEntries<'a, G, E> {}
impl<'a, G: GraphDraft + 'a, E: EntryContract + 'a> Clone for TailEntries<'a, G, E> {
    fn clone(&self) -> Self {
        *self
    }
}

pub(crate) struct PostNormEntries<'a, G: GraphDraft + 'a> {
    pub project: G::Ranged<'a, project_rows::Entry>,
    pub residual: G::Binding<'a, post_norm_residual::Entry>,
}

impl<'a, G: GraphDraft + 'a> Copy for PostNormEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for PostNormEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

pub(crate) struct GatedPostNormEntries<'a, G: GraphDraft + 'a> {
    pub project: G::Ranged<'a, project_rows::Entry>,
    pub residual: G::Binding<'a, gated_post_norm_residual::Entry>,
}

impl<'a, G: GraphDraft + 'a> Copy for GatedPostNormEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for GatedPostNormEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, E: EntryContract + 'a> From<&'a SublayerOutput<RangedKernels<E>>>
    for TailEntries<'a, NativeGraph, E>
{
    fn from(output: &'a SublayerOutput<RangedKernels<E>>) -> Self {
        match output {
            SublayerOutput::Residual(kernel) => Self::Residual(kernel),
            SublayerOutput::PostNorm(PostNormKernels { project, residual }) => {
                Self::PostNorm(PostNormEntries { project, residual })
            }
            SublayerOutput::GatedPostNorm(GatedPostNormKernels { project, residual }) => {
                Self::GatedPostNorm(GatedPostNormEntries { project, residual })
            }
        }
    }
}

/// Entry element assignments of a post-norm tail from the program binding:
/// the output projection's weight and activation elements, and the norm's.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CheckedPostNormEntries {
    project: [(&'static str, Element); 3],
    residual: [(&'static str, Element); 1],
}

impl CheckedPostNormEntries {
    pub(crate) fn new(weight: Element, activation: Element, norm: Element) -> Self {
        Self {
            project: [("A", activation), ("W", weight), ("Y", Element::f32())],
            residual: [("NW", norm)],
        }
    }

    pub(crate) fn entries<G: crate::programs::graph::draft::ElementBoundDraft>(
        &self,
    ) -> PostNormEntries<'_, G> {
        PostNormEntries {
            project: G::bind_ranged(&self.project),
            residual: G::bind(&self.residual),
        }
    }
}

/// Entry element assignments of a gated post-norm tail from the program binding:
/// the output projection's weight and activation elements, the norm's, and the
/// residual-scale gate's.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CheckedGatedPostNormEntries {
    project: [(&'static str, Element); 3],
    residual: [(&'static str, Element); 2],
}

impl CheckedGatedPostNormEntries {
    pub(crate) fn new(weight: Element, activation: Element, norm: Element, gate: Element) -> Self {
        Self {
            project: [("A", activation), ("W", weight), ("Y", Element::f32())],
            residual: [("NW", norm), ("GW", gate)],
        }
    }

    pub(crate) fn entries<G: crate::programs::graph::draft::ElementBoundDraft>(
        &self,
    ) -> GatedPostNormEntries<'_, G> {
        GatedPostNormEntries {
            project: G::bind_ranged(&self.project),
            residual: G::bind(&self.residual),
        }
    }
}

/// Checked tail entries for any non-residual `SublayerTail`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CheckedTailEntries {
    PostNorm(CheckedPostNormEntries),
    GatedPostNorm(CheckedGatedPostNormEntries),
}

impl CheckedTailEntries {
    pub(crate) fn from_tail(
        tail: SublayerTail,
        weight: Element,
        activation: Element,
    ) -> Option<Self> {
        match tail {
            SublayerTail::Residual => None,
            SublayerTail::PostNorm { norm, .. } => {
                Some(Self::PostNorm(CheckedPostNormEntries::new(weight, activation, norm)))
            }
            SublayerTail::GatedPostNorm { norm, gate } => Some(Self::GatedPostNorm(
                CheckedGatedPostNormEntries::new(weight, activation, norm, gate),
            )),
        }
    }

    pub(crate) fn tail_entries<'a, G: crate::programs::graph::draft::ElementBoundDraft + 'a, E: EntryContract + 'a>(
        this: &'a Option<Self>,
        residual: &'a [(&'static str, Element)],
    ) -> TailEntries<'a, G, E> {
        match this {
            None => TailEntries::Residual(G::bind_ranged(residual)),
            Some(Self::PostNorm(post_norm)) => TailEntries::PostNorm(post_norm.entries()),
            Some(Self::GatedPostNorm(gated)) => TailEntries::GatedPostNorm(gated.entries()),
        }
    }
}

/// Apply `post_norm_residual` to an already-computed F32 `[out, outputs]`
/// `projected` tensor and `residual`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn post_norm_tail<'a, G: GraphDraft + 'a, D: Into<Dim>>(
    graph: &mut G,
    entry: G::Binding<'a, post_norm_residual::Entry>,
    residual: &WorkflowTensor,
    projected: &WorkflowTensor,
    norm: &WorkflowTensor,
    out_rows: &WorkflowTensor,
    rows: D,
    out: D,
    outputs: D,
    epsilon: Argument<f32>,
    scale: Argument<f32>,
) -> Result<WorkflowTensor, GraphError> {
    let [rows, out, outputs] = [rows, out, outputs].map(Into::<Dim>::into);
    Ok(graph
        .enqueue(
            entry,
            &[("M", &rows), ("O", &out), ("D", &outputs)],
            post_norm_residual::WorkflowArgs {
                residual: residual.into(),
                projected: projected.into(),
                norm: norm.into(),
                out_rows: out_rows.into(),
                epsilon,
                scale,
            },
        )?
        .value)
}

/// Apply `gated_post_norm_residual` to an already-computed F32 `[out, outputs]`
/// `projected` tensor and `residual`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_post_norm_tail<'a, G: GraphDraft + 'a, D: Into<Dim>>(
    graph: &mut G,
    entry: G::Binding<'a, gated_post_norm_residual::Entry>,
    residual: &WorkflowTensor,
    projected: &WorkflowTensor,
    norm: &WorkflowTensor,
    gate: &WorkflowTensor,
    out_rows: &WorkflowTensor,
    rows: D,
    out: D,
    outputs: D,
    epsilon: Argument<f32>,
) -> Result<WorkflowTensor, GraphError> {
    let [rows, out, outputs] = [rows, out, outputs].map(Into::<Dim>::into);
    Ok(graph
        .enqueue(
            entry,
            &[("M", &rows), ("O", &out), ("D", &outputs)],
            gated_post_norm_residual::WorkflowArgs {
                residual: residual.into(),
                projected: projected.into(),
                norm: norm.into(),
                gate: gate.into(),
                out_rows: out_rows.into(),
                epsilon,
            },
        )?
        .value)
}

/// Project `source` (`[out, inputs]` activation rows) through the
/// `[outputs, inputs]` output projection `weight` into F32 `[out, outputs]`
/// rows for a post-norm tail.
pub(crate) fn project_output_rows<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entry: G::Ranged<'a, project_rows::Entry>,
    source: WorkflowTensorRef<'_>,
    weight: &PackedWeight,
    out: &Dim,
    inputs: &Dim,
    outputs: &Dim,
) -> Result<WorkflowTensor, GraphError> {
    let PackedWeight {
        weight,
        operands:
            WeightOperands {
                scale: weight_scale,
                bound: weight_bound,
            },
    } = weight;
    Ok(graph
        .enqueue(
            G::pick(entry, out),
            &[
                ("M", out),
                ("G", &Dim::from(1)),
                ("K", inputs),
                ("N", outputs),
                ("WS", &weight_scale.extent),
                ("WB", &weight_bound.extent),
            ],
            project_rows::WorkflowArgs {
                source,
                weight: weight.into(),
                weight_scale: (&weight_scale.tensor).into(),
                weight_bound: (&weight_bound.tensor).into(),
            },
        )?
        .value)
}

/// One post-norm tail over `source` (`[rows, K]` activation rows) with the
/// `[N, K]` output projection `weight` (and its accumulator-scale port):
/// the `out_rows` rows of `residual`
/// plus the normalized projection under `epsilon`, times `scale` (1, or the
/// layer's output scale of `OutputForm::ScaledPostNorm`), as `[out, N]` F32
/// rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn post_norm<'a, G: GraphDraft + 'a, D: Into<Dim>>(
    graph: &mut G,
    entries: PostNormEntries<'a, G>,
    residual: &WorkflowTensor,
    source: WorkflowTensorRef<'_>,
    weight: &PackedWeight,
    norm: &WorkflowTensor,
    out_rows: &WorkflowTensor,
    shape: PostNormShape<D>,
    epsilon: Argument<f32>,
    scale: Argument<f32>,
) -> Result<WorkflowTensor, GraphError> {
    let PostNormShape {
        rows,
        out,
        inputs,
        outputs,
    } = shape;
    let [rows, out, inputs, outputs] = [rows, out, inputs, outputs].map(Into::<Dim>::into);
    let projected = project_output_rows(
        graph,
        entries.project,
        source,
        weight,
        &out,
        &inputs,
        &outputs,
    )?;
    post_norm_tail(
        graph,
        entries.residual,
        residual,
        &projected,
        norm,
        out_rows,
        rows,
        out,
        outputs,
        epsilon,
        scale,
    )
}

/// One gated post-norm tail over `source` (`[rows, K]` activation rows) with
/// the `[N, K]` output projection `weight` (and its accumulator-scale port):
/// `gate * residual[out_rows] + RMS(projected) * norm`, as `[out, N]` F32 rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_post_norm<'a, G: GraphDraft + 'a, D: Into<Dim>>(
    graph: &mut G,
    entries: GatedPostNormEntries<'a, G>,
    residual: &WorkflowTensor,
    source: WorkflowTensorRef<'_>,
    weight: &PackedWeight,
    norm: &WorkflowTensor,
    gate: &WorkflowTensor,
    out_rows: &WorkflowTensor,
    shape: PostNormShape<D>,
    epsilon: Argument<f32>,
) -> Result<WorkflowTensor, GraphError> {
    let PostNormShape {
        rows,
        out,
        inputs,
        outputs,
    } = shape;
    let [rows, out, inputs, outputs] = [rows, out, inputs, outputs].map(Into::<Dim>::into);
    let projected = project_output_rows(
        graph,
        entries.project,
        source,
        weight,
        &out,
        &inputs,
        &outputs,
    )?;
    gated_post_norm_tail(
        graph,
        entries.residual,
        residual,
        &projected,
        norm,
        gate,
        out_rows,
        rows,
        out,
        outputs,
        epsilon,
    )
}

/// A post-norm tail's reals: either a scaled post-norm (`OutputForm::PostNorm`
/// or `OutputForm::ScaledPostNorm`, with norm epsilon and output scale), or a
/// per-channel gated post-norm (`OutputForm::GatedPostNorm`, with norm epsilon
/// and resident residual gate weights). A sublayer without a post-norm tail
/// has none (`Option<PostNorm>`). Its reals `R`: the model's (`f64`), a key's
/// (`RealIndex`), or its builder's arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PostNorm<R = Argument<f64>> {
    Scaled { epsilon: R, scale: R },
    Gated { epsilon: R },
    /// Project the sublayer output into raw F32 `[out, outputs]` rows without
    /// applying the post-norm or residual add (for sharded TP before AllReduce).
    ProjectOnly,
}

impl<R> Numbers<R> for PostNorm<R> {
    type Of<E> = PostNorm<E>;
    fn map<E>(self, f: &mut impl FnMut(R) -> E) -> PostNorm<E> {
        match self {
            Self::Scaled { epsilon, scale } => PostNorm::Scaled {
                epsilon: f(epsilon),
                scale: f(scale),
            },
            Self::Gated { epsilon } => PostNorm::Gated {
                epsilon: f(epsilon),
            },
            Self::ProjectOnly => PostNorm::ProjectOnly,
        }
    }
}

/// The extents of one post-norm tail: residual rows, output rows (the rows
/// `source` holds), and the projection's input and output widths.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PostNormShape<D = Dim> {
    pub rows: D,
    pub out: D,
    pub inputs: D,
    pub outputs: D,
}
