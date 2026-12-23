//! Numerical model-family variation described as data.
//!
//! This crate deliberately contains no loading, execution, batching, state,
//! generation, serving, chat, or template implementation. A family adapter
//! recognizes an artifact and assembles these contracts; common engine crates
//! consume them without depending on that family.

// The closed input contract carries these generic values across the service
// boundary; consumers need not depend on artifact preparation itself.
pub use perchcore_artifacts::{
    ArtifactIdentity, BoundaryRule, InputLayout, InputSpan, PackageIdentity, PromptCoordinates,
    TokenId,
};
use serde::{Deserialize, Serialize};
use std::{error, fmt};

mod decoder;
mod draft;
mod family;
mod images;
mod inputs;
mod vision;
pub use decoder::{
    ActivationFunction, Attention, AttentionGate, AttentionSinks, Block, BlockAttentionInput,
    BlockAttentionNorm, BlockAttentionQueries, BlockElement, BlockRounding, BlockScale,
    BlockTransition, Branch, BranchOutput, Candidates, CausalShortConv, CrossPassInput,
    CrossPassMessage, DecayGate, Decoder, DeferredForm, DenseFfn, DynamicConvTap, EmbeddingScale,
    EntryForm, EntryNorm, ExitForm, ExitNorm, ExitSite, ExpertSelection, FeedForwardUp,
    GateFunction, GateGranularity, GateNormOrder, GateProjection, GatedDelta, GluCap, GluLimit,
    HeadNorm, HeadWeights, HistoryDomain, HistoryReads, HistoryRows, HistorySource,
    HyperConnectionExit, HyperConnectionInput, HyperConnectionMixing, HyperConnectionWeights,
    HyperConnections, Indexer, IndexerInput, IndexerKeys, IndexerQuery, InputNorm, LatentExperts,
    LayerNorm, LogScale, LowRank, LowRankGatedSite, MediaRowAttention, MessageController,
    NGramConvolution, NGramGate, NGramHash, NGramInput, NGramMedia, Operator, OutputForm,
    OutputProjection, OutputRotary, PerLayerEntry, PerLayerInput, Pool, PoolNorm, PooledRows,
    ProjectedRows, QueryKeys, QueryProjection, RecurrentDecay, RecurrentGate,
    RecurrentHeadMapping, RelativeBias, ResidualForm, RmsNorm, Rotary, RotaryDivisors, Stretch,
    RotaryLayout, RotaryPair, RotaryPairing, RotaryPlacement, RouteNormalization, RoutedFfn,
    RoutedInputBasis, Router, RouterBiasSpace, RouterInput, RowProducer, RowRounding,
    ScoreFunction, Selection, SharedExpert, SharedExpertGate, ShortConv, ShortcutInput,
    SinkhornInput, SinkhornSite, StateSpace, StaticSite, Sublayer, SublayerIndex, TokenDomain,
    UnweightedRms, ValueNorm, ValueSource, grouped_output_columns,
};
pub use draft::{
    Affine, AffinePart, BlockAttention, BlockConvolutions, BlockLayout, CORRECTOR_FEATURES,
    CandidateCorrector, CandidateSelector, CenteredNorm, ConfidenceHead, CorrectorLayer,
    CorrectorSite, CorrectorWeight, DraftContextProjection, DraftDefinition, DraftEmbedding,
    DraftFusion, DraftMask, DraftMethod, DraftVariant, DynamicConvolution, LayerConvolutions,
    MarkovHead, RnnMarkovHead, SelectorSoftcapMode, TapPoint,
};
pub use family::{FamilyError, FamilyInputAdapter, MarkerTokens, ModelFamily};
pub use images::{
    ImageCrop, ImageMarkers, SequentialImageInput, SpatialControls, cell_raster_controls,
    image_crop_identity, image_crops, patch_raster_controls,
};
pub use inputs::{
    InputPreparationError, ModelInputAdapter, PreparedModelInput, PreparedVisionInput, TokenPlan,
    VisionPositionBlend, VisionSpatialControls,
};
pub use vision::{
    CellGridPadding, CellReduction, FEATURE_LAYOUT_END, FEATURE_LAYOUT_PAD,
    FEATURE_LAYOUT_ROW_END, FEATURE_LAYOUT_START, LinearClamp, LinearPart, MergerStage, NormPart,
    PositionSampling, Standardize, VisionActivation, VisionAttention, VisionAttentionScale,
    VisionAttentionSpan, VisionBlock, VisionDescription, VisionFeatureFraming, VisionFeedForward,
    VisionGatedConvolution, VisionGridLayout, VisionLinear, VisionLinearSite, VisionMerger,
    VisionNorm, VisionNormSite, VisionOperator, VisionPositions, VisionPreprocessing, VisionResampling,
    VisionResize, VisionRotary, VisionStem, VisionUp, VisionWeight,
};

/// Stable identity selected by a family adapter after artifact recognition.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FamilyId(pub String);

/// Compact activation storage chosen by a model family.
///
/// Runtime-specific dtype objects are intentionally excluded from this
/// contract; an executor translates this value at its implementation seam.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivationDType {
    F16,
    BF16,
}

impl ActivationDType {
    /// Bytes of one stored activation element.
    pub const fn bytes(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
        }
    }
}

/// One family-bound tensor role, independent of its container encoding.
///
/// `shape` is the logical shape the engine consumes. When `transforms` is
/// empty it is the stored shape; otherwise the stored tensor becomes the
/// logical one through exact import-time operations, applied in order.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WeightDescriptor {
    pub name: String,
    pub shape: Vec<u64>,
    pub transforms: Vec<ImportTransform>,
}

impl WeightDescriptor {
    /// A stored tensor consumed as it is.
    pub fn stored(name: impl Into<String>, shape: impl Into<Vec<u64>>) -> Self {
        Self {
            name: name.into(),
            shape: shape.into(),
            transforms: Vec::new(),
        }
    }

    /// Slice `rows` rows starting at `start` along the logical row axis,
    /// preserving every prior import transform (companion scales, flatten,
    /// etc.).
    pub fn slice_rows(&self, start: u64, rows: u64) -> Result<Self, DefinitionError> {
        let axis = row_axis(&self.shape).ok_or_else(|| {
            DefinitionError::new(format!("{:?} has no row axis to slice", self.name))
        })?;
        let end = start.checked_add(rows);
        if rows == 0 || end.is_none_or(|end| end > self.shape[axis]) {
            return Err(DefinitionError::new(format!(
                "row range of {:?} exceeds its rows",
                self.name
            )));
        }
        let mut shape = self.shape.clone();
        shape[axis] = rows;
        let mut transforms = self.transforms.clone();
        transforms.push(ImportTransform::Rows(RowRange { start, rows }));
        Ok(Self {
            name: self.name.clone(),
            shape,
            transforms,
        })
    }

    /// The progressive plane and code depth the descriptor places: its
    /// sole transform's, if that is `ImportTransform::Progressive`.
    pub fn progressive(&self) -> Option<(ProgressivePlane, ProgressiveCodeDepth)> {
        match self.transforms[..] {
            [ImportTransform::Progressive { plane, depth }] => Some((plane, depth)),
            _ => None,
        }
    }

    /// Whether the descriptor places a narrow coarse shortlist projection
    /// (`ImportTransform::Shortlist`), either as its sole transform or
    /// immediately following a single row slice (`[Rows(_), Shortlist]`).
    pub fn is_shortlist(&self) -> bool {
        matches!(
            self.transforms[..],
            [ImportTransform::Shortlist] | [ImportTransform::Rows(_), ImportTransform::Shortlist]
        )
    }

    /// Whether the descriptor requantizes a draft-head weight to `gguf_q4_0`
    /// on import (`ImportTransform::DraftQ4_0`), as its sole transform.
    pub fn is_draft_q4_0(&self) -> bool {
        matches!(self.transforms[..], [ImportTransform::DraftQ4_0])
    }

    /// Whether the descriptor requantizes a dense draft weight to `gguf_q8_0`
    /// on import (`ImportTransform::DraftQ8_0`), as its sole transform.
    pub fn is_draft_q8_0(&self) -> bool {
        matches!(self.transforms[..], [ImportTransform::DraftQ8_0])
    }

    /// The logical shape `transforms` make of a stored tensor of `stored`
    /// shape.
    pub fn transformed_shape(&self, stored: &[u64]) -> Result<Vec<u64>, DefinitionError> {
        let mut shape = stored.to_vec();
        for (index, transform) in self.transforms.iter().enumerate() {
            let axis = row_axis(&shape).ok_or_else(|| {
                DefinitionError::new(format!("{:?} has no row axis to transform", self.name))
            })?;
            match transform {
                ImportTransform::Rows(range) => {
                    let end = range.start.checked_add(range.rows);
                    if range.rows == 0 || end.is_none_or(|end| end > shape[axis]) {
                        return Err(DefinitionError::new(format!(
                            "row range of {:?} exceeds its rows",
                            self.name
                        )));
                    }
                    shape[axis] = range.rows;
                }
                ImportTransform::PermuteRows { order } => {
                    let period = order.len() as u64;
                    let mut seen = vec![false; order.len()];
                    let bijective = order.iter().all(|&row| {
                        usize::try_from(row)
                            .ok()
                            .and_then(|row| seen.get_mut(row))
                            .is_some_and(|seen| !std::mem::replace(seen, true))
                    });
                    if period == 0 || !bijective || !shape[axis].is_multiple_of(period) {
                        return Err(DefinitionError::new(format!(
                            "row permutation of {:?} is not a bijection over its row groups",
                            self.name
                        )));
                    }
                }
                ImportTransform::Scale { factor } => {
                    if !factor.is_finite() || *factor == 0.0 {
                        return Err(DefinitionError::new(format!(
                            "scale of {:?} is not a finite nonzero factor",
                            self.name
                        )));
                    }
                }
                ImportTransform::Flatten => {
                    shape = vec![checked_product(&shape)?];
                }
                ImportTransform::MergeLeadingAxes => {
                    let Some((&columns, leading)) = shape.split_last().filter(|(_, leading)| !leading.is_empty())
                    else {
                        return Err(DefinitionError::new(format!(
                            "{:?} {shape:?} is no matrix or stack of matrices",
                            self.name
                        )));
                    };
                    shape = vec![checked_product(leading)?, columns];
                }
                ImportTransform::MergeTrailingAxes => {
                    let Some((&rows, rest)) = shape.split_first().filter(|(_, rest)| rest.len() > 1)
                    else {
                        return Err(DefinitionError::new(format!(
                            "{:?} {shape:?} has no trailing axes to merge",
                            self.name
                        )));
                    };
                    shape = vec![rows, checked_product(rest)?];
                }
                ImportTransform::ScaleByTensor { tensor, activations } => {
                    if tensor.is_empty() || *tensor == self.name {
                        return Err(DefinitionError::new(format!(
                            "scale tensor of {:?} must name another stored tensor",
                            self.name
                        )));
                    }
                    if matches!(activations, ScaledActivations::Mxfp8) {
                        return Err(DefinitionError::new(format!(
                            "scale tensor of {:?} cannot take MXFP8 activations",
                            self.name
                        )));
                    }
                }
                ImportTransform::ScaleBlocks {
                    tensor,
                    tile,
                    codes,
                    activations,
                } => {
                    if tensor.is_empty() || *tensor == self.name {
                        return Err(DefinitionError::new(format!(
                            "scale grid of {:?} must name another stored tensor",
                            self.name
                        )));
                    }
                    if !ImportTransform::tiles(&shape, *tile) {
                        return Err(DefinitionError::new(format!(
                            "{:?} {shape:?} is no matrix, or stack of matrices, of whole \
                             power-of-two {tile:?} tiles",
                            self.name
                        )));
                    }
                    match activations {
                        ScaledActivations::Rounded => {}
                        ScaledActivations::Mxfp8
                            if *codes == ScaleCodes::Ue8m0 && tile[1] == 32 => {}
                        _ => {
                            return Err(DefinitionError::new(format!(
                                "scale grid of {:?} ({codes:?} {tile:?}) is incompatible with \
                                 {activations:?} activations",
                                self.name
                            )));
                        }
                    }
                }
                ImportTransform::AppendRows { parts } => {
                    let refused = |reason: &str| {
                        DefinitionError::new(format!("rows appended to {:?}: {reason}", self.name))
                    };
                    // The parts are read as the tensor is: only its grid of
                    // block scales, each part under its own, and its unit
                    // axes' removal come before them.
                    let mut named = std::collections::HashSet::from([self.name.as_str()]);
                    let mut grid = None;
                    for read in &self.transforms[..index] {
                        match read {
                            ImportTransform::ScaleBlocks { tensor, tile, .. } => {
                                named.insert(tensor.as_str());
                                grid = Some(*tile);
                            }
                            ImportTransform::MergeLeadingAxes => {}
                            _ => {
                                return Err(refused(
                                    "they follow a transform other than a scale grid or a merge of leading axes",
                                ));
                            }
                        }
                    }
                    if shape.len() > 2 {
                        return Err(refused("a stack of matrices takes no appended rows"));
                    }
                    if parts.is_empty() {
                        return Err(refused("no part is named"));
                    }
                    for part in parts {
                        if part.tensor.is_empty() || !named.insert(part.tensor.as_str()) {
                            return Err(refused(&format!(
                                "part {:?} must name another stored tensor",
                                part.tensor
                            )));
                        }
                        let tiled = match (grid, &part.grid) {
                            (None, None) => true,
                            (Some(tile), Some(name)) => {
                                !name.is_empty()
                                    && named.insert(name.as_str())
                                    && part.rows.is_multiple_of(tile[0])
                            }
                            _ => false,
                        };
                        if part.rows == 0 || !tiled {
                            return Err(refused(&format!(
                                "part {:?} is no whole rows read as the tensor is, under its \
                                 own grid exactly when the tensor is under one",
                                part.tensor
                            )));
                        }
                        shape[axis] = shape[axis]
                            .checked_add(part.rows)
                            .ok_or_else(|| refused("the rows overflow"))?;
                    }
                }
                ImportTransform::Progressive { plane, depth } => {
                    let whole = || {
                        DefinitionError::new(format!(
                            "{:?} is not a matrix of whole {}-value groups",
                            self.name,
                            ProgressivePlane::GROUP
                        ))
                    };
                    let [rows, columns] = shape[..] else {
                        return Err(whole());
                    };
                    if !columns.is_multiple_of(ProgressivePlane::GROUP) {
                        return Err(whole());
                    }
                    shape = plane.shape(rows, columns, *depth);
                }
                ImportTransform::Shortlist => {
                    if shape.len() != 2 || !shape[1].is_multiple_of(64) {
                        return Err(DefinitionError::new(format!(
                            "{:?} is not a matrix of whole 64-value groups",
                            self.name
                        )));
                    }
                }
                ImportTransform::DraftQ4_0 | ImportTransform::DraftQ8_0 => {
                    let cols = shape.last().copied().unwrap_or(0);
                    if !(shape.len() == 2 || shape.len() == 3) || !cols.is_multiple_of(32) {
                        return Err(DefinitionError::new(format!(
                            "{:?} is not a 2D/3D weight of whole 32-value groups",
                            self.name
                        )));
                    }
                }
                ImportTransform::SphericalResidualSkip => {
                    if shape.len() != 1 {
                        return Err(DefinitionError::new(format!(
                            "spherical residual skip of {:?} requires a 1D vector, not {shape:?}",
                            self.name
                        )));
                    }
                }
                ImportTransform::MultiplyBySigmoid { tensor } => {
                    if shape.len() != 1 {
                        return Err(DefinitionError::new(format!(
                            "sigmoid gate of {:?} requires a 1D vector, not {shape:?}",
                            self.name
                        )));
                    }
                    if tensor.is_empty() || *tensor == self.name {
                        return Err(DefinitionError::new(format!(
                            "sigmoid gate tensor of {:?} must name another stored tensor",
                            self.name
                        )));
                    }
                }
                ImportTransform::SigmoidScale { scale } => {
                    if shape.len() != 1 {
                        return Err(DefinitionError::new(format!(
                            "sigmoid scale of {:?} requires a 1D vector, not {shape:?}",
                            self.name
                        )));
                    }
                    if !scale.is_finite() || *scale <= 0.0 {
                        return Err(DefinitionError::new(format!(
                            "sigmoid scale of {:?} must be finite and positive, not {scale}",
                            self.name
                        )));
                    }
                }
                ImportTransform::DiagonalRetention { max_forget } => {
                    let [streams] = shape[..] else {
                        return Err(DefinitionError::new(format!(
                            "diagonal retention of {:?} requires a 1D vector, not {shape:?}",
                            self.name
                        )));
                    };
                    if streams == 0 {
                        return Err(DefinitionError::new(format!(
                            "diagonal retention of {:?} requires at least one stream",
                            self.name
                        )));
                    }
                    if !max_forget.is_finite() || !(0.0..=1.0).contains(max_forget) {
                        return Err(DefinitionError::new(format!(
                            "diagonal retention max_forget of {:?} must be in [0, 1], not {max_forget}",
                            self.name
                        )));
                    }
                    shape = vec![streams, streams];
                }
            }
        }
        Ok(shape)
    }
}

/// The axis import transforms address: a vector's elements, or the rows of
/// a matrix (of each matrix of a stack).
fn row_axis(shape: &[u64]) -> Option<usize> {
    match shape.len() {
        0 => None,
        1 => Some(0),
        rank => Some(rank - 2),
    }
}

/// An exact import-time operation on a stored tensor (model-family plan §2.3).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ImportTransform {
    /// Keep rows `[start, start + rows)`.
    Rows(RowRange),
    /// Within every consecutive group of `order.len()` rows, logical row `i`
    /// is stored row `order[i]`.
    PermuteRows { order: Vec<u64> },
    /// Multiply every element by `factor` (dense encodings only).
    Scale { factor: f64 },
    /// Read the stored tensor as one vector of all its elements in storage
    /// order (a parameter vector stored as `[1, n]` or `[groups, n/groups]`).
    Flatten,
    /// Read the stored stack of matrices `[.., rows, columns]` as the one
    /// matrix `[stack·rows, columns]` of every matrix's rows in stack order:
    /// a per-head weight stored as `[heads, rows, columns]`, or a matrix
    /// stored with unit GGML dimensions, as a projector's table `[1, rows,
    /// columns]` or a depthwise convolution `[1, channels, 1, taps]`.
    /// Storage order is unchanged, so its bytes are too; a matrix reads as
    /// itself, and a vector is refused.
    MergeLeadingAxes,
    /// Read the stored tensor `[rows, ..]` as the matrix of its rows'
    /// elements `[rows, columns]`, `columns` the product of the other axes:
    /// a convolution kernel `[out, in, height, width]` as the linear over
    /// its flattened windows (`in`-major). Storage order is unchanged. Dense
    /// storage only, and the weight's only transform.
    MergeTrailingAxes,
    /// Multiply every matrix of a stack (the whole tensor when it is not a
    /// stack) by the matching element of the stored F32 tensor `tensor`,
    /// shaped `[1]` or `[stack]`. A container format's second-level scale
    /// (NVFP4) stays a separate factor of the resident weight, so it is exact
    /// for block encodings too. `activations` is how the weight's producer
    /// calibrated its products' activations.
    ScaleByTensor {
        tensor: String,
        activations: ScaledActivations,
    },
    /// Read the stored matrix, or stack of matrices, (of single-value
    /// blocks) under the stored grid `tensor` of block scales: one scale of
    /// `codes` per `tile` (`[rows, columns]`, [`Self::tiles`]) of each
    /// matrix, the grid shaped `[rows / tile[0], columns / tile[1]]` (with
    /// the stack's leading extent). The importer reads the two planar, as
    /// the file stores them, each matrix's codes then its grid: the source
    /// of the grid's scale and tile (`seismic::GgufScales::Grid`), which a
    /// weight under an unregistered tile has none of.
    ScaleBlocks {
        tensor: String,
        tile: [u64; 2],
        codes: ScaleCodes,
        #[serde(default)]
        activations: ScaledActivations,
    },
    /// Append the rows of further stored tensors, in order, after the
    /// stored tensor's own: one weight stored in parts (a projection whose
    /// q, k and v are kept apart). A vector's parts append elements. Each
    /// part is stored as the tensor is, in its encoding and with its row
    /// width, and is read as it is: only the tensor's grid of block scales
    /// (`ScaleBlocks`), each part under its own `grid` of the same tile and
    /// codes, and the merge of its leading axes (`MergeLeadingAxes`) come before, and
    /// `rows` are the part's as they leave them.
    AppendRows { parts: Vec<RowPart> },
    /// One plane of a symmetric 32-value code matrix (the last
    /// transform; `ProgressivePlane`).
    Progressive {
        plane: ProgressivePlane,
        depth: ProgressiveCodeDepth,
    },
    /// A narrow 2-bit coarse copy of a vocabulary projection matrix for
    /// draft-head shortlist candidate generation (exact refinement still
    /// reads the target's full-precision `Output`).
    Shortlist,
    /// Requantize an oversized draft-head weight (e.g., `q8_0` routed experts
    /// in an MTP head) to `gguf_q4_0` on import: verified proposals spend zero
    /// target fidelity while reclaiming DRAM and speeding up draft passes.
    DraftQ4_0,
    /// Requantize a dense floating-point draft projection (e.g., `bf16`/`f16`
    /// attention, FFN, or selector projection in a separate draft) to
    /// `gguf_q8_0` on import: verified proposals spend zero target fidelity
    /// while cutting draft DRAM traffic nearly in half.
    DraftQ8_0,
    /// Map each element `g` of a 1D dense vector to `sqrt(1 - sigmoid(g)^2)`
    /// in F64, rounded to F32, so the spherical residual skip gate is derived
    /// once at import time rather than per row in the kernel.
    SphericalResidualSkip,
    /// Multiply each element `w` of a 1D dense vector by `sigmoid(g)` from the
    /// named 1D dense tensor `tensor` in the same container in F64, rounded to
    /// F32, so the spherical branch gate is folded into the post-norm weight
    /// once at import time.
    MultiplyBySigmoid { tensor: String },
    /// Map each element `x` of a 1D dense vector to `scale * sigmoid(x)` in
    /// F64, rounded to F32, turning stored wide-residual read/write logits
    /// into pre-activated static weights once at import time.
    SigmoidScale { scale: f64 },
    /// Map a 1D dense vector `[s]` of wide-residual retention logits to the
    /// `[s, s]` diagonal F32 matrix `diag(1 - max_forget * sigmoid(-x))` in
    /// F64, rounded to F32, once at import time.
    DiagonalRetention { max_forget: f64 },
}

impl ImportTransform {
    /// The stored companion scale of weight `<stem>.weight`: `<stem>.scale`
    /// (`ScaleByTensor`'s tensor, or `ScaleBlocks`' grid).
    pub fn companion_scale(weight: &str) -> Option<String> {
        weight
            .strip_suffix(".weight")
            .map(|stem| format!("{stem}.scale"))
    }

    /// The stored grid of block scales (`ScaleBlocks`) a weight `weight` of
    /// `encoding` is read under: the companion scale
    /// ([`Self::companion_scale`]) of an F8_E4M3 weight, whose blocks carry
    /// no scale of their own; `None` for a weight read under its own blocks'
    /// scales. The one rule the binder binds a grid by and weight planning
    /// classifies a component's tensors by.
    pub fn scale_grid(
        weight: &str,
        encoding: perchcore_artifacts::gguf::Encoding,
    ) -> Option<String> {
        match encoding {
            perchcore_artifacts::gguf::Encoding::F8E4M3 => Self::companion_scale(weight),
            _ => None,
        }
    }

    /// The tile a stored grid `grid` of block scales gives a `shape` matrix
    /// or stack of matrices, when the grid tiles it ([`Self::tiles`]):
    /// `[rows / g, columns / h]` for a `[g, h]` grid (`[matrices, g, h]` of a
    /// `[matrices, rows, columns]` stack, the same tile for every matrix)
    /// dividing it exactly.
    pub fn grid_tile(shape: &[u64], grid: &[u64]) -> Option<[u64; 2]> {
        let ([rows, columns], stack) = Self::matrices(shape)?;
        let ([grid_rows, grid_columns], grid_stack) = Self::matrices(grid).or_else(|| {
            // A `[1, grid_columns]` scale grid loses its leading unit axis
            // when GGML's trailing unit dimensions are canonicalized.
            let [grid_columns] = *grid else {
                return None;
            };
            (stack.is_none() && grid_columns > 1).then_some(([1, grid_columns], None))
        })?;
        if stack != grid_stack
            || grid_rows == 0
            || grid_columns == 0
            || !rows.is_multiple_of(grid_rows)
            || !columns.is_multiple_of(grid_columns)
        {
            return None;
        }
        let tile = [rows / grid_rows, columns / grid_columns];
        Self::tiles(shape, tile).then_some(tile)
    }

    /// Whether `tile` tiles every matrix of a `shape` matrix or stack of
    /// matrices exactly, each extent a power of two dividing the matrix's.
    ///
    /// A file stores no tile, only its grid, so the tile is inferred from
    /// the shapes, and this rule is what makes the inferred tile the true
    /// one. Producers tile by powers of two, `T`, with `g = ceil(n / T)`
    /// tiles over an extent `n`; the inferred `t = n / g` is admitted only
    /// when `g` divides `n` and `t` is a power of two. If `t < T`, then
    /// `t <= T / 2`, so `n = g t <= g T / 2`, while `n > (g - 1) T`: that
    /// holds only for `g = 1`, where every row (column) is in the one tile
    /// under either. If `t > T`, then `t >= 2 T` and `n = g t >= 2 g T > n`.
    /// So `t = T` whenever the extent has more than one tile, and a grid
    /// over a partial last tile (`300 = 10 x 30`) is refused, not misread.
    pub fn tiles(shape: &[u64], tile: [u64; 2]) -> bool {
        let Some(([rows, columns], _)) = Self::matrices(shape) else {
            return false;
        };
        tile[0].is_power_of_two()
            && tile[1].is_power_of_two()
            && rows.is_multiple_of(tile[0])
            && columns.is_multiple_of(tile[1])
    }

    /// The `[rows, columns]` of a matrix (`[rows, columns]`) or of each
    /// matrix of a stack (`[matrices, rows, columns]`), with the stack's
    /// matrices (`None` for a matrix); `None` for any other rank.
    fn matrices(shape: &[u64]) -> Option<([u64; 2], Option<u64>)> {
        match *shape {
            [rows, columns] => Some(([rows, columns], None)),
            [stack, rows, columns] => Some(([rows, columns], Some(stack))),
            _ => None,
        }
    }
}

/// The codes of a stored block-scale grid (`ImportTransform::ScaleBlocks`),
/// named by the type the grid is stored as ([`Self::of_stored`]): a
/// block's value is its code times its tile's scale, one F32 product.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScaleCodes {
    /// UE8M0 bytes, `2^(b - 127)`, 0xff NaN (OCP E8M0), stored as I8.
    Ue8m0,
    /// F32 values, stored as F32: an FP8 checkpoint's `weight_scale_inv`,
    /// each finite, and zero or of magnitude at least 2^-117, which the
    /// importer checks.
    F32,
}

impl ScaleCodes {
    pub const ALL: [Self; 2] = [Self::Ue8m0, Self::F32];

    /// The artifact encoding a grid of them is stored as.
    pub const fn stored(self) -> perchcore_artifacts::gguf::Encoding {
        match self {
            Self::Ue8m0 => perchcore_artifacts::gguf::Encoding::I8,
            Self::F32 => perchcore_artifacts::gguf::Encoding::F32,
        }
    }

    /// The codes of a grid stored as `encoding`, if it is any codes' type:
    /// each codes' stored type is theirs alone, so the type names them.
    pub fn of_stored(encoding: perchcore_artifacts::gguf::Encoding) -> Option<Self> {
        Self::ALL.into_iter().find(|codes| codes.stored() == encoding)
    }
}

/// The exact symmetric 32-value code representation a progressive placement
/// preserves. The coarse view owns half its bits, then one refinement bit;
/// the remaining planes complete the original codes without duplicated weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ProgressiveCodeDepth {
    Four,
    Eight,
}

impl ProgressiveCodeDepth {
    pub const fn bits(self) -> u8 {
        match self {
            Self::Four => 4,
            Self::Eight => 8,
        }
    }
    pub const fn coarse_bits(self) -> u8 {
        self.bits() / 2
    }
    /// The bit planes of `ProgressivePlane::Rest`: the bits below the coarse
    /// ones and the next.
    pub const fn rest_planes(self) -> u8 {
        self.bits() - self.coarse_bits() - 1
    }
}

/// The activations a quantized weight's products take, as its producer
/// calibrated them (docs/precision.md, "NVFP4 operands"; `<arch>.operand_recipe.*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScaledActivations {
    /// The activation as it is rounded (W4A16 / W8A16).
    #[default]
    Rounded,
    /// The activation's rows as NVFP4 operands with amax/6 block scales (W4A4).
    Nvfp4,
    /// The activation's rows as NVFP4 operands choosing per 16-value block
    /// between amax/6 and amax/4 by lower MAE (W4A4).
    Nvfp4FourOverSixMae,
    /// The activation's rows as OCP MXFP8 operands: E4M3 codes with per-32
    /// UE8M0 power-of-two block scales, nearest-to-even (W8A8).
    Mxfp8,
}

impl ScaledActivations {
    /// Typed v1 `<arch>.operand_recipe.recipes` identifier for [`Self::Nvfp4`].
    pub const V1_NVFP4_AMAX6: &'static str = "nvfp4_e2m1_b16_ue4m3_per_token_pow2_amax6";
    /// Typed v1 `<arch>.operand_recipe.recipes` identifier for [`Self::Nvfp4FourOverSixMae`].
    pub const V1_NVFP4_FOUROVERSIX_MAE: &'static str =
        "nvfp4_e2m1_b16_ue4m3_per_token_fouroversix_mae";
    /// Typed v1 `<arch>.operand_recipe.recipes` identifier for [`Self::Mxfp8`].
    pub const V1_MXFP8_UE8M0: &'static str = "mxfp8_e4m3_b32_ue8m0_nearest";

    /// Parses a version-1 `<arch>.operand_recipe.recipes` entry.
    pub fn from_v1_recipe(id: &str) -> Option<Self> {
        match id {
            Self::V1_NVFP4_AMAX6 => Some(Self::Nvfp4),
            Self::V1_NVFP4_FOUROVERSIX_MAE => Some(Self::Nvfp4FourOverSixMae),
            Self::V1_MXFP8_UE8M0 => Some(Self::Mxfp8),
            _ => None,
        }
    }

    /// The version-1 `<arch>.operand_recipe.recipes` identifier, or `None` for
    /// [`Self::Rounded`].
    pub const fn v1_recipe(self) -> Option<&'static str> {
        match self {
            Self::Rounded => None,
            Self::Nvfp4 => Some(Self::V1_NVFP4_AMAX6),
            Self::Nvfp4FourOverSixMae => Some(Self::V1_NVFP4_FOUROVERSIX_MAE),
            Self::Mxfp8 => Some(Self::V1_MXFP8_UE8M0),
        }
    }
}

/// The progressive placement of a matrix `[rows, columns]`: its
/// offset-binary codes `u = c + 2^(depth-1)` in significance-ordered bit planes, so a
/// reader of the top bits reads only them (`readout.seismic`, the progressive
/// head readout). The planes hold the matrix's values bit for bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ProgressivePlane {
    /// The coarse half of each code, packed into u32 words.
    Top,
    /// The next refinement bit, a u32 per 32-value group.
    Next,
    /// The remaining significance-ordered bit planes of each group.
    Rest,
    /// The f16 scale of every group (`[rows, columns / 32]`).
    Scales,
    /// Per row, bounds on how far a dot product moves from the coarse and refined
    /// views to the exact row, per unit Euclidean length of the activation
    /// row, F32 rounding included (`[2, rows]` F32).
    Radius,
}

impl ProgressivePlane {
    pub const ALL: [Self; 5] = [
        Self::Top,
        Self::Next,
        Self::Rest,
        Self::Scales,
        Self::Radius,
    ];

    /// Values per group: the planes hold one scale, and one word of each bit
    /// plane, per group.
    pub const GROUP: u64 = 32;

    /// The plane's shape for a `[rows, columns]` matrix.
    pub fn shape(self, rows: u64, columns: u64, depth: ProgressiveCodeDepth) -> Vec<u64> {
        let groups = columns / Self::GROUP;
        match self {
            Self::Top => vec![rows, groups, u64::from(depth.coarse_bits())],
            Self::Next | Self::Scales => vec![rows, groups],
            Self::Rest => vec![rows, groups, u64::from(depth.rest_planes())],
            Self::Radius => vec![rows, 2],
        }
    }
}

// A transform's factor is finite and nonzero (`transformed_shape` rejects
// anything else), so equality is reflexive, agrees with bit equality, and
// descriptors compare and hash as values.
impl Eq for ImportTransform {}

impl std::hash::Hash for ImportTransform {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Rows(range) => (range.start, range.rows).hash(state),
            Self::PermuteRows { order } => order.hash(state),
            Self::Scale { factor } => factor.to_bits().hash(state),
            Self::Flatten | Self::MergeLeadingAxes | Self::MergeTrailingAxes => {}
            Self::ScaleByTensor {
                tensor,
                activations,
            } => {
                tensor.hash(state);
                activations.hash(state);
            }
            Self::ScaleBlocks {
                tensor,
                tile,
                codes,
                activations,
            } => {
                tensor.hash(state);
                tile.hash(state);
                codes.hash(state);
                activations.hash(state);
            }
            Self::AppendRows { parts } => parts.hash(state),
            Self::Progressive { plane, depth } => {
                plane.hash(state);
                depth.hash(state);
            }
            Self::Shortlist | Self::DraftQ4_0 | Self::DraftQ8_0 | Self::SphericalResidualSkip => {}
            Self::MultiplyBySigmoid { tensor } => tensor.hash(state),
            Self::SigmoidScale { scale } => scale.to_bits().hash(state),
            Self::DiagonalRetention { max_forget } => {
                let normalized = if *max_forget == 0.0 { 0.0 } else { *max_forget };
                normalized.to_bits().hash(state);
            }
        }
    }
}

/// Structural location of a numerical weight. This identity is independent of
/// the model family's container name and therefore remains stable after family
/// metadata has been interpreted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightScope {
    /// Entry and exit weights of the decoder.
    Target,
    TargetSublayer(SublayerIndex),
    TargetBranch {
        sublayer: SublayerIndex,
        branch: u32,
    },
    /// Weights of a draft head block outside its decoder blocks' sublayers.
    HeadBlock(u32),
    /// A sublayer of a draft head's decoder block (`block` counts the
    /// decoder blocks of every head block in order).
    HeadSublayer(SublayerIndex),
    HeadBranch {
        sublayer: SublayerIndex,
        branch: u32,
    },
    /// Projector weights outside its patch frames, blocks and merger stages.
    Vision,
    /// One frame of a projector's patch convolution.
    VisionPatch(u32),
    VisionBlock(u32),
    VisionMerger(u32),
    /// Weights of a separate draft component outside its layers.
    Draft,
    /// A sublayer of a draft component's layers.
    DraftSublayer(SublayerIndex),
    /// One transformer layer of a draft's candidate corrector.
    CorrectorLayer(u32),
}

/// Which input stream a block-attention residual query or cross-pass message
/// controller serves within a sublayer (or `Shared` for a single-stream site
/// or exit query).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlockAttentionStream {
    Shared,
    Query,
    Key,
    Value,
}

/// Which projection of a [`MessageController`] a weight binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MessageControllerPart {
    Down,
    Gain,
    Forget,
}

/// Closed semantic role within a structural weight scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightKind {
    Embedding,
    /// Weighted entry normalization (`EntryNorm::Rms`, scope `Target`).
    EntryNorm,
    PerLayerTable,
    PerLayerModelProjection,
    PerLayerProjectionNorm,
    /// A sublayer's or branch's input normalization.
    InputNorm,
    /// Per-stream input normalization on split Q/K/V block-attention layers
    /// (`BlockAttentionNorm::SplitQkv`, scope `TargetSublayer`).
    BlockAttentionInputNorm(BlockAttentionStream),
    /// A sublayer's or branch's output normalization.
    PostNorm,
    LayerScale,
    /// Per-channel spherical residual gate scale (`OutputForm::GatedPostNorm`).
    ResidualScale,
    /// A hyper-connection site's weights: a sublayer's mix (sublayer
    /// scope) or the exit's (target scope).
    HyperConnectionNorm,
    HyperConnectionDown,
    HyperConnectionUp,
    HyperConnectionInject,
    /// A Sinkhorn site's projection, bias and scales.
    HyperConnectionFunction,
    HyperConnectionBase,
    HyperConnectionScale,
    /// A static hyper-connection site's read, write and mix weights (sublayer
    /// scope, or target scope for `ExitSite::Static`).
    HyperConnectionRead,
    HyperConnectionWrite,
    HyperConnectionMix,
    /// Shortcut MoE pre-mixer stream read and input RMSNorm (sublayer scope).
    ShortcutStreamRead,
    ShortcutInputNorm,
    /// A block-attention residual query (sublayer scope, or `Shared` in
    /// target scope for the exit query).
    BlockAttentionQuery(BlockAttentionStream),
    /// A cross-pass bank query (sublayer scope).
    CrossPassQuery(BlockAttentionStream),
    /// A low-rank cross-pass message controller weight (sublayer scope).
    MessageController {
        stream: BlockAttentionStream,
        part: MessageControllerPart,
    },
    /// The query heads' projection: a full query's, or a low-rank query's
    /// `up` (`QueryProjection`).
    Query,
    QueryGate,
    /// A low-rank query's `down` projection and the norm of its `qr` row.
    QueryDown,
    QueryDownNorm,
    /// An absorbed query's per-head key projections (`QueryKeys::Absorbed`).
    QueryKeys,
    AttentionGate,
    Key,
    Value,
    QueryNorm,
    KeyNorm,
    /// Relative-position attention query projection, its norm/L2-clip scale,
    /// and its bias table projection (`RelativeBias`).
    RelativeQuery,
    RelativeQueryNorm,
    RelativeBiasProjection,
    /// Causal short convolution static taps and optional dynamic tap
    /// projection on keys, values, and sublayer outputs.
    KeyShortConv,
    KeyShortConvDynamic,
    ValueShortConv,
    ValueShortConvDynamic,
    PostShortConv,
    PostShortConvDynamic,
    /// The projection to the hidden width: a full output's, or a grouped
    /// output's `b` (`OutputProjection`).
    AttentionOutput,
    /// A grouped output's block-diagonal `a`.
    AttentionOutputGrouped,
    /// An attention's per-head sink logits (`Attention::sinks`).
    AttentionSinks,
    /// A pooled history source's per-token projection, gate and norm
    /// (`PooledRows`), its gate's per-place term and a per-token norm's
    /// bias.
    PooledProjection,
    PooledGate,
    PooledGatePosition,
    PooledNorm,
    PooledNormBias,
    IndexerQuery,
    /// Centered LayerNorm weight and bias applied to the indexer query input
    /// before `IndexerQuery` (`IndexerQuery::pre_norm`).
    IndexerQueryPreNorm,
    IndexerQueryPreNormBias,
    /// An indexer's key projection: its pooled keys' projection, or its
    /// latent keys' (`IndexerKeys`).
    IndexerKey,
    /// The gate of an indexer's softmax-gated pooled keys, and its
    /// per-place term.
    IndexerKeyGate,
    IndexerKeyGatePosition,
    IndexerQueryNorm,
    IndexerKeyNorm,
    /// The bias of an indexer's per-token key norm (`PoolNorm::Token`).
    IndexerKeyNormBias,
    /// An indexer's projected per-head score weights (`HeadWeights`).
    IndexerHeadWeights,
    RecurrentQueryKeyValue,
    /// The output gate's projection, or the `down` of its low-rank one.
    RecurrentGate,
    /// The `up` of a low-rank output gate projection.
    RecurrentGateUp,
    /// The per-head decay's projection, or the `down` of a per-channel one.
    RecurrentAlpha,
    /// The `up` of a per-channel decay's projection.
    RecurrentAlphaUp,
    RecurrentBeta,
    RecurrentConvolution,
    RecurrentConvolutionBias,
    RecurrentDecay,
    RecurrentTimeBias,
    RecurrentNorm,
    RecurrentOutput,
    ShortConvInputGate,
    ShortConvValue,
    ShortConvOutputGate,
    StateSpaceProjection,
    StateSpaceSkip,
    /// The grouped norm of a state-space output (F32 in the kernels, unlike
    /// the gated delta norm).
    StateSpaceNorm,
    DenseGate,
    DenseUp,
    DenseDown,
    Router,
    RouterInputNorm,
    RouterSelectionBias,
    RouterMediaSelectionBias,
    SharedRouter,
    ExpertGate,
    ExpertUp,
    ExpertDown,
    ExpertScale,
    /// Per-expert output RMSNorm scale (`[experts, expert_hidden]`).
    ExpertOutputNorm,
    LatentDown,
    /// Optional RMSNorm applied to the routed expert sum in latent space
    /// before `LatentUp` (`LatentExperts::norm`).
    LatentNorm,
    LatentUp,
    SharedGate,
    SharedUp,
    SharedDown,
    /// Shared-expert output RMSNorm scale (`[hidden]`).
    SharedOutputNorm,
    PerLayerGate,
    PerLayerProjection,
    NGramTable,
    NGramKey,
    NGramValue,
    NGramKeyNorm,
    NGramQueryNorm,
    /// The n-gram gate's product weight (`NGramGate::Product`).
    NGramGate,
    NGramConvolutionNorm,
    NGramConvolution,
    RotaryDivisors,
    OutputNorm,
    Output,
    /// The model-defined centroid projection for clustered proposals.
    OutputCentroids,
    /// A plane of the output projection's progressive placement
    /// (`ImportTransform::Progressive`), which then replaces `Output`.
    OutputPlane(ProgressivePlane),
    /// A narrow coarse vocabulary projection derived from the target's
    /// `Output` (`ImportTransform::Shortlist`) for draft-head shortlist
    /// candidate generation.
    DraftOutput,
    HeadEmbeddingNorm,
    HeadHiddenNorm,
    HeadCombine,
    /// A draft head's projection of `[embedding ‖ hidden]` into its width
    /// (`HeadInput::Projected`).
    HeadInputProjection,
    /// A draft head's projection of its normalized output into the hidden
    /// row its next chained step conditions on (`HeadChain::Projected`).
    HeadChainProjection,
    /// A draft's projection of the concatenated target taps (or softmax mix
    /// weights for `DraftFusion::SoftmaxMix`).
    DraftFusion,
    DraftFusionNorm,
    /// Learned per-slot mask embeddings (`DraftMask::Learned`).
    DraftMaskEmbedding,
    /// Separate per-layer context K/V projections and K-norm
    /// (`DraftContextProjection`, scope `DraftSublayer`).
    DraftContextKey,
    DraftContextValue,
    DraftContextKeyNorm,
    MarkovEmbedding,
    MarkovProjection,
    /// Recurrent Markov head (`RnnMarkovHead`) projections and biases.
    MarkovRnnWeight,
    MarkovRnnBias,
    MarkovHiddenOutWeight,
    MarkovHiddenOutBias,
    ConfidenceWeight,
    ConfidenceBias,
    /// A convolved draft sublayer's convolution base `[2, kernel, hidden]`
    /// and coefficient projection (scope `DraftSublayer`).
    ConvolutionBase,
    ConvolutionProjection,
    /// DFlash2's candidate selector: hidden projection and codebooks.
    SelectorHidden,
    SelectorPredecessor,
    SelectorSuccessor,
    /// A LiLiCorr candidate corrector weight (scopes `Draft` and
    /// `CorrectorLayer`).
    Corrector(CorrectorWeight),
    /// A projector weight (scopes `Vision`, `VisionPatch`, `VisionBlock`,
    /// `VisionMerger`).
    Vision(VisionWeight),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WeightRole {
    pub scope: WeightScope,
    pub kind: WeightKind,
}

/// Numerically relevant input rules supplied by a family adapter. Token
/// coordinates themselves are part of each prepared input.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputSemantics {
    pub coordinate_axes: u8,
}

impl InputSemantics {
    pub fn validate(&self) -> Result<(), DefinitionError> {
        if self.coordinate_axes == 0 {
            return Err(DefinitionError::new(
                "model coordinates require at least one axis",
            ));
        }
        Ok(())
    }
}

pub fn checked_product(dimensions: &[u64]) -> Result<u64, DefinitionError> {
    dimensions
        .iter()
        .try_fold(1u64, |product, dimension| product.checked_mul(*dimension))
        .ok_or_else(|| DefinitionError::new("model dimensions overflow"))
}

/// How a draft head forms its input row from the target's embedding `e` of
/// the next token and a conditioning hidden row `h` (the target's normalized
/// output row, or the head's own chain feature).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HeadInput {
    /// `combine · [RMS(e)·w_e ‖ RMS(h)·w_h]`, at the target's width.
    Combine {
        embedding_norm: RmsNorm,
        hidden_norm: RmsNorm,
        /// `[hidden, 2·hidden]`.
        combine: WeightDescriptor,
    },
    /// `pre · [e·scale ‖ h]`, into the head's own width.
    Projected {
        /// `[width, 2·hidden]`.
        pre: WeightDescriptor,
        embedding_scale: EmbeddingScale,
    },
}

/// The vocabulary projection, independent of proposal candidate policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VocabularyProjection {
    /// The target's output projection.
    Target,
    /// The head's own table, `[vocabulary, width]`.
    Own { table: WeightDescriptor },
}

/// Model-defined candidate policy for a proposal distribution.
/// This never changes the target's exact readout or acceptance semantics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ProposalReadoutPolicy {
    Full,
    Clustered {
        /// `[clusters, width]` centroid projection.
        centroids: WeightDescriptor,
        /// Cluster-major permutation of every canonical vocabulary token.
        token_order: Vec<TokenId>,
        selected_clusters: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeadReadout {
    pub projection: VocabularyProjection,
    pub policy: ProposalReadoutPolicy,
}

impl HeadReadout {
    pub fn full(projection: VocabularyProjection) -> Self {
        Self {
            projection,
            policy: ProposalReadoutPolicy::Full,
        }
    }

    pub fn own_table(&self) -> Option<&WeightDescriptor> {
        match &self.projection {
            VocabularyProjection::Target => None,
            VocabularyProjection::Own { table } => Some(table),
        }
    }
}

/// The hidden row a chained step conditions on after the step before it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HeadChain {
    /// The head's normalized output.
    Output,
    /// The head's residual streams before its output normalization/mix.
    Residual,
    /// `post ·` the head's normalized output: `[hidden, width]`.
    Projected { post: WeightDescriptor },
}

/// The attention history a draft head's blocks read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeadHistory {
    /// The head stores its own rows: every committed row enters it, and its
    /// blocks' attention owns or shares history among themselves.
    Own,
    /// The head stores nothing. Every attention source is
    /// `HistoryRows::Shared` with a source naming a sublayer of the *target*
    /// decoder, whose accepted history it reads; a draft is one row per step
    /// at the anchor's position.
    Target,
}

/// The package component a draft head's weights are stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeadComponent {
    /// Embedded in the target artifact.
    Target,
    /// The package's separate draft component.
    Draft,
}

/// One draft head following the target decoder: it forms its input from the
/// embedding of the next token and a hidden row, runs its decoder blocks at
/// its own width and normalizes their output for its vocabulary projection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeadBlock {
    pub residual: ResidualForm,
    pub input: HeadInput,
    pub blocks: Vec<Block>,
    pub output_norm: ExitNorm,
    pub readout: HeadReadout,
    pub chain: HeadChain,
}

impl HeadBlock {
    /// The residual width of the head's blocks.
    pub fn width(&self, decoder: &Decoder) -> u64 {
        match &self.input {
            HeadInput::Combine { .. } => decoder.hidden,
            HeadInput::Projected { pre, .. } => pre.shape.first().copied().unwrap_or(0),
        }
    }
}

/// A draft head (MTP): chained blocks that read the target's embedding and a
/// hidden row and propose the tokens after the anchor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Head {
    pub blocks: Vec<HeadBlock>,
    pub history: HeadHistory,
    pub component: HeadComponent,
}

impl Head {
    /// A residual-chaining head consumes the target's residual streams; an
    /// output-chaining head consumes its normalized output feature.
    pub fn residual_conditioning(&self) -> bool {
        self.blocks
            .first()
            .is_some_and(|block| matches!(block.chain, HeadChain::Residual))
    }

    fn checked_conditioning_width(&self, decoder: &Decoder) -> Result<u64, DefinitionError> {
        if self.residual_conditioning() {
            match &decoder.residual {
                ResidualForm::Single | ResidualForm::BlockAttention { .. } => Ok(decoder.hidden),
                ResidualForm::HyperConnections(form) => decoder
                    .hidden
                    .checked_mul(form.streams)
                    .ok_or_else(|| DefinitionError::new("draft head conditioning width overflows")),
            }
        } else {
            Ok(decoder.hidden)
        }
    }

    pub fn conditioning_width(&self, decoder: &Decoder) -> u64 {
        self.checked_conditioning_width(decoder)
            .expect("validated decoder hyper-connection width fits u64")
    }
    pub fn depth(&self) -> usize {
        self.blocks.len()
    }

    pub fn validate(&self, decoder: &Decoder, coordinate_axes: u8) -> Result<(), DefinitionError> {
        if self.blocks.is_empty() {
            return Err(DefinitionError::new("draft head has no blocks"));
        }
        let combined_hidden = checked_product(&[2, decoder.hidden])?;
        let conditioning_width = self.checked_conditioning_width(decoder)?;
        let projected_input = decoder
            .hidden
            .checked_add(conditioning_width)
            .ok_or_else(|| DefinitionError::new("draft head input width overflows"))?;
        for block in &self.blocks {
            if matches!(block.chain, HeadChain::Residual) != self.residual_conditioning() {
                return Err(DefinitionError::new(
                    "head blocks must preserve their conditioning representation",
                ));
            }
            let width = block.width(decoder);
            match &block.input {
                HeadInput::Combine {
                    embedding_norm,
                    hidden_norm,
                    combine,
                } => {
                    decoder::validate_rms(embedding_norm, decoder.hidden, "draft head norm")?;
                    decoder::validate_rms(hidden_norm, conditioning_width, "draft head norm")?;
                    // `Combine` projects `[norm(e) ‖ norm(h_s)]` per stream, so
                    // `combine` is always `[hidden, 2·hidden]` even when
                    // `hidden_norm` spans multiple hyper-connection streams.
                    expect_shape(
                        combine,
                        &[decoder.hidden, combined_hidden],
                        "draft head input projection",
                    )?;
                }
                HeadInput::Projected { pre, .. } => {
                    if width == 0 {
                        return Err(DefinitionError::new("draft head has no width"));
                    }
                    expect_shape(
                        pre,
                        &[width, projected_input],
                        "draft head input projection",
                    )?;
                }
            }
            if block.blocks.is_empty() {
                return Err(DefinitionError::new("draft head has no decoder blocks"));
            }
            let context = decoder::Context {
                hidden: width,
                vocabulary: decoder.vocabulary,
                coordinate_axes,
                residual: &block.residual,
                per_layer: None,
                shared_sources: match self.history {
                    HeadHistory::Own => None,
                    HeadHistory::Target => Some(&decoder.blocks),
                },
            };
            decoder::validate_blocks(&block.blocks, &context)?;
            decoder::validate_exit_norm(&block.output_norm, &context, "draft head norm")?;
            if let Some(table) = block.readout.own_table() {
                expect_shape(
                    table,
                    &[decoder.vocabulary, width],
                    "draft head readout table",
                )?;
            }
            if let ProposalReadoutPolicy::Clustered {
                centroids,
                token_order,
                selected_clusters,
                ..
            } = &block.readout.policy
            {
                let clusters = centroids.shape.first().copied().unwrap_or(0);
                if clusters == 0
                    || *selected_clusters == 0
                    || *selected_clusters > clusters
                    || decoder.vocabulary % clusters != 0
                {
                    return Err(DefinitionError::new(
                        "invalid proposal readout cluster geometry",
                    ));
                }
                expect_shape(centroids, &[clusters, width], "proposal readout centroids")?;
                if token_order.len() as u64 != decoder.vocabulary {
                    return Err(DefinitionError::new(
                        "proposal readout ordering must cover the vocabulary",
                    ));
                }
                let mut seen = vec![false; token_order.len()];
                for token in token_order {
                    let Some(entry) = seen.get_mut(token.0 as usize) else {
                        return Err(DefinitionError::new(
                            "proposal readout ordering has a noncanonical token",
                        ));
                    };
                    if std::mem::replace(entry, true) {
                        return Err(DefinitionError::new(
                            "proposal readout ordering repeats a token",
                        ));
                    }
                }
            }
            match &block.chain {
                HeadChain::Residual
                    if block.residual != decoder.residual || width != decoder.hidden =>
                {
                    return Err(DefinitionError::new(
                        "a residual-chaining head must preserve the target's residual form",
                    ));
                }
                HeadChain::Residual => {}
                HeadChain::Output if width != decoder.hidden => {
                    return Err(DefinitionError::new(
                        "a draft head of its own width chains through a projection",
                    ));
                }
                HeadChain::Output => {}
                HeadChain::Projected { post } => {
                    expect_shape(
                        post,
                        &[decoder.hidden, width],
                        "draft head chain projection",
                    )?;
                }
            }
            if matches!(block.readout.projection, VocabularyProjection::Target)
                && width != decoder.hidden
            {
                return Err(DefinitionError::new(
                    "a draft head of its own width reads out through its own table",
                ));
            }
        }
        Ok(())
    }
}

/// A stored tensor whose `rows` (elements of a vector) a weight appends
/// (`ImportTransform::AppendRows`), under its stored grid of block scales
/// where the weight's rows are under one.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RowPart {
    pub tensor: String,
    pub rows: u64,
    pub grid: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowRange {
    pub start: u64,
    pub rows: u64,
}

/// Shared numerical description assembled by a model-family adapter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelDefinition {
    pub family: FamilyId,
    pub artifact_identity: PackageIdentity,
    pub inputs: InputSemantics,
    pub decoder: Decoder,
    pub head: Option<Head>,
    /// Boxed: three fifths of a definition's bytes, which every plan,
    /// program and assessment holding a definition by value would carry
    /// for a model without it too.
    pub vision: Option<Box<VisionDescription>>,
    /// The package's separate draft component.
    pub draft: Option<DraftDefinition>,
}

impl ModelDefinition {
    pub fn validate(&self) -> Result<(), DefinitionError> {
        if self.family.0.is_empty() {
            return Err(DefinitionError::new("model family identity is empty"));
        }
        self.inputs.validate()?;
        self.decoder.validate(self.inputs.coordinate_axes)?;
        if let Some(head) = &self.head {
            head.validate(&self.decoder, self.inputs.coordinate_axes)?;
        }
        if let Some(vision) = &self.vision {
            vision.validate()?;
            if vision.output_hidden != self.decoder.hidden {
                return Err(DefinitionError::new(
                    "image features must have the decoder's width",
                ));
            }
        }
        if let Some(draft) = &self.draft {
            draft.validate(&self.decoder, self.inputs.coordinate_axes)?;
        }
        Ok(())
    }

    /// The deferred forms (plan §9) this definition uses, in model order.
    /// An executor rejects a definition that uses any.
    pub fn deferred_forms(&self) -> Vec<DeferredForm> {
        let mut forms = Vec::new();
        self.decoder.deferred_forms(&mut forms);
        if let Some(draft) = &self.draft {
            decoder::blocks_deferred_forms(&draft.blocks, &mut forms);
        }
        if let Some(head) = &self.head {
            for block in &head.blocks {
                decoder::blocks_deferred_forms(&block.blocks, &mut forms);
            }
        }
        forms
    }
}

pub(crate) fn expect_shape(
    descriptor: &WeightDescriptor,
    expected: &[u64],
    role: &str,
) -> Result<(), DefinitionError> {
    if descriptor.shape != expected {
        return Err(DefinitionError::new(format!(
            "invalid {role} shape for {:?}",
            descriptor.name
        )));
    }
    checked_product(expected)?;
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DefinitionError(String);

impl DefinitionError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for DefinitionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl error::Error for DefinitionError {}
