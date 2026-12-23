//! Exact import-time operations on stored tensors (model-family plan §2.3).
//!
//! A family names them in `WeightDescriptor::transforms`. They run on the
//! host over the stored bytes before the ordinary dense or repack import, so
//! the device importers only ever see a plain tensor of the logical shape.
//! Row operations move whole encoded rows and are exact for every encoding;
//! a scale multiplies F32 values once in F32. A second-level scale
//! (`ScaleByTensor`) leaves the stored bytes as they are: it becomes resident
//! beside the weight (`WeightPlan::scale`) and entries apply it to their F32
//! accumulator. A grid of block scales (`ScaleBlocks`) is the source's
//! second plane: every later transform moves its rows with the rows of
//! codes they scale, and the source's bytes are planar as the file stores
//! them, each matrix's codes then its grid (`seismic::GgufScales::Grid`). A
//! weight stored in parts (`AppendRows`) appends each part's rows, each under
//! its own grid, next.

use crate::residency::Stored;
use perchcore_family_contracts::{
    ImportTransform, ProgressiveCodeDepth, ProgressivePlane, RowPart, ScaleCodes,
    ScaledActivations, WeightDescriptor,
};
use seismic::{Element, GgufScales, Grid, GridScale, memory::TransientBuffer};

/// Whether the importer can apply `descriptor`'s transforms to a tensor
/// stored as `source` with `stored` shape, making the shape `descriptor`
/// declares: [`admit_transforms`], checked against it.
pub(crate) fn admit(
    descriptor: &WeightDescriptor,
    stored: &[u64],
    source: Element,
) -> Result<Vec<u64>, String> {
    let shape = admit_transforms(descriptor, stored, source)?;
    if shape != descriptor.shape {
        return Err(format!(
            "{:?}: stored shape {stored:?} transforms to {shape:?}, not {:?}",
            descriptor.name, descriptor.shape
        ));
    }
    Ok(shape)
}

/// Whether the importer can apply `descriptor`'s transforms to a tensor
/// stored as `source` with `stored` shape (whatever shape `descriptor`
/// declares), and the logical shape they produce. Checked at plan time, so
/// an unsupported transform makes the model's plan fail rather than its
/// load.
pub(crate) fn admit_transforms(
    descriptor: &WeightDescriptor,
    stored: &[u64],
    source: Element,
) -> Result<Vec<u64>, String> {
    let dense = source.dtype().is_some();
    // Under a grid a row of its scales scales this many rows of codes.
    let tile_rows = grid(descriptor).map_or(1, |(_, grid)| grid.tile[0]);
    let mut shape = stored.to_vec();
    for (index, transform) in descriptor.transforms.iter().enumerate() {
        match transform {
            ImportTransform::ScaleBlocks { tensor, .. } if index != 0 => {
                return Err(format!(
                    "{:?}: scale grid {tensor:?} scales the tensor as stored, so it is its \
                     first transform",
                    descriptor.name
                ));
            }
            // The grid's rows move with the rows of codes they scale.
            ImportTransform::Rows(range)
                if !(range.start.is_multiple_of(tile_rows) && range.rows.is_multiple_of(tile_rows)) =>
            {
                return Err(format!(
                    "{:?}: rows {}..{} do not start and end on its scale grid's tiles of \
                     {tile_rows} rows",
                    descriptor.name,
                    range.start,
                    range.start + range.rows
                ));
            }
            // Each part's grid follows the grid before it, so the rows before
            // and in every part are whole tile rows.
            ImportTransform::AppendRows { parts }
                if shape.len() >= 2
                    && !std::iter::once(shape[shape.len() - 2])
                        .chain(parts.iter().map(|part| part.rows))
                        .all(|rows| rows.is_multiple_of(tile_rows)) =>
            {
                return Err(format!(
                    "{:?}: the rows {}, then {:?}, of its stored parts are not whole tiles of \
                     {tile_rows} rows of its scale grid",
                    descriptor.name,
                    shape[shape.len() - 2],
                    parts.iter().map(|part| part.rows).collect::<Vec<_>>()
                ));
            }
            ImportTransform::PermuteRows { .. } if tile_rows != 1 => {
                return Err(format!(
                    "{:?}: its rows share scales in tiles of {tile_rows} rows, so they cannot be \
                     permuted",
                    descriptor.name
                ));
            }
            ImportTransform::Rows(_)
            | ImportTransform::PermuteRows { .. }
            | ImportTransform::AppendRows { .. }
                if shape.len() == 1 && !dense =>
            {
                return Err(format!(
                    "{:?}: element rows of a packed vector cannot be selected",
                    descriptor.name
                ));
            }
            ImportTransform::MergeTrailingAxes if !dense || descriptor.transforms.len() != 1 => {
                return Err(format!(
                    "{:?}: trailing axes merge only in dense storage, as the weight's only \
                     transform",
                    descriptor.name
                ));
            }
            ImportTransform::Scale { .. } if source != Element::f32() => {
                return Err(format!(
                    "{:?}: a scale is exact only on F32 storage, not {}",
                    descriptor.name,
                    source.name()
                ));
            }
            ImportTransform::ScaleByTensor { tensor, .. }
            | ImportTransform::ScaleBlocks { tensor, .. }
                if descriptor
                    .transforms
                    .iter()
                    .filter(|other| {
                        matches!(
                            other,
                            ImportTransform::Flatten
                                | ImportTransform::ScaleByTensor { .. }
                                | ImportTransform::ScaleBlocks { .. }
                        )
                    })
                    .count()
                    > 1 =>
            {
                return Err(format!(
                    "{:?}: companion scale tensor {tensor:?} must be the weight's only scale \
                     of its matrices",
                    descriptor.name
                ));
            }
            // A second-level scale multiplies each stored matrix of a stack;
            // merged, a stack of several has no matrices left to scale.
            ImportTransform::MergeLeadingAxes
                if stored.iter().rev().skip(2).product::<u64>() > 1
                    && descriptor
                        .transforms
                        .iter()
                        .any(|other| matches!(other, ImportTransform::ScaleByTensor { .. })) =>
            {
                return Err(format!(
                    "{:?}: a stack of matrices scaled one by one cannot merge into one matrix",
                    descriptor.name
                ));
            }
            ImportTransform::Progressive { .. } => {
                if placement(descriptor, stored, source)?.is_none() {
                    return Err(format!(
                        "{:?}: a progressive plane must be its descriptor's only transform",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::Shortlist => {
                if !descriptor.is_shortlist() || !crate::shortlist::admits_matrix(source, &shape) {
                    return Err(format!(
                        "{:?}: a shortlist projection must be its descriptor's only transform \
                         or follow a single row slice on a decodable 64-aligned matrix",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::DraftQ4_0 => {
                if !descriptor.is_draft_q4_0() || !crate::shortlist::admits_draft_q4_0(source, stored) {
                    return Err(format!(
                        "{:?}: a draft q4_0 weight must be its descriptor's only transform on a decodable 32-aligned 2D/3D tensor",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::DraftQ8_0 => {
                if !descriptor.is_draft_q8_0() || !crate::shortlist::admits_draft_q8_0(source, stored) {
                    return Err(format!(
                        "{:?}: a draft q8_0 weight must be its descriptor's only transform on a dense 32-aligned 2D/3D tensor",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::SphericalResidualSkip => {
                if !dense
                    || shape.len() != 1
                    || !matches!(
                        descriptor.transforms.as_slice(),
                        [ImportTransform::SphericalResidualSkip]
                            | [ImportTransform::Flatten, ImportTransform::SphericalResidualSkip]
                    )
                {
                    return Err(format!(
                        "{:?}: spherical residual skip requires a 1D dense vector as the weight's only transform (optionally after Flatten)",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::MultiplyBySigmoid { .. } => {
                if !dense
                    || shape.len() != 1
                    || !matches!(
                        descriptor.transforms.as_slice(),
                        [ImportTransform::MultiplyBySigmoid { .. }]
                            | [ImportTransform::Flatten, ImportTransform::MultiplyBySigmoid { .. }]
                    )
                {
                    return Err(format!(
                        "{:?}: multiply-by-sigmoid requires a 1D dense vector as the weight's only transform (optionally after Flatten)",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::SigmoidScale { .. } => {
                if !dense
                    || shape.len() != 1
                    || !matches!(
                        descriptor.transforms.as_slice(),
                        [ImportTransform::SigmoidScale { .. }]
                            | [ImportTransform::Flatten, ImportTransform::SigmoidScale { .. }]
                    )
                {
                    return Err(format!(
                        "{:?}: sigmoid scale requires a 1D dense vector as the weight's only transform (optionally after Flatten)",
                        descriptor.name
                    ));
                }
            }
            ImportTransform::DiagonalRetention { .. } => {
                if !dense
                    || shape.len() != 1
                    || !matches!(
                        descriptor.transforms.as_slice(),
                        [ImportTransform::DiagonalRetention { .. }]
                            | [ImportTransform::Flatten, ImportTransform::DiagonalRetention { .. }]
                    )
                {
                    return Err(format!(
                        "{:?}: diagonal retention requires a 1D dense vector as the weight's only transform (optionally after Flatten)",
                        descriptor.name
                    ));
                }
            }
            _ => {}
        }
        // The shape after this transform: its prefix's, which also checks
        // where in the order it stands.
        shape = WeightDescriptor {
            transforms: descriptor.transforms[..=index].to_vec(),
            ..descriptor.clone()
        }
        .transformed_shape(stored)
        .map_err(|error| error.to_string())?;
    }
    Ok(shape)
}

/// The progressive placement at `depth` of a tensor stored as `source` with
/// `stored` shape: the one admission of a progressive matrix. `None` unless
/// it is a matrix whose columns are nonzero and fit `u32`, and whose rows
/// are whole packets of codes of `depth` that every plane's placement
/// places ([`Placement::of`](crate::progressive::Placement::of)).
pub(crate) fn progressive_matrix(
    depth: ProgressiveCodeDepth,
    stored: &[u64],
    source: Element,
) -> Option<crate::progressive::Placement> {
    let [_, columns] = stored else {
        return None;
    };
    let columns = std::num::NonZeroU32::new(u32::try_from(*columns).ok()?)?;
    crate::progressive::Placement::of(depth, source, columns)
}

/// The progressive plane `descriptor` places
/// ([`WeightDescriptor::progressive`]) of a matrix stored as `source` with
/// `stored` shape, and its placement, if it places one, as
/// [`admit_transforms`] admits it at plan time.
pub(crate) fn placement(
    descriptor: &WeightDescriptor,
    stored: &[u64],
    source: Element,
) -> Result<Option<(ProgressivePlane, crate::progressive::Placement)>, String> {
    let Some((plane, depth)) = descriptor.progressive() else {
        return Ok(None);
    };
    let placement = progressive_matrix(depth, stored, source).ok_or_else(|| {
        format!(
            "{:?}: a progressive plane must place a matrix (columns nonzero and within \
             u32) of whole packets of codes of its depth, whose placed rows' bit \
             positions are within u32",
            descriptor.name
        )
    })?;
    Ok(Some((plane, placement)))
}

/// The stored bytes of one part a weight appends
/// (`ImportTransform::AppendRows`): its own, and its grid's of block scales
/// where it is under one.
pub(crate) struct PartBytes {
    pub bytes: TransientBuffer,
    pub grid: Option<TransientBuffer>,
}

/// The logical source bytes of a tensor with `stored` shape, after
/// `descriptor`'s transforms (admitted by [`admit`]); `grid` is the stored
/// bytes of its grid of block scales, where it has one, and the result then
/// planar: each matrix's codes, then its grid ([`Planes::planar`]).
/// `parts` are those of the parts it appends, in order.
pub(crate) fn apply(
    descriptor: &WeightDescriptor,
    stored: &[u64],
    bytes: TransientBuffer,
    grid: Option<TransientBuffer>,
    parts: &[PartBytes],
) -> Result<TransientBuffer, String> {
    let mut shape = stored.to_vec();
    let mut planes = Planes { own: bytes, grid: None };
    let mut grid = grid;
    let mut scale_codes = None;
    for transform in &descriptor.transforms {
        match transform {
            ImportTransform::AppendRows { parts: appended } => {
                if appended.len() != parts.len() {
                    return Err(format!(
                        "{:?}: {} parts read for {} appended",
                        descriptor.name,
                        parts.len(),
                        appended.len()
                    ));
                }
                let axis = shape.len().saturating_sub(2);
                // A part's codes follow the codes before them, its grid the
                // grid before it: whole tile rows each (`admit`).
                for (RowPart { rows, .. }, part) in appended.iter().zip(parts) {
                    planes
                        .own
                        .extend_from_slice(&part.bytes)
                        .map_err(|error| format!("{:?}: append part bytes: {error}", descriptor.name))?;
                    match (&mut planes.grid, &part.grid, scale_codes) {
                        (Some((grid, _)), Some(added), Some(codes)) => {
                            check_scales(codes, added)?;
                            grid.extend_from_slice(added).map_err(|error| {
                                format!("{:?}: append part grid: {error}", descriptor.name)
                            })?;
                        }
                        (None, None, _) => {}
                        _ => unreachable!("an admitted part is under a grid exactly when its tensor is"),
                    }
                    shape[axis] += rows;
                }
            }
            ImportTransform::ScaleBlocks { tile, codes, .. } => {
                let grid = grid
                    .take()
                    .expect("a weight under a scale grid is stored with it");
                check_scales(*codes, &grid)?;
                scale_codes = Some(*codes);
                planes.grid = Some((grid, to_usize(tile[0])?));
            }
            ImportTransform::Rows(range) => {
                let rows = RowLayout::of(&shape)?;
                let (start, count) = (to_usize(range.start)?, to_usize(range.rows)?);
                for (plane, per) in planes.each() {
                    *plane = rows.select(plane, per, start, count)?;
                }
                *shape
                    .iter_mut()
                    .rev()
                    .nth(rows.axis_from_end)
                    .expect("the row axis exists") = range.rows;
            }
            ImportTransform::PermuteRows { order } => {
                let rows = RowLayout::of(&shape)?;
                let order = order.iter().map(|&row| to_usize(row)).collect::<Result<Vec<_>, _>>()?;
                for (plane, per) in planes.each() {
                    assert_eq!(per, 1, "an admitted permutation moves rows of their own scales");
                    *plane = rows.permute(plane, &order)?;
                }
            }
            ImportTransform::Flatten => shape = vec![shape.iter().product()],
            ImportTransform::MergeTrailingAxes => {
                let (rows, rest) =
                    shape.split_first().expect("admission holds a merged tensor to rank 3 or more");
                shape = vec![*rows, rest.iter().product()];
            }
            ImportTransform::MergeLeadingAxes => {
                let (columns, leading) =
                    shape.split_last().expect("admission holds a merged stack to a matrix or more");
                shape = vec![leading.iter().product(), *columns];
            }
            ImportTransform::Scale { factor } => {
                let factor = *factor as f32;
                for word in planes.own.chunks_exact_mut(4) {
                    let value = f32::from_le_bytes(word.try_into().expect("four bytes"));
                    word.copy_from_slice(&(value * factor).to_le_bytes());
                }
            }
            // Resident beside the weight, not applied to its bytes.
            ImportTransform::ScaleByTensor { .. } => {}
            ImportTransform::Progressive { .. } => {
                return Err(format!(
                    "{:?}: a progressive plane is placed by `upload_bytes`",
                    descriptor.name
                ));
            }
            ImportTransform::Shortlist | ImportTransform::DraftQ4_0 | ImportTransform::DraftQ8_0 => {
                return Err(format!(
                    "{:?}: a quantized draft weight is quantized by `upload_bytes`",
                    descriptor.name
                ));
            }
            ImportTransform::SphericalResidualSkip
            | ImportTransform::MultiplyBySigmoid { .. }
            | ImportTransform::SigmoidScale { .. }
            | ImportTransform::DiagonalRetention { .. } => {
                return Err(format!(
                    "{:?}: host elementwise transform is computed by `upload_bytes`",
                    descriptor.name
                ));
            }
        }
    }
    planes.planar(&shape)
}

/// Whether the F32 scales of `grid` (`codes`) are ones the engine reads
/// ([`f32_scale`]); an E8M0 scale is any byte.
fn check_scales(codes: ScaleCodes, grid: &[u8]) -> Result<(), String> {
    if codes == ScaleCodes::F32 {
        for (at, value) in grid.chunks_exact(4).enumerate() {
            f32_scale(f32::from_le_bytes(value.try_into().expect("four bytes")))
                .map_err(|reason| format!("scale {at} of the grid: {reason}"))?;
        }
    }
    Ok(())
}

/// A tensor's bytes as [`apply`] moves them: its own, and under a grid of
/// block scales the grid's, each of whose rows scales a tile's rows of the
/// tensor (the count beside it).
struct Planes {
    own: TransientBuffer,
    grid: Option<(TransientBuffer, usize)>,
}

impl Planes {
    /// Each plane, with the rows of the tensor each of its rows covers.
    fn each(&mut self) -> impl Iterator<Item = (&mut TransientBuffer, usize)> {
        std::iter::once((&mut self.own, 1))
            .chain(self.grid.as_mut().map(|(grid, rows)| (grid, *rows)))
    }

    /// The bytes of the tensor of `shape`: its own, or under a grid planar,
    /// as the source lays them (`seismic::GgufScales::Grid`): each matrix's
    /// (every axis before the last two counts matrices) codes, then its
    /// grid.
    fn planar(self, shape: &[u64]) -> Result<TransientBuffer, String> {
        let Some((grid, _)) = self.grid else {
            return Ok(self.own);
        };
        if self.own.is_empty() && grid.is_empty() {
            return Ok(TransientBuffer::new());
        }
        let matrices = shape[..shape.len().saturating_sub(2)].iter().product::<u64>() as usize;
        let (codes, scales) = (self.own.len() / matrices, grid.len() / matrices);
        assert!(
            self.own.len() == codes * matrices && grid.len() == scales * matrices,
            "a stack's codes and grid are its matrices'"
        );
        let total = self
            .own
            .len()
            .checked_add(grid.len())
            .ok_or("planar output byte length overflows usize")?;
        let mut out = TransientBuffer::zeroed(total)
            .map_err(|error| format!("planar output buffer of {total} bytes: {error}"))?;
        let stride = codes + scales;
        for (index, (c, g)) in self
            .own
            .chunks_exact(codes)
            .zip(grid.chunks_exact(scales))
            .enumerate()
        {
            let base = index * stride;
            out[base..base + codes].copy_from_slice(c);
            out[base + codes..base + stride].copy_from_slice(g);
        }
        Ok(out)
    }
}

/// The bytes the importer uploads for `plan`'s weight, `bytes` the stored
/// range of `stored` (its grid's and parts' ranges it reads itself): the
/// transformed bytes in the plan's upload representation. A packed weight
/// whose upload differs from its source is dequantized exactly to F32; a
/// progressive plane is placed from the codes of the stored rows
/// ([`placement`]).
pub(crate) fn upload_bytes(
    plan: &crate::WeightPlan,
    stored: &Stored,
    bytes: TransientBuffer,
) -> Result<TransientBuffer, String> {
    let shape = stored.shape();
    if let Some((plane, placement)) = placement(&plan.descriptor, shape, plan.source)? {
        return crate::progressive::plane(plane, &placement, &bytes);
    }
    if plan.descriptor.is_shortlist() {
        return upload_shortlist_bytes(&plan.descriptor, shape, plan.source, &bytes);
    }
    if plan.descriptor.is_draft_q4_0() {
        return crate::shortlist::quantize_q4_0(plan.source, shape, &bytes);
    }
    if plan.descriptor.is_draft_q8_0() {
        return crate::shortlist::quantize_q8_0(plan.source, shape, &bytes);
    }
    match plan.descriptor.transforms.as_slice() {
        [ImportTransform::SphericalResidualSkip]
        | [ImportTransform::Flatten, ImportTransform::SphericalResidualSkip] => {
            let dtype = plan.source.dtype().ok_or_else(|| {
                format!(
                    "{:?}: spherical residual skip requires dense storage, not {}",
                    plan.descriptor.name,
                    plan.source.name()
                )
            })?;
            return transform_spherical_residual_skip(dtype, &bytes);
        }
        [ImportTransform::MultiplyBySigmoid { tensor }]
        | [ImportTransform::Flatten, ImportTransform::MultiplyBySigmoid { tensor }] => {
            let dtype = plan.source.dtype().ok_or_else(|| {
                format!(
                    "{:?}: multiply-by-sigmoid requires dense storage, not {}",
                    plan.descriptor.name,
                    plan.source.name()
                )
            })?;
            let companion = stored.companion().ok_or_else(|| {
                format!(
                    "{:?}: companion sigmoid tensor {tensor:?} was not loaded",
                    plan.descriptor.name
                )
            })?;
            let companion_bytes = companion.read().map_err(|error| error.to_string())?;
            return transform_multiply_by_sigmoid(dtype, &bytes, companion.dtype, &companion_bytes);
        }
        [ImportTransform::SigmoidScale { scale }]
        | [ImportTransform::Flatten, ImportTransform::SigmoidScale { scale }] => {
            let dtype = plan.source.dtype().ok_or_else(|| {
                format!(
                    "{:?}: sigmoid scale requires dense storage, not {}",
                    plan.descriptor.name,
                    plan.source.name()
                )
            })?;
            return transform_sigmoid_scale(dtype, &bytes, *scale);
        }
        [ImportTransform::DiagonalRetention { max_forget }]
        | [ImportTransform::Flatten, ImportTransform::DiagonalRetention { max_forget }] => {
            let dtype = plan.source.dtype().ok_or_else(|| {
                format!(
                    "{:?}: diagonal retention requires dense storage, not {}",
                    plan.descriptor.name,
                    plan.source.name()
                )
            })?;
            return transform_diagonal_retention(dtype, &bytes, *max_forget);
        }
        _ => {}
    }
    let grid = stored
        .grid()
        .map(|grid| grid.read().map_err(|error| error.to_string()))
        .transpose()?;
    let parts = stored
        .parts()
        .iter()
        .map(|part| part.read().map_err(|error| error.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let (descriptor, source, upload) = (&plan.descriptor, plan.source, plan.upload);
    let transformed = apply(descriptor, shape, bytes, grid, &parts)?;
    if upload == source {
        return Ok(transformed);
    }
    dequantize(source, &descriptor.shape, &transformed)
}

/// As [`upload_bytes`], writing directly into caller-owned `dst` (e.g. a
/// unified-memory upload tensor's `shared_address()`) to avoid double-buffering
/// large transformed outputs whenever the transform produces its result into a
/// pre-sized slice.
pub(crate) fn upload_bytes_into(
    plan: &crate::WeightPlan,
    stored: &Stored,
    bytes: TransientBuffer,
    dst: &mut [u8],
) -> Result<(), String> {
    let shape = stored.shape();
    if let Some((plane, placement)) = placement(&plan.descriptor, shape, plan.source)? {
        return crate::progressive::plane_into(plane, &placement, &bytes, dst);
    }
    if plan.descriptor.is_shortlist() {
        return upload_shortlist_bytes_into(&plan.descriptor, shape, plan.source, &bytes, dst);
    }
    if plan.descriptor.is_draft_q4_0() {
        return crate::shortlist::quantize_q4_0_into(plan.source, shape, &bytes, dst);
    }
    if plan.descriptor.is_draft_q8_0() {
        return crate::shortlist::quantize_q8_0_into(plan.source, shape, &bytes, dst);
    }
    if plan.upload != plan.source
        && plan
            .descriptor
            .transforms
            .iter()
            .all(|t| matches!(t, ImportTransform::ScaleByTensor { .. }))
    {
        return dequantize_into(plan.source, &plan.descriptor.shape, &bytes, dst);
    }
    let produced = upload_bytes(plan, stored, bytes)?;
    if dst.len() != produced.len() {
        return Err("transformed source byte length differs from its tensor".into());
    }
    dst.copy_from_slice(&produced);
    Ok(())
}

/// Produce the `gguf_q2_0` upload bytes for a shortlist descriptor (`[Shortlist]`
/// or `[Rows(range), Shortlist]`), slicing the stored matrix zero-copy via
/// [`RowLayout`] before quantizing the resolved logical rows.
fn upload_shortlist_bytes(
    descriptor: &WeightDescriptor,
    stored_shape: &[u64],
    source: Element,
    bytes: &[u8],
) -> Result<TransientBuffer, String> {
    let logical_shape = admit(descriptor, stored_shape, source)?;
    let slice = match descriptor.transforms[..] {
        [ImportTransform::Shortlist] => bytes,
        [ImportTransform::Rows(range), ImportTransform::Shortlist] => {
            let rows = RowLayout::of(stored_shape)?;
            let (start, count) = (to_usize(range.start)?, to_usize(range.rows)?);
            rows.select_matrix_slice(bytes, 1, start, count)
        }
        _ => unreachable!("is_shortlist only admits [Shortlist] or [Rows, Shortlist]"),
    };
    crate::shortlist::quantize(source, &logical_shape, slice)
}

fn upload_shortlist_bytes_into(
    descriptor: &WeightDescriptor,
    stored_shape: &[u64],
    source: Element,
    bytes: &[u8],
    dst: &mut [u8],
) -> Result<(), String> {
    let logical_shape = admit(descriptor, stored_shape, source)?;
    let slice = match descriptor.transforms[..] {
        [ImportTransform::Shortlist] => bytes,
        [ImportTransform::Rows(range), ImportTransform::Shortlist] => {
            let rows = RowLayout::of(stored_shape)?;
            let (start, count) = (to_usize(range.start)?, to_usize(range.rows)?);
            rows.select_matrix_slice(bytes, 1, start, count)
        }
        _ => unreachable!("is_shortlist only admits [Shortlist] or [Rows, Shortlist]"),
    };
    crate::shortlist::quantize_into(source, &logical_shape, slice, dst)
}

/// Where the scales of a weight `descriptor` names are
/// (`seismic::GgufScales`): in its stored tensor's own blocks, or under its
/// grid of block scales.
pub(crate) fn stored_scales(descriptor: &WeightDescriptor) -> GgufScales {
    grid(descriptor).map_or(GgufScales::Own, |(_, grid)| GgufScales::Grid(grid))
}

/// The grid of block scales of `codes` tiling a matrix by `tile`: the one
/// map from a family's grid (`ImportTransform::ScaleBlocks`) to the
/// registry's (`seismic::Grid`), whose source a weight under it is read as
/// when the registry registers one.
pub(crate) fn scale_grid(codes: ScaleCodes, tile: [u64; 2]) -> Grid {
    let scale = match codes {
        ScaleCodes::Ue8m0 => GridScale::E8m0,
        ScaleCodes::F32 => GridScale::F32,
    };
    Grid { scale, tile }
}

/// The parts whose rows `descriptor` appends (`ImportTransform::AppendRows`),
/// in order: none unless it appends some.
pub(crate) fn appended(descriptor: &WeightDescriptor) -> &[RowPart] {
    descriptor
        .transforms
        .iter()
        .find_map(|transform| match transform {
            ImportTransform::AppendRows { parts } => Some(&parts[..]),
            _ => None,
        })
        .unwrap_or(&[])
}

/// The shape a part `descriptor` appends, stored with `stored` shape, has
/// as it is read: through the transforms before `AppendRows`, as the
/// tensor's own.
pub(crate) fn read_part(descriptor: &WeightDescriptor, stored: &[u64]) -> Result<Vec<u64>, String> {
    let before = descriptor
        .transforms
        .iter()
        .take_while(|transform| !matches!(transform, ImportTransform::AppendRows { .. }))
        .cloned()
        .collect();
    WeightDescriptor { transforms: before, ..descriptor.clone() }
        .transformed_shape(stored)
        .map_err(|error| error.to_string())
}

/// The stored grid of block scales `descriptor` names
/// (`ImportTransform::ScaleBlocks`), with what it is ([`scale_grid`]), when
/// it has one (at most one, [`admit`]).
pub(crate) fn grid(descriptor: &WeightDescriptor) -> Option<(&str, Grid)> {
    descriptor
        .transforms
        .iter()
        .find_map(|transform| match transform {
            ImportTransform::ScaleBlocks {
                tensor,
                tile,
                codes,
                ..
            } => Some((tensor.as_str(), scale_grid(*codes, *tile))),
            _ => None,
        })
}

/// The stored tensors one row of `descriptor`'s matrix is read from, in the
/// order [`assemble_row`] takes their ranges: its own tensor, then its grid
/// of block scales where it has one (the importer's two inputs, `Stored`).
pub(crate) fn row_tensors(descriptor: &WeightDescriptor) -> Vec<&str> {
    std::iter::once(descriptor.name.as_str())
        .chain(grid(descriptor).map(|(name, _)| name))
        .collect()
}

/// One row of `width` values of `descriptor`'s matrix as its source holds
/// it, from `ranges`, that row's range of each of its [`row_tensors`] in
/// order: the importer's own transforms ([`apply`]) over a `[1, width]`
/// matrix, under a grid planar (the row's codes, then its row of the grid).
/// The plan admitted only transforms that act within a row, so a row's
/// ranges are its whole input.
pub(crate) fn assemble_row(
    descriptor: &WeightDescriptor,
    width: u64,
    ranges: &[&[u8]],
) -> Result<Vec<u8>, String> {
    let [own, grid @ ..] = ranges else {
        return Err(format!("{:?}: a row is read from no range", descriptor.name));
    };
    if ranges.len() != row_tensors(descriptor).len() {
        return Err(format!(
            "{:?}: {} ranges of a row read from {} tensors",
            descriptor.name,
            ranges.len(),
            row_tensors(descriptor).len()
        ));
    }
    // A stored table appends no parts (`push_stored_table`).
    let own = TransientBuffer::from_slice(own)
        .map_err(|error| format!("{:?}: row bytes: {error}", descriptor.name))?;
    let grid = grid
        .first()
        .copied()
        .map(|g| {
            TransientBuffer::from_slice(g)
                .map_err(|error| format!("{:?}: row grid: {error}", descriptor.name))
        })
        .transpose()?;
    apply(descriptor, &[1, width], own, grid, &[]).map(TransientBuffer::into_vec)
}

/// Whether `scale`, an F32 block scale (`ScaleCodes::F32`), is one the
/// engine reads: finite, and zero or of magnitude at least 2^-117. A
/// value is the code times its scale, one F32 product (`fp8g128`), which
/// every decoder forms exactly; the bound keeps every nonzero product, at
/// least `2^-117 · 2^-9` (E4M3's least value), an F32 normal, which a
/// device that flushes subnormals keeps too. A checkpoint's scales are
/// amax / 448, far above it.
fn f32_scale(scale: f32) -> Result<(), String> {
    // 2^-117: biased exponent 127 - 117, no mantissa.
    const LEAST: f32 = f32::from_bits((127 - 117) << 23);
    if !scale.is_finite() {
        return Err(format!("{scale} is not finite"));
    }
    if scale != 0.0 && scale.abs() < LEAST {
        return Err(format!(
            "{scale:e} is below 2^-117, where a code's value under it can be an F32 subnormal"
        ));
    }
    Ok(())
}

/// Whether `descriptor`'s host transform outputs F32 values regardless of its
/// stored dense dtype (`SphericalResidualSkip` or `MultiplyBySigmoid`).
pub(crate) fn produces_f32(descriptor: &WeightDescriptor) -> bool {
    matches!(
        descriptor.transforms.as_slice(),
        [ImportTransform::SphericalResidualSkip]
            | [ImportTransform::Flatten, ImportTransform::SphericalResidualSkip]
            | [ImportTransform::MultiplyBySigmoid { .. }]
            | [ImportTransform::Flatten, ImportTransform::MultiplyBySigmoid { .. }]
            | [ImportTransform::SigmoidScale { .. }]
            | [ImportTransform::Flatten, ImportTransform::SigmoidScale { .. }]
            | [ImportTransform::DiagonalRetention { .. }]
            | [ImportTransform::Flatten, ImportTransform::DiagonalRetention { .. }]
    )
}

/// The stored companion tensor whose sigmoid scales `descriptor`
/// (`ImportTransform::MultiplyBySigmoid`), when it has one.
pub(crate) fn companion_sigmoid(descriptor: &WeightDescriptor) -> Option<&str> {
    match descriptor.transforms.as_slice() {
        [ImportTransform::MultiplyBySigmoid { tensor }]
        | [ImportTransform::Flatten, ImportTransform::MultiplyBySigmoid { tensor }] => {
            Some(tensor.as_str())
        }
        _ => None,
    }
}

/// Decode a dense F32/F16/BF16 byte slice into exact F64 values.
fn decode_dense_f64(dtype: seismic::DType, bytes: &[u8]) -> Result<Vec<f64>, String> {
    match dtype {
        seismic::DType::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err("F32 vector byte length is not a multiple of 4".into());
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|word| f64::from(f32::from_le_bytes(word.try_into().expect("four bytes"))))
                .collect())
        }
        seismic::DType::F16 | seismic::DType::BF16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(format!("{dtype:?} vector byte length is not a multiple of 2"));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|word| {
                    let bits = u16::from_le_bytes(word.try_into().expect("two bytes"));
                    seismic::exact_f64(dtype, u32::from(bits))
                })
                .collect())
        }
        other => Err(format!("unsupported dense floating dtype {other:?}")),
    }
}

/// Map each element `g` of a dense 1D vector to `sqrt(1 - sigmoid(g)^2)` in
/// F64, stably avoiding cancellation for large positive `g`, rounded to F32.
fn transform_spherical_residual_skip(
    dtype: seismic::DType,
    bytes: &[u8],
) -> Result<TransientBuffer, String> {
    let values = decode_dense_f64(dtype, bytes)?;
    let mut out = TransientBuffer::with_capacity(values.len() * 4)
        .map_err(|error| format!("spherical residual skip output buffer: {error}"))?;
    for g in values {
        let s = 1.0 / (1.0 + (-g).exp());
        let r = if g < 1.0 {
            (1.0 - s * s).sqrt()
        } else {
            s * (2.0 * (-g).exp() + (-2.0 * g).exp()).sqrt()
        };
        out.extend_from_slice(&(r as f32).to_le_bytes())
            .map_err(|error| format!("spherical residual skip output buffer: {error}"))?;
    }
    Ok(out)
}

/// Map each element `x` of a dense 1D vector to `scale * sigmoid(x)` in F64,
/// rounded to F32.
fn transform_sigmoid_scale(
    dtype: seismic::DType,
    bytes: &[u8],
    scale: f64,
) -> Result<TransientBuffer, String> {
    let values = decode_dense_f64(dtype, bytes)?;
    let mut out = TransientBuffer::with_capacity(values.len() * 4)
        .map_err(|error| format!("sigmoid scale output buffer: {error}"))?;
    for x in values {
        let y = scale / (1.0 + (-x).exp());
        out.extend_from_slice(&(y as f32).to_le_bytes())
            .map_err(|error| format!("sigmoid scale output buffer: {error}"))?;
    }
    Ok(out)
}

/// Map a dense 1D vector `[s]` of retention logits to the `[s, s]` diagonal
/// F32 matrix `diag(1 - max_forget * sigmoid(-x))`.
fn transform_diagonal_retention(
    dtype: seismic::DType,
    bytes: &[u8],
    max_forget: f64,
) -> Result<TransientBuffer, String> {
    let values = decode_dense_f64(dtype, bytes)?;
    let s = values.len();
    let total = s
        .checked_mul(s)
        .and_then(|n| n.checked_mul(4))
        .ok_or("diagonal retention output byte length overflows usize")?;
    let mut out = TransientBuffer::zeroed(total)
        .map_err(|error| format!("diagonal retention output buffer: {error}"))?;
    for (i, x) in values.into_iter().enumerate() {
        let diag = (1.0 - max_forget / (1.0 + x.exp())) as f32;
        let offset = (i * s + i) * 4;
        out[offset..offset + 4].copy_from_slice(&diag.to_le_bytes());
    }
    Ok(out)
}

/// Multiply each element `w` of a dense 1D vector by `sigmoid(g)` from a
/// companion dense 1D vector in F64, rounded to F32.
fn transform_multiply_by_sigmoid(
    dtype: seismic::DType,
    bytes: &[u8],
    companion_dtype: seismic::DType,
    companion_bytes: &[u8],
) -> Result<TransientBuffer, String> {
    let weights = decode_dense_f64(dtype, bytes)?;
    let gates = decode_dense_f64(companion_dtype, companion_bytes)?;
    if weights.len() != gates.len() {
        return Err(format!(
            "multiply-by-sigmoid length mismatch: weight has {} elements, gate has {}",
            weights.len(),
            gates.len()
        ));
    }
    let mut out = TransientBuffer::with_capacity(weights.len() * 4)
        .map_err(|error| format!("multiply-by-sigmoid output buffer: {error}"))?;
    for (w, g) in weights.into_iter().zip(gates) {
        let s = 1.0 / (1.0 + (-g).exp());
        out.extend_from_slice(&((w * s) as f32).to_le_bytes())
            .map_err(|error| format!("multiply-by-sigmoid output buffer: {error}"))?;
    }
    Ok(out)
}

/// The stored tensor holding `descriptor`'s second-level scale, when it has
/// one (at most one, [`admit`]).
pub(crate) fn scale_tensor(descriptor: &WeightDescriptor) -> Option<&str> {
    descriptor
        .transforms
        .iter()
        .find_map(|transform| match transform {
            ImportTransform::ScaleByTensor { tensor, .. } => Some(tensor.as_str()),
            _ => None,
        })
}

/// The activations `descriptor`'s products take: its companion scale's
/// (`ScaleByTensor` or `ScaleBlocks`), or the rounded activation without one.
pub(crate) fn scaled_activations(descriptor: &WeightDescriptor) -> ScaledActivations {
    descriptor
        .transforms
        .iter()
        .find_map(|transform| match transform {
            ImportTransform::ScaleByTensor { activations, .. }
            | ImportTransform::ScaleBlocks { activations, .. } => Some(*activations),
            _ => None,
        })
        .unwrap_or(ScaledActivations::Rounded)
}

/// How a tensor's rows divide into matrices, which its row transforms
/// address.
struct RowLayout {
    /// Matrices of a stack (1 for a matrix or vector).
    matrices: usize,
    /// Rows of each matrix.
    rows: usize,
    /// The row axis counted from the last axis.
    axis_from_end: usize,
}

impl RowLayout {
    fn of(shape: &[u64]) -> Result<Self, String> {
        let (matrices, rows, axis_from_end) = match shape {
            [elements] => (1, *elements, 0),
            [leading @ .., rows, _] => (leading.iter().product(), *rows, 1),
            [] => return Err("a scalar has no rows".into()),
        };
        Ok(Self {
            matrices: to_usize(matrices)?,
            rows: to_usize(rows)?,
            axis_from_end,
        })
    }

    /// The bytes of a row of `plane`, a row of whose covers `per` of the
    /// tensor's rows: its every matrix's rows' bytes, divided evenly.
    fn row_bytes(&self, plane: &[u8], per: usize) -> usize {
        let rows = self.matrices * self.rows / per;
        let bytes = plane.len().checked_div(rows).unwrap_or(0);
        assert_eq!(bytes * rows, plane.len(), "a plane is whole rows");
        bytes
    }

    /// Byte range of rows `start..start + count` of `matrix` within `plane`,
    /// where each row of `plane` covers `per` tensor rows (`admit_transforms`
    /// ensures `start` and `count` are multiples of `per`).
    fn matrix_range(
        &self,
        plane: &[u8],
        per: usize,
        matrix: usize,
        start: usize,
        count: usize,
    ) -> std::ops::Range<usize> {
        assert!(
            start.is_multiple_of(per) && count.is_multiple_of(per),
            "an admitted range of rows starts and ends on a plane's rows"
        );
        let row_bytes = self.row_bytes(plane, per);
        let (rows, start, count) = (self.rows / per, start / per, count / per);
        let first = (matrix * rows + start) * row_bytes;
        first..first + count * row_bytes
    }

    /// Borrow rows `start..start + count` of a single matrix (`self.matrices == 1`)
    /// without copying.
    fn select_matrix_slice<'a>(
        &self,
        plane: &'a [u8],
        per: usize,
        start: usize,
        count: usize,
    ) -> &'a [u8] {
        assert_eq!(self.matrices, 1, "contiguous row slice requires a single matrix");
        &plane[self.matrix_range(plane, per, 0, start, count)]
    }

    /// Rows `start..start + count` of each matrix of `plane`, a row of
    /// whose covers `per` of the tensor's rows, which the range starts and
    /// ends on ([`admit_transforms`]).
    fn select(
        &self,
        plane: &[u8],
        per: usize,
        start: usize,
        count: usize,
    ) -> Result<TransientBuffer, String> {
        let total = self.matrices * (count / per) * self.row_bytes(plane, per);
        let mut selected = TransientBuffer::with_capacity(total)
            .map_err(|error| format!("row selection buffer of {total} bytes: {error}"))?;
        for matrix in 0..self.matrices {
            selected
                .extend_from_slice(&plane[self.matrix_range(plane, per, matrix, start, count)])
                .map_err(|error| format!("row selection buffer: {error}"))?;
        }
        Ok(selected)
    }

    /// `plane`'s rows, each a row of the tensor, each group of
    /// `order.len()` of them in `order`.
    fn permute(&self, plane: &[u8], order: &[usize]) -> Result<TransientBuffer, String> {
        let row_bytes = self.row_bytes(plane, 1);
        let period = order.len();
        let mut permuted = TransientBuffer::with_capacity(plane.len())
            .map_err(|error| format!("row permutation buffer of {} bytes: {error}", plane.len()))?;
        for group in 0..self.matrices * self.rows / period {
            for &stored_row in order {
                let first = (group * period + stored_row) * row_bytes;
                permuted
                    .extend_from_slice(&plane[first..first + row_bytes])
                    .map_err(|error| format!("row permutation buffer: {error}"))?;
            }
        }
        Ok(permuted)
    }
}

fn to_usize(value: u64) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| "tensor extent exceeds the host address range".into())
}

/// The F32 little-endian values of a `shape` tensor stored as `source`
/// (`bytes`): fast native SIMD decode via the registered `rows16` conversion
/// and CPU row-decode components (`Element::decode_f32_bytes_into_host`). Exact:
/// a packed value (a scale times a code, plus optional bias) is an F32 value.
pub(crate) fn dequantize(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
) -> Result<TransientBuffer, String> {
    let elements = crate::planning::elements(shape)
        .and_then(|count| usize::try_from(count).ok())
        .and_then(|count| count.checked_mul(4))
        .ok_or_else(|| format!("dequantize byte length overflows for shape {shape:?}"))?;
    let mut out = TransientBuffer::zeroed(elements)
        .map_err(|error| format!("dequantize output buffer of {elements} bytes: {error}"))?;
    dequantize_into(source, shape, bytes, &mut out)?;
    Ok(out)
}

/// As [`dequantize`], writing directly into caller-owned `out`.
pub(crate) fn dequantize_into(
    source: Element,
    shape: &[u64],
    bytes: &[u8],
    out: &mut [u8],
) -> Result<(), String> {
    source
        .decode_f32_bytes_into_host(shape, bytes, out)
        .ok_or_else(|| {
            format!(
                "{} cannot be dequantized on the host for shape {shape:?}",
                source.name()
            )
        })
}
