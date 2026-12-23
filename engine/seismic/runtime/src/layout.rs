//! The canonical layout of one representation over given extents: the
//! layout host transfers use, plus actual affine result footprints. Both derive
//! from the registry's representation facts in this owner.

use crate::api::kernel::ViewOperation;
use crate::api::TensorError;
use seismic_compiler::errors::ExecutionError;
use seismic_compiler::prepared::ArgumentValue;
use seismic_lang::ids::RepresentationId;
use seismic_lang::reference_math::conversion::canonical_nan;
use seismic_lang::registry::{self, representation_info, RepresentationKind};
use seismic_lang::types::DType;

/// Canonical storage-unit strides and total byte length. Dense storage units
/// are elements; a packed representation's final-axis unit is one packet.
pub(crate) struct Layout {
    pub strides: Vec<u64>,
    pub byte_len: u64,
    pub alignment: u64,
}

/// The canonical representation layout: row-major strides over its storage
/// units and their bytes, both the registry's (`registry::storage_units`,
/// `registry::units_bytes`). A size beyond `u64` is a real allocation
/// failure: no device addresses it.
pub(crate) fn canonical(
    representation: RepresentationId,
    extents: &[u64],
) -> Result<Layout, ExecutionError> {
    let info = representation_info(representation);
    let (units, width) =
        registry::storage_units(representation, extents).ok_or_else(|| match &info.kind {
            RepresentationKind::Packed(_) | RepresentationKind::External(_)
                if extents.is_empty() =>
            {
                ExecutionError::AllocationFailed(format!(
                    "packet representation `{}` requires a packing axis",
                    info.name
                ))
            }
            RepresentationKind::PackedRows(rows)
                if extents.len() < 2 && rows.storage_units(extents).is_none() =>
            {
                ExecutionError::AllocationFailed(format!(
                    "`{}` storage requires rank at least {}",
                    info.name,
                    if rows.tile_rows() > 1 { 2 } else { 1 }
                ))
            }
            _ => unaddressable(info.name, extents),
        })?;
    let byte_len =
        registry::units_bytes(&units, width).ok_or_else(|| unaddressable(info.name, extents))?;
    let alignment = match &info.kind {
        RepresentationKind::Dense(dtype) => u64::from(dtype.bytes()),
        RepresentationKind::Packed(packet) => u64::from(packet.packet_alignment),
        RepresentationKind::External(packet) => u64::from(packet.packet_alignment),
        RepresentationKind::PackedRows(_) => registry::ROW_ALIGNMENT,
    };
    Ok(Layout {
        strides: row_major_strides(&units),
        byte_len,
        alignment,
    })
}

/// Row-major strides over `units`, whose bytes (`registry::units_bytes`)
/// fit: every stride is a suffix of the product they accumulate.
fn row_major_strides(units: &[u64]) -> Vec<u64> {
    let mut strides = vec![0u64; units.len()];
    let mut elements = 1u64;
    for axis in (0..units.len()).rev() {
        strides[axis] = elements;
        elements = elements
            .checked_mul(units[axis])
            .expect("units whose bytes fit have a row-major product that fits");
    }
    strides
}

/// The bits of a 16-bit floating dtype's infinity: above it, a magnitude (`bits & 0x7fff`) is a NaN.
fn half_infinity(dtype: DType) -> u16 {
    match dtype {
        DType::BF16 => 0x7f80,
        DType::F16 => 0x7c00,
        other => unreachable!("{other:?} is not a 16-bit floating dtype"),
    }
}

fn f32_is_nan(bits: u32) -> bool {
    bits & 0x7fff_ffff > 0x7f80_0000
}

/// A scalar result as it leaves the engine: a floating NaN of any sign and payload is the
/// registry's one NaN, as in a tensor's bytes (`canonicalize_in_place`). Other scalars are
/// unchanged.
pub(crate) fn canonical_scalar(value: ArgumentValue) -> ArgumentValue {
    let half = |dtype: DType, bits: u16| {
        if bits & 0x7fff > half_infinity(dtype) {
            canonical_nan(dtype) as u16
        } else {
            bits
        }
    };
    match value {
        ArgumentValue::F32(value) if f32_is_nan(value.to_bits()) => {
            ArgumentValue::F32(f32::from_bits(canonical_nan(DType::F32)))
        }
        ArgumentValue::F16(bits) => ArgumentValue::F16(half(DType::F16, bits)),
        ArgumentValue::BF16(bits) => ArgumentValue::BF16(half(DType::BF16, bits)),
        other => other,
    }
}

/// Every NaN of a dense floating tensor's bytes, of any sign and payload, becomes the registry's one
/// NaN (`canonical_nan`). This is the way out of the engine (`TensorInner::read_with`), so a NaN's
/// bits are unobservable: inside, they are whatever the backend's arithmetic and the host gave.
/// Other representations are left alone. `bytes` is whole elements.
pub(crate) fn canonicalize_in_place(representation: RepresentationId, bytes: &mut [u8]) {
    let &RepresentationKind::Dense(dtype) = &representation_info(representation).kind else {
        return;
    };
    match dtype {
        DType::F32 => {
            let one = canonical_nan(DType::F32).to_le_bytes();
            for element in bytes.chunks_exact_mut(4) {
                let bits = u32::from_le_bytes([element[0], element[1], element[2], element[3]]);
                if f32_is_nan(bits) {
                    element.copy_from_slice(&one);
                }
            }
        }
        DType::BF16 | DType::F16 => {
            let infinity = half_infinity(dtype);
            let one = (canonical_nan(dtype) as u16).to_le_bytes();
            for element in bytes.chunks_exact_mut(2) {
                if u16::from_le_bytes([element[0], element[1]]) & 0x7fff > infinity {
                    element.copy_from_slice(&one);
                }
            }
        }
        _ => {}
    }
}

/// Visit canonical host storage bytes in logical order and their corresponding
/// affine device ranges. Reads and writes use this same representation map.
pub(crate) fn transfer_ranges(
    representation: RepresentationId,
    extents: &[u64],
    strides: &[u64],
    mut transfer: impl FnMut(u64, std::ops::Range<usize>) -> Result<(), ExecutionError>,
) -> Result<(), ExecutionError> {
    let invalid = || unaddressable(representation_info(representation).name, extents);
    let canonical = canonical(representation, extents)?;
    let host_len = usize::try_from(canonical.byte_len).map_err(|_| invalid())?;
    if host_len == 0 {
        return Ok(());
    }
    seismic_ir::storage::addressed_span_u64(representation, extents, strides)
        .ok_or_else(invalid)?;
    if strides == canonical.strides {
        return transfer(0, 0..host_len);
    }
    let (units, width) =
        seismic_ir::storage::concrete_storage_units(representation, extents).ok_or_else(invalid)?;
    let host_width = usize::try_from(width).map_err(|_| invalid())?;
    for linear in 0..canonical.byte_len / width {
        let mut remaining = linear;
        let mut storage = 0_u64;
        for axis in (0..units.len()).rev() {
            let coordinate = remaining % units[axis];
            remaining /= units[axis];
            storage = storage
                .checked_add(coordinate.checked_mul(strides[axis]).ok_or_else(invalid)?)
                .ok_or_else(invalid)?;
        }
        let offset = storage.checked_mul(width).ok_or_else(invalid)?;
        let host = usize::try_from(linear)
            .map_err(|_| invalid())?
            .checked_mul(host_width)
            .ok_or_else(invalid)?;
        transfer(offset, host..host + host_width)?;
    }
    Ok(())
}

/// Validate the actual descriptor footprint, retaining noncanonical affine
/// strides. Buffer-capacity and access-permission checks belong to its binding.
pub(crate) fn validates_view(
    representation: RepresentationId,
    extents: &[u64],
    strides: &[u64],
    byte_offset: u64,
    byte_len: u64,
) -> bool {
    seismic_ir::storage::valid_concrete_view(
        representation,
        extents,
        strides,
        byte_offset,
        byte_len,
    )
}

/// A tensor view's geometry: logical extents, storage-unit strides and the
/// byte range it addresses in its backing.
pub(crate) struct ViewGeometry {
    pub extents: Vec<u64>,
    pub strides: Vec<u64>,
    pub byte_offset: u64,
    pub byte_len: u64,
}

/// The one meaning of a [`ViewOperation`] over a tensor view. Tensor handles,
/// native-graph description and workflow planning all apply view operations
/// through this owner, so they accept and refuse exactly the same views.
pub(crate) fn apply_view(
    representation: RepresentationId,
    source: ViewGeometry,
    operation: &ViewOperation,
) -> Result<ViewGeometry, TensorError> {
    match operation {
        ViewOperation::LeadingSlice { start, end } => {
            let slice = leading_slice(
                representation,
                &source.extents,
                &source.strides,
                *start,
                *end,
            )?;
            let byte_offset = source
                .byte_offset
                .checked_add(slice.relative_offset)
                .ok_or_else(|| {
                    TensorError::Execution(unaddressable(
                        representation_info(representation).name,
                        &slice.extents,
                    ))
                })?;
            Ok(ViewGeometry {
                extents: slice.extents,
                strides: slice.strides,
                byte_offset,
                byte_len: slice.byte_len,
            })
        }
        // A reshape reinterprets contiguous row-major storage; a strided view
        // has no reshape that is still a view of the same elements.
        ViewOperation::Reshape { extents } => {
            if let RepresentationKind::PackedRows(rows) = &representation_info(representation).kind
            {
                let geometry = |extents: &[u64]| {
                    let tail = if rows.tile_rows() > 1 { 2 } else { 1 };
                    extents
                        .len()
                        .checked_sub(tail)
                        .map(|start| extents[start..].to_vec())
                };
                if geometry(extents).is_none() || geometry(extents) != geometry(&source.extents) {
                    return Err(TensorError::RowLayoutReshape {
                        representation: representation_info(representation).name,
                        extents: extents.clone(),
                    });
                }
            }
            if canonical(representation, &source.extents)?.strides != source.strides {
                return Err(TensorError::ReshapeLayout {
                    extents: source.extents,
                    strides: source.strides,
                });
            }
            let layout = canonical(representation, extents)?;
            if layout.byte_len != source.byte_len {
                return Err(TensorError::ReshapeStorage {
                    current_bytes: source.byte_len,
                    requested_bytes: layout.byte_len,
                });
            }
            Ok(ViewGeometry {
                extents: extents.clone(),
                strides: layout.strides,
                byte_offset: source.byte_offset,
                byte_len: source.byte_len,
            })
        }
    }
}

struct LeadingSlice {
    relative_offset: u64,
    byte_len: u64,
    extents: Vec<u64>,
    strides: Vec<u64>,
}

/// Whether a canonical tensor of `representation` and `extents` admits
/// `ViewOperation::LeadingSlice { start, end }` (the exact same layout rule
/// enforced by `Tensor::slice_leading`, without allocating storage).
pub fn can_leading_slice(
    representation: RepresentationId,
    extents: &[u64],
    start: u64,
    end: u64,
) -> bool {
    let Ok(layout) = canonical(representation, extents) else {
        return false;
    };
    leading_slice(representation, extents, &layout.strides, start, end).is_ok()
}

fn leading_slice(
    representation: RepresentationId,
    extents: &[u64],
    strides: &[u64],
    start: u64,
    end: u64,
) -> Result<LeadingSlice, TensorError> {
    let info = representation_info(representation);
    let leading = extents.first().copied().unwrap_or(0);
    if extents.is_empty() || start > end || end > leading {
        return Err(TensorError::SliceOutOfBounds {
            extent: leading,
            start,
            end,
        });
    }
    assert_eq!(
        extents.len(),
        strides.len(),
        "a tensor view has one stride per axis"
    );
    let (group, width) = match &info.kind {
        RepresentationKind::Dense(dtype) => (1, u64::from(dtype.bytes())),
        RepresentationKind::Packed(packet) => (packet.group, u64::from(packet.packet_size)),
        // A source under a companion grid slices by matrices
        // (`concrete_storage_units`).
        RepresentationKind::External(packet) if packet.planes.is_some() => {
            // Its rows share their matrix's grid: only whole matrices slice.
            if extents.len() < 3 {
                return Err(TensorError::UnalignedRowSlice {
                    representation: info.name,
                    start,
                    end,
                });
            }
            let (_, width) = seismic_ir::storage::concrete_storage_units(representation, extents)
                .ok_or_else(|| TensorError::Execution(unaddressable(info.name, extents)))?;
            (packet.logical_group, width)
        }
        RepresentationKind::External(packet) => {
            (packet.logical_group, u64::from(packet.packet_size))
        }
        RepresentationKind::PackedRows(rows) => {
            // Rank 1 would slice the packing axis; an `mma16` row axis slices
            // in whole tiles.
            let tiled = rows.tile_rows() > 1 && extents.len() == 2;
            let tile = rows.tile_rows();
            if extents.len() == 1
                || (tiled && (start % tile != 0 || (end != leading && end % tile != 0)))
            {
                return Err(TensorError::UnalignedRowSlice {
                    representation: info.name,
                    start,
                    end,
                });
            }
            let stride = rows
                .row_stride_bytes(*extents.last().expect("row slice rank was checked"))
                .ok_or_else(|| TensorError::Execution(unaddressable(info.name, extents)))?;
            (1, stride)
        }
    };
    // Only a rank-1 packed tensor slices its packing axis.
    let packet_axis = extents.len() == 1 && !matches!(info.kind, RepresentationKind::Dense(_));
    let unit = u64::from(group);
    if packet_axis && (start % unit != 0 || (end != leading && end % unit != 0)) {
        return Err(TensorError::UnalignedPacketSlice { group, start, end });
    }
    let start_unit = if packet_axis { start / unit } else { start };
    let mut extents = extents.to_vec();
    extents[0] = end - start;
    let overflow = || TensorError::Execution(unaddressable(info.name, &extents));
    let (byte_len, _) = seismic_ir::storage::addressed_span_u64(representation, &extents, strides)
        .ok_or_else(overflow)?;
    // Empty views have no addressed element. Retain the backing's valid anchor
    // instead of inventing an out-of-allocation one-past strided coordinate.
    let relative_offset = if byte_len == 0 {
        0
    } else {
        start_unit
            .checked_mul(strides[0])
            .and_then(|units| units.checked_mul(width))
            .ok_or_else(overflow)?
    };
    Ok(LeadingSlice {
        relative_offset,
        byte_len,
        extents,
        strides: strides.to_vec(),
    })
}

fn unaddressable(name: &str, extents: &[u64]) -> ExecutionError {
    ExecutionError::AllocationFailed(format!(
        "a `{name}` tensor of extents {extents:?} exceeds the addressable byte range"
    ))
}
