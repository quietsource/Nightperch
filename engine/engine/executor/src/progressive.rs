//! Progressive placement of matrices of symmetric integer codes with an f16
//! scale per 32 values (`ImportTransform::Progressive`), as the registry reads
//! the codes of their resident form ([`Placement::of`]): offset-binary codes
//! `u = c + 2^(bits-1)` in significance-ordered bit planes,
//! and per-row radii for the half-depth coarse view and its next-bit refinement
//! (`readout.seismic`, the progressive head readout).
//!
//! A view of the top `b` bits takes each code's missing low bits at their
//! midpoint. For stored row `w`, view row `ŵ` and any activation row `x`,
//! `|w·x − ŵ·x| ≤ |w − ŵ|₂ |x|₂` (Cauchy–Schwarz), and an F32 dot product of
//! `K` terms differs from the exact one by at most `K u |w|₂ |x|₂` with
//! `u = 2⁻²⁴`. A radius covers both products' rounding, so the F32 logits a
//! device computes from the row and from its view stay within `radius |x|₂`
//! of each other.

use perchcore_family_contracts::{ProgressiveCodeDepth, ProgressivePlane};
use perchcore_kernels::constants::{PROGRESSIVE_GROUP, PROGRESSIVE_LANES};
use seismic::{DType, Element, IntegerCodes, ScaledCodeRows, memory::TransientBuffer};
use std::num::NonZeroU32;

/// Values per group: the planes' bit order's (`readout.seismic`), which the
/// family contract's plane shapes take (`ProgressivePlane::GROUP`).
const GROUP: usize = PROGRESSIVE_GROUP as usize;
const _: () = assert!(ProgressivePlane::GROUP == PROGRESSIVE_GROUP);
/// Bits of a plane word: the bit planes are `u32` words.
const WORD_BITS: u32 = u32::BITS;
// A plane's bits of one group's codes are one plane word ([`bit_of`]).
const _: () = assert!(GROUP == WORD_BITS as usize);

/// Where a bit plane (`Next`, each of `Rest`'s) holds its bit of code
/// `column`: in the word of its group, `column / GROUP`, at bit
/// `GROUP / LANES (i mod LANES) + i / LANES` for code `i` of the group, as
/// `readout.seismic`'s `progressive_view` reads it (held to it by
/// `the_placement_is_the_references_bit_order`).
fn bit_of(column: u32) -> (u32, u32) {
    let (group, lanes) = (GROUP as u32, PROGRESSIVE_LANES as u32);
    let within = column % group;
    (column / group, group / lanes * (within % lanes) + within / lanes)
}
/// The planes' scale (`ProgressivePlane::Scales`), as the source stores it.
const SCALE: DType = DType::F16;

/// The value of a stored [`SCALE`] (little-endian), as its dtype defines it.
fn scale_value(stored: &[u8]) -> f64 {
    let bytes = SCALE.bytes() as usize;
    let mut bits = [0; 4];
    bits[..bytes].copy_from_slice(&stored[..bytes]);
    seismic::exact_f64(SCALE, u32::from_le_bytes(bits))
}

/// A matrix whose stored rows hold codes of `depth`, its rows admitted for
/// placement as scaled codes (`ScaledCodeRows`), as its import places its
/// planes ([`plane`]). Admitted by `import_transforms::progressive_matrix`.
pub(crate) struct Placement {
    depth: ProgressiveCodeDepth,
    rows: ScaledCodeRows,
}

impl Placement {
    /// A matrix of `columns` values per row stored as `source`, its values
    /// those of its packet storage (`planning::value_packets`); `None` unless
    /// they are the `2^depth` codes `−2^(depth−1) .. 2^(depth−1)` of a group
    /// of [`GROUP`] values, each times its group's stored scale, the rows
    /// place as such scaled codes (`Element::scaled_code_rows`), their scale
    /// is the planes' ([`SCALE`]), and they place into every plane's rows
    /// ([`placed_bytes`], `ScaledCodeRows::places`).
    pub(crate) fn of(
        depth: ProgressiveCodeDepth,
        source: Element,
        columns: NonZeroU32,
    ) -> Option<Self> {
        let packets = crate::planning::value_packets(source)?;
        let half = 1i32 << (depth.bits() - 1);
        let codes = IntegerCodes {
            min: -half,
            max: half - 1,
            group: GROUP as u64,
        };
        let rows = (packets.integer_codes()? == codes)
            .then(|| packets.scaled_code_rows(source, columns))??;
        let places = ProgressivePlane::ALL.into_iter().all(|plane| {
            placed_bytes(plane, depth, columns.get()).is_some_and(|bytes| rows.places(bytes))
        });
        (rows.scale_dtype() == SCALE && places).then_some(Self { depth, rows })
    }
}

/// A plane's bytes of one row of `columns` values at `depth`: its shape's
/// values in its dtype; `None` beyond `u32`.
fn row_bytes(plane: ProgressivePlane, depth: ProgressiveCodeDepth, columns: u32) -> Option<u32> {
    let values = plane
        .shape(1, u64::from(columns), depth)
        .iter()
        .product::<u64>();
    u32::try_from(values * u64::from(dtype(plane).bytes())).ok()
}

/// The bytes of one row a plane's placement places ([`plane`]): the
/// plane's row, but for the radii a byte per code, then the scales, which
/// the row is reduced to as it is placed; `None` beyond `u32`.
fn placed_bytes(plane: ProgressivePlane, depth: ProgressiveCodeDepth, columns: u32) -> Option<u32> {
    match plane {
        ProgressivePlane::Radius => {
            columns.checked_add(row_bytes(ProgressivePlane::Scales, depth, columns)?)
        }
        _ => row_bytes(plane, depth, columns),
    }
}

/// The dtype a plane is held in.
fn dtype(plane: ProgressivePlane) -> DType {
    match plane {
        ProgressivePlane::Top | ProgressivePlane::Next | ProgressivePlane::Rest => DType::U32,
        ProgressivePlane::Scales => SCALE,
        ProgressivePlane::Radius => DType::F32,
    }
}

/// The dense element a plane is held in.
pub(crate) fn element(plane: ProgressivePlane) -> Element {
    Element::dense(dtype(plane))
}

enum PlaneTarget<'a> {
    Allocate(&'a mut Option<TransientBuffer>),
    Slice(&'a mut [u8]),
}

impl<'a> PlaneTarget<'a> {
    fn into_slice(self, expected: usize) -> Result<&'a mut [u8], String> {
        match self {
            Self::Allocate(slot) => {
                let buf = TransientBuffer::zeroed(expected).map_err(|error| {
                    format!("progressive plane buffer of {expected} bytes: {error}")
                })?;
                Ok(slot.insert(buf).as_mut_slice())
            }
            Self::Slice(dst) => {
                if dst.len() != expected {
                    return Err(format!(
                        "progressive plane output byte length {} differs from expected {expected}",
                        dst.len()
                    ));
                }
                Ok(dst)
            }
        }
    }
}

/// The bytes of `plane` of the matrix `bytes` placed as `placement`, in the
/// plane's dense element (`ProgressivePlane`). The registry's conversion of
/// the matrix's source places each plane's bits of the codes and scales of
/// its resident form; the radii are computed from codes and scales so
/// placed.
pub(crate) fn plane(
    plane: ProgressivePlane,
    placement: &Placement,
    bytes: &[u8],
) -> Result<TransientBuffer, String> {
    let mut allocated = None;
    place_plane(plane, placement, bytes, PlaneTarget::Allocate(&mut allocated))?;
    Ok(allocated.expect("place_plane always initializes the output buffer"))
}

/// As [`plane`], writing directly into caller-owned `out`.
pub(crate) fn plane_into(
    plane: ProgressivePlane,
    placement: &Placement,
    bytes: &[u8],
    out: &mut [u8],
) -> Result<(), String> {
    place_plane(plane, placement, bytes, PlaneTarget::Slice(out))
}

fn place_plane(
    plane: ProgressivePlane,
    placement: &Placement,
    bytes: &[u8],
    target: PlaneTarget<'_>,
) -> Result<(), String> {
    let Placement { depth, rows } = placement;
    let (depth, columns) = (*depth, rows.columns().get());
    let bits = u32::from(depth.bits());
    let coarse = u32::from(depth.coarse_bits());
    let remaining = bits - coarse;
    let rest = u32::from(depth.rest_planes());
    // The bytes of a row the plane's placement places, and of the plane's
    // row: within u32, as the placement admitted them (`Placement::of`).
    let placed_bytes = |plane: ProgressivePlane| {
        placed_bytes(plane, depth, columns).expect("an admitted placement places every plane")
    };
    let row_bytes = |plane: ProgressivePlane| {
        row_bytes(plane, depth, columns).expect("an admitted placement places every plane")
    };
    let scale_bits = 8 * dtype(ProgressivePlane::Scales).bytes();
    let place = |row_bytes,
                 code: &dyn Fn(u32, u32) -> Option<u32>,
                 scale: &dyn Fn(u32, u32) -> Option<u32>,
                 target: PlaneTarget<'_>|
     -> Result<(), String> {
        let compiled = rows.placement(row_bytes, code, scale);
        let expected = compiled.output_len(bytes.len(), None);
        let out = target.into_slice(expected)?;
        compiled.execute_into(bytes, out);
        Ok(())
    };
    let none = |_, _| None;
    match plane {
        ProgressivePlane::Top => {
            let per_word = WORD_BITS / coarse;
            place(
                placed_bytes(plane),
                &|column, bit| {
                    (bit >= remaining).then(|| {
                        column / per_word * WORD_BITS + coarse * (column % per_word) + bit
                            - remaining
                    })
                },
                &none,
                target,
            )
        }
        ProgressivePlane::Next => place(
            placed_bytes(plane),
            &|column, bit| {
                (bit == rest).then(|| {
                    let (group, at) = bit_of(column);
                    group * WORD_BITS + at
                })
            },
            &none,
            target,
        ),
        ProgressivePlane::Rest => place(
            placed_bytes(plane),
            &|column, bit| {
                // The rest's planes run from its highest bit down.
                (bit < rest).then(|| {
                    let (group, at) = bit_of(column);
                    (group * rest + rest - 1 - bit) * WORD_BITS + at
                })
            },
            &none,
            target,
        ),
        ProgressivePlane::Scales => place(
            placed_bytes(plane),
            &none,
            &|group, bit| Some(scale_bits * group + bit),
            target,
        ),
        ProgressivePlane::Radius => {
            // A byte per code, then the scales, each row reduced to its
            // radii as it is placed.
            let views = Views::of(depth);
            let per_row = row_bytes(plane) as usize;
            let compiled = rows.placement(
                placed_bytes(plane),
                |column, bit| Some(8 * column + bit),
                |group, bit| Some(8 * columns + scale_bits * group + bit),
            );
            let expected = compiled.output_len(bytes.len(), Some(per_row));
            let out = target.into_slice(expected)?;
            compiled.execute_mapped_into(bytes, per_row, out, |row, radius| {
                let (codes, scales) = row.split_at(columns as usize);
                let (radius4, radius5) = views.radii(codes, scales);
                radius[..4].copy_from_slice(&radius4.to_le_bytes());
                radius[4..].copy_from_slice(&radius5.to_le_bytes());
            });
            Ok(())
        }
    }
}

/// Per offset-binary code `u` of a depth, its value `u − 2^(bits−1)` and
/// that value's differences from the coarse and the refined views' value of
/// `u`, which take the views' missing low bits at their midpoint.
struct Views {
    exact: [f64; 256],
    coarse: [f64; 256],
    refined: [f64; 256],
}

impl Views {
    fn of(depth: ProgressiveCodeDepth) -> Self {
        let (bits, coarse) = (depth.bits(), depth.coarse_bits());
        let step = f64::from(1u32 << (bits - coarse));
        let sign = f64::from(1u32 << (bits - 1));
        let mut views = Self {
            exact: [0.0; 256],
            coarse: [0.0; 256],
            refined: [0.0; 256],
        };
        for u in 0..=u8::MAX >> (8 - bits) {
            let exact = f64::from(u) - sign;
            let four = f64::from(u >> (bits - coarse)) * step + (step - 1.0) * 0.5 - sign;
            let five = f64::from(u >> (bits - coarse - 1)) * (step * 0.5)
                + (step * 0.5 - 1.0) * 0.5
                - sign;
            let u = usize::from(u);
            (views.exact[u], views.coarse[u], views.refined[u]) =
                (exact, exact - four, exact - five);
        }
        views
    }

    /// The coarse and refined views' radii of one row of offset-binary
    /// `codes` and its groups' stored `scales`: `|w − ŵ|₂ + 4 K u |w|₂`,
    /// rounded up to F32.
    fn radii(&self, codes: &[u8], scales: &[u8]) -> (f32, f32) {
        let rounding = 4.0 * codes.len() as f64 * 2f64.powi(-24);
        let (mut error4, mut error5, mut length) = (0f64, 0f64, 0f64);
        let scales = scales.chunks_exact(SCALE.bytes() as usize);
        for (codes, scale) in codes.chunks_exact(GROUP).zip(scales) {
            let scale = scale_value(scale);
            for &u in codes {
                let u = usize::from(u);
                error4 += (scale * self.coarse[u]).powi(2);
                error5 += (scale * self.refined[u]).powi(2);
                length += (scale * self.exact[u]).powi(2);
            }
        }
        let slack = rounding * length.sqrt();
        (
            round_up(error4.sqrt() + slack),
            round_up(error5.sqrt() + slack),
        )
    }
}

/// The least F32 at or above `value`.
fn round_up(value: f64) -> f32 {
    let nearest = value as f32;
    if f64::from(nearest) >= value {
        nearest
    } else {
        f32::from_bits(nearest.to_bits() + 1)
    }
}
