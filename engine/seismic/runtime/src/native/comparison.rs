//! Measuring a candidate's observation against the default's on identical
//! inputs: per subject, how far the candidate moved it and how coarse the
//! floating storage it is judged against is. A pure function of the two
//! observations; it reaches no verdict ([`super::admission`] does).
//!
//! The scale is the rounding step of floating storage. Rounding a value
//! into floating type `T` moves it within the rounding cell of the result,
//! whose width `w_T(v)` is half the gap to the adjacent representable value
//! below plus half the gap to the one above
//! ([`seismic_lang::lattice::RoundingCells`]); the rounding error has
//! variance `w² / 12`. For a floating subject with default elements `d` and
//! candidate elements `c`, over the elements finite in both:
//!
//! ```text
//! error_power  = Σ (c - d)²
//! step_power_T = Σ w_T(d)² / 12
//! ```
//!
//! Admission reads `sqrt(error_power / step_power_T)`: the candidate's error
//! in units of what rounding the subject into `T` adds.
use super::observation::{Observation, Page, Subject};
use seismic_compiler::prepared::ArgumentValue;
use seismic_lang::{
    lattice::RoundingCells,
    reference_math::conversion::exact_f64,
    registry::{self, RepresentationKind},
    types::DType,
};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// The version of this comparison: what is measured and how. Part of the
/// identity of every measurement, wherever one is keyed, stored or traced.
pub const COMPARISON_VERSION: u32 = 2;

/// The rounding step power of a subject against one floating type.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepPower {
    pub dtype: DType,
    pub power: f64,
}

/// How a candidate's subject differs from the default's.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Difference {
    /// The floating type the subject is stored as; none for integer,
    /// Boolean and packed storage, which admit no difference.
    pub stored: Option<DType>,
    pub elements: u64,
    /// Elements whose stored bits differ.
    pub differing: u64,
    /// Differing elements of storage that admits no difference.
    pub exact_mismatches: u64,
    /// Elements not finite in the default or the candidate whose bits
    /// differ.
    pub non_finite_mismatches: u64,
    /// Over the elements finite in both: Σ (c - d)², Σ d² and the largest
    /// |c - d|.
    pub error_power: f64,
    pub reference_power: f64,
    pub maximum_absolute_error: f64,
    /// Σ w_T(d)² / 12 over the same elements, against the stored type
    /// first and then every other type asked for.
    pub step_power: Vec<StepPower>,
}

impl Difference {
    /// The error in rounding steps of `dtype`: sqrt(error_power /
    /// step_power). A zero step power permits no error. None when the
    /// subject was not measured against `dtype`.
    pub fn ratio(&self, dtype: DType) -> Option<f64> {
        let step = self.step_power.iter().find(|step| step.dtype == dtype)?;
        Some(if self.error_power == 0. {
            0.
        } else if step.power == 0. {
            f64::INFINITY
        } else {
            (self.error_power / step.power).sqrt()
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SubjectComparison {
    /// Byte for byte the default's.
    Identical,
    /// Another representation, shape or kind of value: nothing to measure.
    Mismatched,
    Differs(Difference),
}

impl SubjectComparison {
    /// How `candidate` differs from `default`, each the bits of elements of
    /// the floating type `stored` (an `f32`'s, or a narrower type's in the
    /// low bits), measured against `stored` and `activation` as a call's
    /// subject is: for values a computation forms outside a call (the CPU
    /// site's outputs beside the device's), admitted as any subject.
    pub fn of_values(stored: DType, default: &[u32], candidate: &[u32], activation: Option<DType>) -> Self {
        assert!(stored.is_float(), "values measured in rounding steps are floating");
        if default.len() != candidate.len() {
            return Self::Mismatched;
        }
        if default == candidate {
            return Self::Identical;
        }
        Self::Differs(measure_floating(
            stored,
            default.iter().copied().zip(candidate.iter().copied()),
            activation,
        ))
    }
}

/// One subject of one call, measured.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubjectMeasurement {
    pub subject: String,
    pub comparison: SubjectComparison,
}

/// Every finite magnitude of a floating type narrow enough to enumerate, in
/// ascending order (which is payload order), each with the `w² / 12` of its
/// cell. Built from the type's own adjacency.
struct Enumerated {
    magnitudes: Box<[f64]>,
    terms: Box<[f64]>,
}

impl Enumerated {
    fn of(cells: &RoundingCells) -> Self {
        let (magnitudes, terms) = (0..=u32::from(u16::MAX))
            .map_while(|bits| {
                let width = cells.width(bits)?;
                Some((exact_f64(cells.dtype(), bits), width * width / 12.))
            })
            .unzip::<_, _, Vec<_>, Vec<_>>();
        Self {
            magnitudes: magnitudes.into(),
            terms: terms.into(),
        }
    }

    /// The payload of the magnitude whose rounding cell holds `magnitude`:
    /// the nearest, the even payload of two equally near. None beyond the
    /// cell of the largest, from where rounding overflows.
    fn containing(&self, magnitude: f64) -> Option<usize> {
        let above = self.magnitudes.partition_point(|value| *value <= magnitude);
        let below = above - 1;
        let lower = self.magnitudes[below];
        match self.magnitudes.get(above) {
            Some(upper) => {
                let midpoint = lower + (upper - lower) / 2.;
                Some(
                    if magnitude < midpoint || (magnitude == midpoint && below % 2 == 0) {
                        below
                    } else {
                        above
                    },
                )
            }
            // The largest magnitude's cell extends half its inward gap
            // beyond it.
            None => (magnitude - lower < (lower - self.magnitudes[below - 1]) / 2.)
                .then_some(below),
        }
    }
}

/// The `w² / 12` terms of one floating type.
enum Steps {
    /// A sixteen-bit type, enumerated once.
    Enumerated(DType, &'static Enumerated),
    /// `f32`, computed per value.
    Wide(RoundingCells),
}

impl Steps {
    fn of(dtype: DType) -> Self {
        static F16: OnceLock<Enumerated> = OnceLock::new();
        static BF16: OnceLock<Enumerated> = OnceLock::new();
        let cells = RoundingCells::of(dtype).expect("a floating subject has rounding cells");
        match dtype {
            DType::F16 => Self::Enumerated(dtype, F16.get_or_init(|| Enumerated::of(&cells))),
            DType::BF16 => Self::Enumerated(dtype, BF16.get_or_init(|| Enumerated::of(&cells))),
            DType::F32 => Self::Wide(cells),
            DType::I32 | DType::U32 | DType::U64 | DType::Bool => {
                unreachable!("only floating types have rounding cells")
            }
        }
    }

    fn dtype(&self) -> DType {
        match self {
            Self::Enumerated(dtype, _) => *dtype,
            Self::Wide(cells) => cells.dtype(),
        }
    }

    /// The term of the finite value `value` stored as `stored` with
    /// payload `bits`: of its own cell when this is its stored type, else
    /// of the cell it rounds into; nothing for a value beyond the type's
    /// largest cell.
    fn term(&self, stored: DType, bits: u32, value: f64) -> f64 {
        match self {
            Self::Enumerated(dtype, enumerated) => {
                let payload = if stored == *dtype {
                    // Its magnitude's payload: the bits below the sign.
                    Some((bits & ((1 << (dtype.bytes() * 8 - 1)) - 1)) as usize)
                } else {
                    enumerated.containing(value.abs())
                };
                payload.map_or(0., |payload| enumerated.terms[payload])
            }
            Self::Wide(cells) => {
                let payload = if stored == cells.dtype() {
                    bits
                } else {
                    // Every finite value of a narrower type is an `f32`.
                    (value as f32).to_bits()
                };
                cells.width(payload).map_or(0., |width| width * width / 12.)
            }
        }
    }
}

fn element_bits(bytes: &[u8]) -> u32 {
    let mut bits = [0; 4];
    bits[..bytes.len()].copy_from_slice(bytes);
    u32::from_le_bytes(bits)
}

/// Measure the floating elements `(default bits, candidate bits)`.
fn measure_floating(
    stored: DType,
    elements: impl Iterator<Item = (u32, u32)>,
    activation: Option<DType>,
) -> Difference {
    let steps = std::iter::once(stored)
        .chain(activation.filter(|activation| *activation != stored))
        .map(Steps::of)
        .collect::<Vec<_>>();
    let mut difference = Difference {
        stored: Some(stored),
        elements: 0,
        differing: 0,
        exact_mismatches: 0,
        non_finite_mismatches: 0,
        error_power: 0.,
        reference_power: 0.,
        maximum_absolute_error: 0.,
        step_power: steps
            .iter()
            .map(|steps| StepPower {
                dtype: steps.dtype(),
                power: 0.,
            })
            .collect(),
    };
    for (default, candidate) in elements {
        difference.elements += 1;
        difference.differing += u64::from(default != candidate);
        let (d, c) = (exact_f64(stored, default), exact_f64(stored, candidate));
        if !d.is_finite() || !c.is_finite() {
            difference.non_finite_mismatches += u64::from(default != candidate);
            continue;
        }
        let error = (c - d).abs();
        difference.error_power += error * error;
        difference.reference_power += d * d;
        difference.maximum_absolute_error = difference.maximum_absolute_error.max(error);
        for (steps, power) in steps.iter().zip(&mut difference.step_power) {
            power.power += steps.term(stored, default, d);
        }
    }
    difference
}

/// Count the differing elements of storage that admits no difference.
fn measure_exact(elements: u64, differing: u64) -> Difference {
    Difference {
        stored: None,
        elements,
        differing,
        exact_mismatches: differing,
        non_finite_mismatches: 0,
        error_power: 0.,
        reference_power: 0.,
        maximum_absolute_error: 0.,
        step_power: Vec::new(),
    }
}

fn scalar_bits(value: &ArgumentValue) -> Option<(DType, u32)> {
    Some(match value {
        ArgumentValue::F32(v) => (DType::F32, v.to_bits()),
        ArgumentValue::F16(v) => (DType::F16, u32::from(*v)),
        ArgumentValue::BF16(v) => (DType::BF16, u32::from(*v)),
        _ => return None,
    })
}

fn compare_subject(
    default: &Observation,
    candidate: &Observation,
    unwritten: bool,
    activation: Option<DType>,
) -> SubjectComparison {
    match (default, candidate) {
        (
            Observation::Tensor {
                representation: dr,
                shape: ds,
                bytes: db,
            },
            Observation::Tensor {
                representation: cr,
                shape: cs,
                bytes: cb,
            },
        ) => {
            if dr != cr
                || ds != cs
                || db.len() != cb.len()
                || db.iter().zip(cb).any(|(d, c)| d.len() != c.len())
            {
                return SubjectComparison::Mismatched;
            }
            if db == cb {
                return SubjectComparison::Identical;
            }
            let pairs = |width: usize| {
                db.iter()
                    .zip(cb)
                    .flat_map(move |(d, c): (&Page, &Page)| {
                        d.chunks_exact(width).zip(c.chunks_exact(width))
                    })
            };
            match registry::representation_info(*dr).kind {
                RepresentationKind::Dense(dtype) if dtype.is_float() && !unwritten => {
                    SubjectComparison::Differs(measure_floating(
                        dtype,
                        pairs(dtype.bytes() as usize)
                            .map(|(d, c)| (element_bits(d), element_bits(c))),
                        activation,
                    ))
                }
                RepresentationKind::Dense(dtype) => {
                    let width = dtype.bytes() as usize;
                    SubjectComparison::Differs(measure_exact(
                        pairs(width).count() as u64,
                        pairs(width).filter(|(d, c)| d != c).count() as u64,
                    ))
                }
                // Packed storage has no elements to tell apart: its bytes.
                _ => SubjectComparison::Differs(measure_exact(
                    pairs(1).count() as u64,
                    pairs(1).filter(|(d, c)| d != c).count() as u64,
                )),
            }
        }
        (Observation::Scalar(d), Observation::Scalar(c)) => {
            match (scalar_bits(d), scalar_bits(c)) {
                (Some((dd, db)), Some((cd, cb))) if dd == cd => {
                    if db == cb {
                        SubjectComparison::Identical
                    } else {
                        SubjectComparison::Differs(measure_floating(
                            dd,
                            std::iter::once((db, cb)),
                            activation,
                        ))
                    }
                }
                (None, None) if std::mem::discriminant(d) == std::mem::discriminant(c) => {
                    if d == c {
                        SubjectComparison::Identical
                    } else {
                        SubjectComparison::Differs(measure_exact(1, 1))
                    }
                }
                _ => SubjectComparison::Mismatched,
            }
        }
        _ => SubjectComparison::Mismatched,
    }
}

/// Measure every subject of a candidate's call against the default's call
/// on the same inputs. A floating subject is measured against its stored
/// type and `activation`, the unit's activation type, when that is another.
pub(super) fn compare(
    default: &[Observation],
    candidate: &[Observation],
    subjects: &[Subject],
    activation: Option<DType>,
) -> Vec<SubjectMeasurement> {
    assert!(
        default.len() == subjects.len() && candidate.len() == subjects.len(),
        "an entry's calls publish its subjects"
    );
    default
        .iter()
        .zip(candidate)
        .zip(subjects)
        .map(|((default, candidate), subject)| SubjectMeasurement {
            subject: subject.name.clone(),
            comparison: compare_subject(default, candidate, subject.unwritten, activation),
        })
        .collect()
}
