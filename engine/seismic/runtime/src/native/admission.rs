//! Whether a candidate's measurements against the default admit it: the
//! caller's requirement applied to what [`super::comparison`] measured.
//! Measurements are facts of the candidate and the default; admission is a
//! pure function of them and the requirement, so the same stored
//! measurements answer for any requirement.
//!
//! A candidate is admitted when, at every point and rotation it was
//! observed at, every subject keeps the default's representation and shape,
//! every integer, Boolean and packed subject and every unwritten row is the
//! default's bit for bit, every value not finite in either is the same
//! bits, and every floating subject's relative RMS error `ε` satisfies the
//! fidelity-margin rule:
//!
//! ```text
//! N(ε) >= 0.5 * N(b_model) + margin_bits  <=>  ε <= 2^(-margin_bits) * sqrt(b_model)
//! ```
//!
//! where `b_model = max(b_sto, BF16_ROUNDING_RMS)` and `b_sto` combines the
//! unit's sharpest bound matrix weight noise (`weight_noise`) and activation
//! rounding step power in quadrature.
use super::comparison::{Difference, SubjectComparison, SubjectMeasurement};
use super::search::LaunchKey;
use super::tune::{Configuration, Exclusion, Outcome, TuningDisposition, TuningResult};
use seismic_lang::types::DType;
use serde::{Deserialize, Serialize};

/// Single real-unit policy parameter: minimum fidelity margin (in bits)
/// relative to half the model's storage-resolution fidelity (`0.5 * N(b_model)`).
/// Equivalent to `ε <= 2^(-MARGIN_BITS) * sqrt(max(b_sto, BF16_ROUNDING_RMS))`.
pub const MARGIN_BITS: f64 = 1.85;

/// Fixed `DType::BF16` Gaussian relative RMS rounding noise (`0.21252 * 2^-7`).
/// Floors `b_model` so finer storage (F16 activations/weights, F32 norms)
/// preserves the same 1.130% floor while preventing F16 activations from
/// collapsing the allowance for coarse weights or attention/norm operations.
pub const BF16_ROUNDING_RMS: f64 = 1.660e-3;

/// What a unit's candidates are held to against its native default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum NumericalRequirement {
    /// Every subject is the default's byte for byte.
    BitExact,
    /// Every floating subject's relative RMS error `ε` must satisfy
    /// `N(ε) >= 0.5 * N(b_model) + margin_bits` (`ε <= 2^(-margin_bits) * sqrt(b_model)`).
    /// `activation` is the floating type the unit's activations are stored as,
    /// when it binds one; `weight_noise` is the sharpest closed-form relative
    /// RMS rounding noise among the unit's bound matrix weight representations,
    /// or `None` for non-weight operations.
    FidelityMargin {
        margin_bits: f64,
        activation: Option<DType>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_noise: Option<f64>,
    },
}

impl NumericalRequirement {
    /// The activation type subjects are measured against beside their own.
    pub fn activation(&self) -> Option<DType> {
        match self {
            Self::BitExact => None,
            Self::FidelityMargin { activation, .. } => *activation,
        }
    }

    /// The bound matrix weight representation's relative RMS rounding noise,
    /// when the unit binds one.
    pub fn weight_noise(&self) -> Option<f64> {
        match self {
            Self::BitExact => None,
            Self::FidelityMargin { weight_noise, .. } => *weight_noise,
        }
    }

    /// The fidelity margin policy parameter in bits, when not bit-exact.
    pub fn margin_bits(&self) -> Option<f64> {
        match self {
            Self::BitExact => None,
            Self::FidelityMargin { margin_bits, .. } => Some(*margin_bits),
        }
    }
}

/// Which yardstick governs admission. Both ratios of every subject are
/// measured and recorded whatever this is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoverningStep {
    /// Single-parameter fidelity margin against combined storage resolution
    /// (`b_model = max(b_sto, BF16_ROUNDING_RMS)`):
    /// `ε <= 2^(-margin_bits) * sqrt(b_model)`. Uses only `reference_power`,
    /// `step_power`, and `error_power` already recorded in `Difference`.
    FidelityMargin,
}

/// The step that governs admission.
pub const GOVERNING_STEP: GoverningStep = GoverningStep::FidelityMargin;

/// One candidate's measurements at one point: every subject of every
/// rotation. `key` is what determines them there ([`LaunchKey`]): candidates
/// with the same key at a point run the same work and share the observation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NumericalObservation {
    pub point: String,
    pub key: LaunchKey,
    pub rotations: Vec<Vec<SubjectMeasurement>>,
}

/// The constraint a subject violates.
#[derive(Clone, Debug, PartialEq)]
pub enum Constraint {
    /// Another representation, shape or kind of value.
    Layout,
    /// `differing` elements of a subject that admits no difference.
    Exact { differing: u64 },
    /// `mismatches` values not finite in either that are not the same bits.
    NonFinite { mismatches: u64 },
    /// Relative RMS error `eps` exceeds the fidelity-margin allowance
    /// `allowance = 2^(-margin_bits) * sqrt(b_model)`.
    FidelityMargin {
        eps: f64,
        b_model: f64,
        allowance: f64,
        margin_bits: f64,
        step: DType,
    },
}

/// The first constraint a candidate violates.
#[derive(Clone, Debug, PartialEq)]
pub struct Violation {
    pub point: String,
    pub rotation: usize,
    pub subject: String,
    pub constraint: Constraint,
}

impl std::fmt::Display for Violation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "subject {} at point {} rotation {}: ",
            self.subject, self.point, self.rotation
        )?;
        match &self.constraint {
            Constraint::Layout => f.write_str("representation, shape or kind differs"),
            Constraint::Exact { differing } => {
                write!(f, "{differing} elements differ where none may")
            }
            Constraint::NonFinite { mismatches } => {
                write!(f, "{mismatches} non-finite values are not the default's bits")
            }
            Constraint::FidelityMargin {
                eps,
                b_model,
                allowance,
                margin_bits,
                step,
            } => write!(
                f,
                "relative RMS error {eps:.6} exceeds allowance {allowance:.6} \
                 (b_model {b_model:.6}, margin {margin_bits} bits, step {step})"
            ),
        }
    }
}

impl Violation {
    /// The exclusion of a candidate this violation rejects.
    pub fn exclusion(&self) -> Exclusion {
        Exclusion::Validation {
            point: self.point.clone(),
            detail: self.to_string(),
        }
    }
}

struct FidelityEvaluation {
    step: DType,
    eps: f64,
    b_model: f64,
    allowance: f64,
    admitted: bool,
}

fn evaluate_fidelity_margin(
    difference: &Difference,
    margin_bits: f64,
    activation: Option<DType>,
    weight_noise: Option<f64>,
) -> Option<FidelityEvaluation> {
    let stored = difference.stored?;
    let step = activation.unwrap_or(stored);
    let act_power = difference
        .step_power
        .iter()
        .find(|sp| sp.dtype == step)
        .expect("a floating subject is measured against its own and the activation type")
        .power;
    let invalid = |eps, b_model, allowance| FidelityEvaluation {
        step,
        eps,
        b_model,
        allowance,
        admitted: false,
    };
    if margin_bits.is_nan() {
        return Some(invalid(f64::NAN, BF16_ROUNDING_RMS, 0.0));
    }
    let b_w = match weight_noise {
        Some(b) if b.is_finite() && b >= 0.0 => b,
        Some(_) => return Some(invalid(f64::NAN, BF16_ROUNDING_RMS, 0.0)),
        None => 0.0,
    };
    if !difference.error_power.is_finite() || difference.error_power < 0.0 {
        return Some(invalid(f64::NAN, BF16_ROUNDING_RMS, 0.0));
    }
    let storage_power = b_w * b_w * difference.reference_power + act_power;
    let b_sto = if difference.reference_power.is_finite()
        && difference.reference_power > 0.0
        && storage_power.is_finite()
        && storage_power > 0.0
    {
        Some((storage_power / difference.reference_power).sqrt())
    } else {
        None
    };
    if difference.error_power == 0.0 {
        let b_model = b_sto.unwrap_or(b_w).max(BF16_ROUNDING_RMS);
        let allowance = 2.0f64.powf(-margin_bits) * b_model.sqrt();
        return Some(FidelityEvaluation {
            step,
            eps: 0.0,
            b_model,
            allowance,
            admitted: true,
        });
    }
    // Nonzero error requires positive reference power and a nonzero storage yardstick.
    if !difference.reference_power.is_finite() || difference.reference_power <= 0.0 {
        return Some(invalid(f64::INFINITY, BF16_ROUNDING_RMS, 0.0));
    }
    let eps = (difference.error_power / difference.reference_power).sqrt();
    let Some(b_sto) = b_sto else {
        return Some(invalid(eps, 0.0, 0.0));
    };
    let b_model = b_sto.max(BF16_ROUNDING_RMS);
    let allowance = 2.0f64.powf(-margin_bits) * b_model.sqrt();
    Some(FidelityEvaluation {
        step,
        eps,
        b_model,
        allowance,
        admitted: eps <= allowance,
    })
}

/// Normalized error ratio (`ε / allowance`, where `<= 1.0` is admitted) of a
/// differing floating subject under `requirement`; none for a subject with no
/// floating scale.
pub fn governing_ratio(difference: &Difference, requirement: &NumericalRequirement) -> Option<f64> {
    let _ = GOVERNING_STEP;
    match requirement {
        NumericalRequirement::BitExact => difference.ratio(difference.stored?),
        NumericalRequirement::FidelityMargin {
            margin_bits,
            activation,
            weight_noise,
        } => {
            let eval = evaluate_fidelity_margin(difference, *margin_bits, *activation, *weight_noise)?;
            Some(if eval.eps == 0.0 && eval.admitted {
                0.0
            } else if !eval.admitted && (eval.allowance == 0.0 || !eval.eps.is_finite()) {
                if eval.eps.is_nan() {
                    f64::NAN
                } else {
                    f64::INFINITY
                }
            } else if eval.allowance == f64::INFINITY {
                0.0
            } else {
                eval.eps / eval.allowance
            })
        }
    }
}

fn violated(
    measurement: &SubjectMeasurement,
    requirement: &NumericalRequirement,
) -> Option<Constraint> {
    let difference = match &measurement.comparison {
        SubjectComparison::Identical => return None,
        SubjectComparison::Mismatched => return Some(Constraint::Layout),
        SubjectComparison::Differs(difference) => difference,
    };
    if difference.exact_mismatches > 0 {
        return Some(Constraint::Exact {
            differing: difference.exact_mismatches,
        });
    }
    if difference.non_finite_mismatches > 0 {
        return Some(Constraint::NonFinite {
            mismatches: difference.non_finite_mismatches,
        });
    }
    match requirement {
        NumericalRequirement::BitExact => Some(Constraint::Exact {
            differing: difference.differing,
        }),
        NumericalRequirement::FidelityMargin {
            margin_bits,
            activation,
            weight_noise,
        } => {
            let eval =
                evaluate_fidelity_margin(difference, *margin_bits, *activation, *weight_noise)?;
            (!eval.admitted).then_some(Constraint::FidelityMargin {
                eps: eval.eps,
                b_model: eval.b_model,
                allowance: eval.allowance,
                margin_bits: *margin_bits,
                step: eval.step,
            })
        }
    }
}

/// Admit `observation` under `requirement`, or name the first constraint it
/// violates.
pub fn admit(
    observation: &NumericalObservation,
    requirement: &NumericalRequirement,
) -> Result<(), Violation> {
    for (rotation, subjects) in observation.rotations.iter().enumerate() {
        for measurement in subjects {
            if let Some(constraint) = violated(measurement, requirement) {
                return Err(Violation {
                    point: observation.point.clone(),
                    rotation,
                    subject: measurement.subject.clone(),
                    constraint,
                });
            }
        }
    }
    Ok(())
}

/// How a stored record was served under a requirement other than the one
/// it was searched under.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Reselection {
    /// What the search held its candidates to.
    pub searched: NumericalRequirement,
    /// Candidates the search rejected whose recorded measurements this
    /// requirement admits. The search took no timing, confirmation or
    /// coverage of them: none can be served, and none is tried again at
    /// this load.
    pub unserved: Vec<Configuration>,
}

/// Serve a stored record under `requirement`: of the choices its search
/// served in turn (its default, then each promotion, every one timed,
/// confirmed faster than the one before and covered), the last whose
/// measurements `requirement` admits. Nothing is formed or measured.
pub fn reselect(result: &mut TuningResult, requirement: &NumericalRequirement) {
    if result.requirement == *requirement {
        return;
    }
    let admitted = |configuration: &Configuration| {
        result
            .configurations
            .iter()
            .find(|record| record.configuration == *configuration)
            .is_none_or(|record| {
                record
                    .observations
                    .iter()
                    .all(|index| admit(&result.observations[*index], requirement).is_ok())
            })
    };
    let default = result
        .served
        .first()
        .expect("a unit serves its canonical default first")
        .clone();
    let chosen = result
        .served
        .iter()
        .rev()
        .find(|configuration| admitted(configuration))
        .unwrap_or(&default)
        .clone();
    let unserved = result
        .configurations
        .iter()
        .filter(|record| {
            matches!(
                record.outcome,
                Outcome::Excluded(Exclusion::Validation { .. })
            ) && admitted(&record.configuration)
        })
        .map(|record| record.configuration.clone())
        .collect();
    if chosen != result.overall {
        result.disposition = if chosen == default {
            TuningDisposition::CanonicalFallback {
                artifact: result
                    .configurations
                    .iter()
                    .find(|record| record.configuration == chosen)
                    .and_then(|record| record.artifact.clone())
                    .expect("a searched unit records its default's artifact"),
            }
        } else {
            TuningDisposition::QualifiedCandidate
        };
        result.overall = chosen;
    }
    result.reselection = Some(Reselection {
        searched: std::mem::replace(&mut result.requirement, requirement.clone()),
        unserved,
    });
}
