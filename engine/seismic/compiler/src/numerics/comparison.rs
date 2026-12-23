//! The elementwise policy relation used by controlled observation and validation.
//! Passing a comparison alone does not issue evidence or widen applicability.
use seismic_lang::precision::{PrecisionPolicy, SpecialPolicy, Tolerance};
use seismic_lang::reference_math::conversion;
use seismic_lang::types::DType;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ElementComparison {
    pub accepted: bool,
    pub absolute_error: f64,
    pub relative_error: f64,
    pub ulps: u64,
    pub special_changed: bool,
}

/// The element rule over raw payloads: `reference` and `actual` are the bits of
/// one element of `dtype`, in the low bits of the word.
///
/// Discrete dtypes and `Exact` compare bits, so a NaN payload is observable.
/// `Bounded` applies its `SpecialPolicy` to NaN, infinity, signed zero and
/// subnormal differences and its subject tolerance to finite values; ULPs count
/// steps of the dtype's own bit pattern. `Unconstrained` accepts every float.
pub fn compare_element_bits(
    policy: &PrecisionPolicy,
    subject: &str,
    dtype: DType,
    reference: u64,
    actual: u64,
) -> ElementComparison {
    if !dtype.is_float() {
        return ElementComparison {
            accepted: reference == actual,
            absolute_error: (discrete_value(dtype, reference) - discrete_value(dtype, actual))
                .abs(),
            ..Default::default()
        };
    }
    let tolerance = policy.tolerance(subject);
    // Floating payloads are at most 32 bits wide.
    let difference = FloatDifference::measure(
        dtype,
        reference as u32,
        actual as u32,
        tolerance.map_or(0.0, |tolerance| tolerance.relative_floor.get()),
    );
    let accepted = match policy {
        PrecisionPolicy::Exact => reference == actual,
        PrecisionPolicy::Bounded { specials, .. } => difference.within(
            tolerance.expect("a bounded policy has a tolerance for every subject"),
            *specials,
        ),
        PrecisionPolicy::Unconstrained => true,
    };
    ElementComparison {
        accepted,
        ..difference.metrics()
    }
}

/// How two floating payloads of one dtype differ, classified in the order the
/// special policy is applied.
enum FloatDifference {
    /// At least one side is NaN; `changed` when exactly one is.
    Nan { changed: bool },
    /// At least one side is infinite and neither is NaN.
    Infinite { changed: bool },
    Finite {
        reference: f64,
        absolute_error: f64,
        relative_error: f64,
        ulps: u64,
        signed_zero_changed: bool,
        subnormal_changed: bool,
    },
}

impl FloatDifference {
    fn measure(dtype: DType, reference: u32, actual: u32, relative_floor: f64) -> Self {
        let (reference_value, actual_value) = (
            conversion::exact_f64(dtype, reference),
            conversion::exact_f64(dtype, actual),
        );
        if reference_value.is_nan() || actual_value.is_nan() {
            return Self::Nan {
                changed: reference_value.is_nan() != actual_value.is_nan(),
            };
        }
        if reference_value.is_infinite() || actual_value.is_infinite() {
            return Self::Infinite {
                changed: reference != actual,
            };
        }
        let minimum_normal = match dtype {
            DType::F32 | DType::BF16 => 2.0_f64.powi(-126),
            DType::F16 => 2.0_f64.powi(-14),
            DType::I32 | DType::U32 | DType::U64 | DType::Bool => {
                unreachable!("{dtype} is not a floating dtype")
            }
        };
        let subnormal = |value: f64| value != 0.0 && value.abs() < minimum_normal;
        let absolute_error = (reference_value - actual_value).abs();
        Self::Finite {
            reference: reference_value,
            absolute_error,
            relative_error: if absolute_error == 0.0 {
                0.0
            } else {
                absolute_error / reference_value.abs().max(relative_floor)
            },
            ulps: ordered_bits(dtype, reference).abs_diff(ordered_bits(dtype, actual)),
            signed_zero_changed: reference_value == 0.0
                && actual_value == 0.0
                && reference_value.is_sign_negative() != actual_value.is_sign_negative(),
            subnormal_changed: (subnormal(reference_value) || subnormal(actual_value))
                && reference != actual,
        }
    }

    fn within(&self, tolerance: Tolerance, specials: SpecialPolicy) -> bool {
        match *self {
            Self::Nan { changed } => !specials.nan || !changed,
            Self::Infinite { changed } => !specials.infinity || !changed,
            Self::Finite {
                reference,
                absolute_error,
                ulps,
                signed_zero_changed,
                subnormal_changed,
                ..
            } => {
                absolute_error <= tolerance.envelope(reference)
                    && tolerance.ulps.is_none_or(|limit| ulps <= limit)
                    && (!specials.signed_zero || !signed_zero_changed)
                    && (!specials.subnormal || !subnormal_changed)
            }
        }
    }

    fn metrics(&self) -> ElementComparison {
        match *self {
            Self::Nan { changed } | Self::Infinite { changed } => ElementComparison {
                special_changed: changed,
                ..Default::default()
            },
            Self::Finite {
                absolute_error,
                relative_error,
                ulps,
                signed_zero_changed,
                subnormal_changed,
                ..
            } => ElementComparison {
                accepted: false,
                absolute_error,
                relative_error,
                ulps,
                special_changed: signed_zero_changed || subnormal_changed,
            },
        }
    }
}

/// The value of a discrete payload, for the absolute-error diagnostic.
fn discrete_value(dtype: DType, bits: u64) -> f64 {
    match dtype {
        DType::I32 => f64::from(bits as u32 as i32),
        DType::U32 | DType::U64 | DType::Bool => bits as f64,
        DType::F32 | DType::BF16 | DType::F16 => unreachable!("{dtype} is not a discrete dtype"),
    }
}

/// Encode a projected `f64` value into the low bits of `dtype`'s raw payload.
fn encode_f64_bits(dtype: DType, value: f64) -> u64 {
    match dtype {
        DType::F32 | DType::BF16 | DType::F16 => u64::from(conversion::quantize(dtype, value)),
        DType::I32 => u64::from(value as i32 as u32),
        DType::U32 => u64::from(value as u32),
        DType::U64 => value as u64,
        DType::Bool => u64::from(value != 0.0),
    }
}

pub fn compare_element(
    policy: &PrecisionPolicy,
    output: &str,
    dtype: DType,
    reference: f64,
    actual: f64,
) -> ElementComparison {
    compare_element_bits(
        policy,
        output,
        dtype,
        encode_f64_bits(dtype, reference),
        encode_f64_bits(dtype, actual),
    )
}

/// The rank of a floating payload in value order, from the dtype's own bit
/// pattern. Adjacent finite values differ by one; both zeros share a rank
/// (the signed-zero policy is separate).
fn ordered_bits(dtype: DType, bits: u32) -> u64 {
    let sign = 1u64 << (dtype.bytes() * 8 - 1);
    let bits = u64::from(bits);
    if bits & sign != 0 {
        sign - (bits & (sign - 1))
    } else {
        sign + bits
    }
}
