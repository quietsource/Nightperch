//! One comparison of the completed reference invocation and native observations.
//! Geometry is checked before values, independently of numerical association.
use super::{compare_element_bits, ElementComparison};
use seismic_lang::entry::TensorAccess;
use seismic_lang::expr::SymbolValue;
use seismic_lang::failure::SourceTermination;
use seismic_lang::ids::RepresentationId;
use seismic_lang::interp::{OracleOutcome, OutcomeValue, TensorReader};
use seismic_lang::precision::PrecisionPolicy;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::{registry, types::DType};

#[derive(Debug)]
pub struct ObservedInvocation {
    pub termination: SourceTermination<Vec<ObservedResult>>,
    pub inputs: Vec<ObservedInput>,
}
#[derive(Debug)]
pub struct ObservedResult {
    pub path: Vec<u32>,
    pub value: ObservedValue,
}
#[derive(Debug)]
pub struct ObservedInput {
    pub ordinal: usize,
    pub tensor: ObservedTensor,
}
#[derive(Debug)]
pub struct ObservedTensor {
    pub representation: RepresentationId,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}
#[derive(Debug)]
pub enum ObservedValue {
    Scalar(SymbolValue),
    Index(SymbolValue),
    Range {
        start: SymbolValue,
        end: SymbolValue,
    },
    Tensor(ObservedTensor),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComparisonSubject {
    Result(Vec<u32>),
    Input(usize),
    Invocation,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Difference {
    pub subject: ComparisonSubject,
    pub coordinate: Option<Vec<usize>>,
    pub message: String,
    pub metrics: Option<ElementComparison>,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Comparison {
    Match,
    Mismatch(Difference),
    Unsupported(String),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ComparisonError {
    Resource(String),
    Contract(String),
}

/// The caller debits the existing observation allowance, including work spent
/// by the interpreter and earlier trials. No independent budget is created here.
pub fn compare_outcome(
    reference: &OracleOutcome,
    actual: &ObservedInvocation,
    policy: &PrecisionPolicy,
    allowance: &mut impl FnMut(u64) -> Result<(), ComparisonError>,
) -> Result<Comparison, ComparisonError> {
    allowance(1)?;
    let results = match &actual.termination {
        SourceTermination::Returned(results) => results.as_slice(),
        SourceTermination::Failed(_) => &[],
    };
    let both_returned = matches!(
        (reference.termination(), &actual.termination),
        (
            SourceTermination::Returned(_),
            SourceTermination::Returned(_)
        )
    );
    if (both_returned && reference.results().count() != results.len())
        || reference.inputs().count() != actual.inputs.len()
    {
        return Ok(mismatch(
            ComparisonSubject::Invocation,
            "result or tensor input count differs",
        ));
    }
    // A numerical ambiguity may never hide a later structural violation.
    let mut unsupported = None;
    for (expected, observed) in reference.results().zip(results) {
        allowance(1)?;
        let subject = || ComparisonSubject::Result(expected.path().to_vec());
        if expected.path() != observed.path {
            return Ok(mismatch(subject(), "result path differs"));
        }
        let geometry = match (expected.value(), &observed.value) {
            (OutcomeValue::Scalar(expected), ObservedValue::Scalar(value))
                if scalar(value.clone())
                    .is_some_and(|(actual_dtype, _)| actual_dtype == expected.dtype()) =>
            {
                None
            }
            (OutcomeValue::Index(_), ObservedValue::Index(SymbolValue::Nat(_))) => None,
            (
                OutcomeValue::Range(_, _),
                ObservedValue::Range {
                    start: SymbolValue::Nat(_),
                    end: SymbolValue::Nat(_),
                },
            ) => None,
            (OutcomeValue::Tensor(tensor), ObservedValue::Tensor(observed)) => {
                tensor_geometry(&tensor, observed)?
            }
            _ => Some("result kind or scalar dtype differs".into()),
        };
        if let Some(reason) = geometry {
            return Ok(mismatch(subject(), &reason));
        }
    }
    for (expected, observed) in reference.inputs().zip(&actual.inputs) {
        allowance(1)?;
        if expected.ordinal() != observed.ordinal {
            return Ok(mismatch(
                ComparisonSubject::Input(expected.ordinal()),
                "tensor input ordinal differs",
            ));
        }
        if let Some(reason) = tensor_geometry(&expected.tensor(), &observed.tensor)? {
            return Ok(mismatch(
                ComparisonSubject::Input(expected.ordinal()),
                &reason,
            ));
        }
    }
    // Shared input identity is a storage contract, independently of floating
    // tolerance and of any allowed numerical associations in the invocation;
    // a host port, which the kernel never accesses, keeps it too.
    for (expected, observed) in reference.inputs().zip(&actual.inputs) {
        let tensor = expected.tensor();
        if matches!(expected.access(), TensorAccess::Shared | TensorAccess::Host { .. }) {
            allowance(tensor.element_count() as u64)?;
            let bytes = tensor
                .canonical_bytes()
                .map_err(ComparisonError::Contract)?
                .ok_or_else(|| {
                    ComparisonError::Contract(
                        "shared input does not expose its complete canonical backing".into(),
                    )
                })?;
            for (left, right) in bytes.chunks(1024).zip(observed.tensor.bytes.chunks(1024)) {
                allowance(left.len() as u64)?;
                if left != right {
                    return Ok(mismatch(
                        ComparisonSubject::Input(expected.ordinal()),
                        "read-only input bytes changed",
                    ));
                }
            }
        } else if !matches!(
            registry::representation_info(tensor.representation()).kind,
            registry::RepresentationKind::Dense(_)
        ) {
            unsupported.get_or_insert_with(|| {
                "writable encoded state comparison is unavailable".to_owned()
            });
        }
    }
    let parallel_prefix = reference
        .relation()
        .is_some_and(|relation| !relation.parallel_regions().is_empty())
        && (!matches!(reference.termination(), SourceTermination::Returned(_))
            || !matches!(actual.termination, SourceTermination::Returned(_)));
    let mut difference = match (reference.termination(), &actual.termination) {
        (SourceTermination::Returned(_), SourceTermination::Returned(_)) => None,
        (SourceTermination::Failed(expected), SourceTermination::Failed(observed)) => {
            if expected.cause != observed.cause {
                Some(Difference {
                    subject: ComparisonSubject::Invocation,
                    coordinate: None,
                    message: "source failure cause differs".into(),
                    metrics: None,
                })
            } else if expected.event.body() == observed.event.body()
                && expected.event != observed.event
            {
                Some(Difference {
                    subject: ComparisonSubject::Invocation,
                    coordinate: None,
                    message: "source failure event differs within the same checked body".into(),
                    metrics: None,
                })
            } else {
                if expected.event != observed.event {
                    unsupported.get_or_insert_with(|| {
                        "source failure event correspondence is not established".into()
                    });
                }
                None
            }
        }
        _ => Some(Difference {
            subject: ComparisonSubject::Invocation,
            coordinate: None,
            message: "source termination differs".into(),
            metrics: None,
        }),
    };
    for (expected, observed) in reference.results().zip(results) {
        let name = output_name(expected.path());
        let subject = || ComparisonSubject::Result(expected.path().to_vec());
        let result = match (expected.value(), &observed.value) {
            (OutcomeValue::Scalar(value), ObservedValue::Scalar(actual)) => {
                allowance(1)?;
                let actual = scalar(actual.clone()).expect("geometry checked").1;
                element_difference(policy, &name, value.dtype(), value.bits(), actual).map(
                    |(message, metrics)| Difference {
                        subject: subject(),
                        coordinate: None,
                        message,
                        metrics: Some(metrics),
                    },
                )
            }
            (OutcomeValue::Index(value), ObservedValue::Index(SymbolValue::Nat(actual))) => {
                allowance(1)?;
                (value != actual).then(|| Difference {
                    subject: subject(),
                    coordinate: None,
                    message: format!("expected index {value}, actual {actual}"),
                    metrics: None,
                })
            }
            (
                OutcomeValue::Range(start, end),
                ObservedValue::Range {
                    start: SymbolValue::Nat(actual_start),
                    end: SymbolValue::Nat(actual_end),
                },
            ) => {
                allowance(2)?;
                (start != actual_start || end != actual_end).then(|| Difference {
                    subject: subject(),
                    coordinate: None,
                    message: format!(
                        "expected range {start}..{end}, actual {actual_start}..{actual_end}"
                    ),
                    metrics: None,
                })
            }
            (OutcomeValue::Tensor(tensor), ObservedValue::Tensor(actual)) => {
                match tensor_difference(&tensor, actual, policy, &name, allowance)? {
                    TensorComparison::Match => None,
                    TensorComparison::Difference(index, message, metrics) => Some(Difference {
                        subject: subject(),
                        coordinate: Some(coordinate(tensor.shape(), index)),
                        message,
                        metrics: Some(metrics),
                    }),
                    TensorComparison::Unsupported(reason) => {
                        unsupported.get_or_insert(reason);
                        None
                    }
                }
            }
            _ => unreachable!("geometry checked"),
        };
        if difference.is_none() {
            difference = result;
        }
    }
    for (expected, observed) in reference.inputs().zip(&actual.inputs) {
        let tensor = expected.tensor();
        if matches!(expected.access(), TensorAccess::Shared | TensorAccess::Host { .. })
            || !matches!(
                registry::representation_info(tensor.representation()).kind,
                registry::RepresentationKind::Dense(_)
            )
        {
            continue;
        }
        match tensor_difference(
            &tensor,
            &observed.tensor,
            policy,
            &super::input_subject(expected.ordinal()),
            allowance,
        )? {
            TensorComparison::Match => {}
            TensorComparison::Difference(index, message, metrics) => {
                difference.get_or_insert_with(|| Difference {
                    subject: ComparisonSubject::Input(expected.ordinal()),
                    coordinate: Some(coordinate(tensor.shape(), index)),
                    message,
                    metrics: Some(metrics),
                });
            }
            TensorComparison::Unsupported(reason) => {
                unsupported.get_or_insert(reason);
            }
        }
    }
    if let Some(difference) = difference {
        let numerical_freedom = difference.metrics.is_some()
            && reference
                .relation()
                .is_some_and(|relation| !relation.associations().is_empty());
        if parallel_prefix || numerical_freedom {
            return Ok(Comparison::Unsupported(format!("{:?}: disagreement with an allowed representative cannot decide relation membership", difference.subject)));
        }
        return Ok(Comparison::Mismatch(difference));
    }
    Ok(unsupported.map_or(Comparison::Match, Comparison::Unsupported))
}
fn mismatch(subject: ComparisonSubject, message: &str) -> Comparison {
    Comparison::Mismatch(Difference {
        subject,
        coordinate: None,
        message: message.into(),
        metrics: None,
    })
}
fn tensor_geometry(
    reference: &TensorReader<'_>,
    actual: &ObservedTensor,
) -> Result<Option<String>, ComparisonError> {
    if reference.shape() != actual.shape || reference.representation() != actual.representation {
        return Ok(Some("tensor shape or representation differs".into()));
    }
    let bytes = reference
        .canonical_byte_len()
        .map_err(ComparisonError::Contract)?;
    if bytes != actual.bytes.len() {
        return Ok(Some(format!(
            "expected {bytes} tensor bytes, actual {}",
            actual.bytes.len()
        )));
    }
    Ok(None)
}
enum TensorComparison {
    Match,
    Difference(usize, String, ElementComparison),
    Unsupported(String),
}
fn tensor_difference(
    reference: &TensorReader<'_>,
    actual: &ObservedTensor,
    policy: &PrecisionPolicy,
    name: &str,
    allowance: &mut impl FnMut(u64) -> Result<(), ComparisonError>,
) -> Result<TensorComparison, ComparisonError> {
    let registry::RepresentationKind::Dense(dtype) =
        registry::representation_info(reference.representation()).kind
    else {
        return Ok(TensorComparison::Unsupported(
            "encoded numerical comparison is unavailable".into(),
        ));
    };
    let mut first = None;
    for (index, bytes) in actual
        .bytes
        .chunks_exact(dtype.bytes() as usize)
        .enumerate()
    {
        allowance(1)?;
        let expected = reference
            .read_bits(index)
            .map_err(ComparisonError::Contract)?;
        let value = decode(dtype, bytes);
        if let Some((message, metrics)) = element_difference(policy, name, dtype, expected, value) {
            if first.is_none() {
                first = Some(TensorComparison::Difference(index, message, metrics));
            }
        }
    }
    Ok(first.unwrap_or(TensorComparison::Match))
}
fn element_difference(
    policy: &PrecisionPolicy,
    name: &str,
    dtype: DType,
    expected: u64,
    actual: u64,
) -> Option<(String, ElementComparison)> {
    let metrics = compare_element_bits(policy, name, dtype, expected, actual);
    (!metrics.accepted).then(|| {
        (
            format!(
                "expected {:?}, actual {:?}",
                ReferenceScalar::from_bits(dtype, expected),
                ReferenceScalar::from_bits(dtype, actual),
            ),
            metrics,
        )
    })
}
fn scalar(value: SymbolValue) -> Option<(DType, u64)> {
    Some(match value {
        SymbolValue::F32(v) => (DType::F32, u64::from(v.to_bits())),
        SymbolValue::F16(v) => (DType::F16, u64::from(v)),
        SymbolValue::BF16(v) => (DType::BF16, u64::from(v)),
        SymbolValue::I32(v) => (DType::I32, u64::from(v as u32)),
        SymbolValue::U32(v) => (DType::U32, u64::from(v)),
        SymbolValue::U64(v) => (DType::U64, v),
        SymbolValue::Bool(v) => (DType::Bool, u64::from(v)),
        _ => return None,
    })
}
fn decode(dtype: DType, bytes: &[u8]) -> u64 {
    match dtype {
        DType::F32 | DType::I32 | DType::U32 => {
            u64::from(u32::from_le_bytes(bytes.try_into().unwrap()))
        }
        DType::F16 | DType::BF16 => u64::from(u16::from_le_bytes(bytes.try_into().unwrap())),
        DType::U64 => u64::from_le_bytes(bytes.try_into().unwrap()),
        DType::Bool => u64::from(bytes[0] != 0),
    }
}
fn output_name(path: &[u32]) -> String {
    if path.is_empty() {
        "value".into()
    } else {
        format!(
            "r{}",
            path.iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join("_")
        )
    }
}
fn coordinate(shape: &[usize], mut index: usize) -> Vec<usize> {
    let mut result = vec![0; shape.len()];
    for (coordinate, extent) in result.iter_mut().zip(shape).rev() {
        *coordinate = index % extent;
        index /= extent;
    }
    result
}
