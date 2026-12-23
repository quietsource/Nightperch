//! Controlled resident trials use ordinary selected-executable admission.
use super::*;
use seismic_compiler::feedback::{
    CaseArgument, ControlledObserver, Observation, ObservationError, ObservationRequest,
};
use seismic_compiler::numerics::{
    compare_outcome, Comparison, ComparisonError, ObservedInput, ObservedInvocation,
    ObservedResult, ObservedTensor, ObservedValue, ValidationCase, ValidationObservation,
};
use seismic_lang::failure::SourceTermination;
use seismic_lang::interp::{Arg, Interpreter, OracleOutcome, TensorData};
use seismic_lang::types::DType;
use std::time::{Duration, Instant};

pub(super) struct Observer<T: TargetFamily, E: NativeExecutor<T>> {
    device: Arc<Opened<T, E>>,
    /// What the trials' inputs and runs are charged to: the charges the
    /// preparation was asked through, its caller's.
    charges: crate::memory::Charges,
}
impl<T: TargetFamily, E: NativeExecutor<T>> Observer<T, E> {
    pub(super) fn new(device: Arc<Opened<T, E>>, charges: crate::memory::Charges) -> Self {
        Self { device, charges }
    }
}

enum Input {
    Tensor {
        tensor: Arc<TensorInner>,
        bytes: Vec<u8>,
    },
    Scalar(crate::api::kernel::EncodedScalar),
}
impl Input {
    fn append(&self, args: &mut EncodedArgs) -> Result<(), ObservationError> {
        match self {
            Self::Tensor { tensor, bytes } => {
                tensor.write_from_host(bytes).map_err(tensor_error)?;
                args.push_tensor(tensor.clone());
            }
            Self::Scalar(value) => args.push_scalar(value.clone()),
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum CheckedTensorKind {
    Dense(DType),
    Packed(&'static registry::PackedPacketLayout),
}
impl CheckedTensorKind {
    fn from_representation(representation: RepresentationId) -> Result<Self, ObservationError> {
        match &registry::representation_info(representation).kind {
            registry::RepresentationKind::Dense(dtype) => Ok(Self::Dense(*dtype)),
            registry::RepresentationKind::Packed(packet) => Ok(Self::Packed(packet)),
            registry::RepresentationKind::External(_) => Err(ObservationError::Unsupported(
                "external conversion-source input needs a registered finite-content recipe".into(),
            )),
            registry::RepresentationKind::PackedRows(_) => Err(ObservationError::Unsupported(
                registry::ROW_LAYOUT_IS_NATIVE_ONLY.into(),
            )),
        }
    }
}

enum CheckedArgument<'a> {
    Tensor {
        representation: RepresentationId,
        kind: CheckedTensorKind,
        extents: &'a [u64],
    },
    Scalar(&'a SymbolValue),
    Index(&'a seismic_lang::expr::BigUint),
    Range {
        start: &'a seismic_lang::expr::BigUint,
        end: &'a seismic_lang::expr::BigUint,
    },
}

enum ReferenceState<'a> {
    Pending(Interpreter<'a>),
    Completed(OracleOutcome),
}

impl<T: TargetFamily, E: NativeExecutor<T>> ControlledObserver<T, E::Handle> for Observer<T, E> {
    fn environment(&mut self) -> Result<[u8; 32], ObservationError> {
        let mut digest =
            seismic_ir::identity::StructureDigest::new("seismic-controlled-observer-v6");
        digest.bytes(&self.device.device_description().identity().fingerprint);
        Ok(digest.finish())
    }
    fn observe(
        &mut self,
        request: ObservationRequest<'_, T, E::Handle>,
    ) -> Result<Observation, ObservationError> {
        self.run_case(request, None)
            .map(|(observation, _)| observation)
    }
    fn validate(
        &mut self,
        request: ObservationRequest<'_, T, E::Handle>,
        case: ValidationCase,
    ) -> Result<ValidationObservation, ObservationError> {
        self.run_case(request, Some(case))?.1.ok_or_else(|| {
            ObservationError::InvalidCase(
                "diagnostic validation requires one completed trial".into(),
            )
        })
    }
}

impl<T: TargetFamily, E: NativeExecutor<T>> Observer<T, E> {
    fn run_case(
        &mut self,
        request: ObservationRequest<'_, T, E::Handle>,
        validation: Option<ValidationCase>,
    ) -> Result<(Observation, Option<ValidationObservation>), ObservationError> {
        if validation.is_some() && (request.protocol.warmup != 0 || request.protocol.trials != 1) {
            return Err(ObservationError::InvalidCase(
                "diagnostic validation executes exactly one corpus case".into(),
            ));
        }
        if request.case.arguments.len() != request.invocation().schema().parameters().len() {
            return Err(ObservationError::InvalidCase(
                "case argument arity differs from the entry schema".into(),
            ));
        }
        check_deadline(&request)?;
        let mut diagnostic = None;
        let support = seismic_compiler::feedback::assess_observation_support(request.reference)?;
        let started = Instant::now();
        let mut required = 0u64;
        let mut reference_input_bytes = 0u64;
        let mut construction_temporary = 0u64;
        let mut checked_arguments = Vec::with_capacity(request.case.arguments.len());
        for argument in &request.case.arguments {
            match argument {
                CaseArgument::Tensor {
                    representation,
                    extents,
                } => {
                    let kind = CheckedTensorKind::from_representation(*representation)?;
                    let elements = extents
                        .iter()
                        .try_fold(1u64, |count, extent| count.checked_mul(*extent))
                        .ok_or_else(|| {
                            ObservationError::InvalidCase("input element count overflow".into())
                        })?;
                    if elements > request.reference_work_limit {
                        return Err(ObservationError::ReferenceLimit {
                            work_limit: request.reference_work_limit,
                        });
                    }
                    let layout = crate::layout::canonical(*representation, extents)
                        .map_err(ObservationError::Execution)?;
                    let shape = extents
                        .iter()
                        .map(|extent| usize::try_from(*extent))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| {
                            ObservationError::InvalidCase(
                                "input rank exceeds host address space".into(),
                            )
                        })?;
                    let reference_bytes = TensorData::allocation_bytes(*representation, &shape)
                        .map_err(ObservationError::InvalidCase)?;
                    // Persistent input payloads: native buffer, host restore image,
                    // and reference backing. Oracle-owned view maps are charged by
                    // the interpreter's own live allocation ledger during replay.
                    required = required.saturating_add(layout.byte_len.saturating_mul(2));
                    reference_input_bytes = reference_input_bytes.saturating_add(reference_bytes);
                    let temporary = match kind {
                        CheckedTensorKind::Dense(_) => 0,
                        CheckedTensorKind::Packed(packet) => {
                            let info = registry::representation_info(*representation);
                            let recipe = registry::decode_recipe(*representation, info.decoded)
                                .ok_or_else(|| {
                                    ObservationError::Unsupported(
                                        "packed input has no reference decoder".into(),
                                    )
                                })?;
                            // The packet clone, decoded group and decoder workspace
                            // coexist during registry validation of one packet.
                            let validation = u64::from(packet.packet_size)
                                .saturating_add(
                                    u64::from(packet.group)
                                        .saturating_mul(std::mem::size_of::<f64>() as u64),
                                )
                                .saturating_add(
                                    (recipe.temporary_count() as u64)
                                        .saturating_mul(std::mem::size_of::<f64>() as u64),
                                );
                            layout.byte_len.max(validation)
                        }
                    };
                    construction_temporary = construction_temporary.max(temporary);
                    checked_arguments.push(CheckedArgument::Tensor {
                        representation: *representation,
                        kind,
                        extents,
                    });
                }
                CaseArgument::Scalar(value) => {
                    checked_arguments.push(CheckedArgument::Scalar(value));
                }
                CaseArgument::Index(value) => {
                    checked_arguments.push(CheckedArgument::Index(value));
                }
                CaseArgument::Range { start, end } => {
                    checked_arguments.push(CheckedArgument::Range { start, end });
                }
            }
        }
        let construction_peak = required
            .saturating_add(reference_input_bytes)
            .saturating_add(construction_temporary);
        if construction_peak > request.memory_limit {
            return Err(ObservationError::Capacity {
                required: construction_peak.into(),
                limit: request.memory_limit,
            });
        }
        let mut reference = Interpreter::from_view(request.reference);
        let mut reference_args = Vec::new();
        let mut inputs = Vec::new();
        let mut random = request.case.seed;
        for (ordinal, argument) in checked_arguments.into_iter().enumerate() {
            check_deadline(&request)?;
            match argument {
                CheckedArgument::Tensor {
                    representation,
                    kind,
                    extents,
                } => {
                    let name = &request.invocation().schema().parameters()[ordinal].name;
                    let assumption = match request.precision {
                        PrecisionPolicy::Bounded { inputs, .. } => inputs
                            .get(name)
                            .map(|range| (range.minimum.get(), range.maximum.get())),
                        _ => None,
                    };
                    let (bytes, data) = match kind {
                        CheckedTensorKind::Packed(layout) => {
                            let bytes = packed_input(
                                representation,
                                layout,
                                extents,
                                assumption,
                                &mut random,
                            )?;
                            let data = TensorData::encoded(
                                representation,
                                extents.iter().map(|n| *n as usize).collect(),
                                bytes.clone(),
                            )
                            .map_err(ObservationError::InvalidCase)?;
                            (bytes, data)
                        }
                        CheckedTensorKind::Dense(dtype) => {
                            let count = extents
                                .iter()
                                .try_fold(1usize, |count, extent| {
                                    count.checked_mul(usize::try_from(*extent).ok()?)
                                })
                                .ok_or_else(|| {
                                    ObservationError::InvalidCase(
                                        "input geometry overflows host address space".into(),
                                    )
                                })?;
                            let mut bytes = Vec::with_capacity(count * dtype.bytes() as usize);
                            for element in 0..count {
                                let rounded = match validation {
                                    Some(case) => validation_input_value(
                                        dtype,
                                        assumption,
                                        case,
                                        element,
                                        &mut random,
                                    )?,
                                    None => dense_input_value(dtype, assumption, &mut random)?,
                                };
                                encode(dtype, rounded, &mut bytes);
                            }
                            let shape = extents.iter().map(|extent| *extent as usize).collect();
                            let data = TensorData::dense_from_bytes(dtype, shape, bytes.clone())
                                .map_err(ObservationError::InvalidCase)?;
                            (bytes, data)
                        }
                    };
                    reference_args.push(Arg::Tensor(reference.add_tensor(data)));
                    let tensor = Arc::new(
                        TensorInner::from_host(
                            &self.charges,
                            representation,
                            extents,
                            &bytes,
                        )
                        .map_err(tensor_error)?,
                    );
                    inputs.push(Input::Tensor { tensor, bytes });
                }
                CheckedArgument::Scalar(value) => {
                    let (encoded, value) = scalar(value.clone())?;
                    inputs.push(Input::Scalar(encoded));
                    reference_args.push(Arg::Scalar(value));
                }
                CheckedArgument::Index(value) => {
                    inputs.push(Input::Scalar(crate::api::kernel::EncodedScalar::Index(
                        value.clone(),
                    )));
                    reference_args.push(Arg::Index(value.clone()));
                }
                CheckedArgument::Range { start, end } => {
                    inputs.push(Input::Scalar(crate::api::kernel::EncodedScalar::Range {
                        start: start.clone(),
                        end: end.clone(),
                    }));
                    reference_args.push(Arg::Range(start.clone(), end.clone()));
                }
            }
        }
        let mut setup_time = started.elapsed();
        let mut checking_time = Duration::ZERO;
        let mut samples = Vec::new();
        // Reference execution occurs after ordinary admission establishes the
        // complete implementation's resource footprint, outside the timing endpoint.
        let mut reference_state = ReferenceState::Pending(reference);
        let mut remaining_work = request.reference_work_limit;
        for trial in 0..request
            .protocol
            .warmup
            .saturating_add(request.protocol.trials)
        {
            check_deadline(&request)?;
            let setup = Instant::now();
            let mut args = EncodedArgs::new();
            for input in &inputs {
                input.append(&mut args)?;
            }
            let admitted = workflow::native::admit_trial(
                &self.device,
                request.executable,
                args,
                request
                    .memory_limit
                    .saturating_sub(required)
                    .saturating_sub(match &reference_state {
                        ReferenceState::Pending(_) => reference_input_bytes,
                        ReferenceState::Completed(outcome) => outcome.retained_payload_bytes(),
                    }),
                &self.charges,
            )
            .map_err(call_error)?;
            {
                let mut invocations = admitted.invocation_values();
                let actual = invocations.next().expect("a trial admits one invocation");
                assert!(
                    invocations.next().is_none(),
                    "a trial admits one invocation"
                );
                validate_case_bindings(
                    request.invocation().schema(),
                    &request.case.values,
                    actual,
                )?;
            }
            let total = required.saturating_add(admitted.allocated_bytes());
            if total > request.memory_limit {
                return Err(ObservationError::Capacity {
                    required: total.into(),
                    limit: request.memory_limit,
                });
            }
            setup_time += setup.elapsed();
            let outcome = match reference_state {
                ReferenceState::Pending(interpreter) => {
                    let check = Instant::now();
                    let outcome = interpreter
                        .run_bounded_with_memory(
                            &reference_args,
                            request.reference_work_limit,
                            request.memory_limit.saturating_sub(total),
                        )
                        .map_err(|error| match error {
                            seismic_lang::interp::OracleError::InterpreterDefect(reason) => {
                                ObservationError::Contract(reason)
                            }
                            seismic_lang::interp::OracleError::InvalidInvocation(reason) => {
                                ObservationError::InvalidCase(reason)
                            }
                            seismic_lang::interp::OracleError::WorkLimit { limit } => {
                                ObservationError::ReferenceLimit { work_limit: limit }
                            }
                            seismic_lang::interp::OracleError::MemoryLimit { required, .. } => {
                                ObservationError::Capacity {
                                    required: total.saturating_add(required).into(),
                                    limit: request.memory_limit,
                                }
                            }
                        })?;
                    remaining_work = remaining_work.checked_sub(outcome.work_units()).ok_or(
                        ObservationError::ReferenceLimit {
                            work_limit: request.reference_work_limit,
                        },
                    )?;
                    checking_time += check.elapsed();
                    outcome
                }
                ReferenceState::Completed(outcome) => outcome,
            };
            check_deadline(&request)?;
            let timer = Instant::now();
            let completed = admitted
                .submit()
                .map_err(call_error)?
                .complete()
                .map_err(call_error)?;
            let elapsed = timer.elapsed();
            let check = Instant::now();
            let termination = match completed.outcome().map_err(call_error)? {
                SourceTermination::Returned(mut groups) => {
                    assert_eq!(groups.len(), 1, "single trial has one output group");
                    SourceTermination::Returned(groups.pop().unwrap())
                }
                SourceTermination::Failed(failure) => SourceTermination::Failed(failure.failure),
            };
            let stopped = matches!(&termination, SourceTermination::Failed(_));
            let live = total.saturating_add(outcome.retained_payload_bytes());
            // The completed owner retains admission permits and backing until
            // all observable prefix state has been copied into this observation.
            let actual = capture_invocation(&request, termination, &inputs, live, |tensor| {
                completed.read_tensor(tensor)
            })?;
            drop(completed);
            if validation.is_some() {
                diagnostic = Some(ValidationObservation {
                    reference: outcome,
                    actual,
                    remaining_work,
                });
                checking_time += check.elapsed();
                if !stopped && trial >= request.protocol.warmup {
                    samples.push(elapsed);
                }
                break;
            }
            let mut allowance = |units| {
                if request
                    .deadline
                    .is_some_and(|deadline| Instant::now() >= deadline)
                {
                    return Err(ComparisonError::Resource(
                        "observation deadline expired".into(),
                    ));
                }
                remaining_work = remaining_work.checked_sub(units).ok_or_else(|| {
                    ComparisonError::Resource("checking work limit exceeded".into())
                })?;
                Ok(())
            };
            match compare_outcome(
                &outcome,
                &actual,
                request.precision,
                &mut allowance,
            )
            .map_err(|error| match error {
                ComparisonError::Resource(_)
                    if request
                        .deadline
                        .is_some_and(|deadline| Instant::now() >= deadline) =>
                {
                    ObservationError::DeadlineExpired
                }
                ComparisonError::Resource(_) => ObservationError::ReferenceLimit {
                    work_limit: request.reference_work_limit,
                },
                ComparisonError::Contract(reason) => ObservationError::Contract(reason),
            })? {
                Comparison::Match => {}
                Comparison::Mismatch(reason) => {
                    return Err(ObservationError::IncorrectResult(format!("{reason:?}")));
                }
                Comparison::Unsupported(reason) => {
                    return Err(ObservationError::Unsupported(reason));
                }
            }
            reference_state = ReferenceState::Completed(outcome);
            checking_time += check.elapsed();
            if stopped {
                return Err(ObservationError::Unsupported(
                    "completed source failure has no timing sample".into(),
                ));
            }
            if trial >= request.protocol.warmup {
                samples.push(elapsed);
            }
        }
        Ok((
            Observation {
                support,
                samples,
                setup_time,
                checking_time,
                environment: self.environment()?,
            },
            diagnostic,
        ))
    }
}

fn same_binding(expected: SymbolValue, actual: SymbolValue) -> bool {
    match (expected, actual) {
        (SymbolValue::F32(a), SymbolValue::F32(b)) => a.to_bits() == b.to_bits(),
        (a, b) => a == b,
    }
}

fn validate_case_bindings(
    schema: &seismic_lang::entry::CallSchema,
    requested: &seismic_lang::expr::compiled::InvocationValues,
    inferred: &seismic_lang::expr::compiled::InvocationValues,
) -> Result<(), ObservationError> {
    use seismic_lang::entry::ParameterKind;
    let mut symbols = schema
        .dimensions()
        .iter()
        .map(|dimension| dimension.symbol)
        .collect::<Vec<_>>();
    for parameter in schema.parameters() {
        match &parameter.kind {
            ParameterKind::Scalar { symbol, .. } | ParameterKind::Index { symbol, .. } => {
                symbols.push(*symbol)
            }
            ParameterKind::Range { start, end, .. } => {
                symbols.push(*start);
                symbols.push(*end);
            }
            ParameterKind::Tensor { .. } => {}
        }
    }
    for symbol in symbols {
        if !matches!((requested.get(symbol), inferred.get(symbol)), (Some(a), Some(b)) if same_binding(a.clone(), b.clone()))
        {
            return Err(ObservationError::InvalidCase(
                "constructed arguments do not reproduce the requested invocation point".into(),
            ));
        }
    }
    Ok(())
}

fn random_bits(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

/// Generate in the representation's value domain. Integer and Boolean inputs
/// must not be obtained by truncating a continuous floating-point distribution.
fn dense_input_value(
    dtype: DType,
    assumption: Option<(f64, f64)>,
    random: &mut u64,
) -> Result<f64, ObservationError> {
    let bits = random_bits(random);
    let integer_bounds = match dtype {
        DType::I32 => Some((i32::MIN as f64, i32::MAX as f64)),
        DType::U32 => Some((0.0, u32::MAX as f64)),
        DType::U64 => Some((0.0, (1u64 << 53) as f64)),
        DType::Bool => Some((0.0, 1.0)),
        DType::F32 | DType::F16 | DType::BF16 => None,
    };
    if let Some((minimum, maximum)) = integer_bounds {
        // Small finite defaults are content recipes, not inferred index bounds.
        // Ordinary reference admission still checks all content-based accesses.
        let (low, high) = assumption.unwrap_or((0.0, 1.0));
        let low = low.ceil().max(minimum);
        let high = high.floor().min(maximum);
        if !low.is_finite() || !high.is_finite() || low > high {
            return Err(ObservationError::Unsupported(format!(
                "input assumption contains no representable {dtype:?} integer"
            )));
        }
        let low = low as i64;
        let count = (high as i64 - low + 1) as u64;
        let offset = ((u128::from(bits) * u128::from(count)) >> 64) as i64;
        return Ok((low + offset) as f64);
    }
    let (low, high) = assumption.unwrap_or((-1.0, 1.0));
    let unit = (bits >> 11) as f64 / ((1u64 << 53) as f64);
    let value = seismic_lang::interp::round_to(dtype, low * (1.0 - unit) + high * unit);
    if !value.is_finite() || value < low || value > high {
        return Err(ObservationError::Unsupported(format!(
            "input assumption needs a representable {dtype:?} recipe"
        )));
    }
    Ok(value)
}

/// The registry defines packet structure and interpretation. Generate plane
/// contents, then require its own semantic decoder to confirm finite values and
/// any declared input assumption. No representation names enter the recipe.
fn packed_input(
    representation: RepresentationId,
    layout: &registry::PackedPacketLayout,
    extents: &[u64],
    assumption: Option<(f64, f64)>,
    random: &mut u64,
) -> Result<Vec<u8>, ObservationError> {
    let canonical =
        crate::layout::canonical(representation, extents).map_err(ObservationError::Execution)?;
    let byte_len = usize::try_from(canonical.byte_len).map_err(|_| {
        ObservationError::Unsupported("packet input exceeds host address space".into())
    })?;
    let mut bytes = vec![0; byte_len];
    for packet in bytes.chunks_exact_mut(layout.packet_size as usize) {
        let mut accepted = false;
        for _ in 0..32 {
            for plane in &layout.planes {
                let storage = &mut packet
                    [plane.offset as usize..(plane.offset + plane.bytes_per_group) as usize];
                match plane.encoding {
                    registry::PlaneEncoding::Dense(dtype) => {
                        for element in storage.chunks_exact_mut(dtype.bytes() as usize) {
                            let unit = (random_bits(random) >> 11) as f64 / ((1u64 << 53) as f64);
                            let value = seismic_lang::interp::round_to(dtype, 2.0 * unit - 1.0);
                            let mut encoded = Vec::with_capacity(element.len());
                            encode(dtype, value, &mut encoded);
                            element.copy_from_slice(&encoded);
                        }
                    }
                    registry::PlaneEncoding::Packed { .. }
                    | registry::PlaneEncoding::Grid(_)
                    | registry::PlaneEncoding::SignedLocal { .. }
                    | registry::PlaneEncoding::FloatCode { .. } => {
                        for byte in storage {
                            *byte = random_bits(random) as u8;
                        }
                    }
                }
            }
            let reference =
                TensorData::encoded(representation, vec![layout.group as usize], packet.to_vec())
                    .map_err(ObservationError::InvalidCase)?;
            if reference
                .values()
                .map_err(ObservationError::InvalidCase)?
                .iter()
                .all(|value| {
                    value.is_finite()
                        && assumption.is_none_or(|(low, high)| *value >= low && *value <= high)
                })
            {
                accepted = true;
                break;
            }
        }
        if !accepted {
            return Err(ObservationError::Unsupported("no finite packed input satisfying the declared range was found within the recipe limit".into()));
        }
    }
    Ok(bytes)
}

fn call_error(error: CallError) -> ObservationError {
    match error {
        CallError::Execution(error) => match error.capacity_refusal() {
            Some((required, available)) => ObservationError::Capacity {
                required: required.into(),
                limit: available,
            },
            None => ObservationError::Execution(error),
        },
        CallError::Invocation(InvocationError::AllocationCapacity {
            required,
            available,
        }) => ObservationError::Capacity {
            required,
            limit: available,
        },
        other => ObservationError::InvalidCase(format!("trial admission: {other:?}")),
    }
}
fn tensor_error(error: crate::api::TensorError) -> ObservationError {
    match error {
        crate::api::TensorError::Execution(error) => ObservationError::Execution(error),
        other => ObservationError::InvalidCase(other.to_string()),
    }
}
fn scalar(
    value: SymbolValue,
) -> Result<
    (
        crate::api::kernel::EncodedScalar,
        seismic_lang::reference_math::ReferenceScalar,
    ),
    ObservationError,
> {
    use crate::api::kernel::EncodedScalar as S;
    use seismic_lang::reference_math::ReferenceScalar as R;
    Ok(match value {
        SymbolValue::F32(value) => (S::F32Bits(value.to_bits()), R::F32(value.to_bits())),
        SymbolValue::F16(value) => (S::F16(value), R::F16(value)),
        SymbolValue::BF16(value) => (S::BF16(value), R::BF16(value)),
        SymbolValue::I32(value) => (S::I32(value), R::I32(value)),
        SymbolValue::U32(value) => (S::U32(value), R::U32(value)),
        SymbolValue::Bool(value) => (S::Bool(value), R::Bool(value)),
        _ => {
            return Err(ObservationError::InvalidCase(
                "index sort cannot encode a scalar parameter".into(),
            ));
        }
    })
}

fn encode(dtype: DType, value: f64, bytes: &mut Vec<u8>) {
    match dtype {
        DType::F32 => bytes.extend_from_slice(&(value as f32).to_le_bytes()),
        DType::F16 => bytes.extend_from_slice(&registry::f16_bits(value as f32).to_le_bytes()),
        DType::BF16 => bytes.extend_from_slice(
            &((registry::bf16_round(value as f32).to_bits() >> 16) as u16).to_le_bytes(),
        ),
        DType::I32 => bytes.extend_from_slice(&(value as i32).to_le_bytes()),
        DType::U32 => bytes.extend_from_slice(&(value as u32).to_le_bytes()),
        DType::U64 => bytes.extend_from_slice(&(value as u64).to_le_bytes()),
        DType::Bool => bytes.push(u8::from(value != 0.0)),
    }
}
fn validation_input_value(
    dtype: DType,
    assumption: Option<(f64, f64)>,
    case: ValidationCase,
    ordinal: usize,
    random: &mut u64,
) -> Result<f64, ObservationError> {
    let integer = matches!(dtype, DType::I32 | DType::U32 | DType::U64 | DType::Bool);
    let default = match dtype {
        DType::I32 => (i32::MIN as f64, i32::MAX as f64),
        DType::U32 => (0.0, u32::MAX as f64),
        // The largest U64 every input value carries exactly.
        DType::U64 => (0.0, (1u64 << 53) as f64),
        DType::Bool => (0.0, 1.0),
        DType::F16 => (-65504.0, 65504.0),
        DType::BF16 => {
            let maximum = f32::from_bits(0x7f7f0000) as f64;
            (-maximum, maximum)
        }
        DType::F32 => (-(f32::MAX as f64), f32::MAX as f64),
    };
    let (low, high) = assumption.unwrap_or(default);
    let smallest = match dtype {
        DType::F16 => registry::f16_to_f32(1) as f64,
        DType::BF16 => f32::from_bits(1 << 16) as f64,
        DType::F32 => f32::from_bits(1) as f64,
        DType::I32 | DType::U32 | DType::U64 | DType::Bool => 1.0,
    };
    let value = match case {
        ValidationCase::FiniteRandom => return dense_input_value(dtype, assumption, random),
        ValidationCase::Zeros => 0.0,
        ValidationCase::AlternatingExtremes => {
            if ordinal % 2 == 0 {
                low
            } else {
                high
            }
        }
        ValidationCase::SmallMagnitude => {
            if ordinal % 2 == 0 {
                smallest
            } else {
                -smallest
            }
        }
        ValidationCase::SpecialValues if !integer && assumption.is_none() => {
            [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, smallest][ordinal % 5]
        }
        ValidationCase::SpecialValues => {
            if ordinal % 2 == 0 {
                -0.0
            } else {
                smallest
            }
        }
    };
    if !integer && !value.is_finite() {
        return Ok(seismic_lang::interp::round_to(dtype, value));
    }
    if integer {
        // Sampling a singleton uses the same representability validation as
        // random inputs, including fractional/empty bounded integer domains.
        let min = low.ceil();
        let max = high.floor();
        if min > max {
            return Err(ObservationError::Unsupported(
                "validation range has no integer".into(),
            ));
        }
        let chosen = value.round().max(min).min(max);
        return dense_input_value(dtype, Some((chosen, chosen)), random);
    }
    let bounded = if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    };
    let rounded = seismic_lang::interp::round_to(dtype, bounded);
    if !rounded.is_finite() || rounded < low || rounded > high {
        return Err(ObservationError::Unsupported(
            "validation stress case has no representable bounded value".into(),
        ));
    }
    Ok(rounded)
}

fn check_deadline<T: TargetFamily, H>(
    request: &ObservationRequest<'_, T, H>,
) -> Result<(), ObservationError> {
    if request
        .deadline
        .is_some_and(|deadline| Instant::now() >= deadline)
    {
        return Err(ObservationError::DeadlineExpired);
    }
    Ok(())
}

/// Capture native observations once, preserving typed words and canonical bytes.
fn capture_invocation<T: TargetFamily, H>(
    request: &ObservationRequest<'_, T, H>,
    termination: SourceTermination<Vec<DecodedValue>>,
    inputs: &[Input],
    live: u64,
    mut read: impl FnMut(&TensorInner) -> Result<Vec<u8>, crate::api::TensorError>,
) -> Result<ObservedInvocation, ObservationError> {
    let outputs = match &termination {
        SourceTermination::Returned(values) => values.as_slice(),
        SourceTermination::Failed(_) => &[],
    };
    let mut bytes = (outputs.len() * std::mem::size_of::<ObservedResult>()
        + inputs.len() * std::mem::size_of::<ObservedInput>()) as u64;
    for output in outputs {
        if let DecodedValue::Tensor(t) = output {
            bytes = bytes
                .saturating_add(t.byte_len())
                .saturating_add((t.extents().len() * std::mem::size_of::<usize>()) as u64);
        }
    }
    for input in inputs {
        if let Input::Tensor { tensor, .. } = input {
            bytes = bytes
                .saturating_add(tensor.byte_len())
                .saturating_add((tensor.extents().len() * std::mem::size_of::<usize>()) as u64);
        }
    }
    if matches!(&termination, SourceTermination::Returned(_)) {
        for r in request.invocation().schema().results() {
            bytes = bytes.saturating_add((r.path.len() * 4) as u64);
        }
    } else if let SourceTermination::Failed(failure) = &termination {
        bytes = bytes.saturating_add(std::mem::size_of_val(failure) as u64);
        if let seismic_lang::failure::SourceFailureCause::Check(
            seismic_lang::entry::CheckReason::Custom(text),
        ) = &failure.cause
        {
            bytes = bytes.saturating_add(text.capacity() as u64);
        }
    }
    let required = live.checked_add(bytes).unwrap_or(u64::MAX);
    if required > request.memory_limit {
        return Err(ObservationError::Capacity {
            required: required.into(),
            limit: request.memory_limit,
        });
    }
    let mut tensor = |t: &TensorInner| -> Result<ObservedTensor, ObservationError> {
        Ok(ObservedTensor {
            representation: t.representation(),
            shape: t.extents().iter().map(|n| *n as usize).collect(),
            bytes: read(t).map_err(tensor_error)?,
        })
    };
    let mut results = Vec::with_capacity(outputs.len());
    for (ordinal, output) in outputs.iter().enumerate() {
        check_deadline(request)?;
        let value = match output {
            DecodedValue::Tensor(t) => ObservedValue::Tensor(tensor(t)?),
            DecodedValue::Scalar(value) => match value.value() {
                ArgumentValue::Index(v) => ObservedValue::Index(SymbolValue::Nat(v.clone())),
                ArgumentValue::Range { start, end } => ObservedValue::Range {
                    start: SymbolValue::Nat(start.clone()),
                    end: SymbolValue::Nat(end.clone()),
                },
                ArgumentValue::F32(v) => ObservedValue::Scalar(SymbolValue::F32(*v)),
                ArgumentValue::F16(v) => ObservedValue::Scalar(SymbolValue::F16(*v)),
                ArgumentValue::BF16(v) => ObservedValue::Scalar(SymbolValue::BF16(*v)),
                ArgumentValue::I32(v) => ObservedValue::Scalar(SymbolValue::I32(*v)),
                ArgumentValue::U32(v) => ObservedValue::Scalar(SymbolValue::U32(*v)),
                ArgumentValue::U64(v) => ObservedValue::Scalar(SymbolValue::U64(*v)),
                ArgumentValue::Bool(v) => ObservedValue::Scalar(SymbolValue::Bool(*v)),
                _ => {
                    return Err(ObservationError::InvalidCase(
                        "non-value in completed scalar result".into(),
                    ));
                }
            },
        };
        results.push(ObservedResult {
            path: request
                .invocation()
                .schema()
                .results()
                .get(ordinal)
                .map(|r| r.path.clone())
                .unwrap_or_default(),
            value,
        });
    }
    let mut final_inputs = Vec::with_capacity(inputs.len());
    for (ordinal, input) in inputs.iter().enumerate() {
        check_deadline(request)?;
        if let Input::Tensor { tensor: t, .. } = input {
            final_inputs.push(ObservedInput {
                ordinal,
                tensor: tensor(t)?,
            });
        }
    }
    Ok(ObservedInvocation {
        termination: match termination {
            SourceTermination::Returned(_) => SourceTermination::Returned(results),
            SourceTermination::Failed(failure) => SourceTermination::Failed(failure),
        },
        inputs: final_inputs,
    })
}
