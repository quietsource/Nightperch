//! Semantic oracle over a monomorphized [`LogicalEntry`]. Deterministic
//! programs return one value; unordered floating associations return an
//! explicit allowed-outcome relation plus one non-authoritative witness.
//!
//! This is not a second compilation or production path. It executes the
//! sealed reference candidate of each semantic family in source order and is
//! used only by differential validation. It consumes no SIR, checker symbols,
//! ABI layouts, schedules, or backend code.

mod oracle;
mod scalar;
mod tensor;
pub mod value;

pub use tensor::{TensorData, decode_values, round_to};
pub use value::Value;

/// Host reference of a registered representation conversion: the canonical
/// destination bytes of `conversion` applied to the canonical source bytes of
/// a tensor of `shape` (recipe into the packet form, then the destination
/// layout's placement). `None` when `source` is not exactly the canonical
/// byte count of the conversion's source over `shape`.
pub fn repack(
    conversion: crate::ids::RepresentationConversionId,
    shape: &[usize],
    source: &[u8],
) -> Option<Vec<u8>> {
    let source_representation = crate::registry::representation_conversion_info(conversion).source;
    TensorData::encoded(source_representation, shape.to_vec(), source.to_vec()).ok()?;
    Some(oracle::repack_bytes(conversion, shape, source))
}

/// Host reference of a registered representation conversion over a source
/// tensor of `extents` given as its packets: `packets`, every packet of the
/// tensor one after another (rows in turn, a row's packets in turn), each
/// its bytes in order, wherever the source lays them (a grid's planes
/// too). The canonical destination bytes; panics unless `packets` is every
/// packet of the tensor. For tests (`fixtures`): a tensor's conversion
/// equals that of its packets gathered.
#[cfg(any(test, feature = "fixtures"))]
pub fn repack_packets(
    conversion: crate::ids::RepresentationConversionId,
    extents: &[u64],
    packets: &[u8],
) -> Vec<u8> {
    let conversion = crate::registry::representation_conversion_info(conversion);
    let matrices = conversion.source_layout.matrices(extents).expect("a source tensor's extents");
    assert_eq!(
        packets.len() as u64,
        matrices.tensor_rows() * matrices.row_packets() * u64::from(conversion.source_layout.packet_size),
        "every packet of the tensor"
    );
    oracle::place_forms(conversion, extents, oracle::forms_of_packets(conversion, packets))
}

use crate::entry::{AssociationOutcome, LogicalEntry, LogicalEntryView};
use crate::failure::{SourceFailure, SourceFailureCause, SourceTermination};
use crate::ids::NodeId;
use crate::reference_math::ReferenceScalar;
use crate::types::DType;

/// One flattened invocation argument, in [`crate::entry::CallSchema`] order.
#[derive(Clone, Debug)]
pub enum Arg {
    Tensor(usize),
    Scalar(ReferenceScalar),
    Index(num_bigint::BigUint),
    Range(num_bigint::BigUint, num_bigint::BigUint),
}

/// A reference execution of exactly one monomorphized entry.
pub struct Interpreter<'a> {
    entry: LogicalEntryView<'a>,
    runtime_symbols: oracle::RuntimeSymbols,
    tensors: Vec<TensorData>,
    work: Option<WorkBudget>,
    memory: Option<std::rc::Rc<MemoryBudget>>,
    associations: Vec<AllowedAssociation>,
    parallel_regions: Vec<NodeId>,
    metadata_reservations: Vec<MemoryReservation>,
}

struct WorkBudget {
    initial: u64,
    remaining: std::cell::Cell<u64>,
}

/// Tracks owned reference payloads, including transferred inputs. Native
/// observations are accounted by the caller before readback.
#[derive(Debug)]
struct MemoryBudget {
    limit: u64,
    live: std::cell::Cell<u64>,
    peak: std::cell::Cell<u64>,
}
#[derive(Debug)]
pub(super) struct MemoryReservation {
    budget: Option<std::rc::Rc<MemoryBudget>>,
    bytes: u64,
}
impl Drop for MemoryReservation {
    fn drop(&mut self) {
        if let Some(budget) = &self.budget {
            budget.live.set(budget.live.get() - self.bytes);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OracleError {
    InvalidInvocation(String),
    InterpreterDefect(String),
    WorkLimit { limit: u64 },
    MemoryLimit { limit: u64, required: u64 },
}
impl std::fmt::Display for OracleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInvocation(reason) => f.write_str(reason),
            Self::InterpreterDefect(reason) => write!(f, "reference interpreter defect: {reason}"),
            Self::MemoryLimit { limit, required } => {
                write!(
                    f,
                    "reference execution requires {required} live payload bytes, limit {limit}"
                )
            }
            Self::WorkLimit { limit } => {
                write!(f, "reference execution exceeded {limit} work units")
            }
        }
    }
}
impl std::error::Error for OracleError {}

/// Typed propagation inside source evaluation. Recipe failures acquire their
/// checked event at the operation dispatcher, before crossing a call boundary.
/// A contradiction of the checked entry graph is a panic, never a value here.
#[derive(Debug)]
pub(super) enum EvalError {
    Source(SourceFailure),
    Scalar(crate::reference_math::ScalarFailure),
    Service(OracleError),
}
impl From<OracleError> for EvalError {
    fn from(error: OracleError) -> Self {
        Self::Service(error)
    }
}
impl From<crate::reference_math::ScalarFailure> for EvalError {
    fn from(cause: crate::reference_math::ScalarFailure) -> Self {
        Self::Scalar(cause)
    }
}
impl EvalError {
    fn at(self, function: &crate::entry::SemanticFunction, node: NodeId) -> Self {
        match self {
            Self::Scalar(cause) => Self::Source(SourceFailure::at(
                function,
                node,
                SourceFailureCause::Scalar(cause),
            )),
            error => error,
        }
    }
}

/// Completed reference execution. All backing is owned here; no interpreter or
/// semantic arena is required to inspect it, and no writer is exposed.
#[derive(Debug)]
pub struct OracleOutcome {
    termination: SourceTermination<OracleReturns>,
    inputs: Vec<(usize, usize, crate::entry::TensorAccess)>,
    tensors: Vec<TensorData>,
    relation: Option<AllowedOutcomeRelation>,
    memory: std::rc::Rc<MemoryBudget>,
    _reservations: Vec<MemoryReservation>,
    work_units: u64,
}
#[derive(Debug)]
pub struct OracleReturns {
    values: Vec<Value>,
    results: Vec<(Vec<u32>, OutcomeKind)>,
}

#[derive(Clone, Copy, Debug)]
enum OutcomeKind {
    Tensor,
    Scalar(DType),
    Index,
    Range,
}
pub struct OutcomeResult<'a> {
    outcome: &'a OracleOutcome,
    index: usize,
}
pub enum OutcomeValue<'a> {
    Tensor(TensorReader<'a>),
    Scalar(ReferenceScalar),
    Index(&'a num_bigint::BigUint),
    Range(&'a num_bigint::BigUint, &'a num_bigint::BigUint),
}
pub struct FinalTensorInput<'a> {
    outcome: &'a OracleOutcome,
    index: usize,
}
enum TensorBackingRead<'a> {
    Argument(&'a TensorData),
    Owned(std::cell::Ref<'a, TensorData>),
}
/// Read-only logical view into completed reference storage.
pub struct TensorReader<'a> {
    backing: TensorBackingRead<'a>,
    view: Option<&'a value::TensorValue>,
}
impl TensorReader<'_> {
    fn storage(&self) -> &TensorData {
        match &self.backing {
            TensorBackingRead::Argument(t) => t,
            TensorBackingRead::Owned(t) => t,
        }
    }
    pub fn shape(&self) -> &[usize] {
        self.view
            .map(|v| v.shape())
            .unwrap_or_else(|| self.storage().shape())
    }
    pub fn representation(&self) -> crate::ids::RepresentationId {
        self.storage().representation()
    }
    pub fn element_count(&self) -> usize {
        self.shape().iter().product()
    }
    pub fn canonical_byte_len(&self) -> Result<usize, String> {
        if let crate::registry::RepresentationKind::Dense(dtype) =
            crate::registry::representation_info(self.representation()).kind
        {
            self.shape()
                .iter()
                .try_fold(dtype.bytes() as usize, |n, extent| n.checked_mul(*extent))
                .ok_or_else(|| "tensor byte geometry overflow".into())
        } else {
            tensor::encoded_bytes(self.representation(), self.shape())
        }
    }
    pub fn decoder_workspace_bytes(&self) -> u64 {
        let info = crate::registry::representation_info(self.representation());
        crate::registry::decode_recipe(self.representation(), info.decoded)
            .map(|r| r.temporary_count() as u64 * 8)
            .unwrap_or(0)
    }
    pub fn read(&self, index: usize) -> Result<f64, String> {
        if index >= self.element_count() {
            return Err("tensor index outside logical shape".into());
        }
        let flat = self.view.map(|v| v.positions[index]).unwrap_or(index);
        Ok(self.storage().read(flat))
    }
    pub fn read_bits(&self, index: usize) -> Result<u64, String> {
        if index >= self.element_count() {
            return Err("tensor index outside logical shape".into());
        }
        let flat = self.view.map(|v| v.positions[index]).unwrap_or(index);
        Ok(self.storage().read_scalar(flat).bits())
    }
    /// Borrow canonical storage when this reader covers the complete backing.
    /// Views with a different logical order are inspected elementwise instead.
    pub fn canonical_bytes(&self) -> Result<Option<&[u8]>, String> {
        if let Some(v) = self.view {
            if v.shape() != self.storage().shape()
                || !v.positions.iter().enumerate().all(|(a, b)| a == *b)
            {
                return Ok(None);
            }
        }
        self.storage().canonical_bytes().map(Some)
    }
}
impl OracleOutcome {
    pub fn termination(&self) -> &SourceTermination<OracleReturns> {
        &self.termination
    }
    pub fn results(&self) -> impl ExactSizeIterator<Item = OutcomeResult<'_>> {
        let count = match &self.termination {
            SourceTermination::Returned(values) => values.results.len(),
            SourceTermination::Failed(_) => 0,
        };
        (0..count).map(|index| OutcomeResult {
            outcome: self,
            index,
        })
    }
    pub fn inputs(&self) -> impl ExactSizeIterator<Item = FinalTensorInput<'_>> {
        (0..self.inputs.len()).map(|index| FinalTensorInput {
            outcome: self,
            index,
        })
    }
    pub fn relation(&self) -> Option<&AllowedOutcomeRelation> {
        self.relation.as_ref()
    }
    pub fn retained_payload_bytes(&self) -> u64 {
        self.memory.live.get()
    }
    pub fn peak_payload_bytes(&self) -> u64 {
        self.memory.peak.get()
    }
    pub fn work_units(&self) -> u64 {
        self.work_units
    }
    fn tensor<'b>(&'b self, value: &'b value::TensorValue) -> TensorReader<'b> {
        // Called only with this outcome's private values.
        match &value.backing {
            value::Backing::Argument(i) => TensorReader {
                backing: TensorBackingRead::Argument(&self.tensors[*i]),
                view: Some(value),
            },
            value::Backing::Owned(t) => TensorReader {
                backing: TensorBackingRead::Owned(t.borrow()),
                view: Some(value),
            },
        }
    }
}
impl OutcomeResult<'_> {
    fn returned(&self) -> &OracleReturns {
        let SourceTermination::Returned(values) = &self.outcome.termination else {
            unreachable!("failed outcome has no successful result")
        };
        values
    }
    pub fn path(&self) -> &[u32] {
        &self.returned().results[self.index].0
    }
    pub fn value(&self) -> OutcomeValue<'_> {
        match (
            self.returned().results[self.index].1,
            &self.returned().values[self.index],
        ) {
            (OutcomeKind::Tensor, Value::Tensor(t)) => OutcomeValue::Tensor(self.outcome.tensor(t)),
            (OutcomeKind::Scalar(dtype), Value::Scalar(v)) => {
                assert_eq!(dtype, v.dtype());
                OutcomeValue::Scalar(*v)
            }
            (OutcomeKind::Index, Value::Index(v)) => OutcomeValue::Index(v),
            (OutcomeKind::Range, Value::Range(a, b)) => OutcomeValue::Range(a, b),
            _ => unreachable!("completed reference result disagrees with checked kind"),
        }
    }
}
impl FinalTensorInput<'_> {
    pub fn ordinal(&self) -> usize {
        self.outcome.inputs[self.index].0
    }
    pub fn access(&self) -> crate::entry::TensorAccess {
        self.outcome.inputs[self.index].2
    }
    pub fn tensor(&self) -> TensorReader<'_> {
        TensorReader {
            backing: TensorBackingRead::Argument(
                &self.outcome.tensors[self.outcome.inputs[self.index].1],
            ),
            view: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllowedOutcomeRelation {
    associations: Vec<AllowedAssociation>,
    parallel_regions: Vec<NodeId>,
}

impl AllowedOutcomeRelation {
    /// Actually entered parallel regions can choose different permitted failure
    /// prefixes. This describes allowed behavior; it does not prove membership.
    pub fn parallel_regions(&self) -> &[NodeId] {
        &self.parallel_regions
    }
    pub fn associations(&self) -> &[AllowedAssociation] {
        &self.associations
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllowedAssociation {
    pub node: NodeId,
    pub outcome: AssociationOutcome,
}

impl<'a> Interpreter<'a> {
    pub fn new(entry: &'a LogicalEntry) -> Self {
        Self::from_view(entry.as_view())
    }

    pub fn from_view(entry: LogicalEntryView<'a>) -> Self {
        Self {
            entry,
            runtime_symbols: oracle::runtime_symbols(entry.arena()),
            tensors: Vec::new(),
            work: None,
            memory: None,
            associations: Vec::new(),
            parallel_regions: Vec::new(),
            metadata_reservations: Vec::new(),
        }
    }

    pub fn run_bounded(self, arguments: &[Arg], limit: u64) -> Result<OracleOutcome, OracleError> {
        self.run_bounded_with_memory(arguments, limit, u64::MAX)
    }
    pub fn run(self, arguments: &[Arg]) -> Result<OracleOutcome, OracleError> {
        self.run_bounded(arguments, u64::MAX)
    }
    pub fn run_bounded_with_memory(
        mut self,
        arguments: &[Arg],
        work_limit: u64,
        memory_bytes: u64,
    ) -> Result<OracleOutcome, OracleError> {
        self.work = Some(WorkBudget {
            initial: work_limit,
            remaining: std::cell::Cell::new(work_limit),
        });
        self.memory = Some(std::rc::Rc::new(MemoryBudget {
            limit: memory_bytes,
            live: std::cell::Cell::new(0),
            peak: std::cell::Cell::new(0),
        }));
        for tensor in &self.tensors {
            self.metadata_reservations
                .push(self.reserve_memory(tensor.storage_bytes())?);
        }
        let termination = match self.run_reference(arguments) {
            Ok(values) => SourceTermination::Returned(values),
            Err(EvalError::Source(failure)) => SourceTermination::Failed(failure),
            Err(EvalError::Service(error)) => return Err(error),
            Err(EvalError::Scalar(_)) => {
                unreachable!("source scalar failure lost its operation identity")
            }
        };
        self.finish(arguments, termination)
    }
    fn finish(
        mut self,
        arguments: &[Arg],
        termination: SourceTermination<Vec<Value>>,
    ) -> Result<OracleOutcome, OracleError> {
        let values_bytes = match &termination {
            SourceTermination::Returned(values) => {
                values.capacity().checked_mul(std::mem::size_of::<Value>())
            }
            SourceTermination::Failed(failure) => Some(
                std::mem::size_of::<SourceFailure>()
                    + match &failure.cause {
                        SourceFailureCause::Check(crate::entry::CheckReason::Custom(text)) => {
                            text.capacity()
                        }
                        _ => 0,
                    },
            ),
        };
        let successful = matches!(termination, SourceTermination::Returned(_));
        use crate::entry::{ParameterKind, ResultKind};
        let bytes = self
            .entry
            .schema()
            .results()
            .iter()
            .filter(|_| successful)
            .try_fold(0usize, |sum, r| {
                sum.checked_add(std::mem::size_of::<(Vec<u32>, OutcomeKind)>())?
                    .checked_add(r.path.len().checked_mul(4)?)
            })
            .and_then(|n| {
                n.checked_add(arguments.len().checked_mul(std::mem::size_of::<(
                    usize,
                    usize,
                    crate::entry::TensorAccess,
                )>())?)
            })
            .and_then(|n| n.checked_add(values_bytes?))
            .and_then(|n| {
                n.checked_add(
                    self.tensors
                        .capacity()
                        .checked_mul(std::mem::size_of::<TensorData>())?,
                )
            })
            .ok_or_else(|| self.memory_size_overflow())?;
        self.metadata_reservations
            .push(self.reserve_memory(bytes as u64)?);
        let results = self
            .entry
            .schema()
            .results()
            .iter()
            .filter(|_| successful)
            .map(|r| {
                (
                    r.path.clone(),
                    match r.kind {
                        ResultKind::Tensor { .. } => OutcomeKind::Tensor,
                        ResultKind::Scalar(d) => OutcomeKind::Scalar(d),
                        ResultKind::Index { .. } => OutcomeKind::Index,
                        ResultKind::Range { .. } => OutcomeKind::Range,
                    },
                )
            })
            .collect();
        let inputs = self
            .entry
            .schema()
            .parameters()
            .iter()
            .zip(arguments)
            .enumerate()
            .filter_map(|(ordinal, (p, a))| match (&p.kind, a) {
                (ParameterKind::Tensor { access, .. }, Arg::Tensor(index)) => {
                    Some((ordinal, *index, *access))
                }
                _ => None,
            })
            .collect();
        let work = self.work.take().unwrap();
        let termination = match termination {
            SourceTermination::Returned(values) => {
                SourceTermination::Returned(OracleReturns { values, results })
            }
            SourceTermination::Failed(failure) => SourceTermination::Failed(failure),
        };
        Ok(OracleOutcome {
            termination,
            inputs,
            tensors: self.tensors,
            relation: (!self.associations.is_empty() || !self.parallel_regions.is_empty())
                .then_some(AllowedOutcomeRelation {
                    associations: self.associations,
                    parallel_regions: self.parallel_regions,
                }),
            memory: self.memory.take().unwrap(),
            _reservations: self.metadata_reservations,
            work_units: work.initial - work.remaining.get(),
        })
    }

    fn reserve_memory(&self, bytes: u64) -> Result<MemoryReservation, OracleError> {
        if let Some(budget) = &self.memory {
            let total = budget.live.get().checked_add(bytes);
            if total.is_none_or(|total| total > budget.limit) {
                return Err(OracleError::MemoryLimit {
                    limit: budget.limit,
                    required: total.unwrap_or(u64::MAX),
                });
            }
            budget.live.set(total.unwrap());
            budget.peak.set(budget.peak.get().max(total.unwrap()));
        }
        Ok(MemoryReservation {
            budget: self.memory.clone(),
            bytes,
        })
    }
    fn memory_size_overflow(&self) -> OracleError {
        OracleError::MemoryLimit {
            limit: self.memory.as_ref().map_or(u64::MAX, |budget| budget.limit),
            required: u64::MAX,
        }
    }
    fn reserve_elements<T>(&self, count: usize) -> Result<MemoryReservation, OracleError> {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| self.memory_size_overflow())?;
        self.reserve_memory(bytes)
    }
    fn reserve_tensor_value(
        &self,
        representation: crate::ids::RepresentationId,
        shape: &[usize],
        owned: bool,
    ) -> Result<value::TensorMemory, OracleError> {
        let count = shape
            .iter()
            .try_fold(1usize, |n, x| n.checked_mul(*x))
            .ok_or_else(|| self.memory_size_overflow())?;
        Ok(value::TensorMemory {
            _backing: if owned {
                Some(std::rc::Rc::new(
                    self.reserve_memory(
                        TensorData::allocation_bytes(representation, shape)
                            .map_err(|_| self.memory_size_overflow())?,
                    )?,
                ))
            } else {
                None
            },
            shape: std::rc::Rc::new(self.reserve_elements::<usize>(shape.len())?),
            positions: std::rc::Rc::new(self.reserve_elements::<usize>(count)?),
        })
    }

    fn charge_work(&self, units: u64) -> Result<(), OracleError> {
        if let Some(budget) = &self.work {
            let Some(remaining) = budget.remaining.get().checked_sub(units) else {
                return Err(OracleError::WorkLimit {
                    limit: budget.initial,
                });
            };
            budget.remaining.set(remaining);
        }
        Ok(())
    }

    fn charge_tensor(&self, shape: &[usize]) -> Result<(), OracleError> {
        let Some(count) = shape
            .iter()
            .try_fold(1u64, |count, extent| count.checked_mul(*extent as u64))
        else {
            // No work budget admits more than u64::MAX units.
            return Err(OracleError::WorkLimit {
                limit: self.work.as_ref().map_or(u64::MAX, |budget| budget.initial),
            });
        };
        self.charge_work(count)
    }

    pub fn add_tensor(&mut self, tensor: TensorData) -> usize {
        self.tensors.push(tensor);
        self.tensors.len() - 1
    }

    fn record_association(
        &mut self,
        node: NodeId,
        outcome: AssociationOutcome,
    ) -> Result<(), OracleError> {
        let association = AllowedAssociation { node, outcome };
        if !self.associations.contains(&association) {
            self.metadata_reservations
                .push(self.reserve_elements::<AllowedAssociation>(1)?);
            self.associations.reserve_exact(1);
            self.associations.push(association);
        }
        Ok(())
    }
    fn record_parallel(&mut self, node: NodeId) -> Result<(), OracleError> {
        if !self.parallel_regions.contains(&node) {
            self.metadata_reservations
                .push(self.reserve_elements::<NodeId>(1)?);
            self.parallel_regions.reserve_exact(1);
            self.parallel_regions.push(node);
        }
        Ok(())
    }
}
