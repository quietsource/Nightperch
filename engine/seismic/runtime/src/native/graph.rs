//! Checked direct-native graph construction and reusable result storage.
//!
//! A graph is sealed from the generated entry contracts before resident model
//! storage is admitted. Ports are the only late bindings. No consumer supplies
//! a name-to-buffer recipe for intermediate results.
//!
//! Sealing validates every node against its entry contract once and fixes
//! its executable form: argument words, launch geometry, and for every
//! buffer the storage region and offset it lives at. A run supplies only the
//! regions (the slot's workspace and sync region, the run's upload region
//! and output arena)
//! and the tensors bound to external ports; attaching checks those bindings
//! alone, so per-run host work does not revalidate nodes.

use super::hazard::{Reach, Through};
use super::point::{GraphPoint, GraphTiming};
use super::spans::{NativeSpans, Stamp};
use super::timeline::{
    Parks, TimelineAction, TimelineHost, TimelineInner, TimelineNode, TimelineNodeKind, TimelineOperation,
    TimelineRole, ValuedRole,
};
use super::{
    charge_emissions, merge_access, CallLaunches, Dispatch, DispatchList, FormedAt, LaunchGeometry,
    NativeOperandNorm, NativePrepared, NativeQueue, NativeRoute, NativeSubmission, NativeTensorSpec, ScratchNeed,
    ScratchOperand, BUFFER_ALIGNMENT, MINIMUM_SCRATCH_BYTES,
};
use crate::api::device::DeviceInner;
use crate::api::kernel::{
    EncodedScalar, EncodedWorkflowArgs, EncodedWorkflowArgument, NativePreparedAny, PendingWorkflowResults,
    ViewOperation, WorkflowResultRef, WorkflowTensorArgument,
};
use crate::api::tensor::{exclusive_pairs, meet, Reaching, Records, TensorInner};
use crate::api::{CallError, GraphBuffer, LayoutMismatch, TensorError, WorkflowError};
use crate::driver::Allocation;
use crate::layout;
use crate::memory::Charges;
use seismic_compiler::errors::{ExecutionError, InvocationError};
use seismic_compiler::graph_cost::{argument_bytes, GraphCensus, LaunchGraphs, LaunchedGraph};
use seismic_compiler::prepared::{ArgumentValue, DeviceIdentity, TensorDescriptor};
use seismic_lang::checked::NativeImplementation;
use seismic_lang::entry::{CallSchema, ParameterKind, ResultKind};
use seismic_lang::ids::RepresentationId;
use seismic_lang::registry::BackendName;
use std::marker::PhantomData;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

static NEXT_NATIVE_GRAPH: AtomicU64 = AtomicU64::new(1);
static NEXT_DAG_SEQUENCE: AtomicU64 = AtomicU64::new(1);
pub const INPUT_NODE: u32 = u32::MAX;
const _: () = assert!(BUFFER_ALIGNMENT == seismic_memory::BUFFER_ALIGNMENT);

/// Host heap a structure holds: the bytes it asked the allocator for and in
/// how many allocations. The allocator's own rounding and bookkeeping of
/// each allocation are not part of `bytes`; `rounding` bounds them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostHeap {
    pub bytes: u64,
    pub allocations: u64,
    /// The most the platform's allocator holds for these allocations beyond
    /// `bytes` (`allocator_rounding`, summed). A bound on what a process
    /// grows by beyond its requested bytes, not part of what is planned.
    pub rounding: u64,
}

/// The most the platform's allocator holds for one allocation of `bytes`
/// requested bytes beyond them, from its size classes.
///
/// macOS (libmalloc): a request is served in 16-byte quanta up to 1,008
/// bytes, in 512-byte quanta up to 32 KiB, and in at most 32 KiB quanta
/// beyond (its medium ranges; a larger one is rounded to pages, which are
/// smaller).
#[cfg(target_os = "macos")]
fn allocator_rounding(bytes: u64) -> u64 {
    match bytes {
        0..=1008 => bytes.next_multiple_of(16).max(16) - bytes,
        1009..=32_768 => bytes.next_multiple_of(512) - bytes,
        _ => 32_768 - 1,
    }
}

/// The most the platform's allocator holds for one allocation of `bytes`
/// requested bytes beyond them, from its size classes.
///
/// glibc: a request below the mapping threshold is a chunk of the request
/// and one size word, in 16-byte quanta and at least 32 bytes. From the
/// threshold's least value (128 KiB) a request may be mapped alone: the
/// request and two size words, rounded to a page.
#[cfg(not(target_os = "macos"))]
fn allocator_rounding(bytes: u64) -> u64 {
    const MAPPING_THRESHOLD: u64 = 128 * 1024;
    const PAGE: u64 = 4096;
    let chunk = (bytes + 8).next_multiple_of(16).max(32) - bytes;
    if bytes < MAPPING_THRESHOLD {
        chunk
    } else {
        chunk.max((bytes + 16).next_multiple_of(PAGE) - bytes)
    }
}

impl HostHeap {
    /// One allocation of `elements` elements of `size` bytes; none when it
    /// is empty.
    pub fn hold(&mut self, elements: usize, size: usize) {
        let bytes = elements
            .checked_mul(size)
            .expect("host allocation bytes overflow");
        if bytes != 0 {
            self.bytes += bytes as u64;
            self.allocations += 1;
            self.rounding += allocator_rounding(bytes as u64);
        }
    }

    /// The heap of one allocation of `elements` elements of `size` bytes.
    pub fn allocation(elements: usize, size: usize) -> Self {
        let mut heap = Self::default();
        heap.hold(elements, size);
        heap
    }

    fn hold_vec<T>(&mut self, vector: &Vec<T>) {
        self.hold(vector.capacity(), std::mem::size_of::<T>());
    }

    /// The heap of `count` structures that each hold `self`.
    pub fn times(self, count: u64) -> Option<Self> {
        Some(Self {
            bytes: self.bytes.checked_mul(count)?,
            allocations: self.allocations.checked_mul(count)?,
            rounding: self.rounding.checked_mul(count)?,
        })
    }

    pub fn plus(self, other: Self) -> Option<Self> {
        Some(Self {
            bytes: self.bytes.checked_add(other.bytes)?,
            allocations: self.allocations.checked_add(other.allocations)?,
            rounding: self.rounding.checked_add(other.rounding)?,
        })
    }
}

/// `vector` in an allocation of exactly its length. A vector grown by
/// pushes and then shrunk in place (`shrink_to_fit`) reports its length as
/// its capacity while the allocator may keep the grown block, so a sealed
/// plan copies each grown vector once into a new allocation of its length:
/// what its host heap counts is then what the allocator holds.
fn exact<T>(vector: Vec<T>) -> Vec<T> {
    let mut exact = Vec::with_capacity(vector.len());
    exact.extend(vector);
    exact
}

/// The lengths of one sealed node's vectors. Its entry's call schema and its
/// backend's native declaration fix them, whatever the call's extents and
/// the kernel's tuning: a graph's host heap is known from them before any
/// kernel is formed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SealedNodeShape {
    /// Buffers in ABI order: tensor parameters, tensor results, scratch.
    buffers: usize,
    /// The buffers the kernel binds: all but its host ports.
    arguments: usize,
    /// Argument words.
    words: usize,
    /// Declared launches, active or not.
    launches: usize,
    /// Total launch conditions declared across all launches.
    conditions: usize,
    /// Whether a call parks (`CallSchema::parks`), so a park node precedes
    /// it.
    parks: bool,
}

impl SealedNodeShape {
    pub fn of(schema: &CallSchema, implementation: &NativeImplementation) -> Self {
        let arguments = super::abi::buffer_slots(schema, implementation) - 2;
        let words = super::abi::native_word_count(schema, implementation);
        let conditions = implementation.launches.iter().map(|l| l.conditions.len()).sum();
        Self {
            buffers: sealed_buffers(schema, implementation),
            arguments,
            words,
            launches: implementation.launches.len(),
            conditions,
            parks: schema.parks(),
        }
    }

    fn launch_census(&self, backend: BackendName, active_launches: u64) -> GraphCensus {
        GraphCensus::launch(argument_bytes(backend, self.arguments as u64, 8 * self.words as u64))
            .times(active_launches)
            .expect("a node's launch census fits u64")
    }
}

/// The buffers a sealed node places: its entry's tensor parameters (host
/// ports included) and results and its declaration's scratch.
fn sealed_buffers(schema: &CallSchema, implementation: &NativeImplementation) -> usize {
    super::abi::buffer_writes(schema, implementation).len()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NativePort {
    reference: WorkflowResultRef,
}

impl NativePort {
    pub fn reference(&self) -> WorkflowResultRef {
        self.reference
    }
}

#[derive(Clone)]
struct PortSpec {
    representation: RepresentationId,
    extents: Vec<u64>,
    strides: Vec<u64>,
    byte_len: u64,
    local: bool,
    owned_input: bool,
    prewritten: bool,
}

struct NodeDraft {
    kernel: Arc<NativePreparedAny>,
    args: EncodedWorkflowArgs,
    condition: Option<NodeCondition>,
    share: Option<(u32, WorkflowResultRef)>,
}

/// A node condition (`NativeGraphDraft::enqueue_under`): the launch
/// condition every launch of the node carries, beside those its kernel
/// declares (`NativeLaunch::conditions`): word `index` of the i32 tensor of
/// port `port`, which the host writes, read as a run is queued, the node's
/// launches encoded while it is nonzero (`WhileSet`) or zero (`WhileClear`).
/// A graph names it where the kernel has no such port: a streamed layer's
/// resident combine and its site path under one policy word, each kernel
/// binding only what it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeCondition {
    pub port: NativePort,
    pub index: u64,
    pub encoded: seismic_lang::checked::Encoded,
}

/// A node result a run writes into the tensor bound to a port
/// (`NativeGraphDraft::store` for a full external port, or
/// `NativeGraphDraft::store_slice` for a leading-axis slice of an external or
/// graph-local port) rather than into its own temporary graph storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Store {
    result: WorkflowResultRef,
    port: u32,
    leading_offset: u64,
    sliced: bool,
}

/// Declare the external or local tensor `spec`, the graph's next port.
fn add_port(identity: u64, ports: &mut Vec<PortSpec>, spec: PortSpec) -> NativePort {
    let result = u32::try_from(ports.len()).expect("native port ordinal exhausted");
    ports.push(spec);
    NativePort {
        reference: WorkflowResultRef {
            workflow: identity,
            node: INPUT_NODE,
            result,
        },
    }
}

/// Construct a [`NativePort`] handle for graph `workflow` and port ordinal `result`.
pub fn make_native_port(workflow: u64, result: u32) -> NativePort {
    NativePort {
        reference: WorkflowResultRef {
            workflow,
            node: INPUT_NODE,
            result,
        },
    }
}

/// Construct a [`NativeTimelinePort`] handle for graph `workflow` and timeline ordinal `ordinal`.
pub fn make_timeline_port<R: TimelineRole>(workflow: u64, ordinal: u32) -> NativeTimelinePort<R> {
    NativeTimelinePort {
        workflow,
        ordinal,
        role: PhantomData,
    }
}

/// Add a timeline node of kind `N` after the `nodes` enqueued so far.
fn add_timeline<N: TimelineNodeKind>(
    identity: u64,
    timelines: &mut Vec<(usize, TimelineNode)>,
    nodes: usize,
) -> NativeTimelinePort<N::Role> {
    let ordinal = u32::try_from(timelines.len()).expect("timeline ordinal exhausted");
    timelines.push((nodes, N::NODE));
    NativeTimelinePort {
        workflow: identity,
        ordinal,
        role: PhantomData,
    }
}

/// Add a conditional publication node (`TimelineNode::Publish`) after the
/// `nodes` enqueued so far, evaluated under the conjunction of `conditions`.
fn add_publish_under(
    identity: u64,
    ports: &[PortSpec],
    timelines: &mut Vec<(usize, TimelineNode)>,
    timeline_conditions: &mut Vec<(usize, Condition)>,
    nodes: usize,
    conditions: &[NodeCondition],
) -> Result<NativeTimelinePort<Parks>, WorkflowError> {
    let mut validated = Vec::with_capacity(conditions.len());
    for &condition in conditions {
        let port = condition_port(identity, ports, nodes, condition)?;
        validated.push((port, condition.index, condition.encoded));
    }
    let port = add_timeline::<super::timeline::Publish>(identity, timelines, nodes);
    let ordinal = port.ordinal as usize;
    for condition in validated {
        timeline_conditions.push((ordinal, condition));
    }
    Ok(port)
}

/// Export `reference`, once however often it is asked for.
fn add_export(
    identity: u64,
    ports: &[PortSpec],
    nodes: usize,
    exports: &mut Vec<WorkflowResultRef>,
    reference: WorkflowResultRef,
) -> Result<(), WorkflowError> {
    validate_export_reference(identity, ports, nodes, reference)?;
    if !exports.contains(&reference) {
        exports.push(reference);
    }
    Ok(())
}

/// Record that `result`, a result of one of the `nodes` enqueued so far, is
/// written into `port` (either the whole external port when `!sliced`, or a
/// leading-axis slice starting at `leading_offset` of an external or local
/// workspace port when `sliced`). Each result goes to at most one port.
#[allow(clippy::too_many_arguments)]
fn add_store(
    identity: u64,
    ports: &[PortSpec],
    nodes: usize,
    stores: &mut Vec<Store>,
    result: WorkflowResultRef,
    port: NativePort,
    leading_offset: u64,
    sliced: bool,
) -> Result<(), WorkflowError> {
    let ordinal = port.reference.result;
    if result.workflow != identity
        || result.node == INPUT_NODE
        || result.node as usize >= nodes
        || port.reference.workflow != identity
        || port.reference.node != INPUT_NODE
    {
        return Err(WorkflowError::CrossWorkflowResult);
    }
    let port_invalid = match ports.get(ordinal as usize) {
        None => true,
        Some(spec) if sliced => spec.owned_input,
        Some(spec) => spec.local,
    };
    let conflict = stores.iter().any(|store| {
        store.result == result
            || (store.port == ordinal && (!sliced || !store.sliced))
    });
    if port_invalid || conflict {
        return Err(WorkflowError::NativePortMismatch {
            port: ordinal as usize,
        });
    }
    stores.push(Store {
        result,
        port: ordinal,
        leading_offset,
        sliced,
    });
    Ok(())
}

/// Byte offset of `result` stored as a leading-axis slice of `port` starting
/// at `leading_offset`, returning `None` if shape, strides, bounds, or
/// [`BUFFER_ALIGNMENT`] fail validation.
fn store_slice_offset(
    port: &PortSpec,
    result: &NativeTensorSpec,
    leading_offset: u64,
) -> Option<u64> {
    if result.representation != port.representation || port.extents.is_empty() {
        return None;
    }
    let chunk_rows = *result.extents.first()?;
    let end = leading_offset.checked_add(chunk_rows)?;
    let slice = layout::apply_view(
        port.representation,
        layout::ViewGeometry {
            extents: port.extents.clone(),
            strides: port.strides.clone(),
            byte_offset: 0,
            byte_len: port.byte_len,
        },
        &ViewOperation::LeadingSlice {
            start: leading_offset,
            end,
        },
    )
    .ok()?;
    if result.extents != slice.extents
        || result.strides != slice.strides
        || result.byte_len != slice.byte_len
    {
        return None;
    }
    if slice.byte_len > 0 && slice.byte_offset % BUFFER_ALIGNMENT != 0 {
        return None;
    }
    Some(slice.byte_offset)
}

/// Every stored result matches its port (exact tensor for `store`, aligned
/// non-overlapping leading slice for `store_slice`), and none is exported:
/// the port's storage is where it lives.
fn validate_stores<R: AsRef<[Option<NativeTensorSpec>]>>(
    stores: &[Store],
    ports: &[PortSpec],
    results: &[R],
    exports: &[WorkflowResultRef],
) -> Result<(), WorkflowError> {
    let mut slice_ranges: Vec<(u32, u64, u64)> = Vec::new();
    for store in stores {
        let port = &ports[store.port as usize];
        let Some(result) = result_spec(results, store.result) else {
            return Err(WorkflowError::NativePortMismatch {
                port: store.port as usize,
            });
        };
        if exports.contains(&store.result) {
            return Err(WorkflowError::NativePortMismatch {
                port: store.port as usize,
            });
        }
        if store.sliced {
            if store_slice_offset(port, result, store.leading_offset).is_none() {
                return Err(WorkflowError::NativePortMismatch {
                    port: store.port as usize,
                });
            }
            let chunk_rows = result.extents[0];
            if chunk_rows > 0 {
                let start = store.leading_offset;
                let end = start + chunk_rows;
                if slice_ranges
                    .iter()
                    .any(|&(other_port, other_start, other_end)| {
                        other_port == store.port && start < other_end && other_start < end
                    })
                {
                    return Err(WorkflowError::NativePortMismatch {
                        port: store.port as usize,
                    });
                }
                slice_ranges.push((store.port, start, end));
            }
        } else {
            let exact = result.representation == port.representation
                && result.extents == port.extents
                && result.strides == port.strides
                && result.byte_len == port.byte_len;
            if !exact {
                return Err(WorkflowError::NativePortMismatch {
                    port: store.port as usize,
                });
            }
        }
    }
    Ok(())
}

/// The forms of an operand a carry holds ([`OperandCarry`]): its formed
/// F32 rows always, under operand recipe `recipe`, and its Q8 blocks where
/// `quantized`. They are the forms its readers' kernels take, so only a
/// graph of kernels names them (`NativeGraphDraft::carry_out`, `carry_in`):
/// its seal writes them into its producers' emission words and holds its
/// readers to them. A carry's ports, and every byte a graph reserves for
/// it, are the same in each ([`operand_carry_ports`]), so a graph built to
/// be sized names none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OperandForms {
    pub quantized: bool,
    pub recipe: seismic_lang::registry::OperandRecipe,
}

impl OperandForms {
    /// The emission word (`abi::emitted_word`) of a producer's buffer of
    /// these forms: its rows (`rows`) or its Q8 blocks.
    fn word(self, rows: bool) -> u64 {
        emission_word(rows, rows || self.quantized, self.recipe)
    }

    /// Whether a reader's buffer of a carry in these forms, its rows
    /// (`rows`) or its Q8 blocks, standing as `at` at its call, reads what
    /// the carry holds: its rows formed under the same recipe, by a reader
    /// that also reads the carry's Q8 blocks where it holds them (`blocks`:
    /// whether the reader reads any); its Q8 blocks formed exactly where the
    /// carry holds them.
    fn read_by(self, rows: bool, at: FormedAt, blocks: bool) -> bool {
        match rows {
            true => at.formed && at.recipe == self.recipe && (blocks || !self.quantized),
            false => at.formed == self.quantized,
        }
    }
}

/// The emission word of a producer's operand buffer, its rows (`rows`) or
/// its Q8 blocks, which a consumer reads: 0 where the consumer does not
/// form it (`formed`); Q8 blocks 1; rows bit 0 to emit, bits 1.. for the
/// operand recipe code (`OperandRecipe::code`).
fn emission_word(rows: bool, formed: bool, recipe: seismic_lang::registry::OperandRecipe) -> u64 {
    match (formed, rows) {
        (false, _) => 0,
        (true, false) => 1,
        (true, true) => 1 | (recipe.code() << 1),
    }
}

/// An operand carried across graphs: one graph's producer of a tensor
/// writes the tensor's normed operand into the tensors a run binds to these
/// ports (`carry_out`), and another graph's consumers of that tensor read it
/// from them in place of forming it (`carry_in`). Each graph declares its
/// own carry's ports; a run binds a producer's tensors to the next graph's
/// consumer ports ([`operand_carry_ports`] describes them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperandCarry {
    /// F32 `[ROWS, WIDTH]`: the formed rows.
    pub rows: NativePort,
    /// U32 words `[q_rows, ceil(WIDTH / Q8_VALUES) * OPERAND_CARRY_BLOCK_WORDS]`:
    /// the rows' Q8 blocks, where `q_rows` is `ROWS` rounded up to the
    /// backend's Q8 row tile ([`operand_carry_row_tile`]).
    pub quantized: NativePort,
    /// The activation element both sides bind
    /// ([`super::OPERAND_ACTIVATION`]), which the rows are rounded to.
    pub activation: RepresentationId,
}

/// The u32 words of one Q8 block (`cpu::CPU_Q8_BYTES`) in a carry's
/// `quantized` port: its blocks are opaque words, as a call's scratch is
/// bytes.
const OPERAND_CARRY_BLOCK_WORDS: u64 = seismic_lang::cpu::CPU_Q8_BYTES / 4;
const _: () = assert!(seismic_lang::cpu::CPU_Q8_BYTES % 4 == 0, "a Q8 block is whole u32 words");

/// The row tile alignment of a backend's carried Q8 operand buffer: CPU
/// tiled projections size their Q8 scratch in whole `CPU_Q8_ROWS` strips,
/// while GPU backends do not tile CPU Q8 blocks.
pub fn operand_carry_row_tile(backend: BackendName) -> u64 {
    match backend {
        BackendName::Cpu => seismic_lang::cpu::CPU_Q8_ROWS,
        BackendName::Metal | BackendName::Cuda | BackendName::Vulkan => 1,
    }
}

/// An extent of an operand carry's ports: concrete (`u64`) in the runtime,
/// or symbolic (`Dim`) in metadata templates.
pub trait CarryExtent: Clone {
    /// `ceil(self / divisor) * factor`.
    fn ceil_div_mul(&self, divisor: u64, factor: u64) -> Self;
}

impl CarryExtent for u64 {
    fn ceil_div_mul(&self, divisor: u64, factor: u64) -> Self {
        self.div_ceil(divisor) * factor
    }
}

/// The representation and extents of each port of a carry of `rows` rows of
/// `width` values on `backend`: its rows, then its Q8 blocks
/// ([`OperandCarry`]). Generic over concrete (`u64`) and symbolic (`Dim`)
/// extents so runtime graphs, carry allocation, validation, and metadata
/// templates all share one owner.
pub fn operand_carry_ports<D: CarryExtent>(
    backend: BackendName,
    rows: D,
    width: D,
) -> [(RepresentationId, [D; 2]); 2] {
    let representation =
        |name| seismic_lang::registry::representation(name).expect("the registry holds every dense dtype");
    let tile = operand_carry_row_tile(backend);
    let quantized_rows = if tile == 1 { rows.clone() } else { rows.ceil_div_mul(tile, tile) };
    let quantized_cols = width.ceil_div_mul(seismic_lang::cpu::CPU_Q8_VALUES, OPERAND_CARRY_BLOCK_WORDS);
    [
        (representation("f32"), [rows, width]),
        (representation("u32"), [quantized_rows, quantized_cols]),
    ]
}

/// A carry a graph declares ([`OperandCarry`]), by port ordinal, in the
/// forms `F` its graph names: a graph of kernels its [`OperandForms`], a
/// graph built to be sized none. What a graph reserves for a carry
/// (`operand_links`, `plan_storage`) is decided over any `F`, so by no form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Carry<F = ()> {
    rows: u32,
    quantized: u32,
    forms: F,
    activation: RepresentationId,
    side: OperandCarrySide,
}

/// One end of an operand carry ([`OperandCarrySpec`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperandCarrySide {
    /// The node producing `result` emits its normed operand into the ports.
    Out { result: WorkflowResultRef },
    /// Each consumer of port `hidden`'s whole tensor whose operand is
    /// normed by port `norm`'s under the epsilon of bits `epsilon` reads
    /// the operand from the ports.
    In { hidden: u32, norm: u32, epsilon: u32 },
}

/// One end of a carry as a graph declares it (`carry_out`, `carry_in`).
enum CarryEnd {
    Out(WorkflowResultRef),
    In { hidden: NativePort, norm: NativePort, epsilon: f32 },
}

/// Record that graph `identity`, of `ports` and the `nodes` enqueued so
/// far, carries `carry` in `forms` at `end`. Its ports are two external
/// ports of the graph, of the shapes a carry takes, that no other carry
/// names; a carried out result is one of its nodes', carried out once; a
/// carried in tensor and norm are its ports.
fn add_carry<F>(
    backend: BackendName,
    identity: u64,
    ports: &[PortSpec],
    nodes: usize,
    carries: &mut Vec<Carry<F>>,
    carry: &OperandCarry,
    forms: F,
    end: CarryEnd,
) -> Result<(), WorkflowError> {
    let own = |port: NativePort| {
        port.reference.workflow == identity
            && port.reference.node == INPUT_NODE
            && (port.reference.result as usize) < ports.len()
    };
    let mismatch = |port: NativePort| WorkflowError::NativePortMismatch { port: port.reference.result as usize };
    if !own(carry.rows) || !own(carry.quantized) {
        return Err(WorkflowError::CrossWorkflowResult);
    }
    let side = match end {
        CarryEnd::Out(result) => {
            if result.workflow != identity || result.node == INPUT_NODE || result.node as usize >= nodes {
                return Err(WorkflowError::CrossWorkflowResult);
            }
            if carries.iter().any(|other| other.side == OperandCarrySide::Out { result }) {
                return Err(WorkflowError::OperandEmitter { node: result.node as usize });
            }
            OperandCarrySide::Out { result }
        }
        CarryEnd::In { hidden, norm, epsilon } => {
            if !own(hidden) || !own(norm) {
                return Err(WorkflowError::CrossWorkflowResult);
            }
            if [hidden, norm].iter().any(|port| *port == carry.rows || *port == carry.quantized) {
                return Err(mismatch(hidden));
            }
            OperandCarrySide::In { hidden: hidden.reference.result, norm: norm.reference.result, epsilon: epsilon.to_bits() }
        }
    };
    let rows = &ports[carry.rows.reference.result as usize];
    let [rows_port, quantized_port] = match rows.extents[..] {
        [count, width] => operand_carry_ports(backend, count, width),
        _ => return Err(mismatch(carry.rows)),
    };
    for (port, (representation, extents)) in [(carry.rows, rows_port), (carry.quantized, quantized_port)] {
        let spec = &ports[port.reference.result as usize];
        let named = carries
            .iter()
            .any(|other| [other.rows, other.quantized].contains(&port.reference.result));
        if spec.local || spec.representation != representation || spec.extents != extents || named {
            return Err(mismatch(port));
        }
    }
    if carry.rows == carry.quantized {
        return Err(mismatch(carry.quantized));
    }
    carries.push(Carry {
        rows: carry.rows.reference.result,
        quantized: carry.quantized.reference.result,
        forms,
        activation: carry.activation,
        side,
    });
    Ok(())
}

/// That the timeline nodes before node `node` (or the graph's end, `node`
/// the node count) end with one park exactly when the node parks
/// (`TimelineNode::Park`): a park answers the call right after it, and
/// every call that parks is answered by one; and that a publication
/// (`TimelineNode::Publish`) follows a call, which it publishes.
fn validate_park(timelines: &[(usize, TimelineNode)], node: usize, parks: bool) -> Result<(), WorkflowError> {
    let before = timelines.iter().rev().take_while(|&&(position, _)| position == node);
    if node == 0 && before.clone().any(|&(_, kind)| kind == TimelineNode::Publish) {
        return Err(WorkflowError::PublishUnpreceded);
    }
    let parked = before.clone().filter(|&&(_, kind)| kind == TimelineNode::Park).count();
    let last_parks = before.clone().next().is_some_and(|&(_, kind)| kind == TimelineNode::Park);
    if parked == usize::from(parks) && (!parks || last_parks) {
        Ok(())
    } else {
        Err(WorkflowError::ParkUnpaired { node })
    }
}

pub struct NativeGraphDraft {
    identity: u64,
    device: Arc<DeviceInner>,
    ports: Vec<PortSpec>,
    nodes: Vec<NodeDraft>,
    exports: Vec<WorkflowResultRef>,
    stores: Vec<Store>,
    /// Operands carried out to and in from other graphs, in the forms
    /// its seal writes and checks.
    carries: Vec<Carry<OperandForms>>,
    layout: Option<Arc<NativeGraphLayout>>,
    /// Timeline nodes, each before the kernel node of its position.
    timelines: Vec<(usize, TimelineNode)>,
    /// Explicit host-word conditions attached to timeline nodes
    /// (`publish_under`), sorted by timeline ordinal.
    timeline_conditions: Vec<(usize, Condition)>,
    /// Span marks (`span_mark`), each before the kernel node of its
    /// position.
    marks: Vec<usize>,
}

/// A timeline node of a graph (`timeline`), which each run binds to a
/// timeline of role `R` (`NativeGraphBindings::set_timeline`, `set_park`).
pub struct NativeTimelinePort<R: TimelineRole> {
    workflow: u64,
    ordinal: u32,
    role: PhantomData<fn() -> R>,
}

impl<R: TimelineRole> Clone for NativeTimelinePort<R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<R: TimelineRole> Copy for NativeTimelinePort<R> {}

impl<R: TimelineRole> std::fmt::Debug for NativeTimelinePort<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeTimelinePort")
            .field("workflow", &self.workflow)
            .field("ordinal", &self.ordinal)
            .finish()
    }
}

impl<R: TimelineRole> PartialEq for NativeTimelinePort<R> {
    fn eq(&self, other: &Self) -> bool {
        (self.workflow, self.ordinal) == (other.workflow, other.ordinal)
    }
}

impl<R: TimelineRole> Eq for NativeTimelinePort<R> {}

impl NativeGraphDraft {
    pub fn new(device: &Arc<DeviceInner>) -> Self {
        Self {
            identity: NEXT_NATIVE_GRAPH.fetch_add(1, Ordering::Relaxed),
            device: device.clone(),
            ports: Vec::new(),
            nodes: Vec::new(),
            exports: Vec::new(),
            stores: Vec::new(),
            carries: Vec::new(),
            layout: None,
            timelines: Vec::new(),
            timeline_conditions: Vec::new(),
            marks: Vec::new(),
        }
    }

    /// A span mark after every node enqueued so far, its ordinal returned: a
    /// boundary of the plan's calls where a sampled run stamps the device's
    /// time (`spans`), so the device time between two marks is the time of
    /// the calls between them. It is a node inside the graph its calls
    /// replay (`spans`), dividing nothing. Every plan of one layout marks
    /// alike (its metadata topology's `span_mark`).
    pub fn span_mark(&mut self) -> usize {
        self.marks.push(self.nodes.len());
        self.marks.len() - 1
    }

    /// A timeline node of kind `N` after every node enqueued so far: a host
    /// gate the device waits at (`Wait`), a signal the host waits for
    /// (`Signal`), a park or a publication. Its port binds only a timeline
    /// of the node's role.
    pub fn timeline<N: TimelineNodeKind>(&mut self, _node: N) -> NativeTimelinePort<N::Role> {
        add_timeline::<N>(self.identity, &mut self.timelines, self.nodes.len())
    }

    /// A publication node (`TimelineNode::Publish`) after every node enqueued
    /// so far, gated on the conjunction of `conditions` rather than the
    /// immediately preceding node's encoding. When `conditions` is empty,
    /// behaves identically to `timeline(Publish)`.
    pub fn publish_under(
        &mut self,
        conditions: &[NodeCondition],
    ) -> Result<NativeTimelinePort<Parks>, WorkflowError> {
        add_publish_under(
            self.identity,
            &self.ports,
            &mut self.timelines,
            &mut self.timeline_conditions,
            self.nodes.len(),
            conditions,
        )
    }

    pub fn with_layout(device: &Arc<DeviceInner>, layout: Arc<NativeGraphLayout>) -> Self {
        let mut draft = Self::new(device);
        draft.layout = Some(layout);
        draft
    }

    /// Declare one externally owned tensor from artifact/model dimensions.
    /// Every use is checked against the generated entry that consumes it.
    pub fn port(
        &mut self,
        representation: RepresentationId,
        extents: &[u64],
    ) -> Result<NativePort, TensorError> {
        let layout = layout::canonical(representation, extents)?;
        Ok(add_port(self.identity, &mut self.ports, PortSpec {
            representation,
            extents: extents.to_vec(),
            strides: layout.strides,
            byte_len: layout.byte_len,
            local: false,
            owned_input: false,
            prewritten: false,
        }))
    }

    /// Declare one graph-local workspace tensor from representation and extents,
    /// placed in the graph's workspace arena and writable by `store_slice`.
    pub fn local(
        &mut self,
        representation: RepresentationId,
        extents: &[u64],
    ) -> Result<NativePort, TensorError> {
        let layout = layout::canonical(representation, extents)?;
        Ok(add_port(self.identity, &mut self.ports, PortSpec {
            representation,
            extents: extents.to_vec(),
            strides: layout.strides,
            byte_len: layout.byte_len,
            local: true,
            owned_input: false,
            prewritten: false,
        }))
    }

    /// Allocate a graph-local mutable tensor from a checked parameter. The
    /// caller supplies only dimension values; Seismic derives representation,
    /// extents, strides, and bytes from the entry contract.
    pub fn local_for(
        &mut self,
        kernel: &Arc<NativePreparedAny>,
        parameter: &str,
        dimensions: &[(&str, u64)],
    ) -> Result<NativePort, CallError> {
        self.checked_port(kernel, parameter, dimensions, true, false)
    }

    pub fn input_for(
        &mut self,
        kernel: &Arc<NativePreparedAny>,
        parameter: &str,
        dimensions: &[(&str, u64)],
    ) -> Result<NativePort, CallError> {
        self.checked_port(kernel, parameter, dimensions, true, true)
    }

    /// Declare an externally owned tensor from a checked parameter: each
    /// run binds it, as a [`Self::port`], in the layout the entry contract
    /// derives from the dimension values.
    pub fn port_for(
        &mut self,
        kernel: &Arc<NativePreparedAny>,
        parameter: &str,
        dimensions: &[(&str, u64)],
    ) -> Result<NativePort, CallError> {
        self.checked_port(kernel, parameter, dimensions, false, false)
    }

    fn checked_port(
        &mut self,
        kernel: &Arc<NativePreparedAny>,
        parameter: &str,
        dimensions: &[(&str, u64)],
        local: bool,
        owned_input: bool,
    ) -> Result<NativePort, CallError> {
        let spec = kernel.inner.tensor_parameter_spec(parameter, dimensions)?;
        Ok(add_port(self.identity, &mut self.ports, PortSpec {
            representation: spec.representation,
            extents: spec.extents,
            strides: spec.strides,
            byte_len: spec.byte_len,
            local,
            owned_input,
            prewritten: false,
        }))
    }

    /// Declare that an adjacent graph fills this checked local before the
    /// first node executes. Its storage is then live from graph start.
    pub fn prewrite(&mut self, port: NativePort) -> Result<(), WorkflowError> {
        prewrite_port(self.identity, &mut self.ports, port)
    }

    pub fn enqueue(
        &mut self,
        kernel: &Arc<NativePreparedAny>,
        args: EncodedWorkflowArgs,
    ) -> Result<PendingWorkflowResults, WorkflowError> {
        self.enqueue_node(kernel, args, None)
    }

    /// [`Self::enqueue`] under `condition`: the node's launches are encoded
    /// in a run only while its word holds what the condition encodes under
    /// (a park before it then waits only where they are). Its word is one
    /// of an external i32 port's.
    pub fn enqueue_under(
        &mut self,
        kernel: &Arc<NativePreparedAny>,
        args: EncodedWorkflowArgs,
        condition: NodeCondition,
    ) -> Result<PendingWorkflowResults, WorkflowError> {
        condition_port(self.identity, &self.ports, self.nodes.len(), condition)?;
        self.enqueue_node(kernel, args, Some(condition))
    }

    fn enqueue_node(
        &mut self,
        kernel: &Arc<NativePreparedAny>,
        args: EncodedWorkflowArgs,
        condition: Option<NodeCondition>,
    ) -> Result<PendingWorkflowResults, WorkflowError> {
        let node = u32::try_from(self.nodes.len()).expect("native graph node ordinal exhausted");
        validate_node_references(self.identity, self.ports.len(), node, &args)?;
        validate_park(&self.timelines, self.nodes.len(), kernel.inner.schema().parks())?;
        // The checked result count is supplied by the native handle; no
        // caller-authored result list is allowed here.
        let count = kernel.inner.result_count();
        self.nodes.push(NodeDraft {
            kernel: kernel.clone(),
            args,
            condition,
            share: None,
        });
        Ok(PendingWorkflowResults::new(self.identity, node, count))
    }

    pub fn export(&mut self, reference: WorkflowResultRef) -> Result<(), WorkflowError> {
        add_export(self.identity, &self.ports, self.nodes.len(), &mut self.exports, reference)
    }

    /// Place node result `other` where node result `primary` lies, one
    /// storage for both: the nodes' conditions are exclusive (one word,
    /// opposite encodings: `NodeCondition`), so each run has exactly one
    /// writer, and every reader reads `primary`. Sealing proves it
    /// (`validate_shares`): of results of one description, `other` read by
    /// no node, export or store.
    pub fn share(&mut self, other: WorkflowResultRef, primary: WorkflowResultRef) -> Result<(), WorkflowError> {
        let node = (other.workflow == self.identity && primary.workflow == self.identity)
            .then(|| self.nodes.get_mut(other.node as usize))
            .flatten()
            .filter(|node| node.share.is_none())
            .ok_or(WorkflowError::SharedResult { node: other.node as usize })?;
        node.share = Some((other.result, primary));
        Ok(())
    }

    /// Write the node result `result` into the tensor each run binds to the
    /// external port `port`, which describes exactly that result, instead of
    /// into graph storage: a node writes a tensor the graph does not own.
    pub fn store(&mut self, result: WorkflowResultRef, port: NativePort) -> Result<(), WorkflowError> {
        add_store(
            self.identity,
            &self.ports,
            self.nodes.len(),
            &mut self.stores,
            result,
            port,
            0,
            false,
        )
    }

    /// Write the node result `result` directly into a leading-axis slice of
    /// `port` (external or graph-local workspace port) starting at
    /// `leading_offset` rows, zero-copy. Sealing verifies shape, bounds,
    /// disjointness across chunks, and [`BUFFER_ALIGNMENT`] of the byte offset.
    pub fn store_slice(
        &mut self,
        result: WorkflowResultRef,
        port: NativePort,
        leading_offset: u64,
    ) -> Result<(), WorkflowError> {
        add_store(
            self.identity,
            &self.ports,
            self.nodes.len(),
            &mut self.stores,
            result,
            port,
            leading_offset,
            true,
        )
    }

    /// The backend of the device this graph drafts for.
    pub fn backend(&self) -> BackendName {
        super::backend_name(&self.device.kind)
    }

    /// Declare a carry of `rows` rows of `width` values, its rows rounded
    /// to `activation`: two external ports of the shapes
    /// [`operand_carry_ports`] gives, which each run binds.
    pub fn operand_carry(
        &mut self,
        rows: u64,
        width: u64,
        activation: RepresentationId,
    ) -> Result<OperandCarry, TensorError> {
        let [(rows_element, rows_extents), (quantized_element, quantized_extents)] =
            operand_carry_ports(self.backend(), rows, width);
        Ok(OperandCarry {
            rows: self.port(rows_element, &rows_extents)?,
            quantized: self.port(quantized_element, &quantized_extents)?,
            activation,
        })
    }

    /// The node producing `result` emits its normed operand into `carry`'s
    /// ports in `forms`, those the carry's readers in the next graph take
    /// (sealing refuses a node that emits none, `OperandEmitter`).
    pub fn carry_out(
        &mut self,
        result: WorkflowResultRef,
        carry: &OperandCarry,
        forms: OperandForms,
    ) -> Result<(), WorkflowError> {
        add_carry(self.backend(), self.identity, &self.ports, self.nodes.len(), &mut self.carries, carry, forms, CarryEnd::Out(result))
    }

    /// Each consumer of `hidden`'s whole tensor whose operand is normed by
    /// `norm`'s tensor under `epsilon` reads it from `carry`'s ports, which
    /// hold it in `forms`, its formation left out (sealing refuses a carry
    /// no consumer reads, `UnreadOperandCarry`, and one whose forms differ
    /// from a reader's kernel's, `OperandForms`).
    pub fn carry_in(
        &mut self,
        hidden: NativePort,
        carry: &OperandCarry,
        forms: OperandForms,
        norm: NativePort,
        epsilon: f32,
    ) -> Result<(), WorkflowError> {
        let end = CarryEnd::In { hidden, norm, epsilon };
        add_carry(self.backend(), self.identity, &self.ports, self.nodes.len(), &mut self.carries, carry, forms, end)
    }

    /// Seal the graph as a plan whose runs replay graphs: on CUDA graphs
    /// recorded as a run first needs one, once the device's queued work has
    /// drained.
    pub fn seal(self) -> Result<NativeGraphPlan, CallError> {
        self.sealed(false)
    }

    /// Seal the graph as a launched plan: per-use work whose shapes no load
    /// can enumerate ahead (rows a request brings), so no graph of it is
    /// kept. On CUDA, where recording a graph drains the device, its runs
    /// are launched call by call in their submission's stream order, and a
    /// slot of it holds no graph, so it runs with work in flight unhindered;
    /// elsewhere its graphs are recorded at a shape's first use, as every
    /// plan's are.
    pub fn seal_launched(self) -> Result<NativeGraphPlan, CallError> {
        self.sealed(true)
    }

    fn sealed(mut self, launched: bool) -> Result<NativeGraphPlan, CallError> {
        if self.nodes.is_empty() {
            return Err(CallError::Workflow(WorkflowError::Empty));
        }
        validate_park(&self.timelines, self.nodes.len(), false).map_err(CallError::Workflow)?;
        validate_used_ports(
            self.ports.len(),
            self.nodes.iter().map(|node| (&node.args, node.condition.map(|condition| condition.port.reference.result))),
            self.timeline_conditions.iter().map(|&(_, (port, _, _))| port),
            &self.exports,
            &self.stores,
            &self.carries,
        )
        .map_err(CallError::Workflow)?;
        // A sealed plan's vectors hold exactly their lengths, so its host
        // heap follows from its topology (`NativeGraphPlan::host_heap`,
        // `NativeGraphMetadataDraft::plan_heap`).
        self.ports = exact(self.ports);
        for port in &mut self.ports {
            port.extents = exact(std::mem::take(&mut port.extents));
            port.strides = exact(std::mem::take(&mut port.strides));
        }
        self.exports = exact(self.exports);
        let identity = self.identity;
        let device_identity = self.device.kind.identity();
        let mut results: Vec<Vec<Option<NativeTensorSpec>>> = Vec::with_capacity(self.nodes.len());
        let mut planned = Vec::with_capacity(self.nodes.len());
        let mut shaped = Vec::with_capacity(self.nodes.len());
        for node in self.nodes {
            node.kernel.inner.validate_graph_node(device_identity)?;
            let arguments =
                describe_arguments(&node.args, &self.ports, &results, identity, device_identity)?;
            let shape = node.kernel.inner.shape(&arguments)?;
            results.push(shape.results.clone());
            planned.push(PlannedNode {
                args: Arc::new(node.args),
                scratch: shape.scratch.clone(),
                activation: node.kernel.inner.activation(),
                condition: node
                    .condition
                    .map(|condition| (condition.port.reference.result, condition.index, condition.encoded)),
                share: node.share,
            });
            shaped.push((node.kernel.inner.clone(), arguments, shape));
        }
        for reference in &self.exports {
            if reference.node != INPUT_NODE && result_spec(&results, *reference).is_none() {
                return Err(CallError::Workflow(WorkflowError::MissingProducerResult));
            }
        }
        validate_stores(&self.stores, &self.ports, &results, &self.exports)
            .map_err(CallError::Workflow)?;
        validate_shares(&planned, &results, &self.exports, &self.stores).map_err(CallError::Workflow)?;
        let links = operand_links(&planned, &self.carries).map_err(CallError::Workflow)?;
        charge_node_emissions(&mut planned, &links);
        // A consumer whose operands its producers emit (in the graph or
        // through a carry), where each stands for the one it would form,
        // leaves out the launch that forms them, and each of those producers
        // emits: its word for the operand (`abi::emitted_word`) is set from
        // the forms its consumer reads. Every other call emits nothing.
        let mut emitting: Vec<(usize, usize, u64)> = Vec::new();
        for (node, (_, _, shape)) in shaped.iter_mut().enumerate() {
            let scratch = &planned[node].scratch;
            let left_out = formations_left_out(node, scratch, &shape.forms, &links);
            for carried in links.carried.iter().filter(|carried| carried.node == node) {
                let carry = &self.carries[carried.carry];
                match (scratch[carried.scratch].operand, shape.forms[carried.scratch]) {
                    // A carried consumer reads the carry alone: its forms are
                    // the carry's and the launch forming them is left out.
                    (Some(ScratchOperand::Formed { formation, rows, .. }), Some(at)) => {
                        let blocks = links.carried.iter().any(|other| {
                            (other.node, other.carry, other.port) == (node, carried.carry, carry.quantized)
                        });
                        if !carry.forms.read_by(rows, at, blocks) || !left_out.contains(&(formation as usize)) {
                            return Err(CallError::Workflow(WorkflowError::OperandForms { node }));
                        }
                    }
                    (Some(ScratchOperand::Emitted { rows, .. }), None) => {
                        emitting.push((node, carried.scratch, carry.forms.word(rows)));
                    }
                    _ => unreachable!("a carried buffer is an operand buffer"),
                }
            }
            for pair in links.pairs.iter().filter(|pair| pair.consumer == node) {
                let (Some(ScratchOperand::Formed { formation, rows, .. }), Some(at)) =
                    (scratch[pair.formed].operand, shape.forms[pair.formed])
                else {
                    unreachable!("a paired consumer's buffer is a formed operand");
                };
                if left_out.contains(&(formation as usize)) {
                    emitting.push((pair.producer, pair.emitted, emission_word(rows, at.formed, at.recipe)));
                }
            }
            for &launch in &left_out {
                shape.launches.geometry[launch] = None;
            }
        }
        for (producer, emitted, word) in emitting {
            let (kernel, _, shape) = &mut shaped[producer];
            shape.words[super::abi::emitted_word(kernel.schema(), kernel.implementation(), emitted)] = word;
        }
        let backend = super::backend_name(&self.device.kind);
        let launches = shaped
            .iter()
            .map(|(kernel, _, shape)| {
                let active = kernel
                    .implementation()
                    .dispatch_count(shape.launches.rounds, |i| shape.launches.geometry[i].is_some());
                SealedNodeShape::of(kernel.schema(), kernel.implementation())
                    .launch_census(backend, active)
            })
            .try_fold(GraphCensus::default(), GraphCensus::plus)
            .expect("a graph's launch census fits u64");
        let upload_mirror = self.device.mirrors_upload_to_device()
            && self.ports.iter().any(|port| port.owned_input);
        let recorded = recorded_census(backend, shaped.len(), launches, &self.timelines, &self.marks, upload_mirror);
        let storage = if let Some(layout) = &self.layout {
            layout
                .storage_for(&self.ports, &planned, &links, &results, &self.exports, &self.stores)
                .map_err(CallError::Workflow)?
        } else {
            plan_storage(&self.ports, &planned, &links, &results, &self.exports, &self.stores)
        };
        let mut timeline_conditions = Vec::with_capacity(self.timeline_conditions.len());
        let mut port_uses = vec![PortUse::default(); self.ports.len()];
        for &(timeline, (port, index, encoded)) in &self.timeline_conditions {
            let site = storage.port_placements[port as usize]
                .map_or((Region::External(port), 0), Placement::site);
            let (word, offset) = match site {
                (Region::External(port), offset) => {
                    port_uses[port as usize].condition = true;
                    (HostWord::Port(port), offset)
                }
                (Region::Upload, offset) => (HostWord::Upload, offset),
                (Region::Workspace | Region::Sync | Region::Outputs, _) => {
                    return Err(CallError::Workflow(WorkflowError::ConditionWord {
                        node: self.timelines[timeline].0,
                    }));
                }
            };
            timeline_conditions.push(TimelineCondition {
                timeline: u32::try_from(timeline).expect("timeline ordinal fits u32"),
                word,
                offset: offset + 4 * index,
                encoded,
            });
        }
        let mut executable = Executable {
            nodes: Vec::with_capacity(planned.len()),
            external_writes: vec![false; self.ports.len()],
            port_uses,
            upload_written: false,
            exclusive: None,
            timelines: exact(self.timelines),
            timeline_conditions: exact(timeline_conditions),
            marks: exact(self.marks),
            workspace_records: 0,
        };
        let store_offsets: Vec<(WorkflowResultRef, u64)> = self
            .stores
            .iter()
            .filter(|store| store.sliced)
            .map(|store| {
                let port = &self.ports[store.port as usize];
                let spec = result_spec(&results, store.result)
                    .expect("validated store_slice result exists");
                let offset = store_slice_offset(port, spec, store.leading_offset)
                    .expect("validated store_slice offset");
                (store.result, offset)
            })
            .collect();
        for (node, ((kernel, arguments, shape), planned)) in
            shaped.into_iter().zip(&planned).enumerate()
        {
            executable
                .seal_node(kernel, &arguments, shape, planned, &storage, &store_offsets, &self.ports, node)
                .map_err(CallError::Workflow)?;
            executable.exclude(node, planned)?;
        }
        executable.refuse_plain_overlaps()?;
        let shape = PlanShape::of(identity, self.layout.as_deref(), &executable);
        let (candidate, flat) = SealedTopology::pack(
            self.ports,
            executable,
            results,
            self.exports,
            storage.port_placements,
            storage.placements,
        );
        let topology = if let Some(layout) = &self.layout {
            let mut slot = layout.topology.lock().expect("layout topology lock");
            match &*slot {
                Some(cached) => {
                    assert!(
                        **cached == candidate,
                        "invariant violated: plan sealed into layout {} produced a different static topology",
                        layout.identity
                    );
                    Arc::clone(cached)
                }
                None => {
                    let shared = Arc::new(candidate);
                    *slot = Some(Arc::clone(&shared));
                    shared
                }
            }
        } else {
            Arc::new(candidate)
        };
        self.device.native.register_plan_key(backend, shape.keyed(backend));
        Ok(NativeGraphPlan {
            identity,
            shape,
            device: self.device,
            topology,
            kernels: flat.kernels,
            rounds: flat.rounds,
            site_bytes: flat.site_bytes,
            site_offsets: flat.site_offsets,
            site_records: flat.site_records,
            port_uses: flat.port_uses,
            port_byte_lens: flat.port_byte_lens,
            result_byte_lens: flat.result_byte_lens,
            extents_and_strides: flat.extents_and_strides,
            words: flat.words,
            word_ends: flat.word_ends,
            launches: flat.launches,
            launch_ends: flat.launch_ends,
            conditions: flat.conditions,
            condition_ends: flat.condition_ends,
            workspace_records: flat.workspace_records,
            scratch_bytes: storage.scratch_bytes,
            scratch_floor_bytes: storage.scratch_floor_bytes,
            sync_bytes: storage.sync_bytes,
            output_bytes: storage.output_bytes,
            upload_bytes: storage.upload_bytes,
            recorded,
            launched,
        })
    }
}

/// Per-node active-launch accounting for metadata graph certification:
/// - [`Self::Mask`]: bitmask of active static launch ordinals (used on CUDA,
///   where one layout graph holds the bitwise union of active launch ordinals
///   across every class sealed into it).
/// - [`Self::Count`]: active dispatched launch count, expanding any
///   `repeat (ROUNDS)` block (`before + body * rounds + after`; merged via
///   element-wise maximum across classes on non-CUDA backends).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeLaunches {
    Mask(u64),
    Count(u64),
}

impl NodeLaunches {
    /// Conservative default when a caller supplies no active-launch bound: all
    /// declared static launches (as a bitmask on CUDA, or a count elsewhere).
    pub fn default_for(backend: BackendName, static_launches: usize) -> Self {
        match backend {
            BackendName::Cuda => {
                let mask = if static_launches >= 64 { u64::MAX } else { (1u64 << static_launches) - 1 };
                Self::Mask(mask)
            }
            BackendName::Vulkan | BackendName::Metal | BackendName::Cpu => Self::Count(static_launches as u64),
        }
    }

    /// Number of launches recorded for one run of this node.
    pub fn count(self) -> u64 {
        match self {
            Self::Mask(mask) => u64::from(mask.count_ones()),
            Self::Count(count) => count,
        }
    }

    /// Combine active-launch bounds across two concrete classes in one
    /// certified layout group: bitwise union for CUDA launch masks, maximum
    /// count for non-CUDA launch counts.
    pub fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Mask(a), Self::Mask(b)) => Self::Mask(a | b),
            (Self::Count(a), Self::Count(b)) => Self::Count(a.max(b)),
            (a, b) => Self::Count(a.count().max(b.count())),
        }
    }
}

/// Per-node metadata recorded in [`NativeGraphMetadataDraft`].
struct MetadataNode {
    planned: PlannedNode,
    /// The name of this node's checked entry, which a mismatch names.
    entry: &'static str,
    /// The lengths of this node's sealed form's vectors.
    shape: SealedNodeShape,
    results: Vec<Option<NativeTensorSpec>>,
    /// The active-launch bound at this node's enqueued dimensions
    /// ([`recorded_census`]).
    active_launches: NodeLaunches,
}

impl MetadataNode {
    fn plan_heap_node(&self) -> PlanHeapNode {
        PlanHeapNode {
            buffers: self.shape.buffers,
            arguments: self.shape.arguments,
            words: self.shape.words,
            launches: self.shape.launches,
            conditions: self.shape.conditions
                + if self.planned.condition.is_some() { self.shape.launches } else { 0 },
        }
    }
}

impl AsRef<PlannedNode> for MetadataNode {
    fn as_ref(&self) -> &PlannedNode {
        &self.planned
    }
}

impl AsMut<PlannedNode> for MetadataNode {
    fn as_mut(&mut self) -> &mut PlannedNode {
        &mut self.planned
    }
}

impl AsRef<[Option<NativeTensorSpec>]> for MetadataNode {
    fn as_ref(&self) -> &[Option<NativeTensorSpec>] {
        &self.results
    }
}

/// Storage-only graph construction from checked entry metadata. It uses the
/// same port identities and interval allocator as a prepared native graph,
/// but owns no device, formed kernel, or executable node.
pub struct NativeGraphMetadataDraft {
    /// The backend whose native declarations it checks, which records it.
    backend: BackendName,
    identity: u64,
    ports: Vec<PortSpec>,
    nodes: Vec<MetadataNode>,
    exports: Vec<WorkflowResultRef>,
    stores: Vec<Store>,
    /// Operands carried out to and in from other graphs
    /// (`NativeGraphDraft::carry_out`, `carry_in`).
    carries: Vec<Carry>,
    timelines: Vec<(usize, TimelineNode)>,
    timeline_conditions: Vec<(usize, Condition)>,
    marks: Vec<usize>,
}

/// A Seismic placement for a dominating graph class. Exact graphs with the
/// same edges and smaller checked buffers can seal directly into its offsets.
pub struct NativeGraphLayout {
    /// What plans sealed into it share as their shape (`NativeGraphPlan::shape`).
    identity: u64,
    storage: StoragePlan,
    signature: StorageSignature,
    port_capacity: Vec<u64>,
    result_capacity: Vec<Vec<Option<u64>>>,
    scratch_capacity: Vec<Vec<ScratchNeed>>,
    /// The host heap of a plan sealed into this layout
    /// (`NativeGraphMetadataDraft::plan_heap` of the layout's topology).
    plan_heap: HostHeap,
    /// The host heap of the shared static [`SealedTopology`] held once per
    /// layout across every plan sealed into it.
    topology_heap: HostHeap,
    /// The topology's timeline nodes.
    timelines: usize,
    /// What recording one run of a plan sealed into it takes.
    recorded: GraphCensus,
    /// Shared static topology for all plans sealed into this layout.
    topology: Arc<std::sync::Mutex<Option<Arc<SealedTopology>>>>,
}

impl NativeGraphLayout {
    /// Unique identifier of this layout, shared by clones of it and by every
    /// plan sealed into it.
    pub fn identity(&self) -> u64 {
        self.identity
    }

    /// The host heap of each plan sealed into this layout: every flat slice of
    /// a sealed plan has a length the layout's topology fixes, so its classes'
    /// plans hold the same heap. `NativeGraphPlan::host_heap` is what a sealed
    /// plan holds.
    pub fn plan_heap(&self) -> HostHeap {
        self.plan_heap
    }

    /// The host heap of the shared static topology held once across all plans
    /// sealed into this layout (`NativeGraphPlan::topology_heap`).
    pub fn topology_heap(&self) -> HostHeap {
        self.topology_heap
    }

    /// The host heap of one static binding of a plan sealed into this
    /// layout (`BoundNativeGraphPlan::host_heap` is what a binding holds):
    /// a binding holds, for each port of the plan, the tensor bound to it
    /// and whether it is external and checked, and for each timeline node
    /// its timeline and value.
    pub fn bound_heap(&self) -> HostHeap {
        bindings_heap(self.port_capacity.len(), self.timelines)
    }

    /// What a plan sealed into this layout holds: every class of its
    /// topology records the same launches ([`SealedNodeShape`]).
    pub fn storage_bytes(&self) -> NativeGraphStorageBytes {
        NativeGraphStorageBytes {
            workspace: self.storage.scratch_bytes,
            sync: self.storage.sync_bytes,
            output: self.storage.output_bytes,
            upload: self.storage.upload_bytes,
            recorded: self.recorded,
        }
    }

    /// The storage of an exact graph sealed into this layout: refused
    /// unless its topology (its edges and carries among them, so each
    /// carried buffer lies on the same port) is the layout's and every
    /// buffer fits its capacity.
    fn storage_for<N: AsRef<PlannedNode>, R: AsRef<[Option<NativeTensorSpec>]>>(
        &self,
        ports: &[PortSpec],
        nodes: &[N],
        links: &OperandLinks,
        results: &[R],
        exports: &[WorkflowResultRef],
        stores: &[Store],
    ) -> Result<StoragePlan, WorkflowError> {
        let topology = || WorkflowError::NativeGraphLayoutMismatch(LayoutMismatch::Topology);
        let exceeds = |buffer, bytes, capacity| {
            WorkflowError::NativeGraphLayoutMismatch(LayoutMismatch::Exceeds {
                buffer,
                bytes,
                capacity,
            })
        };
        if storage_signature(ports, nodes, links, results, exports, stores) != self.signature
            || ports.len() != self.port_capacity.len()
            || results.len() != self.result_capacity.len()
            || nodes.len() != self.scratch_capacity.len()
        {
            return Err(topology());
        }
        for (port, (spec, &capacity)) in ports.iter().zip(&self.port_capacity).enumerate() {
            if spec.byte_len > capacity {
                let buffer = GraphBuffer::Port {
                    port,
                    extents: spec.extents.clone(),
                };
                return Err(exceeds(buffer, spec.byte_len, capacity));
            }
        }
        for (launch, (row, capacities)) in results.iter().zip(&self.result_capacity).enumerate() {
            let row = row.as_ref();
            if row.len() != capacities.len() {
                return Err(topology());
            }
            for (result, (spec, capacity)) in row.iter().zip(capacities).enumerate() {
                match (spec, *capacity) {
                    (Some(spec), Some(capacity)) if spec.byte_len > capacity => {
                        let buffer = GraphBuffer::Result {
                            launch,
                            result,
                            extents: spec.extents.clone(),
                        };
                        return Err(exceeds(buffer, spec.byte_len, capacity));
                    }
                    (Some(_), Some(_)) | (None, None) => {}
                    (Some(_), None) | (None, Some(_)) => return Err(topology()),
                }
            }
        }
        for (launch, (node, capacities)) in nodes.iter().zip(&self.scratch_capacity).enumerate() {
            let node = node.as_ref();
            if node.scratch.len() != capacities.len() {
                return Err(topology());
            }
            for (scratch, (need, capacity)) in node.scratch.iter().zip(capacities).enumerate() {
                if need.sync != capacity.sync || need.operand != capacity.operand || need.emission != capacity.emission {
                    return Err(topology());
                }
                if need.bytes > capacity.bytes {
                    let buffer = GraphBuffer::Scratch { launch, scratch };
                    return Err(exceeds(buffer, need.bytes, capacity.bytes));
                }
            }
        }
        Ok(self.storage.clone())
    }
}

#[derive(Clone, PartialEq, Eq)]
struct StorageSignature {
    ports: Vec<(RepresentationId, bool, bool, bool)>,
    results: Vec<Vec<Option<RepresentationId>>>,
    edges: Vec<Vec<Option<(u32, u32)>>>,
    exports: Vec<(u32, u32)>,
    /// Each stored result's (node, result, port, leading_offset, sliced).
    stores: Vec<(u32, u32, u32, u64, bool)>,
    /// Per node, its condition and its shared result (ordinal, the result it
    /// shares).
    conditions: Vec<(Option<Condition>, Option<(u32, u32, u32)>)>,
    /// Each carried buffer's (node, buffer, port).
    carried: Vec<(usize, usize, u32)>,
}

fn storage_signature<N: AsRef<PlannedNode>, R: AsRef<[Option<NativeTensorSpec>]>>(
    ports: &[PortSpec],
    nodes: &[N],
    links: &OperandLinks,
    results: &[R],
    exports: &[WorkflowResultRef],
    stores: &[Store],
) -> StorageSignature {
    StorageSignature {
        ports: ports
            .iter()
            .map(|port| {
                (
                    port.representation,
                    port.local,
                    port.owned_input,
                    port.prewritten,
                )
            })
            .collect(),
        results: results
            .iter()
            .map(|row| {
                row.as_ref()
                    .iter()
                    .map(|result| result.as_ref().map(|result| result.representation))
                    .collect()
            })
            .collect(),
        edges: nodes
            .iter()
            .map(|node| {
                node.as_ref()
                    .args
                    .arguments()
                    .iter()
                    .map(|argument| {
                        argument_reference(argument)
                            .map(|reference| (reference.node, reference.result))
                    })
                    .collect()
            })
            .collect(),
        exports: exports
            .iter()
            .map(|reference| (reference.node, reference.result))
            .collect(),
        stores: stores
            .iter()
            .map(|store| {
                (
                    store.result.node,
                    store.result.result,
                    store.port,
                    store.leading_offset,
                    store.sliced,
                )
            })
            .collect(),
        conditions: nodes
            .iter()
            .map(|node| {
                let node = node.as_ref();
                (node.condition, node.share.map(|(ordinal, primary)| (ordinal, primary.node, primary.result)))
            })
            .collect(),
        carried: links.carried.iter().map(|carried| (carried.node, carried.scratch, carried.port)).collect(),
    }
}

/// What a graph holds while it runs and once it is recorded: its storage
/// (workspace, sync region, output arena, upload region) and what recording
/// one run of it may take ([`GraphCensus`]). The sync region is each
/// execution slot's own; the workspace may be shared by slots whose runs
/// never overlap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NativeGraphStorageBytes {
    pub workspace: u64,
    pub sync: u64,
    pub output: u64,
    pub upload: u64,
    pub recorded: GraphCensus,
}

impl NativeGraphStorageBytes {
    /// What one run of either graph holds at most: each term's larger.
    pub fn most(self, other: Self) -> Self {
        Self {
            workspace: self.workspace.max(other.workspace),
            sync: self.sync.max(other.sync),
            output: self.output.max(other.output),
            upload: self.upload.max(other.upload),
            recorded: self.recorded.most(other.recorded),
        }
    }

    /// Whether `self` (an exact class sealed into a certified layout) fits
    /// within `certified`: storage capacities (`workspace`, `sync`, `output`,
    /// `upload`) must match the layout's exactly, while `recorded` may be at
    /// most the layout's because a layout certified across multiple row
    /// classes holds the group's maximum active launch census.
    pub fn within(self, certified: Self) -> bool {
        self.workspace == certified.workspace
            && self.sync == certified.sync
            && self.output == certified.output
            && self.upload == certified.upload
            && self.recorded.graphs <= certified.recorded.graphs
            && self.recorded.launches <= certified.recorded.launches
            && self.recorded.arguments <= certified.recorded.arguments
            && self.recorded.largest <= certified.recorded.largest
    }
}

/// What a plan's graphs are keyed by beside the storage its runs bind
/// (`ReplayKeys`).
///
/// - A CUDA graph's launches are parameters, its function, geometry, words
///   and addresses set in place and its launches enabled or not
///   (`DirectGraph::bind`): its shape is its layout's, which every class
///   and block sealed into the layout shares, with a node for every launch
///   any plan of the layout its slot runs makes (`super::LayoutForms`, of
///   each plan's `structure`).
/// - A Vulkan graph records each launch's pipeline and groups, and leaves
///   out the launches its run does not encode: its shape is its plan's, a
///   graph for each encoding a run of it makes.
/// - A Metal schedule is a submission's, of its plans.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PlanShape {
    /// The layout's identity, or the plan's where it was sealed alone.
    pub(crate) layout: u64,
    pub(crate) identity: u64,
    /// CUDA: the launches each node makes, as `launch_structure` writes
    /// them; empty elsewhere.
    pub(crate) structure: Vec<u64>,
}

impl PlanShape {
    fn of(identity: u64, layout: Option<&NativeGraphLayout>, executable: &Executable) -> Self {
        let mut structure = Vec::new();
        for node in &executable.nodes {
            if let NativeRoute::Cuda { .. } = &node.kernel.route {
                super::cuda::launch_structure(&node.launches.geometry, &mut structure);
            }
        }
        Self {
            layout: layout.map_or(identity, |layout| layout.identity),
            identity,
            structure,
        }
    }

    /// The first word of its graphs' keys on `backend` (`ReplayKeys::key`),
    /// which the device counts its graphs by (`Replays::plan_counts`): its
    /// layout's on CUDA, its own elsewhere.
    pub(crate) fn keyed(&self, backend: BackendName) -> u64 {
        match backend {
            BackendName::Cuda => self.layout,
            BackendName::Vulkan | BackendName::Metal | BackendName::Cpu => self.identity,
        }
    }
}

/// What recording one run of a graph of `shapes`' nodes and the timeline
/// nodes `timelines` takes at most on `backend`: every launch its nodes
/// declare, in a graph of the run's own (a run's calls are a graph of their
/// shape, `ReplayKeys`), and for each timeline node a graph more, where it
/// ends the graph the calls before it are recorded in whether or not a run
/// binds it (`graph_segments`), or on CUDA the nodes of it a graph holds
/// instead (`cuda::timeline_nodes`). Every run of the plan, on any slot or
/// place, replays these graphs.
/// What recording one run of a graph of `(arguments, words, launches)` nodes
/// and `timelines` takes at most on `backend` (exact match with
/// [`SealedNodeShape::of`] + [`recorded_census`]).
pub fn recorded_census_of(
    backend: BackendName,
    nodes: &[(usize, usize, usize)],
    timelines: &[TimelineNode],
    upload_mirror: bool,
) -> GraphCensus {
    let launches = nodes
        .iter()
        .map(|&(arguments, words, launches)| {
            let launch_arguments = argument_bytes(backend, arguments as u64, 8 * words as u64);
            GraphCensus::launch(launch_arguments)
                .times(launches as u64)
                .expect("a node's launch census fits u64")
        })
        .try_fold(GraphCensus::default(), GraphCensus::plus)
        .expect("a graph's launch census fits u64");
    let (graphs, held) = match backend {
        BackendName::Cuda => (
            0,
            timelines.iter().map(|&node| super::cuda::timeline_nodes(node)).sum::<u64>()
                + u64::from(!nodes.is_empty() && upload_mirror),
        ),
        BackendName::Vulkan | BackendName::Metal | BackendName::Cpu => (timelines.len() as u64, 0),
    };
    GraphCensus { graphs: 1 + graphs, launches: launches.launches + held, ..launches }
}

/// Per-node sealed vector lengths needed to compute a plan's [`HostHeap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanHeapNode {
    pub buffers: usize,
    pub arguments: usize,
    pub words: usize,
    pub launches: usize,
    pub conditions: usize,
}

/// Element counts of every heap-owning field of [`NativeGraphPlan`].
/// Both [`plan_heap_of`] and [`NativeGraphPlan::host_heap`] derive their
/// [`HostHeap`] from this single owner so no field can be missed or diverge.
struct PlanHeapCounts {
    nodes: usize,
    ports: usize,
    total_sites: usize,
    total_results: usize,
    extents_and_strides: usize,
    total_words: usize,
    total_launches: usize,
    total_conditions: usize,
}

fn plan_heap_from_counts(c: PlanHeapCounts) -> HostHeap {
    use std::mem::size_of;
    let mut heap = HostHeap::default();
    heap.hold(1, SHARED_PLAN_BYTES);
    heap.hold(c.nodes, size_of::<Arc<NativePrepared>>());
    heap.hold(c.nodes, size_of::<u64>());
    heap.hold(c.total_sites, size_of::<u64>());
    heap.hold(c.total_sites, size_of::<u64>());
    heap.hold(c.total_sites, size_of::<SiteRecords>());
    heap.hold(c.ports, size_of::<PortUse>());
    heap.hold(c.ports, size_of::<u64>());
    heap.hold(c.total_results, size_of::<u64>());
    heap.hold(c.extents_and_strides, size_of::<u64>());
    heap.hold(c.total_words, size_of::<u64>());
    heap.hold(c.nodes, size_of::<u32>());
    heap.hold(c.total_launches, size_of::<Option<LaunchGeometry>>());
    heap.hold(c.nodes, size_of::<u32>());
    heap.hold(c.total_conditions, size_of::<LaunchCondition>());
    heap.hold(c.total_launches, size_of::<u32>());
    heap
}

/// The per-plan host heap of a plan sealed from a topology of these lengths
/// (`NativeGraphPlan::host_heap`, single owner shared by
/// `NativeGraphMetadataDraft::plan_heap` and `SizingDraft`).
pub fn plan_heap_of(
    port_ranks: &[usize],
    nodes: &[PlanHeapNode],
    result_ranks: &[&[Option<usize>]],
) -> HostHeap {
    let port_total_ranks: usize = port_ranks.iter().sum();
    let result_total_ranks: usize = result_ranks
        .iter()
        .flat_map(|row| row.iter().flatten())
        .sum();
    plan_heap_from_counts(PlanHeapCounts {
        nodes: nodes.len(),
        ports: port_ranks.len(),
        total_sites: nodes.iter().map(|s| s.buffers).sum(),
        total_results: result_ranks.iter().map(|row| row.len()).sum(),
        extents_and_strides: 2 * (port_total_ranks + result_total_ranks),
        total_words: nodes.iter().map(|s| s.words).sum(),
        total_launches: nodes.iter().map(|s| s.launches).sum(),
        total_conditions: nodes.iter().map(|s| s.conditions).sum(),
    })
}

/// Element counts of every heap-owning field of [`SealedTopology`].
/// Both [`topology_heap_of`] and [`SealedTopology::host_heap`] derive their
/// [`HostHeap`] from this single owner so no field can be missed or diverge.
struct TopologyHeapCounts {
    ports: usize,
    nodes: usize,
    result_rows: usize,
    total_results: usize,
    exports: usize,
    timelines: usize,
    timeline_conditions: usize,
    marks: usize,
}

fn topology_heap_from_counts(
    c: TopologyHeapCounts,
    node_sites_and_reps: impl IntoIterator<Item = (usize, usize)>,
) -> HostHeap {
    use std::mem::size_of;
    let mut heap = HostHeap::default();
    heap.hold(1, SHARED_TOPOLOGY_BYTES);
    heap.hold(c.ports, size_of::<PortMeta>());
    heap.hold(c.nodes, size_of::<StaticNode>());
    for (sites, reps) in node_sites_and_reps {
        heap.hold(sites, size_of::<StaticSite>());
        heap.hold(reps, size_of::<&'static str>());
    }
    heap.hold(c.result_rows, size_of::<std::ops::Range<usize>>());
    heap.hold(
        c.total_results,
        size_of::<Option<(RepresentationId, std::ops::Range<usize>)>>(),
    );
    heap.hold(c.exports, size_of::<(u32, u32)>());
    heap.hold(c.ports, size_of::<Option<Placement>>());
    heap.hold(c.total_results, size_of::<Placement>());
    heap.hold(c.ports, size_of::<bool>());
    heap.hold(c.timelines, size_of::<(usize, TimelineNode)>());
    heap.hold(c.timeline_conditions, size_of::<TimelineCondition>());
    heap.hold(c.marks, size_of::<usize>());
    heap
}

/// The host heap of one shared [`SealedTopology`] allocation
/// (`NativeGraphPlan::topology_heap`, held once per [`NativeGraphLayout`]
/// across every plan sealed into it).
#[allow(clippy::too_many_arguments)]
pub fn topology_heap_of(
    port_count: usize,
    nodes: &[PlanHeapNode],
    result_rows: usize,
    total_results: usize,
    exports: usize,
    timelines: usize,
    timeline_conditions: usize,
    marks: usize,
) -> HostHeap {
    topology_heap_from_counts(
        TopologyHeapCounts {
            ports: port_count,
            nodes: nodes.len(),
            result_rows,
            total_results,
            exports,
            timelines,
            timeline_conditions,
            marks,
        },
        nodes.iter().map(|s| (s.buffers, s.arguments)),
    )
}

/// What recording one run of a graph takes on `backend`, given the summed
/// active-launch census `launches` across its `nodes` nodes:
/// - On CUDA: one graph when `nodes > 0`, with a node for each active
///   launch, the leading upload-mirror memcpy node when `upload_mirror`
///   (`DirectGraphBuilder::upload`), each span mark inside `(1..nodes)`,
///   and the nodes of each timeline node inside `(1..nodes)`
///   (`cuda::timeline_nodes`), matching [`NativeGraphPlan::run_graphs`]
///   exactly.
/// - On Vulkan, Metal and CPU: one graph plus one per timeline boundary,
///   holding only the active launches and their argument bytes.
fn recorded_census(
    backend: BackendName,
    nodes: usize,
    launches: GraphCensus,
    timelines: &[(usize, TimelineNode)],
    marks: &[usize],
    upload_mirror: bool,
) -> GraphCensus {
    match backend {
        BackendName::Cuda => {
            let held_timelines = timelines
                .iter()
                .filter(|(position, _)| (1..nodes).contains(position))
                .map(|&(_, node)| super::cuda::timeline_nodes(node))
                .sum::<u64>();
            let held_marks = marks
                .iter()
                .filter(|mark| (1..nodes).contains(mark))
                .count() as u64;
            let held_upload = u64::from(nodes > 0 && upload_mirror);
            GraphCensus {
                graphs: u64::from(nodes > 0),
                launches: launches.launches + held_marks + held_timelines + held_upload,
                arguments: 0,
                largest: 0,
            }
        }
        BackendName::Vulkan | BackendName::Metal | BackendName::Cpu => GraphCensus {
            graphs: 1 + timelines.len() as u64,
            ..launches
        },
    }
}

/// What recording one run of a CUDA graph takes: one graph when `nodes > 0`,
/// with a node for each active launch in `node_launches`, the leading
/// upload-mirror memcpy node when `upload_mirror`, each span mark inside
/// `(1..nodes)`, and the nodes of each timeline node inside `(1..nodes)`
/// (`cuda::timeline_nodes`), matching [`NativeGraphPlan::run_graphs`] exactly.
pub fn cuda_recorded_census(
    nodes: usize,
    node_launches: &[u64],
    timelines: &[(usize, TimelineNode)],
    marks: &[usize],
    upload_mirror: bool,
) -> GraphCensus {
    let launches = GraphCensus {
        launches: node_launches.iter().copied().sum::<u64>(),
        ..GraphCensus::default()
    };
    recorded_census(BackendName::Cuda, nodes, launches, timelines, marks, upload_mirror)
}

impl NativeGraphMetadataDraft {
    /// An empty graph of `backend`'s native declarations.
    pub fn new(backend: BackendName) -> Self {
        Self {
            backend,
            identity: NEXT_NATIVE_GRAPH.fetch_add(1, Ordering::Relaxed),
            ports: Vec::new(),
            nodes: Vec::new(),
            exports: Vec::new(),
            stores: Vec::new(),
            carries: Vec::new(),
            timelines: Vec::new(),
            timeline_conditions: Vec::new(),
            marks: Vec::new(),
        }
    }

    /// Number of enqueued nodes whose checked entry name equals `entry`.
    pub fn entry_count(&self, entry: &str) -> usize {
        self.nodes.iter().filter(|node| node.entry == entry).count()
    }

    /// A span mark after every node enqueued so far
    /// (`NativeGraphDraft::span_mark`), its ordinal returned.
    pub fn span_mark(&mut self) -> usize {
        self.marks.push(self.nodes.len());
        self.marks.len() - 1
    }

    /// A timeline node after every node enqueued so far
    /// (`NativeGraphDraft::timeline`).
    pub fn timeline<N: TimelineNodeKind>(&mut self, _node: N) -> NativeTimelinePort<N::Role> {
        add_timeline::<N>(self.identity, &mut self.timelines, self.nodes.len())
    }

    /// A conditional publication node after every node enqueued so far
    /// (`NativeGraphDraft::publish_under`).
    pub fn publish_under(
        &mut self,
        conditions: &[NodeCondition],
    ) -> Result<NativeTimelinePort<Parks>, WorkflowError> {
        add_publish_under(
            self.identity,
            &self.ports,
            &mut self.timelines,
            &mut self.timeline_conditions,
            self.nodes.len(),
            conditions,
        )
    }

    /// The host heap of the plan this topology seals to
    /// (`NativeGraphPlan::host_heap`), from the lengths of its vectors: the
    /// plan in its shared allocation, its ports, each node's buffers, words
    /// and launches, the result specs, the exports and the placements.
    pub fn plan_heap(&self) -> HostHeap {
        let port_ranks: Vec<usize> = self
            .ports
            .iter()
            .map(|port| {
                debug_assert_eq!(port.extents.len(), port.strides.len());
                port.extents.len()
            })
            .collect();
        let nodes: Vec<PlanHeapNode> = self.nodes.iter().map(MetadataNode::plan_heap_node).collect();
        let result_rows: Vec<Vec<Option<usize>>> = self
            .nodes
            .iter()
            .map(|node| {
                node.results
                    .iter()
                    .map(|spec| {
                        spec.as_ref().map(|s| {
                            debug_assert_eq!(s.extents.len(), s.strides.len());
                            s.extents.len()
                        })
                    })
                    .collect()
            })
            .collect();
        let result_slices: Vec<&[Option<usize>]> = result_rows.iter().map(Vec::as_slice).collect();
        plan_heap_of(&port_ranks, &nodes, &result_slices)
    }

    /// The host heap of one shared [`SealedTopology`] allocation for this
    /// topology (`NativeGraphPlan::topology_heap`).
    pub fn topology_heap(&self) -> HostHeap {
        let nodes: Vec<PlanHeapNode> = self.nodes.iter().map(MetadataNode::plan_heap_node).collect();
        let total_results: usize = self.nodes.iter().map(|node| node.results.len()).sum();
        topology_heap_of(
            self.ports.len(),
            &nodes,
            self.nodes.len(),
            total_results,
            self.exports.len(),
            self.timelines.len(),
            self.timeline_conditions.len(),
            self.marks.len(),
        )
    }

    pub fn port(
        &mut self,
        representation: RepresentationId,
        extents: &[u64],
        local: bool,
        owned_input: bool,
    ) -> Result<NativePort, TensorError> {
        let layout = layout::canonical(representation, extents)?;
        Ok(add_port(self.identity, &mut self.ports, PortSpec {
            representation,
            extents: extents.to_vec(),
            strides: layout.strides,
            byte_len: layout.byte_len,
            local,
            owned_input,
            prewritten: false,
        }))
    }

    pub fn prewrite(&mut self, port: NativePort) -> Result<(), WorkflowError> {
        prewrite_port(self.identity, &mut self.ports, port)
    }

    /// Enqueue node `entry` (its checked entry's name) over `args`, its
    /// parameters and results of these shapes, with `scratch`, its entry's
    /// activation element bound to `activation` ([`super::OPERAND_ACTIVATION`])
    /// where it has one.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue(
        &mut self,
        entry: &'static str,
        args: EncodedWorkflowArgs,
        parameter_shapes: Vec<Option<(RepresentationId, Vec<u64>)>>,
        result_shapes: Vec<Option<(RepresentationId, Vec<u64>)>>,
        scratch: Vec<ScratchNeed>,
        activation: Option<RepresentationId>,
        shape: SealedNodeShape,
        active_launches: Option<NodeLaunches>,
    ) -> Result<PendingWorkflowResults, CallError> {
        let node = u32::try_from(self.nodes.len()).expect("native graph node ordinal exhausted");
        validate_node_references(self.identity, self.ports.len(), node, &args)
            .map_err(CallError::Workflow)?;
        validate_metadata_arguments(entry, &args, &parameter_shapes, &self.ports, &self.nodes, None)?;
        validate_park(&self.timelines, self.nodes.len(), shape.parks).map_err(CallError::Workflow)?;
        let results = result_shapes
            .into_iter()
            .map(|shape| {
                let Some((representation, extents)) = shape else {
                    return Err(CallError::Workflow(WorkflowError::HostBoundaryRequired));
                };
                let layout =
                    layout::canonical(representation, &extents).map_err(CallError::Execution)?;
                Ok(Some(NativeTensorSpec {
                    representation,
                    extents,
                    strides: layout.strides,
                    byte_len: layout.byte_len,
                }))
            })
            .collect::<Result<Vec<_>, CallError>>()?;
        let count = u32::try_from(results.len()).expect("native result ordinal exhausted");
        let default_launches = NodeLaunches::default_for(self.backend, shape.launches);
        self.nodes.push(MetadataNode {
            planned: PlannedNode {
                args: Arc::new(args),
                scratch,
                activation,
                condition: None,
                share: None,
            },
            entry,
            shape,
            results,
            active_launches: active_launches.unwrap_or(default_launches),
        });
        Ok(PendingWorkflowResults::new(self.identity, node, count))
    }

    pub fn export(&mut self, reference: WorkflowResultRef) -> Result<(), WorkflowError> {
        add_export(self.identity, &self.ports, self.nodes.len(), &mut self.exports, reference)
    }

    /// [`Self::enqueue`] under `condition` (`NativeGraphDraft::enqueue_under`):
    /// planning holds the node as any other, its condition kept for the
    /// proof that results may share storage (`Self::share`).
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_under(
        &mut self,
        entry: &'static str,
        args: EncodedWorkflowArgs,
        parameter_shapes: Vec<Option<(RepresentationId, Vec<u64>)>>,
        result_shapes: Vec<Option<(RepresentationId, Vec<u64>)>>,
        scratch: Vec<ScratchNeed>,
        activation: Option<RepresentationId>,
        shape: SealedNodeShape,
        active_launches: Option<NodeLaunches>,
        condition: NodeCondition,
    ) -> Result<PendingWorkflowResults, CallError> {
        let port = condition_port(self.identity, &self.ports, self.nodes.len(), condition).map_err(CallError::Workflow)?;
        let pending = self.enqueue(entry, args, parameter_shapes, result_shapes, scratch, activation, shape, active_launches)?;
        self.nodes.last_mut().expect("the node just enqueued").planned.condition =
            Some((port, condition.index, condition.encoded));
        Ok(pending)
    }

    /// `NativeGraphDraft::share`.
    pub fn share(&mut self, other: WorkflowResultRef, primary: WorkflowResultRef) -> Result<(), WorkflowError> {
        let node = (other.workflow == self.identity && primary.workflow == self.identity)
            .then(|| self.nodes.get_mut(other.node as usize))
            .flatten()
            .filter(|node| node.planned.share.is_none())
            .ok_or(WorkflowError::SharedResult { node: other.node as usize })?;
        node.planned.share = Some((other.result, primary));
        Ok(())
    }

    /// `NativeGraphDraft::store`.
    pub fn store(&mut self, result: WorkflowResultRef, port: NativePort) -> Result<(), WorkflowError> {
        add_store(
            self.identity,
            &self.ports,
            self.nodes.len(),
            &mut self.stores,
            result,
            port,
            0,
            false,
        )
    }

    /// `NativeGraphDraft::store_slice`.
    pub fn store_slice(
        &mut self,
        result: WorkflowResultRef,
        port: NativePort,
        leading_offset: u64,
    ) -> Result<(), WorkflowError> {
        add_store(
            self.identity,
            &self.ports,
            self.nodes.len(),
            &mut self.stores,
            result,
            port,
            leading_offset,
            true,
        )
    }

    /// `NativeGraphDraft::carry_out`, in no form: `carry`'s ports are two
    /// of this graph's ports, of [`operand_carry_ports`]' shapes, and what
    /// the graph reserves for them is the same in every form
    /// ([`OperandForms`]).
    pub fn carry_out(&mut self, result: WorkflowResultRef, carry: &OperandCarry) -> Result<(), WorkflowError> {
        add_carry(self.backend, self.identity, &self.ports, self.nodes.len(), &mut self.carries, carry, (), CarryEnd::Out(result))
    }

    /// `NativeGraphDraft::carry_in`, in no form.
    pub fn carry_in(
        &mut self,
        hidden: NativePort,
        carry: &OperandCarry,
        norm: NativePort,
        epsilon: f32,
    ) -> Result<(), WorkflowError> {
        let end = CarryEnd::In { hidden, norm, epsilon };
        add_carry(self.backend, self.identity, &self.ports, self.nodes.len(), &mut self.carries, carry, (), end)
    }

    pub fn seal(mut self) -> Result<NativeGraphStorageBytes, WorkflowError> {
        let links = self.validate_topology()?;
        charge_node_emissions(&mut self.nodes, &links);
        let storage = plan_storage(
            &self.ports,
            &self.nodes,
            &links,
            &self.nodes,
            &self.exports,
            &self.stores,
        );
        Ok(NativeGraphStorageBytes {
            workspace: storage.scratch_bytes,
            sync: storage.sync_bytes,
            output: storage.output_bytes,
            upload: storage.upload_bytes,
            recorded: self.recorded(),
        })
    }

    /// What recording one run of this graph takes when each node makes the
    /// launches in `node_launches` ([`recorded_census`]).
    fn recorded_with(&self, node_launches: impl Iterator<Item = NodeLaunches>) -> GraphCensus {
        let launches = self
            .nodes
            .iter()
            .zip(node_launches)
            .map(|(node, active)| node.shape.launch_census(self.backend, active.count()))
            .try_fold(GraphCensus::default(), GraphCensus::plus)
            .expect("a graph's launch census fits u64");
        let has_owned_inputs = self.ports.iter().any(|port| port.owned_input);
        recorded_census(self.backend, self.nodes.len(), launches, &self.timelines, &self.marks, has_owned_inputs)
    }

    /// What recording one run of this graph takes when each node makes the
    /// launches in `node_launches` ([`recorded_census`]).
    fn recorded_for(&self, node_launches: &[NodeLaunches]) -> GraphCensus {
        debug_assert_eq!(node_launches.len(), self.nodes.len());
        self.recorded_with(node_launches.iter().copied())
    }

    /// What recording one run of this graph takes ([`recorded_census`]).
    fn recorded(&self) -> GraphCensus {
        self.recorded_with(self.nodes.iter().map(|node| node.active_launches))
    }

    /// Verify an exact checked metadata graph against the storage certificate
    /// used by executable preparation, without placing it again.
    pub fn seal_with_layout(
        mut self,
        layout: &NativeGraphLayout,
    ) -> Result<NativeGraphStorageBytes, WorkflowError> {
        let links = self.validate_topology()?;
        charge_node_emissions(&mut self.nodes, &links);
        let storage = layout.storage_for(
            &self.ports,
            &self.nodes,
            &links,
            &self.nodes,
            &self.exports,
            &self.stores,
        )?;
        Ok(NativeGraphStorageBytes {
            workspace: storage.scratch_bytes,
            sync: storage.sync_bytes,
            output: storage.output_bytes,
            upload: storage.upload_bytes,
            recorded: self.recorded(),
        })
    }

    /// It as a resource template for other exact shape classes, once its
    /// ordered edges and exports are validated.
    pub fn validated(self) -> Result<ValidatedMetadataDraft, WorkflowError> {
        let links = self.validate_topology()?;
        Ok(ValidatedMetadataDraft {
            links,
            plan_heap: self.plan_heap(),
            topology_heap: self.topology_heap(),
            bound_heap: bindings_heap(self.ports.len(), self.timelines.len()),
            census: self.recorded(),
            draft: self,
        })
    }

    /// Validate a graph's ordered edges, exports and carries: its operand
    /// links, where it has them.
    fn validate_topology(&self) -> Result<OperandLinks, WorkflowError> {
        if self.nodes.is_empty() {
            return Err(WorkflowError::Empty);
        }
        validate_used_ports(
            self.ports.len(),
            self.nodes
                .iter()
                .map(|node| (&*node.planned.args, node.planned.condition.map(|(port, _, _)| port))),
            self.timeline_conditions.iter().map(|&(_, (port, _, _))| port),
            &self.exports,
            &self.stores,
            &self.carries,
        )?;
        validate_park(&self.timelines, self.nodes.len(), false)?;
        for reference in &self.exports {
            if reference.node != INPUT_NODE && result_spec(&self.nodes, *reference).is_none() {
                return Err(WorkflowError::MissingProducerResult);
            }
        }
        validate_stores(&self.stores, &self.ports, &self.nodes, &self.exports)?;
        validate_shares(&self.nodes, &self.nodes, &self.exports, &self.stores)?;
        operand_links(&self.nodes, &self.carries)
    }
}

/// A metadata draft whose topology is validated
/// ([`NativeGraphMetadataDraft::validated`]): what a resource template
/// certifies every class of, each class checked and placed against the one
/// validation. What its topology alone decides is derived once with it.
pub struct ValidatedMetadataDraft {
    draft: NativeGraphMetadataDraft,
    /// Its operand links, which its topology decides.
    links: OperandLinks,
    plan_heap: HostHeap,
    topology_heap: HostHeap,
    bound_heap: HostHeap,
    /// What recording one run of it takes.
    census: GraphCensus,
}

impl ValidatedMetadataDraft {
    /// Whether this validated topology is valid at other shapes: each port's
    /// extents as `ports` gives them, each node's parameter and result
    /// shapes as `parameters` and `results` give them, and each view at
    /// `facts` (a graph trace's evaluated at another model's facts). Every check enqueueing,
    /// storing and sharing made of a shape is made again at them: each
    /// argument against its parameter, each stored result against its port,
    /// each shared result against its primary. The topology is this one's.
    #[allow(clippy::type_complexity)]
    pub fn validate_at(
        &self,
        facts: &[u64],
        ports: &[Vec<u64>],
        parameters: &[Vec<Option<(RepresentationId, Vec<u64>)>>],
        results: &[Vec<Option<(RepresentationId, Vec<u64>)>>],
    ) -> Result<(), CallError> {
        let topology = || CallError::Workflow(WorkflowError::NativeGraphLayoutMismatch(LayoutMismatch::Topology));
        if ports.len() != self.draft.ports.len()
            || parameters.len() != self.draft.nodes.len()
            || results.len() != self.draft.nodes.len()
        {
            return Err(topology());
        }
        let ports = self
            .draft
            .ports
            .iter()
            .zip(ports)
            .map(|(port, extents)| {
                let layout = layout::canonical(port.representation, extents).map_err(CallError::Execution)?;
                Ok(PortSpec {
                    extents: extents.clone(),
                    strides: layout.strides,
                    byte_len: layout.byte_len,
                    ..port.clone()
                })
            })
            .collect::<Result<Vec<_>, CallError>>()?;
        let results = self
            .draft
            .nodes
            .iter()
            .zip(results)
            .map(|(node, shapes)| {
                if node.results.len() != shapes.len() {
                    return Err(topology());
                }
                node.results
                    .iter()
                    .zip(shapes)
                    .map(|(recorded, shape)| match (recorded, shape) {
                        (Some(recorded), Some((representation, extents))) if recorded.representation == *representation => {
                            let layout = layout::canonical(*representation, extents).map_err(CallError::Execution)?;
                            Ok(Some(NativeTensorSpec {
                                representation: *representation,
                                extents: extents.clone(),
                                strides: layout.strides,
                                byte_len: layout.byte_len,
                            }))
                        }
                        (None, None) => Ok(None),
                        _ => Err(topology()),
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (node, parameters) in self.draft.nodes.iter().zip(parameters) {
            validate_metadata_arguments(node.entry, &node.planned.args, parameters, &ports, &results, Some(facts))?;
        }
        validate_stores(&self.draft.stores, &ports, &results, &self.draft.exports).map_err(CallError::Workflow)?;
        validate_shares(&self.draft.nodes, &results, &self.draft.exports, &self.draft.stores).map_err(CallError::Workflow)
    }

    /// Certify a single [`NativeGraphLayout`] as the element-wise maximum of
    /// buffer capacities and active launch counts across a non-empty sequence
    /// of concrete exact-shape drafts sharing one topology.
    ///
    /// Every draft must have the exact same topology (backend, entries,
    /// timelines, marks, scratch structure, and storage signature); any
    /// divergence is rejected as [`LayoutMismatch::Topology`].
    pub fn certify_group(
        drafts: impl IntoIterator<Item = NativeGraphMetadataDraft>,
    ) -> Result<NativeGraphLayout, WorkflowError> {
        let topology = || WorkflowError::NativeGraphLayoutMismatch(LayoutMismatch::Topology);
        let mut iter = drafts.into_iter();
        let first = iter.next().ok_or_else(topology)?;
        let validated = first.validated()?;
        let base_sig = storage_signature(
            &validated.draft.ports,
            &validated.draft.nodes,
            &validated.links,
            &validated.draft.nodes,
            &validated.draft.exports,
            &validated.draft.stores,
        );
        let mut ports: Vec<u64> = validated.draft.ports.iter().map(|p| p.byte_len).collect();
        let mut results: Vec<Vec<u64>> = validated
            .draft
            .nodes
            .iter()
            .map(|node| node.results.iter().map(|r| r.as_ref().map_or(0, |s| s.byte_len)).collect())
            .collect();
        let mut scratch: Vec<Vec<ScratchNeed>> = validated
            .draft
            .nodes
            .iter()
            .map(|node| node.planned.scratch.clone())
            .collect();
        let mut active_launches: Vec<NodeLaunches> = validated
            .draft
            .nodes
            .iter()
            .map(|node| node.active_launches)
            .collect();

        for draft in iter {
            let links = draft.validate_topology()?;
            let same_entries = draft.nodes.len() == validated.draft.nodes.len()
                && draft
                    .nodes
                    .iter()
                    .zip(&validated.draft.nodes)
                    .all(|(a, b)| a.entry == b.entry);
            if draft.backend != validated.draft.backend
                || !same_entries
                || draft.timelines != validated.draft.timelines
                || draft.timeline_conditions != validated.draft.timeline_conditions
                || draft.marks != validated.draft.marks
                || storage_signature(
                    &draft.ports,
                    &draft.nodes,
                    &links,
                    &draft.nodes,
                    &draft.exports,
                    &draft.stores,
                ) != base_sig
            {
                return Err(topology());
            }
            for (cap, port) in ports.iter_mut().zip(&draft.ports) {
                *cap = (*cap).max(port.byte_len);
            }
            for (row_cap, node) in results.iter_mut().zip(&draft.nodes) {
                for (cap, result) in row_cap.iter_mut().zip(&node.results) {
                    if let Some(spec) = result {
                        *cap = (*cap).max(spec.byte_len);
                    }
                }
            }
            for (node_cap, node) in scratch.iter_mut().zip(&draft.nodes) {
                if node_cap.len() != node.planned.scratch.len() {
                    return Err(topology());
                }
                for (cap, need) in node_cap.iter_mut().zip(&node.planned.scratch) {
                    if cap.sync != need.sync || cap.operand != need.operand {
                        return Err(topology());
                    }
                    cap.bytes = cap.bytes.max(need.bytes);
                }
            }
            for (cap, node) in active_launches.iter_mut().zip(&draft.nodes) {
                *cap = cap.merge(node.active_launches);
            }
        }
        validated.capacity_layout(&ports, &results, scratch, Some(&active_launches))
    }

    /// Place this validated topology once with every buffer at its supplied
    /// byte capacity: the largest size it takes in any class the layout is
    /// certified for. Placement reads only sizes, lifetimes and regions, so
    /// any exact class of the same topology whose buffers fit these
    /// capacities seals into the resulting offsets.
    pub fn capacity_layout(
        &self,
        ports: &[u64],
        results: &[Vec<u64>],
        scratch: Vec<Vec<ScratchNeed>>,
        active_launches: Option<&[NodeLaunches]>,
    ) -> Result<NativeGraphLayout, WorkflowError> {
        let (ports, nodes, results) = self.at_capacities(ports, results, scratch)?;
        let recorded = match active_launches {
            Some(launches) => self.draft.recorded_for(launches),
            None => self.census,
        };
        Ok(make_layout(
            &ports,
            &nodes,
            &self.links,
            &results,
            &self.draft.exports,
            &self.draft.stores,
            self.plan_heap,
            self.topology_heap,
            self.draft.timelines.len(),
            recorded,
        ))
    }

    /// What [`Self::capacity_layout`] at the same capacities holds, exactly:
    /// the same storage plan's sizes, without the layout a load seals into
    /// (its offsets, signature and capacities).
    pub fn capacity_storage(
        &self,
        ports: &[u64],
        results: &[Vec<u64>],
        scratch: Vec<Vec<ScratchNeed>>,
        active_launches: Option<&[NodeLaunches]>,
    ) -> Result<NativeGraphStorageBytes, WorkflowError> {
        let (ports, nodes, results) = self.at_capacities(ports, results, scratch)?;
        let storage = plan_storage(&ports, &nodes, &self.links, &results, &self.draft.exports, &self.draft.stores);
        let recorded = match active_launches {
            Some(launches) => self.draft.recorded_for(launches),
            None => self.census,
        };
        Ok(NativeGraphStorageBytes {
            workspace: storage.scratch_bytes,
            sync: storage.sync_bytes,
            output: storage.output_bytes,
            upload: storage.upload_bytes,
            recorded,
        })
    }

    /// The host heap of the plan this topology seals to
    /// ([`NativeGraphMetadataDraft::plan_heap`]).
    pub fn plan_heap(&self) -> HostHeap {
        self.plan_heap
    }

    /// The host heap of the shared static topology for this template
    /// ([`NativeGraphMetadataDraft::topology_heap`]).
    pub fn topology_heap(&self) -> HostHeap {
        self.topology_heap
    }

    /// The host heap of one static binding of a plan of this topology
    /// ([`NativeGraphLayout::bound_heap`]).
    pub fn bound_heap(&self) -> HostHeap {
        self.bound_heap
    }

    /// This validated topology with every buffer at its supplied byte
    /// capacity, each that serves an emission no consumer reads charged the
    /// minimum.
    #[allow(clippy::type_complexity)]
    fn at_capacities(
        &self,
        ports: &[u64],
        results: &[Vec<u64>],
        scratch: Vec<Vec<ScratchNeed>>,
    ) -> Result<(Vec<PortSpec>, Vec<PlannedNode>, Vec<Vec<Option<NativeTensorSpec>>>), WorkflowError> {
        let shaped = ports.len() == self.draft.ports.len()
            && results.len() == self.draft.nodes.len()
            && results
                .iter()
                .zip(&self.draft.nodes)
                .all(|(capacities, node)| capacities.len() == node.results.len())
            && scratch.len() == self.draft.nodes.len()
            && scratch
                .iter()
                .zip(&self.draft.nodes)
                .all(|(capacities, node)| capacities.len() == node.planned.scratch.len());
        if !shaped {
            return Err(WorkflowError::NativeGraphLayoutMismatch(LayoutMismatch::Topology));
        }
        let ports = self
            .draft
            .ports
            .iter()
            .zip(ports)
            .map(|(port, &byte_len)| PortSpec {
                byte_len,
                ..port.clone()
            })
            .collect::<Vec<_>>();
        let results = self
            .draft
            .nodes
            .iter()
            .zip(results)
            .map(|(node, capacities)| {
                node.results
                    .iter()
                    .zip(capacities)
                    .map(|(result, &byte_len)| {
                        result.as_ref().map(|result| NativeTensorSpec {
                            byte_len,
                            ..result.clone()
                        })
                    })
                    .collect()
            })
            .collect::<Vec<_>>();
        let mut nodes = self
            .draft
            .nodes
            .iter()
            .zip(scratch)
            .map(|(node, scratch)| PlannedNode {
                args: Arc::clone(&node.planned.args),
                scratch,
                activation: node.planned.activation,
                condition: node.planned.condition,
                share: node.planned.share,
            })
            .collect::<Vec<_>>();
        charge_node_emissions(&mut nodes, &self.links);
        Ok((ports, nodes, results))
    }
}

#[allow(clippy::too_many_arguments)]
fn make_layout(
    ports: &[PortSpec],
    nodes: &[PlannedNode],
    links: &OperandLinks,
    results: &[Vec<Option<NativeTensorSpec>>],
    exports: &[WorkflowResultRef],
    stores: &[Store],
    plan_heap: HostHeap,
    topology_heap: HostHeap,
    timelines: usize,
    recorded: GraphCensus,
) -> NativeGraphLayout {
    NativeGraphLayout {
        identity: NEXT_NATIVE_GRAPH.fetch_add(1, Ordering::Relaxed),
        plan_heap,
        topology_heap,
        timelines,
        recorded,
        storage: plan_storage(ports, nodes, links, results, exports, stores),
        signature: storage_signature(ports, nodes, links, results, exports, stores),
        port_capacity: ports.iter().map(|port| port.byte_len).collect(),
        result_capacity: results
            .iter()
            .map(|row| {
                row.iter()
                    .map(|result| result.as_ref().map(|result| result.byte_len))
                    .collect()
            })
            .collect(),
        scratch_capacity: nodes.iter().map(|node| node.scratch.clone()).collect(),
        topology: Arc::new(std::sync::Mutex::new(None)),
    }
}

/// Check each argument of a node against its parameter's shape: at the
/// recording, or, with `facts`, each view's operations at a graph trace's
/// facts (`NativeGraphMetadataDraft::validate_at`).
fn validate_metadata_arguments<R: AsRef<[Option<NativeTensorSpec>]>>(
    entry: &'static str,
    args: &EncodedWorkflowArgs,
    parameter_shapes: &[Option<(RepresentationId, Vec<u64>)>],
    ports: &[PortSpec],
    results: &[R],
    facts: Option<&[u64]>,
) -> Result<(), CallError> {
    let mismatch = |parameter: usize, expected: String, bound: String| {
        CallError::Workflow(WorkflowError::NativeGraphArgumentMismatch { entry, parameter, expected, bound })
    };
    let shape = |shape: &Option<(RepresentationId, Vec<u64>)>| match shape {
        Some((representation, extents)) => format!("a {representation:?} tensor {extents:?}"),
        None => "a scalar".to_owned(),
    };
    if parameter_shapes.len() != args.arguments().len() {
        return Err(mismatch(
            0,
            format!("{} arguments", parameter_shapes.len()),
            format!("{} arguments", args.arguments().len()),
        ));
    }
    for (ordinal, (argument, expected)) in args.arguments().iter().zip(parameter_shapes).enumerate()
    {
        match (argument, expected) {
            (EncodedWorkflowArgument::Tensor(argument), Some((representation, extents))) => {
                let actual = metadata_argument_shape(entry, argument, ordinal, ports, results, facts)?;
                if actual.0 != *representation || actual.1 != *extents {
                    return Err(mismatch(ordinal, shape(expected), shape(&Some(actual))));
                }
            }
            (EncodedWorkflowArgument::Scalar(_), None) => {}
            (EncodedWorkflowArgument::Tensor(_), None) => {
                return Err(mismatch(ordinal, shape(expected), "a tensor".to_owned()));
            }
            (EncodedWorkflowArgument::Scalar(_) | EncodedWorkflowArgument::ScalarResult(_), Some(_)) => {
                return Err(mismatch(ordinal, shape(expected), "a scalar".to_owned()));
            }
            (EncodedWorkflowArgument::ScalarResult(_), None) => {
                return Err(mismatch(ordinal, "a host scalar".to_owned(), "a node's scalar result".to_owned()));
            }
        }
    }
    Ok(())
}

fn metadata_argument_shape<R: AsRef<[Option<NativeTensorSpec>]>>(
    entry: &'static str,
    argument: &WorkflowTensorArgument,
    ordinal: usize,
    ports: &[PortSpec],
    results: &[R],
    facts: Option<&[u64]>,
) -> Result<(RepresentationId, Vec<u64>), CallError> {
    let (reference, operations) = match argument {
        WorkflowTensorArgument::Result(reference) => (*reference, std::borrow::Cow::Borrowed(&[][..])),
        WorkflowTensorArgument::ResultView { result, operations, expressions } => match (facts, expressions) {
            (Some(facts), Some(expressions)) => (
                *result,
                std::borrow::Cow::Owned(
                    expressions
                        .iter()
                        .map(|expression| expression.at(facts))
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| {
                            CallError::Workflow(WorkflowError::NativeGraphArgumentMismatch {
                                entry,
                                parameter: ordinal,
                                expected: "a view defined at the trace's facts".to_owned(),
                                bound: "a view with an undefined extent there".to_owned(),
                            })
                        })?,
                ),
            ),
            _ => (*result, std::borrow::Cow::Borrowed(operations.as_slice())),
        },
        WorkflowTensorArgument::External(_) => {
            return Err(CallError::Workflow(WorkflowError::NativePortMismatch {
                port: usize::MAX,
            }));
        }
    };
    let (representation, mut geometry) = if reference.node == INPUT_NODE {
        let port = &ports[reference.result as usize];
        (
            port.representation,
            layout::ViewGeometry {
                extents: port.extents.clone(),
                strides: port.strides.clone(),
                byte_offset: 0,
                byte_len: port.byte_len,
            },
        )
    } else {
        let result = result_spec(results, reference)
            .ok_or(CallError::Workflow(WorkflowError::MissingProducerResult))?;
        (
            result.representation,
            layout::ViewGeometry {
                extents: result.extents.clone(),
                strides: result.strides.clone(),
                byte_offset: 0,
                byte_len: result.byte_len,
            },
        )
    };
    for operation in operations.iter() {
        geometry = layout::apply_view(representation, geometry, operation)
            .map_err(|error| CallError::Workflow(WorkflowError::TensorView(error)))?;
    }
    Ok((representation, geometry.extents))
}

fn prewrite_port(
    identity: u64,
    ports: &mut [PortSpec],
    port: NativePort,
) -> Result<(), WorkflowError> {
    let ordinal = port.reference.result as usize;
    if port.reference.workflow != identity || port.reference.node != INPUT_NODE {
        return Err(WorkflowError::CrossWorkflowResult);
    }
    let spec = ports
        .get_mut(ordinal)
        .ok_or(WorkflowError::CrossWorkflowResult)?;
    if !spec.local || spec.owned_input {
        return Err(WorkflowError::NativePortMismatch { port: ordinal });
    }
    spec.prewritten = true;
    Ok(())
}

fn validate_node_references(
    identity: u64,
    port_count: usize,
    node: u32,
    args: &EncodedWorkflowArgs,
) -> Result<(), WorkflowError> {
    for argument in args.arguments() {
        let reference = argument_reference(argument);
        if reference.is_some_and(|reference| {
            reference.workflow != identity
                || (reference.node != INPUT_NODE && reference.node >= node)
                || (reference.node == INPUT_NODE && reference.result as usize >= port_count)
        }) {
            return Err(WorkflowError::CrossWorkflowResult);
        }
    }
    Ok(())
}

fn validate_export_reference(
    identity: u64,
    ports: &[PortSpec],
    node_count: usize,
    reference: WorkflowResultRef,
) -> Result<(), WorkflowError> {
    if reference.workflow != identity
        || (reference.node == INPUT_NODE
            && !ports
                .get(reference.result as usize)
                .is_some_and(|port| port.local))
        || (reference.node != INPUT_NODE && reference.node as usize >= node_count)
    {
        return Err(WorkflowError::CrossWorkflowResult);
    }
    Ok(())
}

/// Every port is used: by a node's argument or condition (the port whose
/// word its launches are encoded under), a timeline node's condition, an
/// export, a store or a carry. A carry's ports are its alone: no node,
/// export or store names them.
fn validate_used_ports<'a, F>(
    port_count: usize,
    nodes: impl Iterator<Item = (&'a EncodedWorkflowArgs, Option<u32>)>,
    timeline_condition_ports: impl Iterator<Item = u32>,
    exports: &[WorkflowResultRef],
    stores: &[Store],
    carries: &[Carry<F>],
) -> Result<(), WorkflowError> {
    let mut used = vec![false; port_count];
    for (node, condition) in nodes {
        if let Some(port) = condition {
            used[port as usize] = true;
        }
        for argument in node.arguments() {
            if let Some(reference) = argument_reference(argument) {
                if reference.node == INPUT_NODE {
                    used[reference.result as usize] = true;
                }
            }
        }
    }
    for port in timeline_condition_ports {
        used[port as usize] = true;
    }
    for reference in exports {
        if reference.node == INPUT_NODE {
            used[reference.result as usize] = true;
        }
    }
    for store in stores {
        used[store.port as usize] = true;
    }
    for carry in carries {
        for port in [carry.rows, carry.quantized] {
            if used[port as usize] {
                return Err(WorkflowError::NativePortMismatch { port: port as usize });
            }
            used[port as usize] = true;
        }
    }
    if let Some(port) = used.iter().position(|used| !used) {
        return Err(WorkflowError::NativePortUnbound { port });
    }
    Ok(())
}

pub fn argument_reference(argument: &EncodedWorkflowArgument) -> Option<WorkflowResultRef> {
    match argument {
        EncodedWorkflowArgument::Tensor(WorkflowTensorArgument::Result(reference))
        | EncodedWorkflowArgument::ScalarResult(reference) => Some(*reference),
        EncodedWorkflowArgument::Tensor(WorkflowTensorArgument::ResultView { result, .. }) => {
            Some(*result)
        }
        _ => None,
    }
}

fn result_spec<R: AsRef<[Option<NativeTensorSpec>]>>(
    results: &[R],
    reference: WorkflowResultRef,
) -> Option<&NativeTensorSpec> {
    results
        .get(reference.node as usize)?
        .as_ref()
        .get(reference.result as usize)?
        .as_ref()
}

fn virtual_descriptor(
    spec: &NativeTensorSpec,
    device: DeviceIdentity,
    allocation: u64,
) -> TensorDescriptor {
    TensorDescriptor {
        device,
        representation: spec.representation,
        extents: spec.extents.clone(),
        strides: spec.strides.clone(),
        allocation,
        byte_offset: 0,
        byte_len: spec.byte_len,
    }
}

fn port_descriptor(spec: &PortSpec, device: DeviceIdentity, ordinal: usize) -> TensorDescriptor {
    TensorDescriptor {
        device,
        representation: spec.representation,
        extents: spec.extents.clone(),
        strides: spec.strides.clone(),
        allocation: u64::MAX - ordinal as u64,
        byte_offset: 0,
        byte_len: spec.byte_len,
    }
}

fn describe_arguments(
    args: &EncodedWorkflowArgs,
    ports: &[PortSpec],
    results: &[Vec<Option<NativeTensorSpec>>],
    identity: u64,
    device: DeviceIdentity,
) -> Result<Vec<ArgumentValue>, CallError> {
    args.arguments()
        .iter()
        .map(|argument| match argument {
            EncodedWorkflowArgument::Tensor(WorkflowTensorArgument::External(_)) => {
                Err(CallError::Workflow(WorkflowError::NativePortMismatch {
                    port: usize::MAX,
                }))
            }
            EncodedWorkflowArgument::Tensor(WorkflowTensorArgument::Result(reference)) => {
                describe_reference(*reference, ports, results, identity, device)
                    .map(ArgumentValue::Tensor)
            }
            EncodedWorkflowArgument::Tensor(WorkflowTensorArgument::ResultView {
                result,
                operations,
                ..
            }) => {
                let mut descriptor = describe_reference(*result, ports, results, identity, device)?;
                for operation in operations {
                    descriptor = apply_view_descriptor(descriptor, operation)?;
                }
                Ok(ArgumentValue::Tensor(descriptor))
            }
            EncodedWorkflowArgument::Scalar(value) => Ok(value.value()),
            EncodedWorkflowArgument::ScalarResult(_) => {
                Err(CallError::Workflow(WorkflowError::HostBoundaryRequired))
            }
        })
        .collect()
}

fn apply_view_descriptor(
    descriptor: TensorDescriptor,
    operation: &ViewOperation,
) -> Result<TensorDescriptor, CallError> {
    let view = layout::apply_view(
        descriptor.representation,
        layout::ViewGeometry {
            extents: descriptor.extents,
            strides: descriptor.strides,
            byte_offset: descriptor.byte_offset,
            byte_len: descriptor.byte_len,
        },
        operation,
    )
    .map_err(|error| CallError::Workflow(WorkflowError::TensorView(error)))?;
    Ok(TensorDescriptor {
        extents: view.extents,
        strides: view.strides,
        byte_offset: view.byte_offset,
        byte_len: view.byte_len,
        ..descriptor
    })
}

fn describe_reference(
    reference: WorkflowResultRef,
    ports: &[PortSpec],
    results: &[Vec<Option<NativeTensorSpec>>],
    identity: u64,
    device: DeviceIdentity,
) -> Result<TensorDescriptor, CallError> {
    if reference.workflow != identity {
        return Err(CallError::Workflow(WorkflowError::CrossWorkflowResult));
    }
    if reference.node == INPUT_NODE {
        let ordinal = reference.result as usize;
        let spec = ports
            .get(ordinal)
            .ok_or(CallError::Workflow(WorkflowError::MissingProducerResult))?;
        return Ok(port_descriptor(spec, device, ordinal));
    }
    let spec = result_spec(results, reference)
        .ok_or(CallError::Workflow(WorkflowError::MissingProducerResult))?;
    let allocation = ((reference.node as u64) << 32) | reference.result as u64;
    Ok(virtual_descriptor(spec, device, allocation))
}

/// A node as storage planning sees it.
struct PlannedNode {
    /// Its arguments, which every class a resource template places shares.
    args: Arc<EncodedWorkflowArgs>,
    /// Each of the node's call-private scratch buffers.
    scratch: Vec<ScratchNeed>,
    /// The element its entry binds its activation to
    /// ([`super::OPERAND_ACTIVATION`]), where it has one: a pair's or a
    /// carry's ends bind one.
    activation: Option<RepresentationId>,
    /// Its condition (`NodeCondition`): the external port, the word and what
    /// the node is encoded under.
    condition: Option<Condition>,
    /// Its result that shares an earlier or later node's result storage
    /// (`NativeGraphDraft::share`): its ordinal and that result.
    share: Option<(u32, WorkflowResultRef)>,
}

impl AsRef<PlannedNode> for PlannedNode {
    fn as_ref(&self) -> &PlannedNode {
        self
    }
}

impl AsMut<PlannedNode> for PlannedNode {
    fn as_mut(&mut self) -> &mut PlannedNode {
        self
    }
}

/// Plain descriptor of one graph node for [`resolve_operand_links`].
#[derive(Clone, Copy)]
pub struct OperandNode<'a> {
    pub args: &'a EncodedWorkflowArgs,
    pub scratch: &'a [ScratchNeed],
    pub activation: Option<RepresentationId>,
}

/// Plain descriptor of one graph carry for [`resolve_operand_links`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperandCarrySpec {
    pub rows: u32,
    pub quantized: u32,
    pub activation: RepresentationId,
    pub side: OperandCarrySide,
}

/// One operand pairing (`ScratchOperand`): node `consumer`'s buffer
/// `formed` holds one form of the operand of a tensor node `producer` writes
/// whole, whose buffer `emitted` holds that form of that tensor's operand,
/// under the same norm. The two are one storage, live from the producer to
/// the consumer: the producer's launches write the operand, and the consumer
/// reads it, or forms it over the producer's where the producer's does not
/// stand for its own (`formations_left_out`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperandPair {
    pub consumer: usize,
    pub formed: usize,
    pub producer: usize,
    pub emitted: usize,
}

/// Every operand pairing of `nodes`: each consumer's formed operand whose
/// tensor parameter is bound to a whole result of an earlier node that emits
/// that form of that result's operand, under one norm: none on either, or
/// each bound to the same norm weight and epsilon. An emitted operand pairs
/// with its first consumer alone: another consumer's own layout may differ,
/// so it forms its own.
fn operand_pairs(nodes: &[OperandNode<'_>]) -> Vec<OperandPair> {
    let mut pairs: Vec<OperandPair> = Vec::new();
    for (consumer, node) in nodes.iter().enumerate() {
        for (formed, need) in node.scratch.iter().enumerate() {
            let Some(ScratchOperand::Formed { parameter, rows, norm, .. }) = need.operand else { continue };
            // A view of a result is not its whole tensor, whose operand the
            // producer emits.
            let source = match node.args.arguments().get(parameter as usize) {
                Some(EncodedWorkflowArgument::Tensor(WorkflowTensorArgument::Result(source)))
                    if source.node != INPUT_NODE =>
                {
                    *source
                }
                _ => continue,
            };
            let producer = source.node as usize;
            let emitted = nodes[producer].scratch.iter().position(|need| match need.operand {
                Some(ScratchOperand::Emitted { result, rows: emitted_rows, norm: emitted_norm }) => {
                    result == source.result
                        && emitted_rows == rows
                        && same_norm(node.args, norm, nodes[producer].args, emitted_norm)
                }
                _ => false,
            });
            let Some(emitted) = emitted else { continue };
            if pairs.iter().any(|pair| pair.producer == producer && pair.emitted == emitted) {
                continue;
            }
            pairs.push(OperandPair { consumer, formed, producer, emitted });
        }
    }
    pairs
}

/// Whether a consumer's operand norm (`consumer`, of its arguments
/// `formed`) and a producer's (`producer`, of `emitting`) are one: both
/// absent, or both bound to the same norm weight tensor and the same
/// epsilon.
fn same_norm(
    formed: &EncodedWorkflowArgs,
    consumer: Option<NativeOperandNorm>,
    emitting: &EncodedWorkflowArgs,
    producer: Option<NativeOperandNorm>,
) -> bool {
    let argument = |args: &EncodedWorkflowArgs, ordinal: u32| args.arguments().get(ordinal as usize).cloned();
    match (consumer, producer) {
        (None, None) => true,
        (Some(consumer), Some(producer)) => {
            let weights = match (argument(formed, consumer.weight), argument(emitting, producer.weight)) {
                (Some(EncodedWorkflowArgument::Tensor(a)), Some(EncodedWorkflowArgument::Tensor(b))) => match (a, b) {
                    (WorkflowTensorArgument::External(a), WorkflowTensorArgument::External(b)) => Arc::ptr_eq(&a, &b),
                    (WorkflowTensorArgument::Result(a), WorkflowTensorArgument::Result(b)) => a == b,
                    (
                        WorkflowTensorArgument::ResultView { result: a, operations: x, .. },
                        WorkflowTensorArgument::ResultView { result: b, operations: y, .. },
                    ) => a == b && x == y,
                    _ => false,
                },
                _ => false,
            };
            let epsilons = match (argument(formed, consumer.epsilon), argument(emitting, producer.epsilon)) {
                (Some(EncodedWorkflowArgument::Scalar(a)), Some(EncodedWorkflowArgument::Scalar(b))) => a == b,
                _ => false,
            };
            weights && epsilons
        }
        _ => false,
    }
}

/// Where a graph's operand buffers lie beyond their own node: its in-graph
/// pairs (`operand_pairs`) and its carried buffers. Its topology decides it
/// ([`resolve_operand_links`]), every class of a layout alike.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OperandLinks {
    pub pairs: Vec<OperandPair>,
    pub carried: Vec<CarriedBuffer>,
}

/// Node `node`'s operand buffer `scratch`, which lies on port `port` of
/// carry `carry` (its ordinal among the graph's carries): an emitted
/// buffer of a carry out, which the node writes, or a formed one of a carry
/// in, which it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CarriedBuffer {
    pub node: usize,
    pub scratch: usize,
    pub port: u32,
    pub carry: usize,
}

impl OperandLinks {
    /// Whether node `node`'s buffer `scratch` is a consumer's operand its
    /// producer emits: in the graph or through a carry.
    pub fn linked(&self, node: usize, scratch: usize) -> bool {
        self.pairs.iter().any(|pair| pair.consumer == node && pair.formed == scratch)
            || self.carried.iter().any(|carried| carried.node == node && carried.scratch == scratch)
    }

    /// The carry node `node`'s buffer `scratch` lies on, if any.
    pub fn carried(&self, node: usize, scratch: usize) -> Option<&CarriedBuffer> {
        self.carried.iter().find(|carried| carried.node == node && carried.scratch == scratch)
    }

    /// The buffers node `node` emits an operand into for a consumer: its
    /// paired and carried out ones.
    pub fn emitted(&self, node: usize) -> impl Iterator<Item = usize> + '_ {
        let paired = self.pairs.iter().filter(move |pair| pair.producer == node).map(|pair| pair.emitted);
        let carried = self.carried.iter().filter(move |carried| carried.node == node).map(|carried| carried.scratch);
        paired.chain(carried)
    }

    /// Charge `MINIMUM_SCRATCH_BYTES` to every emission scratch buffer of
    /// `node` whose result is not emitted for any consumer in `self`.
    pub fn charge_node_emissions(&self, node: usize, scratch: &mut [ScratchNeed]) {
        let emitted = self
            .emitted(node)
            .filter_map(|ordinal| match scratch[ordinal].operand {
                Some(ScratchOperand::Emitted { result, .. }) => Some(result),
                _ => None,
            })
            .collect::<Vec<_>>();
        charge_emissions(scratch, |result| emitted.contains(&result));
    }
}

/// Resolve the operand links of plain node descriptors `nodes` and carry
/// descriptors `carries`: its in-graph pairs, and each carry's buffers.
///
/// - A carry out's producer emits both forms of its result's operand under
///   a norm, neither paired in the graph (`OperandEmitter` otherwise).
/// - A carry in's readers are the consumers whose formed operand is of the
///   carried port's whole tensor, under the carried norm port's tensor and
///   epsilon: each forms the rows once and the Q8 blocks at most once
///   (`OperandForms` otherwise); at least one reads it
///   (`UnreadOperandCarry` otherwise).
/// - Every pair's ends bind one activation element, and every carry's ends
///   the carry's (`OperandElement` otherwise).
pub fn resolve_operand_links(
    nodes: &[OperandNode<'_>],
    carries: &[OperandCarrySpec],
) -> Result<OperandLinks, WorkflowError> {
    let pairs = operand_pairs(nodes);
    if let Some(pair) = pairs.iter().find(|pair| nodes[pair.producer].activation != nodes[pair.consumer].activation) {
        return Err(WorkflowError::OperandElement { node: pair.consumer });
    }
    let mut carried = Vec::new();
    for (index, carry) in carries.iter().enumerate() {
        let port = |rows: bool| if rows { carry.rows } else { carry.quantized };
        let buffer = |node: usize, (scratch, rows): (usize, bool)| CarriedBuffer { node, scratch, port: port(rows), carry: index };
        match carry.side {
            OperandCarrySide::Out { result } => {
                let producer = result.node as usize;
                let emitted = |rows: bool| {
                    nodes[producer].scratch.iter().position(|need| {
                        matches!(
                            need.operand,
                            Some(ScratchOperand::Emitted { result: of, rows: form, norm: Some(_) })
                                if of == result.result && form == rows
                        )
                    })
                };
                let (Some(emitted_rows), Some(emitted_blocks)) = (emitted(true), emitted(false)) else {
                    return Err(WorkflowError::OperandEmitter { node: producer });
                };
                if pairs
                    .iter()
                    .any(|pair| pair.producer == producer && [emitted_rows, emitted_blocks].contains(&pair.emitted))
                {
                    return Err(WorkflowError::OperandEmitter { node: producer });
                }
                if nodes[producer].activation != Some(carry.activation) {
                    return Err(WorkflowError::OperandElement { node: producer });
                }
                carried.extend([(emitted_rows, true), (emitted_blocks, false)].map(|form| buffer(producer, form)));
            }
            OperandCarrySide::In { hidden, norm, epsilon } => {
                let mut read = false;
                for (consumer, node) in nodes.iter().enumerate() {
                    let arguments = node.args.arguments();
                    let whole_port = |ordinal: u32, port: u32| {
                        matches!(
                            arguments.get(ordinal as usize),
                            Some(EncodedWorkflowArgument::Tensor(WorkflowTensorArgument::Result(reference)))
                                if reference.node == INPUT_NODE && reference.result == port
                        )
                    };
                    let reading = node
                        .scratch
                        .iter()
                        .enumerate()
                        .filter_map(|(ordinal, need)| match need.operand {
                            Some(ScratchOperand::Formed { parameter, rows, norm: Some(formed), .. })
                                if whole_port(parameter, hidden)
                                    && whole_port(formed.weight, norm)
                                    && matches!(
                                        arguments.get(formed.epsilon as usize),
                                        Some(EncodedWorkflowArgument::Scalar(value))
                                            if *value == EncodedScalar::F32Bits(epsilon)
                                    ) =>
                            {
                                Some((ordinal, rows))
                            }
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    if reading.is_empty() {
                        continue;
                    }
                    let forms = |rows: bool| reading.iter().filter(|&&(_, form)| form == rows).count();
                    if forms(true) != 1 || forms(false) > 1 {
                        return Err(WorkflowError::OperandForms { node: consumer });
                    }
                    if node.activation != Some(carry.activation) {
                        return Err(WorkflowError::OperandElement { node: consumer });
                    }
                    read = true;
                    carried.extend(reading.into_iter().map(|form| buffer(consumer, form)));
                }
                if !read {
                    return Err(WorkflowError::UnreadOperandCarry { port: carry.rows as usize });
                }
            }
        }
    }
    Ok(OperandLinks { pairs, carried })
}

/// The operand links of `nodes` and `carries`: delegates to
/// [`resolve_operand_links`], ignoring any carry forms `F`.
fn operand_links<F, N: AsRef<PlannedNode>>(nodes: &[N], carries: &[Carry<F>]) -> Result<OperandLinks, WorkflowError> {
    let node_specs = nodes
        .iter()
        .map(|node| {
            let node = node.as_ref();
            OperandNode {
                args: &node.args,
                scratch: &node.scratch,
                activation: node.activation,
            }
        })
        .collect::<Vec<_>>();
    let carry_specs = carries
        .iter()
        .map(|carry| OperandCarrySpec {
            rows: carry.rows,
            quantized: carry.quantized,
            activation: carry.activation,
            side: carry.side,
        })
        .collect::<Vec<_>>();
    resolve_operand_links(&node_specs, &carry_specs)
}

/// Charge each node of `nodes` the minimum for every buffer serving the
/// emission of a result it emits no operand of for a consumer (`links`):
/// unpaired and uncarried producers reserve what a call alone does
/// (`charge_emissions`). Every class of a topology is charged alike, so a
/// layout's capacities bound its classes'.
fn charge_node_emissions<N: AsMut<PlannedNode>>(nodes: &mut [N], links: &OperandLinks) {
    for (node, planned) in nodes.iter_mut().enumerate() {
        links.charge_node_emissions(node, &mut planned.as_mut().scratch);
    }
}

/// The formation launches node `node` leaves out at its call (`forms`):
/// each launch of whose formed operand buffers (`scratch`) some are formed
/// at it, and every one formed is linked to an emitting producer, in the
/// graph or through a carry (`links`), whose operand stands for it
/// (`FormedAt::pairs`). A launch forming nothing linked (a staging
/// buffer's alone) stays.
fn formations_left_out(
    node: usize,
    scratch: &[ScratchNeed],
    forms: &[Option<FormedAt>],
    links: &OperandLinks,
) -> Vec<usize> {
    let formation = |ordinal: usize| match scratch[ordinal].operand {
        Some(ScratchOperand::Formed { formation, .. }) => Some(formation as usize),
        _ => None,
    };
    let mut launches = (0..scratch.len()).filter_map(formation).collect::<Vec<_>>();
    launches.sort_unstable();
    launches.dedup();
    launches.retain(|&launch| {
        let mut formed = (0..scratch.len())
            .filter(|&ordinal| formation(ordinal) == Some(launch))
            .filter_map(|ordinal| forms[ordinal].filter(|at| at.formed).map(|at| (ordinal, at)))
            .peekable();
        formed.peek().is_some() && formed.all(|(ordinal, at)| at.pairs && links.linked(node, ordinal))
    });
    launches
}

/// The port of graph `identity`'s `ports` a condition of node `node` names,
/// one of whose i32 words it reads: refused unless the host writes it (an
/// external or owned input port, not a local).
fn condition_port(identity: u64, ports: &[PortSpec], node: usize, condition: NodeCondition) -> Result<u32, WorkflowError> {
    let reference = condition.port.reference;
    let port = (reference.workflow == identity && reference.node == INPUT_NODE)
        .then(|| ports.get(reference.result as usize))
        .flatten()
        .filter(|port| !port.local)
        .ok_or(WorkflowError::ConditionWord { node })?;
    if port.representation != seismic_lang::registry::dense(seismic_lang::types::DType::I32) || condition.index >= port.byte_len / 4 {
        return Err(WorkflowError::ConditionWord { node });
    }
    Ok(reference.result)
}

/// A node condition as a plan holds it: the external port, the word, and
/// what the node is encoded under.
type Condition = (u32, u64, seismic_lang::checked::Encoded);

/// Whether nodes of conditions `a` and `b` are never encoded in one run:
/// both name one word, under opposite encodings (one while it is set, the
/// other while it is clear). The proof that two results may share storage.
fn exclusive(a: Option<Condition>, b: Option<Condition>) -> bool {
    match (a, b) {
        (Some((port, index, encoded)), Some((other_port, other_index, other_encoded))) => {
            port == other_port && index == other_index && encoded != other_encoded
        }
        _ => false,
    }
}

/// Validate each node's shared result (`NativeGraphDraft::share`): it is a
/// result of the node, of exactly the description of the result it shares,
/// a result of another node whose condition is exclusive of its own; nothing
/// reads, exports or stores it (its readers read the result it shares), the
/// node does not read the result it shares (the two take the same bytes), and
/// the result it shares is neither stored nor itself shared.
fn validate_shares<N: AsRef<PlannedNode>, R: AsRef<[Option<NativeTensorSpec>]>>(
    nodes: &[N],
    results: &[R],
    exports: &[WorkflowResultRef],
    stores: &[Store],
) -> Result<(), WorkflowError> {
    for (node, planned) in nodes.iter().enumerate() {
        let planned = planned.as_ref();
        let Some((ordinal, primary)) = planned.share else { continue };
        let other = WorkflowResultRef { workflow: primary.workflow, node: node as u32, result: ordinal };
        let spec = |reference: WorkflowResultRef| {
            (reference.node != INPUT_NODE)
                .then(|| result_spec(results, reference))
                .flatten()
        };
        let (Some(own), Some(shared)) = (spec(other), spec(primary)) else {
            return Err(WorkflowError::SharedResult { node });
        };
        let same = own.representation == shared.representation
            && own.extents == shared.extents
            && own.strides == shared.strides
            && own.byte_len == shared.byte_len;
        let primary_node = nodes[primary.node as usize].as_ref();
        let read = nodes.iter().any(|node| {
            node.as_ref()
                .args
                .arguments()
                .iter()
                .any(|argument| argument_reference(argument) == Some(other))
        }) || planned.args.arguments().iter().any(|argument| argument_reference(argument) == Some(primary));
        let held = exports.contains(&other)
            || stores.iter().any(|store| store.result == other || store.result == primary)
            || primary_node.share.is_some_and(|(shared, _)| shared == primary.result);
        if primary.node as usize == node || !same || read || held || !exclusive(planned.condition, primary_node.condition) {
            return Err(WorkflowError::SharedResult { node });
        }
    }
    Ok(())
}

/// Where a node's buffer lives. Only an external port's tensor is bound
/// per run; every other buffer is placed at seal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Region {
    /// The tensor bound to this external port (a port ordinal is a `u32`
    /// result reference); the site offset is added to the tensor's own byte
    /// offset.
    External(u32),
    /// The slot's workspace arena: results, graph locals and node scratch.
    Workspace,
    /// The slot's own sync region: node `sync` scratch, zero whenever a
    /// launch starts.
    Sync,
    /// The run's upload region: host-written inputs.
    Upload,
    /// The run's output arena: exports.
    Outputs,
}

#[derive(Clone, Copy, Debug)]
struct Site {
    region: Region,
    offset: u64,
    /// The bytes the node reaches from `offset`.
    bytes: u64,
    /// How it binds records, if it is a record port's.
    records: SiteRecords,
    /// The site after it in its node's external chain
    /// ([`ExternalPairs::first`]), where it is in one.
    next_external: Option<u32>,
}

impl Site {
    /// The bytes of its region it reaches.
    fn range(&self) -> std::ops::Range<u64> {
        self.offset..self.offset + self.bytes
    }
}

/// The records a site binds (whole records, checked at seal), through a
/// table of their addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SiteRecords {
    /// It binds its view: no record port's.
    None,
    /// An external record port's records from the record at the site's
    /// offset, through the port's table. A site of no records is still one:
    /// it binds its port's table, as the port's storage may be no buffer any
    /// binding reaches (a reservation's chunks).
    Port(u64),
    /// In the workspace, records the slot's workspace record table
    /// (`NativeGraphPlan::workspace_record_table`) addresses from byte
    /// `table`. A workspace record site of no records is none: the
    /// workspace is ordinary storage, which its view binds.
    Workspace { records: NonZeroU64, table: u64 },
}

/// How a graph's nodes use one external port.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PortUse {
    /// A launch reads its grid from it, so it binds no slab view.
    grid: bool,
    /// A node binds it to a slab port (`&slab`), so it binds a slab view
    /// or no elements.
    slab: bool,
    /// A node binds it as plain elements (neither `&slab` nor `records`,
    /// and not a host port), so it binds no non-empty slab view.
    plain: bool,
    /// A node binds it other than as a record port (a host port, never
    /// bound, does not), so it binds no chunked storage.
    direct: bool,
    /// A node binds it as a record port: a run forms its tensor's records.
    records: bool,
    /// A launch condition reads a word of it, which the host reads as a
    /// run is queued: it binds host-addressed storage.
    condition: bool,
}

/// A launch condition as a graph seals it: one its node's kernel declares
/// (`NativeLaunch::conditions`) or the node's own (`NodeCondition`), the
/// i32 word at byte `offset` of a tensor the host writes, the launch
/// encoded while it holds `encoded`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LaunchCondition {
    word: HostWord,
    offset: u64,
    encoded: seismic_lang::checked::Encoded,
}

/// An explicit host-word condition on a sealed timeline node
/// (`NativeGraphDraft::publish_under`), sorted by `timeline`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TimelineCondition {
    timeline: u32,
    word: HostWord,
    offset: u64,
    encoded: seismic_lang::checked::Encoded,
}

impl TimelineCondition {
    fn launch(self) -> LaunchCondition {
        LaunchCondition {
            word: self.word,
            offset: self.offset,
            encoded: self.encoded,
        }
    }
}

/// The host-written storage a launch condition reads its word of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostWord {
    /// The tensor bound to this external port, from its view's first byte.
    Port(u32),
    /// The run's upload region, host-mapped on every backend.
    Upload,
}

/// One node in executable form, fixed at seal.
struct SealedNode {
    kernel: Arc<NativePrepared>,
    /// Buffers in ABI order.
    sites: Vec<Site>,
    /// The bound buffers' representations, in argument order.
    representations: Vec<&'static str>,
    words: Vec<u64>,
    /// Per launch ordinal, fixed at seal; `None` for an inactive launch.
    launches: CallLaunches,
    /// Per launch ordinal, the launch conditions it is encoded under, a
    /// conjunction.
    conditions: Vec<Vec<LaunchCondition>>,
    /// Where it is in [`Executable::exclusive`]'s chain: its external
    /// pairs that bindings are checked for.
    exclusive: Option<ExternalPairs>,
}

/// A node's exclusive pairs ([`exclusive_pairs`]) of buffers both in external
/// ports' tensors, whose bytes only bindings fix, as
/// [`NativeGraphPlan::check_disjoint`] walks them: its external sites in a
/// chain through [`Site::next_external`], those it writes first, so each
/// one it writes pairs with every site after it, and nothing else does.
/// Held inline in the node and its sites, so a plan's host heap is what its
/// topology fixes ([`NativeGraphMetadataDraft::plan_heap`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExternalPairs {
    /// The next node of the chain.
    next: Option<u32>,
    /// Its first external site.
    first: u32,
}

impl SealedNode {
    /// The refusal of its buffers `first` and `second` (ABI order), an
    /// exclusive pair ([`exclusive_pairs`]), bound to bytes in common.
    fn aliasing(&self, first: usize, second: usize) -> CallError {
        CallError::Invocation(InvocationError::IllegalAliasing {
            first: self.buffer_name(first),
            second: self.buffer_name(second),
        })
    }

    /// The name of its buffer `buffer` (ABI order): a tensor parameter's
    /// own ([`super::abi::tensor_buffer_name`]), a tensor result's ordinal
    /// among the entry's results, a scratch buffer's own.
    fn buffer_name(&self, buffer: usize) -> String {
        let (schema, implementation) = (self.kernel.schema(), self.kernel.implementation());
        let parameters = schema
            .parameters()
            .iter()
            .filter(|parameter| matches!(parameter.kind, ParameterKind::Tensor { .. }))
            .count();
        let scratch = self.sites.len() - implementation.scratch.len();
        if buffer < parameters {
            return super::abi::tensor_buffer_name(schema, buffer).to_owned();
        }
        if buffer >= scratch {
            return format!("scratch {}", implementation.scratch[buffer - scratch].name);
        }
        let (ordinal, _) = schema
            .results()
            .iter()
            .enumerate()
            .filter(|(_, result)| matches!(result.kind, ResultKind::Tensor { .. }))
            .nth(buffer - parameters)
            .expect("a result buffer is a tensor result's");
        format!("result {ordinal}")
    }
}

/// The external port of `node`'s site `buffer`, a link of its exclusive
/// chain ([`ExternalPairs`]), and the site.
fn external_site(node: &SealedNode, buffer: u32) -> (usize, &Site) {
    let site = &node.sites[buffer as usize];
    let Region::External(port) = site.region else {
        unreachable!("an external chain links external sites");
    };
    (port as usize, site)
}

/// The sealed nodes and what a run must check of its external bindings.
struct Executable {
    nodes: Vec<SealedNode>,
    /// Per port: whether any node writes the external tensor bound to it.
    external_writes: Vec<bool>,
    /// Per port: how the nodes bind it.
    port_uses: Vec<PortUse>,
    /// Whether any node writes a host-written input.
    upload_written: bool,
    /// The last node two of whose exclusive buffers lie in external ports'
    /// tensors, the first of the chain through [`ExternalPairs::next`] that
    /// bindings are checked along
    /// ([`NativeGraphPlan::check_disjoint`]): the nodes a run's bindings can
    /// alias, and only those.
    exclusive: Option<u32>,
    /// Timeline nodes in order, each with the kernel node it precedes
    /// (`nodes.len()` after the last).
    timelines: Vec<(usize, TimelineNode)>,
    /// Explicit host-word conditions attached to timeline nodes, sorted by
    /// timeline ordinal.
    timeline_conditions: Vec<TimelineCondition>,
    /// Span marks in order, each the kernel node it precedes.
    marks: Vec<usize>,
    /// Entries of the workspace record table: the records of every record
    /// site in the workspace, in node and site order.
    workspace_records: u64,
}

impl Executable {
    #[allow(clippy::too_many_arguments)]
    fn seal_node(
        &mut self,
        kernel: Arc<NativePrepared>,
        arguments: &[ArgumentValue],
        shape: super::CallShape,
        planned: &PlannedNode,
        storage: &StoragePlan,
        store_offsets: &[(WorkflowResultRef, u64)],
        ports: &[PortSpec],
        node: usize,
    ) -> Result<(), WorkflowError> {
        let store_offset = |producer: usize, ordinal: usize| -> u64 {
            store_offsets
                .iter()
                .find(|&&(r, _)| r.node as usize == producer && r.result as usize == ordinal)
                .map_or(0, |&(_, offset)| offset)
        };
        let args = &planned.args;
        let schema = kernel.schema();
        let buffers = sealed_buffers(schema, kernel.implementation());
        let record_ports = kernel.records(&shape.launches);
        let mut sites = Vec::with_capacity(buffers);
        let mut representations = Vec::with_capacity(buffers);
        for (ordinal, ((parameter, argument), value)) in schema
            .parameters()
            .iter()
            .zip(args.arguments())
            .zip(arguments)
            .enumerate()
        {
            let ParameterKind::Tensor { access, .. } = &parameter.kind else {
                continue;
            };
            let ArgumentValue::Tensor(descriptor) = value else {
                unreachable!("a validated tensor parameter carries a tensor descriptor");
            };
            let reference = argument_reference(argument)
                .expect("a sealed graph tensor argument names a port or a result");
            let (region, base) = if reference.node == INPUT_NODE {
                let port = reference.result as usize;
                match storage.port_placements[port] {
                    Some(placement) => placement.site(),
                    None => (Region::External(reference.result), 0),
                }
            } else {
                let (region, base) =
                    storage.placements[reference.node as usize][reference.result as usize].site();
                (
                    region,
                    base + store_offset(reference.node as usize, reference.result as usize),
                )
            };
            let write = access.writer().is_some();
            match region {
                Region::External(port) => {
                    self.external_writes[port as usize] |= write;
                    self.port_uses[port as usize].grid |= kernel.reads_grid(ordinal);
                    self.port_uses[port as usize].slab |= kernel.addresses_slab(ordinal);
                    // A slab port binds its port's address table from its
                    // first entry (`QueuedRun::dispatch`), so it takes the
                    // port's view from its first byte: a view of it from
                    // another byte has no table the binding could address.
                    // So a slab view with elements is bound only where a
                    // site's offset is both its table's and its view's (the
                    // hazards' and `NativeGraphPlan::check_disjoint`'s); an
                    // empty one reaches nothing from any byte.
                    if kernel.addresses_slab(ordinal) && descriptor.byte_offset != 0 && descriptor.byte_len > 0 {
                        return Err(WorkflowError::PlainSlabBinding {
                            parameter: parameter.name.clone(),
                        });
                    }
                }
                // Graph storage is never a slab view: a slab port takes it
                // only where it holds no elements.
                Region::Upload | Region::Workspace | Region::Sync | Region::Outputs
                    if kernel.addresses_slab(ordinal) && descriptor.byte_len > 0 =>
                {
                    return Err(WorkflowError::PlainSlabBinding {
                        parameter: parameter.name.clone(),
                    });
                }
                Region::Upload => self.upload_written |= write,
                Region::Workspace | Region::Sync | Region::Outputs => {}
            }
            let mut site = Site {
                region,
                offset: base + descriptor.byte_offset,
                bytes: descriptor.byte_len,
                records: SiteRecords::None,
                next_external: None,
            };
            let (extents, strides) = (&descriptor.extents, &descriptor.strides);
            let (record, bound) = (record_ports[sites.len()], kernel.bound[sites.len()]);
            let slab = kernel.addresses_slab(ordinal);
            if !self.use_site(&mut site, record, slab, bound, descriptor.representation, extents, strides, ports) {
                return Err(WorkflowError::RecordPortBinding {
                    parameter: parameter.name.clone(),
                });
            }
            sites.push(site);
            representations
                .push(seismic_lang::registry::representation_info(descriptor.representation).name);
        }
        for (ordinal, result) in shape.results.iter().enumerate() {
            let Some(spec) = result else { continue };
            let (region, base) = storage.placements[node][ordinal].site();
            let offset = base + store_offset(node, ordinal);
            if let Region::External(port) = region {
                self.external_writes[port as usize] = true;
            }
            let mut site = Site {
                region,
                offset,
                bytes: spec.byte_len,
                records: SiteRecords::None,
                next_external: None,
            };
            let record = record_ports[sites.len()];
            if !self.use_site(&mut site, record, false, true, spec.representation, &spec.extents, &spec.strides, ports) {
                return Err(WorkflowError::RecordPortBinding {
                    parameter: format!("result {ordinal}"),
                });
            }
            sites.push(site);
            representations
                .push(seismic_lang::registry::representation_info(spec.representation).name);
        }
        // Scratch at the graph's charges (`charge_node_emissions`): in the
        // workspace, or a carried operand buffer in its port's tensor, which
        // covers it, written by the producer and read by the consumer.
        for (placement, need) in storage.node_scratch[node].iter().zip(&planned.scratch) {
            let (region, offset) = placement.site();
            if let Region::External(port) = region {
                if need.bytes > ports[port as usize].byte_len {
                    return Err(WorkflowError::NativePortMismatch { port: port as usize });
                }
                // Its bytes are elements, so the port binds no slab view
                // with elements (whose binding is its address table).
                self.port_uses[port as usize].direct = true;
                self.port_uses[port as usize].plain = true;
                if let Some(ScratchOperand::Emitted { .. }) = need.operand {
                    self.external_writes[port as usize] = true;
                }
            }
            sites.push(Site {
                region,
                offset,
                bytes: need.bytes,
                records: SiteRecords::None,
                next_external: None,
            });
            representations.push("bytes");
        }
        // The kernel's arguments: its bound buffers', all but its host
        // ports, in an allocation of their count (as `SealedNodeShape`
        // plans them).
        let mut bound = Vec::with_capacity(kernel.bound_buffers());
        kernel.bind(representations, &mut bound);
        // Each launch's conditions: its kernel's, of the words its sites
        // bind, and the node's own on every launch, each a word the host
        // writes (an external port's tensor, or the run's upload region).
        let host_word = |(region, offset): (Region, u64)| match region {
            Region::External(port) => Some((HostWord::Port(port), offset)),
            Region::Upload => Some((HostWord::Upload, offset)),
            Region::Workspace | Region::Sync | Region::Outputs => None,
        };
        let own = planned
            .condition
            .map(|(port, index, encoded)| {
                let site = storage.port_placements[port as usize].map_or((Region::External(port), 0), Placement::site);
                let (word, offset) = host_word(site).ok_or(WorkflowError::ConditionWord { node })?;
                Ok(LaunchCondition { word, offset: offset + 4 * index, encoded })
            })
            .transpose()?;
        let conditions = (0..shape.launches.geometry.len())
            .map(|ordinal| {
                kernel
                    .conditions(ordinal)
                    .iter()
                    .map(|&(buffer, index, encoded)| {
                        let site = &sites[buffer];
                        let (word, offset) = matches!(site.records, SiteRecords::None)
                            .then(|| host_word((site.region, site.offset)))
                            .flatten()
                            .ok_or(WorkflowError::ConditionWord { node })?;
                        Ok(LaunchCondition { word, offset: offset + 4 * index, encoded })
                    })
                    .chain(own.map(Ok))
                    .collect::<Result<Vec<_>, WorkflowError>>()
            })
            .collect::<Result<Vec<_>, WorkflowError>>()?;
        for condition in conditions.iter().flatten() {
            if let HostWord::Port(port) = condition.word {
                self.port_uses[port as usize].condition = true;
            }
        }
        self.nodes.push(SealedNode {
            kernel,
            sites,
            representations: bound,
            words: shape.words,
            launches: shape.launches,
            conditions,
            exclusive: None,
        });
        Ok(())
    }

    /// Hold node `node`'s buffers to the no-alias rule
    /// ([`exclusive_pairs`]). Two of an exclusive pair in graph storage
    /// meet only where they bind one value (its `planned` arguments name
    /// it twice), which is refused; the planner places distinct values a
    /// node binds apart. Pairs both in external ports' tensors, whose bytes
    /// only bindings fix, are chained ([`ExternalPairs`]) for
    /// [`NativeGraphPlan::check_disjoint`], unless each is two ranges of
    /// one port that cannot meet: a port's view reaches its bytes one to
    /// one, a slab view's slots distinct slabs. (Two of one port's that do
    /// meet are refused once every node is sealed where the port binds a
    /// plain view, [`Self::refuse_plain_overlaps`].) A buffer in graph
    /// storage never meets an external tensor: a run's attach refuses a
    /// port bound to its own storage.
    fn exclude(&mut self, node: usize, planned: &PlannedNode) -> Result<(), CallError> {
        let sealed = &self.nodes[node];
        // The value each tensor parameter's buffer binds; a result's or a
        // scratch buffer's is its own.
        let values: Vec<Option<WorkflowResultRef>> = sealed
            .kernel
            .schema()
            .parameters()
            .iter()
            .zip(planned.args.arguments())
            .filter(|(parameter, _)| matches!(parameter.kind, ParameterKind::Tensor { .. }))
            .map(|(_, argument)| argument_reference(argument))
            .collect();
        let value = |buffer: usize| values.get(buffer).copied().flatten();
        let writes = |buffer: usize| sealed.kernel.writes(buffer);
        let mut chained = false;
        for (first, second) in exclusive_pairs(sealed.sites.len(), writes) {
            let (first_site, second_site) = (&sealed.sites[first], &sealed.sites[second]);
            let meets = meet(&first_site.range(), &second_site.range());
            match (first_site.region, second_site.region) {
                (Region::External(port), Region::External(other)) => chained |= port != other || meets,
                (Region::External(_), _) | (_, Region::External(_)) => {}
                (region, other) if region == other && meets => {
                    if value(first).is_some() && value(first) == value(second) {
                        return Err(sealed.aliasing(first, second));
                    }
                    panic!(
                        "graph storage planned buffers {first} and {second} of node {node}, distinct values, in common bytes"
                    );
                }
                _ => {}
            }
        }
        if !chained {
            return Ok(());
        }
        let external = |buffer: &usize| matches!(sealed.sites[*buffer].region, Region::External(_));
        let (written, read): (Vec<usize>, Vec<usize>) =
            (0..sealed.sites.len()).filter(external).partition(|&buffer| writes(buffer));
        let chain: Vec<u32> = written
            .into_iter()
            .chain(read)
            .map(|buffer| u32::try_from(buffer).expect("native node buffer ordinal exhausted"))
            .collect();
        let sealed = &mut self.nodes[node];
        for link in chain.windows(2) {
            sealed.sites[link[0] as usize].next_external = Some(link[1]);
        }
        let ordinal = u32::try_from(node).expect("native graph node ordinal exhausted");
        sealed.exclusive = Some(ExternalPairs { next: self.exclusive.replace(ordinal), first: chain[0] });
        Ok(())
    }

    /// The pairs of the exclusive chain ([`ExternalPairs`]): each node of
    /// it with each external site it writes, which lead its chain, and
    /// every site after that one, as buffers (ABI order), the written first.
    fn external_pairs(&self) -> impl Iterator<Item = (&SealedNode, u32, u32)> + '_ {
        let pairs = |node: &SealedNode| node.exclusive.expect("a node of the exclusive chain holds its external pairs");
        std::iter::successors(self.exclusive, move |&ordinal| pairs(&self.nodes[ordinal as usize]).next).flat_map(
            move |ordinal| {
                let node = &self.nodes[ordinal as usize];
                let after = move |buffer: u32| {
                    std::iter::successors(node.sites[buffer as usize].next_external, move |&next| {
                        node.sites[next as usize].next_external
                    })
                };
                let first = pairs(node).first;
                std::iter::once(first)
                    .chain(after(first))
                    .take_while(move |&buffer| node.kernel.writes(buffer as usize))
                    .flat_map(move |written| after(written).map(move |second| (node, written, second)))
            },
        )
    }

    /// Refuse, once every node is sealed, two ranges of one port in a
    /// node's exclusive pair ([`Self::external_pairs`]) that meet where the
    /// port binds a plain view (`PortUse::plain`), which reaches its bytes
    /// one to one: they meet under every binding. Only two of a port that
    /// may bind a slab view, whose free slots reach nothing, stay a
    /// question for each run's bindings
    /// ([`NativeGraphPlan::check_disjoint`]).
    fn refuse_plain_overlaps(&self) -> Result<(), CallError> {
        for (node, first, second) in self.external_pairs() {
            let ((port, first_site), (other, second_site)) = (external_site(node, first), external_site(node, second));
            if port == other && self.port_uses[port].plain && meet(&first_site.range(), &second_site.range()) {
                return Err(node.aliasing(first.min(second) as usize, first.max(second) as usize));
            }
        }
        Ok(())
    }

    /// Record how `site`, a view of `extents` and `strides`, uses its
    /// storage, and whether it may bind there. A record port's site
    /// (`record`) binds only whole records of a canonical view (of its
    /// records' bytes): of an external port's tensor from a record boundary,
    /// through the table formed as it is bound
    /// ([`TensorInner::forming_records`]), or in the workspace, through the
    /// table each slot forms with its workspace
    /// ([`NativeGraphPlan::workspace_record_table`]). One in a run's upload
    /// region or output arena is refused: its table would be formed per run.
    #[allow(clippy::too_many_arguments)]
    fn use_site(
        &mut self,
        site: &mut Site,
        record: bool,
        slab: bool,
        bound: bool,
        representation: RepresentationId,
        extents: &[u64],
        strides: &[u64],
        ports: &[PortSpec],
    ) -> bool {
        let canonical = || {
            crate::layout::canonical(representation, extents).is_ok_and(|layout| layout.strides == strides)
        };
        use seismic_lang::registry::record_bytes;
        let records = extents.first().copied().unwrap_or(0);
        match (site.region, record) {
            (Region::External(port), true) => {
                let spec = &ports[port as usize];
                let whole = match (
                    record_bytes(spec.representation, &spec.extents),
                    record_bytes(representation, extents),
                ) {
                    (Some(port), Some(record)) => {
                        canonical() && port == record && site.offset % record.get() == 0
                    }
                    _ => false,
                };
                self.port_uses[port as usize].records |= whole;
                site.records = SiteRecords::Port(records);
                whole
            }
            (Region::Workspace, true) => {
                let whole = record_bytes(representation, extents).is_some() && canonical();
                if let Some(records) = NonZeroU64::new(records) {
                    site.records = SiteRecords::Workspace {
                        records,
                        table: seismic_lang::registry::record_table_entry(self.workspace_records),
                    };
                    self.workspace_records += records.get();
                }
                whole
            }
            // A host port is ordered by, never bound: it binds any storage.
            (Region::External(port), false) => {
                self.port_uses[port as usize].direct |= bound;
                self.port_uses[port as usize].plain |= bound && !slab;
                true
            }
            (_, record) => !record,
        }
    }
}

/// Where a graph buffer is placed in storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoragePlacement {
    Scratch(u64),
    /// Arrival counters in the slot's sync region.
    Sync(u64),
    Export(u64),
    /// A host-written input in the per-submission upload region.
    Upload(u64),
    /// A stored result or a carried operand buffer: the tensor bound to
    /// this external port.
    Port(u32),
    Scalar,
}

type Placement = StoragePlacement;

impl StoragePlacement {
    fn site(self) -> (Region, u64) {
        match self {
            Self::Scratch(offset) => (Region::Workspace, offset),
            Self::Sync(offset) => (Region::Sync, offset),
            Self::Export(offset) => (Region::Outputs, offset),
            Self::Upload(offset) => (Region::Upload, offset),
            Self::Port(port) => (Region::External(port), 0),
            Self::Scalar => unreachable!("a scalar result is never a graph buffer"),
        }
    }
}

/// Plain descriptor of one graph port for [`plan_storage_sizes`] and
/// [`plan_storage_with_links`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoragePort {
    pub byte_len: u64,
    pub local: bool,
    pub owned_input: bool,
    pub prewritten: bool,
}

/// Plain descriptor of one graph node for [`plan_storage_sizes`] and
/// [`plan_storage_with_links`].
#[derive(Clone, Copy)]
pub struct StorageNode<'a> {
    pub args: &'a EncodedWorkflowArgs,
    pub results: &'a [Option<u64>],
    pub scratch: &'a [ScratchNeed],
    pub activation: Option<RepresentationId>,
    pub share: Option<(u32, WorkflowResultRef)>,
}

/// Region byte sizes for one slice of a [`CompiledStoragePlan`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StorageSizes {
    pub workspace: u64,
    pub workspace_floor: u64,
    pub sync: u64,
    pub output: u64,
    pub upload: u64,
}

/// Placed graph storage returned by [`plan_storage_sizes`] and
/// [`plan_storage_with_links`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedStorage {
    pub port_placements: Vec<Option<StoragePlacement>>,
    pub placements: Vec<Vec<StoragePlacement>>,
    pub node_scratch: Vec<Vec<StoragePlacement>>,
    pub workspace: u64,
    pub workspace_floor: u64,
    pub sync: u64,
    pub output: u64,
    pub upload: u64,
}

#[derive(Clone)]
struct StoragePlan {
    port_placements: Vec<Option<Placement>>,
    placements: Vec<Vec<Placement>>,
    /// Per node, each scratch buffer's: in the workspace, or a carried
    /// operand buffer's port.
    node_scratch: Vec<Vec<Placement>>,
    scratch_bytes: u64,
    /// The most workspace bytes live at one step: no placement fits in less.
    scratch_floor_bytes: u64,
    /// The sync region's bytes: every node's `sync` scratch, each disjoint
    /// from every other's.
    sync_bytes: u64,
    output_bytes: u64,
    upload_bytes: u64,
}

/// How a workspace or output interval obtains its byte length from a slice's
/// port, result, and scratch byte sizes.
#[derive(Clone, Copy, Debug)]
enum BufferSource {
    Port(usize),
    Result(usize, usize),
    Scratch(usize, usize),
    PairedScratch {
        producer: usize,
        emitted: usize,
        consumer: usize,
        formed: usize,
    },
}

impl BufferSource {
    fn bytes(
        self,
        port_byte: impl Fn(usize) -> u64,
        result_byte: impl Fn(usize, usize) -> Option<u64>,
        scratch_byte: impl Fn(usize, usize) -> u64,
    ) -> u64 {
        match self {
            Self::Port(ordinal) => port_byte(ordinal).max(1),
            Self::Result(node, ordinal) => result_byte(node, ordinal)
                .expect("tensor result has byte length")
                .max(1),
            Self::Scratch(node, ordinal) => scratch_byte(node, ordinal),
            Self::PairedScratch {
                producer,
                emitted,
                consumer,
                formed,
            } => scratch_byte(producer, emitted).max(scratch_byte(consumer, formed)),
        }
    }
}

struct StructuralInterval {
    source: BufferSource,
    start: usize,
    end: usize,
    exported: bool,
}

impl StructuralInterval {
    fn scratch(&self) -> bool {
        matches!(
            self.source,
            BufferSource::Scratch(..) | BufferSource::PairedScratch { .. }
        )
    }
}

/// Lifetime-only storage classification shared by [`CompiledStoragePlan`] and
/// [`plan_storage_with_links`]. Every decision here depends strictly on graph
/// topology, ports, exports, stores, shares, and operand links — never on
/// slice byte lengths.
struct StorageTopology {
    upload_ports: Vec<usize>,
    sync_scratch: Vec<(usize, usize)>,
    carried_scratch: Vec<(usize, usize, u32)>,
    intervals: Vec<StructuralInterval>,
}

impl StorageTopology {
    fn of(
        ports: &[StoragePort],
        nodes: &[StorageNode<'_>],
        links: &OperandLinks,
        exports: &[WorkflowResultRef],
        stores: &[(WorkflowResultRef, u32)],
    ) -> Self {
        let stored = |node: usize, ordinal: usize| {
            stores
                .iter()
                .find(|&&(result, _)| {
                    result.node as usize == node && result.result as usize == ordinal
                })
                .map(|&(_, port)| port as usize)
        };
        let mut last_use = nodes
            .iter()
            .enumerate()
            .map(|(node, spec)| vec![node * 2 + 1; spec.results.len()])
            .collect::<Vec<_>>();
        let mut port_first = vec![None; ports.len()];
        let mut port_last = vec![0usize; ports.len()];
        for (consumer, node) in nodes.iter().enumerate() {
            for argument in node.args.arguments() {
                if let Some(reference) = argument_reference(argument) {
                    if reference.node == INPUT_NODE {
                        let ordinal = reference.result as usize;
                        if ports[ordinal].local {
                            port_first[ordinal].get_or_insert(consumer * 2);
                            port_last[ordinal] = consumer * 2 + 1;
                        }
                    } else {
                        last_use[reference.node as usize][reference.result as usize] =
                            consumer * 2 + 1;
                    }
                }
            }
        }
        // Extend liveness of graph-local workspace ports targeted by `store_slice`
        // across every writer chunk and every consumer of a stored chunk result.
        for &(result, port) in stores {
            let ordinal = port as usize;
            if ports[ordinal].local {
                let written = result.node as usize * 2 + 1;
                port_first[ordinal] = Some(match port_first[ordinal] {
                    Some(first) => first.min(written),
                    None => written,
                });
                port_last[ordinal] = port_last[ordinal]
                    .max(written)
                    .max(last_use[result.node as usize][result.result as usize]);
            }
        }
        let mut upload_ports = Vec::new();
        let mut intervals = Vec::new();
        for (ordinal, port) in ports.iter().enumerate() {
            if !port.local {
                continue;
            }
            if port.owned_input {
                upload_ports.push(ordinal);
                continue;
            }
            let exported = exports
                .iter()
                .any(|item| item.node == INPUT_NODE && item.result as usize == ordinal);
            intervals.push(StructuralInterval {
                source: BufferSource::Port(ordinal),
                start: if port.prewritten {
                    0
                } else {
                    port_first[ordinal].unwrap_or(0)
                },
                end: port_last[ordinal],
                exported,
            });
        }
        // A result another shares (`NativeGraphDraft::share`) lives from the
        // first of its writers to its last read and the last writer.
        let sharers = |node: usize, ordinal: usize| {
            nodes.iter().enumerate().filter_map(move |(sharer, planned)| {
                planned
                    .share
                    .filter(|(_, primary)| {
                        primary.node as usize == node && primary.result as usize == ordinal
                    })
                    .map(|_| sharer)
            })
        };
        for (node, spec) in nodes.iter().enumerate() {
            for (ordinal, &bytes) in spec.results.iter().enumerate() {
                if bytes.is_none() {
                    continue;
                }
                // A stored result lives in its port's tensor, a shared one in
                // the storage of the result it shares (below).
                if stored(node, ordinal).is_some()
                    || spec
                        .share
                        .is_some_and(|(shared, _)| shared as usize == ordinal)
                {
                    continue;
                }
                let exported = exports
                    .iter()
                    .any(|item| item.node as usize == node && item.result as usize == ordinal);
                let writers = std::iter::once(node).chain(sharers(node, ordinal));
                let (first, last) = writers.fold((node, node), |(first, last), writer| {
                    (first.min(writer), last.max(writer))
                });
                intervals.push(StructuralInterval {
                    source: BufferSource::Result(node, ordinal),
                    start: first * 2 + 1,
                    end: last_use[node][ordinal].max(last * 2 + 1),
                    exported,
                });
            }
        }
        let mut sync_scratch = Vec::new();
        let mut carried_scratch = Vec::new();
        let pairs = &links.pairs;
        for (node, planned) in nodes.iter().enumerate() {
            for (ordinal, need) in planned.scratch.iter().enumerate() {
                if let Some(carried) = links.carried(node, ordinal) {
                    carried_scratch.push((node, ordinal, carried.port));
                    continue;
                }
                if pairs
                    .iter()
                    .any(|pair| pair.consumer == node && pair.formed == ordinal)
                {
                    continue;
                }
                if let Some(pair) = pairs
                    .iter()
                    .find(|pair| pair.producer == node && pair.emitted == ordinal)
                {
                    intervals.push(StructuralInterval {
                        source: BufferSource::PairedScratch {
                            producer: node,
                            emitted: ordinal,
                            consumer: pair.consumer,
                            formed: pair.formed,
                        },
                        start: node * 2,
                        end: pair.consumer * 2 + 1,
                        exported: false,
                    });
                    continue;
                }
                if need.sync {
                    sync_scratch.push((node, ordinal));
                    continue;
                }
                intervals.push(StructuralInterval {
                    source: BufferSource::Scratch(node, ordinal),
                    start: node * 2,
                    end: node * 2 + 1,
                    exported: false,
                });
            }
        }
        intervals.sort_by_key(|interval| interval.start);
        Self {
            upload_ports,
            sync_scratch,
            carried_scratch,
            intervals,
        }
    }
}

/// Precompiled lifetime analysis and R_b placement structure for one graph
/// topology, reusable across slices with varying tensor and scratch byte
/// lengths ([`Self::storage_bytes`]).
#[derive(Clone, Debug)]
pub struct CompiledStoragePlan {
    upload_ports: Vec<usize>,
    sync_scratch: Vec<(usize, usize)>,
    output_sources: Vec<BufferSource>,
    workspace_sources: Vec<BufferSource>,
    placement: seismic_memory::placement::CompiledPlacement,
}

impl CompiledStoragePlan {
    /// Precompile lifetime analysis, region assignments, and R_b colouring
    /// once from the graph's structural topology.
    pub fn of(
        ports: &[StoragePort],
        nodes: &[StorageNode<'_>],
        links: &OperandLinks,
        exports: &[WorkflowResultRef],
        stores: &[(WorkflowResultRef, u32)],
    ) -> Self {
        let topology = StorageTopology::of(ports, nodes, links, exports, stores);
        let mut output_sources = Vec::new();
        let mut workspace_sources = Vec::new();
        let mut spans = Vec::new();
        let mut scratch = Vec::new();
        for interval in topology.intervals {
            if interval.exported {
                output_sources.push(interval.source);
            } else {
                scratch.push(interval.scratch());
                spans.push(seismic_memory::placement::Span {
                    start: interval.start,
                    end: interval.end,
                });
                workspace_sources.push(interval.source);
            }
        }
        let placement = seismic_memory::placement::CompiledPlacement::of(&spans, &scratch);
        Self {
            upload_ports: topology.upload_ports,
            sync_scratch: topology.sync_scratch,
            output_sources,
            workspace_sources,
            placement,
        }
    }

    /// Compute exact region byte sizes for one slice's byte lengths,
    /// bit-for-bit identical to [`plan_storage_with_links`].
    pub fn storage_bytes(
        &self,
        port_bytes: &[u64],
        result_bytes: &[Vec<Option<u64>>],
        scratch_needs: &[Vec<ScratchNeed>],
    ) -> StorageSizes {
        let mut upload = 0u64;
        for &ordinal in &self.upload_ports {
            let offset = align_up(upload, BUFFER_ALIGNMENT);
            upload = offset
                .checked_add(port_bytes[ordinal].max(1))
                .expect("native graph upload bytes overflow");
        }

        let mut sync = 0u64;
        for &(node, ordinal) in &self.sync_scratch {
            let offset = sync.next_multiple_of(BUFFER_ALIGNMENT);
            sync = offset + scratch_needs[node][ordinal].bytes.max(MINIMUM_SCRATCH_BYTES);
        }

        let port_byte = |ordinal: usize| port_bytes[ordinal];
        let result_byte = |node: usize, ordinal: usize| result_bytes[node][ordinal];
        let scratch_byte = |node: usize, ordinal: usize| scratch_needs[node][ordinal].bytes;

        let mut output = 0u64;
        for &source in &self.output_sources {
            let offset = align_up(output, BUFFER_ALIGNMENT);
            output = offset
                .checked_add(source.bytes(port_byte, result_byte, scratch_byte))
                .expect("native graph output bytes overflow");
        }

        let raw_bytes: Vec<u64> = self
            .workspace_sources
            .iter()
            .map(|&source| source.bytes(port_byte, result_byte, scratch_byte))
            .collect();
        let padded_bytes: Vec<u64> = raw_bytes
            .iter()
            .map(|&bytes| seismic_memory::placement::padded(bytes))
            .collect();
        let workspace = self.placement.arena_bytes(&padded_bytes);
        let workspace_floor = self.placement.liveness_floor(&raw_bytes);

        StorageSizes {
            workspace,
            workspace_floor,
            sync,
            output,
            upload,
        }
    }
}

/// Where tensors of `tensors`' representations and extents lie in one
/// upload region ([`NativeGraphFamilySlot::upload`]): in order, each at a
/// buffer boundary, as a run's own inputs are. Each one's first byte and
/// layout, and the bytes the region needs.
fn upload_placement(
    tensors: &[(RepresentationId, &[u64])],
) -> Result<(Vec<(u64, layout::Layout)>, u64), WorkflowError> {
    let mut end = 0u64;
    let placed = tensors
        .iter()
        .map(|&(representation, extents)| {
            let canonical = layout::canonical(representation, extents)
                .map_err(|error| WorkflowError::TensorView(error.into()))?;
            let offset = end
                .checked_next_multiple_of(BUFFER_ALIGNMENT)
                .and_then(|offset| Some((offset, offset.checked_add(canonical.byte_len)?)));
            let (offset, next) = offset.ok_or(WorkflowError::UploadBytesOverflow)?;
            end = next;
            Ok((offset, canonical))
        })
        .collect::<Result<Vec<_>, WorkflowError>>()?;
    Ok((placed, end))
}

/// The bytes of the upload region [`NativeGraphFamilySlot::upload`] takes
/// for tensors of `tensors`' representations and extents.
pub fn upload_region_bytes(tensors: &[(RepresentationId, &[u64])]) -> Result<u64, WorkflowError> {
    upload_placement(tensors).map(|(_, bytes)| bytes)
}

fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

/// Place graph storage from plain descriptors with pre-resolved operand
/// `links` (whose `charge_node_emissions` has already been applied to each
/// node's `scratch`). Single owner of interval construction and R_b placement
/// shared by `NativeGraph` and direct graph sizing.
pub fn plan_storage_with_links(
    ports: &[StoragePort],
    nodes: &[StorageNode<'_>],
    links: &OperandLinks,
    exports: &[WorkflowResultRef],
    stores: &[(WorkflowResultRef, u32)],
) -> PlannedStorage {
    let topology = StorageTopology::of(ports, nodes, links, exports, stores);

    let mut upload_bytes = 0u64;
    let mut port_placements = vec![None; ports.len()];
    for &ordinal in &topology.upload_ports {
        let offset = align_up(upload_bytes, BUFFER_ALIGNMENT);
        upload_bytes = offset
            .checked_add(ports[ordinal].byte_len.max(1))
            .expect("native graph upload bytes overflow");
        port_placements[ordinal] = Some(StoragePlacement::Upload(offset));
    }

    // Sync scratch lives in the slot's sync region, each node's buffers
    // disjoint from every other node's, so the region is as large as they
    // need together.
    let mut sync_bytes = 0u64;
    let mut node_scratch = nodes
        .iter()
        .map(|node| vec![None; node.scratch.len()])
        .collect::<Vec<_>>();
    for &(node, ordinal, port) in &topology.carried_scratch {
        node_scratch[node][ordinal] = Some(StoragePlacement::Port(port));
    }
    for &(node, ordinal) in &topology.sync_scratch {
        // At least the minimum, so a region a buffer lies in exists.
        let offset = sync_bytes.next_multiple_of(BUFFER_ALIGNMENT);
        sync_bytes = offset + nodes[node].scratch[ordinal].bytes.max(MINIMUM_SCRATCH_BYTES);
        node_scratch[node][ordinal] = Some(StoragePlacement::Sync(offset));
    }

    let port_byte = |ordinal: usize| ports[ordinal].byte_len;
    let result_byte = |node: usize, ordinal: usize| nodes[node].results[ordinal];
    let scratch_byte = |node: usize, ordinal: usize| nodes[node].scratch[ordinal].bytes;

    let mut workspace_buffers = Vec::new();
    let mut workspace_spans = Vec::new();
    let mut workspace_raw = Vec::new();
    for interval in &topology.intervals {
        if !interval.exported {
            let bytes = interval.source.bytes(port_byte, result_byte, scratch_byte);
            let span = seismic_memory::placement::Span {
                start: interval.start,
                end: interval.end,
            };
            workspace_spans.push(span);
            workspace_raw.push(bytes);
            workspace_buffers.push(seismic_memory::placement::Buffer {
                span,
                bytes,
                scratch: interval.scratch(),
            });
        }
    }
    let seismic_memory::placement::Placed {
        offsets: scratch_offsets,
        bytes: scratch_bytes,
    } = seismic_memory::placement::place(&workspace_buffers);
    let scratch_floor_bytes =
        seismic_memory::placement::liveness_floor(&workspace_spans, &workspace_raw);

    let mut scratch_offsets = scratch_offsets.into_iter();
    let mut output_bytes = 0u64;
    let mut placements = nodes
        .iter()
        .map(|spec| vec![StoragePlacement::Scalar; spec.results.len()])
        .collect::<Vec<_>>();
    for interval in &topology.intervals {
        let placement = if interval.exported {
            let bytes = interval.source.bytes(port_byte, result_byte, scratch_byte);
            let offset = align_up(output_bytes, BUFFER_ALIGNMENT);
            output_bytes = offset
                .checked_add(bytes)
                .expect("native graph output bytes overflow");
            StoragePlacement::Export(offset)
        } else {
            StoragePlacement::Scratch(
                scratch_offsets
                    .next()
                    .expect("every scratch interval is placed"),
            )
        };
        match (interval.source, placement) {
            (BufferSource::Port(ordinal), _) => port_placements[ordinal] = Some(placement),
            (BufferSource::Result(node, ordinal), _) => placements[node][ordinal] = placement,
            (
                BufferSource::Scratch(node, ordinal)
                | BufferSource::PairedScratch {
                    producer: node,
                    emitted: ordinal,
                    ..
                },
                placement @ StoragePlacement::Scratch(_),
            ) => {
                node_scratch[node][ordinal] = Some(placement);
            }
            (BufferSource::Scratch(..) | BufferSource::PairedScratch { .. }, _) => {
                unreachable!("node scratch is never exported")
            }
        }
    }
    for pair in &links.pairs {
        node_scratch[pair.consumer][pair.formed] = node_scratch[pair.producer][pair.emitted];
    }
    let node_scratch = node_scratch
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|placement| placement.expect("every scratch buffer is placed"))
                .collect()
        })
        .collect();
    for &(result, port) in stores {
        placements[result.node as usize][result.result as usize] = if ports[port as usize].local {
            port_placements[port as usize].expect("local stored port is placed")
        } else {
            StoragePlacement::Port(port)
        };
    }
    for (node, planned) in nodes.iter().enumerate() {
        if let Some((ordinal, primary)) = planned.share {
            placements[node][ordinal as usize] =
                placements[primary.node as usize][primary.result as usize];
        }
    }
    PlannedStorage {
        port_placements,
        placements,
        node_scratch,
        workspace: scratch_bytes,
        workspace_floor: scratch_floor_bytes,
        sync: sync_bytes,
        output: output_bytes,
        upload: upload_bytes,
    }
}

/// Resolve operand links, charge unemitted scratch buffers, and place graph
/// storage from plain descriptors in one step.
pub fn plan_storage_sizes(
    ports: &[StoragePort],
    nodes: &[StorageNode<'_>],
    carries: &[OperandCarrySpec],
    exports: &[WorkflowResultRef],
    stores: &[(WorkflowResultRef, u32)],
) -> Result<PlannedStorage, WorkflowError> {
    let operand_nodes: Vec<OperandNode<'_>> = nodes
        .iter()
        .map(|node| OperandNode {
            args: node.args,
            scratch: node.scratch,
            activation: node.activation,
        })
        .collect();
    let links = resolve_operand_links(&operand_nodes, carries)?;
    let mut charged_scratch: Vec<Vec<ScratchNeed>> =
        nodes.iter().map(|node| node.scratch.to_vec()).collect();
    for (node, scratch) in charged_scratch.iter_mut().enumerate() {
        links.charge_node_emissions(node, scratch);
    }
    let charged_nodes: Vec<StorageNode<'_>> = nodes
        .iter()
        .zip(&charged_scratch)
        .map(|(node, scratch)| StorageNode {
            scratch,
            ..*node
        })
        .collect();
    Ok(plan_storage_with_links(ports, &charged_nodes, &links, exports, stores))
}

/// Place graph storage. Results, graph locals and node scratch share one
/// arena by lifetime (a node's scratch is live across its inputs and
/// results, so it never aliases them), placed by [`place`]; node `sync`
/// scratch, which must be zero when a launch starts, gets the slot's own
/// sync region, each buffer disjoint from every other; exports get their
/// own arena; inputs the host writes go to a
/// per-submission upload region so a later host write cannot race an
/// earlier submission still reading them. Every buffer starts at a
/// [`BUFFER_ALIGNMENT`] offset of its region.
fn plan_storage<N: AsRef<PlannedNode>, R: AsRef<[Option<NativeTensorSpec>]>>(
    ports: &[PortSpec],
    nodes: &[N],
    links: &OperandLinks,
    results: &[R],
    exports: &[WorkflowResultRef],
    stores: &[Store],
) -> StoragePlan {
    let storage_ports: Vec<StoragePort> = ports
        .iter()
        .map(|port| StoragePort {
            byte_len: port.byte_len,
            local: port.local,
            owned_input: port.owned_input,
            prewritten: port.prewritten,
        })
        .collect();
    let result_bytes: Vec<Vec<Option<u64>>> = results
        .iter()
        .map(|row| row.as_ref().iter().map(|spec| spec.as_ref().map(|s| s.byte_len)).collect())
        .collect();
    let storage_nodes: Vec<StorageNode<'_>> = nodes
        .iter()
        .zip(&result_bytes)
        .map(|(node, results)| {
            let node = node.as_ref();
            StorageNode {
                args: &node.args,
                results,
                scratch: &node.scratch,
                activation: node.activation,
                share: node.share,
            }
        })
        .collect();
    let storage_stores: Vec<(WorkflowResultRef, u32)> = stores
        .iter()
        .map(|store| (store.result, store.port))
        .collect();
    let planned = plan_storage_with_links(
        &storage_ports,
        &storage_nodes,
        links,
        exports,
        &storage_stores,
    );
    StoragePlan {
        port_placements: planned.port_placements,
        placements: planned.placements,
        node_scratch: planned.node_scratch,
        scratch_bytes: planned.workspace,
        scratch_floor_bytes: planned.workspace_floor,
        sync_bytes: planned.sync,
        output_bytes: planned.output,
        upload_bytes: planned.upload,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StaticSite {
    region: Region,
    next_external: Option<u32>,
}

#[derive(PartialEq, Eq)]
struct StaticNode {
    sites: Box<[StaticSite]>,
    representations: Box<[&'static str]>,
    exclusive: Option<ExternalPairs>,
    site_base: usize,
}

#[derive(Clone, PartialEq, Eq)]
struct PortMeta {
    representation: RepresentationId,
    local: bool,
    owned_input: bool,
    prewritten: bool,
    extents: std::ops::Range<usize>,
}

#[derive(PartialEq, Eq)]
struct ResultMeta {
    nodes: Box<[std::ops::Range<usize>]>,
    entries: Box<[Option<(RepresentationId, std::ops::Range<usize>)>]>,
}

/// Static structure shared via `Arc` across every `NativeGraphPlan` sealed
/// into the same `NativeGraphLayout`.
#[derive(PartialEq, Eq)]
struct SealedTopology {
    ports: Box<[PortMeta]>,
    nodes: Box<[StaticNode]>,
    results: ResultMeta,
    exports: Box<[(u32, u32)]>,
    port_placements: Box<[Option<Placement>]>,
    placements: Box<[Placement]>,
    has_exports: bool,
    external_writes: Box<[bool]>,
    written_external_ports: Box<[usize]>,
    upload_written: bool,
    exclusive: Option<u32>,
    timelines: Box<[(usize, TimelineNode)]>,
    timeline_conditions: Box<[TimelineCondition]>,
    marks: Box<[usize]>,
    total_ranks: usize,
}

const SHARED_TOPOLOGY_BYTES: usize =
    std::mem::size_of::<SealedTopology>() + 2 * std::mem::size_of::<usize>();

struct FlatPlanData {
    kernels: Box<[Arc<NativePrepared>]>,
    rounds: Box<[u64]>,
    site_bytes: Box<[u64]>,
    site_offsets: Box<[u64]>,
    site_records: Box<[SiteRecords]>,
    port_uses: Box<[PortUse]>,
    port_byte_lens: Box<[u64]>,
    result_byte_lens: Box<[u64]>,
    extents_and_strides: Box<[u64]>,
    words: Box<[u64]>,
    word_ends: Box<[u32]>,
    launches: Box<[Option<LaunchGeometry>]>,
    launch_ends: Box<[u32]>,
    conditions: Box<[LaunchCondition]>,
    condition_ends: Box<[u32]>,
    workspace_records: u64,
}

impl SealedTopology {
    fn pack(
        ports: Vec<PortSpec>,
        executable: Executable,
        results: Vec<Vec<Option<NativeTensorSpec>>>,
        exports: Vec<WorkflowResultRef>,
        port_placements: Vec<Option<Placement>>,
        placements: Vec<Vec<Placement>>,
    ) -> (Self, FlatPlanData) {
        let mut extents = Vec::new();
        let mut strides = Vec::new();
        let mut port_meta = Vec::with_capacity(ports.len());
        let mut port_byte_lens = Vec::with_capacity(ports.len());
        for port in ports {
            let start = extents.len();
            extents.extend_from_slice(&port.extents);
            strides.extend_from_slice(&port.strides);
            let end = extents.len();
            port_byte_lens.push(port.byte_len);
            port_meta.push(PortMeta {
                representation: port.representation,
                local: port.local,
                owned_input: port.owned_input,
                prewritten: port.prewritten,
                extents: start..end,
            });
        }

        let mut result_nodes = Vec::with_capacity(results.len());
        let mut result_entries = Vec::new();
        let mut result_byte_lens = Vec::new();
        for row in results {
            let row_start = result_entries.len();
            for spec in row {
                match spec {
                    Some(spec) => {
                        let start = extents.len();
                        extents.extend_from_slice(&spec.extents);
                        strides.extend_from_slice(&spec.strides);
                        let end = extents.len();
                        result_byte_lens.push(spec.byte_len);
                        result_entries.push(Some((spec.representation, start..end)));
                    }
                    None => {
                        result_byte_lens.push(0);
                        result_entries.push(None);
                    }
                }
            }
            result_nodes.push(row_start..result_entries.len());
        }
        let total_ranks = extents.len();
        extents.extend_from_slice(&strides);

        let mut kernels = Vec::with_capacity(executable.nodes.len());
        let mut rounds = Vec::with_capacity(executable.nodes.len());
        let mut site_bytes = Vec::new();
        let mut site_offsets = Vec::new();
        let mut site_records = Vec::new();
        let mut words = Vec::new();
        let mut word_ends = Vec::with_capacity(executable.nodes.len());
        let mut launches = Vec::new();
        let mut launch_ends = Vec::with_capacity(executable.nodes.len());
        let mut conditions = Vec::new();
        let mut condition_ends = Vec::new();
        let mut static_nodes = Vec::with_capacity(executable.nodes.len());
        for node in executable.nodes {
            kernels.push(node.kernel);
            rounds.push(node.launches.rounds);
            let site_base = site_bytes.len();
            let mut static_sites = Vec::with_capacity(node.sites.len());
            for site in node.sites {
                site_bytes.push(site.bytes);
                site_offsets.push(site.offset);
                site_records.push(site.records);
                static_sites.push(StaticSite {
                    region: site.region,
                    next_external: site.next_external,
                });
            }
            words.extend_from_slice(&node.words);
            word_ends.push(u32::try_from(words.len()).expect("plan words fit u32"));
            launches.extend(node.launches.geometry);
            launch_ends.push(u32::try_from(launches.len()).expect("plan launches fit u32"));
            for launch_conditions in node.conditions {
                conditions.extend(launch_conditions);
                condition_ends.push(u32::try_from(conditions.len()).expect("plan conditions fit u32"));
            }
            static_nodes.push(StaticNode {
                sites: static_sites.into_boxed_slice(),
                representations: node.representations.into_boxed_slice(),
                exclusive: node.exclusive,
                site_base,
            });
        }

        let mut flat_placements = Vec::with_capacity(result_entries.len());
        for row in placements {
            flat_placements.extend(row);
        }
        debug_assert_eq!(flat_placements.len(), result_entries.len());

        let has_exports = port_placements
            .iter()
            .any(|placement| matches!(placement, Some(Placement::Export(_))))
            || flat_placements
                .iter()
                .zip(&result_entries)
                .any(|(placement, entry)| entry.is_some() && matches!(placement, Placement::Export(_)));
        let written_external_ports: Box<[usize]> = executable
            .external_writes
            .iter()
            .enumerate()
            .filter_map(|(port, &writes)| writes.then_some(port))
            .collect();

        let topology = Self {
            ports: port_meta.into_boxed_slice(),
            nodes: static_nodes.into_boxed_slice(),
            results: ResultMeta {
                nodes: result_nodes.into_boxed_slice(),
                entries: result_entries.into_boxed_slice(),
            },
            exports: exports
                .into_iter()
                .map(|reference| (reference.node, reference.result))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            port_placements: port_placements.into_boxed_slice(),
            placements: flat_placements.into_boxed_slice(),
            has_exports,
            external_writes: executable.external_writes.into_boxed_slice(),
            written_external_ports,
            upload_written: executable.upload_written,
            exclusive: executable.exclusive,
            timelines: executable.timelines.into_boxed_slice(),
            timeline_conditions: executable.timeline_conditions.into_boxed_slice(),
            marks: executable.marks.into_boxed_slice(),
            total_ranks,
        };
        let flat = FlatPlanData {
            kernels: kernels.into_boxed_slice(),
            rounds: rounds.into_boxed_slice(),
            site_bytes: site_bytes.into_boxed_slice(),
            site_offsets: site_offsets.into_boxed_slice(),
            site_records: site_records.into_boxed_slice(),
            port_uses: executable.port_uses.into_boxed_slice(),
            port_byte_lens: port_byte_lens.into_boxed_slice(),
            result_byte_lens: result_byte_lens.into_boxed_slice(),
            extents_and_strides: extents.into_boxed_slice(),
            words: words.into_boxed_slice(),
            word_ends: word_ends.into_boxed_slice(),
            launches: launches.into_boxed_slice(),
            launch_ends: launch_ends.into_boxed_slice(),
            conditions: conditions.into_boxed_slice(),
            condition_ends: condition_ends.into_boxed_slice(),
            workspace_records: executable.workspace_records,
        };
        (topology, flat)
    }

    fn bounds(&self) -> impl Iterator<Item = usize> + '_ {
        self.timelines.iter().map(|&(position, _)| position)
    }

    fn timeline_conditions(&self, ordinal: usize) -> &[TimelineCondition] {
        let start = self
            .timeline_conditions
            .partition_point(|condition| (condition.timeline as usize) < ordinal);
        let len = self.timeline_conditions[start..]
            .partition_point(|condition| (condition.timeline as usize) == ordinal);
        &self.timeline_conditions[start..start + len]
    }

    fn host_heap(&self) -> HostHeap {
        topology_heap_from_counts(
            TopologyHeapCounts {
                ports: self.ports.len(),
                nodes: self.nodes.len(),
                result_rows: self.results.nodes.len(),
                total_results: self.results.entries.len(),
                exports: self.exports.len(),
                timelines: self.timelines.len(),
                timeline_conditions: self.timeline_conditions.len(),
                marks: self.marks.len(),
            },
            self.nodes
                .iter()
                .map(|node| (node.sites.len(), node.representations.len())),
        )
    }
}

pub struct NativeGraphPlan {
    identity: u64,
    device: Arc<DeviceInner>,
    topology: Arc<SealedTopology>,
    kernels: Box<[Arc<NativePrepared>]>,
    rounds: Box<[u64]>,
    site_bytes: Box<[u64]>,
    site_offsets: Box<[u64]>,
    site_records: Box<[SiteRecords]>,
    port_uses: Box<[PortUse]>,
    port_byte_lens: Box<[u64]>,
    result_byte_lens: Box<[u64]>,
    extents_and_strides: Box<[u64]>,
    words: Box<[u64]>,
    word_ends: Box<[u32]>,
    launches: Box<[Option<LaunchGeometry>]>,
    launch_ends: Box<[u32]>,
    conditions: Box<[LaunchCondition]>,
    condition_ends: Box<[u32]>,
    workspace_records: u64,
    scratch_bytes: u64,
    scratch_floor_bytes: u64,
    sync_bytes: u64,
    output_bytes: u64,
    upload_bytes: u64,
    /// What recording one of its runs takes ([`recorded_census`]).
    recorded: GraphCensus,
    /// Whether it is launched ([`NativeGraphDraft::seal_launched`]).
    launched: bool,
    /// What its graphs are keyed by beside its runs' storage (`ReplayKeys`).
    shape: PlanShape,
}

/// A plan in the shared allocation its holders keep it in: the plan and the
/// allocation's two reference counts.
const SHARED_PLAN_BYTES: usize =
    std::mem::size_of::<NativeGraphPlan>() + 2 * std::mem::size_of::<usize>();

impl Drop for NativeGraphPlan {
    fn drop(&mut self) {
        let backend = super::backend_name(&self.device.kind);
        self.device.native.unregister_plan_key(backend, self.shape.keyed(backend));
    }
}

impl NativeGraphPlan {
    /// The host heap this plan holds: itself in its shared allocation and
    /// its flat per-class slices. Its static topology is shared across all
    /// plans of one `NativeGraphLayout`.
    pub fn host_heap(&self) -> HostHeap {
        plan_heap_from_counts(PlanHeapCounts {
            nodes: self.kernels.len(),
            ports: self.port_byte_lens.len(),
            total_sites: self.site_bytes.len(),
            total_results: self.result_byte_lens.len(),
            extents_and_strides: self.extents_and_strides.len(),
            total_words: self.words.len(),
            total_launches: self.launches.len(),
            total_conditions: self.conditions.len(),
        })
    }

    fn node_words(&self, node: usize) -> &[u64] {
        let start = if node == 0 { 0 } else { self.word_ends[node - 1] as usize };
        let end = self.word_ends[node] as usize;
        &self.words[start..end]
    }

    fn node_launch_range(&self, node: usize) -> std::ops::Range<usize> {
        let start = if node == 0 { 0 } else { self.launch_ends[node - 1] as usize };
        let end = self.launch_ends[node] as usize;
        start..end
    }

    fn node_launches(&self, node: usize) -> &[Option<LaunchGeometry>] {
        &self.launches[self.node_launch_range(node)]
    }

    fn launch_conditions(&self, launch: usize) -> &[LaunchCondition] {
        let start = if launch == 0 { 0 } else { self.condition_ends[launch - 1] as usize };
        let end = self.condition_ends[launch] as usize;
        &self.conditions[start..end]
    }

    fn extents(&self, range: &std::ops::Range<usize>) -> &[u64] {
        &self.extents_and_strides[range.clone()]
    }

    fn strides(&self, range: &std::ops::Range<usize>) -> &[u64] {
        let off = self.topology.total_ranks;
        &self.extents_and_strides[range.start + off..range.end + off]
    }

    fn buffer_name(&self, node_idx: usize, buffer: usize) -> String {
        let kernel = &self.kernels[node_idx];
        let (schema, implementation) = (kernel.schema(), kernel.implementation());
        let parameters = schema
            .parameters()
            .iter()
            .filter(|parameter| matches!(parameter.kind, ParameterKind::Tensor { .. }))
            .count();
        let scratch = self.topology.nodes[node_idx].sites.len() - implementation.scratch.len();
        if buffer < parameters {
            return super::abi::tensor_buffer_name(schema, buffer).to_owned();
        }
        if buffer >= scratch {
            return format!("scratch {}", implementation.scratch[buffer - scratch].name);
        }
        let (ordinal, _) = schema
            .results()
            .iter()
            .enumerate()
            .filter(|(_, result)| matches!(result.kind, ResultKind::Tensor { .. }))
            .nth(buffer - parameters)
            .expect("a result buffer is a tensor result's");
        format!("result {ordinal}")
    }

    /// Whether `self` and `other` share the same immutable [`SealedTopology`]
    /// allocation (true for every plan sealed from one [`NativeGraphLayout`]).
    pub fn shares_topology(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.topology, &other.topology)
    }

    /// The host heap of the shared immutable [`SealedTopology`] referenced by
    /// this plan (held once per [`NativeGraphLayout`], or once per standalone
    /// plan).
    pub fn topology_heap(&self) -> HostHeap {
        self.topology.host_heap()
    }

    /// Address identity of the shared [`SealedTopology`] allocation, equal
    /// across every plan that shares it (`Self::shares_topology`).
    pub fn topology_identity(&self) -> usize {
        Arc::as_ptr(&self.topology) as usize
    }

    /// The bytes of `host_heap`.
    pub fn host_bytes(&self) -> u64 {
        self.host_heap().bytes
    }

    pub fn workspace_bytes(&self) -> u64 {
        self.scratch_bytes
    }
    /// The most workspace bytes live at one step of the plan's placement:
    /// no placement fits in less.
    pub fn workspace_floor_bytes(&self) -> u64 {
        self.scratch_floor_bytes
    }
    /// The bytes of a slot's own sync region a run of the plan uses.
    pub fn sync_bytes(&self) -> u64 {
        self.sync_bytes
    }
    pub fn output_bytes(&self) -> u64 {
        self.output_bytes
    }
    pub fn slot_storage_bytes(&self) -> u64 {
        self.scratch_bytes + self.sync_bytes + self.output_bytes
    }
    /// Bytes of one submission's host-written inputs.
    pub fn upload_bytes(&self) -> u64 {
        self.upload_bytes
    }
    /// What recording one of its runs adds to its submission's graphs.
    pub fn recorded(&self) -> GraphCensus {
        self.recorded
    }

    /// What its runs' graphs cost serving so far
    /// (`NativeState::plan_graph_replays`), with every plan's of its layout
    /// where those share its graphs (CUDA).
    pub fn graph_replays(&self) -> super::GraphReplays {
        let backend = super::backend_name(&self.device.kind);
        self.device.native.plan_graph_replays(self.shape.keyed(backend))
    }
    /// Runs of the plan with `bindings` as `seismic-measure` times them,
    /// on a slot of their own ([`GraphPoint`]) allocated through `charges`;
    /// a plan with timeline nodes is refused.
    pub fn point(
        self: &Arc<Self>,
        charges: &Charges,
        bindings: NativeGraphBindings,
        timing: GraphTiming,
    ) -> Result<GraphPoint, CallError> {
        GraphPoint::new(self, charges, bindings, timing)
    }
    /// The device the plan runs on.
    pub(super) fn device(&self) -> &Arc<DeviceInner> {
        &self.device
    }
    /// Whether a run of the plan waits on or signals a timeline.
    pub(super) fn has_timelines(&self) -> bool {
        !self.topology.timelines.is_empty()
    }
    pub fn bindings(self: &Arc<Self>) -> NativeGraphBindings {
        NativeGraphBindings {
            plan: self.clone(),
            inputs: vec![None; self.topology.ports.len()],
            fixed: vec![false; self.topology.ports.len()],
            timelines: vec![None; self.topology.timelines.len()],
        }
    }
    /// Refuse bindings under which two buffers of one node, an exclusive
    /// pair ([`exclusive_pairs`]) in external ports' tensors, reach a byte
    /// in common ([`Reaching::meets`]): those of ports both statically bound
    /// (`fixed`, checked once in [`Self::bind_static`]), or else those of a
    /// port a run binds (checked at attach, when every external port is
    /// bound). Only the pairs chained at seal can
    /// ([`Executable::exclude`], which holds the rest of each node's buffers
    /// to the rule), and only those are walked, each in O(1), a bound slab
    /// view's reach read at most once.
    fn check_disjoint(&self, bindings: &NativeGraphBindings, fixed: bool) -> Result<(), CallError> {
        if self.topology.exclusive.is_none() {
            return Ok(());
        }
        let reaching: Vec<Option<Reaching<'_>>> = bindings
            .inputs
            .iter()
            .map(|bound| bound.as_ref().map(|bound| Reaching::new(&bound.tensor)))
            .collect();
        let tensor = |port: usize| reaching[port].as_ref().expect("every external port of a checked pair is bound");
        let mut cursor = self.topology.exclusive;
        while let Some(node_ordinal) = cursor {
            let node_idx = node_ordinal as usize;
            let node = &self.topology.nodes[node_idx];
            let pairs = node.exclusive.expect("a node of the exclusive chain holds its external pairs");
            let kernel = &self.kernels[node_idx];
            let after = |buffer: u32| {
                std::iter::successors(node.sites[buffer as usize].next_external, move |&next| {
                    node.sites[next as usize].next_external
                })
            };
            let first = pairs.first;
            for written in std::iter::once(first)
                .chain(after(first))
                .take_while(|&buffer| kernel.writes(buffer as usize))
            {
                let first_site = &node.sites[written as usize];
                let Region::External(first_port) = first_site.region else {
                    unreachable!("an external chain links external sites");
                };
                let first_port = first_port as usize;
                let first_idx = node.site_base + written as usize;
                let first_bytes = self.site_bytes[first_idx];
                let first_offset = self.site_offsets[first_idx];
                let first_range = first_offset..first_offset + first_bytes;
                for second in after(written) {
                    let second_site = &node.sites[second as usize];
                    let Region::External(second_port) = second_site.region else {
                        unreachable!("an external chain links external sites");
                    };
                    let second_port = second_port as usize;
                    let second_idx = node.site_base + second as usize;
                    let second_bytes = self.site_bytes[second_idx];
                    let second_offset = self.site_offsets[second_idx];
                    let second_range = second_offset..second_offset + second_bytes;
                    if (first_port == second_port && !meet(&first_range, &second_range))
                        || (bindings.fixed[first_port] && bindings.fixed[second_port]) != fixed
                    {
                        continue;
                    }
                    if tensor(first_port).meets(first_range.clone(), tensor(second_port), second_range) {
                        let (lo, hi) = (written.min(second) as usize, written.max(second) as usize);
                        return Err(CallError::Invocation(InvocationError::IllegalAliasing {
                            first: self.buffer_name(node_idx, lo),
                            second: self.buffer_name(node_idx, hi),
                        }));
                    }
                }
            }
            cursor = pairs.next;
        }
        Ok(())
    }

    /// Whether `tensor` may bind external port `port`: of its description,
    /// writable where a node writes it, and host-addressed where a launch
    /// condition reads a word of it (checked here, as the graph's bindings
    /// form, so a queued run reads it as it is).
    fn check_binding(&self, port: usize, tensor: &Arc<TensorInner>) -> Result<(), WorkflowError> {
        let meta = &self.topology.ports[port];
        let extents = self.extents(&meta.extents);
        let strides = self.strides(&meta.extents);
        let byte_len = self.port_byte_lens[port];
        let uses = self.port_uses[port];
        let len_ok = if tensor.record_stride().is_some() {
            uses.records && !uses.direct && tensor.byte_len() >= byte_len
        } else {
            tensor.byte_len() == byte_len
        };
        let matches = Arc::ptr_eq(tensor.device(), &self.device)
            && tensor.representation() == meta.representation
            && tensor.extents() == extents
            && tensor.strides() == strides
            && len_ok;
        if !matches || (self.topology.external_writes[port] && tensor.is_read_only()) {
            return Err(WorkflowError::NativePortBinding {
                port,
                expected: format!(
                    "{:?} extents {:?} strides {:?} {} bytes{}",
                    meta.representation,
                    extents,
                    strides,
                    byte_len,
                    if self.topology.external_writes[port] { ", written" } else { "" },
                ),
                bound: format!(
                    "{:?} extents {:?} strides {:?} {} bytes{}{}",
                    tensor.representation(),
                    tensor.extents(),
                    tensor.strides(),
                    tensor.byte_len(),
                    if tensor.is_read_only() { ", read-only" } else { "" },
                    if Arc::ptr_eq(tensor.device(), &self.device) { "" } else { ", another device's" },
                ),
            });
        }
        if self.port_uses[port].condition && tensor.condition_allocation().storage().host_address().is_none() {
            return Err(WorkflowError::UnaddressedCondition { parameter: format!("port {port}") });
        }
        Ok(())
    }

    /// Bind the ports that stay fixed across runs, each checked and its
    /// records formed through `charges` as it is bound
    /// ([`NativeGraphBindings::set`]). An exclusive pair of buffers on
    /// fixed ports whose bytes meet is refused here
    /// (`Self::check_disjoint`), so no run of the bound plan can alias it.
    pub fn bind_static(
        self: &Arc<Self>,
        charges: &Charges,
        fixed: &[(NativePort, Arc<TensorInner>)],
    ) -> Result<BoundNativeGraphPlan, CallError> {
        let mut bindings = self.bindings();
        for (port, tensor) in fixed {
            bindings
                .set(charges, *port, tensor.clone())
                .map_err(CallError::Workflow)?;
            bindings.fixed[port.reference.result as usize] = true;
        }
        self.check_disjoint(&bindings, true)?;
        Ok(BoundNativeGraphPlan {
            _plan: self.clone(),
            fixed: bindings,
        })
    }
    /// What one run's graphs hold when its layout's graph holds the
    /// launches `form` names (`super::LayoutForms`): on CUDA one graph
    /// (`graph_segments`) with a node for each launch the form holds, each
    /// mark it holds and the nodes of each timeline node inside it
    /// (`cuda::timeline_nodes`), exactly what `cuda::record_run` makes,
    /// none of a launched plan, whose runs launch call by call
    /// ([`NativeGraphDraft::seal_launched`]); elsewhere its recorded
    /// active-launch census ([`Self::recorded`]).
    fn run_graphs(&self, form: &[u64]) -> GraphCensus {
        if !self.graphed() {
            return GraphCensus::default();
        }
        match super::backend_name(&self.device.kind) {
            BackendName::Cuda => {
                let launches = GraphCensus {
                    launches: form.iter().map(|word| u64::from(word.count_ones())).sum::<u64>(),
                    ..GraphCensus::default()
                };
                recorded_census(
                    BackendName::Cuda,
                    self.topology.nodes.len(),
                    launches,
                    &self.topology.timelines,
                    &self.topology.marks,
                    self.mirrors_upload(),
                )
            }
            BackendName::Vulkan | BackendName::Metal | BackendName::Cpu => self.recorded,
        }
    }

    /// Whether this plan declares any host-written owned input ports
    /// (`Region::Upload`). Identical for every plan of a layout.
    fn has_owned_inputs(&self) -> bool {
        self.topology.ports.iter().any(|port| port.owned_input)
    }

    /// Whether runs of this plan mirror `Region::Upload` from pinned host
    /// memory into device-local VRAM before GPU kernels read it.
    fn mirrors_upload(&self) -> bool {
        self.device.mirrors_upload_to_device() && self.has_owned_inputs()
    }

    /// The span marks its graphs hold, each the node it precedes, in order
    /// ([`NativeGraphDraft::span_mark`]): those inside a graph, of a plan
    /// whose runs replay graphs. A mark at a run's edge, or at a timeline
    /// node where graphs divide there (all but CUDA's, `graph_segments`),
    /// falls between graphs, and costs a run not sampled nothing.
    fn held_marks(&self) -> Vec<usize> {
        if !self.graphed() {
            return Vec::new();
        }
        let nodes = self.topology.nodes.len();
        let divides = |mark: &usize| !self.holds_timelines() && self.topology.bounds().any(|bound| bound == *mark);
        let held = self.topology.marks.iter().copied().filter(|mark| (1..nodes).contains(mark) && !divides(mark));
        held.collect()
    }

    /// Whether its runs replay graphs: on CUDA all but a launched plan's,
    /// which launch call by call ([`NativeGraphDraft::seal_launched`]).
    fn graphed(&self) -> bool {
        !(self.launched && super::backend_name(&self.device.kind) == BackendName::Cuda)
    }

    /// Whether its run's graph holds the timeline nodes inside it, as nodes
    /// of its own (`cuda::timeline_nodes`), rather than dividing there
    /// (`graph_segments`): a graphed plan's on CUDA.
    pub(super) fn holds_timelines(&self) -> bool {
        self.graphed() && super::backend_name(&self.device.kind) == BackendName::Cuda
    }

    /// Whether any written external port binds bytes overlapping any other
    /// external port (on CUDA, such a run falls back to stream-ordered launch
    /// because the recorded layout DAG assumes distinct external ports do not
    /// alias).
    fn has_cross_port_alias(&self, bindings: &NativeGraphBindings) -> bool {
        if self.topology.written_external_ports.is_empty() {
            return false;
        }
        // Group written external ports by backing allocation identity in O(W)
        // with inline singleton buckets (zero per-group Vec allocation in the
        // common 1-writer-per-allocation case), then scan all bound inputs
        // once in O(P) and only construct `Reaching` when an input shares a
        // backing allocation with a written port.
        enum WriterBucket {
            One(usize),
            Many(Vec<usize>),
        }
        let mut by_group: std::collections::HashMap<usize, WriterBucket> =
            std::collections::HashMap::with_capacity(self.topology.written_external_ports.len());
        for &written_port in &self.topology.written_external_ports {
            let Some(written_bound) = bindings.inputs[written_port].as_ref() else {
                continue;
            };
            let group = written_bound.tensor.allocation().access_identity();
            by_group
                .entry(group)
                .and_modify(|bucket| match bucket {
                    WriterBucket::One(first) => *bucket = WriterBucket::Many(vec![*first, written_port]),
                    WriterBucket::Many(ports) => ports.push(written_port),
                })
                .or_insert(WriterBucket::One(written_port));
        }
        if by_group.is_empty() {
            return false;
        }
        for (other_port, other_bound) in bindings.inputs.iter().enumerate() {
            let Some(other_bound) = other_bound.as_ref() else {
                continue;
            };
            let group = other_bound.tensor.allocation().access_identity();
            let Some(bucket) = by_group.get(&group) else {
                continue;
            };
            let written_slice: &[usize] = match bucket {
                WriterBucket::One(port) => std::slice::from_ref(port),
                WriterBucket::Many(ports) => ports.as_slice(),
            };
            let mut other_reaching = None;
            for &written_port in written_slice {
                if other_port == written_port {
                    continue;
                }
                let written_bound = bindings.inputs[written_port]
                    .as_ref()
                    .expect("written port was bound when grouped");
                let o = other_reaching.get_or_insert_with(|| Reaching::new(&other_bound.tensor));
                let w = Reaching::new(&written_bound.tensor);
                if w.meets(0..written_bound.tensor.byte_len(), o, 0..other_bound.tensor.byte_len()) {
                    return true;
                }
            }
        }
        false
    }

    /// A slot's share of its device's graph budget ([`super::SlotGraphs`]):
    /// a launch of the plan's own slot is one run, of its layout's graph of
    /// the launches it makes, a family of its own.
    fn slot_hold(self: &Arc<Self>) -> Result<Arc<super::SlotGraphs>, TensorError> {
        let form: Arc<[u64]> = self.shape.structure.clone().into();
        let census = self.run_graphs(&form);
        let layout = Arc::new(super::LayoutGraph { form, plans: vec![self.clone()] });
        let layouts = super::LayoutForms::new([(self.identity, layout)]);
        let graphs = LaunchGraphs::of([LaunchedGraph { graph: census, pinned_runs: 0, runs: 1 }], Vec::new())
            .expect("a plan's graph census fits u64");
        super::FamilyGraphs::new(&self.device, layouts, graphs).slot().map_err(TensorError::Execution)
    }

    /// Whether any port of this plan keeps a prewritten value in workspace
    /// across runs (forbidding shared [`NativeExecutionArena`] placement).
    pub fn has_prewritten_ports(&self) -> bool {
        self.topology.ports.iter().any(|port| port.prewritten)
    }

    /// A slot of this plan alone, holding a run's graphs in its device's
    /// graph budget ([`super::SlotGraphs`]). Its upload region is fixed, so
    /// host writes to its inputs wait for the slot's previous submission; a
    /// family slot instead takes the smallest of its idle upload regions
    /// that holds a run's input ([`idle_upload`]).
    ///
    /// Its storage is allocated through `charges`.
    ///
    /// # Panics
    /// Where `charges` are of another device than the plan's.
    pub fn new_slot(self: &Arc<Self>, charges: &Charges) -> Result<NativeGraphSlot, TensorError> {
        charges.of_device(&self.device);
        let workspace = zeroed_region(charges, self.scratch_bytes)?;
        let sync = zeroed_region(charges, self.sync_bytes)?;
        let upload = if self.upload_bytes == 0 {
            None
        } else {
            Some(UploadRegion::allocate(charges, self.upload_bytes)?)
        };
        Ok(NativeGraphSlot {
            plan: self.clone(),
            workspace_records: workspace
                .as_ref()
                .map(|workspace| self.workspace_record_table(charges, workspace))
                .transpose()?
                .flatten(),
            workspace,
            sync,
            upload,
            hold: self.slot_hold()?,
        })
    }

    /// A slot of this plan whose workspace is the shared `arena`, with its own
    /// sync and upload regions allocated through `charges` (exact single-plan
    /// counterpart of [`NativeGraphFamily::new_slot_in`]).
    ///
    /// # Panics
    /// Where `charges` are of another device than the plan's.
    pub fn new_slot_in(
        self: &Arc<Self>,
        charges: &Charges,
        arena: &NativeExecutionArena,
    ) -> Result<NativeGraphSlot, WorkflowError> {
        charges.of_device(&self.device);
        if !Arc::ptr_eq(&arena.device, &self.device) {
            return Err(WorkflowError::NativeGraphSlotMismatch);
        }
        if self.scratch_bytes > arena.bytes {
            return Err(WorkflowError::NativeArenaTooSmall {
                required: self.scratch_bytes,
                capacity: arena.bytes,
            });
        }
        if self.has_prewritten_ports() {
            return Err(WorkflowError::NativeArenaPrewrittenPort);
        }
        let workspace = (self.scratch_bytes != 0)
            .then(|| arena.allocation.clone())
            .flatten();
        let workspace_records = workspace
            .as_ref()
            .map(|workspace| self.workspace_record_table(charges, workspace))
            .transpose()
            .map_err(WorkflowError::TensorView)?
            .flatten();
        let sync = zeroed_region(charges, self.sync_bytes).map_err(WorkflowError::TensorView)?;
        let upload = if self.upload_bytes == 0 {
            None
        } else {
            Some(
                UploadRegion::allocate(charges, self.upload_bytes)
                    .map_err(|e| WorkflowError::TensorView(e.into()))?,
            )
        };
        Ok(NativeGraphSlot {
            plan: self.clone(),
            workspace_records,
            workspace,
            sync,
            upload,
            hold: self.slot_hold().map_err(WorkflowError::TensorView)?,
        })
    }

    /// The table of the addresses of the records every record site in the
    /// workspace binds (`Site::table`), over `workspace`, the slot's: formed
    /// once with the slot, so no run allocates one, and charged with the
    /// workspace while it lives (`Allocation::hold_table`), through
    /// `charges`. None for a plan without such sites.
    fn workspace_record_table(
        &self,
        charges: &Charges,
        workspace: &Arc<Allocation>,
    ) -> Result<Option<Arc<Allocation>>, TensorError> {
        if self.workspace_records == 0 {
            return Ok(None);
        }
        let offsets = self
            .topology
            .nodes
            .iter()
            .flat_map(|node| {
                node.sites.iter().enumerate().map(move |(i, _)| {
                    let idx = node.site_base + i;
                    (self.site_offsets[idx], self.site_bytes[idx], self.site_records[idx])
                })
            })
            .filter_map(|(offset, bytes, records)| match records {
                SiteRecords::Workspace { records, .. } => Some((offset, bytes, records.get())),
                SiteRecords::None | SiteRecords::Port(_) => None,
            })
            .flat_map(|(offset, bytes, records)| {
                let record = bytes / records;
                (0..records).map(move |index| offset + index * record)
            });
        let table = crate::api::tensor::record_table(charges, workspace, offsets)?;
        workspace.hold_table(&table);
        Ok(Some(table))
    }

    /// Exported outputs are a separate owner so their lifetime can outlive
    /// scratch-slot reuse without retaining the scratch allocation. Their
    /// storage is allocated through `charges`.
    ///
    /// # Panics
    /// Where `charges` are of another device than the plan's.
    pub fn new_outputs(self: &Arc<Self>, charges: &Charges) -> Result<NativeGraphOutputs, TensorError> {
        Ok(self.outputs_from_arena(self.output_arena(charges)?, None))
    }

    /// Exported outputs backed by a shared [`NativeExecutionArena`] (exact
    /// output-slot counterpart of [`Self::new_slot_in`]), allowing sequential
    /// non-overlapping sublayers to share one bounded pool of output arenas
    /// instead of allocating an independent output buffer per layer.
    pub fn new_outputs_in(
        self: &Arc<Self>,
        arena: &NativeExecutionArena,
    ) -> Result<NativeGraphOutputs, WorkflowError> {
        if !Arc::ptr_eq(&arena.device, &self.device) {
            return Err(WorkflowError::NativeGraphSlotMismatch);
        }
        if self.output_bytes > arena.bytes {
            return Err(WorkflowError::NativeArenaTooSmall {
                required: self.output_bytes,
                capacity: arena.bytes,
            });
        }
        let export_arena = (self.output_bytes != 0)
            .then(|| arena.allocation.clone())
            .flatten();
        Ok(self.outputs_from_arena(export_arena, None))
    }

    /// A run's output arena, through `charges`; none for a plan that
    /// exports nothing.
    pub(super) fn output_arena(&self, charges: &Charges) -> Result<Option<Arc<Allocation>>, TensorError> {
        charges.of_device(&self.device);
        if self.output_bytes == 0 {
            return Ok(None);
        }
        Ok(Some(charges.allocate(self.output_bytes, BUFFER_ALIGNMENT)?))
    }

    fn port_view(
        &self,
        ordinal: usize,
        allocation: &Arc<Allocation>,
        offset: u64,
    ) -> Arc<TensorInner> {
        let port = &self.topology.ports[ordinal];
        Arc::new(TensorInner::new_view(
            self.device.clone(),
            allocation.clone(),
            offset,
            self.port_byte_lens[ordinal],
            port.representation,
            self.extents(&port.extents).to_vec(),
            self.strides(&port.extents).to_vec(),
        ))
    }

    pub(super) fn outputs_from_arena(
        self: &Arc<Self>,
        arena: Option<Arc<Allocation>>,
        family: Option<Arc<NativeGraphFamily>>,
    ) -> NativeGraphOutputs {
        let (locals, outputs) = if self.topology.has_exports {
            let export_arena = arena.as_ref().expect("planned output arena absent");
            let locals = (0..self.topology.ports.len())
                .map(|ordinal| {
                    let Some(Placement::Export(offset)) = self.topology.port_placements[ordinal] else {
                        return None;
                    };
                    Some(self.port_view(ordinal, export_arena, offset))
                })
                .collect();
            let outputs = self
                .topology
                .results
                .nodes
                .iter()
                .map(|row_range| {
                    row_range
                        .clone()
                        .map(|flat_idx| {
                            let (representation, ext_range) =
                                self.topology.results.entries[flat_idx].as_ref()?;
                            let Placement::Export(offset) = self.topology.placements[flat_idx] else {
                                return None;
                            };
                            Some(Arc::new(TensorInner::new_view(
                                self.device.clone(),
                                export_arena.clone(),
                                offset,
                                self.result_byte_lens[flat_idx],
                                *representation,
                                self.extents(ext_range).to_vec(),
                                self.strides(ext_range).to_vec(),
                            )))
                        })
                        .collect()
                })
                .collect();
            (locals, outputs)
        } else {
            (Vec::new(), Vec::new())
        };
        NativeGraphOutputs {
            plan: self.clone(),
            locals,
            outputs,
            submitted: false,
            family,
            arena,
            parks: Vec::new(),
        }
    }
}

pub struct BoundNativeGraphPlan {
    _plan: Arc<NativeGraphPlan>,
    fixed: NativeGraphBindings,
}

impl BoundNativeGraphPlan {
    pub fn bindings(&self) -> NativeGraphBindings {
        self.fixed.clone()
    }

    /// Create a fresh `NativeGraphBindings` for `plan`, pre-populated with
    /// this binding's statically bound ports.
    ///
    /// # Panics
    /// Where `plan` does not share the same [`SealedTopology`] as the plan
    /// this binding was created for (`NativeGraphPlan::shares_topology`).
    pub fn bindings_for(&self, plan: &Arc<NativeGraphPlan>) -> NativeGraphBindings {
        assert!(
            self.fixed.plan.shares_topology(plan),
            "BoundNativeGraphPlan::bindings_for requires a plan sharing the same SealedTopology"
        );
        NativeGraphBindings {
            plan: plan.clone(),
            inputs: self.fixed.inputs.clone(),
            fixed: self.fixed.fixed.clone(),
            timelines: self.fixed.timelines.clone(),
        }
    }

    /// Verify that this static binding can be reused for `plan` via
    /// [`Self::bindings_for`]: both plans must share the same
    /// [`SealedTopology`], and every statically bound port must satisfy
    /// `plan`'s port uses, record requirements, and binding checks.
    pub fn check_compatible(&self, plan: &Arc<NativeGraphPlan>) -> Result<(), CallError> {
        if !self.fixed.plan.shares_topology(plan) {
            return Err(CallError::Workflow(WorkflowError::NativeGraphSlotMismatch));
        }
        for (ordinal, &is_fixed) in self.fixed.fixed.iter().enumerate() {
            if !is_fixed {
                continue;
            }
            let bound = self.fixed.inputs[ordinal]
                .as_ref()
                .expect("a fixed port is bound");
            let uses = &plan.port_uses[ordinal];
            if uses.grid && bound.tensor.is_slab_view() {
                return Err(CallError::Workflow(WorkflowError::NativePortSlabGrid {
                    port: ordinal,
                }));
            }
            if uses.slab && !bound.tensor.binds_slab_port() {
                return Err(CallError::Workflow(WorkflowError::PlainSlabBinding {
                    parameter: format!("port {ordinal}"),
                }));
            }
            if uses.plain && bound.tensor.is_slab_view() && bound.tensor.byte_len() > 0 {
                return Err(CallError::Workflow(WorkflowError::SlabPlainBinding {
                    parameter: format!("port {ordinal}"),
                }));
            }
            if uses.records && bound.records.is_none() {
                return Err(CallError::Workflow(WorkflowError::NativePortMismatch {
                    port: ordinal,
                }));
            }
            plan.check_binding(ordinal, &bound.tensor)
                .map_err(CallError::Workflow)?;
        }
        Ok(())
    }

    /// The host heap this binding holds, at its vectors' capacities. The
    /// plan it binds is shared and is its sealer's.
    pub fn host_heap(&self) -> HostHeap {
        let mut heap = HostHeap::default();
        heap.hold_vec(&self.fixed.inputs);
        heap.hold_vec(&self.fixed.fixed);
        heap.hold_vec(&self.fixed.timelines);
        heap
    }
}

/// The host heap of the bindings of a plan of `ports` ports and
/// `timelines` timeline nodes (`NativeGraphPlan::bindings`).
pub fn bindings_heap(ports: usize, timelines: usize) -> HostHeap {
    use std::mem::size_of;
    let mut heap = HostHeap::default();
    heap.hold(ports, size_of::<Option<BoundPort>>());
    heap.hold(ports, size_of::<bool>());
    heap.hold(timelines, size_of::<Option<TimelineBinding>>());
    heap
}

/// A finite family of sealed exact-shape graphs sharing one reusable scratch
/// arena per execution slot. Activating a class borrows the family slot
/// exclusively; two classes cannot use the same arena concurrently.
pub struct NativeGraphFamily {
    plans: Vec<Arc<NativeGraphPlan>>,
    /// O(1) lookup from `plan.identity` to its index in `plans`.
    plan_index: std::collections::HashMap<u64, usize>,
    device: Arc<DeviceInner>,
    workspace_bytes: u64,
    /// The largest sync region of its plans: each slot's own.
    sync_bytes: u64,
    output_bytes: u64,
    upload_bytes: u64,
    /// Its layouts' graphs and its share of its device's graph budget,
    /// which its live slots hold ([`super::FamilyGraphs`]).
    graphs: Arc<super::FamilyGraphs>,
    /// Its layouts.
    layouts: usize,
    /// Each layout its decode launches run, with the most runs of it any
    /// one of them makes, graphed only ([`Self::record_decode`]).
    decode_layouts: Vec<(u64, usize)>,
    /// What each launch's runs replay, by launch, in the order given:
    /// each run's layout's graph (`GraphFamilyCensus`).
    launch_graphs: Vec<GraphCensus>,
}

/// What a family's graphs are made of, for a load's report: its layouts
/// and what each launch's runs replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphFamilyCensus {
    pub layouts: usize,
    pub launches: Vec<GraphCensus>,
}

impl NativeGraphFamily {
    /// A family of `plans` whose launch is one run of one of them, the
    /// first `decodes` those a decode step may make, kept live for each
    /// launch in flight ([`Self::record_decode`]).
    pub fn new(plans: &[Arc<NativeGraphPlan>], decodes: usize) -> Result<Self, WorkflowError> {
        let launches = plans.iter().map(|plan| vec![plan.clone()]).collect::<Vec<_>>();
        Self::build(plans, &launches, decodes, &[], true)
    }

    /// A family of `plans` whose launches each make the runs of one of
    /// `launches`, by plan, a plan once for each of its runs, the first
    /// `decodes` the launches a decode step may make, whose graphs are kept
    /// live for each launch in flight ([`Self::record_decode`]) and which
    /// every launch in flight beside another may be. Its plans of one
    /// layout share one graph (`super::LayoutForms`): on CUDA a node for
    /// each launch any of them makes, each run enabling its own; elsewhere
    /// their own graphs. Every graph is recorded as a run first needs one,
    /// within what its live slots hold of the device's graph budget
    /// ([`Self::graphs`]). A chain of `k + 2` launches, all in one
    /// submission, further runs `chains[k]`, each plan its count of runs,
    /// beyond each launch's own runs: on a backend where one graph serves one run of its shape a
    /// submission (`BackendName::graphs_update_in_flight`), each a graph of
    /// its own; elsewhere the launches' graphs serve them.
    pub fn with_launches(
        plans: &[Arc<NativeGraphPlan>],
        launches: &[Vec<Arc<NativeGraphPlan>>],
        decodes: usize,
        chains: &[Vec<(Arc<NativeGraphPlan>, u64)>],
    ) -> Result<Self, WorkflowError> {
        Self::build(plans, launches, decodes, chains, false)
    }

    fn build(
        plans: &[Arc<NativeGraphPlan>],
        launches: &[Vec<Arc<NativeGraphPlan>>],
        decodes: usize,
        chains: &[Vec<(Arc<NativeGraphPlan>, u64)>],
        serial: bool,
    ) -> Result<Self, WorkflowError> {
        let first = plans.first().ok_or(WorkflowError::Empty)?;
        assert!(decodes <= launches.len(), "a family's decode launches are among its launches");
        assert!(
            launches[..decodes].iter().flatten().all(|plan| plan.graphed()),
            "a family's decode launches always replay graphs"
        );
        if plans
            .iter()
            .any(|plan| !Arc::ptr_eq(&plan.device, &first.device))
        {
            return Err(WorkflowError::NativeGraphSlotMismatch);
        }
        // Every plan runs in some launch, else the graphs its runs record
        // would lie outside what the family holds.
        let members = plans.iter().map(Arc::as_ptr).collect::<std::collections::HashSet<_>>();
        let launched = launches.iter().flatten().map(Arc::as_ptr).collect::<std::collections::HashSet<_>>();
        assert!(launched.is_subset(&members), "a family's launches run its plans");
        assert_eq!(launched.len(), members.len(), "every plan of a family runs in one of its launches");

        // Group plans by `(layout, graphed)` first to compute each layout's
        // budget limits (max pinned runs in any decode launch, max runs in any
        // launch). Launched plans (`!plan.graphed()`) stay separate from
        // graphed plans so `record_layout` never sees a launched plan.
        let mut layout_index = std::collections::HashMap::<(u64, bool), usize>::new();
        let mut raw_layouts = Vec::<Vec<Arc<NativeGraphPlan>>>::new();
        for plan in plans {
            let index = *layout_index
                .entry((plan.shape.layout, plan.graphed()))
                .or_insert_with(|| {
                    raw_layouts.push(Vec::new());
                    raw_layouts.len() - 1
                });
            raw_layouts[index].push(plan.clone());
        }
        let layout_count = raw_layouts.len();
        let graphed_layout_count = raw_layouts.iter().filter(|plans| plans[0].graphed()).count();
        let mut layout_pinned_limit = vec![0u64; layout_count];
        let mut layout_runs_limit = vec![0u64; layout_count];
        for (launch_idx, runs) in launches.iter().enumerate() {
            let mut counts = vec![0u64; layout_count];
            for plan in runs.iter().filter(|plan| plan.graphed()) {
                counts[layout_index[&(plan.shape.layout, true)]] += 1;
            }
            for (li, count) in counts.into_iter().enumerate() {
                layout_runs_limit[li] = layout_runs_limit[li].max(count);
                if launch_idx < decodes {
                    layout_pinned_limit[li] = layout_pinned_limit[li].max(count);
                }
            }
        }

        // Partition each layout's plans by exact `plan.shape.structure` so
        // plans with distinct launch bitmasks do not bloat one another with
        // disabled alternate-form nodes. Greedily merge sub-groups only when
        // keeping them separate would exceed the layout's unsplit graph budget.
        let mut layouts = Vec::<super::LayoutGraph>::new();
        let mut plan_group = std::collections::HashMap::<u64, usize>::new();
        for (li, layout_plans) in raw_layouts.into_iter().enumerate() {
            let calls = layout_plans[0].shape.structure.len();
            assert!(
                layout_plans.iter().all(|plan| plan.shape.structure.len() == calls),
                "a layout's plans make launches of the same calls"
            );
            // On CUDA a graph holds its run's timeline nodes, so they are
            // part of the form one graph of the layout serves.
            assert!(
                super::backend_name(&first.device.kind) != BackendName::Cuda
                    || !layout_plans[0].graphed()
                    || layout_plans.iter().all(|plan| plan.topology.timelines == layout_plans[0].topology.timelines),
                "a layout's plans hold the same timeline nodes"
            );

            struct SubGroup {
                graphed: bool,
                plans: Vec<Arc<NativeGraphPlan>>,
                form: Vec<u64>,
                counts: Vec<u64>,
                pinned_runs: u64,
                runs: u64,
            }

            let mut groups = Vec::<SubGroup>::new();
            let mut by_structure = std::collections::HashMap::<(bool, &[u64]), usize>::new();
            for plan in &layout_plans {
                let graphed = plan.graphed();
                let gi = *by_structure
                    .entry((graphed, plan.shape.structure.as_slice()))
                    .or_insert_with(|| {
                        groups.push(SubGroup {
                            graphed,
                            plans: Vec::new(),
                            form: plan.shape.structure.clone(),
                            counts: vec![0; launches.len()],
                            pinned_runs: 0,
                            runs: 0,
                        });
                        groups.len() - 1
                    });
                groups[gi].plans.push(plan.clone());
            }

            if groups.len() > 1 {
                let mut local_group = std::collections::HashMap::<u64, usize>::new();
                for (gi, group) in groups.iter().enumerate() {
                    for plan in &group.plans {
                        local_group.insert(plan.identity, gi);
                    }
                }
                for (launch_idx, runs) in launches.iter().enumerate() {
                    for plan in runs.iter().filter(|plan| plan.graphed()) {
                        if let Some(&gi) = local_group.get(&plan.identity) {
                            groups[gi].counts[launch_idx] += 1;
                        }
                    }
                }
                for group in &mut groups {
                    group.runs = group.counts.iter().copied().max().unwrap_or(0);
                    group.pinned_runs = group.counts[..decodes].iter().copied().max().unwrap_or(0);
                }

                let pinned_limit = layout_pinned_limit[li];
                let runs_limit = layout_runs_limit[li];
                loop {
                    let sum_pinned: u64 = groups.iter().map(|g| g.pinned_runs).sum();
                    let sum_runs: u64 = groups.iter().map(|g| g.runs).sum();
                    if sum_pinned <= pinned_limit && sum_runs <= runs_limit {
                        break;
                    }
                    // Pick the pair whose merge most reduces the budget excess,
                    // breaking ties by smallest dead-node bloat.
                    let mut best: Option<(usize, usize, u64, u64)> = None;
                    for a in 0..groups.len() {
                        if !groups[a].graphed {
                            continue;
                        }
                        for b in (a + 1)..groups.len() {
                            if !groups[b].graphed {
                                continue;
                            }
                            let mut merged_pinned = 0u64;
                            let mut merged_runs = 0u64;
                            for (idx, (&ca, &cb)) in groups[a].counts.iter().zip(&groups[b].counts).enumerate() {
                                let c = ca + cb;
                                merged_runs = merged_runs.max(c);
                                if idx < decodes {
                                    merged_pinned = merged_pinned.max(c);
                                }
                            }
                            let saved_pinned = (groups[a].pinned_runs + groups[b].pinned_runs).saturating_sub(merged_pinned);
                            let saved_runs = (groups[a].runs + groups[b].runs).saturating_sub(merged_runs);
                            let excess_before = sum_pinned.saturating_sub(pinned_limit) + sum_runs.saturating_sub(runs_limit);
                            let excess_after = sum_pinned.saturating_sub(saved_pinned).saturating_sub(pinned_limit)
                                + sum_runs.saturating_sub(saved_runs).saturating_sub(runs_limit);
                            let reduction = excess_before.saturating_sub(excess_after);
                            if reduction == 0 {
                                continue;
                            }
                            let bloat: u64 = groups[a]
                                .form
                                .iter()
                                .zip(&groups[b].form)
                                .map(|(&fa, &fb)| u64::from((fa ^ fb).count_ones()))
                                .sum();
                            if best.is_none_or(|(_, _, best_red, best_bloat)| {
                                reduction > best_red || (reduction == best_red && bloat < best_bloat)
                            }) {
                                best = Some((a, b, reduction, bloat));
                            }
                        }
                    }
                    let (a, b, _, _) = best.expect("merging sub-groups of one layout always reduces excess");
                    let merged = groups.swap_remove(b);
                    let target = &mut groups[a];
                    target.plans.extend(merged.plans);
                    for (fa, fb) in target.form.iter_mut().zip(&merged.form) {
                        *fa |= *fb;
                    }
                    for (ca, cb) in target.counts.iter_mut().zip(&merged.counts) {
                        *ca += *cb;
                    }
                    target.runs = target.counts.iter().copied().max().unwrap_or(0);
                    target.pinned_runs = target.counts[..decodes].iter().copied().max().unwrap_or(0);
                }
            }

            for group in groups {
                let gi = layouts.len();
                for plan in &group.plans {
                    plan_group.insert(plan.identity, gi);
                }
                layouts.push(super::LayoutGraph {
                    plans: group.plans,
                    form: group.form.into(),
                });
            }
        }

        let graph_of = |plan: &Arc<NativeGraphPlan>| plan.run_graphs(&layouts[plan_group[&plan.identity]].form);
        let launch_graphs = launches
            .iter()
            .map(|runs| runs.iter().try_fold(GraphCensus::default(), |census, plan| census.plus(graph_of(plan))))
            .collect::<Option<Vec<_>>>()
            .expect("a family's graph census fits u64");
        // Of each group, its largest plan's graph (every plan of a layout
        // runs in some launch), and the most runs of it any one decode
        // launch, and any one launch, makes.
        let mut graphed = vec![LaunchedGraph { graph: GraphCensus::default(), pinned_runs: 0, runs: 0 }; layouts.len()];
        for (index, runs) in launches.iter().enumerate() {
            let mut counts = vec![0u64; layouts.len()];
            for plan in runs.iter().filter(|plan| plan.graphed()) {
                let group = plan_group[&plan.identity];
                counts[group] += 1;
                graphed[group].graph = graphed[group].graph.most(plan.run_graphs(&layouts[group].form));
            }
            for (graphed, count) in graphed.iter_mut().zip(counts) {
                graphed.runs = graphed.runs.max(count);
                if index < decodes {
                    graphed.pinned_runs = graphed.pinned_runs.max(count);
                }
            }
        }
        let chained = match super::backend_name(&first.device.kind).graphs_update_in_flight() {
            true => Vec::new(),
            false => chains
                .iter()
                .map(|runs| runs.iter().try_fold(GraphCensus::default(), |census, (plan, count)| census.plus(graph_of(plan).times(*count)?)))
                .collect::<Option<Vec<_>>>()
                .expect("a family's graph census fits u64"),
        };
        let decode_layouts = layouts
            .iter()
            .zip(&graphed)
            .filter(|(_, graphed)| graphed.pinned_runs > 0)
            .map(|(graphs, graphed)| (graphs.plans[0].identity, graphed.pinned_runs as usize))
            .collect::<Vec<_>>();
        let graphs = if serial {
            LaunchGraphs::of_serial(graphed)
        } else {
            LaunchGraphs::of(graphed, chained)
        }
        .expect("a family's graph census fits u64");
        let count = graphed_layout_count;
        let layouts = super::LayoutForms::new(layouts.into_iter().flat_map(|graph| {
            let graph = Arc::new(graph);
            graph.plans.iter().map(|plan| (plan.identity, graph.clone())).collect::<Vec<_>>()
        }));
        let plan_index = plans
            .iter()
            .enumerate()
            .map(|(idx, plan)| (plan.identity, idx))
            .collect();
        Ok(Self {
            graphs: super::FamilyGraphs::new(&first.device, layouts, graphs),
            layouts: count,
            decode_layouts,
            launch_graphs,
            plans: plans.to_vec(),
            plan_index,
            device: first.device.clone(),
            workspace_bytes: plans
                .iter()
                .map(|plan| plan.scratch_bytes)
                .max()
                .unwrap_or(0),
            sync_bytes: plans.iter().map(|plan| plan.sync_bytes).max().unwrap_or(0),
            output_bytes: plans
                .iter()
                .map(|plan| plan.output_bytes)
                .max()
                .unwrap_or(0),
            upload_bytes: plans
                .iter()
                .map(|plan| plan.upload_bytes)
                .max()
                .unwrap_or(0),
        })
    }

    /// The most input bytes one of the family's runs writes: an upload
    /// region that holds any of its runs' input.
    pub fn upload_bytes(&self) -> u64 {
        self.upload_bytes
    }

    /// Whether upload regions on this family's device mirror pinned host storage
    /// (`Contract::Upload`) into device-local VRAM (`Contract::DeviceOnly`).
    pub fn mirrors_upload(&self) -> bool {
        self.device.mirrors_upload_to_device()
    }

    /// Per-contract runtime footprint of allocating `regions` for one slot of
    /// this family (`UploadRegionFootprint::of`).
    pub fn upload_footprint(&self, regions: &[u64]) -> Option<UploadRegionFootprint> {
        UploadRegionFootprint::of(regions, self.mirrors_upload())
    }

    pub fn workspace_bytes(&self) -> u64 {
        self.workspace_bytes
    }

    /// The bytes of each slot's own sync region, which every run of the
    /// slot uses and no other slot's does.
    pub fn sync_bytes(&self) -> u64 {
        self.sync_bytes
    }

    /// The largest liveness floor of the family's plans: the workspace no
    /// placement of them fits in less than.
    pub fn workspace_floor_bytes(&self) -> u64 {
        self.plans
            .iter()
            .map(|plan| plan.scratch_floor_bytes)
            .max()
            .unwrap_or(0)
    }

    pub fn output_bytes(&self) -> u64 {
        self.output_bytes
    }

    /// What its plans' graphs cost serving so far: graphs recorded and
    /// replays that updated them (`Device::graph_replays`), this family's
    /// alone of what its device counts.
    pub fn graph_replays(&self) -> super::GraphReplays {
        let backend = super::backend_name(&self.device.kind);
        let mut keyed = self.plans.iter().map(|plan| plan.shape.keyed(backend)).collect::<Vec<_>>();
        keyed.sort_unstable();
        keyed.dedup();
        keyed.into_iter().fold(super::GraphReplays::default(), |counts, keyed| {
            counts.plus(self.device.native.plan_graph_replays(keyed))
        })
    }

    /// What it pins for each launch in flight and the union of its
    /// launches' graphs, which its live slots, each a launch in flight,
    /// hold of its device's graph budget
    /// (`LaunchGraphs::held`).
    pub fn graphs(&self) -> LaunchGraphs {
        self.graphs.launches()
    }

    /// Whether [`Self::record_decode`] records its decode launches' graphs
    /// ahead of their first use: CUDA's only. Elsewhere (Vulkan, Metal) a
    /// graph is recorded at its shape's first use, a bank shrink's step
    /// included, as any new shape's.
    pub fn records_decode_ahead(&self) -> bool {
        self.cuda().is_some()
    }

    /// The CUDA device its graphs are recorded on, none elsewhere.
    fn cuda(&self) -> Option<&Arc<crate::backends::CudaOpened>> {
        match &self.device.kind {
            crate::backends::OpenedKind::Cuda(opened) => Some(opened),
            _ => None,
        }
    }

    /// Record, ahead of them, every graph its decode launches in flight
    /// replay that is not kept: on CUDA each layout's graphs for the most
    /// runs of it any of its decode launches makes, for each live slot (a
    /// launch in flight, as `LaunchGraphs::held` holds them), once the
    /// device's queued work has drained where one is to be recorded, and
    /// kept while those slots live, whatever other graphs a submission
    /// releases (`graph_replays::Pinned`), so a step of it records none, a
    /// bank shrink's step included; elsewhere a
    /// graph is recorded at its shape's first use with no wait, and this
    /// records nothing. Recording allocates nothing of the device's ledger
    /// (its word nodes name the device's placeholder word), and memory the
    /// driver refuses it is a capacity refusal.
    pub fn record_decode(&self) -> Result<(), TensorError> {
        let Some(opened) = self.cuda() else {
            return Ok(());
        };
        // The drain and the recordings under one guard, the submission
        // order lock, so nothing is queued between them (`cuda::record_run`).
        let _order = self.device.native.order.lock().expect("native submission order lock is never poisoned");
        let replays = &self.device.native.cuda_replays;
        for &(layout, count) in &self.decode_layouts {
            let graph = self.graphs.layout(layout);
            let key = over_placeholders(&graph, |_, runs, _| super::cuda::run_key(runs)).map_err(TensorError::Execution)?;
            let retained: Arc<dyn std::any::Any + Send + Sync> = Arc::new(graph.plans.clone());
            replays
                .ensure(&key, count, self.graphs.flights(), self.device.native.graph_budget(), &retained, || opened.service().drain(), || {
                    let (recorded, graph) = record_layout(&graph)?;
                    assert_eq!(recorded, key, "a layout's graph is of its key");
                    Ok(graph)
                })
                .map_err(TensorError::Execution)?;
        }
        Ok(())
    }

    /// Cap how many live slots of this family are decode-capable (floor)
    /// flights that pin decode graphs; slots beyond `flights` serve prefill
    /// chains only and never run decode (`LaunchGraphs::held_with_decode`).
    pub fn cap_decode_flights(&self, flights: usize) -> Result<(), TensorError> {
        self.graphs
            .cap_decode_flights(flights as u64)
            .map_err(TensorError::Execution)
    }

    /// Best-effort resize of decode-class copies pinned per decode-capable
    /// flight on CUDA when multiple decode plans share a layout (e.g., `M=4`
    /// and `M=8` verify classes). No-op returning `false` when unnecessary or
    /// when VRAM headroom does not cover the extra graph hold.
    pub fn try_set_decode_copies(&self, copies: usize) -> bool {
        if self.cuda().is_none() {
            return false;
        }
        if copies <= 1 {
            return self.graphs.try_set_decode_copies(1);
        }
        let has_shared_decode = self
            .decode_layouts
            .iter()
            .any(|&(layout, _)| self.graphs.layout(layout).plans.len() > 1);
        if !has_shared_decode {
            return false;
        }
        self.graphs.try_set_decode_copies(copies as u64)
    }

    /// What its graphs are made of ([`GraphFamilyCensus`]).
    pub fn census(&self) -> GraphFamilyCensus {
        GraphFamilyCensus { layouts: self.layouts, launches: self.launch_graphs.clone() }
    }

    /// A slot's share of its device's graph budget ([`super::SlotGraphs`]).
    fn slot_hold(&self) -> Result<Arc<super::SlotGraphs>, TensorError> {
        self.graphs.slot().map_err(TensorError::Execution)
    }

    /// A slot of outputs in device storage, allocated through `charges`.
    pub fn new_output_slot(self: &Arc<Self>, charges: &Charges) -> Result<NativeGraphFamilyOutputSlot, TensorError> {
        self.output_slot_of(charges, |charges, bytes| charges.allocate(bytes, BUFFER_ALIGNMENT))
    }

    /// A slot of outputs the host reads as they complete (`Contract::Shared`):
    /// a host read of them lands in host-mapped memory, with no copy queued
    /// behind device work a later run has queued. Allocated through
    /// `charges`.
    pub fn new_host_output_slot(self: &Arc<Self>, charges: &Charges) -> Result<NativeGraphFamilyOutputSlot, TensorError> {
        self.output_slot_of(charges, |charges, bytes| {
            charges.allocate_mapped(seismic_topology::Contract::Shared, bytes, BUFFER_ALIGNMENT)
        })
    }

    /// # Panics
    /// Where `charges` are of another device than the family's.
    fn output_slot_of(
        self: &Arc<Self>,
        charges: &Charges,
        allocate: impl FnOnce(&Charges, u64) -> Result<Arc<Allocation>, seismic_compiler::errors::ExecutionError>,
    ) -> Result<NativeGraphFamilyOutputSlot, TensorError> {
        charges.of_device(&self.device);
        let arena = match self.output_bytes {
            0 => None,
            bytes => Some(allocate(charges, bytes)?),
        };
        Ok(NativeGraphFamilyOutputSlot {
            family: self.clone(),
            arena,
        })
    }

    /// A slot with its own scratch arena and upload regions of `regions`
    /// bytes each, all allocated here: one region per graph run that writes
    /// input the slot's owner keeps in flight at once, holding that run's
    /// input (a run whose plan writes none takes none). A family whose
    /// plans write no input allocates none. The slot holds the family's
    /// share of its device's graph budget ([`Self::launch`]). Its storage
    /// is allocated through `charges`.
    ///
    /// # Panics
    /// Where `charges` are of another device than the family's.
    pub fn new_slot(
        self: &Arc<Self>,
        charges: &Charges,
        regions: &[u64],
    ) -> Result<NativeGraphFamilySlot, TensorError> {
        charges.of_device(&self.device);
        let scratch = zeroed_region(charges, self.workspace_bytes)?;
        Ok(NativeGraphFamilySlot {
            family: self.clone(),
            workspace_records: self.workspace_record_tables(charges, scratch.as_ref(), self.workspace_bytes)?,
            scratch,
            scratch_bytes: self.workspace_bytes,
            sync: zeroed_region(charges, self.sync_bytes)?,
            uploads: self.upload_regions(charges, regions)?,
            preferred_upload: vec![Vec::new(); self.plans.len()],
            preferred_shared_upload: None,
            lent_locals: Vec::new(),
            hold: self.slot_hold()?,
        })
    }

    /// A slot whose workspace is the shared `arena`, with a sync region and
    /// upload regions of `regions` bytes each of its own ([`Self::new_slot`]).
    /// The arena must hold this family's workspace, and no plan of the
    /// family may keep a value in workspace between runs: a prewritten port
    /// is refused, since another family's graph rewrites the arena before
    /// this family's next run. What the slot allocates of its own is
    /// allocated through `charges`.
    ///
    /// # Panics
    /// Where `charges` are of another device than the family's.
    pub fn new_slot_in(
        self: &Arc<Self>,
        charges: &Charges,
        arena: &NativeExecutionArena,
        regions: &[u64],
    ) -> Result<NativeGraphFamilySlot, WorkflowError> {
        self.new_slot_in_bounded(charges, arena, regions, self.workspace_bytes)
    }

    /// Like [`Self::new_slot_in`], but requires `arena` to cover only plans up
    /// to `workspace_limit` bytes; larger plans in the family must be activated
    /// against an elastic [`NativeGraphArena`] via
    /// [`NativeGraphFamilySlot::activate_in`].
    pub fn new_slot_in_bounded(
        self: &Arc<Self>,
        charges: &Charges,
        arena: &NativeExecutionArena,
        regions: &[u64],
        workspace_limit: u64,
    ) -> Result<NativeGraphFamilySlot, WorkflowError> {
        charges.of_device(&self.device);
        if !Arc::ptr_eq(&arena.device, &self.device) {
            return Err(WorkflowError::NativeGraphSlotMismatch);
        }
        if workspace_limit > arena.bytes {
            return Err(WorkflowError::NativeArenaTooSmall {
                required: workspace_limit,
                capacity: arena.bytes,
            });
        }
        if self
            .plans
            .iter()
            .any(|plan| plan.topology.ports.iter().any(|port| port.prewritten))
        {
            return Err(WorkflowError::NativeArenaPrewrittenPort);
        }
        let scratch = (workspace_limit != 0)
            .then(|| arena.allocation.clone())
            .flatten();
        let scratch_bytes = if scratch.is_some() { arena.bytes } else { 0 };
        Ok(NativeGraphFamilySlot {
            family: self.clone(),
            workspace_records: self
                .workspace_record_tables(charges, scratch.as_ref(), scratch_bytes)
                .map_err(WorkflowError::TensorView)?,
            scratch,
            scratch_bytes,
            sync: zeroed_region(charges, self.sync_bytes).map_err(WorkflowError::TensorView)?,
            uploads: self
                .upload_regions(charges, regions)
                .map_err(WorkflowError::TensorView)?,
            preferred_upload: vec![Vec::new(); self.plans.len()],
            preferred_shared_upload: None,
            lent_locals: Vec::new(),
            hold: self.slot_hold().map_err(WorkflowError::TensorView)?,
        })
    }

    /// Allocate a standalone workspace arena of `bytes` bound to this family
    /// (with workspace record tables prebuilt for every plan fitting in
    /// `bytes`), for elastic activation via
    /// [`NativeGraphFamilySlot::activate_in`].
    pub fn new_arena(
        self: &Arc<Self>,
        charges: &Charges,
        bytes: u64,
    ) -> Result<NativeGraphArena, WorkflowError> {
        charges.of_device(&self.device);
        if self
            .plans
            .iter()
            .any(|plan| plan.topology.ports.iter().any(|port| port.prewritten))
        {
            return Err(WorkflowError::NativeArenaPrewrittenPort);
        }
        let arena = NativeExecutionArena::new(charges, bytes).map_err(WorkflowError::TensorView)?;
        let workspace_records = self
            .workspace_record_tables(charges, arena.allocation.as_ref(), bytes)
            .map_err(WorkflowError::TensorView)?;
        Ok(NativeGraphArena {
            family: self.clone(),
            workspace_records,
            arena,
        })
    }

    /// Each family plan's workspace record table over `scratch`, in plan order,
    /// skipping plans whose workspace exceeds `limit`.
    fn workspace_record_tables(
        &self,
        charges: &Charges,
        scratch: Option<&Arc<Allocation>>,
        limit: u64,
    ) -> Result<Vec<Option<Arc<Allocation>>>, TensorError> {
        self.plans
            .iter()
            .map(|plan| {
                if plan.workspace_bytes() > limit {
                    return Ok(None);
                }
                scratch
                    .map(|scratch| plan.workspace_record_table(charges, scratch))
                    .transpose()
                    .map(Option::flatten)
            })
            .collect()
    }

    fn upload_regions(&self, charges: &Charges, regions: &[u64]) -> Result<Vec<UploadRegion>, TensorError> {
        regions
            .iter()
            .copied()
            .filter(|&bytes| bytes > 0)
            .map(|bytes| Ok(UploadRegion::allocate(charges, bytes)?))
            .collect()
    }
}

/// Runtime byte footprint of allocating graph upload regions across storage
/// contracts, matching [`UploadRegion::allocate`]: pinned host storage
/// (`Contract::Upload`) always, plus a device-local VRAM mirror
/// (`Contract::DeviceOnly`) when `mirrors_upload` is true (discrete CUDA GPUs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadRegionFootprint {
    /// Bytes allocated under `Contract::Upload` (pinned host storage on CUDA).
    pub upload: u64,
    /// Bytes allocated under `Contract::DeviceOnly` (VRAM mirror on discrete CUDA; 0 otherwise).
    pub device: u64,
}

impl UploadRegionFootprint {
    /// Exact per-contract runtime footprint of allocating `regions` under
    /// `mirrors_upload`. Zero-byte entries allocate neither side.
    pub fn of(regions: &[u64], mirrors_upload: bool) -> Option<Self> {
        let upload = regions
            .iter()
            .copied()
            .filter(|&bytes| bytes > 0)
            .try_fold(0u64, u64::checked_add)?;
        let device = if mirrors_upload { upload } else { 0 };
        Some(Self { upload, device })
    }

    /// Total bytes across both contracts (`upload + device`), matching
    /// `UploadRegion::release`.
    pub fn checked_total(self) -> Option<u64> {
        self.upload.checked_add(self.device)
    }
}

/// One graph upload region: pinned host storage (`Contract::Upload`) the host
/// writes in place and reads launch-condition words from, paired on discrete
/// GPUs with a device-local VRAM mirror (`Contract::DeviceOnly`) that GPU
/// kernels bind so reads are L1/L2-cached instead of traversing PCIe uncached.
#[derive(Clone)]
struct UploadRegion {
    host: Arc<Allocation>,
    device: Option<Arc<Allocation>>,
}

impl UploadRegion {
    fn allocate(charges: &Charges, bytes: u64) -> Result<Self, ExecutionError> {
        Self::allocate_with_mirror(charges, bytes, charges.device().mirrors_upload_to_device())
    }

    fn allocate_with_mirror(charges: &Charges, bytes: u64, mirror: bool) -> Result<Self, ExecutionError> {
        let host = charges.allocate_mapped(seismic_topology::Contract::Upload, bytes, BUFFER_ALIGNMENT)?;
        let device = if mirror {
            Some(charges.allocate(bytes, BUFFER_ALIGNMENT)?)
        } else {
            None
        };
        Ok(Self { host, device })
    }

    fn bytes(&self) -> u64 {
        self.host.bytes()
    }

    /// Storage GPU kernels bind and hazard-track for `Region::Upload`.
    fn kernel_allocation(&self) -> &Arc<Allocation> {
        self.device.as_ref().unwrap_or(&self.host)
    }

    /// Whether no run or view currently holds either side of this region.
    fn is_handle_idle(&self) -> bool {
        Arc::strong_count(&self.host) == 1
            && self.device.as_ref().is_none_or(|dev| Arc::strong_count(dev) == 1)
    }

    /// Whether no submitted device work still reads or writes either side of
    /// this region.
    fn is_device_idle(&self) -> bool {
        self.host.device_idle() && self.device.as_ref().is_none_or(|dev| dev.device_idle())
    }

    /// Whether no run, view, or pending device work currently holds either
    /// side of this region.
    fn is_idle(&self) -> bool {
        self.is_handle_idle() && self.is_device_idle()
    }

    /// Wait until any pending device work (such as an async H2D mirror copy
    /// whose returned views were dropped before graph submission) completes.
    fn wait_device_idle(&self) {
        self.host.last_device_uses().retire();
        if let Some(dev) = &self.device {
            dev.last_device_uses().retire();
        }
    }

    fn assert_device_idle(&self) {
        assert!(
            self.is_device_idle(),
            "an upload region no run holds was released by its last run's completion"
        );
    }

    fn release(self) -> u64 {
        released(self.host) + self.device.map_or(0, released)
    }
}

/// One device's graph workspace, shared by every family slot created in it.
/// A device executes one submission at a time, in submission order, and a
/// graph's workspace holds only the values of its own run, so graphs bound
/// to one arena never use it at once: the device needs one workspace the
/// size of its largest family's, whatever the families and launches in
/// flight. Sync scratch, which must be zero when a launch starts, is never
/// in it: each slot holds its own sync region.
#[derive(Clone)]
pub struct NativeExecutionArena {
    device: Arc<DeviceInner>,
    allocation: Option<Arc<Allocation>>,
    bytes: u64,
}

impl NativeExecutionArena {
    /// An arena of `bytes`, allocated through `charges`.
    pub fn new(charges: &Charges, bytes: u64) -> Result<Self, TensorError> {
        let allocation = zeroed_region(charges, bytes)?;
        Ok(Self {
            device: charges.device().clone(),
            allocation,
            bytes,
        })
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// What the arena is charged: its bytes, and the record tables graph
    /// slots formed over it while they live
    /// (`NativeGraphPlan::workspace_record_table`).
    pub fn charged_bytes(&self) -> u64 {
        self.allocation.as_ref().map_or(0, |allocation| allocation.charged_bytes())
    }
}

/// A zeroed region of `bytes` through `charges`; none where it holds
/// nothing.
fn zeroed_region(charges: &Charges, bytes: u64) -> Result<Option<Arc<Allocation>>, TensorError> {
    Ok(match bytes {
        0 => None,
        bytes => Some(charges.allocate_zeroed(bytes, BUFFER_ALIGNMENT)?),
    })
}

/// Release `allocation` where its holder alone held it: the bytes it was
/// charged, its record tables included; none where another holder shares it,
/// which releases it with its own.
fn released(allocation: Arc<Allocation>) -> u64 {
    Arc::try_unwrap(allocation).map_or(0, |allocation| allocation.charged_bytes())
}

pub struct NativeGraphFamilyOutputSlot {
    family: Arc<NativeGraphFamily>,
    arena: Option<Arc<Allocation>>,
}

impl NativeGraphFamilyOutputSlot {
    /// Release the slot's arena: the bytes the device is no longer
    /// charged, those of an arena it alone held ([`released`]).
    pub fn release(self) -> u64 {
        self.arena.map_or(0, released)
    }

    pub fn activate(
        self,
        plan: &Arc<NativeGraphPlan>,
    ) -> Result<NativeGraphOutputs, WorkflowError> {
        let valid = self
            .family
            .plan_index
            .get(&plan.identity)
            .is_some_and(|&idx| Arc::ptr_eq(&self.family.plans[idx], plan));
        if !valid {
            return Err(WorkflowError::NativeGraphSlotMismatch);
        }
        Ok(plan.outputs_from_arena(self.arena, Some(self.family)))
    }
}

/// A standalone workspace arena bound to one [`NativeGraphFamily`], holding
/// prebuilt workspace record tables for every plan that fits in `arena.bytes()`.
/// Used by elastic callers (such as multi-launch prefill passes) that allocate
/// a larger workspace on demand and release it when idle.
pub struct NativeGraphArena {
    family: Arc<NativeGraphFamily>,
    workspace_records: Vec<Option<Arc<Allocation>>>,
    arena: NativeExecutionArena,
}

impl NativeGraphArena {
    pub fn bytes(&self) -> u64 {
        self.arena.bytes()
    }

    pub fn charged_bytes(&self) -> u64 {
        self.arena.charged_bytes()
    }
}

pub struct NativeGraphFamilySlot {
    family: Arc<NativeGraphFamily>,
    scratch: Option<Arc<Allocation>>,
    scratch_bytes: u64,
    /// Its own sync region ([`NativeGraphFamily::sync_bytes`]).
    sync: Option<Arc<Allocation>>,
    /// Each family plan's workspace record table over `scratch`, in plan
    /// order ([`NativeGraphPlan::workspace_record_table`]).
    workspace_records: Vec<Option<Arc<Allocation>>>,
    /// Upload regions, fixed when the slot was created: one for each run its
    /// launch writes input for. Activation takes one no run or view of the
    /// launch holds, idle by construction ([`idle_upload`]).
    uploads: Vec<UploadRegion>,
    /// Upload region indices previously taken by each family plan (indexed by
    /// member ordinal in `family.plans`), kept in occurrence order as a
    /// tie-breaker among equal-sized smallest free regions so optional runs
    /// and multi-block shared plans never shift or cyclically rotate upload
    /// pointers across steps.
    preferred_upload: Vec<Vec<usize>>,
    /// Last upload region index taken by [`Self::upload`] (shared launch
    /// control uploads).
    preferred_shared_upload: Option<usize>,
    lent_locals: Vec<Weak<TensorInner>>,
    /// A launch's graphs in the device's graph budget, held by every run
    /// queued from the slot while it lives.
    hold: Arc<super::SlotGraphs>,
}

impl NativeGraphFamilySlot {
    /// Release the slot's storage, its record tables and uploads before the
    /// scratch they address, then its graph hold: the bytes the device is no
    /// longer charged, those of each allocation it alone held
    /// ([`released`]) and what its family's graph hold shrank by
    /// ([`super::SlotGraphs::release`]).
    pub fn release(self) -> u64 {
        let Self {
            scratch,
            sync,
            workspace_records,
            uploads,
            preferred_upload: _,
            preferred_shared_upload: _,
            hold,
            ..
        } = self;
        let charged: u64 = workspace_records
            .into_iter()
            .flatten()
            .chain(scratch)
            .chain(sync)
            .map(released)
            .chain(uploads.into_iter().map(UploadRegion::release))
            .sum();
        charged + super::SlotGraphs::release(hold)
    }

    pub fn activate(
        &mut self,
        plan: &Arc<NativeGraphPlan>,
    ) -> Result<NativeGraphFamilyActive<'_>, WorkflowError> {
        if plan.workspace_bytes() > self.scratch_bytes {
            return Err(WorkflowError::NativeArenaTooSmall {
                required: plan.workspace_bytes(),
                capacity: self.scratch_bytes,
            });
        }
        let workspace = self.scratch.clone();
        self.activate_with_workspace(plan, workspace, |slot, member| slot.workspace_records[member].clone())
    }

    /// Activate `plan` using an elastic [`NativeGraphArena`] bound to this
    /// slot's family instead of the slot's default scratch arena.
    pub fn activate_in(
        &mut self,
        plan: &Arc<NativeGraphPlan>,
        arena: &NativeGraphArena,
    ) -> Result<NativeGraphFamilyActive<'_>, WorkflowError> {
        if !Arc::ptr_eq(&arena.family, &self.family) {
            return Err(WorkflowError::NativeGraphSlotMismatch);
        }
        if plan.workspace_bytes() > arena.arena.bytes {
            return Err(WorkflowError::NativeArenaTooSmall {
                required: plan.workspace_bytes(),
                capacity: arena.arena.bytes,
            });
        }
        let workspace = arena.arena.allocation.clone();
        self.activate_with_workspace(plan, workspace, |_, member| arena.workspace_records[member].clone())
    }

    fn activate_with_workspace(
        &mut self,
        plan: &Arc<NativeGraphPlan>,
        workspace: Option<Arc<Allocation>>,
        records: impl FnOnce(&Self, usize) -> Option<Arc<Allocation>>,
    ) -> Result<NativeGraphFamilyActive<'_>, WorkflowError> {
        if self
            .lent_locals
            .iter()
            .any(|tensor| tensor.strong_count() != 0)
        {
            return Err(WorkflowError::NativeExportStillLive);
        }
        self.lent_locals.clear();
        let Some(&member) = self
            .family
            .plan_index
            .get(&plan.identity)
            .filter(|&&idx| Arc::ptr_eq(&self.family.plans[idx], plan))
        else {
            return Err(WorkflowError::NativeGraphSlotMismatch);
        };
        // A run whose plan writes no input takes no region.
        let upload = match plan.upload_bytes {
            0 => None,
            bytes => {
                let (index, region) = idle_upload(&self.uploads, bytes, &self.preferred_upload[member])?;
                if !self.preferred_upload[member].contains(&index) {
                    self.preferred_upload[member].push(index);
                }
                Some(region)
            }
        };
        let slot = NativeGraphSlot {
            plan: plan.clone(),
            workspace,
            workspace_records: records(self, member),
            sync: self.sync.clone(),
            upload,
            hold: self.hold.clone(),
        };
        Ok(NativeGraphFamilyActive { slot, _owner: self })
    }

    /// Tensors of `tensors`' representations and extents in one of the
    /// slot's idle upload regions, placed as [`upload_placement`] places
    /// them, each holding its bytes written from the host: input several
    /// runs bind as external ports, written once. The region stays taken
    /// while any of them or a view of one lives, and until the device's last
    /// use of it completes, as a run's own input region does.
    pub fn upload(
        &mut self,
        tensors: &[(RepresentationId, &[u64], &[u8])],
    ) -> Result<Vec<Arc<TensorInner>>, WorkflowError> {
        let layouts = tensors
            .iter()
            .map(|&(representation, extents, _)| (representation, extents))
            .collect::<Vec<_>>();
        let (placed, bytes) = upload_placement(&layouts)?;
        let preferred = self.preferred_shared_upload.as_slice();
        let (index, region) = idle_upload(&self.uploads, bytes, preferred)?;
        self.preferred_shared_upload = Some(index);
        write_upload_host(&self.family.device, &region.host, tensors, &placed)?;
        if let Some(device_alloc) = &region.device {
            if bytes > 0 {
                super::submit_upload_mirror(&self.family.device, &region.host, device_alloc, bytes)
                    .map_err(|error| WorkflowError::TensorView(TensorError::Execution(error)))?;
            }
        }
        Ok(upload_views(&self.family.device, &region, tensors, placed))
    }
}

fn write_upload_host(
    device: &Arc<DeviceInner>,
    host: &Arc<Allocation>,
    tensors: &[(RepresentationId, &[u64], &[u8])],
    placed: &[(u64, layout::Layout)],
) -> Result<(), WorkflowError> {
    for (&(representation, extents, data), &(offset, ref canonical)) in tensors.iter().zip(placed) {
        let host_view = TensorInner::new_view(
            device.clone(),
            host.clone(),
            offset,
            canonical.byte_len,
            representation,
            extents.to_vec(),
            canonical.strides.clone(),
        );
        host_view.write_idle(data).map_err(WorkflowError::TensorView)?;
    }
    Ok(())
}

fn upload_views(
    device: &Arc<DeviceInner>,
    region: &UploadRegion,
    tensors: &[(RepresentationId, &[u64], &[u8])],
    placed: Vec<(u64, layout::Layout)>,
) -> Vec<Arc<TensorInner>> {
    tensors
        .iter()
        .zip(placed)
        .map(|(&(representation, extents, _), (offset, canonical))| {
            Arc::new(TensorInner::new_upload_view(
                device.clone(),
                region.kernel_allocation().clone(),
                region.device.as_ref().map(|_| region.host.clone()),
                offset,
                canonical.byte_len,
                representation,
                extents.to_vec(),
                canonical.strides,
            ))
        })
        .collect()
}

/// The smallest region of `uploads` (a slot's) that holds `bytes` and that
/// no run or view of the slot's launch has taken, preferring `preferred` when
/// it is free and tied for that smallest size, else the first such in slot
/// order. The slot is one launch in flight (its family's activations are
/// `FlightDepth::launches`): its lease returns only once its launch's
/// completion was observed, and every submitted run holds its region until
/// that completion drops, so a region no one holds is idle, by construction.
/// The slot holds a region for each run its launch writes input for
/// (`block_upload_regions`), so one is free. Either failing is an invariant
/// violation: it panics, never waits. Of a sequence of runs that some
/// assignment gives each a region of its own holding its input, every run
/// gets one: were the smallest region holding a run's input another run's in
/// that assignment, the two can swap, as that other run's input fits the
/// first run's assigned region, no smaller. Preferring a prior index only
/// among equal-sized smallest free regions preserves that swap proof while
/// keeping upload pointers stable across optional runs (such as `Host` vs
/// `Selected` entry).
fn idle_upload(
    uploads: &[UploadRegion],
    bytes: u64,
    preferred: &[usize],
) -> Result<(usize, UploadRegion), WorkflowError> {
    let holding = || uploads.iter().enumerate().filter(|(_, upload)| upload.bytes() >= bytes);
    if holding().next().is_none() {
        return Err(WorkflowError::UploadRegionTooSmall {
            bytes,
            largest: uploads.iter().map(|upload| upload.bytes()).max().unwrap_or(0),
        });
    }
    let select = |ready: fn(&UploadRegion) -> bool| -> Option<(usize, &UploadRegion)> {
        let (first_index, first_region) = holding()
            .filter(|(_, upload)| ready(upload))
            .min_by_key(|(_, upload)| upload.bytes())?;
        let min_bytes = first_region.bytes();
        Some(
            preferred
                .iter()
                .copied()
                .find_map(|idx| {
                    uploads
                        .get(idx)
                        .map(|upload| (idx, upload))
                        .filter(|(_, upload)| ready(upload) && upload.bytes() == min_bytes)
                })
                .unwrap_or((first_index, first_region)),
        )
    };
    let (index, region) = if let Some(found) = select(UploadRegion::is_idle) {
        found
    } else {
        // Views from a mirrored `slot.upload()` can be dropped before any run
        // submits while the async H2D mirror copy is still in flight; wait for
        // that copy to retire rather than panicking on immediate retry.
        let (index, region) = select(UploadRegion::is_handle_idle)
            .expect("a launch's runs take no more upload regions than its slot holds");
        region.wait_device_idle();
        (index, region)
    };
    region.assert_device_idle();
    Ok((index, region.clone()))
}

pub struct NativeGraphFamilyActive<'a> {
    slot: NativeGraphSlot,
    _owner: &'a mut NativeGraphFamilySlot,
}

impl NativeGraphFamilyActive<'_> {
    /// Lend a checked graph-local scratch tensor to an adjacent graph. The
    /// family slot cannot be reactivated until every such handle is dropped.
    pub fn local(&mut self, port: NativePort) -> Option<Arc<TensorInner>> {
        let tensor = self.slot.local(port)?;
        self._owner.lent_locals.push(Arc::downgrade(&tensor));
        Some(tensor)
    }

    /// Write an owned input port's bytes into the region the launch took
    /// idle ([`idle_upload`]): never waiting for the device.
    pub fn write_input(&mut self, port: NativePort, bytes: &[u8]) -> Result<(), TensorError> {
        self.slot.write_upload(port, bytes, true)
    }

    /// Fill an owned input port directly in its idle upload buffer without an
    /// intermediate host allocation.
    pub fn write_input_with(
        &mut self,
        port: NativePort,
        byte_len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<(), TensorError> {
        self.slot.write_upload_with(port, true, byte_len, fill)
    }
    pub fn attach(
        &mut self,
        bindings: NativeGraphBindings,
        outputs: NativeGraphOutputs,
    ) -> Result<ReadyNativeGraphRun<'_>, CallError> {
        self.slot.attach(bindings, outputs)
    }
}

pub struct NativeGraphSlot {
    plan: Arc<NativeGraphPlan>,
    /// Results, graph locals and node scratch.
    workspace: Option<Arc<Allocation>>,
    /// The plan's workspace record table over `workspace`
    /// ([`NativeGraphPlan::workspace_record_table`]), formed with it.
    workspace_records: Option<Arc<Allocation>>,
    /// Node `sync` scratch: the slot's own, zero whenever a launch starts.
    sync: Option<Arc<Allocation>>,
    /// Host-written inputs of the next run (and optional device VRAM mirror).
    upload: Option<UploadRegion>,
    /// Its runs' graphs in the device's graph budget (its family slot's).
    hold: Arc<super::SlotGraphs>,
}

impl NativeGraphSlot {
    fn local(&self, port: NativePort) -> Option<Arc<TensorInner>> {
        let ordinal = port.reference.result as usize;
        if port.reference.workflow != self.plan.identity || port.reference.node != INPUT_NODE {
            return None;
        }
        if !self.plan.topology.ports.get(ordinal)?.prewritten {
            return None;
        }
        let Some(Placement::Scratch(offset)) = self.plan.topology.port_placements[ordinal] else {
            return None;
        };
        let workspace = self
            .workspace
            .as_ref()
            .expect("planned graph workspace absent");
        Some(self.plan.port_view(ordinal, workspace, offset))
    }

    /// Write an owned input port's bytes into the slot's fixed upload
    /// region, after the slot's previous submission that reads it: a plan's
    /// own slot, which measurement and tests run one submission at a time.
    pub fn write_input(&mut self, port: NativePort, bytes: &[u8]) -> Result<(), TensorError> {
        self.write_upload(port, bytes, false)
    }

    /// Fill an owned input port directly in the slot's fixed upload region
    /// without an intermediate host allocation.
    pub fn write_input_with(
        &mut self,
        port: NativePort,
        byte_len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<(), TensorError> {
        self.write_upload_with(port, false, byte_len, fill)
    }

    fn upload_port_view(&self, port: NativePort) -> Result<Arc<TensorInner>, TensorError> {
        let ordinal = port.reference.result as usize;
        let owned = port.reference.workflow == self.plan.identity
            && port.reference.node == INPUT_NODE
            && self
                .plan
                .topology
                .ports
                .get(ordinal)
                .is_some_and(|spec| spec.owned_input);
        let Some(Placement::Upload(offset)) =
            owned.then(|| self.plan.topology.port_placements[ordinal]).flatten()
        else {
            return Err(TensorError::Execution(ExecutionError::SubmissionFailed(
                "write_input requires an owned native graph input port".to_owned(),
            )));
        };
        let upload = self.upload.as_ref().expect("planned upload region absent");
        Ok(self.plan.port_view(ordinal, &upload.host, offset))
    }

    /// Write an owned input port's bytes into the upload region; `idle`: no
    /// device work can use it ([`TensorInner::write_idle`]).
    fn write_upload(&mut self, port: NativePort, bytes: &[u8], idle: bool) -> Result<(), TensorError> {
        let view = self.upload_port_view(port)?;
        match idle {
            true => view.write_idle(bytes),
            false => view.write_from_host(bytes),
        }
    }

    fn write_upload_with(
        &mut self,
        port: NativePort,
        idle: bool,
        byte_len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<(), TensorError> {
        let view = self.upload_port_view(port)?;
        view.write_with(idle, byte_len, fill)
    }

    /// Check the run's external bindings and output lease. Nodes were
    /// validated at seal, and each binding against its port as it was set
    /// ([`NativeGraphBindings::set`]).
    pub fn attach(
        &mut self,
        bindings: NativeGraphBindings,
        exports: NativeGraphOutputs,
    ) -> Result<ReadyNativeGraphRun<'_>, CallError> {
        if bindings.plan.identity != self.plan.identity || exports.plan.identity != self.plan.identity {
            return Err(CallError::Workflow(WorkflowError::NativeGraphSlotMismatch));
        }
        if exports.submitted {
            return Err(CallError::Workflow(
                WorkflowError::NativeOutputLeaseConsumed,
            ));
        }
        let owned = [
            self.workspace.as_ref().map(|allocation| allocation.identity()),
            self.sync.as_ref().map(|allocation| allocation.identity()),
            self.upload.as_ref().map(|upload| upload.host.identity()),
            self.upload.as_ref().and_then(|upload| upload.device.as_ref()).map(|allocation| allocation.identity()),
            exports.arena.as_ref().map(|allocation| allocation.identity()),
        ];
        for (port, spec) in self.plan.topology.ports.iter().enumerate() {
            if spec.local {
                continue;
            }
            let tensor = &bindings.inputs[port].as_ref().ok_or(CallError::Workflow(
                WorkflowError::NativePortUnbound { port },
            ))?.tensor;
            // An external binding never names this run's own storage: the
            // plan placed every graph buffer apart from external tensors.
            if owned.contains(&Some(tensor.allocation().identity()))
                || owned.contains(&Some(tensor.condition_allocation().identity()))
            {
                return Err(CallError::Workflow(WorkflowError::NativePortMismatch {
                    port,
                }));
            }
        }
        self.plan.check_disjoint(&bindings, false)?;
        let cross_port_alias = super::backend_name(&self.plan.device.kind) == BackendName::Cuda
            && self.plan.has_cross_port_alias(&bindings);
        let mut timelines = Vec::with_capacity(bindings.timelines.len());
        let mut parks = Vec::new();
        for (node, (bound, &(position, kind))) in bindings
            .timelines
            .into_iter()
            .zip(&self.plan.topology.timelines)
            .enumerate()
        {
            // A port binds only a timeline of its node's role
            // (`NativeTimelinePort`): a publication binds as a park, and
            // only a park waits for an answer.
            let (timeline, value, action) = match (kind, bound) {
                (_, None) => return Err(CallError::Workflow(WorkflowError::NativeTimelineUnbound { node })),
                (TimelineNode::Publish, Some(TimelineBinding::Answered)) => {
                    return Err(CallError::Workflow(WorkflowError::NotPark { node }));
                }
                (TimelineNode::Park, Some(TimelineBinding::Answered)) => continue,
                (TimelineNode::Park | TimelineNode::Publish, Some(TimelineBinding::Parked(timeline))) => {
                    if !Arc::ptr_eq(timeline.device(), &self.plan.device) {
                        return Err(CallError::Workflow(WorkflowError::NativeTimelineMismatch { node }));
                    }
                    if !timeline.parks_in_kernels() {
                        parks.push(PendingPark {
                            node,
                            position,
                            timeline,
                            publishes: kind == TimelineNode::Publish,
                        });
                    }
                    continue;
                }
                (TimelineNode::Wait, Some(TimelineBinding::Bound(timeline, value))) => {
                    (timeline, value, TimelineAction::Wait)
                }
                (TimelineNode::Signal, Some(TimelineBinding::Bound(timeline, value))) => {
                    (timeline, value, TimelineAction::Signal)
                }
                (_, Some(_)) => unreachable!("a timeline port binds only its node's role"),
            };
            if !Arc::ptr_eq(timeline.device(), &self.plan.device) {
                return Err(CallError::Workflow(WorkflowError::NativeTimelineMismatch {
                    node,
                }));
            }
            if action == TimelineAction::Wait {
                timeline.await_at(value);
            }
            timelines.push((
                position,
                TimelineOperation {
                    action,
                    timeline,
                    value,
                },
            ));
        }
        Ok(ReadyNativeGraphRun {
            slot: self,
            externals: bindings.inputs,
            exports,
            timelines,
            parks,
            cross_port_alias,
        })
    }
}

pub struct NativeGraphOutputs {
    plan: Arc<NativeGraphPlan>,
    locals: Vec<Option<Arc<TensorInner>>>,
    outputs: Vec<Vec<Option<Arc<TensorInner>>>>,
    submitted: bool,
    family: Option<Arc<NativeGraphFamily>>,
    arena: Option<Arc<Allocation>>,
    /// The value each park of the queued run took, by its timeline node
    /// ([`Self::park`]).
    parks: Vec<(usize, u64)>,
}

impl NativeGraphOutputs {
    /// The value park or publication node `port` of the queued run took on
    /// its timeline (`NativeGraphBindings::set_park`): the device reaches it
    /// once a park's call waits for the host's answer, or a publication's
    /// call has run, every write before visible to the host; a park's call
    /// goes on once the host answers it (`TimelineInner::answer`), a
    /// publication's next call at once. `None` where the node binds nothing: the
    /// device's kernels park themselves, it was bound answered, or the run
    /// encodes none of its call's launches (their conditions leave them
    /// out), so nothing waits.
    pub fn park(&self, port: NativeTimelinePort<Parks>) -> Option<u64> {
        if port.workflow != self.plan.identity {
            return None;
        }
        self.parks
            .iter()
            .find(|&&(node, _)| node == port.ordinal as usize)
            .map(|&(_, value)| value)
    }

    fn reserved_export(
        &self,
        reference: WorkflowResultRef,
    ) -> Result<Arc<TensorInner>, WorkflowError> {
        if self.submitted {
            return Err(WorkflowError::NativeOutputLeaseConsumed);
        }
        if reference.workflow != self.plan.identity
            || !self
                .plan
                .topology
                .exports
                .contains(&(reference.node, reference.result))
        {
            return Err(WorkflowError::CrossWorkflowResult);
        }
        let tensor = if reference.node == INPUT_NODE {
            self.locals.get(reference.result as usize)
        } else {
            self.outputs
                .get(reference.node as usize)
                .and_then(|row| row.get(reference.result as usize))
        };
        tensor
            .and_then(Option::as_ref)
            .cloned()
            .ok_or(WorkflowError::MissingProducerResult)
    }

    /// Reset a completed run's outputs in place for reuse by the same plan
    /// after all exported tensor handles have been released. A live export
    /// prevents reuse of the same physical bytes.
    pub fn reuse(mut self) -> Result<Self, WorkflowError> {
        let retained = self
            .locals
            .iter()
            .chain(self.outputs.iter().flatten())
            .filter_map(Option::as_ref)
            .any(|tensor| Arc::strong_count(tensor) != 1);
        if retained {
            return Err(WorkflowError::NativeExportStillLive);
        }
        self.submitted = false;
        self.parks.clear();
        Ok(self)
    }

    /// Return a family output slot after all exported tensor handles have
    /// been released. A live export prevents reuse of the same physical bytes.
    pub fn recycle(self) -> Result<NativeGraphFamilyOutputSlot, WorkflowError> {
        let family = self
            .family
            .clone()
            .ok_or(WorkflowError::NativeGraphSlotMismatch)?;
        let retained = self
            .locals
            .iter()
            .chain(self.outputs.iter().flatten())
            .filter_map(Option::as_ref)
            .any(|tensor| Arc::strong_count(tensor) != 1);
        if retained {
            return Err(WorkflowError::NativeExportStillLive);
        }
        Ok(NativeGraphFamilyOutputSlot {
            family,
            arena: self.arena.clone(),
        })
    }
    pub fn exported_tensor(&self, reference: WorkflowResultRef) -> Option<Arc<TensorInner>> {
        if !self.submitted
            || reference.workflow != self.plan.identity
            || !self
                .plan
                .topology
                .exports
                .contains(&(reference.node, reference.result))
        {
            return None;
        }
        if reference.node == INPUT_NODE {
            return self.locals.get(reference.result as usize)?.clone();
        }
        self.outputs
            .get(reference.node as usize)?
            .get(reference.result as usize)?
            .clone()
    }
}

#[derive(Clone)]
pub struct NativeGraphBindings {
    /// The plan whose run it binds: each binding is checked against its
    /// port, and bound as the plan's nodes use it
    /// (`Executable::port_uses`).
    plan: Arc<NativeGraphPlan>,
    inputs: Vec<Option<BoundPort>>,
    /// Ports bound by `NativeGraphPlan::bind_static`.
    fixed: Vec<bool>,
    /// Per timeline node, how the run binds it.
    timelines: Vec<Option<TimelineBinding>>,
}

/// A tensor bound to an external port, with its records where a record
/// port binds it ([`TensorInner::forming_records`]): formed as it is bound,
/// through the binder's charges, so a run only reads them and allocates
/// nothing.
#[derive(Clone)]
struct BoundPort {
    tensor: Arc<TensorInner>,
    records: Option<Arc<Records>>,
}

/// How a run binds a timeline node.
#[derive(Clone)]
enum TimelineBinding {
    /// To a timeline at a value.
    Bound(Arc<TimelineInner>, u64),
    /// A park to a timeline, at the value the run takes when queued
    /// ([`NativeGraphBindings::set_park`]).
    Parked(Arc<TimelineInner>),
    /// A park whose answer the host wrote before the run is submitted
    /// ([`NativeGraphBindings::set_answered`]): it binds no operation.
    Answered,
}

impl NativeGraphBindings {
    /// Bind timeline node `port` to `timeline`, of the node's role, at
    /// `value` for this run.
    pub fn set_timeline<R: ValuedRole>(
        &mut self,
        port: NativeTimelinePort<R>,
        timeline: &TimelineHost<R>,
        value: u64,
    ) -> Result<(), WorkflowError> {
        let timeline = timeline.inner().clone();
        if port.workflow != self.plan.identity {
            return Err(WorkflowError::CrossWorkflowResult);
        }
        let slot = self
            .timelines
            .get_mut(port.ordinal as usize)
            .ok_or(WorkflowError::CrossWorkflowResult)?;
        if slot.is_some() {
            return Err(WorkflowError::NativeTimelineAlreadyBound {
                node: port.ordinal as usize,
            });
        }
        *slot = Some(TimelineBinding::Bound(timeline, value));
        Ok(())
    }

    /// Bind park node `port` to `timeline`. Where the device's kernels wait
    /// for the host themselves (`BackendName::parks_in_kernels`) it binds
    /// no operation; elsewhere, when the run is queued and encodes a launch
    /// of the park's call, the park takes the timeline's next park value
    /// `v` (`TimelineInner::next_park`): the work before it signals `v`
    /// and the call waits for `v + 1`, the host's answer. The run's outputs
    /// report the value ([`NativeGraphOutputs::park`]). A publication
    /// (`TimelineNode::Publish`) binds the same way and takes a value as
    /// the call before it launches, which the work before it signals and
    /// nothing waits for; no output reports it. The timeline's values are
    /// the runtime's: no run binds it at a value of its own.
    pub fn set_park(&mut self, port: NativeTimelinePort<Parks>, timeline: &TimelineHost<Parks>) -> Result<(), WorkflowError> {
        let timeline = timeline.inner().clone();
        if port.workflow != self.plan.identity {
            return Err(WorkflowError::CrossWorkflowResult);
        }
        let slot = self
            .timelines
            .get_mut(port.ordinal as usize)
            .ok_or(WorkflowError::CrossWorkflowResult)?;
        if slot.is_some() {
            return Err(WorkflowError::NativeTimelineAlreadyBound {
                node: port.ordinal as usize,
            });
        }
        *slot = Some(TimelineBinding::Parked(timeline));
        Ok(())
    }

    /// Bind park node `port` as answered before the run is submitted: the
    /// words its call awaits hold their answer already, so the call waits
    /// for nothing and the park binds no operation on any backend. A run of
    /// only such parks is the same work each time, so a measurement point
    /// may run it.
    pub fn set_answered(&mut self, port: NativeTimelinePort<Parks>) -> Result<(), WorkflowError> {
        if port.workflow != self.plan.identity {
            return Err(WorkflowError::CrossWorkflowResult);
        }
        let slot = self
            .timelines
            .get_mut(port.ordinal as usize)
            .ok_or(WorkflowError::CrossWorkflowResult)?;
        if slot.is_some() {
            return Err(WorkflowError::NativeTimelineAlreadyBound {
                node: port.ordinal as usize,
            });
        }
        *slot = Some(TimelineBinding::Answered);
        Ok(())
    }

    /// Whether every timeline node is a park bound answered
    /// ([`Self::set_answered`]): the run waits on and signals nothing.
    pub(super) fn answered_only(&self) -> bool {
        self.timelines.iter().all(|binding| matches!(binding, Some(TimelineBinding::Answered)))
    }

    /// Attach an exported tensor from a reserved, unsubmitted result lease
    /// ([`Self::set`]). The destination port descriptor and aliases are
    /// checked by `attach`.
    pub fn set_reserved_export(
        &mut self,
        charges: &Charges,
        port: NativePort,
        outputs: &NativeGraphOutputs,
        reference: WorkflowResultRef,
    ) -> Result<(), WorkflowError> {
        let tensor = outputs.reserved_export(reference)?;
        self.set(charges, port, tensor)
    }

    /// Bind external port `port` to `tensor`, checked against the port
    /// first ([`NativeGraphPlan::check_binding`]). Where a record port binds
    /// it, its records are formed then: the table its storage does not hold
    /// yet through `charges`, the binder's, and held with the storage from
    /// then on, so a later binding of it finds the table and a run allocates
    /// nothing. A refused binding forms nothing.
    ///
    /// # Panics
    /// Where a table is formed through `charges` of another device, or
    /// through charges that allocate nothing (`Charges::none`).
    pub fn set(&mut self, charges: &Charges, port: NativePort, tensor: Arc<TensorInner>) -> Result<(), WorkflowError> {
        if port.reference.workflow != self.plan.identity || port.reference.node != INPUT_NODE {
            return Err(WorkflowError::CrossWorkflowResult);
        }
        let ordinal = port.reference.result as usize;
        if self.plan.topology.ports.get(ordinal).is_none_or(|port| port.local) {
            return Err(WorkflowError::NativePortMismatch { port: ordinal });
        }
        let uses = &self.plan.port_uses[ordinal];
        let value = self
            .inputs
            .get_mut(ordinal)
            .ok_or(WorkflowError::CrossWorkflowResult)?;
        if value.is_some() {
            return Err(WorkflowError::NativePortAlreadyBound { port: ordinal });
        }
        if uses.grid && tensor.is_slab_view() {
            return Err(WorkflowError::NativePortSlabGrid { port: ordinal });
        }
        if uses.slab && !tensor.binds_slab_port() {
            return Err(WorkflowError::PlainSlabBinding {
                parameter: format!("port {ordinal}"),
            });
        }
        if uses.plain && tensor.is_slab_view() && tensor.byte_len() > 0 {
            return Err(WorkflowError::SlabPlainBinding {
                parameter: format!("port {ordinal}"),
            });
        }
        self.plan.check_binding(ordinal, &tensor)?;
        let records = match uses.records {
            true => Some(tensor.forming_records(charges).map_err(WorkflowError::TensorView)?),
            false => None,
        };
        *value = Some(BoundPort { tensor, records });
        Ok(())
    }
}

pub struct ReadyNativeGraphRun<'a> {
    slot: &'a mut NativeGraphSlot,
    /// The tensor of every external port (`None` for graph locals).
    externals: Vec<Option<BoundPort>>,
    exports: NativeGraphOutputs,
    /// The run's timeline operations, each with the kernel node it precedes.
    timelines: Vec<(usize, TimelineOperation)>,
    /// Its parks and publications bound to a timeline whose device's
    /// kernels do not park, in node order: each takes a value when the run
    /// is queued.
    parks: Vec<PendingPark>,
    /// Whether any written external port overlaps another external port.
    cross_port_alias: bool,
}

/// A park or a publication a run binds to a timeline
/// ([`NativeGraphBindings::set_park`]).
struct PendingPark {
    /// Its timeline node.
    node: usize,
    /// The kernel node it precedes: the call that parks, or the one after
    /// the call a publication publishes.
    position: usize,
    timeline: Arc<TimelineInner>,
    /// A publication (`TimelineNode::Publish`): of the call before
    /// `position`, signalling its value and waiting for nothing.
    publishes: bool,
}

impl ReadyNativeGraphRun<'_> {
    /// Submit the already checked attachments without waiting, as a
    /// sequence of this one run. Missing ports, wrong extents, and illegal
    /// aliases cannot enter this method.
    ///
    /// The returned outputs may be bound into later submissions at once;
    /// the device queue orders them. Host reads of exported tensors wait for
    /// this submission. The completion reports its outcome.
    pub fn submit(self) -> Result<(NativeGraphOutputs, NativeGraphCompletion), CallError> {
        let mut sequence = NativeGraphSequence::new(&self.slot.plan.device, NativeQueue::Compute);
        let outputs = self.queue(&mut sequence)?;
        Ok((outputs, sequence.submit()?))
    }

    /// Append this run to `sequence`, which submits every run queued on it
    /// as one unit of device work, in queue order. The returned outputs may
    /// be bound into runs queued after it at once. The run's storage stays
    /// held by the sequence until it is submitted; host access to it before
    /// then does not wait for the queued work.
    pub fn queue(
        self,
        sequence: &mut NativeGraphSequence,
    ) -> Result<NativeGraphOutputs, CallError> {
        self.queue_stamped(sequence, None)
    }

    /// [`Self::queue`], the run sampled for its spans' device time: each of
    /// its plan's marks (`NativeGraphDraft::span_mark`) stamped as the
    /// device passes it, read through the returned spans once the run's
    /// work completes (`spans`). Why the device's backend times no span.
    pub fn queue_sampled(
        self,
        sequence: &mut NativeGraphSequence,
    ) -> Result<(NativeGraphOutputs, NativeSpans), CallError> {
        let spans = NativeSpans::new(&self.slot.plan.device, self.slot.plan.topology.marks.len())?;
        let outputs = self.queue_stamped(sequence, Some(&spans))?;
        Ok((outputs, spans))
    }

    fn queue_stamped(
        self,
        sequence: &mut NativeGraphSequence,
        spans: Option<&NativeSpans>,
    ) -> Result<NativeGraphOutputs, CallError> {
        let plan = self.slot.plan.clone();
        if !Arc::ptr_eq(&plan.device, &sequence.device) {
            return Err(CallError::Workflow(WorkflowError::NativeGraphSlotMismatch));
        }
        // A record port's tensor's records were formed as it was bound
        // (`NativeGraphBindings::set`): a run allocates no table.
        let externals = self
            .externals
            .iter()
            .map(|bound| {
                bound.as_ref().map(|bound| External {
                    allocation: bound.tensor.allocation().clone(),
                    condition_allocation: bound.tensor.condition_allocation().clone(),
                    offset: bound.tensor.byte_offset(),
                    records: bound.records.clone(),
                    slab_hold: bound.tensor.slab_hold().cloned(),
                })
            })
            .collect::<Vec<_>>();
        sequence.access.extend(
            self.externals
                .iter()
                .zip(&plan.topology.external_writes)
                .flat_map(|(bound, write)| {
                    bound
                        .iter()
                        .flat_map(|bound| bound.tensor.bound_allocations())
                        .map(|allocation| (allocation, *write))
                })
                // The slot's workspace (a family's arena, which every graph
                // of the family shares) only where the plan places in it:
                // a run that places nothing there touches none of it, and
                // orders against no other run's use of it.
                .chain(
                    self.slot
                        .workspace
                        .iter()
                        .filter(|_| plan.scratch_bytes > 0)
                        .map(|allocation| (allocation.clone(), true)),
                )
                .chain(
                    self.slot
                        .workspace_records
                        .iter()
                        .filter(|_| plan.scratch_bytes > 0)
                        .map(|allocation| (allocation.clone(), false)),
                )
                // The slot's own sync region, where the plan places in it.
                .chain(
                    self.slot
                        .sync
                        .iter()
                        .filter(|_| plan.sync_bytes > 0)
                        .map(|allocation| (allocation.clone(), true)),
                )
                .chain(
                    self.slot
                        .upload
                        .iter()
                        .flat_map(|upload| match &upload.device {
                            Some(device) => [
                                Some((upload.host.clone(), false)),
                                Some((device.clone(), true)),
                            ],
                            None => [
                                Some((upload.host.clone(), plan.topology.upload_written)),
                                None,
                            ],
                        })
                        .flatten(),
                )
                .chain(
                    self.exports
                        .arena
                        .iter()
                        .map(|allocation| (allocation.clone(), true)),
                ),
        );
        sequence.binding_leases.extend(
            self.externals
                .iter()
                .flatten()
                .map(|bound| &bound.tensor)
                .filter(|tensor| tensor.holds_binding_lease())
                .cloned(),
        );
        let slabs = self
            .externals
            .iter()
            .enumerate()
            .filter_map(|(port, bound)| {
                bound
                    .as_ref()
                    .and_then(|bound| bound.tensor.slab_reach())
                    .map(|slab| (port, slab))
            })
            .collect();
        // Where sampled, each of its plan's marks stamped at its node.
        let stamps = spans
            .into_iter()
            .flat_map(|spans| plan.topology.marks.iter().copied().zip(spans.stamps()))
            .collect();
        let mut run = QueuedRun {
            plan,
            externals,
            slabs,
            workspace: self.slot.workspace.clone(),
            workspace_records: self.slot.workspace_records.clone(),
            sync: self.slot.sync.clone(),
            upload: self.slot.upload.clone(),
            outputs: self.exports.arena.clone(),
            timelines: self.timelines,
            stamps,
            left_out: Vec::new(),
            hold: self.slot.hold.clone(),
            cross_port_alias: self.cross_port_alias,
        };
        // The run's launches are decided here, once: its encoding and its
        // parks follow the same conditions.
        run.left_out = run.left_out();
        let mut exports = self.exports;
        exports.parks.clear();
        for park in self.parks {
            if !run.encodes_park(park.node, park.position, park.publishes) {
                continue;
            }
            let value = park.timeline.next_park();
            // Every value a node took is the run's output, a publication's as
            // a park's: its host learns that the device reached the node, its
            // every write before it visible, only by its value.
            exports.parks.push((park.node, value));
            if park.publishes {
                run.timelines.push((
                    park.position,
                    TimelineOperation {
                        action: TimelineAction::Signal,
                        timeline: park.timeline.clone(),
                        value,
                    },
                ));
                continue;
            }
            park.timeline.await_at(value + 1);
            for (action, value) in [(TimelineAction::Signal, value), (TimelineAction::Wait, value + 1)] {
                run.timelines.push((
                    park.position,
                    TimelineOperation {
                        action,
                        timeline: park.timeline.clone(),
                        value,
                    },
                ));
            }
        }
        sequence.runs.push(run);
        exports.submitted = true;
        Ok(exports)
    }
}

/// Opaque node handle inside a multi-lane CUDA [`NativeGraphSequence`]
/// DAG constructed via [`NativeGraphSequence::dag_run`] and
/// [`NativeGraphSequence::push_dag_kernel`] / `push_dag_batch_mem_op` /
/// `push_dag_memcpy_dtoh` / `push_dag_memcpy_htod`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DagNode {
    seq_id: u64,
    index: u32,
}

#[derive(Clone)]
pub(super) enum DagNodeSpec {
    Run {
        run_range: std::ops::Range<usize>,
        deps: Vec<usize>,
    },
    PassThrough {
        deps: Vec<usize>,
    },
    Kernel {
        op: seismic_cuda::DirectExternalOp,
        deps: Vec<usize>,
    },
    BatchMemOp {
        ops: Vec<(seismic_cuda::BatchOpKind, u64, u32)>,
        deps: Vec<usize>,
    },
    MemcpyDtoH {
        dst_host: usize,
        src_dev: u64,
        bytes: usize,
        deps: Vec<usize>,
    },
    MemcpyHtoD {
        dst_dev: u64,
        src_host: usize,
        bytes: usize,
        deps: Vec<usize>,
    },
}

struct CompileSequenceViews {
    nodes: Vec<(usize, usize)>,
    boundaries: Vec<Vec<TimelineOperation>>,
    stamps: Vec<Vec<Stamp>>,
    run_starts: Vec<usize>,
}

/// Attached graph runs queued for one submission: on Metal one command
/// buffer, on CUDA one stream submission (one graph launch once seen). The
/// device executes the runs in queue order, each after the previous one's
/// writes, exactly as separately submitted runs; the sequence only removes
/// the submission boundaries between them.
///
/// Runs hold their storage (not their tensor handles), so an output lease
/// whose tensors a queued run reads may be recycled and bound again by a
/// later run of the same sequence; the queue orders the reuse. An upload
/// region a queued run reads is not idle until the sequence's work
/// completes, so no later activation takes it.
pub struct NativeGraphSequence {
    dag_id: u64,
    device: Arc<DeviceInner>,
    /// The queue its submission runs on.
    queue: NativeQueue,
    runs: Vec<QueuedRun>,
    /// Every allocation the queued runs touch, with whether they write it.
    access: Vec<(Arc<Allocation>, bool)>,
    /// Keep slab placements and pinned reserved regions fixed until the
    /// submission records its fences.
    binding_leases: Vec<Arc<TensorInner>>,
    /// Device-side transfer completion events this sequence waits on via
    /// cross-stream `cuStreamWaitEvent` before running any graph.
    after_transfers: Vec<super::transfer::TransferSync>,
    /// Host/copy-stream `TimelineHost<Gate>` waits inserted before the run at
    /// `run_index` (`cuStreamWaitValue32` on CUDA, timeline semaphore on Vulkan,
    /// `MTLSharedEvent` on Metal), enabling non-blocking submission ahead of
    /// asynchronous host/DMA completion.
    gate_waits: Vec<(usize, TimelineOperation)>,
    /// Same-stream device-to-device copies issued immediately before the
    /// sequence's graph launches (`cuMemcpyDtoDAsync` on CUDA).
    leading_copies: Vec<super::LeadingCopy>,
    /// External CUDA operations inserted at `run_index` (before run `0`,
    /// between runs, or after the last run) to fuse multi-GPU collectives and
    /// readout into a single whole-step `DirectGraph`.
    cuda_external_ops: Vec<(usize, seismic_cuda::DirectExternalOp)>,
    /// Explicit multi-lane DAG node specifications (zero-cost empty when using
    /// the standard linear submission / `compile_whole_step` path).
    dag_ops: Vec<DagNodeSpec>,
    /// True while inside `dag_run`, preventing nested DAG mutations.
    in_dag_run: bool,
    /// Optional fault-injection hook for testing direct-fallback partial
    /// enqueue: fail after issuing `n` CUDA external ops in direct mode.
    fail_direct_after_external_ops: Option<usize>,
}

impl NativeGraphSequence {
    /// An empty sequence whose submission runs on `queue`.
    pub fn new(device: &Arc<DeviceInner>, queue: NativeQueue) -> Self {
        Self {
            dag_id: NEXT_DAG_SEQUENCE.fetch_add(1, Ordering::Relaxed),
            device: device.clone(),
            queue,
            runs: Vec::new(),
            access: Vec::new(),
            binding_leases: Vec::new(),
            after_transfers: Vec::new(),
            gate_waits: Vec::new(),
            leading_copies: Vec::new(),
            cuda_external_ops: Vec::new(),
            dag_ops: Vec::new(),
            in_dag_run: false,
            fail_direct_after_external_ops: None,
        }
    }

    /// Issue a same-stream device-to-device copy (`cuMemcpyDtoDAsync` on CUDA)
    /// from `source` to `destination` immediately before this sequence's graph
    /// launches, avoiding cross-stream transfer locks and event round-trips.
    pub fn copy_device(
        &mut self,
        source: &Arc<TensorInner>,
        destination: &Arc<TensorInner>,
        bytes: u64,
    ) -> Result<(), CallError> {
        if super::backend_name(&self.device.kind) != BackendName::Cuda {
            return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                "NativeGraphSequence::copy_device is only supported on CUDA".to_owned(),
            )));
        }
        if source.device().device_id() != self.device.device_id()
            || destination.device().device_id() != self.device.device_id()
        {
            return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                "copy_device tensors must belong to the sequence's device".to_owned(),
            )));
        }
        if source.slab_reach().is_some()
            || source.slab_hold().is_some()
            || destination.slab_reach().is_some()
            || destination.slab_hold().is_some()
        {
            return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                "copy_device does not support slab-backed or pooled-slab tensors".to_owned(),
            )));
        }
        if !source.is_contiguous() || !destination.is_contiguous() {
            return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                "copy_device requires contiguous source and destination views".to_owned(),
            )));
        }
        if source.record_stride().is_some() || destination.record_stride().is_some() {
            return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                "copy_device does not support padded-record tensor views".to_owned(),
            )));
        }
        if destination.is_read_only() {
            return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                "copy_device destination must be writable and non-mirrored".to_owned(),
            )));
        }
        if bytes > source.byte_len() || bytes > destination.byte_len() {
            return Err(CallError::Execution(ExecutionError::SubmissionFailed(format!(
                "copy_device size {bytes} exceeds source ({}) or destination ({})",
                source.byte_len(),
                destination.byte_len(),
            ))));
        }
        if bytes == 0 {
            return Ok(());
        }
        if source.allocation().identity() == destination.allocation().identity() {
            let src_start = source.byte_offset();
            let dst_start = destination.byte_offset();
            let src_end = src_start.saturating_add(bytes);
            let dst_end = dst_start.saturating_add(bytes);
            if src_end > dst_start && dst_end > src_start {
                return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                    "copy_device source and destination byte ranges must not overlap".to_owned(),
                )));
            }
        }
        self.access.push((source.allocation().clone(), false));
        self.access.push((destination.allocation().clone(), true));
        self.leading_copies.push(super::LeadingCopy {
            source: source.allocation().clone(),
            source_offset: source.byte_offset(),
            destination: destination.allocation().clone(),
            destination_offset: destination.byte_offset(),
            bytes,
        });
        Ok(())
    }

    fn resolve_dag_deps(&self, deps: &[DagNode]) -> Vec<usize> {
        let mut out = Vec::with_capacity(deps.len());
        for &dep in deps {
            assert_eq!(
                dep.seq_id, self.dag_id,
                "DagNode belongs to a different NativeGraphSequence"
            );
            let idx = dep.index as usize;
            assert!(
                idx < self.dag_ops.len(),
                "DagNode index {idx} out of range ({})",
                self.dag_ops.len()
            );
            if !out.contains(&idx) {
                out.push(idx);
            }
        }
        out
    }

    fn push_dag_spec(&mut self, spec: DagNodeSpec) -> DagNode {
        assert!(
            !self.in_dag_run,
            "cannot add DAG nodes while inside NativeGraphSequence::dag_run"
        );
        let index = u32::try_from(self.dag_ops.len()).expect("DAG node count exceeds u32");
        self.dag_ops.push(spec);
        DagNode {
            seq_id: self.dag_id,
            index,
        }
    }

    /// Validate `deps` and enter a multi-lane `dag_run` scope returning the
    /// starting run index. Callers MUST finish with [`Self::finish_dag_run`] on
    /// `Ok` or [`Self::abort_dag_run`] on `Err`.
    pub fn begin_dag_run(&mut self, deps: &[DagNode]) -> usize {
        assert!(
            !self.in_dag_run,
            "nested NativeGraphSequence::dag_run is not supported"
        );
        let _ = self.resolve_dag_deps(deps);
        self.in_dag_run = true;
        self.runs.len()
    }

    /// Complete a multi-lane `dag_run` scope started at `start_run`, binding
    /// the runs queued inside it behind `deps` and returning its [`DagNode`].
    pub fn finish_dag_run(&mut self, start_run: usize, deps: &[DagNode]) -> DagNode {
        assert!(self.in_dag_run, "finish_dag_run called outside dag_run");
        self.in_dag_run = false;
        let resolved = self.resolve_dag_deps(deps);
        let end_run = self.runs.len();
        self.push_dag_spec(DagNodeSpec::Run {
            run_range: start_run..end_run,
            deps: resolved,
        })
    }

    /// Abort a failed `dag_run` scope started at `start_run`, clearing `in_dag_run`.
    pub fn abort_dag_run(&mut self, _start_run: usize) {
        self.in_dag_run = false;
    }

    /// Queue one or more compute runs inside a multi-lane DAG depending on
    /// `deps`, returning `(output, sink_node)`. Shared mutable allocations across
    /// runs (e.g. KV/recurrent buffers) remain ordered automatically by
    /// `DagOrder`.
    pub fn dag_run<T, E>(
        &mut self,
        deps: &[DagNode],
        build: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<(T, DagNode), E> {
        let start_run = self.begin_dag_run(deps);
        match build(self) {
            Ok(out) => {
                let node = self.finish_dag_run(start_run, deps);
                Ok((out, node))
            }
            Err(err) => {
                self.abort_dag_run(start_run);
                Err(err)
            }
        }
    }

    /// Combine multiple [`DagNode`]s into a single dependency handle with zero
    /// extra CUDA graph nodes.
    pub fn dag_join(&mut self, deps: &[DagNode]) -> DagNode {
        let resolved = self.resolve_dag_deps(deps);
        self.push_dag_spec(DagNodeSpec::PassThrough { deps: resolved })
    }

    /// Append an external CUDA kernel node (`cuGraphAddKernelNode_v2`) depending
    /// on explicit predecessors `deps`.
    ///
    /// # Safety
    /// Every address, module owner, and launch dimension in `op` must remain
    /// valid through GPU completion (including quarantine).
    pub unsafe fn push_dag_kernel(
        &mut self,
        op: seismic_cuda::DirectExternalOp,
        deps: &[DagNode],
    ) -> DagNode {
        let resolved = self.resolve_dag_deps(deps);
        self.push_dag_spec(DagNodeSpec::Kernel { op, deps: resolved })
    }

    /// Append a `cuGraphAddBatchMemOpNode` depending on explicit predecessors `deps`.
    ///
    /// # Safety
    /// Every address in `ops` must name a valid 4-byte-aligned device or
    /// device-mapped allocation outliving GPU completion (including quarantine).
    pub unsafe fn push_dag_batch_mem_op(
        &mut self,
        ops: Vec<(seismic_cuda::BatchOpKind, u64, u32)>,
        deps: &[DagNode],
    ) -> DagNode {
        let resolved = self.resolve_dag_deps(deps);
        self.push_dag_spec(DagNodeSpec::BatchMemOp { ops, deps: resolved })
    }

    /// Append a Copy-Engine `cuGraphAddMemcpyNode` (`DtoH`) depending on explicit
    /// predecessors `deps`.
    ///
    /// # Safety
    /// `dst_host` and `src_dev` must name valid allocations of at least `bytes`
    /// bytes (`bytes > 0`) outliving GPU completion (including quarantine).
    pub unsafe fn push_dag_memcpy_dtoh(
        &mut self,
        dst_host: *mut u8,
        src_dev: u64,
        bytes: usize,
        deps: &[DagNode],
    ) -> DagNode {
        let resolved = self.resolve_dag_deps(deps);
        self.push_dag_spec(DagNodeSpec::MemcpyDtoH {
            dst_host: dst_host as usize,
            src_dev,
            bytes,
            deps: resolved,
        })
    }

    /// Append a Copy-Engine `cuGraphAddMemcpyNode` (`HtoD`) depending on explicit
    /// predecessors `deps`.
    ///
    /// # Safety
    /// `dst_dev` and `src_host` must name valid allocations of at least `bytes`
    /// bytes (`bytes > 0`) outliving GPU completion (including quarantine).
    pub unsafe fn push_dag_memcpy_htod(
        &mut self,
        dst_dev: u64,
        src_host: *const u8,
        bytes: usize,
        deps: &[DagNode],
    ) -> DagNode {
        let resolved = self.resolve_dag_deps(deps);
        self.push_dag_spec(DagNodeSpec::MemcpyHtoD {
            dst_dev,
            src_host: src_host as usize,
            bytes,
            deps: resolved,
        })
    }

    /// Inject a direct-fallback enqueue failure right after issuing `after_ops`
    /// CUDA external ops (e.g., `1` = right after `start_gate` is enqueued and
    /// before the first barrier) to verify non-blocking partial-enqueue
    /// quarantine.
    pub fn fail_direct_after_external_ops(&mut self, after_ops: usize) {
        self.fail_direct_after_external_ops = Some(after_ops);
    }

    /// Insert an external CUDA operation (`BatchMemOp` or raw `Kernel`) at the
    /// current point in the sequence (before run 0, between any two runs, or
    /// after the last run).
    ///
    /// # Safety
    /// Every address, kernel handle, parameter layout, and backing allocation
    /// referenced by `op` must be valid for this sequence's CUDA device and
    /// outlive GPU completion (including permanent quarantine on drain/fence
    /// failure).
    pub unsafe fn push_cuda_external_op(&mut self, op: seismic_cuda::DirectExternalOp) {
        self.cuda_external_ops.push((self.runs.len(), op));
    }

    /// Insert a `TimelineHost<Gate>` wait at the current point in the sequence
    /// (before the next run queued into `self`), allowing the GPU compute queue
    /// to pause on `gate >= value` while an async host/DMA reactor populates
    /// buffers and signals `gate` without blocking the host submitter.
    pub fn wait_gate(
        &mut self,
        gate: &TimelineHost<super::timeline::Gate>,
        value: u64,
    ) -> Result<(), CallError> {
        if gate.inner().device().device_id() != self.device.device_id() {
            return Err(CallError::Execution(ExecutionError::SubmissionFailed(format!(
                "timeline gate belongs to device {}, not sequence device {}",
                gate.inner().device().device_id(),
                self.device.device_id(),
            ))));
        }
        self.gate_waits.push((
            self.runs.len(),
            TimelineOperation {
                action: TimelineAction::Wait,
                timeline: gate.inner().clone(),
                value,
            },
        ));
        Ok(())
    }

    /// Wait on a transfer or compute fence (`cuStreamWaitEvent` on CUDA,
    /// `MTLSharedEvent` wait on Metal, timeline semaphore wait on Vulkan)
    /// before running any work queued in this sequence. Rejects foreign-device,
    /// `HostOnly`-on-GPU, or unsupported handles loudly.
    pub fn wait_fence(&mut self, fence: super::transfer::TransferSync) -> Result<(), CallError> {
        fence
            .validate_for_device(&self.device)
            .map_err(CallError::Execution)?;
        self.after_transfers.push(fence);
        Ok(())
    }

    /// Wait on a transfer batch's completion event before running any work
    /// queued in this sequence (delegates to [`Self::wait_fence`]).
    pub fn follow_transfer(&mut self, sync: super::transfer::TransferSync) -> Result<(), CallError> {
        self.wait_fence(sync)
    }

    pub fn is_empty(&self) -> bool {
        self.runs.is_empty() && self.dag_ops.is_empty()
    }

    fn prepare_compile_views(&self) -> Option<CompileSequenceViews> {
        let crate::backends::OpenedKind::Cuda(_) = &self.device.kind else {
            return None;
        };
        if self.queue != NativeQueue::Compute
            || self.in_dag_run
            || !self.gate_waits.is_empty()
            || !self.after_transfers.is_empty()
            || !self.leading_copies.is_empty()
        {
            return None;
        }
        let nodes = self
            .runs
            .iter()
            .enumerate()
            .flat_map(|(run, queued)| {
                (0..queued.plan.topology.nodes.len()).map(move |node| (run, node))
            })
            .collect::<Vec<_>>();
        let mut boundaries = vec![Vec::new(); nodes.len() + 1];
        let stamps = vec![Vec::new(); nodes.len() + 1];
        let mut run_starts = Vec::with_capacity(self.runs.len() + 1);
        let mut first = 0;
        for run in &self.runs {
            run_starts.push(first);
            for (position, operation) in &run.timelines {
                boundaries[first + position].push(operation.clone());
            }
            if !run.stamps.is_empty() {
                return None;
            }
            first += run.plan.topology.nodes.len();
        }
        run_starts.push(first);
        Some(CompileSequenceViews {
            nodes,
            boundaries,
            stamps,
            run_starts,
        })
    }

    fn finalize_compiled_whole_step(
        self,
        cuda_device: seismic_cuda::Device,
        reservation: super::WholeStepGraphReservation,
        graph: seismic_cuda::direct::DirectGraph,
        boundaries: &[Vec<TimelineOperation>],
    ) -> CompiledWholeStep {
        let timelines: Box<[CompiledWholeStepTimeline]> = boundaries
            .iter()
            .flat_map(|ops| ops.iter())
            .map(|op| CompiledWholeStepTimeline {
                timeline: Arc::clone(&op.timeline),
                action: op.action,
            })
            .collect();
        assert_eq!(
            timelines.len(),
            graph.words(),
            "compiled whole-step timelines must match DirectGraph word nodes"
        );
        let access: Box<[(Arc<Allocation>, bool)]> = merge_access(self.access)
            .into_iter()
            .filter(|(allocation, write)| *write || !allocation.storage().read_only())
            .collect();
        let tracker = Arc::new(crate::driver::WholeStepTracker::default());
        let mut has_writes = false;
        for (allocation, write) in &access {
            has_writes |= *write;
            allocation.attach_whole_step(&tracker, *write);
        }
        let is_host_gated = graph.is_host_gated();
        let graph = Arc::new(std::sync::Mutex::new(graph));
        let retained: Arc<dyn std::any::Any + Send + Sync> = Arc::new((
            Arc::clone(&graph),
            Arc::clone(&tracker),
            reservation,
            self.runs,
            self.binding_leases,
        ));
        CompiledWholeStep {
            device: self.device,
            cuda_device,
            graph,
            is_host_gated,
            timelines,
            tracker,
            has_writes,
            clean_fill_epoch: AtomicU64::new(u64::MAX),
            clean_quarantine_epoch: AtomicU64::new(u64::MAX),
            access,
            retained,
            fail_next_event_record: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Compute the exact [`seismic_compiler::graph_cost::GraphCensus`] required
    /// to compile this CUDA sequence with [`Self::compile_whole_step`], or
    /// `None` if ineligible (non-CUDA, empty, parks/publishes, stamps, gates, or
    /// transfer waits).
    pub fn whole_step_census(&self) -> Option<seismic_compiler::graph_cost::GraphCensus> {
        if !self.dag_ops.is_empty() {
            return self.whole_step_dag_census();
        }
        if self.runs.is_empty() {
            return None;
        }
        let views = self.prepare_compile_views()?;
        let mut by_boundary = vec![Vec::new(); views.nodes.len() + 1];
        for (run_idx, op) in &self.cuda_external_ops {
            let boundary = views.run_starts[(*run_idx).min(self.runs.len())];
            by_boundary[boundary].push(op.clone());
        }
        let list = SequenceList {
            runs: &self.runs,
            nodes: views.nodes,
            boundaries: views.boundaries,
            stamps: views.stamps,
            cuda_external_ops: &by_boundary,
            has_cuda_external_ops: !self.cuda_external_ops.is_empty(),
            whole_step_hold_budget: None,
            fail_direct_after_external_ops: None,
            access_summary: std::sync::OnceLock::new(),
        };
        super::cuda::whole_sequence_census(&list)
    }

    /// Compute the exact [`seismic_compiler::graph_cost::GraphCensus`] required
    /// to compile this multi-lane DAG CUDA sequence with
    /// [`Self::compile_whole_step_dag`], or `None` if ineligible.
    pub fn whole_step_dag_census(&self) -> Option<seismic_compiler::graph_cost::GraphCensus> {
        if self.dag_ops.is_empty() || !self.cuda_external_ops.is_empty() {
            return None;
        }
        let views = self.prepare_compile_views()?;
        let list = SequenceList {
            runs: &self.runs,
            nodes: views.nodes,
            boundaries: views.boundaries,
            stamps: views.stamps,
            cuda_external_ops: &[],
            has_cuda_external_ops: false,
            whole_step_hold_budget: None,
            fail_direct_after_external_ops: None,
            access_summary: std::sync::OnceLock::new(),
        };
        super::cuda::whole_sequence_dag_census(&list, &self.dag_ops)
    }

    /// Compile this whole-step CUDA sequence into an immutable, zero-rebuild
    /// [`CompiledWholeStep`] replay descriptor that retains all bound
    /// allocations and the authorizing private [`super::GraphHold`], replaying
    /// via a single `cuGraphLaunch`.
    ///
    /// Authorization is checked strictly against `hold`'s private census (NEVER
    /// the device's unrelated total graph budget). Returns `Ok(Err(self))` if
    /// `hold` is `None`, belongs to another device, the device is not CUDA, the
    /// sequence is ineligible, or exceeds `hold`'s private census.
    pub fn compile_whole_step(
        self,
        hold: Option<&Arc<super::GraphHold>>,
    ) -> Result<Result<CompiledWholeStep, Self>, CallError> {
        if !self.dag_ops.is_empty() {
            return self.compile_whole_step_dag(hold);
        }
        let Some(hold) = hold else {
            return Ok(Err(self));
        };
        if !hold.is_for_device(&self.device) {
            tracing::warn!("compile_whole_step refused: GraphHold belongs to a different device");
            return Ok(Err(self));
        }
        if self.runs.is_empty() {
            tracing::warn!("compile_whole_step refused: sequence has no runs");
            return Ok(Err(self));
        }
        let Some(views) = self.prepare_compile_views() else {
            tracing::warn!(
                runs = self.runs.len(),
                in_dag_run = self.in_dag_run,
                gate_waits = self.gate_waits.len(),
                after_transfers = self.after_transfers.len(),
                "compile_whole_step refused: prepare_compile_views returned None"
            );
            return Ok(Err(self));
        };
        let crate::backends::OpenedKind::Cuda(opened) = &self.device.kind else {
            tracing::warn!("compile_whole_step refused: device backend is not CUDA");
            return Ok(Err(self));
        };
        let cuda_device = opened.service().clone();
        let mut by_boundary = vec![Vec::new(); views.nodes.len() + 1];
        for (run_idx, op) in &self.cuda_external_ops {
            let boundary = views.run_starts[(*run_idx).min(self.runs.len())];
            by_boundary[boundary].push(op.clone());
        }
        let list = SequenceList {
            runs: &self.runs,
            nodes: views.nodes,
            boundaries: views.boundaries,
            stamps: views.stamps,
            cuda_external_ops: &by_boundary,
            has_cuda_external_ops: !self.cuda_external_ops.is_empty(),
            whole_step_hold_budget: Some(hold.census()),
            fail_direct_after_external_ops: None,
            access_summary: std::sync::OnceLock::new(),
        };
        let Some(required_census) = super::cuda::whole_sequence_census(&list) else {
            tracing::warn!(
                runs = self.runs.len(),
                "compile_whole_step refused: whole_sequence_census returned None"
            );
            return Ok(Err(self));
        };
        let Some(reservation) = hold.try_reserve_whole_step(required_census) else {
            tracing::warn!(
                ?required_census,
                debited = ?hold.debited_census(),
                capacity = ?hold.census(),
                "compile_whole_step refused: whole-step GraphHold capacity exhausted"
            );
            return Ok(Err(self));
        };
        let _order = self
            .device
            .native
            .order
            .lock()
            .expect("native submission order lock is never poisoned");
        let Some(graph) = super::cuda::compile_whole_sequence(&cuda_device, required_census, &list)? else {
            drop(_order);
            drop(reservation);
            return Ok(Err(self));
        };
        drop(_order);
        let boundaries = list.boundaries;
        let compiled = self.finalize_compiled_whole_step(
            cuda_device,
            reservation,
            graph,
            &boundaries,
        );
        Ok(Ok(compiled))
    }

    /// Compile this multi-lane DAG CUDA sequence into one reusable
    /// [`CompiledWholeStep`] replay descriptor authorized strictly against
    /// `hold`'s private census.
    pub fn compile_whole_step_dag(
        self,
        hold: Option<&Arc<super::GraphHold>>,
    ) -> Result<Result<CompiledWholeStep, Self>, CallError> {
        let Some(hold) = hold else {
            return Ok(Err(self));
        };
        if !hold.is_for_device(&self.device) {
            tracing::warn!("compile_whole_step_dag refused: GraphHold belongs to a different device");
            return Ok(Err(self));
        }
        if self.dag_ops.is_empty() || !self.cuda_external_ops.is_empty() {
            tracing::warn!(
                dag_ops = self.dag_ops.len(),
                cuda_external_ops = self.cuda_external_ops.len(),
                "compile_whole_step_dag refused: invalid DAG op / external op configuration"
            );
            return Ok(Err(self));
        }
        let Some(views) = self.prepare_compile_views() else {
            tracing::warn!(
                runs = self.runs.len(),
                dag_ops = self.dag_ops.len(),
                in_dag_run = self.in_dag_run,
                gate_waits = self.gate_waits.len(),
                after_transfers = self.after_transfers.len(),
                "compile_whole_step_dag refused: prepare_compile_views returned None"
            );
            return Ok(Err(self));
        };
        let crate::backends::OpenedKind::Cuda(opened) = &self.device.kind else {
            tracing::warn!("compile_whole_step_dag refused: device backend is not CUDA");
            return Ok(Err(self));
        };
        let cuda_device = opened.service().clone();
        let list = SequenceList {
            runs: &self.runs,
            nodes: views.nodes,
            boundaries: views.boundaries,
            stamps: views.stamps,
            cuda_external_ops: &[],
            has_cuda_external_ops: false,
            whole_step_hold_budget: Some(hold.census()),
            fail_direct_after_external_ops: None,
            access_summary: std::sync::OnceLock::new(),
        };
        let Some(required_census) = super::cuda::whole_sequence_dag_census(&list, &self.dag_ops) else {
            tracing::warn!(
                dag_ops = self.dag_ops.len(),
                runs = self.runs.len(),
                "compile_whole_step_dag refused: whole_sequence_dag_census returned None"
            );
            return Ok(Err(self));
        };
        let Some(reservation) = hold.try_reserve_whole_step(required_census) else {
            tracing::warn!(
                ?required_census,
                debited = ?hold.debited_census(),
                capacity = ?hold.census(),
                "compile_whole_step_dag refused: whole-step GraphHold capacity exhausted"
            );
            return Ok(Err(self));
        };
        let _order = self
            .device
            .native
            .order
            .lock()
            .expect("native submission order lock is never poisoned");
        let Some(graph) = super::cuda::compile_whole_dag_sequence(
            &cuda_device,
            required_census,
            &list,
            &self.dag_ops,
        )?
        else {
            drop(_order);
            drop(reservation);
            return Ok(Err(self));
        };
        drop(_order);
        Ok(Ok(self.finalize_compiled_whole_step(
            cuda_device,
            reservation,
            graph,
            &[],
        )))
    }

    /// Submit every queued run without waiting. The completion reports the
    /// outcome of all of them.
    pub fn submit(self) -> Result<NativeGraphCompletion, CallError> {
        self.submit_observed(false)
    }

    /// Submit every queued run and return both its [`NativeGraphCompletion`]
    /// and a [`super::transfer::TransferSync`] signal fence (`DeviceAndHost` on
    /// CUDA/Metal/Vulkan, `HostOnly` on CPU) usable by downstream
    /// `Transfer::copy_after`, `NativeGraphSequence::wait_fence`, or
    /// `seismic_io::IoPlane::reserve_bus_until_fence`.
    pub fn submit_signaled(
        self,
    ) -> Result<(NativeGraphCompletion, super::transfer::TransferSync), CallError> {
        self.submit_inner(false, true)
            .map(|(completion, fence)| (completion, fence.expect("signal=true yields a fence")))
    }

    /// [`Self::submit`], observing the work's device interval where
    /// `observed` (a measurement's).
    pub(super) fn submit_observed(self, observed: bool) -> Result<NativeGraphCompletion, CallError> {
        self.submit_inner(observed, false).map(|(completion, _)| completion)
    }

    fn submit_inner(
        self,
        observed: bool,
        signal: bool,
    ) -> Result<(NativeGraphCompletion, Option<super::transfer::TransferSync>), CallError> {
        if !self.dag_ops.is_empty() {
            return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                "multi-lane DAG NativeGraphSequence must be compiled via compile_whole_step_dag, not submit()"
                    .into(),
            )));
        }
        let access = merge_access(self.access);
        for (_, operation) in &self.gate_waits {
            operation.timeline.await_at(operation.value);
        }
        // Static plan retention for replay caches (loaded kernel modules only;
        // never pins dynamic timelines or per-run storage in `Replay._retained`).
        let plan_retained: Arc<dyn std::any::Any + Send + Sync> = Arc::new(
            self.runs
                .iter()
                .map(|run| run.plan.clone())
                .collect::<Vec<_>>(),
        );
        // Transfer the runs' storage, timelines, and stamps into the
        // completion-owned `BindingLease` BEFORE matching/updating/issuing so
        // they stay alive through proven completion (or quarantine on an
        // unfenced partial issue) without ever entering replay caches.
        let runs = Arc::new(self.runs);
        let mut lease = super::graph_replays::BindingLease::new();
        lease.push(runs.clone());
        for (_, op) in &self.gate_waits {
            lease.push(op.timeline.clone());
        }
        let nodes = runs
            .iter()
            .enumerate()
            .flat_map(|(run, queued)| {
                (0..queued.plan.topology.nodes.len()).map(move |node| (run, node))
            })
            .collect::<Vec<_>>();
        // A run's operation before its node `n` is at the boundary before
        // that node's dispatch; the runs' dispatches follow one another.
        let mut boundaries = vec![Vec::new(); nodes.len() + 1];
        let mut stamps = vec![Vec::new(); nodes.len() + 1];
        let mut run_starts = Vec::with_capacity(runs.len() + 1);
        let mut first = 0;
        for run in runs.iter() {
            run_starts.push(first);
            for (position, operation) in &run.timelines {
                boundaries[first + position].push(operation.clone());
            }
            for (position, stamp) in &run.stamps {
                stamps[first + position].push(stamp.clone());
            }
            first += run.plan.topology.nodes.len();
        }
        run_starts.push(first);
        for (run_idx, operation) in &self.gate_waits {
            let boundary = run_starts[(*run_idx).min(runs.len())];
            boundaries[boundary].push(operation.clone());
        }
        let has_cuda_external_ops = !self.cuda_external_ops.is_empty();
        let cuda_external_ops = has_cuda_external_ops.then(|| {
            let mut by_boundary = vec![Vec::new(); nodes.len() + 1];
            for (run_idx, op) in self.cuda_external_ops {
                let boundary = run_starts[run_idx.min(runs.len())];
                by_boundary[boundary].push(op);
            }
            Arc::new(by_boundary)
        });
        if let Some(ops) = &cuda_external_ops {
            lease.push(ops.clone());
        }
        let list = SequenceList {
            runs: &runs,
            nodes,
            boundaries,
            stamps,
            cuda_external_ops: cuda_external_ops.as_deref().map_or(&[], Vec::as_slice),
            has_cuda_external_ops,
            // Direct `submit()` carries no private whole-step `GraphHold`;
            // whole-step sequences without a compiled descriptor fall back to
            // direct stream launch rather than borrowing unrelated device budget.
            whole_step_hold_budget: None,
            fail_direct_after_external_ops: self.fail_direct_after_external_ops,
            access_summary: std::sync::OnceLock::new(),
        };
        let submit_result = if signal {
            super::submit_signaled_after_transfers_with_copies(
                &list,
                &access,
                plan_retained,
                lease,
                1,
                observed,
                self.queue,
                &self.after_transfers,
                &self.leading_copies,
            )
            .map(|(sub, fence)| (sub, Some(fence)))
        } else {
            super::submit_after_transfers_with_copies(
                &list,
                &access,
                plan_retained,
                lease,
                1,
                observed,
                self.queue,
                &self.after_transfers,
                &self.leading_copies,
            )
            .map(|sub| (sub, None))
        };
        match submit_result {
            Ok((submission, fence)) => {
                // The binding leases only fixed placement until the submission
                // recorded its fences: they end here, and a slab freed or a
                // region shrunk from now on is released physically once the
                // work completes. `runs` and `cuda_external_ops` are owned by
                // `submission`'s completion-bound `BindingLease`.
                drop(self.binding_leases);
                Ok((NativeGraphCompletion { submission }, fence))
            }
            Err(err) => {
                if matches!(err, CallError::Unfenced { .. }) {
                    // GPU work may already be in flight with no completion
                    // fence: permanently retain binding leases across Drop so
                    // unquiesced GPU work cannot touch freed storage.
                    std::mem::forget(self.binding_leases);
                }
                Err(err)
            }
        }
    }
}

/// Immutable, pre-validated whole-step CUDA `DirectGraph` replay descriptor
/// retaining all bound allocations, external-op module owners, and its private
/// `GraphHold`, launching in one `cuGraphLaunch` without per-step sequence
/// reconstruction.
/// Dynamic timeline binding passed to [`CompiledWholeStep::launch_with_timelines`]
/// matching the compiled sequence's `Wait` / `Signal` timeline operations in
/// exact order.
#[derive(Clone)]
pub enum WholeStepTimelineBinding {
    Wait {
        timeline: Arc<TimelineHost<super::timeline::Gate>>,
        value: u64,
    },
    Signal {
        timeline: Arc<TimelineHost<super::timeline::Reached>>,
        value: u64,
    },
}

struct CompiledWholeStepTimeline {
    timeline: Arc<TimelineInner>,
    action: TimelineAction,
}

pub struct CompiledWholeStep {
    device: Arc<DeviceInner>,
    cuda_device: seismic_cuda::Device,
    graph: Arc<std::sync::Mutex<seismic_cuda::direct::DirectGraph>>,
    is_host_gated: bool,
    timelines: Box<[CompiledWholeStepTimeline]>,
    tracker: Arc<crate::driver::WholeStepTracker>,
    has_writes: bool,
    /// Last `WholeStepTracker::fill_epoch` verified to have zero active
    /// `NativeQueue::Fill` fences across `access` (`u64::MAX` = unverified).
    clean_fill_epoch: AtomicU64,
    /// Last `WholeStepTracker::global_quarantine_epoch` verified to have zero
    /// conflicting quarantined trackers attached to any allocation in `access`.
    clean_quarantine_epoch: AtomicU64,
    /// Pre-filtered merged allocation access list (excluding immutable
    /// read-only storage) consulted only when `fill_epoch` or
    /// `global_quarantine_epoch` advances.
    access: Box<[(Arc<Allocation>, bool)]>,
    retained: Arc<dyn std::any::Any + Send + Sync>,
    fail_next_event_record: std::sync::atomic::AtomicBool,
}

impl CompiledWholeStep {
    /// Inject a post-launch event-record failure on the next [`Self::launch`]
    /// call to verify non-blocking `Unfenced` / `Uncertain` quarantine without
    /// deadlocking on a parked `start_gate`.
    pub fn fail_next_event_record(&self) {
        self.fail_next_event_record
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// Launch this compiled whole-step graph on the compute stream (1
    /// `cuGraphLaunch` + 1 `cuEventRecord`), preserving cross-queue allocation
    /// hazards in O(1) steady-state via [`crate::driver::WholeStepTracker`] and
    /// never synchronizing the stream on post-launch event-record failure.
    pub fn launch(&self) -> Result<NativeGraphCompletion, CallError> {
        self.launch_with_timelines(&[])
    }

    /// Variant of [`Self::launch`] that binds dynamic `Wait`/`Signal`
    /// timeline word nodes via `cuGraphExecBatchMemOpNodeSetParams` before
    /// issuing the whole-step graph.
    pub fn launch_with_timelines(
        &self,
        bindings: &[WholeStepTimelineBinding],
    ) -> Result<NativeGraphCompletion, CallError> {
        if bindings.len() != self.timelines.len() {
            return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                format!(
                    "compiled whole-step expected {} timeline bindings, got {}",
                    self.timelines.len(),
                    bindings.len()
                ),
            )));
        }
        for (idx, (expected, binding)) in self.timelines.iter().zip(bindings).enumerate() {
            let (tl, action) = match binding {
                WholeStepTimelineBinding::Wait { timeline, .. } => {
                    (timeline.inner(), TimelineAction::Wait)
                }
                WholeStepTimelineBinding::Signal { timeline, .. } => {
                    (timeline.inner(), TimelineAction::Signal)
                }
            };
            if expected.action != action || !Arc::ptr_eq(&expected.timeline, tl) {
                return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                    format!("compiled whole-step timeline binding {idx} mismatched"),
                )));
            }
        }
        self.device
            .pending_slab_repairs
            .flush()
            .map_err(CallError::Execution)?;
        if self.is_host_gated && self.cuda_device.has_changing_memory_pending() {
            self.cuda_device.wait_for_changing_memory();
        }
        let permit = self
            .tracker
            .acquire_for_launch(self.has_writes)
            .map_err(CallError::Execution)?;
        let _order = self
            .device
            .native
            .order
            .lock()
            .expect("native submission order lock is never poisoned");
        // Re-verify terminal quarantine under submission order so a second
        // concurrent permit on this graph or a different graph sharing a
        // mutable binding can never issue after an unfenced fault.
        self.tracker
            .check_not_quarantined()
            .map_err(CallError::Execution)?;
        let q_epoch = crate::driver::WholeStepTracker::global_quarantine_epoch();
        if self.clean_quarantine_epoch.load(Ordering::Acquire) != q_epoch {
            for (allocation, write) in &self.access {
                allocation
                    .check_whole_step_quarantine(*write)
                    .map_err(CallError::Execution)?;
            }
            self.clean_quarantine_epoch.store(q_epoch, Ordering::Release);
        }
        let queue = NativeQueue::Compute;
        let fill_epoch = self.tracker.fill_epoch();
        let mut after: Vec<Arc<dyn crate::completion::DeviceCompletion>> = Vec::new();
        if self.clean_fill_epoch.load(Ordering::Acquire) != fill_epoch {
            for (allocation, write) in &self.access {
                allocation
                    .queue_order_into(queue, *write, &mut after)
                    .map_err(CallError::Execution)?;
            }
            if after.is_empty() {
                self.clean_fill_epoch.store(fill_epoch, Ordering::Release);
            }
        }
        let after_subs: Vec<&seismic_cuda::direct::DirectSubmission> = after
            .iter()
            .map(|fence| super::cuda::cuda_submission(fence.as_ref()))
            .collect();
        let mut graph = self
            .graph
            .lock()
            .expect("compiled whole-step graph lock is never poisoned");
        let mut gates = Vec::new();
        for (idx, binding) in bindings.iter().enumerate() {
            let (tl, action, value) = match binding {
                WholeStepTimelineBinding::Wait { timeline, value } => {
                    gates.push((Arc::clone(timeline.inner()), *value));
                    (timeline.inner(), TimelineAction::Wait, *value)
                }
                WholeStepTimelineBinding::Signal { timeline, value } => {
                    (timeline.inner(), TimelineAction::Signal, *value)
                }
            };
            if let Err(e) =
                super::cuda::bind_whole_sequence_word(&mut graph, idx, tl, action, value)
            {
                drop(graph);
                drop(permit);
                return Err(CallError::Execution(e));
            }
        }
        for (tl, value) in &gates {
            tl.await_at(*value);
        }
        let inject_fail = self
            .fail_next_event_record
            .swap(false, std::sync::atomic::Ordering::SeqCst);
        let launch_result = seismic_cuda::direct::DirectBatch::launch_whole_step_no_sync(
            &self.cuda_device,
            seismic_cuda::NativeStream::Compute,
            &graph,
            &after_subs,
            inject_fail,
        );
        drop(graph);
        match launch_result {
            Ok(committed) => {
                self.device.native.record_whole_step_replay();
                let submission = super::NativeSubmission::from_cuda_direct_with_gates(
                    committed,
                    Arc::clone(&self.retained),
                    gates,
                );
                let completion = submission.completion();
                permit.finish_ok(completion, self.has_writes);
                Ok(NativeGraphCompletion { submission })
            }
            Err(seismic_cuda::direct::WholeStepLaunchError::NotSubmitted(e)) => {
                drop(permit);
                Err(CallError::Execution(e))
            }
            Err(seismic_cuda::direct::WholeStepLaunchError::IssuedUnfenced(fence)) => {
                // The GPU graph was already launched and may be parked at
                // `start_gate`: permanently retain the graph, module owners,
                // private `WholeStepGraphReservation`, all bound allocations,
                // AND the whole-step encoding permit across Drop so neither host
                // reuse nor storage reclamation can race unquiesced GPU work.
                std::mem::forget(Arc::clone(&self.retained));
                permit.quarantine_unfenced(fence.clone());
                Err(CallError::Unfenced {
                    issue: Box::new(CallError::Execution(fence.clone())),
                    fence,
                })
            }
        }
    }
}

/// One queued run: its plan's sealed nodes over the storage it binds.
struct QueuedRun {
    plan: Arc<NativeGraphPlan>,
    /// Per port, the bound tensor (`None` for graph locals).
    externals: Vec<Option<External>>,
    /// Each port bound to a slab view, with what it reaches (the
    /// encodings order by it).
    slabs: Vec<(usize, Arc<crate::api::tensor::SlabReach>)>,
    workspace: Option<Arc<Allocation>>,
    /// The slot's workspace record table (`NativeGraphSlot::workspace_records`).
    workspace_records: Option<Arc<Allocation>>,
    sync: Option<Arc<Allocation>>,
    upload: Option<UploadRegion>,
    outputs: Option<Arc<Allocation>>,
    /// Its timeline operations, each with the node it precedes; a park's
    /// last at its node.
    timelines: Vec<(usize, TimelineOperation)>,
    /// Where it is sampled, its plan's marks' stamps, each with the node it
    /// precedes; held until its work completes.
    stamps: Vec<(usize, Stamp)>,
    /// The launches, (node, ordinal), its launch conditions leave out, read
    /// when the run is queued.
    left_out: Vec<(usize, usize)>,
    /// Its slot's graphs in the device's graph budget, held until the run
    /// is recorded and replayed, and the form of its layout's graph there.
    hold: Arc<super::SlotGraphs>,
    /// Whether any written external port overlaps another external port.
    cross_port_alias: bool,
}

/// Physical ABI binding resolved for one site of a [`QueuedRun`].
struct ResolvedSite<'s> {
    allocation: &'s Allocation,
    offset: u64,
    abi_bytes: u64,
    lease: Option<(u64, super::graph_replays::WeakDep)>,
}

/// Single-owner physical site resolution shared by [`QueuedRun::dispatch`] and
/// [`QueuedRun::buffer_views`]: derives `(allocation, offset, physical ABI
/// extent, lease)` together so dispatch and replay-binding metadata never
/// disagree. Record-port and workspace-record sites bind their address table
/// with extent `record_table_bytes(count)` (keeping payload reach/lifetime
/// separate via `Records`); direct views bind their payload allocation with
/// extent `site_bytes` and carry any pooled `SlabHold`.
fn resolve_site_binding<'s>(
    externals: &'s [Option<External>],
    workspace: &'s Option<Arc<Allocation>>,
    workspace_records: &'s Option<Arc<Allocation>>,
    sync: &'s Option<Arc<Allocation>>,
    upload: &'s Option<UploadRegion>,
    outputs: &'s Option<Arc<Allocation>>,
    region: Region,
    offset: u64,
    site_bytes: u64,
    records: SiteRecords,
) -> ResolvedSite<'s> {
    let alloc = |slot: &'s Option<Arc<Allocation>>| {
        &**slot
            .as_ref()
            .expect("a planned graph storage region is present")
    };
    let external = |port: u32| {
        externals[port as usize]
            .as_ref()
            .expect("attach bound every external port")
    };
    match (region, records) {
        (Region::External(port), SiteRecords::Port(count)) => {
            let records = external(port)
                .records
                .as_ref()
                .expect("binding a record port forms its records");
            let entry = offset / records.record;
            ResolvedSite {
                allocation: &*records.table,
                offset: records.table_offset + seismic_lang::registry::record_table_entry(entry),
                abi_bytes: seismic_lang::registry::record_table_bytes(count)
                    .expect("sealed record port count fits u64"),
                lease: None,
            }
        }
        (Region::Workspace, SiteRecords::Workspace { records, table }) => ResolvedSite {
            allocation: alloc(workspace_records),
            offset: table,
            abi_bytes: seismic_lang::registry::record_table_bytes(records.get())
                .expect("sealed workspace record count fits u64"),
            lease: None,
        },
        (Region::External(port), SiteRecords::None) => {
            let ext = external(port);
            ResolvedSite {
                allocation: &*ext.allocation,
                offset: ext.offset + offset,
                abi_bytes: site_bytes,
                lease: ext.slab_hold.as_ref().map(|hold| {
                    (
                        hold.identity(),
                        Arc::downgrade(hold) as super::graph_replays::WeakDep,
                    )
                }),
            }
        }
        (Region::Workspace, SiteRecords::None) => ResolvedSite {
            allocation: alloc(workspace),
            offset,
            abi_bytes: site_bytes,
            lease: None,
        },
        (Region::Sync, SiteRecords::None) => ResolvedSite {
            allocation: alloc(sync),
            offset,
            abi_bytes: site_bytes,
            lease: None,
        },
        (Region::Upload, SiteRecords::None) => ResolvedSite {
            allocation: &**upload
                .as_ref()
                .expect("a planned graph storage region is present")
                .kernel_allocation(),
            offset,
            abi_bytes: site_bytes,
            lease: None,
        },
        (Region::Outputs, SiteRecords::None) => ResolvedSite {
            allocation: alloc(outputs),
            offset,
            abi_bytes: site_bytes,
            lease: None,
        },
        (region, records) => unreachable!("a {records:?} record site in {region:?}"),
    }
}

/// The tensor a queued run binds to an external port.
struct External {
    allocation: Arc<Allocation>,
    /// Storage the host reads launch conditions (`HostWord::Port`) from: the
    /// paired pinned host allocation for mirrored uploads, else `allocation`.
    condition_allocation: Arc<Allocation>,
    /// The view's first byte.
    offset: u64,
    /// Where a record port binds the port, the view's records.
    records: Option<Arc<Records>>,
    /// Pooled slab lease (`SlabHold`) when the bound view lies inside a shared
    /// `PoolBlock` allocation. Kept alive inside `QueuedRun` (owned by
    /// `BindingLease` through submission completion) so the granule cannot be
    /// reassigned while in flight, and exposed as a `WeakDep` + monotonic
    /// lease identity to graph replay caches.
    slab_hold: Option<Arc<crate::pool::SlabHold>>,
}

impl QueuedRun {
    /// The tensor bound to external port `port`.
    fn external(&self, port: u32) -> &External {
        self.externals[port as usize]
            .as_ref()
            .expect("attach bound every external port")
    }

    /// What device work reaches through the slab view bound to `port`,
    /// where a slab view is bound there.
    fn slab(&self, port: u32) -> Option<&crate::api::tensor::SlabReach> {
        self.slabs
            .iter()
            .find(|(slabbed, _)| *slabbed == port as usize)
            .map(|(_, slab)| &**slab)
    }

    /// The records of the tensor bound to `port`, which a record port binds.
    fn records(&self, port: u32) -> &Records {
        self.external(port)
            .records
            .as_ref()
            .expect("binding a record port forms its records")
    }

    fn resolve_site<'s>(&'s self, region: Region, offset: u64, site_bytes: u64, records: SiteRecords) -> ResolvedSite<'s> {
        resolve_site_binding(
            &self.externals,
            &self.workspace,
            &self.workspace_records,
            &self.sync,
            &self.upload,
            &self.outputs,
            region,
            offset,
            site_bytes,
            records,
        )
    }

    /// Node `node`; the buffers its kernel binds are appended to `buffers`
    /// (`DispatchList::dispatch`).
    fn dispatch<'s>(&'s self, node_idx: usize, buffers: &mut Vec<(&'s Allocation, u64)>) -> Dispatch<'s> {
        let node = &self.plan.topology.nodes[node_idx];
        let kernel = &self.plan.kernels[node_idx];
        kernel.bind(
            node.sites.iter().enumerate().map(|(i, site)| {
                let idx = node.site_base + i;
                let resolved = self.resolve_site(
                    site.region,
                    self.plan.site_offsets[idx],
                    self.plan.site_bytes[idx],
                    self.plan.site_records[idx],
                );
                (resolved.allocation, resolved.offset)
            }),
            buffers,
        );
        Dispatch {
            kernel,
            words: self.plan.node_words(node_idx),
            launches: self.plan.node_launches(node_idx),
            rounds: self.plan.rounds[node_idx],
            representations: &node.representations,
        }
    }

    /// Physical ABI buffer extent and optional suballocation lease
    /// `(SlabHold::identity(), WeakDep)` for each ABI-bound buffer of `node_idx`.
    fn buffer_views(
        &self,
        node_idx: usize,
        views: &mut Vec<(u64, Option<(u64, super::graph_replays::WeakDep)>)>,
    ) {
        let node = &self.plan.topology.nodes[node_idx];
        let kernel = &self.plan.kernels[node_idx];
        kernel.bind(
            node.sites.iter().enumerate().map(|(i, site)| {
                let idx = node.site_base + i;
                let resolved = self.resolve_site(
                    site.region,
                    self.plan.site_offsets[idx],
                    self.plan.site_bytes[idx],
                    self.plan.site_records[idx],
                );
                (resolved.abi_bytes, resolved.lease)
            }),
            views,
        );
    }

    /// Whether host-written launch condition `condition` holds as the host
    /// reads its word now.
    fn holds(&self, condition: &LaunchCondition) -> bool {
        let (allocation, base) = match condition.word {
            HostWord::Port(port) => {
                let external = self.external(port);
                (&*external.condition_allocation, external.offset)
            }
            HostWord::Upload => (&*self.upload.as_ref().expect("a run reading its upload region holds one").host, 0),
        };
        super::condition_holds(allocation, base + condition.offset, condition.encoded)
    }

    /// Whether a park or publication node encodes for this run: a publication
    /// with explicit conditions (`NativeGraphDraft::publish_under`) encodes
    /// when all of them hold; otherwise a park encodes with its following call
    /// and an unconditional publication with its preceding call
    /// (`validate_park`: a publication follows a call).
    fn encodes_park(&self, node: usize, position: usize, publishes: bool) -> bool {
        if publishes {
            let conditions = self.plan.topology.timeline_conditions(node);
            if !conditions.is_empty() {
                return conditions.iter().all(|condition| self.holds(&condition.launch()));
            }
        }
        let call = position - usize::from(publishes);
        self.plan
            .node_launches(call)
            .iter()
            .enumerate()
            .any(|(ordinal, launch)| launch.is_some() && self.encodes(call, ordinal))
    }

    /// The launches, (node, ordinal), whose launch conditions' words, as
    /// the host reads them now, leave them out.
    fn left_out(&self) -> Vec<(usize, usize)> {
        if self.plan.conditions.is_empty() {
            return Vec::new();
        }
        (0..self.plan.topology.nodes.len())
            .flat_map(|node| {
                self.plan
                    .node_launch_range(node)
                    .enumerate()
                    .filter(|&(_, launch)| !self.plan.launch_conditions(launch).iter().all(|c| self.holds(c)))
                    .map(move |(ordinal, _)| (node, ordinal))
            })
            .collect()
    }

    /// Whether launch `ordinal` of node `node` is encoded.
    fn encodes(&self, node: usize, ordinal: usize) -> bool {
        !self.left_out.contains(&(node, ordinal))
    }
}

/// A sequence's runs as the encoder reads them: every node of every run.
struct SequenceList<'a> {
    runs: &'a [QueuedRun],
    /// (run, node) of each dispatch, in order.
    nodes: Vec<(usize, usize)>,
    /// Per dispatch boundary (before dispatch `i`, `nodes.len()` after the
    /// last), the timeline operations there, in run order.
    boundaries: Vec<Vec<TimelineOperation>>,
    /// Per dispatch boundary, the sampled runs' stamps there, in run order.
    stamps: Vec<Vec<Stamp>>,
    /// Per dispatch boundary, external CUDA ops (`DirectExternalOp`) placed
    /// there, in order. Empty when `has_cuda_external_ops == false`.
    cuda_external_ops: &'a [Vec<seismic_cuda::DirectExternalOp>],
    has_cuda_external_ops: bool,
    whole_step_hold_budget: Option<GraphCensus>,
    fail_direct_after_external_ops: Option<usize>,
    /// Per-sequence access summary for hazard scheduling (Metal and Vulkan),
    /// computed lazily on first [`DispatchList::reaches`] call so CUDA pays
    /// zero per-step cost:
    /// - `written_groups`: access groups written by at least one dispatch.
    ///   Strictly read-only sites are omitted from `reaches`.
    /// - `plain_groups`: access groups touched by any non-slab binding.
    /// A slab site whose pool access group (`table`) is not in `plain_groups`
    /// is summarized in O(1) via `SlabReach::extend_logical` (emitting exact
    /// physical bytes for any leading lent slabs and one logical range for all
    /// pool slabs).
    access_summary: std::sync::OnceLock<SequenceAccessSummary>,
}

struct SequenceAccessSummary {
    written_groups: std::collections::HashSet<usize>,
    plain_groups: std::collections::HashSet<usize>,
}

impl SequenceAccessSummary {
    fn of(runs: &[QueuedRun], nodes: &[(usize, usize)]) -> Self {
        let mut written_groups = std::collections::HashSet::new();
        let mut plain_groups = std::collections::HashSet::new();
        for &(run_idx, node_idx) in nodes {
            let run = &runs[run_idx];
            let static_node = &run.plan.topology.nodes[node_idx];
            let kernel = &run.plan.kernels[node_idx];
            if let Some(scalars) = &kernel.scalars {
                let g = scalars.slots.access_identity();
                written_groups.insert(g);
                plain_groups.insert(g);
            }
            for (buffer, site) in static_node.sites.iter().enumerate() {
                let writes = kernel.writes(buffer);
                let idx = static_node.site_base + buffer;
                match (site.region, run.plan.site_records[idx]) {
                    (Region::External(port), SiteRecords::Port(_)) => {
                        let records = run.records(port);
                        if let Some(slab) = run.slab(port) {
                            if writes {
                                written_groups.insert(records.table.access_identity());
                                written_groups.extend(slab.lender_groups.iter().copied());
                            }
                        } else if let Some((storage, _)) = &records.storage {
                            let g = storage.access_identity();
                            plain_groups.insert(g);
                            if writes {
                                written_groups.insert(g);
                            }
                        }
                    }
                    (Region::External(port), SiteRecords::None) => {
                        let g = run.external(port).allocation.access_identity();
                        if let Some(slab) = run.slab(port) {
                            if writes {
                                written_groups.insert(g);
                                written_groups.extend(slab.lender_groups.iter().copied());
                            }
                        } else {
                            plain_groups.insert(g);
                            if writes {
                                written_groups.insert(g);
                            }
                        }
                    }
                    (Region::Workspace, _) => {
                        if let Some(allocation) = &run.workspace {
                            let g = allocation.access_identity();
                            plain_groups.insert(g);
                            if writes {
                                written_groups.insert(g);
                            }
                        }
                    }
                    (Region::Sync, _) => {
                        if let Some(allocation) = &run.sync {
                            let g = allocation.access_identity();
                            plain_groups.insert(g);
                            if writes {
                                written_groups.insert(g);
                            }
                        }
                    }
                    (Region::Upload, _) => {
                        if let Some(upload) = &run.upload {
                            let g = upload.kernel_allocation().access_identity();
                            plain_groups.insert(g);
                            if writes {
                                written_groups.insert(g);
                            }
                        }
                    }
                    (Region::Outputs, SiteRecords::None) => {
                        if let Some(allocation) = &run.outputs {
                            let g = allocation.access_identity();
                            plain_groups.insert(g);
                            if writes {
                                written_groups.insert(g);
                            }
                        }
                    }
                    (region, records) => unreachable!("a {records:?} record site in {region:?}"),
                }
            }
        }
        Self {
            written_groups,
            plain_groups,
        }
    }

    fn slab_written(&self, table_group: usize, slab: &crate::api::tensor::SlabReach) -> bool {
        self.written_groups.contains(&table_group)
            || slab
                .lender_groups
                .iter()
                .any(|group| self.written_groups.contains(group))
    }

    fn slab_is_logical(&self, table_group: usize) -> bool {
        !self.plain_groups.contains(&table_group)
    }
}

/// The device's [`GraphCost`] and the incoming [`GraphCensus`] of a recorded
/// CUDA graph for `layout`.
pub(super) fn layout_graph_cost_and_census(
    layout: &Arc<super::LayoutGraph>,
) -> (seismic_compiler::graph_cost::GraphCost, GraphCensus) {
    let cost = layout
        .plans
        .first()
        .map_or(seismic_compiler::graph_cost::GraphCost::None, |plan| plan.device.graph_cost);
    let launches = layout
        .plans
        .iter()
        .map(|plan| {
            (0..plan.topology.nodes.len())
                .map(|i| plan.node_launches(i).len() as u64)
                .sum::<u64>()
        })
        .max()
        .unwrap_or(0);
    (cost, GraphCensus { graphs: 1, launches, arguments: 0, largest: 0 })
}

/// Record the CUDA graph of a run of `layout`, whose nodes are the
/// launches its form holds, which its plans make, over placeholder storage
/// a replay binds to its run's ([`PlaceholderRun`], `cuda::record_run`):
/// as a run first needs one, with no device work queued
/// (`graph_replays::Replays::record`). Returns its shape's key with it.
pub(super) fn record_layout(layout: &Arc<super::LayoutGraph>) -> Result<(Vec<u64>, seismic_cuda::direct::DirectGraph), ExecutionError> {
    over_placeholders(layout, |device, runs, placeholder| super::cuda::record_run(device, runs, placeholder))?
}

/// `f` of a CUDA device, a run of each of `layout`'s plans over one
/// placeholder allocation ([`PlaceholderRun`]), and that placeholder.
fn over_placeholders<R>(
    layout: &Arc<super::LayoutGraph>,
    f: impl FnOnce(&seismic_cuda::Device, &[PlaceholderRun<'_>], &Allocation) -> R,
) -> Result<R, ExecutionError> {
    let plans = &layout.plans;
    assert!(
        plans.iter().all(|plan| plan.shape.layout == plans[0].shape.layout && plan.graphed()),
        "a graph is one layout's, of plans that replay graphs"
    );
    let device = &plans[0].device;
    let crate::backends::OpenedKind::Cuda(opened) = &device.kind else {
        unreachable!("only CUDA records a layout's graph");
    };
    // Reuse the device's permanent recording placeholder (allocated and
    // accounted once on `NativeState`), so newly instantiated graphs never
    // hold an immediately freed device pointer in disabled or upload nodes.
    let placeholder = device.native.recording_placeholder(device)?;
    let runs = plans
        .iter()
        .map(|plan| PlaceholderRun { plan, placeholder: &placeholder, layout })
        .collect::<Vec<_>>();
    Ok(f(opened.service(), &runs, &placeholder))
}

/// A sealed plan's run over placeholder storage: every buffer it binds at
/// `placeholder`, with its sealed words and geometry and every launch
/// encoded. A layout's graph is recorded from it ([`record_layout`]); the
/// run's addresses and encoding are parameters a replay sets, so its
/// graphs are those of every run of its shape.
struct PlaceholderRun<'a> {
    plan: &'a NativeGraphPlan,
    placeholder: &'a Allocation,
    /// Its layout's graph (`super::LayoutForms`).
    layout: &'a Arc<super::LayoutGraph>,
}

impl DispatchList for PlaceholderRun<'_> {
    fn count(&self) -> usize {
        self.plan.topology.nodes.len()
    }

    fn dispatch<'s>(&'s self, index: usize, buffers: &mut Vec<(&'s Allocation, u64)>) -> Dispatch<'s> {
        let node = &self.plan.topology.nodes[index];
        let kernel = &self.plan.kernels[index];
        kernel.bind(node.sites.iter().map(|_| (self.placeholder, 0)), buffers);
        Dispatch {
            kernel,
            words: self.plan.node_words(index),
            launches: self.plan.node_launches(index),
            rounds: self.plan.rounds[index],
            representations: &node.representations,
        }
    }

    fn encodes(&self, _index: usize, _ordinal: usize) -> bool {
        true
    }

    /// Static per-region byte reaches of call `index` for CUDA DAG hazard
    /// analysis: synthetic allocation identities (bit 63 set so they never
    /// collide with real allocations such as scalar-result slots) distinguish
    /// the four disjoint graph storage regions and each external port. Runs
    /// whose bound external ports alias a written port fall back to
    /// stream-ordered launch (`PlanRun::cross_port_alias`).
    fn reaches(&self, index: usize, reaches: &mut Vec<Reach>) {
        const SYNTH_WORKSPACE: u64 = (1u64 << 63) | 1;
        const SYNTH_SYNC: u64 = (1u64 << 63) | 2;
        const SYNTH_UPLOAD: u64 = (1u64 << 63) | 3;
        const SYNTH_OUTPUTS: u64 = (1u64 << 63) | 4;
        const SYNTH_EXTERNAL: u64 = (1u64 << 63) | 5;
        let static_node = &self.plan.topology.nodes[index];
        for (buffer, site) in static_node.sites.iter().enumerate() {
            let idx = static_node.site_base + buffer;
            let site_bytes = self.plan.site_bytes[idx];
            let site_offset = self.plan.site_offsets[idx];
            let site_records = self.plan.site_records[idx];
            let (allocation, offset, bytes, through) = match (site.region, site_records) {
                (Region::External(port), SiteRecords::Port(count)) => {
                    if count == 0 {
                        continue;
                    }
                    // Record size is bound per run; conservatively cover the
                    // whole external port so all writes/reads on that port order.
                    (SYNTH_EXTERNAL + u64::from(port), 0, u64::MAX / 2, Through::Slab)
                }
                (Region::Workspace, SiteRecords::Workspace { .. }) => {
                    (SYNTH_WORKSPACE, site_offset, site_bytes, Through::Slab)
                }
                (Region::External(port), SiteRecords::None) => {
                    (SYNTH_EXTERNAL + u64::from(port), site_offset, site_bytes, Through::Binding)
                }
                (Region::Workspace, SiteRecords::None) => {
                    (SYNTH_WORKSPACE, site_offset, site_bytes, Through::Binding)
                }
                (Region::Sync, SiteRecords::None) => {
                    (SYNTH_SYNC, site_offset, site_bytes, Through::Binding)
                }
                (Region::Upload, SiteRecords::None) => {
                    (SYNTH_UPLOAD, site_offset, site_bytes, Through::Binding)
                }
                (Region::Outputs, SiteRecords::None) => {
                    (SYNTH_OUTPUTS, site_offset, site_bytes, Through::Binding)
                }
                (region, records) => unreachable!("a {records:?} record site in {region:?}"),
            };
            reaches.push(Reach {
                buffer,
                allocation,
                offset,
                bytes,
                through,
            });
        }
    }

    fn runs(&self) -> Option<Vec<super::PlanRun>> {
        Some(vec![super::PlanRun {
            plan: self.plan.identity,
            layout: self.plan.shape.layout,
            calls: 0..self.count(),
            timelines: self.plan.topology.timelines.to_vec(),
            marks: self.plan.held_marks(),
            launched: !self.plan.graphed(),
            holds_timelines: self.plan.holds_timelines(),
            mirrors_upload: self.plan.mirrors_upload(),
            graph: self.layout.clone(),
        }])
    }
}

impl DispatchList for SequenceList<'_> {
    fn count(&self) -> usize {
        self.nodes.len()
    }

    fn dispatch<'s>(
        &'s self,
        index: usize,
        buffers: &mut Vec<(&'s Allocation, u64)>,
    ) -> Dispatch<'s> {
        let (run, node) = self.nodes[index];
        self.runs[run].dispatch(node, buffers)
    }

    fn encodes(&self, index: usize, ordinal: usize) -> bool {
        let (run, node) = self.nodes[index];
        self.runs[run].encodes(node, ordinal)
    }

    fn encoded(&self) -> Vec<Vec<bool>> {
        self.nodes
            .iter()
            .map(|&(run_idx, node_idx)| {
                let run = &self.runs[run_idx];
                let launches = run.plan.node_launches(node_idx).len();
                if run.left_out.is_empty() {
                    vec![true; launches]
                } else {
                    (0..launches).map(|ordinal| run.encodes(node_idx, ordinal)).collect()
                }
            })
            .collect()
    }

    fn reaches(&self, index: usize, reaches: &mut Vec<Reach>) {
        let access_summary = self
            .access_summary
            .get_or_init(|| SequenceAccessSummary::of(self.runs, &self.nodes));
        let (run, node) = self.nodes[index];
        let run = &self.runs[run];
        let region = |region: &Option<Arc<Allocation>>| {
            region
                .as_ref()
                .expect("a planned graph storage region is present")
                .identity()
        };
        let extend_slab = |buffer: usize,
                           slab: &crate::api::tensor::SlabReach,
                           table: &Allocation,
                           table_offset: u64,
                           offset: u64,
                           bytes: u64,
                           reaches: &mut Vec<Reach>| {
            let group = table.access_identity();
            if !access_summary.slab_written(group, slab) {
                return;
            }
            if access_summary.slab_is_logical(group) {
                slab.extend_logical(buffer, table, table_offset, offset, bytes, reaches);
            } else {
                slab.extend(buffer, table, table_offset, offset, bytes, reaches);
            }
        };
        let static_node = &run.plan.topology.nodes[node];
        for (buffer, site) in static_node.sites.iter().enumerate() {
            let idx = static_node.site_base + buffer;
            let site_bytes = run.plan.site_bytes[idx];
            let site_offset = run.plan.site_offsets[idx];
            let site_records = run.plan.site_records[idx];
            let (allocation, offset, bytes) = match (site.region, site_records) {
                (Region::External(port), SiteRecords::Port(count)) => {
                    let records = run.records(port);
                    match run.slab(port) {
                        Some(slab) => extend_slab(
                            buffer,
                            slab,
                            &records.table,
                            records.table_offset,
                            site_offset,
                            count * records.record,
                            reaches,
                        ),
                        None => {
                            if records.storage.as_ref().is_none_or(|(storage, _)| {
                                access_summary
                                    .written_groups
                                    .contains(&storage.access_identity())
                            }) {
                                records.extend(buffer, site_offset / records.record, count, reaches);
                            }
                        }
                    }
                    continue;
                }
                // A workspace record site's records, which its table
                // addresses; the entries order nothing (`Records::extend`).
                (Region::Workspace, SiteRecords::Workspace { .. }) => {
                    reaches.push(Reach {
                        buffer,
                        allocation: region(&run.workspace),
                        offset: site_offset,
                        bytes: site_bytes,
                        through: Through::Slab,
                    });
                    continue;
                }
                (Region::External(port), SiteRecords::None) => {
                    let External { allocation, offset: start, .. } = run.external(port);
                    if let Some(slab) = run.slab(port) {
                        extend_slab(buffer, slab, allocation, *start, site_offset, site_bytes, reaches);
                        continue;
                    }
                    if !access_summary
                        .written_groups
                        .contains(&allocation.access_identity())
                    {
                        continue;
                    }
                    (allocation.identity(), start + site_offset, site_bytes)
                }
                (Region::Workspace, SiteRecords::None) => (region(&run.workspace), site_offset, site_bytes),
                (Region::Sync, SiteRecords::None) => (region(&run.sync), site_offset, site_bytes),
                (Region::Upload, SiteRecords::None) => (
                    run.upload
                        .as_ref()
                        .expect("a planned graph storage region is present")
                        .kernel_allocation()
                        .identity(),
                    site_offset,
                    site_bytes,
                ),
                (Region::Outputs, SiteRecords::None) => (region(&run.outputs), site_offset, site_bytes),
                (region, records) => unreachable!("a {records:?} record site in {region:?}"),
            };
            reaches.push(Reach {
                buffer,
                allocation,
                offset,
                bytes,
                through: Through::Binding,
            });
        }
    }

    fn runs(&self) -> Option<Vec<super::PlanRun>> {
        let mut first = 0;
        Some(
            self.runs
                .iter()
                .map(|run| {
                    let calls = first..first + run.plan.topology.nodes.len();
                    first = calls.end;
                    let graph = run.hold.layout(run.plan.identity);
                    // A run with cross-port external aliasing falls back to
                    // direct stream-ordered launch (`launched: true`) so it
                    // must NOT hold timelines or marks inside an unsplit
                    // segment; `graph_segments` then splits at every internal
                    // timeline and stamp boundary so `cuda::issue` emits them.
                    let direct = !run.plan.graphed() || run.cross_port_alias;
                    super::PlanRun {
                        plan: run.plan.identity,
                        layout: run.plan.shape.layout,
                        calls,
                        timelines: run.plan.topology.timelines.to_vec(),
                        marks: if direct { Vec::new() } else { run.plan.held_marks() },
                        launched: direct,
                        holds_timelines: run.plan.holds_timelines() && !direct,
                        mirrors_upload: run.plan.mirrors_upload(),
                        graph,
                    }
                })
                .collect(),
        )
    }

    fn timelines(&self, boundary: usize) -> &[TimelineOperation] {
        &self.boundaries[boundary]
    }

    fn has_timelines(&self) -> bool {
        self.boundaries.iter().any(|operations| !operations.is_empty())
    }

    fn stamps(&self, boundary: usize) -> &[Stamp] {
        &self.stamps[boundary]
    }

    fn cuda_external_ops(&self, boundary: usize) -> &[seismic_cuda::DirectExternalOp] {
        if self.has_cuda_external_ops {
            &self.cuda_external_ops[boundary]
        } else {
            &[]
        }
    }

    fn has_cuda_external_ops(&self) -> bool {
        self.has_cuda_external_ops
    }

    fn whole_step_hold_budget(&self) -> Option<GraphCensus> {
        self.whole_step_hold_budget
    }

    fn fail_direct_after_external_ops(&self) -> Option<usize> {
        self.fail_direct_after_external_ops
    }

    fn upload_mirror(&self, call: usize) -> Option<(&Allocation, &Allocation, u64)> {
        let (run_idx, node_idx) = self.nodes[call];
        if node_idx != 0 {
            return None;
        }
        let run = &self.runs[run_idx];
        if run.plan.upload_bytes == 0 {
            return None;
        }
        let upload = run.upload.as_ref()?;
        let device = upload.device.as_ref()?;
        Some((&upload.host, device, run.plan.upload_bytes))
    }

    fn buffer_views(
        &self,
        index: usize,
        views: &mut Vec<(u64, Option<(u64, super::graph_replays::WeakDep)>)>,
    ) {
        let (run, node) = self.nodes[index];
        self.runs[run].buffer_views(node, views);
    }

    fn extend_run_bindings(
        &self,
        calls: std::ops::Range<usize>,
        into: &mut Vec<u64>,
        ptr: &dyn Fn(&Allocation) -> u64,
    ) -> bool {
        if calls.is_empty() {
            return false;
        }
        let Some(&(run_idx, _)) = self.nodes.get(calls.start) else {
            return false;
        };
        if calls.end > self.nodes.len() || self.nodes[calls.end - 1].0 != run_idx {
            return false;
        }
        let run = &self.runs[run_idx];
        let push_opt = |into: &mut Vec<u64>, slot: &Option<Arc<Allocation>>| match slot {
            Some(alloc) => into.extend([alloc.identity(), ptr(alloc)]),
            None => into.extend([0, 0]),
        };
        push_opt(into, &run.workspace);
        push_opt(into, &run.workspace_records);
        push_opt(into, &run.sync);
        push_opt(into, &run.outputs);
        match &run.upload {
            Some(upload) => {
                let host_addr = upload
                    .host
                    .storage()
                    .host_address()
                    .map_or(0, |p| p.as_ptr() as usize as u64);
                into.extend([upload.host.identity(), host_addr]);
                push_opt(into, &upload.device);
            }
            None => into.extend([0, 0, 0, 0]),
        }
        for ext in &run.externals {
            match ext {
                Some(ext) => {
                    let suballoc_id = ext.slab_hold.as_ref().map_or(0, |h| h.identity());
                    let alloc_ptr = ptr(&ext.allocation);
                    into.extend([
                        ext.allocation.identity(),
                        suballoc_id,
                        ext.offset,
                        alloc_ptr.wrapping_add(ext.offset),
                    ]);
                    match &ext.records {
                        Some(records) => {
                            let tbl_ptr = ptr(&records.table);
                            into.extend([
                                records.table.identity(),
                                records.table_offset,
                                tbl_ptr.wrapping_add(records.table_offset),
                            ]);
                        }
                        None => into.extend([0, 0, 0]),
                    }
                }
                None => into.extend([0, 0, 0, 0, 0, 0, 0]),
            }
        }
        true
    }

    fn collect_run_deps(
        &self,
        calls: std::ops::Range<usize>,
        push_dep: &mut dyn FnMut(super::graph_replays::WeakDep),
    ) -> bool {
        if calls.is_empty() {
            return false;
        }
        let Some(&(run_idx, _)) = self.nodes.get(calls.start) else {
            return false;
        };
        if calls.end > self.nodes.len() || self.nodes[calls.end - 1].0 != run_idx {
            return false;
        }
        let run = &self.runs[run_idx];
        for slot in [&run.workspace, &run.workspace_records, &run.sync, &run.outputs] {
            if let Some(alloc) = slot {
                push_dep(alloc.weak());
            }
        }
        if let Some(upload) = &run.upload {
            push_dep(upload.host.weak());
            if let Some(dev) = &upload.device {
                push_dep(dev.weak());
            }
        }
        for ext in run.externals.iter().flatten() {
            push_dep(ext.allocation.weak());
            if let Some(hold) = &ext.slab_hold {
                push_dep(Arc::downgrade(hold) as super::graph_replays::WeakDep);
            }
            if let Some(records) = &ext.records {
                push_dep(records.table.weak());
            }
        }
        for kernel in &run.plan.kernels {
            if let Some(slots) = kernel.scalar_slots() {
                push_dep(slots.weak());
            }
        }
        true
    }
}

/// The outcome of one submitted native graph run.
#[must_use = "a native graph completion reports whether the run succeeded"]
pub struct NativeGraphCompletion {
    submission: NativeSubmission,
}

impl NativeGraphCompletion {
    pub(super) fn from_submission(submission: NativeSubmission) -> Self {
        Self { submission }
    }
    /// Whether the run ended, so [`Self::wait`] reports its outcome without
    /// blocking: it completed, or faulted.
    pub fn is_complete(&self) -> bool {
        self.submission.is_complete()
    }
    /// Whether encoding failed partway through issuing this sequence (so
    /// trailing runs were never submitted and [`Self::wait`] will wait for the
    /// committed prefix and return that error).
    pub fn has_issue_failure(&self) -> bool {
        self.submission.has_issue_failure()
    }
    /// Wait for the run and report its outcome.
    pub fn wait(self) -> Result<(), CallError> {
        self.submission.wait()
    }
    /// The submission of the run (every run of a sequence), whose device
    /// time its trace reports ([`super::GraphPoint`]).
    pub(super) fn into_submission(self) -> NativeSubmission {
        self.submission
    }
}
