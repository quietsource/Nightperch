//! The driver memory a device's instantiated graphs hold
//! ([`GraphCost::Pooled`]), measured once per device in a process.
//!
//! Instantiating a graph and uploading it takes device memory no allocation
//! charges, all of it then (a first launch takes none): for the executable
//! graph, and for each kernel node whatever its parameters. On an RTX 3090
//! (2026-11-02, instantiated and uploaded) that was about 90 KiB a graph
//! and 7.9 KiB a node, each linear in its count. The driver takes it in
//! steps of the device's allocation granule, and keeps what a
//! destroyed graph held for the graphs instantiated after it, so a
//! measurement is of fresh memory only before any graph is destroyed.
//!
//! Each term is a slope, measured over enough of its unit that the granule
//! resolves it to [`SPAN`]ths: one-node graphs (a graph and a node each)
//! and chains of [`CHAIN`] nodes (a graph and that many nodes), each
//! instantiated in batches until what the process holds on the device grew
//! by [`SPAN`] granules. Every graph stays instantiated until all are
//! measured.
//!
//! What a slope reads is the memory the device holds for this process, as
//! NVML counts it ([`Holdings`]), never the device's free memory: other
//! programs move that, and on a device whose memory is the host's (GB10)
//! so does every allocation and page the system makes, so a measurement
//! beside other work read 3.96 MB a one-node graph and nothing a chain, a
//! negative term. Where NVML counts no process (no NVML: Windows) it reads
//! what the device holds of everyone's, and says so. Either reading can
//! still move under the measurement (another thread of the process, a
//! graph the process destroyed whose memory the driver hands on), so each
//! slope is measured twice, interleaved, and a measurement whose repeats
//! differ by more than its resolution is refused rather than kept.

use crate::driver::{self, Edge, KernelNodeParams};
use crate::executor::Device;
use crate::CudaPtxPrograms;
use seismic_compiler::errors::ExecutionError;
use seismic_native_target::{ProgramEntry, ProgramSource};
use seismic_compiler::graph_cost::{GraphCensus, GraphCost};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_int, c_void};
use std::sync::{Mutex, OnceLock};

/// The granules each measurement spans at least: each term is resolved to
/// a granule in this many, what the free memory's granular readings allow.
const SPAN: u64 = 16;
/// The nodes of each chain the node term is measured over.
const CHAIN: u64 = 1024;
/// The most units a measurement takes: where they span fewer than
/// [`SPAN`] granules, a unit costs less than a 4096th of a granule per
/// granule of span, and the slope is still what they took.
const MOST_UNITS: u64 = 1 << 16;

/// The empty kernel a calibration node launches, taking one word, as PTX
/// (NUL-terminated, as the driver's loader reads it), and its entry.
/// Targets `PtxTarget::BASELINE` (`sm_80` / PTX 7.1), matching the backend's
/// admission floor (`ComputeCapability::SM80`) rather than deprecated Maxwell
/// (`sm_50`) PTX targets.
const KERNEL: (&str, &str) = (
    ".version 7.1\n.target sm_80\n.address_size 64\n.visible .entry seismic_graph(.param .u64 seismic_word)\n{\n\tret;\n}\n\0",
    "seismic_graph",
);

/// What a device's instantiated graphs are charged at before [`graph_cost`]
/// measured it there: a bound above every device measured so far (an RTX
/// 3090 took 100,146 bytes a graph and 8,094 a node, in 2 MiB granules),
/// so what is planned at it still fits once the device's own cost is read.
pub const UNMEASURED: GraphCost = GraphCost::Pooled { graph: 256 << 10, launch: 16 << 10, granule: 2 << 20 };

/// Each device's measured cost ([`graph_cost`]), by ordinal.
static COSTS: Mutex<BTreeMap<u32, GraphCost>> = Mutex::new(BTreeMap::new());

/// `CUDA_ERROR_NOT_SUPPORTED`.
const CUDA_ERROR_NOT_SUPPORTED: i32 = 801;

/// Why a CUDA device's driver failed the minimal graph-support probe required
/// for execution and graph-memory measurement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum GraphSupportError {
    /// A required CUDA graph driver entry point is absent from the loaded library.
    MissingSymbol(&'static str),
    /// The driver returned `CUDA_ERROR_NOT_SUPPORTED` (801) for a required
    /// graph operation (for example ZLUDA shims that stub `cuGraphAddKernelNode`
    /// or `cuGraphCreate`).
    Unsupported(driver::DriverError),
    /// Another driver or JIT error prevented the minimal graph lifecycle from
    /// completing.
    ProbeFailed(String),
    /// The device is transiently busy; never cached across discovery refreshes.
    Busy(String),
}

/// Process-wide cache of permanent CUDA graph-support probe outcomes per device
/// ordinal. Transient `Busy` results are not cached so a later discovery retry
/// can re-probe once the device becomes free.
static GRAPH_SUPPORT: OnceLock<Mutex<HashMap<u32, Result<(), GraphSupportError>>>> =
    OnceLock::new();

/// Verify that `driver` exposes every CUDA graph entry point that execution
/// and graph-memory measurement unconditionally call.
fn required_graph_symbols(driver: &driver::Driver) -> Result<(), &'static str> {
    let required: [(&'static str, bool); 9] = [
        ("cuGraphCreate", driver.graph_create.is_some()),
        ("cuGraphAddKernelNode_v2", driver.graph_add_kernel_node.is_some()),
        ("cuGraphInstantiateWithFlags", driver.graph_instantiate.is_some()),
        ("cuGraphDestroy", driver.graph_destroy.is_some()),
        ("cuGraphExecDestroy", driver.graph_exec_destroy.is_some()),
        (
            "cuGraphExecKernelNodeSetParams_v2",
            driver.graph_exec_kernel_node_set_params.is_some(),
        ),
        ("cuGraphNodeSetEnabled", driver.graph_node_set_enabled.is_some()),
        ("cuGraphUpload", driver.graph_upload.is_some()),
        ("cuGraphLaunch", driver.enqueue.has_graph_launch()),
    ];
    for (symbol, present) in required {
        if !present {
            return Err(symbol);
        }
    }
    Ok(())
}

fn classify_driver_error(error: driver::DriverError) -> GraphSupportError {
    if error.code == CUDA_ERROR_NOT_SUPPORTED {
        GraphSupportError::Unsupported(error)
    } else if error.is_busy() {
        GraphSupportError::Busy(error.to_string())
    } else {
        GraphSupportError::ProbeFailed(error.to_string())
    }
}

fn classify_jit_error(error: driver::JitError) -> GraphSupportError {
    match error {
        driver::JitError::Driver(err) => classify_driver_error(err),
        driver::JitError::Toolchain { error: err, log } => match classify_driver_error(err) {
            GraphSupportError::ProbeFailed(detail) => {
                let log = log.trim();
                if log.is_empty() {
                    GraphSupportError::ProbeFailed(detail)
                } else {
                    GraphSupportError::ProbeFailed(format!("{detail}: {log}"))
                }
            }
            other => other,
        },
        driver::JitError::MalformedImage(detail) => GraphSupportError::ProbeFailed(detail),
    }
}

/// Exercise the minimal CUDA graph lifecycle on `ordinal` in a temporary
/// primary context: module load of the empty calibration kernel, graph create,
/// kernel node add, instantiate, kernel-node param update, node enable toggle,
/// upload, launch, and synchronize. Releasing the temporary context tears down
/// the probe's resources when no live context is held.
fn probe_graph_support_live(ordinal: u32) -> Result<(), GraphSupportError> {
    let driver = driver::Driver::load().map_err(GraphSupportError::ProbeFailed)?;
    required_graph_symbols(&driver).map_err(GraphSupportError::MissingSymbol)?;
    let ordinal_c = c_int::try_from(ordinal)
        .map_err(|_| GraphSupportError::ProbeFailed(format!("ordinal {ordinal} exceeds the driver ABI")))?;
    let context = driver::Context::retain(driver, ordinal_c).map_err(classify_driver_error)?;
    let (source, entry) = KERNEL;
    let (_module, functions) = driver::load_module(&context, source.as_bytes(), &[entry])
        .map_err(classify_jit_error)?;
    let mut word = [0u8; 8];
    let mut parameters = [word.as_mut_ptr().cast::<c_void>()];
    let launch = node(functions[0], &mut parameters);
    let mut graph = driver::Graph::new(&context).map_err(classify_driver_error)?;
    graph
        .push_kernel(&launch, Edge::Complete, &[])
        .map_err(classify_driver_error)?;
    let exec = graph.instantiate().map_err(classify_driver_error)?;
    exec.set_kernel(graph.node(0), &launch)
        .map_err(classify_driver_error)?;
    exec.set_enabled(graph.node(0), false)
        .map_err(classify_driver_error)?;
    exec.set_enabled(graph.node(0), true)
        .map_err(classify_driver_error)?;
    let stream = driver::Stream::new(&context).map_err(classify_driver_error)?;
    exec.upload(&stream).map_err(classify_driver_error)?;
    exec.launch(&stream).map_err(classify_driver_error)?;
    stream.synchronize_direct().map_err(classify_driver_error)?;
    Ok(())
}

/// Probe and cache whether `ordinal`'s CUDA driver supports the graph
/// operations required by PerchCore's CUDA backend. Runs at most once per
/// process per ordinal for any permanent outcome (`Ok` or unsupported/failed),
/// so discovery rejects incomplete CUDA shims (such as ZLUDA returning
/// `CUDA_ERROR_NOT_SUPPORTED` 801) before automatic selection commits to CUDA.
pub(crate) fn probe_graph_support(ordinal: u32) -> Result<(), GraphSupportError> {
    probe_graph_support_cached(ordinal, probe_graph_support_live)
}

fn probe_graph_support_cached(
    ordinal: u32,
    probe: impl FnOnce(u32) -> Result<(), GraphSupportError>,
) -> Result<(), GraphSupportError> {
    let cache = GRAPH_SUPPORT.get_or_init(Mutex::default);
    {
        let guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = guard.get(&ordinal) {
            return cached.clone();
        }
    }
    let outcome = probe(ordinal);
    if !matches!(outcome, Err(GraphSupportError::Busy(_))) {
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(ordinal, outcome.clone());
    }
    outcome
}

/// What graphs instantiated on `device` hold, measured on its first call
/// in the process and kept for the device's ordinal after.
/// Its kernel forms through `programs`, the device's.
pub fn graph_cost(device: &Device, programs: &CudaPtxPrograms) -> Result<GraphCost, ExecutionError> {
    let cost = {
        let mut costs = COSTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cost) = costs.get(&device.ordinal()) {
            *cost
        } else {
            let cost = measure(device, programs)?;
            costs.insert(device.ordinal(), cost);
            cost
        }
    };
    device.set_graph_cost(cost);
    Ok(cost)
}

/// Pure graph-cost resolution used by [`census_bytes`] and [`GraphPool`]:
/// prefers the opened device's resolved cost (`Some(cost)` supplied on opening
/// or freshly measured), then the process-wide `COSTS` table for `ordinal`,
/// and only falls back to [`UNMEASURED`] when neither is present.
fn resolve_census_bytes(
    device_cost: Option<GraphCost>,
    ordinal: u32,
    census: seismic_compiler::graph_cost::GraphCensus,
) -> u64 {
    let cost = device_cost.unwrap_or_else(|| {
        let costs = COSTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        costs.get(&ordinal).copied().unwrap_or(UNMEASURED)
    });
    cost.bytes(census).map_or(u64::MAX, |bytes| bytes.device)
}

/// The driver memory graphs of `census` take on `device`, at its resolved cost
/// (supplied on opening or measured in this process), else at [`UNMEASURED`]'s
/// bound. Measures nothing.
pub(crate) fn census_bytes(device: &Device, census: seismic_compiler::graph_cost::GraphCensus) -> u64 {
    resolve_census_bytes(device.resolved_graph_cost(), device.ordinal(), census)
}

/// The driver memory a device's instantiated graphs hold: the graphs and
/// launches of every live graph priced at the device's cost
/// ([`census_bytes`]), rounded to the granule once over them all, as the
/// driver takes it. Never read from the device's memory, which other work
/// moves. Because CUDA retains destroyed graph memory for subsequent graphs
/// until the context is released, the pool's ledger charge and driver memory
/// track the context-lifetime high-water mark: instantiating a graph raises
/// the charge on [`driver::Context`] only when the live price exceeds the
/// prior peak, dropping a graph reduces only the live census so later graphs
/// reuse the pool without double-charging, and the retained peak is released
/// in [`driver::Context::drop`].
pub(crate) struct GraphPool {
    ordinal: u32,
    own: std::sync::Arc<dyn seismic_memory::entry::Entry>,
    context: std::sync::Arc<driver::Context>,
    state: Mutex<GraphPoolState>,
}

/// Pure high-water-mark accounting for a device's graph pool: the device's
/// graph cost, live graph census, and the monotonic context-lifetime peak
/// bytes already charged.
struct GraphPoolState {
    cost: Option<GraphCost>,
    live: GraphCensus,
    peak_bytes: u64,
}

impl Default for GraphPoolState {
    fn default() -> Self {
        Self {
            cost: None,
            live: GraphCensus::default(),
            peak_bytes: 0,
        }
    }
}

impl GraphPoolState {
    fn new(cost: GraphCost) -> Self {
        Self {
            cost: Some(cost),
            live: GraphCensus::default(),
            peak_bytes: 0,
        }
    }

    fn instantiated(
        &mut self,
        census: GraphCensus,
        price_of: impl FnOnce(GraphCensus) -> u64,
    ) -> Result<Option<u64>, ExecutionError> {
        let live = self
            .live
            .plus(census)
            .ok_or_else(|| failure("the live graphs' census overflows"))?;
        let price = price_of(live);
        if price == u64::MAX {
            return Err(failure("the live graphs' census prices past the address range"));
        }
        self.live = live;
        if price > self.peak_bytes {
            self.peak_bytes = price;
            Ok(Some(price))
        } else {
            Ok(None)
        }
    }

    fn dropped(&mut self, census: GraphCensus) {
        let left = |live: u64, dropped: u64| {
            live.checked_sub(dropped)
                .expect("a dropped graph was counted live")
        };
        self.live = GraphCensus {
            graphs: left(self.live.graphs, census.graphs),
            launches: left(self.live.launches, census.launches),
            ..self.live
        };
    }
}

impl GraphPool {
    pub(crate) fn new(
        ordinal: u32,
        own: std::sync::Arc<dyn seismic_memory::entry::Entry>,
        context: std::sync::Arc<driver::Context>,
    ) -> Self {
        let cost = COSTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&ordinal)
            .copied();
        let state = match cost {
            Some(cost) => GraphPoolState::new(cost),
            None => GraphPoolState::default(),
        };
        Self { ordinal, own, context, state: Mutex::new(state) }
    }

    /// Install the device's resolved [`GraphCost`] (either freshly measured by
    /// [`graph_cost`] or supplied from cached platform configuration at device
    /// open) so every subsequent graph instantiation prices at the exact same
    /// cost as planning and `Device::graph_cost()`.
    pub(crate) fn set_cost(&self, cost: GraphCost) {
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.cost = Some(cost);
    }

    /// The resolved [`GraphCost`] recorded on this graph pool, if any.
    pub(crate) fn resolved_cost(&self) -> Option<GraphCost> {
        let state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.cost
    }

    /// Context-lifetime high-water mark bytes currently charged to `self.own`
    /// for instantiated graphs on this device.
    pub(crate) fn peak_bytes(&self) -> u64 {
        let state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.peak_bytes
    }

    /// The entry the graphs' memory is charged to: a graph's instantiation
    /// and its record are one change.
    pub(crate) fn entry(&self) -> &std::sync::Arc<dyn seismic_memory::entry::Entry> {
        &self.own
    }

    /// A graph of `census` instantiated on this device.
    pub(crate) fn instantiated(
        &self,
        change: &seismic_memory::entry::Change,
        census: GraphCensus,
    ) -> Result<(), ExecutionError> {
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let cost = state.cost;
        let ordinal = self.ordinal;
        if let Some(new_peak) =
            state.instantiated(census, |live| resolve_census_bytes(cost, ordinal, live))?
        {
            self.context.grow_graph_charge(change, &self.own, new_peak);
        }
        Ok(())
    }

    /// A graph of `census` dropped on `device`: reduces the live census so
    /// subsequent graphs reuse the retained pool up to the high-water mark,
    /// without freeing the ledger charge or driver memory (CUDA retains the
    /// backing memory until the context drops).
    pub(crate) fn dropped(&self, census: GraphCensus) {
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.dropped(census);
    }
}

fn failure(error: impl std::fmt::Debug) -> ExecutionError {
    ExecutionError::SubmissionFailed(format!("measuring the graphs' driver memory: {error:?}"))
}

/// One graph's kernel node: an empty kernel of `function` taking
/// `parameters`.
fn node(function: driver::Handle, parameters: &mut [*mut c_void; 1]) -> KernelNodeParams {
    KernelNodeParams {
        function,
        grid: [1; 3],
        block: [1; 3],
        shared_bytes: 0,
        parameters: parameters.as_mut_ptr(),
        extra: std::ptr::null_mut(),
        kernel: std::ptr::null_mut(),
        context: std::ptr::null_mut(),
    }
}

/// A chain of `count` nodes launching `launch`.
fn chain(
    context: &std::sync::Arc<driver::Context>,
    launch: &KernelNodeParams,
    count: u64,
) -> Result<driver::Graph, ExecutionError> {
    let mut graph = driver::Graph::new(context).map_err(failure)?;
    for index in 0..count as usize {
        let after: &[usize] = if index == 0 { &[] } else { &[index - 1] };
        graph.push_kernel(launch, Edge::Complete, after).map_err(failure)?;
    }
    Ok(graph)
}

/// `graph` instantiated and uploaded, as a replay prepares its graphs
/// (`DirectGraphBuilder::instantiate`).
fn prepared(device: &Device, graph: driver::Graph) -> Result<driver::GraphExec, ExecutionError> {
    let exec = graph.instantiate().map_err(failure)?;
    exec.upload(device.stream()).map_err(failure)?;
    device.stream().synchronize_direct().map_err(failure)?;
    Ok(exec)
}

/// What the device holds that a slope reads: this process's memory on it as
/// NVML counts it, or, where NVML counts no process, everything it holds.
/// Windows reads no NVML: under WDDM the device's reading is this process's
/// own budget.
enum Holdings {
    #[cfg(not(target_os = "windows"))]
    Process(crate::nvml::NvmlDevice, u32),
    Device,
}

impl Holdings {
    #[cfg(target_os = "windows")]
    fn of(_device: &Device) -> Result<Self, ExecutionError> {
        Ok(Self::Device)
    }

    #[cfg(not(target_os = "windows"))]
    fn of(device: &Device) -> Result<Self, ExecutionError> {
        let uuid = crate::profile::describe(device.ordinal()).map_err(failure)?.uuid;
        let pid = std::process::id();
        Ok(match crate::nvml::NvmlDevice::open(uuid) {
            Some(nvml) if nvml.process_bytes(pid).is_ok() => Self::Process(nvml, pid),
            _ => Self::Device,
        })
    }

    fn read(&self, device: &Device) -> Result<u64, ExecutionError> {
        match self {
            #[cfg(not(target_os = "windows"))]
            Self::Process(nvml, pid) => nvml.process_bytes(*pid).map_err(failure),
            Self::Device => device.memory_info().map(|info| info.total_bytes - info.free_bytes),
        }
    }
}

fn measure(device: &Device, programs: &CudaPtxPrograms) -> Result<GraphCost, ExecutionError> {
    let context = device.context();
    let granule = driver::allocation_granularity(context).map_err(failure)?;
    let (source, entry) = KERNEL;
    let entry = ProgramEntry::named(entry);
    let source = ProgramSource {
        text: source.strip_suffix('\0').expect("the kernel's PTX is NUL-terminated").to_owned(),
        entries: vec![entry.clone()],
    };
    let formed = programs.form(std::slice::from_ref(&source)).map_err(failure)?;
    let (module, position) = formed[0].program(&entry);
    let function = module.function(position);
    let mut word = [0u8; 8];
    let mut parameters = [word.as_mut_ptr().cast::<c_void>()];
    let launch = node(function, &mut parameters);
    let holdings = Holdings::of(device)?;
    let held = || holdings.read(device);
    let mut kept = Vec::new();
    // What each graph of `count` nodes takes, a slope over as many as span
    // `SPAN` granules: what the holdings grew by over them, per graph.
    let mut slope = |count: u64| -> Result<f64, ExecutionError> {
        let before = held()?;
        let mut graphs = 0u64;
        while held()?.saturating_sub(before) < SPAN * granule && graphs * count < MOST_UNITS {
            kept.push(prepared(device, chain(context, &launch, count)?)?);
            graphs += 1;
        }
        // Holdings that grew by a span before any graph was taken by other
        // work: nothing here measures a graph.
        if graphs == 0 {
            return Err(failure("the device's holdings grew before any graph was instantiated"));
        }
        Ok(held()?.saturating_sub(before) as f64 / graphs as f64)
    };
    let first = (slope(1)?, slope(CHAIN)?);
    let second = (slope(1)?, slope(CHAIN)?);
    drop(kept);
    drop(formed);
    let (single, chained) = agreed(first, second, granule)?;
    let (graph, launch) = terms(single, chained)?;
    Ok(GraphCost::Pooled { graph, launch, granule })
}

/// The slopes of two interleaved measurements, `(one-node graph, chain)`
/// each, as one: their means, where each pair agrees within what a span
/// resolves (a [`SPAN`]th of the larger, and at least a granule over the
/// units the larger of a pair's slopes took a span in). Repeats that differ
/// by more read memory something else moved: refused.
fn agreed(first: (f64, f64), second: (f64, f64), granule: u64) -> Result<(f64, f64), ExecutionError> {
    let agree = |a: f64, b: f64| (a - b).abs() <= a.max(b) / SPAN as f64 + granule as f64 / SPAN as f64;
    if !(agree(first.0, second.0) && agree(first.1, second.1)) {
        return Err(failure(format!(
            "the device's memory moved under the measurement: a one-node graph read {} then {} bytes, a chain {} then {}",
            first.0, second.0, first.1, second.1
        )));
    }
    Ok(((first.0 + second.0) / 2., (first.1 + second.1) / 2.))
}

/// The bytes of a graph and of a node, from what a one-node graph and a
/// chain of [`CHAIN`] nodes each took: a one-node graph is a graph and a
/// node; a chain a graph and `CHAIN` nodes. A negative term is no cost:
/// other work moved the device's free memory across the measurement.
fn terms(single: f64, chained: f64) -> Result<(u64, u64), ExecutionError> {
    let node = (chained - single) / (CHAIN - 1) as f64;
    let graph = single - node;
    if graph < 0.0 || node < 0.0 {
        return Err(failure(format!("{single} bytes a graph and {chained} a chain leave a negative term")));
    }
    Ok((graph.round() as u64, node.round() as u64))
}
