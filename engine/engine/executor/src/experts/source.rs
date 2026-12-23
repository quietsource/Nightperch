//! Demand reads of expert records from the model's files into staging.
//! Reads run uncached on the read engine
//! (`seismic_io::Reader`), which aligns, coalesces and
//! splits them into pieces its workers read in parallel, each landing
//! straight in its staging record.

use seismic_io::{Reader, CachePolicy, Ended, Ending, Handle, Panic, Range, Want};
use seismic::Tensor;
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Instant;

/// A pooled store's records of one routed tensor, resolved on demand so no
/// slab view stays pinned while the record is idle (which would block the
/// pool from vacating its block on a shrink).
pub(crate) trait RecordStore: Send + Sync {
    /// A view of `record`, or `None` where the store holds no slab for it.
    fn view(&self, record: u64) -> Option<Tensor>;
    /// Whether `record` is backed, without creating a view.
    fn holds(&self, record: u64) -> bool {
        self.view(record).is_some()
    }
    /// One past the highest backed record index.
    fn count(&self) -> u64;
}

/// One held record view: keeps the slab's [`Tensor`] (and thus its granule
/// hold) alive for the duration of an active host read or write, and drops
/// it once done so the pool may vacate its block.
pub(crate) struct HeldRecord(Arc<Record>);

impl HeldRecord {
    pub fn as_ptr(&self) -> *const u8 {
        self.0.base.as_ptr()
    }

    /// Where this record begins in host memory.
    pub fn address(&self) -> NonNull<u8> {
        self.0.base
    }

    /// Clone the underlying pinned host-shared [`Tensor`] backing this record
    /// so a GPU transfer queue can DMA raw stored bytes directly from it.
    pub fn tensor(&self) -> Tensor {
        self.0.tensor.clone()
    }

    /// `bytes` starting at byte `offset` of this record, to read (used when
    /// `AlignedRange` landed the payload at a non-zero `lead` byte offset).
    ///
    /// # Safety
    ///
    /// No read lands in the record, and no device work writes it, while the
    /// slice lives.
    pub unsafe fn as_slice_at(&self, offset: usize, bytes: u64) -> &[u8] {
        assert!(
            offset.checked_add(bytes as usize).is_some_and(|end| end as u64 <= self.0.bytes),
            "{bytes} bytes at {offset} of record of {}",
            self.0.bytes
        );
        // SAFETY: `[offset, offset + bytes)` lies within the host-shared view
        // `self` keeps alive, and the caller excludes every writer.
        unsafe { std::slice::from_raw_parts(self.0.base.as_ptr().add(offset), bytes as usize) }
    }
}

/// Records the host addresses: reads land in them, landings convert into
/// them, copies and the CPU site read them. Each is a view the host
/// addresses of at least `bytes` bytes, by record index, or a hole where its
/// store holds no storage for it: a record's place never matters, so the
/// records of a store that allows holes are addressed as they are. Shared:
/// fixed sets hold their views for their life, while pooled sets resolve
/// slab views on demand so idle slabs remain movable by pool compaction.
#[derive(Clone)]
pub(crate) struct Records(Arc<Set>);

enum Backing {
    Fixed(Vec<Option<Arc<Record>>>),
    Pooled(Arc<dyn RecordStore>),
}

struct Set {
    bytes: u64,
    backing: Backing,
}

/// One record's memory: its view, which keeps it alive, and where the host
/// addresses it.
struct Record {
    tensor: Tensor,
    base: NonNull<u8>,
    bytes: u64,
}

// SAFETY: `base` addresses host-shared memory that `tensor`, held beside
// it, keeps alive; the host writes it only through the read engine's
// requests (`ExpertSource::request`), landings and non-blocking lease
// relocations (`Records::try_hold`).
unsafe impl Send for Record {}
unsafe impl Sync for Record {}

// SAFETY: the record's host-shared bytes from `base`, which the tensor it
// holds keeps where they are while it lives.
unsafe impl seismic_io::Destination for Record {
    fn region(&self) -> (NonNull<u8>, usize) {
        (self.base, self.bytes as usize)
    }
}

impl Record {
    fn of(tensor: Tensor, bytes: u64) -> Result<Arc<Self>, String> {
        if tensor.byte_len() < bytes {
            return Err(format!("a record of {bytes} bytes in a view of {}", tensor.byte_len()));
        }
        let base = tensor.shared_address().ok_or_else(|| format!("a record of {bytes} bytes is no memory the host reads into"))?;
        Ok(Arc::new(Self { tensor, base, bytes }))
    }
}

impl Records {
    /// Records of `bytes` each, `views[r]` record `r`'s (none a hole): each
    /// refused unless it holds `bytes` and the host addresses it.
    pub fn new(views: Vec<Option<Tensor>>, bytes: u64) -> Result<Self, String> {
        let records = views.into_iter().map(|view| view.map(|view| Record::of(view, bytes)).transpose()).collect::<Result<_, _>>()?;
        Ok(Self(Arc::new(Set { bytes, backing: Backing::Fixed(records) })))
    }

    /// Records of `bytes` each resolved on demand from `store`: holds no
    /// slab views while idle so the pool can vacate its blocks on shrink.
    pub fn pooled(store: Arc<dyn RecordStore>, bytes: u64) -> Self {
        Self(Arc::new(Set { bytes, backing: Backing::Pooled(store) }))
    }

    /// `tensor`'s `count` leading rows as records of `bytes` each, one after
    /// another from its first byte (a staging pool's, a conveyor's): refused
    /// unless they are its whole extent and the host addresses it.
    pub fn rows(tensor: &Tensor, bytes: u64, count: u64) -> Result<Self, String> {
        if tensor.extents().first() != Some(&count) || tensor.byte_len() != count * bytes {
            return Err(format!("{} bytes are not {count} records of {bytes}", tensor.byte_len()));
        }
        let views = (0..count)
            .map(|record| tensor.slice_leading(record, record + 1).map(Some).map_err(|error| format!("record {record} of {count}: {error}")))
            .collect::<Result<Vec<_>, String>>()?;
        Self::new(views, bytes)
    }

    /// These records, record `record` (a hole, or past every record) now
    /// `view`, or a hole where none: a growth's, or an eviction's. A pooled
    /// set resolves live slabs on demand and needs no replacement.
    pub fn with(&self, record: u64, view: Option<Tensor>) -> Result<Self, String> {
        let Backing::Fixed(existing) = &self.0.backing else {
            return Ok(self.clone());
        };
        let mut records = existing.clone();
        let index = usize::try_from(record).map_err(|_| "a record index exceeds the host")?;
        if index >= records.len() {
            records.resize(index + 1, None);
        }
        records[index] = view.map(|view| Record::of(view, self.0.bytes)).transpose()?;
        Ok(Self(Arc::new(Set { bytes: self.0.bytes, backing: Backing::Fixed(records) })))
    }

    /// The bytes of one record.
    pub fn bytes(&self) -> u64 {
        self.0.bytes
    }

    /// One past the last record, a hole or not.
    pub fn count(&self) -> u64 {
        match &self.0.backing {
            Backing::Fixed(records) => records.len() as u64,
            Backing::Pooled(store) => store.count(),
        }
    }

    /// Whether record `record` is held: no hole.
    pub fn holds(&self, record: u64) -> bool {
        match &self.0.backing {
            Backing::Fixed(records) => usize::try_from(record).ok().and_then(|record| records.get(record)).and_then(Option::as_ref).is_some(),
            Backing::Pooled(store) => store.holds(record),
        }
    }

    fn resolve(&self, record: u64) -> Arc<Record> {
        match &self.0.backing {
            Backing::Fixed(records) => usize::try_from(record)
                .ok()
                .and_then(|record| records.get(record))
                .and_then(Option::as_ref)
                .unwrap_or_else(|| panic!("record {record} of {} is a hole", self.count()))
                .clone(),
            Backing::Pooled(store) => {
                let tensor = store.view(record).unwrap_or_else(|| panic!("record {record} of {} is a hole", self.count()));
                Record::of(tensor, self.0.bytes)
                    .unwrap_or_else(|error| panic!("invariant violated: pooled record {record} is not host-addressable: {error}"))
            }
        }
    }

    /// Hold record `record`'s view for the duration of an active host read
    /// or write, resolving on demand for pooled records. Waits for any pending
    /// slab-adoption copy; callers inside a no-blocking-allocation scope must
    /// use [`Self::try_hold`].
    pub fn hold(&self, record: u64) -> HeldRecord {
        let held = self.resolve(record);
        if let Err(error) = held.tensor.wait_adopted() {
            panic!("record {record}'s slab copy failed before host access: {error}");
        }
        HeldRecord(held)
    }

    /// Non-blocking variant of [`Self::hold`]: resolves `record` and returns
    /// `Some` only if any pending slab-adoption copy has already settled
    /// (`Tensor::is_adopted`). Lock-free and driver-free; safe inside a
    /// no-blocking-allocation scope.
    pub fn try_hold(&self, record: u64) -> Option<HeldRecord> {
        let held = self.resolve(record);
        held.tensor.is_adopted().then_some(HeldRecord(held))
    }

    /// The view record `record` lies in: what a device copy or landing
    /// holds while in flight.
    pub fn tensor(&self, record: u64) -> Tensor {
        match &self.0.backing {
            Backing::Fixed(records) => usize::try_from(record)
                .ok()
                .and_then(|record| records.get(record))
                .and_then(Option::as_ref)
                .unwrap_or_else(|| panic!("record {record} of {} is a hole", self.count()))
                .tensor
                .clone(),
            Backing::Pooled(store) => store.view(record).unwrap_or_else(|| panic!("record {record} of {} is a hole", self.count())),
        }
    }
}

/// One range of a model file read into a record: `bytes` at `offset` of
/// file `file` (an index of the source's files) into record `record` of
/// `into`, `within` bytes into it (a record of planar parts, codes then
/// grid, takes each part's read at its own).
pub(super) struct Read {
    file: usize,
    offset: u64,
    bytes: usize,
    into: Records,
    record: u64,
    within: u64,
    /// Which routed tensor of the expert this read belongs to (for per-tensor
    /// pipelined completion).
    tensor: usize,
    /// Whether this read is the sole part of its tensor (eligible for
    /// zero-bounce `AlignedRange` widening when its staging slot has headroom).
    single_part: bool,
}

impl Read {
    pub(super) fn tensor(&self) -> usize {
        self.tensor
    }

    /// A read of `bytes` at `offset` of file `file` into record `record` of
    /// `into` from `within` bytes into it, which holds them: a record of
    /// `into` and no more than its bytes, as the watcher's geometry
    /// (checked at its start) gives.
    pub fn new(file: usize, offset: u64, bytes: u64, into: &Records, record: u64, within: u64) -> Self {
        assert!(
            into.holds(record) && within.checked_add(bytes).is_some_and(|end| end <= into.bytes()),
            "a read of {bytes} bytes {within} into record {record} of {} of {} bytes",
            into.count(),
            into.bytes()
        );
        Self {
            file,
            offset,
            bytes: bytes as usize,
            into: into.clone(),
            record,
            within,
            tensor: 0,
            single_part: false,
        }
    }

    /// Tag this read with its routed tensor index and whether it is that
    /// tensor's only part (eligible for `AlignedRange` widening).
    pub fn for_tensor(mut self, tensor: usize, single_part: bool) -> Self {
        self.tensor = tensor;
        self.single_part = single_part;
        self
    }

    pub fn bytes(&self) -> u64 {
        self.bytes as u64
    }
}

/// How a ticket's reads ended.
#[derive(Clone, Debug)]
pub(super) enum Outcome {
    /// Every read landed in staging.
    Read,
    /// A read failed with an I/O error from the source: why.
    Failed(String),
    /// A read worker panicked running a request: a defect, which the
    /// watcher raises as its own.
    Panicked(Panic),
}

/// One underlying read engine request inside a [`Ticket`]: its handle while
/// owned, its end observer, its routed tensor index, and the reads it serves
/// `(read_idx, file, offset, bytes)`.
type TicketRequest = (Option<Handle>, Ending, usize, Vec<(usize, usize, u64, usize)>);

/// Reads made of the source: one read engine request per model file (or per
/// `(tensor, file)` for pipelined expert reads), each holding the staging it
/// lands in until it has ended. It owns its requests until it cancels them
/// ([`Ticket::cancel`]); dropping it cancels what no worker has taken and
/// waits for what one has, so no read lands in staging once its ticket is gone.
pub(super) struct Ticket {
    requests: Vec<TicketRequest>,
    /// Number of routed tensors represented by this ticket.
    tensor_count: usize,
    /// Per-tensor `lead` byte offset inside the staging record where the
    /// tensor's payload begins (`0` unless widened via `AlignedRange`).
    tensor_leads: Vec<usize>,
}

impl Drop for Ticket {
    fn drop(&mut self) {
        self.cancel();
        for (_, ending, ..) in &self.requests {
            ending.wait();
        }
    }
}

impl Ticket {

    /// The number of routed tensors covered by this ticket.
    pub fn tensor_count(&self) -> usize {
        self.tensor_count
    }

    /// Per-tensor `lead` byte offsets for all tensors in this ticket.
    pub fn tensor_leads(&self) -> &[usize] {
        &self.tensor_leads
    }

    /// The outcome, waiting for it until `deadline`; `None` while a read
    /// runs. The first failed read is its outcome.
    pub fn wait_until(&self, deadline: Instant) -> Option<Outcome> {
        self.outcome(|ending| ending.wait_until(deadline))
    }

    /// Whether a read of the ticket still runs: it has not ended.
    pub fn running(&self) -> bool {
        self.wait_until(Instant::now()).is_none()
    }

    /// The outcome, waiting for it.
    pub fn wait(&self) -> Outcome {
        self.outcome(|ending| Some(ending.wait())).expect("a waited request ends")
    }

    /// The outcome of the requests as `ended` finds them, none while one
    /// runs.
    fn outcome(&self, ended: impl Fn(&Ending) -> Option<Ended>) -> Option<Outcome> {
        let endeds = self.requests.iter().map(|(_, ending, ..)| ended(ending)).collect::<Option<Vec<_>>>()?;
        let reads = self.requests.iter().map(|(.., reads)| reads.clone()).collect::<Vec<_>>();
        Some(outcome_of(&endeds, &reads).0)
    }

    /// Its requests' submissions: the ids their read timeline events carry.
    pub fn requests(&self) -> impl Iterator<Item = u64> + '_ {
        self.requests.iter().filter_map(|(handle, ..)| handle.as_ref().map(Handle::id))
    }

    /// Run `on_tensor(tensor, outcome)` as each routed tensor's requests finish
    /// (allowing `HostCompute` to begin converting completed tensors while
    /// sibling tensors are still reading from NVMe), and `on_all(outcome, failed)`
    /// once every request of the ticket has ended. Attaches at most one hook
    /// per underlying `seismic_io::Ending`.
    pub fn on_end_with_tensors(
        &self,
        on_tensor: impl Fn(usize, Outcome) + Send + Sync + 'static,
        on_all: impl FnOnce(Outcome, &[usize]) + Send + 'static,
    ) {
        type AllHook = Box<dyn FnOnce(Outcome, &[usize]) + Send>;
        type TensorHook = Arc<dyn Fn(usize, Outcome) + Send + Sync>;
        struct Ends {
            ended: Vec<Option<Ended>>,
            tensor_left: Vec<usize>,
            on_all: Option<AllHook>,
        }
        let on_tensor: TensorHook = Arc::new(on_tensor);
        if self.requests.is_empty() {
            for tensor in 0..self.tensor_count {
                on_tensor(tensor, Outcome::Read);
            }
            return on_all(Outcome::Read, &[]);
        }
        let mut tensor_left = vec![0usize; self.tensor_count];
        for (_, _, tensor, _) in &self.requests {
            if *tensor < tensor_left.len() {
                tensor_left[*tensor] += 1;
            }
        }
        // Any tensor with 0 requests is already complete.
        for (tensor, &count) in tensor_left.iter().enumerate() {
            if count == 0 {
                on_tensor(tensor, Outcome::Read);
            }
        }
        let reads = Arc::new(self.requests.iter().map(|(.., reads)| reads.clone()).collect::<Vec<_>>());
        let tensors = Arc::new(self.requests.iter().map(|(_, _, tensor, _)| *tensor).collect::<Vec<_>>());
        let state = Arc::new(std::sync::Mutex::new(Ends {
            ended: vec![None; self.requests.len()],
            tensor_left,
            on_all: Some(Box::new(on_all)),
        }));
        for (index, (_, request, tensor, _)) in self.requests.iter().enumerate() {
            let tensor = *tensor;
            let (state, reads, tensors, on_tensor) = (state.clone(), reads.clone(), tensors.clone(), on_tensor.clone());
            request.on_end(move |ended| {
                let (tensor_done, all_done) = {
                    let mut guard = state.lock().expect("a ticket's end");
                    guard.ended[index] = Some(ended.clone());
                    let tensor_done = if tensor < guard.tensor_left.len() {
                        guard.tensor_left[tensor] -= 1;
                        if guard.tensor_left[tensor] == 0 {
                            let (t_ended, t_reads): (Vec<_>, Vec<_>) = guard
                                .ended
                                .iter()
                                .zip(reads.iter())
                                .zip(tensors.iter())
                                .filter(|(_, &t)| t == tensor)
                                .map(|((e, r), _)| (e.clone().expect("tensor ended"), r.clone()))
                                .unzip();
                            Some(outcome_of(&t_ended, &t_reads).0)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let all_done = guard.ended.iter().cloned().collect::<Option<Vec<_>>>().map(|all| {
                        let hook = guard.on_all.take().expect("a ticket ends once");
                        (all, hook)
                    });
                    (tensor_done, all_done)
                };
                if let Some(outcome) = tensor_done {
                    on_tensor(tensor, outcome);
                }
                if let Some((all, hook)) = all_done {
                    let (outcome, failed) = outcome_of(&all, &reads);
                    hook(outcome, &failed);
                }
            });
        }
    }

    /// Run `hook` with the outcome, and the indices of the ticket's reads
    /// that failed (every one after a panic), once every request has ended,
    /// on the thread that ends the last (a read worker, or the canceller),
    /// or at once where every one has: after every request's end is set, so
    /// whatever the hook wakes finds the ticket no longer running. It must
    /// not wait for a read.
    pub fn on_end(&self, hook: impl FnOnce(Outcome, &[usize]) + Send + 'static) {
        self.on_end_with_tensors(|_, _| {}, hook);
    }

    /// When a worker takes each request's first piece, each set then
    /// (`seismic_io::Ending::started`): the ticket's reads start at the
    /// earliest.
    pub fn started(&self) -> Vec<std::sync::Arc<std::sync::OnceLock<Instant>>> {
        self.requests.iter().map(|(_, ending, ..)| ending.started()).collect()
    }

    /// Whether a worker has begun reading any piece of the ticket.
    pub fn begun(&self) -> bool {
        self.requests.iter().any(|(_, ending, ..)| ending.started().get().is_some())
    }

    /// Order the reads not yet taken by `want` from now
    /// (`seismic_io::Handle::reprice`): none once cancelled.
    pub fn reprice(&self, want: Want) {
        for handle in self.requests.iter().filter_map(|(handle, ..)| handle.as_ref()) {
            handle.reprice(want);
        }
    }

    /// Cancel the reads no worker has taken: they read nothing and the
    /// reads they serve fail as cancelled (`seismic_io::Error::Cancelled`);
    /// those in flight read on, and the ticket observes their end.
    pub fn cancel(&mut self) {
        for (handle, ..) in &mut self.requests {
            drop(handle.take());
        }
    }

    /// Whether it was cancelled.
    pub fn cancelled(&self) -> bool {
        self.requests.iter().any(|(handle, ..)| handle.is_none())
    }
}

/// The outcome of a ticket whose requests ended as `ended`, each serving
/// `reads` (index among the ticket's, file, offset, bytes) in its order:
/// the first failed read in request order, or a panic; and the indices of
/// the ticket's reads that failed.
fn outcome_of(ended: &[Ended], reads: &[Vec<(usize, usize, u64, usize)>]) -> (Outcome, Vec<usize>) {
    let mut outcome = Outcome::Read;
    let mut failed_reads = Vec::new();
    for (ended, reads) in ended.iter().zip(reads) {
        match ended {
            Ended::Read { failed } => {
                if let (Outcome::Read, Some((index, error))) = (&outcome, failed.first()) {
                    let (_, file, offset, bytes) = reads[*index];
                    outcome = Outcome::Failed(format!(
                        "expert record at {offset} of {bytes} bytes in model file {file}: {error}"
                    ));
                }
                failed_reads.extend(failed.iter().map(|(index, _)| reads[*index].0));
            }
            Ended::Panicked(panic) => return (Outcome::Panicked(panic.clone()), reads.iter().map(|read| read.0).collect()),
        }
    }
    (outcome, failed_reads)
}

/// Whether [`ExpertSource::request_per_tensor`] may widen single-part reads via
/// `Reader::aligned_into` (producing a non-zero `lead` byte offset inside the
/// staging record):
/// - `ExactZeroLead`: required whenever the consumer reads directly from byte
///   offset 0 without per-tensor `lead` offsets (unified-memory `Placer::Bank`
///   where `DeviceLanding` / `routed_land` reads staging from offset 0).
/// - `AllowAlignedLead`: permitted when the consumer converts from staging on
///   the host using [`Ticket::tensor_leads`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) enum ReadAlignment {
    ExactZeroLead,
    AllowAlignedLead,
}

/// The model's files, opened for reads that bypass the file cache.
pub(super) struct ExpertSource {
    files: Vec<Reader>,
}

impl ExpertSource {
    /// The model's `files`, read for decode requests of `urgent`.
    pub fn open(files: &[std::path::PathBuf], urgent: &seismic_io::Urgent) -> Result<Self, String> {
        let files = files
            .iter()
            .map(|path| {
                Reader::open_urgent(path, CachePolicy::Uncached, urgent)
                    .map_err(|error| format!("expert source {}: {error}", path.display()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { files })
    }

    /// The volumes its files lie on, each once, whose counts the scheduler
    /// keeps (`seismic_io::accounting`).
    pub fn volumes(&self) -> Vec<seismic_io::Volume> {
        let mut volumes = Vec::new();
        for volume in self.files.iter().map(Reader::volume) {
            if !volumes.contains(&volume) {
                volumes.push(volume);
            }
        }
        volumes
    }

    /// Its reads of the read engine now (whether any is submitted and not
    /// yet ended, and the engine's work), as a check that reads only the
    /// read engine's counts, never an owner's lock: the exchange's
    /// watchdog's (`crate::watched::HostClock`).
    pub(crate) fn reads(&self) -> impl Fn() -> crate::watched::Reads + Send + 'static {
        let outstanding = self.files.iter().map(Reader::outstanding).collect::<Vec<_>>();
        move || crate::watched::Reads {
            outstanding: outstanding.iter().any(|reader| reader.requests() > 0),
            engine: seismic_io::engine_work(),
        }
    }

    /// The bytes in flight at which its widest volume's link reads at its
    /// full rate (`Reader::knee`): below them the link lacks work.
    pub fn knee(&self) -> u64 {
        self.files.iter().map(Reader::knee).max().expect("a model has a file")
    }

    /// The bulk-prefill (`Standing::Streamed`) in-flight byte depth of its
    /// widest volume (`Reader::stream_due`).
    pub fn stream_due(&self) -> u64 {
        self.files.iter().map(Reader::stream_due).max().expect("a model has a file")
    }

    /// Build a `Range` for `read`, delegating to `seismic_io::Reader::aligned_into`
    /// for a checked aligned read extent only when `alignment` is
    /// [`ReadAlignment::AllowAlignedLead`] and `read` is a single-part tensor at
    /// `within == 0`. Returns `(range, lead)` where `lead` is the total byte
    /// offset from the record's base address where the requested payload begins.
    fn build_range(&self, read: &Read, alignment: ReadAlignment) -> Result<(Range, usize), String> {
        let into: Arc<dyn seismic_io::Destination> = read
            .into
            .try_hold(read.record)
            .ok_or_else(|| "expert source: staging record adoption pending".to_owned())?
            .0;
        if alignment == ReadAlignment::AllowAlignedLead && read.single_part && read.within == 0 {
            if let Some(aligned) = self.files[read.file].aligned_into(read.offset, read.bytes, into.clone(), 0) {
                let lead = aligned.range.at + aligned.lead;
                return Ok((aligned.range, lead));
            }
        }
        Ok((Range { offset: read.offset, length: read.bytes, into, at: read.within as usize }, 0))
    }

    /// Request `reads` of the read engine for `want` (coalesced per file):
    /// used by conveyor bulk batches (which read at byte offset 0 without
    /// per-tensor `lead` tracking). Fails only when the engine takes no
    /// request.
    pub fn request(&self, reads: Vec<Read>, want: Want) -> Result<Ticket, String> {
        assert!(reads.iter().all(|read| read.file < self.files.len()), "a read of a file the source has not open");
        let mut by_file = (0..self.files.len()).map(|_| (Vec::new(), Vec::new())).collect::<Vec<_>>();
        for (at, read) in reads.into_iter().enumerate() {
            let (ranges, served) = &mut by_file[read.file];
            served.push((at, read.file, read.offset, read.bytes));
            let into: Arc<dyn seismic_io::Destination> = read
                .into
                .try_hold(read.record)
                .ok_or_else(|| "expert source: staging record adoption pending".to_owned())?
                .0;
            ranges.push(Range { offset: read.offset, length: read.bytes, into, at: read.within as usize });
        }
        let mut requests = Vec::new();
        for (file, (ranges, served)) in self.files.iter().zip(by_file) {
            if ranges.is_empty() {
                continue;
            }
            // SAFETY: each staging/conveyor record is the read's alone while
            // its request runs: the device reads it only after the watcher
            // publishes it, once the request has ended, which the ticket
            // observes however it is cancelled or dropped.
            let handle = match unsafe { file.request(ranges, want) } {
                Ok(handle) => handle,
                Err(error) => {
                    cancel_and_drain(requests);
                    return Err(format!("expert source: {error}"));
                }
            };
            let ending = handle.ending();
            requests.push((Some(handle), ending, 0, served));
        }
        Ok(Ticket { requests, tensor_count: 1, tensor_leads: vec![0] })
    }

    /// Request one expert's `reads` across `tensor_count` routed tensors,
    /// submitting one read engine request per `(tensor, file)` so each tensor
    /// (`gate`, `up`, `down`) notifies [`Ticket::on_tensor_end`] the instant
    /// its own NVMe read lands, and widening single-part reads via
    /// `Reader::aligned_into` when `alignment` is
    /// [`ReadAlignment::AllowAlignedLead`].
    pub fn request_per_tensor(
        &self,
        reads: Vec<Read>,
        tensor_count: usize,
        want: Want,
        alignment: ReadAlignment,
    ) -> Result<Ticket, String> {
        assert!(reads.iter().all(|read| read.file < self.files.len()), "a read of a file the source has not open");
        assert!(reads.iter().all(|read| read.tensor < tensor_count), "a read of a tensor outside {tensor_count}");
        let mut by_tensor_file = (0..tensor_count)
            .map(|_| (0..self.files.len()).map(|_| (Vec::new(), Vec::new())).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut tensor_leads = vec![0usize; tensor_count];
        let mut tensor_bytes = vec![0usize; tensor_count];
        for (at, read) in reads.into_iter().enumerate() {
            let (range, lead) = self.build_range(&read, alignment)?;
            if read.within == 0 {
                tensor_leads[read.tensor] = lead;
            }
            tensor_bytes[read.tensor] = tensor_bytes[read.tensor].saturating_add(read.bytes);
            let (ranges, served) = &mut by_tensor_file[read.tensor][read.file];
            served.push((at, read.file, read.offset, read.bytes));
            ranges.push(range);
        }
        // Submit largest tensors first and smallest tensor last (tie-broken by
        // tensor index) so pipelined CPU repack begins on the heaviest tensor
        // earliest and tail repack latency after the final NVMe byte is minimal.
        let mut order: Vec<usize> = (0..tensor_count).collect();
        order.sort_by(|&a, &b| tensor_bytes[b].cmp(&tensor_bytes[a]).then_with(|| a.cmp(&b)));
        let mut requests = Vec::new();
        for tensor in order {
            let by_file = std::mem::take(&mut by_tensor_file[tensor]);
            for (file, (ranges, served)) in self.files.iter().zip(by_file) {
                if ranges.is_empty() {
                    continue;
                }
                // SAFETY: each staging record is the read's alone while its
                // request runs: no conversion or device work reads it until
                // its tensor's read has ended, and staging is freed only after
                // all tensors finish converting or fail.
                let handle = match unsafe { file.request(ranges, want) } {
                    Ok(handle) => handle,
                    Err(error) => {
                        cancel_and_drain(requests);
                        return Err(format!("expert source: {error}"));
                    }
                };
                let ending = handle.ending();
                requests.push((Some(handle), ending, tensor, served));
            }
        }
        Ok(Ticket { requests, tensor_count, tensor_leads })
    }
}

/// Cancel every already-submitted read handle and wait for any piece already
/// taken by an I/O worker to finish writing into staging before returning a
/// submission error to the caller (which will recycle the staging record).
fn cancel_and_drain(
    requests: Vec<(Option<seismic_io::Handle>, seismic_io::Ending, usize, Vec<(usize, usize, u64, usize)>)>,
) {
    let endings: Vec<seismic_io::Ending> = requests
        .into_iter()
        .map(|(handle, ending, _, _)| {
            drop(handle);
            ending
        })
        .collect();
    for ending in endings {
        let _ = ending.wait();
    }
}
