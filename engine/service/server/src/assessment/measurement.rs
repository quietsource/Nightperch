//! The measurement job's owner (device topology spec §2.15). Measuring opens executors and runs
//! kernels, which can fault or hang in a driver, and a native submission cannot be cancelled once
//! started; so the service never measures in its own process and nothing waits on a measurement.
//! The job is a mode of the inference worker, run with the device to itself or beside a resident
//! model in its idle time ([`DeviceLock::measurement`]), whose worker first shrinks what it holds
//! to make room for what the job lays out at most, takes the room back when the job ends, and
//! prices its experts again on what the job stored. Its time ([`job_time`]) runs from its
//! device's opening, as the worker's own does, and decides only when it begins no more points:
//! each it begins is formed and timed to its end. It is killed only as hung: silent past
//! [`hang_silence`], [`OPENING_LIMIT`] before it opens and [`POINT_LIMIT`] after, the longest
//! one point takes between the events it reports; the device is released once its process is proven gone. A load wanting the
//! device, or a request for the idle model it runs beside, preempts it, killing it at once. A
//! killed job's records stand, as each is stored as it is made. A preempted job's attempts are
//! released rather than counted, as preemption says nothing of its points; a hung one's count,
//! as what it was inside hung. The next job resumes from what is stored. A job that ends without
//! opening the device, but for one it refused as busy (out of memory, or held by another
//! process), or hangs in the opening, could not open it: once
//! [`UNOPENED_JOBS`] in a row could not, what is stored is published unavailable where it gives
//! assessment no costs, so onboarding finishes, and the jobs go on at the failures' backoff until
//! one opens it, whose records are published again. The account is this service's run's, as the
//! device's present state is no point's property: a new run opens it anew. Its state moves
//! `Unmeasured → Measuring → Measured | Failed { retry_at }` (a
//! preempted job to what is stored, as the records it stored price the model it ran beside); it
//! is `Measured` once what is stored gives assessment its costs, and the jobs that measure the
//! rest leave it so. What each job stores reaches the
//! assessment pool, which re-finishes every assessed model under it.

use std::sync::Arc;
use std::time::Duration;

use perchcore_engine::assessment::{AssessmentSetup, AssessmentStructure, Measurements};
use perchcore_engine::error::RequestError;
use perchcore_engine::worker::protocol::{RoomAnswer, RoomRefusal};
use perchcore_engine::worker::measure::{
    EngineMeasurementPhase, JobLost, MeasureEvent, MeasureFailure, MeasureJob, MeasureRequest,
    MeasurementProgress as EngineMeasurementProgress, OPENING_LIMIT, POINT_LIMIT, hang_silence,
    job_time, measure_worker, record_attempt_failure, release_killed,
};
use perchcore_service_contracts::models::{MeasurementPhase, MeasurementProgress, MeasurementState};
use seismic::PointKey;
use seismic::measure::Record;
use tokio::sync::{mpsc, watch};

use crate::device_lock::{DeviceJob, DeviceLock, Requested, ResidentRoom};
use crate::residency::worker::{JobWorker, RETIREMENT_RETRY};
use crate::worker_process::WorkerLauncher;

/// The first retry's delay after a failed job. A retry waits at least twice as long as the failed
/// job ran, so a job that fails every time occupies the device at most a third of the time, and
/// each further failure doubles the delay, up to [`LAST_RETRY`].
const FIRST_RETRY: Duration = Duration::from_secs(40);
/// The longest retry delay: a failure is retried at least hourly while the service runs.
const LAST_RETRY: Duration = Duration::from_secs(60 * 60);

/// The jobs in a row that could not open the device before what is stored, where it gives
/// assessment no costs, is published unavailable: the second confirms the first was no
/// transient, as a point's ended jobs do.
const UNOPENED_JOBS: u32 = 2;

/// What the measurement job reports: its state, and what is stored of the machine for
/// assessment.
#[derive(Clone)]
pub struct MeasurementStatus<S = AssessmentSetup> {
    pub state: MeasurementState,
    pub measurements: S,
}

impl<S: StoredRecords> MeasurementStatus<S> {
    /// The status of `stored`, what is stored of the machine, before any job runs: `Measured`
    /// once it gives assessment its costs, whether or not a later point is still to be measured.
    pub fn stored(stored: S) -> Self {
        let state = match stored.stage() {
            Stage::Unmeasured => MeasurementState::Unmeasured,
            Stage::Refining | Stage::Settled => MeasurementState::Measured,
        };
        Self {
            state,
            measurements: stored,
        }
    }

    /// When the machine's measurements are permanently unavailable (for example,
    /// the measurement job could not open the device), returns the refusal reason.
    pub fn unavailable_reason(&self) -> Option<&str> {
        self.measurements.unavailable_reason()
    }
}

/// How far what is stored has come, all the job reads of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// It gives assessment no costs yet.
    Unmeasured,
    /// It gives assessment its costs, and a later point is still to be measured.
    Refining,
    /// Nothing is left to measure: the costs are complete, or there are none to be had.
    Settled,
}

/// What is stored of the machine, as far as the job reads it.
pub trait StoredRecords: Clone + Send + Sync + 'static {
    fn stage(&self) -> Stage;
    /// What is stored, its costs unavailable for `reason`: settled, so every model counts as
    /// measured, its speed unavailable.
    fn unavailable(&self, reason: String) -> Self;
    /// When costs are permanently unavailable, the refusal reason.
    fn unavailable_reason(&self) -> Option<&str>;
    /// Whether `other` has different graph memory pricing from `self` (for example,
    /// `PointRequest::GraphCost` landed for the selected device or a secondary mesh device).
    fn graph_cost_changed(&self, _other: &Self) -> bool {
        false
    }
}

impl StoredRecords for AssessmentSetup {
    fn stage(&self) -> Stage {
        match &self.measurements {
            Measurements::Pending(_) => Stage::Unmeasured,
            Measurements::Measured { pending: true, .. } => Stage::Refining,
            Measurements::Measured { pending: false, .. } | Measurements::Unavailable { .. } => Stage::Settled,
        }
    }

    fn unavailable(&self, reason: String) -> Self {
        Self {
            structure: Arc::clone(&self.structure),
            measurements: Measurements::Unavailable { reason },
        }
    }

    fn unavailable_reason(&self) -> Option<&str> {
        match &self.measurements {
            Measurements::Unavailable { reason } => Some(reason.as_str()),
            Measurements::Pending(_) | Measurements::Measured { .. } => None,
        }
    }

    fn graph_cost_changed(&self, other: &Self) -> bool {
        self.structure.selected.graph_cost != other.structure.selected.graph_cost
            || self.structure.devices.len() != other.structure.devices.len()
            || self
                .structure
                .devices
                .iter()
                .zip(&other.structure.devices)
                .any(|(a, b)| a.graph_cost != b.graph_cost)
    }
}

/// Publish `next` onto `status` only when the observable `MeasurementState` changes or `next`
/// crosses a semantic measurement boundary:
/// - stage transition (`Unmeasured -> Refining`, `Unmeasured -> Settled`, `Refining -> Settled`),
/// - availability transition (`Unavailable` <-> measured/unmeasured),
/// - `graph_cost` change (`PointRequest::GraphCost`), or
/// - `just_settled` (a post-`Settled` refinement pass requested by a load returned to `Settled`).
///
/// Intermediate `Refining -> Refining` jobs with unchanged availability and `graph_cost` do NOT
/// update `status`, avoiding redundant throwaway `AssessmentEnvironmentId` churn and full catalog
/// re-assessment storms while live resident loads still reprice directly from disk via
/// `resident.reprice()` after every job.
fn publish_status<S: StoredRecords>(
    status: &watch::Sender<MeasurementStatus<S>>,
    state: MeasurementState,
    next: S,
    just_settled: bool,
) -> bool {
    status.send_if_modified(|current| {
        let semantic_change = just_settled
            || current.measurements.stage() != next.stage()
            || current.measurements.unavailable_reason().is_some()
                != next.unavailable_reason().is_some()
            || current.measurements.graph_cost_changed(&next);
        if semantic_change {
            current.state = state;
            current.measurements = next;
            true
        } else if current.state != state {
            current.state = state;
            true
        } else {
            false
        }
    })
}

/// The jobs in a row, of this service's run, that could not open the device, and why the last
/// could not.
struct Unopened {
    jobs: u32,
    reason: String,
}

/// What is published of `stored`: unavailable where it gives assessment no costs and
/// [`UNOPENED_JOBS`] jobs in a row could not open the device, as it is otherwise.
fn published<S: StoredRecords>(stored: S, unopened: Option<&Unopened>) -> S {
    match unopened {
        Some(Unopened { jobs, reason }) if *jobs >= UNOPENED_JOBS && stored.stage() == Stage::Unmeasured => {
            stored.unavailable(format!("the measurement job could not open the device in {jobs} jobs in a row: {reason}"))
        }
        _ => stored,
    }
}

/// Minimum interval between steady-state progress publications during a measurement job; phase
/// transitions and completion publish immediately.
const PROGRESS_THROTTLE: Duration = Duration::from_millis(120);

fn contract_phase(phase: EngineMeasurementPhase) -> MeasurementPhase {
    match phase {
        EngineMeasurementPhase::Baseline => MeasurementPhase::Baseline,
        EngineMeasurementPhase::MemoryAndStorage => MeasurementPhase::MemoryAndStorage,
        EngineMeasurementPhase::TokenGeneration => MeasurementPhase::TokenGeneration,
        EngineMeasurementPhase::PromptProcessing => MeasurementPhase::PromptProcessing,
        EngineMeasurementPhase::LongContextAttention => MeasurementPhase::LongContextAttention,
    }
}

fn contract_progress(progress: EngineMeasurementProgress) -> MeasurementProgress {
    MeasurementProgress {
        completed: progress.completed,
        total: progress.total,
        phase: contract_phase(progress.phase),
    }
}

/// What a job's reader passes on, in order: its opening of the device, then each point it
/// attempts and each record it stores, then the outcome.
pub enum JobFrame {
    Probed,
    Opened,
    Progress(EngineMeasurementProgress),
    Attempting(PointKey),
    Recorded(PointKey, Record),
    Finished(Result<Vec<MeasureFailure>, JobLost>),
}

/// How a retired job process exited.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RetiredProcess {
    /// Whether the process was terminated by an external shutdown signal (`SIGTERM` or `SIGINT`),
    /// rather than crashing or being killed by its host.
    pub interrupted: bool,
}

/// A started job's process.
pub trait JobProcess: Send + 'static {
    /// Return once the process is gone. One that `reported` its outcome is given
    /// [`GRACEFUL_EXIT`](crate::residency::controller::GRACEFUL_EXIT) to exit on its own, as a
    /// reported Prepare is; any other is killed. Blocking. A process whose end the system will
    /// not show comes back with why ([`crate::residency::worker::RETIREMENT_RETRY`]).
    fn retire(self: Box<Self>, reported: bool) -> Result<RetiredProcess, (Box<dyn JobProcess>, std::io::Error)>;
    /// The process's recent standard error, for a lost job's report.
    fn diagnostics(&self) -> String;
    /// The process, where it is one of the system's.
    fn process(&self) -> Option<seismic::ProcessId> {
        None
    }
}

/// A running job: its identity, its reader's frames and its process.
pub struct StartedJob {
    pub job: MeasureJob,
    pub frames: mpsc::Receiver<JobFrame>,
    pub process: Box<dyn JobProcess>,
}

/// The machine the job measures: what is stored of it for assessment, and a job that measures
/// the rest.
pub trait MeasuredMachine: Send + Sync + 'static {
    /// What assessment reads of the stored records.
    type Stored: StoredRecords;
    /// What the stored records give assessment now. Blocking; measures nothing.
    fn stored(&self) -> Self::Stored;
    /// Start a measurement job that has `time` from its device's opening to begin points in.
    /// Blocking.
    fn start(&self, time: Duration) -> anyhow::Result<StartedJob>;
    /// Release preempted `job`'s attempts of `keys`, so none is counted. Blocking.
    fn release_killed(&self, job: MeasureJob, keys: &[PointKey]) -> anyhow::Result<()>;
    /// Record why `job`'s active attempt of `key` ended (a hang kill or unexpected worker crash)
    /// so that if the point later becomes unobtainable its recorded reason includes the actual
    /// failure diagnostic. Blocking.
    fn record_failure(&self, _job: MeasureJob, _key: &PointKey, _reason: &str) -> anyhow::Result<()> {
        Ok(())
    }
    /// The room a job takes of its device's storage at most, its worker's own bytes among it,
    /// which a job beside an idle resident model claims of it first. Blocking.
    fn room(&self) -> anyhow::Result<u64>;
}

/// This service's machine: the assessment structure and the job it runs in an inference worker
/// process.
pub struct ServiceMachine {
    pub structure: Arc<AssessmentStructure>,
    pub launcher: WorkerLauncher,
    /// The paths the service discovered with, which the job discovers with.
    pub served: Vec<std::path::PathBuf>,
    /// The kernel cache the job stores its records and attempts in.
    pub kernels: std::path::PathBuf,
    /// The model store, whose volume's read line the job measures.
    pub storage: std::path::PathBuf,
}

impl ServiceMachine {
    /// The job measuring `structure`'s selected executor and the model store `storage` into the
    /// kernel cache `kernels`, discovering with the paths `served`, which the service discovered
    /// with.
    pub fn new(
        structure: Arc<AssessmentStructure>,
        launcher: WorkerLauncher,
        served: Vec<std::path::PathBuf>,
        kernels: std::path::PathBuf,
        storage: std::path::PathBuf,
    ) -> Self {
        Self {
            structure,
            launcher,
            served,
            kernels,
            storage,
        }
    }
}

/// A job identity distinct from the jobs before it: the time it starts, in nanoseconds since the
/// Unix epoch. Jobs on a device run one at a time, each after the last ended, so their start
/// times differ unless the system clock is set back (a clock before the epoch reads as the
/// epoch).
fn next_job() -> MeasureJob {
    let since = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    MeasureJob(u64::try_from(since.as_nanos()).unwrap_or(u64::MAX))
}

impl MeasuredMachine for ServiceMachine {
    type Stored = AssessmentSetup;

    fn stored(&self) -> AssessmentSetup {
        self.structure.stored(&self.kernels, &self.storage)
    }

    fn start(&self, time: Duration) -> anyhow::Result<StartedJob> {
        let job = next_job();
        let target = self
            .structure
            .next_measurement_device(&self.kernels, &self.storage);
        let request = MeasureRequest {
            paths: self.served.clone(),
            kernels: self.kernels.clone(),
            storage: self.storage.clone(),
            executor: target.info.selector(),
            job,
            time,
        };
        let (worker, transport) = JobWorker::spawn(&self.launcher)?;
        let (frames, receiver) = mpsc::channel(64);
        let reader = seismic::threads::spawn(format!("measurement-job-{}", worker.pid()), move || {
            // A driver past its deadline has stopped reading: what is left is dropped.
            let outcome = measure_worker(transport, request, |event| {
                let _ = frames.blocking_send(match event {
                    MeasureEvent::Attempting(key) => JobFrame::Attempting(key),
                    MeasureEvent::Probed => JobFrame::Probed,
                    MeasureEvent::Opened => JobFrame::Opened,
                    MeasureEvent::Progress(progress) => JobFrame::Progress(progress),
                    MeasureEvent::Recorded(key, record) => JobFrame::Recorded(key, record),
                });
            });
            let _ = frames.blocking_send(JobFrame::Finished(outcome));
        });
        if let Err(error) = reader {
            worker.retire(false).map_err(|(_, error)| error)?;
            return Err(error.into());
        }
        Ok(StartedJob {
            job,
            frames: receiver,
            process: Box::new(worker),
        })
    }

    fn release_killed(&self, job: MeasureJob, keys: &[PointKey]) -> anyhow::Result<()> {
        for key in keys {
            release_killed(&self.kernels, job, key)?;
        }
        Ok(())
    }

    fn record_failure(&self, job: MeasureJob, key: &PointKey, reason: &str) -> anyhow::Result<()> {
        record_attempt_failure(&self.kernels, job, key, reason)?;
        Ok(())
    }

    fn room(&self) -> anyhow::Result<u64> {
        let target = self
            .structure
            .next_measurement_device(&self.kernels, &self.storage);
        self.structure
            .measurement_room_for(target)
            .map_err(anyhow::Error::msg)
    }
}

#[cfg(unix)]
fn terminated_by_shutdown_signal(status: std::process::ExitStatus) -> bool {
    use std::os::unix::process::ExitStatusExt as _;
    matches!(status.signal(), Some(libc::SIGTERM | libc::SIGINT))
}

#[cfg(not(unix))]
fn terminated_by_shutdown_signal(_status: std::process::ExitStatus) -> bool {
    false
}

impl JobProcess for JobWorker {
    fn retire(self: Box<Self>, reported: bool) -> Result<RetiredProcess, (Box<dyn JobProcess>, std::io::Error)> {
        JobWorker::retire(*self, reported)
            .map(|status| RetiredProcess {
                interrupted: terminated_by_shutdown_signal(status),
            })
            .map_err(|(worker, error)| (Box::new(worker) as Box<dyn JobProcess>, error))
    }

    fn diagnostics(&self) -> String {
        JobWorker::diagnostics(self)
    }

    fn process(&self) -> Option<seismic::ProcessId> {
        Some(seismic::ProcessId::of(self.pid()))
    }
}

/// Wait until `shutdown` signals true. A dropped sender never triggers shutdown on its own.
async fn wait_shutdown(shutdown: &mut watch::Receiver<bool>) {
    if shutdown.wait_for(|shutting_down| *shutting_down).await.is_err() {
        std::future::pending::<()>().await;
    }
}

/// Start owning the measurement job of `machine` on `device`, from `stored`, what was stored of
/// it at start, each job starting only once `settled` holds (the assessment pool's work on the
/// device is done, [`crate::assessment::HostDevice`]), stopping cleanly when `shutdown` signals
/// true so any in-flight job is retired and its attempt markers released before the service exits.
/// Returns the job's status receiver (from [`MeasurementStatus::stored`] on) and its owner handle.
pub fn start<M: MeasuredMachine>(
    machine: Arc<M>,
    stored: M::Stored,
    device: DeviceLock,
    settled: watch::Receiver<bool>,
    shutdown: watch::Receiver<bool>,
) -> (
    watch::Receiver<MeasurementStatus<M::Stored>>,
    perchcore_service_utils::owner::Owner,
) {
    let (status, receiver) = watch::channel(MeasurementStatus::stored(stored));
    let owner = perchcore_service_utils::owner::spawn(
        "the measurement job",
        run(machine, device, settled, shutdown, status),
    );
    (receiver, owner)
}

/// What the stored records give assessment, read on the blocking pool.
async fn read_stored<M: MeasuredMachine>(machine: &Arc<M>) -> M::Stored {
    let machine = Arc::clone(machine);
    perchcore_service_utils::blocking::run(move || machine.stored()).await
}

/// Run jobs, each given the [`job_time`], while a point request is outstanding: assessment's
/// standing requests, whatever the models assessed, and what loads request (`PointRequests`). A job
/// measures assessment's standing points first, their samples sharing `MEASUREMENT_SECONDS` of
/// sampling, each point it begins formed and timed to its end and what it does not reach left to
/// the next job, which resumes it; assessment has its costs, and the state is `Measured`, once the
/// probe and the required figures are stored, and the jobs after that measure the rest and what
/// loads request. Each
/// job runs with the device to itself or beside an idle resident model, once that model's worker
/// made its room, deferring while a model in use or loading shares it or a catalog optimization
/// holds it ([`DeviceLock::measurement`]) and while `settled` does not hold, preempted when
/// residency wants it back or a request the idle model, and retried after a failure with a backoff that doubles. A preempted
/// job is no failure: the next resumes from what it stored. Nor is a job that ended with records
/// stored and no point failing: the next follows at once. A figure that could not be read outside
/// its points' timings fails each job alike and stays priced, so it is no job's failure. A job
/// that stored nothing failed, as one begins a point whenever it opens the device, and so did one
/// that hung, whatever it stored, the attempt it was inside counted. Jobs that cannot open the device are kept account of, and once
/// [`UNOPENED_JOBS`] in a row could not, what is stored is published unavailable while the jobs
/// go on ([`published`]). The hardware and driver identities are the inventory's revision, fixed for the
/// service's life, so the backoff is this process's and a changed identity is the next process's discovery, starting anew.
async fn run<M: MeasuredMachine>(
    machine: Arc<M>,
    device: DeviceLock,
    mut settled: watch::Receiver<bool>,
    mut shutdown: watch::Receiver<bool>,
    status: watch::Sender<MeasurementStatus<M::Stored>>,
) {
    // A streamed load stores its point requests while it holds the device:
    // what it stored is read again once the device changes, as the job's records are after each
    // job, and requests it left run jobs again.
    let mut changes = device.changes();
    let mut requests = device.requests();
    let mut backoff = FIRST_RETRY;
    // What is stored, as the jobs read it: what is published may be unavailable instead
    // (`published`), and intermediate `Refining` updates are coalesced until `Settled`.
    let mut stage = status.borrow().measurements.stage();
    loop {
        if *shutdown.borrow() {
            return;
        }
        // The jobs in a row that could not open the device, since one last did.
        let mut unopened: Option<Unopened> = None;
        while stage != Stage::Settled {
            if *shutdown.borrow() {
                return;
            }
            // A pool that is gone has no work left on the device.
            tokio::select! {
                () = wait_shutdown(&mut shutdown) => return,
                _ = settled.wait_for(|settled| *settled) => {}
            }
            let mut held = tokio::select! {
                () = wait_shutdown(&mut shutdown) => return,
                held = device.measurement() => held,
            };
            // Beside an idle resident model, the model's worker makes room for what the job lays out
            // first; a model that cannot leaves the job to wait for it to change. The hold's end
            // releases the room (`DeviceJob`'s drop).
            let beside = held.beside().cloned();
            if let Some(resident) = &beside {
                match make_room(&machine, resident.as_ref(), &mut held, &mut shutdown).await {
                    Room::Made => {}
                    Room::Preempted => continue,
                    Room::Shutdown => {
                        drop(held);
                        return;
                    }
                    // The job cannot say what it lays out: it fails, as one that stored nothing.
                    Room::Unsized(error) => {
                        tracing::warn!(%error, "the measurement job's room could not be computed");
                        drop(held);
                        if !retry(&status, &mut backoff, Duration::ZERO, &mut requests, &mut shutdown).await {
                            return;
                        }
                        continue;
                    }
                    Room::Unmade(reason) => {
                        tracing::info!(%reason, "the resident model cannot make the measurement job's room");
                        let mut preemption = held.preemption();
                        drop(held);
                        tokio::select! {
                            () = wait_shutdown(&mut shutdown) => return,
                            () = preemption.preempted() => {}
                        }
                        continue;
                    }
                }
            }
            // A job refining measured costs leaves them measured, whatever becomes of it.
            let measured = status.borrow().measurements.stage() != Stage::Unmeasured;
            if !measured {
                status.send_modify(|status| {
                    if !matches!(status.state, MeasurementState::Measuring { .. }) {
                        status.state = MeasurementState::Measuring { progress: None };
                    }
                });
            }
            let started = tokio::time::Instant::now();
            requests.mark_seen();
            let mut last_published: Option<(MeasurementProgress, tokio::time::Instant)> = None;
            let (end, released, failed_attempt) = run_job(&machine, held, &mut shutdown, |progress| {
                if measured {
                    return;
                }
                let now = tokio::time::Instant::now();
                let should_publish = match last_published {
                    None => true,
                    Some((prev, at)) => {
                        prev != progress
                            && (prev.phase != progress.phase
                                || progress.completed >= progress.total
                                || now.duration_since(at) >= PROGRESS_THROTTLE)
                    }
                };
                if should_publish {
                    last_published = Some((progress, now));
                    status.send_if_modified(|status| {
                        let next = MeasurementState::Measuring {
                            progress: Some(progress),
                        };
                        if status.state == next {
                            false
                        } else {
                            status.state = next;
                            true
                        }
                    });
                }
            })
            .await;
            if matches!(end.outcome, JobOutcome::Shutdown) {
                if let Some((job, keys)) = released {
                    if let Err(error) = release_killed_attempts(&machine, job, &keys).await {
                        tracing::error!(
                            error = %format!("{error:#}"),
                            "a shutdown measurement job's attempts could not be released"
                        );
                    }
                }
                return;
            }
            // A preempted or signal-interrupted job's attempts are released before what is stored
            // is read, and before the next job starts: a counted attempt would read as its point's
            // failure. A release that fails is retried on the failure's backoff until it succeeds,
            // and the job's end is then taken as any other's.
            if let Some((job, keys)) = released {
                while let Err(error) = release_killed_attempts(&machine, job, &keys).await {
                    tracing::error!(error = %format!("{error:#}"), "a preempted measurement job's attempts could not be released");
                    if !retry(&status, &mut backoff, Duration::ZERO, &mut requests, &mut shutdown).await {
                        return;
                    }
                }
            }
            // Persist the concrete diagnostic (hang timeout + stderr or worker crash reason) onto
            // the active point's attempt marker before the next job reads it.
            if let Some((job, key, reason)) = failed_attempt {
                if let Err(error) = record_failed_attempt(&machine, job, key, reason).await {
                    tracing::warn!(
                        error = %format!("{error:#}"),
                        "a failed measurement job's attempt diagnostic could not be recorded"
                    );
                }
            }
            // The room was the model's again as the hold ended, and what the job stored prices its
            // experts, read from what is stored, measuring nothing.
            let JobEnd { outcome, recorded, probed, opened } = end;
            if let (Some(resident), true) = (&beside, recorded > 0) {
                resident.reprice();
            }
            // Whether the job could not open the device: it ended without, or hung in the
            // opening. One the device refused as busy may open it later, and one never started
            // says nothing of the device: each is retried on the failures' backoff alone.
            let (outcome, hung_detail, unopened_job) = match outcome {
                JobOutcome::Unstarted(reason) => (
                    Some(Err(JobLost(format!("starting the job: {reason}")))),
                    None,
                    false,
                ),
                JobOutcome::Ended(outcome) => {
                    let busy = matches!(&outcome, Ok(failures) if failures.iter().any(|failure| matches!(failure, MeasureFailure::Busy { .. })));
                    (Some(outcome), None, !opened && !busy)
                }
                JobOutcome::Hung { reason, point } => (None, Some((reason, point)), !opened),
                // No failure and no progress: the state is what is stored, the records the job
                // stored before it was killed among it, as they already price the model it ran
                // beside.
                JobOutcome::Preempted => {
                    let prev_stage = stage;
                    let stored = read_stored(&machine).await;
                    stage = stored.stage();
                    let next = published(stored, unopened.as_ref());
                    let state = MeasurementStatus::stored(next.clone()).state;
                    let just_settled = prev_stage != Stage::Settled && stage == Stage::Settled;
                    publish_status(&status, state, next, just_settled);
                    // Give a simultaneous process-group shutdown signal a turn before starting a
                    // replacement job.
                    tokio::task::yield_now().await;
                    continue;
                }
                JobOutcome::Shutdown => unreachable!("shutdown returns immediately after releasing attempts"),
            };
            if opened {
                unopened = None;
            } else if unopened_job {
                let reason = match (&outcome, &hung_detail) {
                    (Some(Ok(failures)), _) => failures.iter().map(ToString::to_string).collect::<Vec<_>>().join("; "),
                    (Some(Err(lost)), _) => lost.to_string(),
                    (None, Some((reason, _))) => format!("opening it did not end within {OPENING_LIMIT:?} ({reason})"),
                    (None, None) => format!("opening it did not end within {OPENING_LIMIT:?}"),
                };
                let jobs = unopened.as_ref().map_or(0, |unopened| unopened.jobs) + 1;
                tracing::warn!(jobs, %reason, "the measurement job could not open the device");
                unopened = Some(Unopened { jobs, reason });
            }
            let failed = match &outcome {
                Some(Ok(failures)) => {
                    for failure in failures {
                        tracing::warn!(%failure, "the measurement job could not measure");
                    }
                    failures.iter().any(MeasureFailure::fails_job)
                }
                Some(Err(error)) => {
                    tracing::warn!(%error, "the measurement job was lost");
                    true
                }
                None => {
                    match &hung_detail {
                        Some((reason, Some(point))) => tracing::warn!(
                            %reason,
                            configuration = ?point.configuration,
                            point = ?point.point,
                            "the measurement job hung, and was killed"
                        ),
                        Some((reason, None)) => tracing::warn!(
                            %reason,
                            "the measurement job hung, and was killed"
                        ),
                        None => tracing::warn!("the measurement job hung, and was killed"),
                    }
                    true
                }
            };
            let progressed = (recorded > 0 || probed > 0) && !failed;
            let prev_stage = stage;
            let stored = read_stored(&machine).await;
            stage = stored.stage();
            let measurements = published(stored, unopened.as_ref());
            let state = match measurements.stage() {
                Stage::Unmeasured => MeasurementState::Measuring {
                    progress: last_published.map(|(progress, _)| progress),
                },
                Stage::Refining | Stage::Settled => MeasurementState::Measured,
            };
            let just_settled = prev_stage != Stage::Settled && stage == Stage::Settled;
            publish_status(&status, state, measurements, just_settled);
            // It ended with what it measured stored: the next job takes the rest. One that stored
            // nothing, failed or hung otherwise fails: the next one, after the backoff, takes it.
            if stage == Stage::Settled || progressed {
                backoff = FIRST_RETRY;
            } else if !retry(&status, &mut backoff, started.elapsed(), &mut requests, &mut shutdown).await {
                return;
            }
        }
        // The last state stands for as long as anything reads it, what is stored read again after
        // each change of the device: a load's requests leave it unsettled, and the jobs resume.
        tokio::select! {
            () = status.closed() => return,
            () = wait_shutdown(&mut shutdown) => return,
            () = changes.changed() => {}
        }
        let stored = read_stored(&machine).await;
        stage = stored.stage();
        if stage == Stage::Settled {
            status.send_modify(|status| status.measurements = stored);
        } else if stage == Stage::Unmeasured {
            publish_status(&status, MeasurementState::Unmeasured, stored, false);
        }
    }
}

/// Wait out the backoff after a job that ran for `ran` failed, at least twice `ran` and at most
/// [`LAST_RETRY`], which then doubles: reported as the state where what is stored gives
/// assessment no costs yet, and otherwise only refining them, so the state stays `Measured`.
/// Wakes immediately when an explicit [`DeviceLock::requested`] arrives (e.g. `models load` after
/// VRAM contention clears) instead of stalling up to [`LAST_RETRY`].
/// Returns `false` if `shutdown` fires before the backoff finishes.
async fn retry<S: StoredRecords>(
    status: &watch::Sender<MeasurementStatus<S>>,
    backoff: &mut Duration,
    ran: Duration,
    requests: &mut Requested,
    shutdown: &mut watch::Receiver<bool>,
) -> bool {
    let delay = (*backoff).max(ran.saturating_mul(2)).min(LAST_RETRY);
    retrying(status, delay);
    tokio::select! {
        () = wait_shutdown(shutdown) => return false,
        () = requests.requested() => {
            *backoff = FIRST_RETRY;
            return true;
        }
        () = tokio::time::sleep(delay) => {}
    }
    *backoff = delay.saturating_mul(2).min(LAST_RETRY);
    true
}

/// Report the job as failed, retried after `delay`, where what is stored gives assessment no
/// costs yet; otherwise it only refines them, and the state stays `Measured`.
fn retrying<S: StoredRecords>(status: &watch::Sender<MeasurementStatus<S>>, delay: Duration) {
    let retry_at = std::time::SystemTime::now() + delay;
    status.send_if_modified(|status| {
        let failed = status.measurements.stage() == Stage::Unmeasured;
        if failed {
            status.state = MeasurementState::Failed {
                retry_at: epoch_millis(retry_at),
            };
        }
        failed
    });
}

/// How one job ended: its outcome, the records it stored, and whether it opened the device.
struct JobEnd {
    outcome: JobOutcome,
    recorded: usize,
    probed: usize,
    opened: bool,
}

/// What ended a job.
enum JobOutcome {
    /// Its worker could not be started, and why.
    Unstarted(String),
    /// It reported its outcome, or was lost.
    Ended(Result<Vec<MeasureFailure>, JobLost>),
    /// It hung: it was silent past [`hang_silence`]. It was killed, and the attempt it was inside
    /// counts, carrying its timeout + worker diagnostics and active point when known.
    Hung {
        reason: String,
        point: Option<PointKey>,
    },
    /// Residency wanted the device, a request wanted the idle model the job ran beside, or an
    /// external shutdown signal interrupted the worker: the job was killed, and its attempts
    /// released.
    Preempted,
    /// The service is shutting down: the job was retired, its attempts released, and the owner
    /// stops cleanly.
    Shutdown,
}

/// How making a measurement job's room beside an idle resident model ended.
enum Room {
    Made,
    /// The job was preempted first.
    Preempted,
    /// The service is shutting down.
    Shutdown,
    /// Why the job's room could not be computed.
    Unsized(String),
    /// Why the room is not made.
    Unmade(Unmade),
}

/// Why a measurement job's room beside an idle resident model is not made.
enum Unmade {
    /// The model cannot make it.
    Refused(RoomRefusal),
    /// The model's worker cannot answer.
    Unanswered(RequestError),
}

impl std::fmt::Display for Unmade {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(refusal) => refusal.fmt(f),
            Self::Unanswered(error) => error.fmt(f),
        }
    }
}

/// Ask `resident`'s worker to make room for what the job lays out at most
/// ([`MeasuredMachine::room`]), unless `job` is preempted or `shutdown` fires first.
async fn make_room<M: MeasuredMachine>(
    machine: &Arc<M>,
    resident: &dyn ResidentRoom,
    job: &mut DeviceJob,
    shutdown: &mut watch::Receiver<bool>,
) -> Room {
    if *shutdown.borrow() {
        return Room::Shutdown;
    }
    if job.check_preempted() {
        return Room::Preempted;
    }
    let room = {
        let machine = Arc::clone(machine);
        let sizing = perchcore_service_utils::blocking::run(move || machine.room());
        tokio::select! {
            biased;
            () = wait_shutdown(shutdown) => return Room::Shutdown,
            () = job.preempted() => return Room::Preempted,
            room = sizing => room,
        }
    };
    let bytes = match room {
        Ok(bytes) => bytes,
        Err(error) => return Room::Unsized(format!("{error:#}")),
    };
    if *shutdown.borrow() {
        return Room::Shutdown;
    }
    if job.check_preempted() {
        return Room::Preempted;
    }
    tokio::select! {
        biased;
        () = wait_shutdown(shutdown) => Room::Shutdown,
        () = job.preempted() => Room::Preempted,
        answer = resident.claim(bytes) => match answer {
            Ok(RoomAnswer::Made) => Room::Made,
            Ok(RoomAnswer::Refused(refusal)) => Room::Unmade(Unmade::Refused(refusal)),
            Ok(RoomAnswer::Released) => unreachable!("the job's room is released only by the end of its hold"),
            Err(error) => Room::Unmade(Unmade::Unanswered(error)),
        },
    }
}

/// Why a job was killed before it reported.
enum Killed {
    Hung,
    Preempted,
    Shutdown,
}

/// Release the attempts killed job `job` reported, `keys`, on the blocking pool.
async fn release_killed_attempts<M: MeasuredMachine>(
    machine: &Arc<M>,
    job: MeasureJob,
    keys: &[PointKey],
) -> anyhow::Result<()> {
    let (machine, keys) = (Arc::clone(machine), keys.to_vec());
    perchcore_service_utils::blocking::run(move || machine.release_killed(job, &keys)).await
}

/// Record the concrete failure diagnostic for `job`'s active attempt of `key` on the blocking pool.
async fn record_failed_attempt<M: MeasuredMachine>(
    machine: &Arc<M>,
    job: MeasureJob,
    key: PointKey,
    reason: String,
) -> anyhow::Result<()> {
    let machine = Arc::clone(machine);
    perchcore_service_utils::blocking::run(move || machine.record_failure(job, &key, &reason)).await
}

/// A failed attempt diagnostic to attach to `job`'s active point marker: `(job, key, reason)`.
type FailedAttempt = (MeasureJob, PointKey, String);

/// One job on `exclusive`, given the [`job_time`] from its device's opening, in which it begins
/// points and each it begins runs to its end. Its frames are read until it reports its outcome,
/// it hangs (silent past [`hang_silence`] since its start or its last frame), residency wants
/// the device, or `shutdown` signals true, any of which kills it at once; its process
/// is then proven retired, and only then the device released. A preempted, shutdown, or
/// signal-interrupted job's attempts are returned, its process gone and every one it reported
/// read, for its owner to release, so normal preemption or shutdown does not count against a
/// point; a hung or crashed job's are not, as what it was inside hung or crashed, and its
/// active point's failure diagnostic is returned to record on the attempt marker.
async fn run_job<M: MeasuredMachine>(
    machine: &Arc<M>,
    mut exclusive: DeviceJob,
    shutdown: &mut watch::Receiver<bool>,
    mut on_progress: impl FnMut(MeasurementProgress),
) -> (JobEnd, Option<(MeasureJob, Vec<PointKey>)>, Option<FailedAttempt>) {
    if *shutdown.borrow() {
        return (
            JobEnd {
                outcome: JobOutcome::Shutdown,
                recorded: 0,
                probed: 0,
                opened: false,
            },
            None,
            None,
        );
    }
    if exclusive.check_preempted() {
        return (
            JobEnd {
                outcome: JobOutcome::Preempted,
                recorded: 0,
                probed: 0,
                opened: false,
            },
            None,
            None,
        );
    }
    let time = job_time();
    let started = {
        let machine = Arc::clone(machine);
        perchcore_service_utils::blocking::run(move || machine.start(time)).await
    };
    let StartedJob {
        job,
        mut frames,
        process,
    } = match started {
        Ok(started) => started,
        Err(error) => {
            let outcome = JobOutcome::Unstarted(format!("{error:#}"));
            return (JobEnd { outcome, recorded: 0, probed: 0, opened: false }, None, None);
        }
    };
    // Beside an idle resident model, the room it made is credited by the job's footprint.
    if let Some(process) = process.process() {
        exclusive.credit(process);
    }
    let started = tokio::time::Instant::now();
    // Every point the job reported attempting: those a killed job's markers may count.
    let mut attempted = Vec::new();
    // The point currently in flight (last `Attempting` not yet `Recorded`).
    let mut active_point: Option<PointKey> = None;
    // Whether the job reported opening the device.
    let mut opened = false;
    // The records the job reported storing.
    let mut recorded = 0;
    // Device-property probe completions reported by the job.
    let mut probed = 0;
    let outcome = loop {
        tokio::select! {
            biased;
            () = wait_shutdown(shutdown) => break Err(Killed::Shutdown),
            () = exclusive.preempted() => break Err(Killed::Preempted),
            frame = frames.recv() => {
                match frame {
                    Some(JobFrame::Attempting(key)) => {
                        tracing::info!(
                            elapsed_ms = u64::try_from(started.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                            configuration = ?key.configuration,
                            point = ?key.point,
                            "measurement attempting"
                        );
                        active_point = Some(key.clone());
                        attempted.push(key);
                    }
                    Some(JobFrame::Probed) => {
                        probed += 1;
                    }
                    Some(JobFrame::Opened) => {
                        tracing::info!(
                            elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                            "measurement opened the device"
                        );
                        opened = true;
                    }
                    Some(JobFrame::Progress(progress)) => {
                        on_progress(contract_progress(progress));
                    }
                    Some(JobFrame::Recorded(key, record)) => {
                        recorded += 1;
                        if active_point.as_ref() == Some(&key) {
                            active_point = None;
                        }
                        log_record(&key, &record);
                    }
                    Some(JobFrame::Finished(outcome)) => break Ok(outcome),
                    None => break Ok(Err(JobLost("the job's reader ended".into()))),
                }
            }
            // Each frame ends the silence: a job is hung only once silent past its limit.
            () = tokio::time::sleep(hang_silence(opened)) => break Err(Killed::Hung),
        }
    };
    let hung_diagnostics = matches!(outcome, Err(Killed::Hung)).then(|| process.diagnostics());
    tracing::info!(
        elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        outcome = match &outcome {
            Ok(Ok(_)) => "reported",
            Ok(Err(_)) => "lost",
            Err(Killed::Hung) => "hung",
            Err(Killed::Preempted) => "preempted",
            Err(Killed::Shutdown) => "shutdown",
        },
        "measurement job ended"
    );
    let outcome = outcome.map(|outcome| {
        outcome.map_err(|lost| match process.diagnostics() {
            diagnostics if diagnostics.is_empty() => lost,
            diagnostics => JobLost(format!("{lost}; worker diagnostics: {diagnostics}")),
        })
    });
    // The device is released only once the process is proven gone, however long the kernel takes
    // to reap it, so no load or request starts beside a job still holding memory. The hold moves
    // with the retirement: a dropped wait detaches it, and the device stays held until it ends.
    // A process whose kill or reap the system refused keeps the device, and is tried again every
    // [`RETIREMENT_RETRY`], or at once when the device is wanted meanwhile, its outcome
    // standing until it is shown gone. Its failure to end is no failure of the job.
    let mut reported = matches!(outcome, Ok(Ok(_)));
    if outcome.is_ok() {
        exclusive.finished();
    }
    let job_failed = match &outcome {
        Ok(Ok(failures)) => failures.iter().any(MeasureFailure::fails_job),
        Ok(Err(_)) | Err(Killed::Hung | Killed::Shutdown) => true,
        Err(Killed::Preempted) => false,
    };
    if (recorded > 0 || probed > 0) && !job_failed {
        exclusive.progressed();
    }
    let mut retiring = (process, exclusive);
    let retired_exit = loop {
        let (process, exclusive) = retiring;
        let retired = perchcore_service_utils::blocking::run(move || {
            let retired = process.retire(reported);
            match retired {
                Ok(exit) => {
                    // The device is released, and with the room its footprint's credit, only now
                    // that no reused pid can be credited: a waiting share proceeds.
                    drop(exclusive);
                    Ok(exit)
                }
                Err((process, error)) => Err((process, exclusive, error)),
            }
        })
        .await;
        match retired {
            Ok(exit) => break exit,
            Err((process, mut exclusive, error)) => {
                tracing::error!(%error, "the measurement job could not be shown to have ended; it keeps the device and is tried again");
                // Asked to exit once already: it is stopped from here on.
                reported = false;
                tokio::select! {
                    () = tokio::time::sleep(RETIREMENT_RETRY) => {}
                    () = exclusive.preempted() => {}
                }
                retiring = (process, exclusive);
            }
        }
    };
    let killed = match outcome {
        // The worker lost its stream while the service is shutting down (for example a Unix
        // process-group `SIGTERM` that terminated the child before or concurrently with the
        // parent's signal task): treat as shutdown and release its attempts.
        Ok(Err(_)) if *shutdown.borrow() => Killed::Shutdown,
        // The worker was terminated by an external shutdown signal (`SIGTERM` or `SIGINT`) before
        // the parent observed shutdown: treat as preempted so its attempts are released.
        Ok(Err(_)) if retired_exit.interrupted => Killed::Preempted,
        Ok(outcome) => {
            let failed_attempt = match (&outcome, active_point) {
                (Err(lost), Some(key)) => Some((job, key, lost.0.clone())),
                _ => None,
            };
            return (
                JobEnd {
                    outcome: JobOutcome::Ended(outcome),
                    recorded,
                    probed,
                    opened,
                },
                None,
                failed_attempt,
            );
        }
        Err(killed) => killed,
    };
    // The process is gone, so its stream has ended: every attempt it reported, one its markers may
    // count, and every record it reported, which is stored, is read.
    while let Some(frame) = frames.recv().await {
        match frame {
            JobFrame::Attempting(key) => {
                active_point = Some(key.clone());
                attempted.push(key);
            }
            JobFrame::Probed => probed += 1,
            JobFrame::Opened => opened = true,
            JobFrame::Recorded(key, record) => {
                recorded += 1;
                if active_point.as_ref() == Some(&key) {
                    active_point = None;
                }
                log_record(&key, &record);
            }
            JobFrame::Progress(_) | JobFrame::Finished(_) => {}
        }
    }
    // A preempted or shutdown job says nothing of its points: their attempts are released. A hung
    // one hung in the point it was inside, whose attempt stays counted, as one that ended the job,
    // with its timeout and stderr diagnostics attached.
    let (outcome, released, failed_attempt) = match killed {
        Killed::Hung => {
            let limit = hang_silence(opened);
            let mut reason = format!("hung after {}s", limit.as_secs());
            if let Some(diagnostics) = hung_diagnostics
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                reason.push_str("; worker diagnostics: ");
                reason.push_str(diagnostics);
            }
            let failed_attempt = active_point
                .as_ref()
                .map(|key| (job, key.clone(), reason.clone()));
            (
                JobOutcome::Hung {
                    reason,
                    point: active_point,
                },
                false,
                failed_attempt,
            )
        }
        Killed::Preempted => (JobOutcome::Preempted, true, None),
        Killed::Shutdown => (JobOutcome::Shutdown, true, None),
    };
    (
        JobEnd {
            outcome,
            recorded,
            probed,
            opened,
        },
        released.then_some((job, attempted)),
        failed_attempt,
    )
}

fn log_record(key: &PointKey, record: &Record) {
    tracing::info!(key = ?key, record = ?record, "measurement recorded");
}

/// `time` in milliseconds since the Unix epoch, as the contract states times. A system clock
/// set before the epoch cannot state it: that is reported, and the time reads as the epoch.
fn epoch_millis(time: std::time::SystemTime) -> u64 {
    match time.duration_since(std::time::UNIX_EPOCH) {
        Ok(since) => u64::try_from(since.as_millis()).unwrap_or(u64::MAX),
        Err(error) => {
            tracing::error!(%error, "the system clock is set before the Unix epoch");
            0
        }
    }
}
