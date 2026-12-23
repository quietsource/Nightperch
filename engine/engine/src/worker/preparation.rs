//! Loading with preparation: the one way a host loads a model, and the one
//! way a model's kernels are searched.
//!
//! A load never searches. The search runs in a Prepare worker, a process of
//! its own that publishes each tuning unit's record to the kernel cache and
//! exits; a load, in another process, reads the records. So nothing the
//! search allocated exists in the process that serves, and a first load's
//! serving process is a later load's.
//!
//! [`load_prepared`] is the sequence every host runs. The load is first
//! asked to report tuning units without a stored record: one that finds
//! every unit decided is simply the load, at no further cost. One that meets
//! such a unit places nothing and ends; the model's Prepare then runs to its
//! end and its process is shown gone; and the load is started again, now
//! total: a unit still without a record, because the Prepare was stopped,
//! failed or could not run, is served at its canonical default. A load
//! under a development pin that tunes nothing is total from the start: no
//! Prepare runs for it.

use super::client::prepare_worker;
use super::protocol::{HostMessage, LoadProgress, WorkerMessage};
use super::transport::{FramedTransport, HostTransport};
use crate::error::{LoadError, PreviewError};
use crate::execution::LoadAttempt;
use crate::options::ExecutionManifest;
use perchcore_executor::{UnpreparedUnits, pinned_tuning};
use perchcore_service_utils::worker_ipc::{
    SpawnedWorkerChild, WorkerChildProcess, WorkerDiagnostics, clone_command, spawn_worker_child,
};
use std::fs::File;
use std::future::Future;
use std::io::BufReader;
use std::process::{Command, ExitStatus};

/// A worker process a host started for one request.
pub struct WorkerProcess<T, R> {
    /// The host's end of the process's transport.
    pub transport: T,
    /// Returns how the process ended, once it no longer exists; an error
    /// when that cannot be established. A worker that reported its outcome,
    /// or whose stream ended, exits on its own and is waited for, never
    /// killed: killing it would skip everything a normal exit completes, the
    /// system's compiled-kernel cache its search wrote among it. Only a
    /// worker that reported nothing and may still run is ended.
    pub retire: R,
}

/// What a worker had told its host when the host retires it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerReport {
    /// The worker reported its outcome: it is exiting on its own.
    Reported,
    /// The worker's stream ended before it reported an outcome: its process
    /// is ending, on its own or killed, and its exit says how.
    Ended,
    /// The worker reported no outcome and its stream did not end: it broke
    /// the protocol or its stream failed, and it may still run.
    Unreported,
}

/// How a retired worker's process ended ([`WorkerProcess::retire`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerEnd {
    /// It ended on its own, with this status: an exit code, or the signal
    /// that ended it (a crash, or a kill from outside, such as the
    /// system's under memory pressure).
    Exited(ExitStatus),
    /// Its host ended it, having had no outcome from it.
    Stopped,
    /// No process was there to observe: a worker in the host's own process.
    Unobserved,
}

impl std::fmt::Display for WorkerEnd {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exited(status) => write!(formatter, "its process ended: {status}"),
            Self::Stopped => formatter.write_str("its host ended its process"),
            Self::Unobserved => formatter.write_str("no process was observed"),
        }
    }
}

/// What became of preparation in a [`load_prepared`]. None of these fails
/// the load.
#[derive(Debug)]
pub enum Preparation {
    /// The load found every tuning unit decided, or a development pin
    /// decides them: nothing was started besides it.
    Unneeded,
    /// The load met a unit without a record, the Prepare ran to its end,
    /// and the load that followed read its records.
    Prepared,
    /// The manifest names no kernel cache, so no record could reach the
    /// load: no Prepare was started, and the load serves canonical defaults.
    Unshared,
    /// The Prepare did not run to its end. The records it published stand;
    /// the load serves canonical defaults for the units without one.
    Incomplete(LoadError),
}

/// Whether one price-settling attempt inside [`run_priced`] recorded
/// measurement progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettleProgress {
    /// At least one new measurement record was stored (or the outstanding
    /// request set shrank). Another preview/settle cycle is warranted even
    /// when the coarse pending request (such as a multi-point
    /// `CostWalk::Required`) still has points left to measure.
    Progressed,
    /// Settling ended without recording progress (for example, the job failed,
    /// stalled, or stored nothing). Continue only if the pending set itself
    /// changed; otherwise propagate `PricesPending`.
    Unchanged,
}

/// Failure of the `run` capability inside [`run_priced`].
pub enum PricedFailure<H, C, S = ()> {
    /// A load or Prepare worker failed with [`LoadError`], carrying caller
    /// context `C` and returning caller state `S` so [`run_priced`] can retry
    /// on [`LoadError::PricesPending`] without shared interior mutability.
    Load(LoadError, C, S),
    /// A non-worker host failure; propagated immediately without settling.
    Host(H),
}

/// Final error returned by [`run_priced`].
#[derive(Debug)]
pub enum PricedError<H, C> {
    /// Preview failed (including [`PreviewError::PricesPending`] when settling
    /// left the pending set unchanged).
    Preview(PreviewError),
    /// A load or Prepare worker failed (including [`LoadError::PricesPending`]
    /// when settling made no progress).
    Load(LoadError, C),
    /// A host capability (`settle`, `acquire_device`, or `run`) failed.
    Host(H),
}

/// Run a priced operation (`load_prepared` or `prepare`) as the single owner
/// of price settling and device-hold release/re-acquire.
///
/// 1. Acquire the device via `acquire_device` first so any background holder
///    (measurement or optimization) is preempted and retired before live
///    memory is observed.
/// 2. Preview while holding the device. If preview reports
///    [`PreviewError::PricesPending`], release the device via `release_device`
///    first (never settling while holding the device), compare its typed
///    pending set against the previous attempt's: if unchanged and the last
///    settle reported [`SettleProgress::Unchanged`], propagate the pending
///    error immediately; otherwise call `settle` and return to step 1.
///    If preview reports any other error, release the device and propagate it.
/// 3. Run the operation with the preview, held device, and caller state `S`.
///    If it reports [`LoadError::PricesPending`], release the device via
///    `release_device` first (never settling while holding the device),
///    compare its typed pending set against the previous load attempt's: if
///    unchanged and the last load settle reported [`SettleProgress::Unchanged`],
///    propagate the pending error immediately; otherwise call `settle` and
///    return to step 1 with the returned state `S`.
pub async fn run_priced<P, D, S, T, H, C, PF, SF, AF, RF>(
    mut preview: impl FnMut() -> PF,
    mut settle: impl FnMut() -> SF,
    mut acquire_device: impl FnMut() -> AF,
    mut release_device: impl FnMut(D),
    mut state: S,
    mut run: impl FnMut(&P, &D, S) -> RF,
) -> Result<(T, P, D), PricedError<H, C>>
where
    PF: Future<Output = Result<P, PreviewError>>,
    SF: Future<Output = Result<SettleProgress, H>>,
    AF: Future<Output = Result<D, H>>,
    RF: Future<Output = Result<T, PricedFailure<H, C, S>>>,
{
    let mut previous_preview_pending: Option<crate::error::PendingPrices> = None;
    let mut last_preview_settle = SettleProgress::Progressed;
    let mut previous_load_pending: Option<crate::error::PendingPrices> = None;
    let mut last_load_settle = SettleProgress::Progressed;
    loop {
        let mut preview_settled = false;
        let (previewed, device) = loop {
            let device = acquire_device().await.map_err(PricedError::Host)?;
            match preview().await {
                Ok(value) => {
                    previous_preview_pending = None;
                    last_preview_settle = SettleProgress::Progressed;
                    break (value, device);
                }
                Err(PreviewError::PricesPending { reason, pending }) => {
                    release_device(device);
                    if previous_preview_pending.as_ref() == Some(&pending)
                        && last_preview_settle == SettleProgress::Unchanged
                    {
                        return Err(PricedError::Preview(PreviewError::PricesPending {
                            reason,
                            pending,
                        }));
                    }
                    tracing::info!(%reason, "the load waits for the machine's standing figures");
                    previous_preview_pending = Some(pending);
                    last_preview_settle = settle().await.map_err(PricedError::Host)?;
                    preview_settled = true;
                }
                Err(error) => {
                    release_device(device);
                    return Err(PricedError::Preview(error));
                }
            }
        };
        if preview_settled {
            previous_load_pending = None;
            last_load_settle = SettleProgress::Progressed;
        }
        match run(&previewed, &device, state).await {
            Ok(value) => return Ok((value, previewed, device)),
            Err(PricedFailure::Load(error @ LoadError::PricesPending { .. }, context, returned)) => {
                release_device(device);
                let LoadError::PricesPending { ref reason, ref pending } = error else {
                    unreachable!();
                };
                if previous_load_pending.as_ref() == Some(pending)
                    && last_load_settle == SettleProgress::Unchanged
                {
                    return Err(PricedError::Load(error, context));
                }
                tracing::info!(%reason, "the load waits for the machine's standing figures");
                previous_load_pending = Some(pending.clone());
                last_load_settle = settle().await.map_err(PricedError::Host)?;
                state = returned;
            }
            Err(PricedFailure::Load(error, context, _)) => {
                return Err(PricedError::Load(error, context));
            }
            Err(PricedFailure::Host(error)) => return Err(PricedError::Host(error)),
        }
    }
}

/// Load `manifest`'s model, having its kernels searched first when records
/// are missing.
///
/// `load` makes one attempt to load, in the mode it is given; when it
/// returns [`LoadAttempt::Unprepared`], nothing of that attempt may remain
/// (a worker process has ended; an in-process attempt has dropped all it
/// opened). `start_prepare` starts a worker process for the model's
/// Prepare, whose progress reaches `prepare_progress`.
///
/// Besides `load`'s own failures and [`LoadError::PricesPending`] (which a
/// caller handles through [`run_priced`]), the only failure is a Prepare
/// process that cannot be shown to have ended: a load beside it would share
/// the device with a search. A Prepare that reported its outcome is waited
/// for and never killed ([`WorkerProcess::retire`]).
pub fn load_prepared<L, T, R>(
    manifest: &ExecutionManifest,
    mut load: impl FnMut(UnpreparedUnits) -> Result<LoadAttempt<L>, LoadError>,
    start_prepare: impl FnOnce() -> Result<WorkerProcess<T, R>, LoadError>,
    prepare_progress: impl FnMut(LoadProgress),
) -> Result<(L, Preparation), LoadError>
where
    T: HostTransport,
    R: FnOnce(WorkerReport) -> Result<WorkerEnd, String>,
{
    // Without a kernel cache a Prepare's records reach no load.
    if manifest.kernel_cache.is_none() {
        return Ok((serve_defaults(&mut load)?, Preparation::Unshared));
    }
    if pinned_tuning::tunes_nothing() {
        return Ok((serve_defaults(&mut load)?, Preparation::Unneeded));
    }
    if let LoadAttempt::Loaded(loaded) = load(UnpreparedUnits::Report)? {
        return Ok((*loaded, Preparation::Unneeded));
    }
    let preparation = prepare(manifest, start_prepare, prepare_progress)?;
    Ok((serve_defaults(&mut load)?, preparation))
}

/// Run `manifest`'s Prepare to its end in the worker process `start`
/// starts, reporting its progress, and return once that process no longer
/// exists. [`load_prepared`] does this for a load that found records
/// missing; a host calls it directly only to prepare a model no load is
/// waiting for (after an installation).
///
/// [`LoadError::PricesPending`] and [`LoadError::DeviceLost`] are returned as
/// `Err` (never absorbed as [`Preparation::Incomplete`]), as is a Prepare
/// process that cannot be shown to have ended; callers settle pending prices
/// through [`run_priced`], and a lost device (e.g. Windows TDR) must not be
/// masked by immediately starting a default load into a mid-reset GPU driver.
pub fn prepare<T, R>(
    manifest: &ExecutionManifest,
    start: impl FnOnce() -> Result<WorkerProcess<T, R>, LoadError>,
    mut progress: impl FnMut(LoadProgress),
) -> Result<Preparation, LoadError>
where
    T: HostTransport,
    R: FnOnce(WorkerReport) -> Result<WorkerEnd, String>,
{
    if manifest.kernel_cache.is_none() {
        return Ok(Preparation::Unshared);
    }
    let WorkerProcess { transport, retire } = match start() {
        Ok(process) => process,
        Err(error @ (LoadError::PricesPending { .. } | LoadError::DeviceLost { .. })) => {
            return Err(error);
        }
        Err(error) => return Ok(Preparation::Incomplete(error)),
    };
    // The host's end of the transport is closed by now: the worker waits on
    // nothing of the host's to exit.
    let prepared = prepare_worker(transport, manifest.clone(), &mut progress);
    let report = match &prepared {
        Ok(_) => WorkerReport::Reported,
        Err(lost) if lost.ended => WorkerReport::Ended,
        Err(_) => WorkerReport::Unreported,
    };
    let end = retire(report).map_err(|reason| LoadError::WorkerLost {
        reason: format!("the Prepare worker could not be shown to have ended: {reason}"),
    })?;
    // A worker lost says how its process ended: a crash or a kill leaves
    // no other trace.
    match prepared {
        Ok(Ok(())) => Ok(Preparation::Prepared),
        Ok(Err(error @ (LoadError::PricesPending { .. } | LoadError::DeviceLost { .. }))) => {
            Err(error)
        }
        Ok(Err(error)) => Ok(Preparation::Incomplete(error)),
        Err(lost) => Ok(Preparation::Incomplete(LoadError::WorkerLost {
            reason: format!("{}; {end}", lost.reason),
        })),
    }
}

/// The total load: every unit without a record at its canonical default.
fn serve_defaults<L>(
    load: &mut impl FnMut(UnpreparedUnits) -> Result<LoadAttempt<L>, LoadError>,
) -> Result<L, LoadError> {
    match load(UnpreparedUnits::ServeDefaults)? {
        LoadAttempt::Loaded(loaded) => Ok(*loaded),
        LoadAttempt::Unprepared => Err(LoadError::Internal {
            reason: "a load serving canonical defaults stopped unprepared".into(),
        }),
    }
}

/// The host end of a child worker process's dedicated IPC transport.
pub type ChildTransport = FramedTransport<BufReader<File>, File, WorkerMessage, HostMessage>;

/// Start `command` as a worker process speaking the worker protocol over its
/// stdin and a dedicated inherited IPC write pipe, with its stdout redirected
/// to this process's standard error: a host executable's own worker entry,
/// which runs [`super::serve_worker`] over
/// [`super::transport::worker_process_transport`].
pub fn start_worker_process(
    command: &mut Command,
) -> Result<
    WorkerProcess<ChildTransport, impl FnOnce(WorkerReport) -> Result<WorkerEnd, String>>,
    LoadError,
> {
    spawn_worker(clone_command(command), WorkerDiagnostics::Inherited).map(|(process, _)| process)
}

/// [`start_worker_process`], its diagnostics (both stderr and redirected
/// stdout) on a pipe this process reads rather than on this process's standard
/// error: for a host that observes what the worker reports as it runs. The
/// host keeps the pipe drained, or the worker stops once its buffer fills.
pub fn observe_worker_process(
    command: Command,
) -> Result<
    (
        WorkerProcess<ChildTransport, impl FnOnce(WorkerReport) -> Result<WorkerEnd, String>>,
        File,
    ),
    LoadError,
> {
    let (process, stderr) = spawn_worker(command, WorkerDiagnostics::Piped)?;
    let stderr = stderr.ok_or_else(|| LoadError::WorkerLost {
        reason: "the worker process has no diagnostic stream".into(),
    })?;
    Ok((process, stderr))
}

/// `command` started with a dedicated IPC write pipe and its diagnostics wired
/// according to `diagnostics`.
fn spawn_worker(
    command: Command,
    diagnostics: WorkerDiagnostics,
) -> Result<
    (
        WorkerProcess<ChildTransport, impl FnOnce(WorkerReport) -> Result<WorkerEnd, String>>,
        Option<File>,
    ),
    LoadError,
> {
    let lost = |reason: String| LoadError::WorkerLost { reason };
    let program = format!("{command:?}");
    let SpawnedWorkerChild {
        process,
        stdin,
        ipc_read,
        stderr,
    } = spawn_worker_child(command, diagnostics)
        .map_err(|error| lost(format!("starting {program}: {error}")))?;
    Ok((
        WorkerProcess {
            transport: FramedTransport::new(BufReader::new(ipc_read), stdin),
            retire: move |report| retire(process, report),
        },
        stderr,
    ))
}

/// Return once `child` is gone, with how it ended. A worker that reported
/// its outcome, or whose stream ended, is waited for, however long its exit
/// takes: after its report it only drops what it held and exits, with
/// nothing of the host's to wait on, and its stream ends only as its
/// process does; nothing here bounds that wait, so a worker that reported
/// and then never exits holds its host here. A worker that reported nothing
/// is ended if it still runs.
fn retire(child: WorkerChildProcess, report: WorkerReport) -> Result<WorkerEnd, String> {
    ended(child, report).map_err(|error| error.to_string())
}

/// How `child` ended, once it is gone ([`retire`]).
#[cfg(unix)]
fn ended(mut child: WorkerChildProcess, report: WorkerReport) -> std::io::Result<WorkerEnd> {
    if report == WorkerReport::Unreported {
        if let Some(status) = child.try_wait()? {
            return Ok(WorkerEnd::Exited(status));
        }
        // A process that ended between the two calls is gone either way.
        let _ = child.kill();
        child.wait()?;
        return Ok(WorkerEnd::Stopped);
    }
    child.wait().map(WorkerEnd::Exited)
}

/// How `child` ended, once it is gone ([`retire`]).
#[cfg(windows)]
fn ended(child: WorkerChildProcess, report: WorkerReport) -> std::io::Result<WorkerEnd> {
    if report == WorkerReport::Unreported {
        if let Some(status) = child.try_retirement()? {
            return Ok(WorkerEnd::Exited(status));
        }
        child.retire()?;
        return Ok(WorkerEnd::Stopped);
    }
    child.wait().map(WorkerEnd::Exited)
}
