//! Model residency: the singleton residency actor that owns instance identity, lifecycle,
//! leases, FIFO replacement, idle release, stop and retirement proof (integration spec §10).
//!
//! The actor is independent of what is resident. A [`ModelResidencyDriver`] loads, supervises
//! and releases workers and names the resident payload a lease hands out.

pub mod controller;
mod optimization;
pub mod supervisor;
pub mod worker;

use std::sync::Arc;

use perchcore_serving::source::ModelLoadDetails;

use perchcore_service_contracts::InventoryError;
use perchcore_service_contracts::models::{
    MemoryShortage, MemoryShortageDomain, ModelId, ModelInstance, ModelInstanceAllocation, ModelInstanceFailure,
    ModelInstanceId, ModelInstanceLifecycle, ModelInstancesInvalidation, ModelInstancesSnapshot,
    ModelLoadDevice, ModelLoadPlan,
    LoadedPackages, ModelLoadStage, ModelPackageId, ModelReleaseReason, ModelServingConfiguration,
    ModelStoppingAllocation,
};

/// The failure code of a load that fits the machine but could not be given its memory.
pub const MEMORY_SHORTAGE_FAILURE_CODE: &str = "memory_shortage";

/// The failure code of a load or serving worker terminated by GPU device loss.
pub const DEVICE_LOST_FAILURE_CODE: &str = "device_lost";

/// Consecutive `device_lost` failures without a healthy recovery before
/// automatic inference-triggered loads trip the circuit breaker.
///
/// One transient `device_lost` allows a single recovery attempt so a transient
/// GPU reset can self-heal; a second consecutive `device_lost` confirms the
/// fault persists and halts automatic reloads until an explicit model load
/// (`ResidencyAcquisition::Warm`) or service/hardware reset.
const DEVICE_LOST_TRIP_THRESHOLD: u32 = 2;

/// Minimum time a `Ready` instance must remain alive without failing before
/// its stability clears a prior `device_lost` streak.
const DEVICE_LOST_HEALTHY_WINDOW: std::time::Duration = std::time::Duration::from_secs(30);

/// Single-owner circuit breaker for consecutive GPU `device_lost` failures in
/// [`ModelResidency`].
#[derive(Default)]
struct DeviceLostBreaker {
    consecutive: u32,
    last_message: Option<String>,
}

impl DeviceLostBreaker {
    fn is_tripped(&self) -> bool {
        self.consecutive >= DEVICE_LOST_TRIP_THRESHOLD
    }

    fn reset(&mut self) {
        self.consecutive = 0;
        self.last_message = None;
    }

    fn tripped_message(&self) -> String {
        let base = format!(
            "automatic model recovery paused after {} consecutive GPU device loss failures; reload the model explicitly or restart the service once the GPU has recovered",
            self.consecutive,
        );
        match &self.last_message {
            Some(detail) if !detail.is_empty() => format!("{base} (last failure: {detail})"),
            _ => base,
        }
    }

    fn tripped_inventory_error(&self) -> InventoryError {
        InventoryError::ModelOperation {
            code: DEVICE_LOST_FAILURE_CODE.to_owned(),
            message: self.tripped_message(),
            retryable: false,
        }
    }

    /// Record a `device_lost` failure (during load or while serving). Returns
    /// the failure unchanged below threshold (`retryable: true` for a single
    /// transient loss), or non-retryable with breaker-tripped guidance once
    /// [`DEVICE_LOST_TRIP_THRESHOLD`] consecutive failures occur.
    fn record(&mut self, failure: ModelOperationFailure) -> ModelOperationFailure {
        debug_assert_eq!(failure.code(), DEVICE_LOST_FAILURE_CODE);
        self.consecutive = self.consecutive.saturating_add(1);
        self.last_message = Some(failure.message());
        if self.is_tripped() {
            ModelOperationFailure::new(
                DEVICE_LOST_FAILURE_CODE,
                self.tripped_message(),
                false,
            )
        } else {
            failure
        }
    }
}

/// Observes model loading: its stage and completed fraction in `[0, 1]`.
pub type LoadingObserver = Arc<dyn Fn(ModelLoadStage, f32, Option<ModelLoadDetails>) + Send + Sync>;

pub enum ResidencyAcquisition {
    Inference { progress: Option<LoadingObserver> },
    Warm,
}

pub enum ResidencyGrant<R> {
    Lease(ResidencyLease<R>),
    Ready(ModelInstance),
}

/// One hold on a ready instance. While any lease is held the instance is neither idle-released
/// nor drained; dropping the lease releases the hold.
pub struct ResidencyLease<R> {
    instance_id: ModelInstanceId,
    resident: R,
    release: LeaseRelease,
}

struct LeaseRelease {
    notifier: ResidencyNotifier,
    instance_id: ModelInstanceId,
    token: u64,
}

impl Drop for LeaseRelease {
    fn drop(&mut self) {
        self.notifier.send(ResidencyNotification::LeaseReleased {
            instance_id: self.instance_id.clone(),
            token: self.token,
        });
    }
}

impl<R> ResidencyLease<R> {
    pub fn instance_id(&self) -> &ModelInstanceId {
        &self.instance_id
    }

    pub fn resident(&self) -> &R {
        &self.resident
    }

    /// The resident payload and the guard whose drop releases the lease.
    pub fn into_parts(self) -> (R, impl Send + Sync + 'static) {
        (self.resident, self.release)
    }
}

struct AcquisitionWaiter<R> {
    target: ResolvedResidencyTarget,
    purpose: ResidencyAcquisition,
    reply: tokio::sync::oneshot::Sender<Result<ResidencyGrant<R>, InventoryError>>,
}

impl<R> AcquisitionWaiter<R> {
    fn is_warm(&self) -> bool {
        matches!(self.purpose, ResidencyAcquisition::Warm)
    }

    fn is_inference(&self) -> bool {
        matches!(self.purpose, ResidencyAcquisition::Inference { .. })
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct ResolvedResidencyTarget {
    pub model_id: ModelId,
    pub configuration: ModelServingConfiguration,
    /// The serving configuration fingerprint: exact bundle identity and serving profile.
    pub configuration_key: String,
    /// When the model's drafter is selected automatically (`DrafterChoice::Auto`), the
    /// fingerprint of its target package and serving profile alone (excluding the auto-selected
    /// drafter). Two targets with the same `model_id` and matching `stable_auto_key` are
    /// compatible so background `Auto` drafter admission flips never tear down an in-flight
    /// or ready instance; explicit user drafter choices (`None` / `Reference`), target package
    /// changes, and context profile changes leave this `None` or change it and still trigger
    /// immediate replacement.
    pub stable_auto_key: Option<String>,
}

impl ResolvedResidencyTarget {
    /// Whether `self` and `other` represent compatible serving targets for the same instance.
    pub fn matches(&self, other: &Self) -> bool {
        target_matches(
            &self.model_id,
            &self.configuration_key,
            self.stable_auto_key.as_deref(),
            other,
        )
    }
}

fn target_matches(
    model_id: &ModelId,
    configuration_key: &str,
    stable_auto_key: Option<&str>,
    other: &ResolvedResidencyTarget,
) -> bool {
    if *model_id != other.model_id {
        return false;
    }
    if configuration_key == other.configuration_key {
        return true;
    }
    stable_auto_key.is_some() && stable_auto_key == other.stable_auto_key.as_deref()
}

/// The process that holds a resident model.
pub trait ResidencyWorker: Send + Sync {
    fn pid(&self) -> Option<u32>;
    fn try_wait(&self) -> std::io::Result<Option<std::process::ExitStatus>>;
    /// End the worker now, attached requests failing: the kill is sent, never waited for (a
    /// driver can delay the kernel's reap without bound), and its retirement is shown by
    /// [`Self::try_wait`]. An error is a kill that could not be sent.
    fn terminate(&self, code: &str, reason: &str) -> std::io::Result<()>;
    /// [`Self::terminate`] where what follows shows the worker's retirement or reports it
    /// unproven (its owner polls [`Self::try_wait`]): a kill that could not be sent is logged.
    fn end(&self, code: &str, reason: &str) {
        if let Err(error) = self.terminate(code, reason) {
            tracing::error!(%error, code, "the inference worker's kill could not be sent");
        }
    }
    /// Ask the worker to unload and exit; attached requests end with the unload.
    fn shutdown(&self);
    /// Whether the worker has answered its shutdown: it serves nothing more, every request it
    /// held answered, and what is left of it is its release.
    fn answered_shutdown(&self) -> bool;
    /// Whether the worker's IPC connection has already closed without answering `Unloaded`
    /// (e.g. crash, `SIGKILL`/`SIGABRT`, or broken pipe). When true, sending `shutdown()` and
    /// waiting for an `Unloaded` answer cannot succeed; release terminates immediately if the
    /// process has not yet exited.
    fn connection_closed(&self) -> bool {
        false
    }
    /// The loss of the worker, `error`, as the service reports it, whether the worker was loading
    /// or serving: with its exit status and the tail of its standard error, where a panic or a
    /// fault reported itself. Blocking: the status is observed for up to a second, as the
    /// protocol stream closes just before the process is reaped.
    fn loss(&self, error: &dyn std::fmt::Display) -> String;
    /// Non-blocking [`Self::loss`]: inspects any already-available exit status (`try_wait`) and
    /// buffered stderr diagnostics immediately without sleeping on `EXIT_OBSERVATION`, so
    /// supervising a dead resident transitions residency out of `Ready` immediately.
    fn loss_now(&self, error: &dyn std::fmt::Display) -> String {
        self.loss(error)
    }
}

fn verify_worker_retirement(worker: &dyn ResidencyWorker) -> Result<(), ModelOperationFailure> {
    match worker.try_wait() {
        Ok(Some(_)) => Ok(()),
        Ok(None) => Err(ModelOperationFailure::new(
            "worker_retirement_failed",
            "inference worker retirement remains unproven",
            true,
        )),
        Err(error) => Err(ModelOperationFailure::new(
            "worker_retirement_failed",
            format!("cannot verify inference worker retirement: {error}"),
            true,
        )),
    }
}

pub struct PreparedResidency<R> {
    pub package_ids: Vec<ModelPackageId>,
    pub allocation: ModelInstanceAllocation,
    /// The primary device the worker opened.
    pub device: ModelLoadDevice,
    /// All active devices the worker opened, in rank order.
    pub devices: Vec<ModelLoadDevice>,
    /// Multi-GPU placement summary when applicable.
    pub mesh: Option<perchcore_service_contracts::models::ModelMeshPlacement>,
    pub worker: Arc<dyn ResidencyWorker>,
    pub resident: R,
}

struct LoadingResidency<R> {
    details: Option<ModelLoadDetails>,
    instance: ModelInstance,
    configuration: ModelServingConfiguration,
    configuration_key: String,
    stable_auto_key: Option<String>,
    operation: tokio::task::JoinHandle<()>,
    gate: LoadGate,
    worker: Option<Arc<dyn ResidencyWorker>>,
    warm: bool,
    waiters: Vec<AcquisitionWaiter<R>>,
}

impl<R> LoadingResidency<R> {
    fn matches(&self, target: &ResolvedResidencyTarget) -> bool {
        target_matches(
            &self.instance.model_id,
            &self.configuration_key,
            self.stable_auto_key.as_deref(),
            target,
        )
    }
}

struct ReadyResidency<R> {
    instance: ModelInstance,
    configuration_key: String,
    stable_auto_key: Option<String>,
    resources: ResidentResources<R>,
    idle_deadline: Option<tokio::time::Instant>,
    ready_since: tokio::time::Instant,
}

impl<R> ReadyResidency<R> {
    fn matches(&self, target: &ResolvedResidencyTarget) -> bool {
        target_matches(
            &self.instance.model_id,
            &self.configuration_key,
            self.stable_auto_key.as_deref(),
            target,
        )
    }
}

impl<R> ReadyResidency<R> {
    fn stopping(&self, reason: ModelReleaseReason) -> ModelInstance {
        ModelInstance {
            id: self.instance.id.clone(),
            model_id: self.instance.model_id.clone(),
            lifecycle: ModelInstanceLifecycle::Stopping {
                reason,
                allocation: ModelStoppingAllocation::Resident {
                    allocation: match &self.instance.lifecycle {
                        ModelInstanceLifecycle::Ready { allocation, .. } => allocation.clone(),
                        _ => unreachable!("Ready residency must project Ready lifecycle"),
                    },
                },
            },
        }
    }
}

struct ResidentResources<R> {
    package_ids: Vec<ModelPackageId>,
    worker: Arc<dyn ResidencyWorker>,
    resident: R,
    leases: std::collections::BTreeSet<u64>,
}

#[derive(Clone)]
pub struct ReleaseControl {
    interrupt: tokio::sync::watch::Sender<bool>,
    worker: Arc<dyn ResidencyWorker>,
}

impl ReleaseControl {
    pub fn new(
        interrupt: tokio::sync::watch::Sender<bool>,
        worker: Arc<dyn ResidencyWorker>,
    ) -> Self {
        Self { interrupt, worker }
    }

    fn interrupt(&self) {
        self.interrupt.send_replace(true);
    }
}

enum ReleaseOperation<R> {
    StoppingLoad {
        operation: perchcore_service_utils::owner::Owner,
        worker: Option<Arc<dyn ResidencyWorker>>,
    },
    Draining {
        resources: ResidentResources<R>,
    },
    Stopping {
        control: ReleaseControl,
    },
    RetirementFailed {
        worker: Arc<dyn ResidencyWorker>,
        failure: ModelOperationFailure,
    },
}

struct ReleasingResidency<R> {
    instance: ModelInstance,
    reason: ModelReleaseReason,
    terminal_failure: Option<ModelOperationFailure>,
    operation: ReleaseOperation<R>,
    stop_replies: Vec<tokio::sync::oneshot::Sender<Result<(), InventoryError>>>,
}

enum ResidencyState<R> {
    Vacant,
    Loading(LoadingResidency<R>),
    Ready(ReadyResidency<R>),
    Releasing(ReleasingResidency<R>),
}

/// Actor inputs that carry no resident payload: every lease, permit and driver task sends
/// these, whatever is resident. They share the command channel so their order with load
/// completion is preserved.
pub enum ResidencyNotification {
    LoadWorkerStarted {
        instance_id: ModelInstanceId,
        worker: Arc<dyn ResidencyWorker>,
    },
    LoadProgress {
        instance_id: ModelInstanceId,
        stage: ModelLoadStage,
        fraction: f32,
        details: Option<ModelLoadDetails>,
        planned_allocation: Option<ModelLoadPlan>,
    },
    LoadingStopCompleted {
        instance_id: ModelInstanceId,
    },
    LeaseReleased {
        instance_id: ModelInstanceId,
        token: u64,
    },
    ReleaseFinished {
        instance_id: ModelInstanceId,
        result: Result<(), ModelOperationFailure>,
    },
    WorkerFailed {
        instance_id: ModelInstanceId,
        failure: ModelOperationFailure,
    },
    ReleaseRequested {
        instance_id: ModelInstanceId,
        reason: ModelReleaseReason,
    },
    /// The loading instance refreshed its automatic-drafter configuration after standing
    /// measurements settled, before spawning its load worker.
    LoadConfigurationUpdated {
        instance_id: ModelInstanceId,
        configuration: Box<ModelServingConfiguration>,
        configuration_key: String,
        stable_auto_key: Option<String>,
    },
    /// The resident instance's latest memory standing.
    AllocationObserved {
        instance_id: ModelInstanceId,
        allocation: ModelInstanceAllocation,
    },
}

enum ResidencyCommand<R> {
    Acquire(AcquisitionWaiter<R>),
    AcquisitionCancelled,
    Lease {
        instance_id: ModelInstanceId,
        reply: tokio::sync::oneshot::Sender<Result<ResidencyLease<R>, InventoryError>>,
    },
    Stop {
        instance_id: ModelInstanceId,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    },
    ReleaseIdleModel {
        model_id: ModelId,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    },
    RefreshIdleTimeout {
        reply: tokio::sync::oneshot::Sender<()>,
    },
    Snapshot {
        reply: tokio::sync::oneshot::Sender<ModelInstancesSnapshot>,
    },
    ActiveModel {
        reply: tokio::sync::oneshot::Sender<Option<ModelId>>,
    },
    ReleasePackages {
        package_ids: Vec<ModelPackageId>,
        loaded: LoadedPackages,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    },
    LoadFinished {
        instance_id: ModelInstanceId,
        result: Result<PreparedResidency<R>, ModelOperationFailure>,
    },
    Notification(ResidencyNotification),
}

/// Sends payload-free notifications to the actor, whatever its resident type.
#[derive(Clone)]
pub struct ResidencyNotifier {
    send: Arc<dyn Fn(ResidencyNotification) + Send + Sync>,
}

impl ResidencyNotifier {
    pub fn send(&self, notification: ResidencyNotification) {
        (self.send)(notification);
    }
}

/// Sends the result of a load to the actor.
pub struct LoadCompletion<R> {
    commands: tokio::sync::mpsc::UnboundedSender<ResidencyCommand<R>>,
}

impl<R> Clone for LoadCompletion<R> {
    fn clone(&self) -> Self {
        Self {
            commands: self.commands.clone(),
        }
    }
}

impl<R> LoadCompletion<R> {
    pub fn finish(
        &self,
        instance_id: ModelInstanceId,
        result: Result<PreparedResidency<R>, ModelOperationFailure>,
    ) {
        let _ = self.commands.send(ResidencyCommand::LoadFinished {
            instance_id,
            result,
        });
    }
}

/// The actor's inbound channel and change broadcast.
pub struct ResidencyClient<R> {
    commands: tokio::sync::mpsc::UnboundedSender<ResidencyCommand<R>>,
    changes: tokio::sync::broadcast::Sender<ModelInstancesInvalidation>,
}

impl<R> Clone for ResidencyClient<R> {
    fn clone(&self) -> Self {
        Self {
            commands: self.commands.clone(),
            changes: self.changes.clone(),
        }
    }
}

/// The receiving end of a [`ResidencyClient`], consumed by the actor.
pub struct ResidencyInbox<R> {
    commands: tokio::sync::mpsc::UnboundedReceiver<ResidencyCommand<R>>,
}

fn owner_stopped() -> InventoryError {
    InventoryError::Internal("model residency owner stopped".to_owned())
}

/// Wake the actor after a waiting caller disappears, even when a lease keeps its
/// replacement from progressing. Close the reply before waking the owner.
struct PendingAcquisition<'a, R> {
    commands: &'a tokio::sync::mpsc::UnboundedSender<ResidencyCommand<R>>,
    response: tokio::sync::oneshot::Receiver<Result<ResidencyGrant<R>, InventoryError>>,
    pending: bool,
}

impl<R> Drop for PendingAcquisition<'_, R> {
    fn drop(&mut self) {
        if self.pending {
            self.response.close();
            let _ = self.commands.send(ResidencyCommand::AcquisitionCancelled);
        }
    }
}

impl<R: Send + 'static> ResidencyClient<R> {
    pub fn channel() -> (Self, ResidencyInbox<R>) {
        let (commands, command_receiver) = tokio::sync::mpsc::unbounded_channel();
        let (changes, _) = tokio::sync::broadcast::channel(16);
        (
            Self { commands, changes },
            ResidencyInbox {
                commands: command_receiver,
            },
        )
    }

    pub fn notifier(&self) -> ResidencyNotifier {
        let commands = self.commands.clone();
        ResidencyNotifier {
            send: Arc::new(move |notification| {
                let _ = commands.send(ResidencyCommand::Notification(notification));
            }),
        }
    }

    pub fn load_completion(&self) -> LoadCompletion<R> {
        LoadCompletion {
            commands: self.commands.clone(),
        }
    }

    pub async fn acquire(
        &self,
        target: ResolvedResidencyTarget,
        purpose: ResidencyAcquisition,
    ) -> Result<ResidencyGrant<R>, InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::Acquire(AcquisitionWaiter {
                target,
                purpose,
                reply,
            }))
            .map_err(|_| owner_stopped())?;
        let mut acquisition = PendingAcquisition { commands: &self.commands, response, pending: true };
        let result = (&mut acquisition.response).await;
        acquisition.pending = false;
        result.map_err(|_| owner_stopped())?
    }

    pub async fn lease(
        &self,
        instance_id: ModelInstanceId,
    ) -> Result<ResidencyLease<R>, InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::Lease { instance_id, reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())?
    }

    pub async fn stop(&self, instance_id: ModelInstanceId) -> Result<(), InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::Stop { instance_id, reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())?
    }

    /// Unload `model_id` immediately if it is currently resident and idle (no active leases and no
    /// queued waiters). If it is actively serving a request or not loaded, this is a no-op.
    pub async fn release_idle_model(&self, model_id: ModelId) -> Result<(), InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::ReleaseIdleModel { model_id, reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())?
    }

    /// Recompute the active idle-unload deadline from the driver's current timeout without
    /// unloading or restarting the resident model.
    pub async fn refresh_idle_timeout(&self) -> Result<(), InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::RefreshIdleTimeout { reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())
    }

    pub async fn snapshot(&self) -> Result<ModelInstancesSnapshot, InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::Snapshot { reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())
    }

    /// The currently active model ID for inference fallback: the `Ready` or `Loading` model, or
    /// the next queued replacement if one is pending.
    pub async fn active_model(&self) -> Result<Option<ModelId>, InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::ActiveModel { reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())
    }

    /// Let go of the model loading or serving one of `package_ids`, for their removal, which
    /// no load of them begins during (T4 of the removal state machine): it refuses the removal
    /// ([`InventoryError::Loaded`]), or, as `loaded` says, is stopped as its user stops it, and
    /// this answers once its release has ended.
    pub async fn release_packages(
        &self,
        package_ids: Vec<ModelPackageId>,
        loaded: LoadedPackages,
    ) -> Result<(), InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::ReleasePackages { package_ids, loaded, reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())?
    }

    pub fn subscribe(&self) -> tokio::sync::broadcast::Receiver<ModelInstancesInvalidation> {
        self.changes.subscribe()
    }
}

#[derive(Clone, Debug)]
pub enum ModelOperationFailure {
    Operation {
        code: String,
        message: String,
        retryable: bool,
    },
    MemoryShortage {
        store: seismic::StoreIdentity,
        shortage: MemoryShortage,
    },
    /// The weight bound is below the load's least weights: the caller's bound, which no wait
    /// clears, so never retryable. Reported to clients as an operation failure of its own code
    /// with both numbers in its message: the bound is the service's evaluation's
    /// (`serve --weight-cap`), which no client sets.
    WeightBound(perchcore_engine::error::WeightBoundBelowWeights),
}

pub(super) fn memory_shortage_domain(store: &seismic::StoreIdentity) -> MemoryShortageDomain {
    match store {
        seismic::StoreIdentity::HostRam => MemoryShortageDomain::SystemMemory,
        seismic::StoreIdentity::DeviceMemory(_) => MemoryShortageDomain::GpuMemory,
        seismic::StoreIdentity::Volume(_) => MemoryShortageDomain::Storage,
    }
}

/// Format a byte count in decimal MB/GB/TB/PB with 1 decimal digit (trimming
/// `.0`), matching `packages/client-common/src/utils/format-bytes.ts`'s
/// `formatMemorySize`.
fn format_memory_size(bytes: u64, round_up: bool) -> String {
    const UNITS: [&str; 4] = ["MB", "GB", "TB", "PB"];
    let mut amount = bytes as f64 / 1_000_000.0;
    let mut unit_index = 0usize;
    while amount >= 1000.0 && unit_index < UNITS.len() - 1 {
        amount /= 1000.0;
        unit_index += 1;
    }
    let scale = 10.0;
    let mut rounded = if round_up {
        (amount * scale).ceil() / scale
    } else {
        (amount * scale).round() / scale
    };
    if rounded >= 1000.0 && unit_index < UNITS.len() - 1 {
        amount = rounded / 1000.0;
        unit_index += 1;
        rounded = if round_up {
            (amount * scale).ceil() / scale
        } else {
            (amount * scale).round() / scale
        };
    }
    let fixed = format!("{rounded:.1}");
    let trimmed = fixed.strip_suffix(".0").unwrap_or(&fixed);
    format!("{trimmed} {}", UNITS[unit_index])
}

fn memory_shortage_message(store: &seismic::StoreIdentity, shortage: &MemoryShortage) -> String {
    match shortage {
        MemoryShortage::Blocked {
            required_bytes,
            available_bytes,
            domain,
        } => {
            let domain = domain.unwrap_or_else(|| memory_shortage_domain(store));
            let required = format_memory_size(*required_bytes, true);
            let available = format_memory_size(*available_bytes, false);
            match domain {
                MemoryShortageDomain::GpuMemory => format!(
                    "Not enough GPU memory (VRAM) right now. This model needs {required} of GPU memory (VRAM) and {available} is available. Close other apps or services using the GPU, or choose a smaller model."
                ),
                MemoryShortageDomain::SystemMemory => format!(
                    "Not enough system memory right now. This model needs {required} of system memory and {available} is available. Quit apps you aren't using, or choose a smaller model."
                ),
                MemoryShortageDomain::Storage => format!(
                    "Not enough storage right now. This model needs {required} of storage and {available} is available. Free up disk space, or choose a smaller model."
                ),
            }
        }
    }
}

impl ModelOperationFailure {
    pub fn new(code: impl Into<String>, message: impl Into<String>, retryable: bool) -> Self {
        Self::Operation {
            code: code.into(),
            message: message.into(),
            retryable,
        }
    }

    pub fn code(&self) -> &str {
        match self {
            Self::Operation { code, .. } => code,
            Self::MemoryShortage { .. } => MEMORY_SHORTAGE_FAILURE_CODE,
            Self::WeightBound(_) => perchcore_serving::error::WEIGHT_BOUND_BELOW_WEIGHTS,
        }
    }

    pub fn message(&self) -> String {
        match self {
            Self::Operation { message, .. } => message.clone(),
            Self::MemoryShortage { store, shortage } => memory_shortage_message(store, shortage),
            Self::WeightBound(bound) => bound.to_string(),
        }
    }

    pub fn retryable(&self) -> bool {
        match self {
            Self::Operation { retryable, .. } => *retryable,
            Self::MemoryShortage { .. } => true,
            Self::WeightBound(_) => false,
        }
    }

    fn into_instance_failure(self) -> ModelInstanceFailure {
        match self {
            Self::Operation {
                code,
                message,
                retryable,
            } => ModelInstanceFailure::Operation {
                code,
                message,
                retryable,
            },
            Self::MemoryShortage { store, shortage } => ModelInstanceFailure::MemoryShortage {
                code: MEMORY_SHORTAGE_FAILURE_CODE.to_owned(),
                message: memory_shortage_message(&store, &shortage),
                retryable: true,
                shortage,
            },
            Self::WeightBound(bound) => ModelInstanceFailure::Operation {
                code: perchcore_serving::error::WEIGHT_BOUND_BELOW_WEIGHTS.to_owned(),
                message: bound.to_string(),
                retryable: false,
            },
        }
    }
}

fn stopped_instance_preparation_error(reason: &ModelReleaseReason) -> InventoryError {
    if matches!(
        reason,
        ModelReleaseReason::UserStop | ModelReleaseReason::Replacement
    ) {
        return InventoryError::ModelOperation {
            code: "model_instance_stopped".to_owned(),
            message: "model instance was stopped".to_owned(),
            retryable: false,
        };
    }
    InventoryError::NotReady(format!(
        "model instance stopped during request preparation: {reason:?}"
    ))
}

impl From<InventoryError> for ModelOperationFailure {
    fn from(error: InventoryError) -> Self {
        match error {
            InventoryError::ModelOperation {
                code,
                message,
                retryable,
            } => Self::new(code, message, retryable),
            error => Self::new("model_transition_failed", error.to_string(), true),
        }
    }
}

/// A load's sequence of workers, which the driver's load runs: it starts each worker through
/// [`Self::start`] and holds the sequence until its last worker is done with. Its pair
/// ([`LoadGate`]) is the actor's.
pub struct LoadSequence {
    abandoned: Arc<std::sync::atomic::AtomicBool>,
    ended: tokio::sync::watch::Sender<bool>,
}

/// The actor's end of a load's sequence: abandoning it closes the sequence to new workers at
/// once, and its end is when the sequence, dropped by its load, is done with every worker.
pub struct LoadGate {
    abandoned: Arc<std::sync::atomic::AtomicBool>,
    ended: tokio::sync::watch::Receiver<bool>,
}

/// A load's sequence and the actor's gate on it.
fn load_sequence() -> (LoadSequence, LoadGate) {
    let abandoned = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (ended, receiver) = tokio::sync::watch::channel(false);
    (
        LoadSequence { abandoned: Arc::clone(&abandoned), ended },
        LoadGate { abandoned, ended: receiver },
    )
}

impl LoadSequence {
    /// Start a worker by `start` (its spawn and the announcement that hands it to the actor),
    /// unless the load is abandoned. A start begun before the abandonment announces its worker to
    /// the stopping load, which ends it; the stop completes only once the sequence is done
    /// ([`LoadGate::ended`]), so no worker is announced after.
    pub fn start<T>(&self, start: impl FnOnce() -> T) -> Option<T> {
        (!self.abandoned.load(std::sync::atomic::Ordering::Acquire)).then(start)
    }
}

impl Drop for LoadSequence {
    fn drop(&mut self) {
        self.ended.send_replace(true);
    }
}

impl LoadGate {
    /// Start no further worker of the load.
    fn abandon(&self) {
        self.abandoned.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Once the sequence is done with every worker it started.
    fn ended(&self) -> impl std::future::Future<Output = ()> + Send + 'static {
        let mut ended = self.ended.clone();
        async move {
            // A dropped sequence sent its end as it dropped.
            let _ = ended.wait_for(|ended| *ended).await;
        }
    }
}

/// Liveness verdict for a currently `Ready` resident engine observed on demand
/// (e.g. before granting a lease or serving a snapshot) before the supervisor's
/// asynchronous notification arrives.
pub enum ResidentHealth {
    /// The worker connection is still open and serving.
    Serving,
    /// The worker unloaded its model under memory pressure.
    MemoryPressure,
    /// The worker stopped serving unexpectedly (crash, exit, device lost, broken pipe).
    Failed(ModelOperationFailure),
}

/// Loads, supervises and releases workers for the actor.
pub trait ModelResidencyDriver: Clone + Send + Sync + 'static {
    /// What a lease on a ready instance hands out.
    type Resident: Clone + Send + Sync + 'static;
    fn client(&self) -> &ResidencyClient<Self::Resident>;
    fn next_instance_id(&self) -> ModelInstanceId;
    /// Start loading `target` as `instance_id`, its workers started through `sequence`, which
    /// the load holds until it is done with every worker.
    fn start_model_load(
        &self,
        instance_id: ModelInstanceId,
        target: ResolvedResidencyTarget,
        sequence: LoadSequence,
    ) -> Result<tokio::task::JoinHandle<()>, InventoryError>;
    fn start_worker_release(
        &self,
        instance_id: ModelInstanceId,
        worker: Arc<dyn ResidencyWorker>,
        interrupt_immediately: bool,
    ) -> ReleaseControl;
    fn supervise_worker(
        &self,
        instance_id: ModelInstanceId,
        worker: Arc<dyn ResidencyWorker>,
        resident: Self::Resident,
    );
    /// Non-blocking liveness check for a currently `Ready` resident engine.
    fn check_resident(
        &self,
        _resident: &Self::Resident,
        _worker: &dyn ResidencyWorker,
    ) -> ResidentHealth {
        ResidentHealth::Serving
    }
    fn idle_timeout(&self) -> Option<std::time::Duration>;
    /// Residency's demand for the device (an instance loading, ready or releasing, or a load
    /// queued) ended: the driver lets go of the device it held across the gaps between a release
    /// and the next load.
    fn demand_ended(&self);
    /// The ready instance holding `resident` is idle (no lease holds it), or none is.
    fn resident_idle(&self, resident: Option<(&ModelInstanceId, &Self::Resident)>);
    /// The idle ready instance was leased for a request, which ends its idleness.
    fn resident_leased(&self);
}

pub struct ModelResidency<D: ModelResidencyDriver> {
    controller: D,
    state: ResidencyState<D::Resident>,
    queue: std::collections::VecDeque<AcquisitionWaiter<D::Resident>>,
    /// Each model's most recent terminal occurrence, in publication order.
    terminals: Vec<ModelInstance>,
    revision: u64,
    next_lease_token: u64,
    /// The ready instance last published idle ([`ModelResidencyDriver::resident_idle`]).
    idle: Option<ModelInstanceId>,
    /// Whether residency has demand for the device, as it last stood: its end is the driver's
    /// to act on ([`ModelResidencyDriver::demand_ended`]).
    demanded: bool,
    /// Circuit breaker tracking consecutive `device_lost` failures across loads and serving.
    device_lost: DeviceLostBreaker,
}

impl<D: ModelResidencyDriver> ModelResidency<D> {
    pub fn new(controller: D) -> Self {
        Self::new_with_revision(controller, 0)
    }

    pub fn new_with_revision(controller: D, initial_revision: u64) -> Self {
        Self {
            controller,
            state: ResidencyState::Vacant,
            queue: std::collections::VecDeque::new(),
            terminals: Vec::new(),
            revision: initial_revision,
            next_lease_token: 1,
            idle: None,
            demanded: false,
            device_lost: DeviceLostBreaker::default(),
        }
    }

    /// Publish the ready instance's idleness once it changes: idle while no lease holds it.
    fn publish_idle(&mut self) {
        let idle = match &self.state {
            ResidencyState::Ready(ready) if ready.resources.leases.is_empty() => Some(ready),
            _ => None,
        };
        let instance = idle.map(|ready| ready.instance.id.clone());
        if instance != self.idle {
            self.controller.resident_idle(idle.map(|ready| (&ready.instance.id, &ready.resources.resident)));
            self.idle = instance;
        }
    }

    /// Serve the actor until its client and every load completion are gone.
    pub async fn run(mut self, mut inbox: ResidencyInbox<D::Resident>) {
        loop {
            let idle_deadline = match &self.state {
                ResidencyState::Ready(ready) => ready.idle_deadline,
                _ => None,
            };
            let idle = async move {
                match idle_deadline {
                    Some(deadline) => tokio::time::sleep_until(deadline).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                biased;
                command = inbox.commands.recv() => match command {
                    Some(command) => self.handle(command),
                    None => break,
                },
                () = idle => {}
            }
            self.idle_expired();
            self.publish_idle();
            self.publish_demand();
        }
        self.shutdown();
        self.publish_idle();
        self.publish_demand();
    }

    /// Tell the driver once residency's demand for the device ends: a load takes the device as
    /// demand begins, so its start is the load's, and only its end the driver's.
    fn publish_demand(&mut self) {
        let demanded = !matches!(self.state, ResidencyState::Vacant) || !self.queue.is_empty();
        if self.demanded && !demanded {
            self.controller.demand_ended();
        }
        self.demanded = demanded;
    }

    fn handle(&mut self, command: ResidencyCommand<D::Resident>) {
        match command {
            ResidencyCommand::Acquire(waiter) => self.acquire(waiter),
            ResidencyCommand::AcquisitionCancelled => {
                self.reconcile_loading();
                self.reconcile_waiters();
            }
            ResidencyCommand::Lease { instance_id, reply } => {
                let result = self.lease_exact(&instance_id);
                let _ = reply.send(result);
            }
            ResidencyCommand::Stop { instance_id, reply } => self.stop(instance_id, reply),
            ResidencyCommand::ReleaseIdleModel { model_id, reply } => {
                self.release_idle_model(model_id, reply);
            }
            ResidencyCommand::RefreshIdleTimeout { reply } => {
                self.refresh_idle_deadline();
                let _ = reply.send(());
            }
            ResidencyCommand::Snapshot { reply } => {
                self.reconcile_retirement_failure();
                self.evict_dead_ready();
                let _ = reply.send(self.snapshot());
            }
            ResidencyCommand::ActiveModel { reply } => {
                self.reconcile_retirement_failure();
                self.evict_dead_ready();
                let _ = reply.send(self.active_model());
            }
            ResidencyCommand::ReleasePackages { package_ids, loaded, reply } => {
                self.release_packages(&package_ids, loaded, reply);
            }
            ResidencyCommand::LoadFinished {
                instance_id,
                result,
            } => self.load_finished(instance_id, result),
            ResidencyCommand::Notification(notification) => self.notify(notification),
        }
    }

    fn notify(&mut self, notification: ResidencyNotification) {
        match notification {
            ResidencyNotification::LoadWorkerStarted {
                instance_id,
                worker,
            } => {
                if let ResidencyState::Loading(loading) = &mut self.state
                    && loading.instance.id == instance_id
                {
                    loading.worker = Some(worker);
                } else if let ResidencyState::Releasing(releasing) = &mut self.state
                    && releasing.instance.id == instance_id
                    && let ReleaseOperation::StoppingLoad {
                        worker: retained, ..
                    } = &mut releasing.operation
                {
                    // The start notification may already be queued when cancellation is admitted.
                    worker.end("model_instance_stopped", "model instance was stopped");
                    *retained = Some(worker);
                } else {
                    // Every worker a sequence starts is announced before its load's end or its
                    // stop's completion ([`LoadSequence::start`]); only a shutdown, which ends
                    // the load with no completion, leaves one announced after. Nothing owns it but
                    // here.
                    worker.end("service_shutdown", "the inference service stopped");
                }
            }
            ResidencyNotification::LoadProgress {
                instance_id,
                stage,
                fraction,
                details,
                planned_allocation,
            } => self.load_progress(instance_id, stage, fraction, details, planned_allocation),
            ResidencyNotification::LoadConfigurationUpdated {
                instance_id,
                configuration,
                configuration_key,
                stable_auto_key,
            } => {
                if let ResidencyState::Loading(loading) = &mut self.state
                    && loading.instance.id == instance_id
                {
                    loading.configuration = *configuration;
                    loading.configuration_key = configuration_key;
                    loading.stable_auto_key = stable_auto_key;
                }
            }
            ResidencyNotification::AllocationObserved {
                instance_id,
                allocation,
            } => self.allocation_observed(instance_id, allocation),
            ResidencyNotification::LoadingStopCompleted { instance_id } => {
                if let ResidencyState::Releasing(releasing) = &mut self.state
                    && releasing.instance.id == instance_id
                    && let ReleaseOperation::StoppingLoad { worker, .. } = &mut releasing.operation
                {
                    if let Some(worker) = worker.take() {
                        let control =
                            self.controller
                                .start_worker_release(instance_id, worker, true);
                        releasing.operation = ReleaseOperation::Stopping { control };
                    } else {
                        self.finish_stopped(instance_id);
                    }
                }
            }
            ResidencyNotification::LeaseReleased { instance_id, token } => {
                self.lease_released(instance_id, token);
            }
            ResidencyNotification::ReleaseFinished {
                instance_id,
                result,
            } => self.release_finished(instance_id, result),
            ResidencyNotification::WorkerFailed {
                instance_id,
                failure,
            } => self.worker_failed(instance_id, failure),
            ResidencyNotification::ReleaseRequested {
                instance_id,
                reason,
            } => self.release_requested(instance_id, reason),
        }
    }

    /// A newer standing replaces the published allocation of the exact ready instance.
    fn allocation_observed(
        &mut self,
        instance_id: ModelInstanceId,
        allocation: ModelInstanceAllocation,
    ) {
        let ResidencyState::Ready(ready) = &mut self.state else {
            return;
        };
        if ready.instance.id != instance_id {
            return;
        }
        let ModelInstanceLifecycle::Ready {
            allocation: published,
            ..
        } = &mut ready.instance.lifecycle
        else {
            unreachable!("Ready residency must project Ready lifecycle")
        };
        if *published == allocation {
            return;
        }
        *published = allocation;
        self.publish_current();
    }

    /// If a `Ready` resident engine's connection has already closed (before
    /// `MemorySupervisor`'s async `WorkerFailed` / `ReleaseRequested` arrives),
    /// transition out of `Ready` immediately so neither `acquire`, `lease_exact`,
    /// `reconcile_waiters`, nor `snapshot` ever hands out or reports a dead worker.
    fn evict_dead_ready(&mut self) -> bool {
        let (instance_id, health) = match &self.state {
            ResidencyState::Ready(ready) => (
                ready.instance.id.clone(),
                self.controller
                    .check_resident(&ready.resources.resident, ready.resources.worker.as_ref()),
            ),
            _ => return false,
        };
        match health {
            ResidentHealth::Serving => false,
            ResidentHealth::MemoryPressure => {
                self.begin_ready_release(ModelReleaseReason::MemoryPressure, Vec::new());
                true
            }
            ResidentHealth::Failed(failure) => {
                self.worker_failed(instance_id, failure);
                true
            }
        }
    }

    /// If a previous release left `RetirementFailed` because the OS had not yet
    /// shown the process gone, re-check non-blocking `try_wait()` and finish
    /// transitioning to `Vacant` as soon as retirement is proven.
    fn reconcile_retirement_failure(&mut self) {
        let retired_instance = match &self.state {
            ResidencyState::Releasing(ReleasingResidency {
                instance,
                operation: ReleaseOperation::RetirementFailed { worker, .. },
                ..
            }) if verify_worker_retirement(worker.as_ref()).is_ok() => Some(instance.id.clone()),
            _ => None,
        };
        if let Some(instance_id) = retired_instance {
            self.finish_stopped(instance_id);
        }
    }

    fn acquire(&mut self, waiter: AcquisitionWaiter<D::Resident>) {
        if waiter.reply.is_closed() {
            return;
        }
        self.reconcile_retirement_failure();
        if let Some(failure) = self.retirement_failure() {
            let _ = waiter.reply.send(Err(Self::inventory_failure(failure)));
            return;
        }
        self.evict_dead_ready();
        if waiter.is_warm() && self.device_lost.is_tripped() {
            tracing::info!(
                model.id = %waiter.target.model_id,
                "clearing device_lost circuit breaker on explicit model load"
            );
            self.device_lost.reset();
        } else if waiter.is_inference() && self.device_lost.is_tripped() {
            let _ = waiter
                .reply
                .send(Err(self.device_lost.tripped_inventory_error()));
            return;
        }
        let had_queue = !self.queue.is_empty();
        self.supersede_queued_warm(&waiter.target);
        match &mut self.state {
            ResidencyState::Loading(loading) if loading.matches(&waiter.target) => {
                loading.warm |= waiter.is_warm();
                Self::notify_progress(
                    &waiter,
                    &loading.instance.lifecycle,
                    loading.details.as_ref(),
                );
                loading.waiters.push(waiter);
            }
            ResidencyState::Ready(ready)
                if self.queue.is_empty() && ready.matches(&waiter.target) =>
            {
                self.grant_ready(waiter);
                if had_queue {
                    self.publish_current();
                }
            }
            ResidencyState::Vacant => self.start_loading(waiter),
            ResidencyState::Loading(loading) => {
                loading.waiters.retain(|candidate| !candidate.reply.is_closed());
                let has_live_inference = loading
                    .waiters
                    .iter()
                    .any(AcquisitionWaiter::is_inference);
                let preempt = waiter.is_warm() || !has_live_inference;
                self.enqueue_by_priority(waiter);
                if preempt {
                    self.cancel_loading(ModelReleaseReason::Replacement, Vec::new());
                }
            }
            ResidencyState::Releasing(_) => {
                self.enqueue_by_priority(waiter);
            }
            ResidencyState::Ready(_) => {
                self.enqueue_by_priority(waiter);
                self.reconcile_waiters();
                if !had_queue
                    && !self.queue.is_empty()
                    && matches!(self.state, ResidencyState::Ready(_))
                {
                    self.publish_current();
                }
            }
        }
    }

    /// Re-evaluate an in-progress load after a waiter disconnects: cancel it immediately if a
    /// queued replacement is waiting behind a load with no live inference callers, or if an
    /// inference-only load has no remaining callers. Warm loads with no competing demand keep
    /// going so a detached HTTP caller does not abort an explicit load.
    fn reconcile_loading(&mut self) {
        self.queue.retain(|waiter| !waiter.reply.is_closed());
        let cancel_reason = match &mut self.state {
            ResidencyState::Loading(loading) => {
                loading.waiters.retain(|waiter| !waiter.reply.is_closed());
                let has_live_inference = loading
                    .waiters
                    .iter()
                    .any(AcquisitionWaiter::is_inference);
                if !has_live_inference && !self.queue.is_empty() {
                    Some(ModelReleaseReason::Replacement)
                } else if loading.waiters.is_empty() && !loading.warm {
                    Some(ModelReleaseReason::UserStop)
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(reason) = cancel_reason {
            self.cancel_loading(reason, Vec::new());
        }
    }

    /// A newer acquisition supersedes queued warm loads for a different target so rapid switching
    /// skips obsolete intermediate models rather than loading and immediately unloading them.
    fn supersede_queued_warm(&mut self, incoming: &ResolvedResidencyTarget) {
        let mut retained = std::collections::VecDeque::with_capacity(self.queue.len());
        while let Some(waiter) = self.queue.pop_front() {
            if waiter.is_warm() && !waiter.target.matches(incoming) {
                let _ = waiter.reply.send(Err(stopped_instance_preparation_error(
                    &ModelReleaseReason::Replacement,
                )));
            } else {
                retained.push_back(waiter);
            }
        }
        self.queue = retained;
    }

    /// A replacement waits on its caller's demand until the final lease returns.
    /// Recheck the reply channels at that boundary even if its command beats the
    /// cancellation wakeup. Requests for the resident at the head of the queue
    /// can proceed on it once the earlier conflicting waiter is gone.
    fn reconcile_waiters(&mut self) {
        let had_waiters = !self.queue.is_empty();
        self.queue.retain(|waiter| !waiter.reply.is_closed());
        if self.evict_dead_ready() {
            return;
        }
        while let ResidencyState::Ready(ready) = &self.state {
            let Some(next) = self.queue.front() else {
                if had_waiters {
                    self.publish_current();
                }
                break;
            };
            if !ready.matches(&next.target) {
                if ready.resources.leases.is_empty() {
                    self.begin_ready_release(ModelReleaseReason::Replacement, Vec::new());
                }
                break;
            }
            let waiter = self.queue.pop_front().expect("the ready instance has a queued waiter");
            self.grant_ready(waiter);
        }
    }

    /// Waiting for residency is a model wait, before the engine has a request to schedule.
    /// Explicit warm loads take precedence over queued inference requests; concurrent inference
    /// requests wait in FIFO order.
    fn enqueue_by_priority(&mut self, waiter: AcquisitionWaiter<D::Resident>) {
        Self::notify_progress(
            &waiter,
            &ModelInstanceLifecycle::Loading {
                stage: ModelLoadStage::Queued,
                fraction: 0.0,
                planned_allocation: None,
            },
            None,
        );
        if waiter.is_warm() {
            self.queue.push_front(waiter);
        } else {
            self.queue.push_back(waiter);
        }
    }

    fn release_packages(
        &mut self,
        package_ids: &[ModelPackageId],
        loaded: LoadedPackages,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    ) {
        self.reconcile_retirement_failure();
        if let Some(failure) = self.retirement_failure() {
            let _ = reply.send(Err(Self::inventory_failure(failure)));
            return;
        }
        let reading = |read: &[ModelPackageId]| package_ids.iter().find(|package_id| read.contains(package_id)).cloned();
        // The instance loading or serving one of the packages, and the first it reads.
        let reader = match &self.state {
            ResidencyState::Loading(loading) => reading(&loading.configuration.bundle.package_ids())
                .map(|package_id| (loading.instance.id.clone(), package_id)),
            ResidencyState::Ready(ready) => {
                reading(&ready.resources.package_ids).map(|package_id| (ready.instance.id.clone(), package_id))
            }
            // A release under way ends by itself; the removal waits for what it held.
            ResidencyState::Vacant | ResidencyState::Releasing(_) => None,
        };
        match (reader, loaded) {
            (None, _) => {
                let _ = reply.send(Ok(()));
            }
            (Some((_, package_id)), LoadedPackages::Keep) => {
                let _ = reply.send(Err(InventoryError::Loaded(package_id.0)));
            }
            (Some((instance_id, _)), LoadedPackages::Stop) => self.stop(instance_id, reply),
        }
    }

    fn start_loading(&mut self, first: AcquisitionWaiter<D::Resident>) {
        let instance_id = self.controller.next_instance_id();
        let (sequence, gate) = load_sequence();
        let operation = match self
            .controller
            .start_model_load(instance_id.clone(), first.target.clone(), sequence)
        {
            Ok(operation) => operation,
            Err(error) => {
                let _ = first.reply.send(Err(error));
                self.start_next_queued();
                return;
            }
        };
        let instance = ModelInstance {
            id: instance_id.clone(),
            model_id: first.target.model_id.clone(),
            lifecycle: ModelInstanceLifecycle::Loading {
                stage: ModelLoadStage::Preparing,
                fraction: 0.0,
                planned_allocation: None,
            },
        };
        let warm = first.is_warm();
        Self::notify_progress(&first, &instance.lifecycle, None);
        self.state = ResidencyState::Loading(LoadingResidency {
            details: None,
            instance,
            configuration: first.target.configuration.clone(),
            configuration_key: first.target.configuration_key.clone(),
            stable_auto_key: first.target.stable_auto_key.clone(),
            operation,
            gate,
            worker: None,
            warm,
            waiters: vec![first],
        });
        self.publish_current();

        let target = match &self.state {
            ResidencyState::Loading(loading) => ResolvedResidencyTarget {
                model_id: loading.instance.model_id.clone(),
                configuration: loading.configuration.clone(),
                configuration_key: loading.configuration_key.clone(),
                stable_auto_key: loading.stable_auto_key.clone(),
            },
            _ => unreachable!(),
        };
        let mut retained = std::collections::VecDeque::new();
        while let Some(waiter) = self.queue.pop_front() {
            if waiter.reply.is_closed() {
                continue;
            }
            if target.matches(&waiter.target) {
                if let ResidencyState::Loading(loading) = &mut self.state {
                    loading.warm |= waiter.is_warm();
                    Self::notify_progress(&waiter, &loading.instance.lifecycle, loading.details.as_ref());
                    loading.waiters.push(waiter);
                }
            } else {
                retained.push_back(waiter);
            }
        }
        self.queue = retained;
    }

    fn grant_ready(&mut self, waiter: AcquisitionWaiter<D::Resident>) {
        let ResidencyState::Ready(mut ready) =
            std::mem::replace(&mut self.state, ResidencyState::Vacant)
        else {
            unreachable!("ready grant requires Ready residency")
        };
        match waiter.purpose {
            ResidencyAcquisition::Inference { .. } => {
                let lease = self.make_lease(&mut ready);
                let _ = waiter.reply.send(Ok(ResidencyGrant::Lease(lease)));
            }
            ResidencyAcquisition::Warm => {
                let _ = waiter
                    .reply
                    .send(Ok(ResidencyGrant::Ready(ready.instance.clone())));
            }
        }
        self.state = ResidencyState::Ready(ready);
        self.refresh_idle_deadline();
    }

    fn make_lease(
        &mut self,
        ready: &mut ReadyResidency<D::Resident>,
    ) -> ResidencyLease<D::Resident> {
        let token = self.next_lease_token;
        self.next_lease_token = self.next_lease_token.saturating_add(1);
        // The instance stops being idle before the lease is handed out, so nothing measured
        // beside it starts once its holder could be served.
        if self.idle.take().is_some() {
            self.controller.resident_leased();
        }
        ready.resources.leases.insert(token);
        ready.idle_deadline = None;
        ResidencyLease {
            instance_id: ready.instance.id.clone(),
            resident: ready.resources.resident.clone(),
            release: LeaseRelease {
                notifier: self.controller.client().notifier(),
                instance_id: ready.instance.id.clone(),
                token,
            },
        }
    }

    fn lease_exact(
        &mut self,
        instance_id: &ModelInstanceId,
    ) -> Result<ResidencyLease<D::Resident>, InventoryError> {
        self.evict_dead_ready();
        let state = std::mem::replace(&mut self.state, ResidencyState::Vacant);
        let ResidencyState::Ready(mut ready) = state else {
            self.state = state;
            return Err(InventoryError::NotReady(format!(
                "model instance {} is not loaded",
                instance_id.0
            )));
        };
        if ready.instance.id != *instance_id || !self.queue.is_empty() {
            self.state = ResidencyState::Ready(ready);
            return Err(InventoryError::NotReady(format!(
                "model instance {} is not loaded",
                instance_id.0
            )));
        }
        let lease = self.make_lease(&mut ready);
        self.state = ResidencyState::Ready(ready);
        Ok(lease)
    }

    fn stop(
        &mut self,
        instance_id: ModelInstanceId,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    ) {
        match &self.state {
            ResidencyState::Loading(loading) if loading.instance.id == instance_id => {
                self.cancel_loading(ModelReleaseReason::UserStop, vec![reply]);
            }
            ResidencyState::Ready(ready) if ready.instance.id == instance_id => {
                self.begin_ready_release(ModelReleaseReason::UserStop, vec![reply]);
            }
            ResidencyState::Releasing(releasing) if releasing.instance.id == instance_id => {
                self.escalate_release(reply);
            }
            _ => {
                let _ = reply.send(Ok(()));
            }
        }
    }

    fn release_idle_model(
        &mut self,
        model_id: ModelId,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    ) {
        if let ResidencyState::Ready(ready) = &self.state
            && ready.instance.model_id == model_id
            && ready.resources.leases.is_empty()
            && self.queue.is_empty()
        {
            self.begin_ready_release(ModelReleaseReason::Replacement, vec![reply]);
        } else {
            let _ = reply.send(Ok(()));
        }
    }

    fn cancel_loading(
        &mut self,
        reason: ModelReleaseReason,
        stop_replies: Vec<tokio::sync::oneshot::Sender<Result<(), InventoryError>>>,
    ) {
        let ResidencyState::Loading(mut loading) =
            std::mem::replace(&mut self.state, ResidencyState::Vacant)
        else {
            unreachable!()
        };
        for waiter in loading.waiters.drain(..) {
            let _ = waiter
                .reply
                .send(Err(stopped_instance_preparation_error(&reason)));
        }
        // The load's sequence is closed before its worker ends: it reacts to that end by starting
        // its next worker, which the closed sequence refuses. A worker it started before is
        // announced before the stop completes, which waits for the sequence to be done with every
        // worker, so the next load never starts beside one.
        loading.gate.abandon();
        loading.operation.abort();
        let worker = loading.worker.take();
        if let Some(worker) = &worker {
            worker.end("model_instance_stopped", "model instance was stopped");
        }
        let notifier = self.controller.client().notifier();
        let instance_id = loading.instance.id.clone();
        let operation = loading.operation;
        let ended = loading.gate.ended();
        let completion = perchcore_service_utils::owner::spawn("a stopped load's completion", async move {
            let _ = operation.await;
            ended.await;
            notifier.send(ResidencyNotification::LoadingStopCompleted { instance_id });
        });
        let stopping = ModelInstance {
            id: loading.instance.id,
            model_id: loading.instance.model_id,
            lifecycle: ModelInstanceLifecycle::Stopping {
                reason,
                allocation: ModelStoppingAllocation::Planned {
                    allocation: match loading.instance.lifecycle {
                        ModelInstanceLifecycle::Loading {
                            planned_allocation, ..
                        } => planned_allocation,
                        _ => None,
                    },
                },
            },
        };
        self.state = ResidencyState::Releasing(ReleasingResidency {
            instance: stopping,
            reason,
            terminal_failure: None,
            operation: ReleaseOperation::StoppingLoad {
                operation: completion,
                worker,
            },
            stop_replies,
        });
        self.publish_current();
    }

    fn escalate_release(
        &mut self,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    ) {
        let ResidencyState::Releasing(releasing) = &mut self.state else {
            unreachable!()
        };
        releasing.reason = ModelReleaseReason::UserStop;
        releasing.stop_replies.push(reply);
        match &mut releasing.operation {
            ReleaseOperation::StoppingLoad { .. } => {}
            ReleaseOperation::Draining { resources } => {
                let control = self.controller.start_worker_release(
                    releasing.instance.id.clone(),
                    Arc::clone(&resources.worker),
                    true,
                );
                let _ = std::mem::replace(
                    &mut releasing.operation,
                    ReleaseOperation::Stopping { control },
                );
            }
            ReleaseOperation::Stopping { control } => control.interrupt(),
            ReleaseOperation::RetirementFailed { worker, .. } => {
                let control = self.controller.start_worker_release(
                    releasing.instance.id.clone(),
                    Arc::clone(worker),
                    true,
                );
                releasing.operation = ReleaseOperation::Stopping { control };
            }
        }
        releasing.instance.lifecycle = ModelInstanceLifecycle::Stopping {
            reason: ModelReleaseReason::UserStop,
            allocation: match &releasing.instance.lifecycle {
                ModelInstanceLifecycle::Stopping { allocation, .. } => allocation.clone(),
                _ => ModelStoppingAllocation::Planned { allocation: None },
            },
        };
        self.publish_current();
    }

    fn load_progress(
        &mut self,
        instance_id: ModelInstanceId,
        stage: ModelLoadStage,
        fraction: f32,
        details: Option<ModelLoadDetails>,
        planned_allocation: Option<ModelLoadPlan>,
    ) {
        let ResidencyState::Loading(loading) = &mut self.state else {
            return;
        };
        if loading.instance.id != instance_id {
            return;
        }
        let lifecycle = ModelInstanceLifecycle::Loading {
            stage,
            fraction,
            planned_allocation,
        };
        if loading.instance.lifecycle == lifecycle && loading.details == details {
            return;
        }
        let lifecycle_changed = loading.instance.lifecycle != lifecycle;
        loading.details = details;
        loading.instance.lifecycle = lifecycle;
        for waiter in &loading.waiters {
            Self::notify_progress(waiter, &loading.instance.lifecycle, loading.details.as_ref());
        }
        if lifecycle_changed {
            self.publish_current();
        }
    }

    fn load_finished(
        &mut self,
        instance_id: ModelInstanceId,
        result: Result<PreparedResidency<D::Resident>, ModelOperationFailure>,
    ) {
        let state = std::mem::replace(&mut self.state, ResidencyState::Vacant);
        let ResidencyState::Loading(mut loading) = state else {
            self.state = state;
            return;
        };
        if loading.instance.id != instance_id {
            self.state = ResidencyState::Loading(loading);
            return;
        }
        match result {
            Ok(prepared) => {
                let instance = ModelInstance {
                    id: instance_id.clone(),
                    model_id: loading.instance.model_id,
                    lifecycle: ModelInstanceLifecycle::Ready {
                        allocation: prepared.allocation,
                        device: prepared.device,
                        devices: prepared.devices,
                        mesh: prepared.mesh,
                    },
                };
                let mut ready = ReadyResidency {
                    instance,
                    configuration_key: loading.configuration_key,
                    stable_auto_key: loading.stable_auto_key,
                    resources: ResidentResources {
                        package_ids: prepared.package_ids,
                        worker: prepared.worker,
                        resident: prepared.resident,
                        leases: std::collections::BTreeSet::new(),
                    },
                    idle_deadline: None,
                    ready_since: tokio::time::Instant::now(),
                };
                for waiter in loading.waiters.drain(..) {
                    match waiter.purpose {
                        ResidencyAcquisition::Inference { .. } => {
                            let lease = self.make_lease(&mut ready);
                            let _ = waiter.reply.send(Ok(ResidencyGrant::Lease(lease)));
                        }
                        ResidencyAcquisition::Warm => {
                            let _ = waiter
                                .reply
                                .send(Ok(ResidencyGrant::Ready(ready.instance.clone())));
                        }
                    }
                }
                self.controller.supervise_worker(
                    instance_id,
                    ready.resources.worker.clone(),
                    ready.resources.resident.clone(),
                );
                self.state = ResidencyState::Ready(ready);
                self.publish_current();
                self.refresh_idle_deadline();
                self.reconcile_waiters();
            }
            Err(failure) => {
                let failure = self.record_failure(failure);
                for waiter in loading.waiters.drain(..) {
                    let _ = waiter.reply.send(Err(Self::inventory_failure(&failure)));
                }
                if let Some(worker) = loading.worker {
                    self.begin_failed_release(loading.instance, worker, failure);
                } else {
                    self.finish_failed(instance_id, loading.instance.model_id, failure);
                }
            }
        }
    }

    fn begin_ready_release(
        &mut self,
        reason: ModelReleaseReason,
        stop_replies: Vec<tokio::sync::oneshot::Sender<Result<(), InventoryError>>>,
    ) {
        let state = std::mem::replace(&mut self.state, ResidencyState::Vacant);
        let ResidencyState::Ready(ready) = state else {
            self.state = state;
            return;
        };
        if ready.ready_since.elapsed() >= DEVICE_LOST_HEALTHY_WINDOW {
            self.device_lost.reset();
        }
        let stopping = ready.stopping(reason);
        if reason == ModelReleaseReason::UserStop || ready.resources.leases.is_empty() {
            let control = self.controller.start_worker_release(
                ready.instance.id.clone(),
                ready.resources.worker,
                reason == ModelReleaseReason::UserStop,
            );
            self.state = ResidencyState::Releasing(ReleasingResidency {
                instance: stopping,
                reason,
                terminal_failure: None,
                operation: ReleaseOperation::Stopping { control },
                stop_replies,
            });
        } else {
            self.state = ResidencyState::Releasing(ReleasingResidency {
                instance: stopping,
                reason,
                terminal_failure: None,
                operation: ReleaseOperation::Draining {
                    resources: ready.resources,
                },
                stop_replies,
            });
        }
        self.publish_current();
    }

    fn lease_released(&mut self, instance_id: ModelInstanceId, token: u64) {
        let mut refresh_idle_deadline = false;
        match &mut self.state {
            ResidencyState::Ready(ready) if ready.instance.id == instance_id => {
                if ready.resources.leases.remove(&token) {
                    refresh_idle_deadline = ready.resources.leases.is_empty();
                }
            }
            ResidencyState::Releasing(ReleasingResidency {
                instance,
                operation: ReleaseOperation::Draining { resources },
                ..
            }) if instance.id == instance_id => {
                resources.leases.remove(&token);
                if resources.leases.is_empty() {
                    self.start_drained_release();
                }
            }
            _ => {}
        }
        if refresh_idle_deadline {
            self.refresh_idle_deadline();
            self.reconcile_waiters();
        }
    }

    fn start_drained_release(&mut self) {
        let ResidencyState::Releasing(releasing) = &mut self.state else {
            return;
        };
        let ReleaseOperation::Draining { resources } = &releasing.operation else {
            return;
        };
        if !resources.leases.is_empty() {
            return;
        }
        let control = self.controller.start_worker_release(
            releasing.instance.id.clone(),
            Arc::clone(&resources.worker),
            false,
        );
        let _ = std::mem::replace(
            &mut releasing.operation,
            ReleaseOperation::Stopping { control },
        );
    }

    fn release_finished(
        &mut self,
        instance_id: ModelInstanceId,
        result: Result<(), ModelOperationFailure>,
    ) {
        let ResidencyState::Releasing(releasing) = &self.state else {
            return;
        };
        if releasing.instance.id != instance_id {
            return;
        }
        let ReleaseOperation::Stopping { control } = &releasing.operation else {
            return;
        };
        let worker = Arc::clone(&control.worker);
        // Release completion is a notification, not evidence that native resources are gone.
        let result = result.and_then(|()| verify_worker_retirement(worker.as_ref()));
        match result {
            Ok(()) => self.finish_stopped(instance_id),
            Err(failure) => {
                let ResidencyState::Releasing(releasing) = &mut self.state else {
                    unreachable!();
                };
                for reply in releasing.stop_replies.drain(..) {
                    let _ = reply.send(Err(Self::inventory_failure(&failure)));
                }
                for waiter in self.queue.drain(..) {
                    let _ = waiter.reply.send(Err(Self::inventory_failure(&failure)));
                }
                releasing.operation = ReleaseOperation::RetirementFailed { worker, failure };
                self.publish_current();
            }
        }
    }

    fn retirement_failure(&self) -> Option<&ModelOperationFailure> {
        match &self.state {
            ResidencyState::Releasing(ReleasingResidency {
                operation: ReleaseOperation::RetirementFailed { failure, .. },
                ..
            }) => Some(failure),
            _ => None,
        }
    }

    fn record_failure(&mut self, failure: ModelOperationFailure) -> ModelOperationFailure {
        if failure.code() != DEVICE_LOST_FAILURE_CODE {
            return failure;
        }
        let failure = self.device_lost.record(failure);
        if self.device_lost.is_tripped() {
            tracing::warn!(
                consecutive = self.device_lost.consecutive,
                "device_lost circuit breaker tripped; rejecting automatic inference loads until explicit reload"
            );
            let mut retained = std::collections::VecDeque::with_capacity(self.queue.len());
            while let Some(waiter) = self.queue.pop_front() {
                if waiter.is_inference() {
                    let _ = waiter
                        .reply
                        .send(Err(self.device_lost.tripped_inventory_error()));
                } else {
                    retained.push_back(waiter);
                }
            }
            self.queue = retained;
        }
        failure
    }

    fn worker_failed(&mut self, instance_id: ModelInstanceId, failure: ModelOperationFailure) {
        let ResidencyState::Ready(ready) = &self.state else {
            return;
        };
        if ready.instance.id != instance_id {
            return;
        }
        let ResidencyState::Ready(ready) =
            std::mem::replace(&mut self.state, ResidencyState::Vacant)
        else {
            unreachable!()
        };
        if ready.ready_since.elapsed() >= DEVICE_LOST_HEALTHY_WINDOW {
            self.device_lost.reset();
        }
        let failure = self.record_failure(failure);
        self.begin_failed_release(ready.instance, ready.resources.worker, failure);
    }

    fn begin_failed_release(
        &mut self,
        mut instance: ModelInstance,
        worker: Arc<dyn ResidencyWorker>,
        failure: ModelOperationFailure,
    ) {
        let allocation = match instance.lifecycle {
            ModelInstanceLifecycle::Loading {
                planned_allocation, ..
            } => ModelStoppingAllocation::Planned {
                allocation: planned_allocation,
            },
            ModelInstanceLifecycle::Ready { allocation, .. } => {
                ModelStoppingAllocation::Resident { allocation }
            }
            _ => unreachable!("only a loading or ready worker can fail"),
        };
        instance.lifecycle = ModelInstanceLifecycle::Stopping {
            reason: ModelReleaseReason::Failure,
            allocation,
        };
        let control = self
            .controller
            .start_worker_release(instance.id.clone(), worker, true);
        self.state = ResidencyState::Releasing(ReleasingResidency {
            instance,
            reason: ModelReleaseReason::Failure,
            terminal_failure: Some(failure),
            operation: ReleaseOperation::Stopping { control },
            stop_replies: Vec::new(),
        });
        self.publish_current();
    }

    fn release_requested(&mut self, instance_id: ModelInstanceId, reason: ModelReleaseReason) {
        if matches!(&self.state, ResidencyState::Ready(ready) if ready.instance.id == instance_id) {
            self.begin_ready_release(reason, Vec::new());
        }
    }

    fn idle_expired(&mut self) {
        let now = tokio::time::Instant::now();
        if matches!(
            &self.state,
            ResidencyState::Ready(ready)
                if ready.resources.leases.is_empty()
                    && ready.idle_deadline.is_some_and(|deadline| deadline <= now)
        ) {
            self.begin_ready_release(ModelReleaseReason::IdleTimeout, Vec::new());
        }
    }

    fn refresh_idle_deadline(&mut self) {
        let timeout = self.controller.idle_timeout();
        let ResidencyState::Ready(ready) = &mut self.state else {
            return;
        };
        ready.idle_deadline = if ready.resources.leases.is_empty() {
            timeout.map(|duration| tokio::time::Instant::now() + duration)
        } else {
            None
        };
    }

    fn finish_stopped(&mut self, instance_id: ModelInstanceId) {
        let state = std::mem::replace(&mut self.state, ResidencyState::Vacant);
        let ResidencyState::Releasing(mut releasing) = state else {
            self.state = state;
            return;
        };
        if releasing.instance.id != instance_id {
            self.state = ResidencyState::Releasing(releasing);
            return;
        }
        let terminal = ModelInstance {
            id: releasing.instance.id,
            model_id: releasing.instance.model_id,
            lifecycle: match releasing.terminal_failure {
                Some(failure) => ModelInstanceLifecycle::Failed {
                    failure: failure.into_instance_failure(),
                },
                None => ModelInstanceLifecycle::Stopped {
                    reason: releasing.reason,
                },
            },
        };
        self.publish_terminal(terminal);
        for reply in releasing.stop_replies.drain(..) {
            let _ = reply.send(Ok(()));
        }
        self.start_next_queued();
    }

    fn finish_failed(
        &mut self,
        instance_id: ModelInstanceId,
        model_id: ModelId,
        failure: ModelOperationFailure,
    ) {
        let state = std::mem::replace(&mut self.state, ResidencyState::Vacant);
        let stop_replies = match state {
            ResidencyState::Releasing(releasing) if releasing.instance.id == instance_id => {
                releasing.stop_replies
            }
            _ => Vec::new(),
        };
        let error = Self::inventory_failure(&failure);
        self.publish_terminal(ModelInstance {
            id: instance_id,
            model_id,
            lifecycle: ModelInstanceLifecycle::Failed {
                failure: failure.into_instance_failure(),
            },
        });
        for reply in stop_replies {
            let _ = reply.send(Err(match &error {
                InventoryError::ModelOperation {
                    code,
                    message,
                    retryable,
                } => InventoryError::ModelOperation {
                    code: code.clone(),
                    message: message.clone(),
                    retryable: *retryable,
                },
                _ => InventoryError::Internal(error.to_string()),
            }));
        }
        self.start_next_queued();
    }

    fn start_next_queued(&mut self) {
        if !matches!(self.state, ResidencyState::Vacant) {
            return;
        }
        while let Some(waiter) = self.queue.pop_front() {
            if waiter.reply.is_closed() {
                continue;
            }
            if waiter.is_inference() && self.device_lost.is_tripped() {
                let _ = waiter
                    .reply
                    .send(Err(self.device_lost.tripped_inventory_error()));
                continue;
            }
            if waiter.is_warm() && self.device_lost.is_tripped() {
                tracing::info!(
                    model.id = %waiter.target.model_id,
                    "clearing device_lost circuit breaker on queued explicit model load"
                );
                self.device_lost.reset();
            }
            self.start_loading(waiter);
            break;
        }
    }

    fn publish_current(&mut self) {
        self.revision = self.revision.saturating_add(1);
        match &self.state {
            ResidencyState::Loading(loading) => tracing::info!(
                model.id = %loading.instance.model_id,
                model.instance.id = %loading.instance.id.0,
                residency.state = "loading",
                residency.revision = self.revision,
                "model residency transitioned"
            ),
            ResidencyState::Ready(ready) => tracing::info!(
                model.id = %ready.instance.model_id,
                model.instance.id = %ready.instance.id.0,
                residency.state = if self.queue.is_empty() { "ready" } else { "draining" },
                residency.revision = self.revision,
                "model residency transitioned"
            ),
            ResidencyState::Releasing(releasing) => tracing::info!(
                model.id = %releasing.instance.model_id,
                model.instance.id = %releasing.instance.id.0,
                residency.state = "releasing",
                residency.release.reason = ?releasing.reason,
                residency.revision = self.revision,
                "model residency transitioned"
            ),
            ResidencyState::Vacant => tracing::info!(
                residency.state = "vacant",
                residency.revision = self.revision,
                "model residency transitioned"
            ),
        }
        let _ = self
            .controller
            .client()
            .changes
            .send(ModelInstancesInvalidation {
                revision: self.revision,
            });
    }

    fn publish_terminal(&mut self, instance: ModelInstance) {
        self.revision = self.revision.saturating_add(1);
        tracing::info!(
            model.id = %instance.model_id,
            model.instance.id = %instance.id.0,
            residency.state = "vacant",
            model.instance.lifecycle = ?instance.lifecycle,
            residency.revision = self.revision,
            "model residency terminalized instance"
        );
        self.terminals.retain(|prior| prior.model_id != instance.model_id);
        self.terminals.push(instance);
        let _ = self
            .controller
            .client()
            .changes
            .send(ModelInstancesInvalidation {
                revision: self.revision,
            });
    }

    fn active_model(&self) -> Option<ModelId> {
        match &self.state {
            ResidencyState::Ready(ready) => self
                .queue
                .front()
                .map(|waiter| waiter.target.model_id.clone())
                .or_else(|| Some(ready.instance.model_id.clone())),
            ResidencyState::Loading(loading) => Some(loading.instance.model_id.clone()),
            ResidencyState::Releasing(_) => self
                .queue
                .front()
                .map(|waiter| waiter.target.model_id.clone()),
            ResidencyState::Vacant => None,
        }
    }

    fn snapshot(&self) -> ModelInstancesSnapshot {
        let current = match &self.state {
            ResidencyState::Vacant => None,
            ResidencyState::Loading(loading) => Some(loading.instance.clone()),
            ResidencyState::Ready(ready) if !self.queue.is_empty() => Some(ready.stopping(ModelReleaseReason::Replacement)),
            ResidencyState::Ready(ready) => Some(ready.instance.clone()),
            ResidencyState::Releasing(releasing) => Some(releasing.instance.clone()),
        };
        ModelInstancesSnapshot {
            revision: self.revision,
            instances: self.terminals.iter().cloned().chain(current).collect(),
        }
    }

    fn notify_progress(waiter: &AcquisitionWaiter<D::Resident>, lifecycle: &ModelInstanceLifecycle, details: Option<&ModelLoadDetails>) {
        let ResidencyAcquisition::Inference {
            progress: Some(observer),
        } = &waiter.purpose
        else {
            return;
        };
        let (stage, fraction) = match lifecycle {
            ModelInstanceLifecycle::Loading {
                stage, fraction, ..
            } => (*stage, *fraction),
            // The load's last report: its final stage, complete.
            ModelInstanceLifecycle::Ready { .. } => (ModelLoadStage::Finalizing, 1.0),
            _ => return,
        };
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| observer(stage, fraction, details.cloned())));
    }

    fn inventory_failure(failure: &ModelOperationFailure) -> InventoryError {
        InventoryError::ModelOperation {
            code: failure.code().to_owned(),
            message: failure.message(),
            retryable: failure.retryable(),
        }
    }

    fn shutdown(&mut self) {
        match std::mem::replace(&mut self.state, ResidencyState::Vacant) {
            ResidencyState::Loading(loading) => {
                loading.gate.abandon();
                loading.operation.abort();
                if let Some(worker) = loading.worker {
                    worker.end("service_shutdown", "the inference service stopped");
                }
            }
            ResidencyState::Ready(ready) => ready
                .resources
                .worker
                .end("service_shutdown", "the inference service stopped"),
            ResidencyState::Releasing(ReleasingResidency {
                operation: ReleaseOperation::Draining { resources },
                ..
            }) => resources
                .worker
                .end("service_shutdown", "the inference service stopped"),
            ResidencyState::Releasing(ReleasingResidency {
                operation: ReleaseOperation::Stopping { control },
                ..
            }) => control.interrupt(),
            ResidencyState::Releasing(ReleasingResidency {
                operation: ReleaseOperation::StoppingLoad { operation, worker },
                ..
            }) => {
                operation.abort();
                if let Some(worker) = worker {
                    worker.end("service_shutdown", "the inference service stopped");
                }
            }
            ResidencyState::Releasing(ReleasingResidency {
                operation: ReleaseOperation::RetirementFailed { worker, .. },
                ..
            }) => worker.end("service_shutdown", "the inference service stopped"),
            ResidencyState::Vacant => {}
        }
    }
}
