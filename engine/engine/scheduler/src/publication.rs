//! One bounded, ordered outcome stream for a request.
//!
//! The data ring and terminal slot have separate capacity. The receiver drains
//! accepted data before observing the terminal event. Credit and cancellation
//! use a reserved wake supplied by the worker mailbox, so neither depends on
//! admission-command capacity.

use perchcore_generation::{DetailedUsage, FinishReason, OutputToken};
use perchcore_executor::{DeviceError, InvariantError, ResourceKind, WeightReadError};
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    task::{Context, Poll, Waker},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CapacityResource {
    Execution(ResourceKind),
    LiveSequence,
    SubmittedSuccessor,
    BranchCheckpoint,
    RetainedPrefix,
    RetainedMethodFeature,
    RetainedMediaFeature,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServiceCapacityError {
    pub resource: CapacityResource,
    pub required: u64,
    pub available: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelUnloadCause {
    MemoryPressure,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestError {
    Input(String),
    State(perchcore_state::Error),
    Capacity(ServiceCapacityError),
    /// The request's state needs `required` bytes of memory where nothing
    /// else the load holds can be freed for it: alone, it exceeds what the
    /// loaded model can ever give it, `available`.
    ContextExceedsMemory { required: u64, available: u64 },
    Device(DeviceError),
    Invariant(InvariantError),
    /// The request's weights (table rows or experts) could not be read from
    /// the model's artifact; other requests continue.
    WeightRead(WeightReadError),
    WorkerClosed,
    ModelUnloaded { cause: ModelUnloadCause },
}

impl std::fmt::Display for RequestError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(reason) => write!(formatter, "invalid input: {reason}"),
            Self::State(error) => write!(formatter, "state failure: {error}"),
            Self::Capacity(capacity) => match capacity.resource {
                CapacityResource::Execution(kind) if capacity.required == 0 => {
                    write!(formatter, "{kind:?} capacity exhausted under memory pressure")
                }
                CapacityResource::Execution(kind) => {
                    let unit = kind.measure().label(capacity.required);
                    write!(
                        formatter,
                        "{kind:?} capacity exhausted: {} {unit} required, {} available",
                        capacity.required, capacity.available
                    )
                }
                ref other if capacity.required == 0 => {
                    write!(formatter, "{other:?} capacity exhausted under memory pressure")
                }
                ref other => write!(
                    formatter,
                    "{other:?} capacity exhausted: {} required, {} available",
                    capacity.required, capacity.available
                ),
            },
            Self::ContextExceedsMemory { required, available } => write!(
                formatter,
                "the request's context needs {required} bytes of memory, past the {available} the loaded model can give it"
            ),
            Self::Device(error) => error.fmt(formatter),
            Self::Invariant(error) => error.fmt(formatter),
            Self::WeightRead(error) => error.fmt(formatter),
            Self::WorkerClosed => formatter.write_str("the execution worker closed"),
            Self::ModelUnloaded {
                cause: ModelUnloadCause::MemoryPressure,
            } => formatter.write_str("model unloaded due to memory pressure"),
        }
    }
}

impl std::error::Error for RequestError {}

/// A completed request's wall-clock timing, as llama.cpp's server reports a
/// slot's: `prompt_ns` from its first service to its first accepted output
/// token, `predicted_ns` from there to its last.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RequestTimings {
    pub prompt_ns: u64,
    pub predicted_ns: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Publication {
    Output(Vec<OutputToken>),
    Completed {
        finish: FinishReason,
        usage: DetailedUsage,
        method: String,
        timings: RequestTimings,
    },
    Failed(RequestError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublicationWakeKind {
    OutputCredit,
    Cancelled,
}

enum WakePayload {
    OutputCredit { epoch: u64 },
    Cancelled,
}

/// An opaque reserved wake. The host passes it through an independent,
/// nonblocking worker wake path; only the matching worker sender consumes it.
pub struct PublicationWake {
    queue_id: u64,
    payload: WakePayload,
}

impl PublicationWake {
    pub fn kind(&self) -> PublicationWakeKind {
        match self.payload {
            WakePayload::OutputCredit { .. } => PublicationWakeKind::OutputCredit,
            WakePayload::Cancelled => PublicationWakeKind::Cancelled,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PublishError {
    Full,
    ExceedsCapacity,
    ReceiverClosed,
}

#[derive(Default)]
struct OpenChannel {
    receiver_waker: Option<Waker>,
    reservation_waiting: bool,
    credit: Option<u64>,
    next_credit_epoch: u64,
}

impl OpenChannel {
    fn try_issue_credit(&mut self) -> Option<u64> {
        if self.credit.is_none() {
            self.reservation_waiting = false;
            let epoch = self
                .next_credit_epoch
                .checked_add(1)
                .expect("publication credit epoch exhausted");
            self.next_credit_epoch = epoch;
            self.credit = Some(epoch);
            Some(epoch)
        } else {
            None
        }
    }
}

enum ChannelState {
    Open(OpenChannel),
    SenderClosed(Publication),
    ReceiverClosed,
}

enum RetirementState {
    Active(Option<Waker>),
    Retired,
}

struct State {
    data: VecDeque<Vec<OutputToken>>,
    capacity: usize,
    reserved: usize,
    channel: ChannelState,
    retirement: RetirementState,
    /// The request became resident: it began, before anything it publishes.
    began: bool,
}

impl State {
    fn has_capacity(&self) -> bool {
        matches!(self.channel, ChannelState::Open(_))
            && self.data.len().saturating_add(self.reserved) < self.capacity
    }
}

struct Shared {
    id: u64,
    state: Mutex<State>,
    wake_worker: Box<dyn Fn(PublicationWake) + Send + Sync>,
}

/// Constructs the request's sole host-visible outcome stream.
pub struct PublicationQueue;

static NEXT_QUEUE_ID: AtomicU64 = AtomicU64::new(1);

impl PublicationQueue {
    /// `wake_worker` must return promptly and use a reserved worker wake path
    /// that remains available when the ordinary command mailbox is full.
    pub fn bounded(
        capacity: usize,
        wake_worker: impl Fn(PublicationWake) + Send + Sync + 'static,
    ) -> Result<(PublicationSender, PublicationReceiver), &'static str> {
        if capacity == 0 {
            return Err("publication data capacity must be positive");
        }
        let id = NEXT_QUEUE_ID.fetch_add(1, Ordering::Relaxed);
        assert_ne!(id, u64::MAX, "publication queue identity exhausted");
        let shared = Arc::new(Shared {
            id,
            state: Mutex::new(State {
                data: VecDeque::with_capacity(capacity),
                capacity,
                reserved: 0,
                channel: ChannelState::Open(OpenChannel::default()),
                retirement: RetirementState::Active(None),
                began: false,
            }),
            wake_worker: Box::new(wake_worker),
        });
        Ok((
            PublicationSender {
                shared: Arc::clone(&shared),
            },
            PublicationReceiver {
                shared,
                lifecycle: ReceiverLifecycle::Open,
            },
        ))
    }
}

pub struct PublicationSender {
    shared: Arc<Shared>,
}

/// One non-cloneable claim on a request's bounded output ring. Dropping an
/// unused permit returns the slot; consuming it makes publication infallible
/// with respect to queue capacity.
pub struct PublicationPermit {
    shared: Arc<Shared>,
    armed: bool,
}

impl PublicationPermit {
    /// Disarm and drop the permit after its reserved slot has been consumed
    /// under the queue lock. Consuming `self` ensures a disarmed permit cannot
    /// be observed alive.
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for PublicationPermit {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let wake = {
            let mut state = self.shared.state.lock().unwrap();
            state.reserved = state
                .reserved
                .checked_sub(1)
                .expect("publication permit underflow");
            match &mut state.channel {
                ChannelState::Open(open) if open.reservation_waiting => open.try_issue_credit(),
                _ => None,
            }
        };
        if let Some(epoch) = wake {
            (self.shared.wake_worker)(PublicationWake {
                queue_id: self.shared.id,
                payload: WakePayload::OutputCredit { epoch },
            });
        }
    }
}

impl PublicationSender {
    /// The request became resident: it began, and the receiver is woken to
    /// read it ([`PublicationReceiver::began`]). Each later residency, after
    /// a preemption, changes nothing.
    pub fn began(&self) {
        let receiver_waker = {
            let mut state = self.shared.state.lock().unwrap();
            if std::mem::replace(&mut state.began, true) {
                None
            } else if let ChannelState::Open(open) = &mut state.channel {
                open.receiver_waker.take()
            } else {
                None
            }
        };
        if let Some(waker) = receiver_waker {
            waker.wake();
        }
    }

    pub fn capacity(&self) -> usize {
        self.shared.state.lock().unwrap().capacity
    }

    pub fn reserve_outputs(&self, count: usize) -> Result<Vec<PublicationPermit>, PublishError> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut state = self.shared.state.lock().unwrap();
        let state = &mut *state;
        let ChannelState::Open(open) = &mut state.channel else {
            return Err(PublishError::ReceiverClosed);
        };
        if count > state.capacity {
            return Err(PublishError::ExceedsCapacity);
        }
        let available = state
            .capacity
            .saturating_sub(state.data.len().saturating_add(state.reserved));
        if available < count {
            open.reservation_waiting = true;
            return Err(PublishError::Full);
        }
        open.reservation_waiting = false;
        state.reserved += count;
        Ok((0..count)
            .map(|_| PublicationPermit {
                shared: Arc::clone(&self.shared),
                armed: true,
            })
            .collect())
    }

    pub fn output_with_permit(
        &mut self,
        tokens: Vec<OutputToken>,
        permit: PublicationPermit,
    ) -> Result<(), (PublishError, Vec<OutputToken>)> {
        assert!(
            Arc::ptr_eq(&self.shared, &permit.shared),
            "publication permit belongs to another queue"
        );
        let receiver_waker = {
            let mut state = self.shared.state.lock().unwrap();
            let state = &mut *state;
            let ChannelState::Open(open) = &mut state.channel else {
                return Err((PublishError::ReceiverClosed, tokens));
            };
            state.reserved = state
                .reserved
                .checked_sub(1)
                .expect("publication permit underflow");
            permit.disarm();
            assert!(
                state.data.len() < state.capacity,
                "reserved publication slot is unavailable"
            );
            state.data.push_back(tokens);
            open.receiver_waker.take()
        };
        if let Some(waker) = receiver_waker {
            waker.wake();
        }
        Ok(())
    }

    /// A full ring leaves the event with the caller for a later attempt.
    pub fn try_output(
        &mut self,
        tokens: Vec<OutputToken>,
    ) -> Result<(), (PublishError, Vec<OutputToken>)> {
        let receiver_waker = {
            let mut state = self.shared.state.lock().unwrap();
            let state = &mut *state;
            let ChannelState::Open(open) = &mut state.channel else {
                return Err((PublishError::ReceiverClosed, tokens));
            };
            if state.data.len().saturating_add(state.reserved) == state.capacity {
                return Err((PublishError::Full, tokens));
            }
            state.data.push_back(tokens);
            open.receiver_waker.take()
        };
        if let Some(waker) = receiver_waker {
            waker.wake();
        }
        Ok(())
    }

    pub fn complete(
        self,
        finish: FinishReason,
        usage: DetailedUsage,
        method: String,
        timings: RequestTimings,
    ) {
        self.record_terminal(Publication::Completed {
            finish,
            usage,
            method,
            timings,
        });
    }

    pub fn fail(self, error: RequestError) {
        self.record_terminal(Publication::Failed(error));
    }

    fn record_terminal(&self, publication: Publication) {
        let receiver_waker = {
            let mut state = self.shared.state.lock().unwrap();
            match &mut state.channel {
                ChannelState::Open(open) => {
                    let waker = open.receiver_waker.take();
                    state.channel = ChannelState::SenderClosed(publication);
                    waker
                }
                ChannelState::SenderClosed(_) | ChannelState::ReceiverClosed => None,
            }
        };
        if let Some(waker) = receiver_waker {
            waker.wake();
        }
    }

    /// Consume only this queue's returned credit wake. The result says whether
    /// the request may publish now, rather than merely whether the wake was
    /// current: another publication may have refilled the ring in the meantime.
    /// Clearing the flag while full lets the next full-to-non-full drain send
    /// a fresh wake. An older wake cannot clear that later credit.
    pub fn process_output_credit(&mut self, wake: PublicationWake) -> bool {
        let WakePayload::OutputCredit { epoch } = wake.payload else {
            return false;
        };
        if self.shared.id != wake.queue_id {
            return false;
        }
        let mut state = self.shared.state.lock().unwrap();
        let cleared = match &mut state.channel {
            ChannelState::Open(open) if open.credit == Some(epoch) => {
                open.credit = None;
                true
            }
            _ => false,
        };
        cleared && state.has_capacity()
    }

    /// Check a reserved cancellation wake against the owning queue. A wake
    /// from another request cannot cancel this sender.
    pub fn process_cancelled(&self, wake: PublicationWake) -> bool {
        matches!(wake.payload, WakePayload::Cancelled)
            && self.shared.id == wake.queue_id
            && !self.receiver_open()
    }

    pub fn receiver_open(&self) -> bool {
        !matches!(
            self.shared.state.lock().unwrap().channel,
            ChannelState::ReceiverClosed
        )
    }

    /// The sole producer may schedule more output only while a receiver and
    /// data slot are available. Receiver drains can only increase this credit.
    pub fn has_capacity(&self) -> bool {
        self.shared.state.lock().unwrap().has_capacity()
    }
}

impl Drop for PublicationSender {
    fn drop(&mut self) {
        self.record_terminal(Publication::Failed(RequestError::WorkerClosed));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReceiverLifecycle {
    Open,
    Terminated,
}

pub struct PublicationReceiver {
    shared: Arc<Shared>,
    lifecycle: ReceiverLifecycle,
}

/// Physical retirement is independent of a request publishing its terminal
/// outcome or losing its receiver. The scheduler signals it after closing
/// the domain request, and the session may wait after dropping the receiver.
pub struct Retirement(Arc<Shared>);

impl Retirement {
    pub fn retire(self) {
        let wake = {
            let mut state = self.0.state.lock().unwrap();
            match std::mem::replace(&mut state.retirement, RetirementState::Retired) {
                RetirementState::Active(waker) => waker,
                RetirementState::Retired => panic!("request retired twice"),
            }
        };
        if let Some(waker) = wake {
            waker.wake();
        }
    }

    pub fn poll(&self, waker: &Waker) -> Poll<()> {
        let mut state = self.0.state.lock().unwrap();
        match &mut state.retirement {
            RetirementState::Retired => Poll::Ready(()),
            RetirementState::Active(slot) => {
                *slot = Some(waker.clone());
                Poll::Pending
            }
        }
    }
}

impl PublicationReceiver {
    pub fn retirement(&self) -> Retirement {
        Retirement(Arc::clone(&self.shared))
    }

    /// Whether the request has begun ([`PublicationSender::began`]): set
    /// before anything it publishes, so a publication read while this is
    /// false came of a request that never became resident. A receiver
    /// [`Self::poll_next`] left pending is woken when it begins.
    pub fn began(&self) -> bool {
        self.shared.state.lock().unwrap().began
    }

    pub fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<Publication>> {
        if self.lifecycle == ReceiverLifecycle::Terminated {
            return Poll::Ready(None);
        }
        let (publication, wake_credit) = {
            let mut state = self.shared.state.lock().unwrap();
            let was_full = state.data.len().saturating_add(state.reserved) == state.capacity;
            if let Some(tokens) = state.data.pop_front() {
                let wake_credit = match &mut state.channel {
                    ChannelState::Open(open) if was_full || open.reservation_waiting => {
                        open.try_issue_credit()
                    }
                    _ => None,
                };
                (Some(Publication::Output(tokens)), wake_credit)
            } else {
                match std::mem::replace(&mut state.channel, ChannelState::ReceiverClosed) {
                    ChannelState::Open(mut open) => {
                        open.receiver_waker = Some(cx.waker().clone());
                        state.channel = ChannelState::Open(open);
                        return Poll::Pending;
                    }
                    ChannelState::SenderClosed(terminal) => {
                        self.lifecycle = ReceiverLifecycle::Terminated;
                        (Some(terminal), None)
                    }
                    ChannelState::ReceiverClosed => {
                        self.lifecycle = ReceiverLifecycle::Terminated;
                        (None, None)
                    }
                }
            }
        };
        if let Some(epoch) = wake_credit {
            (self.shared.wake_worker)(PublicationWake {
                queue_id: self.shared.id,
                payload: WakePayload::OutputCredit { epoch },
            });
        }
        Poll::Ready(publication)
    }
}

impl Drop for PublicationReceiver {
    fn drop(&mut self) {
        if self.lifecycle == ReceiverLifecycle::Terminated {
            return;
        }
        let wake_cancel = {
            let mut state = self.shared.state.lock().unwrap();
            match std::mem::replace(&mut state.channel, ChannelState::ReceiverClosed) {
                ChannelState::ReceiverClosed => false,
                ChannelState::Open(_) | ChannelState::SenderClosed(_) => {
                    state.data.clear();
                    true
                }
            }
        };
        if wake_cancel {
            (self.shared.wake_worker)(PublicationWake {
                queue_id: self.shared.id,
                payload: WakePayload::Cancelled,
            });
        }
    }
}
