//! Copies between the host's pinned memory and the device's on the device's
//! copy engine, beside its compute (`seismic_runtime::native::transfer`): a
//! stream of their own, never the execution stream nor the context's
//! synchronous-read stream, so a copy waits for no launch and no
//! synchronous host read waits for a copy.
//!
//! A batch is queued in its order: one copy per run, by where its ends lie
//! (`cuMemcpyHtoDAsync` from pinned host memory the device maps,
//! `cuMemcpyDtoHAsync` into it, `cuMemcpyDtoDAsync` within the device's),
//! and per signal a `cuStreamWriteValue32` of its value into its word
//! (device memory a kernel may spin on), then `cuStreamWriteValue32` of the
//! batch's value into the queue's mapped completion word: each write follows
//! every copy queued before it (the default flags fence them), so a
//! signal's word holds its value once the runs before it have landed, and
//! the completion word reaches the batch's once every run of the batch, and
//! of every batch before it, has. The stream runs its batches in the order
//! they were queued, so the completion word's value is the last batch
//! complete.

use crate::buffer::Buffer;
use crate::direct::HostWord;
use crate::driver::Stream;
use crate::executor::{Device, PooledEvent};
use seismic_compiler::errors::ExecutionError;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// One copy of a batch: `bytes` bytes from `source` at `source_offset` to
/// `destination` at `destination_offset`, each pinned host memory the
/// device maps or the device's own, not both host memory.
pub struct TransferRun<'a> {
    pub source: &'a Buffer,
    pub source_offset: u64,
    pub destination: &'a Buffer,
    pub destination_offset: u64,
    pub bytes: u64,
}

/// One step of a batch, in order: a copy, or a signal: the 4-byte word at
/// `offset` of `word` (device memory, or pinned host memory the device
/// maps) set to `value` once every run of the batch before it has landed.
pub enum TransferItem<'a> {
    Run(TransferRun<'a>),
    Signal { word: &'a Buffer, offset: u64, value: u32 },
}

/// Whether a failed [`TransferQueue::copy`] / [`TransferQueue::copy_event`]
/// was refused before any item reached the stream, or failed after queuing
/// began (so earlier items of the batch may already be in flight on the now-
/// faulted stream).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CopyError {
    /// Refused before any item was queued on the stream (invalid item,
    /// event-allocation failure, or queue already faulted). No completion
    /// value was consumed and no stream work was issued for this call.
    RefusedBeforeIssue(ExecutionError),
    /// A driver call failed after queuing began; the queue is now faulted
    /// and earlier items of the batch may still be in flight until the stream
    /// drains or the context is lost.
    PossiblyIssued(ExecutionError),
}

impl CopyError {
    pub fn into_execution(self) -> ExecutionError {
        match self {
            Self::RefusedBeforeIssue(error) | Self::PossiblyIssued(error) => error,
        }
    }
}

/// Why a driver before API 11.7 has no transfer queue.
const PREDATES_STREAM_VALUES: &str =
    "the CUDA driver predates driver API 11.7 stream memory operations: no transfer signals its completion";

enum WaitDone {
    /// Cleared once `TransferQueue::done` cyclically reaches `value`.
    Batch(u32),
    /// Cleared once the post-wait stream event completes (`write_word_after_events`).
    Event(PooledEvent),
}

struct PendingWait {
    done: WaitDone,
    _events: Vec<Arc<PooledEvent>>,
}

/// Serialized enqueue and fault state for [`TransferQueue`].
struct QueueState {
    fault: Option<String>,
    /// Latest batch value queued on `stream`.
    queued: u32,
    /// Cross-stream `PooledEvent`s waited on via `cuStreamWaitEvent` on this
    /// transfer stream, retained until the waiting batch or event completes so
    /// `EventPool` cannot recycle and re-record them while `cuStreamWaitEvent`
    /// is still pending in `stream`'s GPU queue.
    pending_waits: VecDeque<PendingWait>,
}

/// A device's copy queue and its completion word.
pub struct TransferQueue {
    device: Device,
    stream: Arc<Stream>,
    /// Dropped only once the stream is known to write it no more.
    done: std::mem::ManuallyDrop<HostWord>,
    /// Lock-free mirror of `state.fault.is_some()`, set under `state` before
    /// waking waiters so `wait` and `completed` never block on `state`.
    faulted: AtomicBool,
    /// Serializes `copy` enqueueing (`fault` check, `queue`, `wake_after`, and
    /// fault transition) and records why the queue can complete no batch from
    /// now after a driver call fails mid-enqueue. Never acquired on the
    /// lock-free `wait`/`completed` happy paths.
    state: std::sync::Mutex<QueueState>,
}

// The stream and word are driver objects usable from any thread with their
// context made current, which every call does.
unsafe impl Send for TransferQueue {}
unsafe impl Sync for TransferQueue {}

fn submission(error: crate::driver::DriverError) -> ExecutionError {
    crate::executor::submission_error(error)
}

/// A batch's step as the stream queues it, checked: a copy by the driver
/// call its ends take, or a signal's word and value.
enum Checked {
    Upload { source: *const u8, destination: u64, bytes: usize },
    Download { source: u64, destination: *mut u8, bytes: usize },
    Within { source: u64, destination: u64, bytes: usize },
    Signal { word: u64, value: u32 },
}

impl TransferQueue {
    /// A queue on `device` whose completion word holds 0; refused where the
    /// driver writes no stream memory word (before driver API 11.7).
    pub fn new(device: &Device) -> Result<Self, ExecutionError> {
        Self::with_stream(device, Stream::new(device.context()).map_err(submission)?)
    }

    /// [`Self::new`] backed by a high-priority non-blocking CUDA stream
    /// (`cuStreamCreateWithPriority`) so latency-critical demand H2D copies and
    /// gate signals are neither serialized behind nor starved by background
    /// transfer streams.
    pub fn new_high_priority(device: &Device) -> Result<Self, ExecutionError> {
        Self::with_stream(device, Stream::new_high_priority(device.context()).map_err(submission)?)
    }

    fn with_stream(device: &Device, stream: Arc<Stream>) -> Result<Self, ExecutionError> {
        if !device.context().driver.enqueue.stream_values() {
            return Err(ExecutionError::SubmissionFailed(PREDATES_STREAM_VALUES.into()));
        }
        Ok(Self {
            device: device.clone(),
            stream,
            done: std::mem::ManuallyDrop::new(HostWord::new(device)?),
            faulted: AtomicBool::new(false),
            state: std::sync::Mutex::new(QueueState {
                fault: None,
                queued: 0,
                pending_waits: VecDeque::new(),
            }),
        })
    }

    /// Queue `items` in order, then the completion word's raise to `value`
    /// (its low 32 bits, compared cyclically by [`Self::completed`]) once
    /// they and every batch queued before have landed. A batch that is
    /// invalid (a run between host memory or outside its buffers, a signal
    /// outside its buffer or unaligned), or one offered to a faulted queue,
    /// is refused before anything is queued; once queuing begins, a driver
    /// call that fails faults the queue ([`Self::completed`]) and returns
    /// `Err` immediately so callers never observe a successful ticket or an
    /// unrecorded event. The caller keeps every run's bytes untouched until
    /// the batch is complete or the faulted stream has drained.
    pub fn copy(&self, items: &[TransferItem<'_>], value: u32) -> Result<(), CopyError> {
        self.copy_after_events(items, value, &[], false).map(|_| ())
    }

    /// [`Self::copy`], also recording a device-only pooled CUDA [`Event`] on the
    /// transfer stream right after the batch's copies so a compute
    /// [`crate::direct::DirectBatch::follow_event`] can wait on it via
    /// `cuStreamWaitEvent` with zero host round-trip, zero `cuStreamWaitValue32`,
    /// and zero per-batch `cuEventCreate`/`cuEventDestroy_v2`.
    pub fn copy_event(&self, items: &[TransferItem<'_>], value: u32) -> Result<Arc<PooledEvent>, CopyError> {
        self.copy_after_events(items, value, &[], true)
            .map(|event| event.expect("copy_after_events with record_event=true returns an event"))
    }

    /// Drain completed entries from `state.pending_waits`; callers drop the
    /// returned vec OUTSIDE `self.state` to avoid nesting `EventPool` locks.
    fn take_completed_waits(&self, state: &mut QueueState) -> Vec<PendingWait> {
        let mut drained = Vec::new();
        let done_word = self.done.load();
        while let Some(front) = state.pending_waits.front() {
            let complete = match &front.done {
                WaitDone::Batch(value) => (done_word.wrapping_sub(*value) as i32) >= 0,
                WaitDone::Event(ev) => ev.query().unwrap_or(false),
            };
            if complete {
                if let Some(item) = state.pending_waits.pop_front() {
                    drained.push(item);
                }
            } else {
                break;
            }
        }
        drained
    }

    /// [`Self::copy`], first ordering the transfer stream after every device
    /// [`PooledEvent`] in `wait_events` via `cuStreamWaitEvent` (e.g., `Compute ->
    /// Transfer` synchronization) and optionally recording a pooled completion
    /// [`PooledEvent`].
    ///
    /// Retains clones of `wait_events` until batch `value` completes on this
    /// transfer stream so `EventPool` cannot recycle and re-record them while
    /// `cuStreamWaitEvent` is still pending.
    pub fn copy_after_events(
        &self,
        items: &[TransferItem<'_>],
        value: u32,
        wait_events: &[Arc<PooledEvent>],
        record_event: bool,
    ) -> Result<Option<Arc<PooledEvent>>, CopyError> {
        let checked = items
            .iter()
            .map(Self::check)
            .collect::<Result<Vec<_>, _>>()
            .map_err(CopyError::RefusedBeforeIssue)?;
        let event = if record_event {
            Some(Arc::new(
                self.device
                    .event_pool()
                    .acquire_stream_sync(self.device.context())
                    .map_err(submission)
                    .map_err(CopyError::RefusedBeforeIssue)?,
            ))
        } else {
            None
        };
        let mut faulted_now = false;
        let mut failure = None;
        let drained_waits = {
            let mut state = self.state.lock().expect("transfer queue lock is never poisoned");
            let drained = self.take_completed_waits(&mut state);
            if let Some(reason) = state.fault.clone() {
                drop(state);
                drop(drained);
                return Err(CopyError::RefusedBeforeIssue(ExecutionError::SubmissionFailed(format!(
                    "the transfer queue faulted: {reason}"
                ))));
            }
            let mut enqueued_waits = Vec::with_capacity(wait_events.len());
            let wait_result = if wait_events.is_empty() {
                Ok(())
            } else {
                let context = self.device.context();
                context.enter().and_then(|_current| {
                    for ev in wait_events {
                        // SAFETY: both `self.stream` and `ev` belong to `context`
                        // and `ev` was recorded before publishing.
                        let status = unsafe { context.enqueue().stream_wait_event(self.stream.raw(), ev.raw()) };
                        context.driver.check(status, "cuStreamWaitEvent (transfer wait)")?;
                        enqueued_waits.push(Arc::clone(ev));
                    }
                    Ok(())
                })
            };
            let queued = wait_result
                .and_then(|()| self.queue(&checked, value))
                .and_then(|()| {
                    if let Some(ev) = &event {
                        ev.record(&self.stream)?;
                    }
                    Ok(())
                })
                .map_err(|e| self.device.classify_submission(e))
                .and_then(|()| {
                    self.stream
                        .flush_submission()
                        .map_err(|e| self.device.classify_submission(e))
                });
            if !enqueued_waits.is_empty() {
                state.pending_waits.push_back(PendingWait {
                    done: WaitDone::Batch(value),
                    _events: enqueued_waits,
                });
            }
            match queued {
                Ok(()) => {
                    state.queued = value;
                }
                Err(error) => {
                    state.fault = Some(error.to_string());
                    self.faulted.store(true, Ordering::Release);
                    faulted_now = true;
                    failure = Some(error);
                }
            }
            drained
        };
        drop(drained_waits);
        if faulted_now {
            // Its waiters learn the fault now ([`Self::completed`]), with
            // `state` already released and `faulted` published.
            self.done.wake();
        }
        if let Some(error) = failure {
            return Err(CopyError::PossiblyIssued(error));
        }
        Ok(event)
    }

    /// Wait at most `timeout` for batch `value` ([`Self::completed`]).
    ///
    /// Observes the host-mapped completion word (`self.done`) lock-free without
    /// acquiring `self.state` or issuing `cuLaunchHostFunc` (which takes
    /// `libcuda`'s context `pthread_rwlock_wrlock` and would deadlock against a
    /// compute-stream `cuGraphLaunch` parked behind a host-gated `WAIT_VALUE_32`
    /// decode flight).
    pub fn wait(&self, value: u32, timeout: std::time::Duration) -> Result<bool, ExecutionError> {
        let reached = |done: u32| (done.wrapping_sub(value) as i32) >= 0;
        if reached(self.done.load()) || self.faulted() {
            return self.completed(value);
        }
        let deadline = std::time::Instant::now() + timeout;
        let mut spins = 0u32;
        loop {
            if reached(self.done.load()) || self.faulted() {
                return self.completed(value);
            }
            let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return self.completed(value);
            };
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
            } else if spins < 128 {
                std::thread::yield_now();
                spins += 1;
            } else {
                std::thread::sleep(remaining.min(std::time::Duration::from_micros(200)));
            }
        }
    }

    /// Synchronize the transfer stream (`cuStreamSynchronize`), blocking until
    /// every copy queued before this call has landed on the GPU without
    /// creating or destroying any CUDA event handles (`cuEventCreate` /
    /// `cuEventDestroy_v2` take the driver context write-lock and deadlock
    /// against host-gated `WAIT_VALUE_32` graphs on WDDM).
    pub fn synchronize(&self) -> Result<(), ExecutionError> {
        if self.faulted() {
            let state = self.state.lock().expect("transfer queue lock is never poisoned");
            if let Some(reason) = state.fault.as_deref() {
                return Err(ExecutionError::SubmissionFailed(format!(
                    "the transfer queue faulted: {reason}"
                )));
            }
        }
        self.stream.synchronize_direct().map_err(submission)
    }

    /// Run `f` with a [`crate::direct::DirectBatch`] targeting this transfer
    /// queue's underlying CUDA `Stream` while holding `self.state` (ensuring
    /// FIFO ordering with all copies and stream word writes on this queue),
    /// first waiting on `wait_events` via `cuStreamWaitEvent`, then emitting
    /// batch completion signal `value` and optional completion [`Event`] on the
    /// same stream so both `BatchFence` / `wait(value)` and downstream stream
    /// waiters track every kernel launch in the batch. Refuses before issue if
    /// the queue has already faulted.
    pub fn with_direct_batch_signaled<R>(
        &self,
        value: u32,
        wait_events: &[Arc<PooledEvent>],
        record_event: bool,
        f: impl FnOnce(&mut crate::direct::DirectBatch) -> Result<R, ExecutionError>,
    ) -> Result<(R, Option<Arc<PooledEvent>>), CopyError> {
        let event = if record_event {
            Some(Arc::new(
                self.device
                    .event_pool()
                    .acquire_stream_sync(self.device.context())
                    .map_err(submission)
                    .map_err(CopyError::RefusedBeforeIssue)?,
            ))
        } else {
            None
        };
        let mut faulted_now = false;
        let (out, drained_waits) = {
            let mut state = self.state.lock().expect("transfer queue lock is never poisoned");
            let drained = self.take_completed_waits(&mut state);
            if let Some(reason) = state.fault.clone() {
                drop(state);
                drop(drained);
                return Err(CopyError::RefusedBeforeIssue(ExecutionError::SubmissionFailed(format!(
                    "the transfer queue faulted: {reason}"
                ))));
            }
            let mut enqueued_waits = Vec::with_capacity(wait_events.len());
            let wait_res = if wait_events.is_empty() {
                Ok(())
            } else {
                let context = self.device.context();
                context.enter().and_then(|_current| {
                    for ev in wait_events {
                        // SAFETY: both `self.stream` and `ev` belong to `context`
                        // and `ev` was recorded before publishing.
                        let status = unsafe { context.enqueue().stream_wait_event(self.stream.raw(), ev.raw()) };
                        context.driver.check(status, "cuStreamWaitEvent (transfer kernel wait)")?;
                        enqueued_waits.push(Arc::clone(ev));
                    }
                    Ok(())
                })
            };
            if !enqueued_waits.is_empty() {
                state.pending_waits.push_back(PendingWait {
                    done: WaitDone::Batch(value),
                    _events: enqueued_waits,
                });
            }
            let out = if let Err(err) = wait_res {
                let err = submission(err);
                state.fault = Some(err.to_string());
                self.faulted.store(true, Ordering::Release);
                faulted_now = true;
                Err(CopyError::PossiblyIssued(err))
            } else {
                let mut batch = crate::direct::DirectBatch::on_stream(&self.device, self.stream.clone());
                let res = f(&mut batch);
                match res {
                    Ok(out) => {
                        batch.disarm();
                        let signaled = self
                            .queue(&[], value)
                            .and_then(|()| {
                                if let Some(ev) = &event {
                                    ev.record(&self.stream)?;
                                }
                                Ok(())
                            })
                            .and_then(|()| self.stream.flush_submission())
                            .map_err(|e| self.device.classify_submission(e));
                        match signaled {
                            Ok(()) => {
                                state.queued = value;
                                Ok((out, event))
                            }
                            Err(err) => {
                                state.fault = Some(err.to_string());
                                self.faulted.store(true, Ordering::Release);
                                faulted_now = true;
                                Err(CopyError::PossiblyIssued(err))
                            }
                        }
                    }
                    Err(err) => {
                        let _ = batch.abandon();
                        state.fault = Some(err.to_string());
                        self.faulted.store(true, Ordering::Release);
                        faulted_now = true;
                        Err(CopyError::PossiblyIssued(err))
                    }
                }
            };
            (out, drained)
        };
        drop(drained_waits);
        if faulted_now {
            self.done.wake();
        }
        out
    }

    /// Write `value` to mapped/device 32-bit word `device_address` on this
    /// transfer stream in FIFO order behind all previously queued copies
    /// (`cuStreamWriteValue32` + flush). Used to open a `TimelineHost<Gate>`
    /// directly from the GPU copy engine without any host wait on DMA.
    pub fn write_word(&self, device_address: u64, value: u32) -> Result<(), ExecutionError> {
        self.write_word_after_events(device_address, value, &[])
    }

    /// [`Self::write_word`], first ordering this stream after every cross-stream
    /// [`PooledEvent`] in `wait_events` via `cuStreamWaitEvent` (e.g., joined
    /// background `LinkMover` transfers on another copy stream) before writing
    /// `value` to `device_address`.
    pub fn write_word_after_events(
        &self,
        device_address: u64,
        value: u32,
        wait_events: &[Arc<PooledEvent>],
    ) -> Result<(), ExecutionError> {
        let done_event = if wait_events.is_empty() {
            None
        } else {
            Some(
                self.device
                    .event_pool()
                    .acquire_stream_sync(self.device.context())
                    .map_err(submission)?,
            )
        };
        let mut faulted_now = false;
        let mut failure = None;
        let drained_waits = {
            let mut state = self.state.lock().expect("transfer queue lock is never poisoned");
            let drained = self.take_completed_waits(&mut state);
            if let Some(reason) = state.fault.clone() {
                drop(state);
                drop(drained);
                return Err(ExecutionError::SubmissionFailed(format!(
                    "the transfer queue faulted: {reason}"
                )));
            }
            let mut enqueued_waits = Vec::with_capacity(wait_events.len());
            let context = self.device.context();
            let result = context
                .enter()
                .and_then(|_current| {
                    let issue = context.enqueue();
                    for ev in wait_events {
                        // SAFETY: both `self.stream` and `ev` belong to `context`
                        // and `ev` was recorded before publishing.
                        let status = unsafe { issue.stream_wait_event(self.stream.raw(), ev.raw()) };
                        context.driver.check(status, "cuStreamWaitEvent (transfer signal gate wait)")?;
                        enqueued_waits.push(Arc::clone(ev));
                    }
                    let status = unsafe { issue.write_value_32(self.stream.raw(), device_address, value, 0) }
                        .ok_or_else(|| crate::driver::DriverError {
                            operation: "transfer signal gate",
                            code: 0,
                            description: PREDATES_STREAM_VALUES.into(),
                        })?;
                    context.driver.check(status, "transfer signal gate")?;
                    if let Some(ref ev) = done_event {
                        ev.record(&self.stream)?;
                    }
                    Ok(())
                })
                .and_then(|()| self.stream.flush_submission())
                .map_err(|e| self.device.classify_submission(e));
            if !enqueued_waits.is_empty() {
                if let Some(ev) = done_event {
                    state.pending_waits.push_back(PendingWait {
                        done: WaitDone::Event(ev),
                        _events: enqueued_waits,
                    });
                }
            }
            if let Err(error) = result {
                state.fault = Some(error.to_string());
                self.faulted.store(true, Ordering::Release);
                faulted_now = true;
                failure = Some(error);
            }
            drained
        };
        drop(drained_waits);
        if faulted_now {
            self.done.wake();
        }
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(())
    }

    fn faulted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    /// A batch's item as the driver calls that queue it: a signal, or a
    /// run's copy.
    fn check(item: &TransferItem<'_>) -> Result<Checked, ExecutionError> {
        let refused = |why: &str| ExecutionError::SubmissionFailed(why.into());
        let run = match item {
            TransferItem::Run(run) => run,
            TransferItem::Signal { word, offset, value } => {
                if offset % 4 != 0 || offset.checked_add(4).is_none_or(|end| end > word.len()) {
                    return Err(refused("a transfer signal's word lies outside its buffer or is unaligned"));
                }
                return Ok(Checked::Signal { word: word.pointer() + offset, value: *value });
            }
        };
        let within = |buffer: &Buffer, offset: u64| offset.checked_add(run.bytes).is_some_and(|end| end <= buffer.len());
        if !within(run.source, run.source_offset) || !within(run.destination, run.destination_offset) {
            return Err(refused("a transfer run lies outside its buffers"));
        }
        let host = |bytes: u64| usize::try_from(bytes).map_err(|_| refused("a transfer run exceeds the host"));
        let (source_host, destination_host) = (run.source.host_address(), run.destination.host_address());
        if source_host.is_some() && destination_host.is_some() {
            return Err(refused("a transfer run between host memory: the host copies it"));
        }
        let bytes = host(run.bytes)?;
        let (source, destination) = (run.source.pointer() + run.source_offset, run.destination.pointer() + run.destination_offset);
        Ok(match (source_host, destination_host) {
            // SAFETY: within the source's mapped bytes, checked above.
            (Some(mapped), _) => Checked::Upload { source: unsafe { mapped.as_ptr().add(host(run.source_offset)?) }, destination, bytes },
            // SAFETY: within the destination's mapped bytes, checked above.
            (None, Some(mapped)) => {
                Checked::Download { source, destination: unsafe { mapped.as_ptr().add(host(run.destination_offset)?) }, bytes }
            }
            (None, None) => Checked::Within { source, destination, bytes },
        })
    }

    fn queue(&self, steps: &[Checked], value: u32) -> Result<(), crate::driver::DriverError> {
        let context = self.device.context();
        let _current = context.enter()?;
        let issue = context.enqueue();
        let driver = &context.driver;
        let stream = self.stream.raw();
        // The queue's making checked the driver writes stream words.
        let write = |stream, word, value| {
            unsafe { issue.write_value_32(stream, word, value, 0) }.ok_or_else(|| crate::driver::DriverError {
                operation: "transfer signal",
                code: 0,
                description: PREDATES_STREAM_VALUES.into(),
            })
        };
        for step in steps {
            let status = match *step {
                Checked::Upload { bytes: 0, .. } | Checked::Download { bytes: 0, .. } | Checked::Within { bytes: 0, .. } => continue,
                Checked::Upload { source, destination, bytes } => unsafe { issue.upload_async(destination, source.cast(), bytes, stream) },
                Checked::Download { source, destination, bytes } => unsafe {
                    issue.download_async(destination.cast(), source, bytes, stream)
                },
                Checked::Within { source, destination, bytes } => unsafe { issue.memcpy_device_async(destination, source, bytes, stream) },
                // CU_STREAM_WRITE_VALUE_DEFAULT: the write follows the
                // copies before it.
                Checked::Signal { word, value } => write(stream, word, value)?,
            };
            driver.check(status, "transfer copy")?;
        }
        // CU_STREAM_WRITE_VALUE_DEFAULT: the write follows the copies'.
        let status = write(stream, self.done.device_address(), value)?;
        driver.check(status, "transfer completion")
    }

    /// Whether batch `value` (its low 32 bits, compared cyclically) is
    /// complete, or why it never will be: the queue faulted (a driver call
    /// failed while a batch was queued, or a copy faulted, its error the
    /// stream's). A fault is reported once the stream has drained, or once
    /// the context is lost (the stream's query fails): either way no copy of
    /// any batch still writes.
    pub fn completed(&self, value: u32) -> Result<bool, ExecutionError> {
        let reached = || (self.done.load().wrapping_sub(value) as i32) >= 0;
        if !self.faulted() && reached() {
            return Ok(true);
        }
        if !self.stream.query().map_err(submission)? {
            return Ok(false);
        }
        if !self.faulted() && reached() {
            return Ok(true);
        }
        let fault = self.state.lock().expect("transfer queue lock is never poisoned").fault.clone();
        match fault {
            Some(fault) => Err(ExecutionError::SubmissionFailed(format!("the transfer queue faulted: {fault}"))),
            // The stream drained: the word holds the last value it wrote.
            None => Ok(reached()),
        }
    }
}

impl Drop for TransferQueue {
    /// Every queued copy and completion write ends before the word, and the
    /// storage the copies reach, may be freed. Where the stream cannot be
    /// waited for (the context is lost) the word is never freed: a write
    /// may still reach it.
    fn drop(&mut self) {
        if self.stream.synchronize().is_ok() {
            // SAFETY: dropped once, here; the stream writes it no more.
            unsafe { std::mem::ManuallyDrop::drop(&mut self.done) };
        } else if let Ok(mut state) = self.state.lock() {
            // Stream could not be synchronized: quarantine waited events so
            // they are never recycled while a pending `cuStreamWaitEvent` may
            // still reference them.
            std::mem::forget(std::mem::take(&mut state.pending_waits));
        }
    }
}
