//! OS scheduling priority policy for the inference service and its worker processes.
//!
//! `perchcore-inference serve` performs background work (catalog assessment, Hugging Face
//! repository checks, inventory scans) alongside interactive desktop applications and serving
//! workers. It lowers its own scheduling priority at startup (explicitly overriding any
//! inherited elevated priority such as `nice -8` from desktop schedulers like `ananicy-cpp`)
//! while guaranteeing that spawned `Duty::Serving` `inference-worker` subprocesses run at
//! normal foreground priority — even when running as an unprivileged user on Linux where
//! `setpriority` cannot lower a child's `nice` value back down once raised.

use crate::machine_budget::Duty;

/// Configure low background OS scheduling priority for the `perchcore-inference serve` process.
///
/// Must be called on the OS main thread before the service runtime or auxiliary thread pools
/// start, so every thread created by `serve` inherits the background priority while the
/// dedicated normal-priority worker spawner (on Linux) is captured beforehand.
pub fn configure_service() {
    platform::configure_service();
}

/// Apply the service's background priority to the current thread (used after entering the
/// service's main thread on platforms whose QoS class is per-thread).
pub fn apply_current_thread_background() {
    platform::apply_current_thread_background();
}

/// Configure OS scheduling priority inside a spawned `inference-worker` process for `duty`.
pub fn configure_worker(duty: Duty) {
    platform::configure_worker(duty);
}

/// Execute a child-process spawn closure `spawn` at the OS scheduling priority matching `duty`.
///
/// On Linux, `Duty::Serving` spawns run on a dedicated idle thread captured at normal
/// (`nice 0`, `SCHED_OTHER`) priority before `serve` lowers its own priority, so serving
/// workers inherit normal priority even without `CAP_SYS_NICE`.
pub fn spawn_with_duty<R: Send + 'static>(
    duty: Duty,
    spawn: impl FnOnce() -> R + Send + 'static,
) -> R {
    platform::spawn_with_duty(duty, spawn)
}

#[cfg(target_os = "linux")]
mod platform {
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use crate::machine_budget::Duty;

    /// Linux background `nice` value (`+10`): yields cleanly to interactive desktop apps and
    /// normal-priority (`nice 0`) serving workers without starving progress.
    pub(super) const BACKGROUND_NICE: libc::c_int = 10;

    type SpawnJob = Box<dyn FnOnce() + Send + 'static>;

    struct SpawnerQueue {
        jobs: Mutex<Vec<SpawnJob>>,
        wake: Condvar,
    }

    static NORMAL_SPAWNER: OnceLock<Arc<SpawnerQueue>> = OnceLock::new();

    fn current_nice() -> Option<libc::c_int> {
        // SAFETY: `__errno_location` and `getpriority` operate on thread-local errno and the
        // calling thread's scheduling priority.
        unsafe {
            *libc::__errno_location() = 0;
            let value = libc::getpriority(libc::PRIO_PROCESS, 0);
            if value == -1 && *libc::__errno_location() != 0 {
                None
            } else {
                Some(value)
            }
        }
    }

    fn set_thread_nice(nice: libc::c_int) {
        // SAFETY: `setpriority(PRIO_PROCESS, 0, nice)` adjusts only the calling Linux thread's
        // nice value; errors (e.g. insufficient privilege to decrease nice) are non-fatal.
        unsafe {
            let _ = libc::setpriority(libc::PRIO_PROCESS, 0, nice);
        }
    }

    fn set_thread_policy(policy: libc::c_int) {
        let param = libc::sched_param { sched_priority: 0 };
        // SAFETY: `sched_setscheduler(0, policy, &param)` adjusts only the calling Linux thread.
        unsafe {
            let _ = libc::sched_setscheduler(0, policy, &param);
        }
    }

    fn clamp_inherited_negative_nice() {
        if current_nice().is_some_and(|nice| nice < 0) {
            set_thread_nice(0);
        }
    }

    fn lower_current_thread() {
        set_thread_nice(BACKGROUND_NICE);
        set_thread_policy(libc::SCHED_BATCH);
    }

    fn ensure_normal_spawner() {
        let _ = NORMAL_SPAWNER.get_or_init(|| {
            let queue = Arc::new(SpawnerQueue {
                jobs: Mutex::new(Vec::new()),
                wake: Condvar::new(),
            });
            let started = Arc::new((Mutex::new(false), Condvar::new()));
            let worker_queue = Arc::clone(&queue);
            let worker_started = Arc::clone(&started);
            // Spawn while the OS main thread is still at normal (`nice 0`, `SCHED_OTHER`)
            // priority and wait until the thread has entered its loop before lowering main.
            let _ = seismic::threads::spawn("icn-worker-spawner", move || {
                {
                    let (lock, ready) = &*worker_started;
                    let mut flag = lock.lock().expect("spawner startup lock poisoned");
                    *flag = true;
                    ready.notify_all();
                }
                loop {
                    let job = {
                        let mut jobs = worker_queue
                            .jobs
                            .lock()
                            .expect("worker spawner queue lock poisoned");
                        while jobs.is_empty() {
                            jobs = worker_queue
                                .wake
                                .wait(jobs)
                                .expect("worker spawner queue lock poisoned");
                        }
                        jobs.remove(0)
                    };
                    job();
                }
            });
            let (lock, ready) = &*started;
            let mut flag = lock.lock().expect("spawner startup lock poisoned");
            while !*flag {
                flag = ready.wait(flag).expect("spawner startup lock poisoned");
            }
            queue
        });
    }

    pub fn configure_service() {
        clamp_inherited_negative_nice();
        set_thread_policy(libc::SCHED_OTHER);
        ensure_normal_spawner();
        lower_current_thread();
    }

    pub fn apply_current_thread_background() {
        lower_current_thread();
    }

    pub fn configure_worker(duty: Duty) {
        match duty {
            Duty::Serving => {
                set_thread_policy(libc::SCHED_OTHER);
                clamp_inherited_negative_nice();
            }
            Duty::Background => {
                lower_current_thread();
            }
        }
    }

    pub fn spawn_with_duty<R: Send + 'static>(
        duty: Duty,
        spawn: impl FnOnce() -> R + Send + 'static,
    ) -> R {
        let Some(queue) = (duty == Duty::Serving).then(|| NORMAL_SPAWNER.get()).flatten() else {
            return spawn();
        };
        type SpawnOutcome<R> = Option<Result<R, seismic::threads::Panic>>;
        let submitter = seismic::threads::Submitter::here();
        let slot: Arc<(Mutex<SpawnOutcome<R>>, Condvar)> =
            Arc::new((Mutex::new(None), Condvar::new()));
        let slot_tx = Arc::clone(&slot);
        {
            let mut jobs = queue
                .jobs
                .lock()
                .expect("worker spawner queue lock poisoned");
            jobs.push(Box::new(move || {
                let outcome = submitter.run(spawn);
                let (lock, done) = &*slot_tx;
                let mut guard = lock.lock().expect("worker spawner reply lock poisoned");
                *guard = Some(outcome);
                done.notify_one();
            }));
            queue.wake.notify_one();
        }
        let (lock, done) = &*slot;
        let mut guard = lock.lock().expect("worker spawner reply lock poisoned");
        let outcome = loop {
            if let Some(outcome) = guard.take() {
                break outcome;
            }
            guard = done.wait(guard).expect("worker spawner reply lock poisoned");
        };
        match outcome {
            Ok(value) => value,
            Err(panic) => panic.resume(),
        }
    }

}

#[cfg(target_os = "macos")]
mod platform {
    use crate::machine_budget::Duty;

    // `QOS_CLASS_UTILITY` from `<sys/qos.h>`: schedules background assessment on efficiency
    // cores without impacting interactive apps or spawned `inference-worker` subprocesses.
    const QOS_CLASS_UTILITY: libc::c_uint = 0x11;

    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: libc::c_uint, relative_priority: libc::c_int) -> libc::c_int;
    }

    fn set_utility_qos() {
        // SAFETY: adjusts only the calling thread's QoS class.
        unsafe {
            let _ = pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
        }
    }

    pub fn configure_service() {
        // Clamp any inherited negative nice up to 0 without raising nice above 0 (so spawned
        // serving workers keep normal nice=0 on macOS).
        // SAFETY: `getpriority`/`setpriority` operate on the current process's nice value.
        unsafe {
            *libc::__error() = 0;
            let nice = libc::getpriority(libc::PRIO_PROCESS, 0);
            if *libc::__error() == 0 && nice < 0 {
                let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 0);
            }
        }
        set_utility_qos();
    }

    pub fn apply_current_thread_background() {
        set_utility_qos();
    }

    pub fn configure_worker(duty: Duty) {
        if duty == Duty::Background {
            set_utility_qos();
        }
    }

    pub fn spawn_with_duty<R: Send + 'static>(
        _duty: Duty,
        spawn: impl FnOnce() -> R + Send + 'static,
    ) -> R {
        spawn()
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use windows_sys::Win32::System::Threading::{
        BELOW_NORMAL_PRIORITY_CLASS, GetCurrentProcess, NORMAL_PRIORITY_CLASS, SetPriorityClass,
    };

    use crate::machine_budget::Duty;

    fn set_priority_class(class: u32) {
        // SAFETY: `GetCurrentProcess()` returns a borrowed pseudo-handle valid for the calling
        // process; `SetPriorityClass` adjusts only this process's priority class.
        unsafe {
            let _ = SetPriorityClass(GetCurrentProcess(), class);
        }
    }

    pub fn configure_service() {
        set_priority_class(BELOW_NORMAL_PRIORITY_CLASS);
    }

    pub fn apply_current_thread_background() {}

    pub fn configure_worker(duty: Duty) {
        match duty {
            Duty::Serving => set_priority_class(NORMAL_PRIORITY_CLASS),
            Duty::Background => set_priority_class(BELOW_NORMAL_PRIORITY_CLASS),
        }
    }

    pub fn spawn_with_duty<R: Send + 'static>(
        _duty: Duty,
        spawn: impl FnOnce() -> R + Send + 'static,
    ) -> R {
        spawn()
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
mod platform {
    use crate::machine_budget::Duty;

    pub fn configure_service() {}
    pub fn apply_current_thread_background() {}
    pub fn configure_worker(_duty: Duty) {}
    pub fn spawn_with_duty<R: Send + 'static>(
        _duty: Duty,
        spawn: impl FnOnce() -> R + Send + 'static,
    ) -> R {
        spawn()
    }
}
