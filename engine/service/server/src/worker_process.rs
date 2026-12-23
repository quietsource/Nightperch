//! Contained service child processes. Every child runs the service executable with a role
//! subcommand, cannot outlive its owning service, and on Windows is owned by a job object.

use std::path::PathBuf;
use std::process::Command;

use anyhow::Context;

use crate::machine_budget::{Duty, ThreadShare};
use crate::priority;

/// The private subcommands the service executable runs as a contained child.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerRole {
    Inference,
}

impl WorkerRole {
    pub fn subcommand(self) -> &'static str {
        match self {
            Self::Inference => "inference-worker",
        }
    }
}

/// Spawns role children of one service executable.
#[derive(Clone, Debug)]
pub struct WorkerLauncher {
    executable: PathBuf,
}

#[cfg(unix)]
pub type ContainedChild = tokio::process::Child;

#[cfg(windows)]
pub struct ContainedChild {
    // Drop containment before the asynchronous pipe adapters: killing the job closes child
    // pipe ends and releases any pending Tokio blocking I/O, including canceled pool tasks.
    owner: perchcore_service_utils::windows_process::OwnedWindowsChild,
    pub stdin: Option<tokio::process::ChildStdin>,
    pub stdout: Option<tokio::process::ChildStdout>,
    pub stderr: Option<tokio::process::ChildStderr>,
}

/// The process of a [`BlockingChild`]: killing it and waiting for it proves its retirement.
pub type BlockingProcess = perchcore_service_utils::worker_ipc::WorkerChildProcess;

pub type BlockingStdin = std::fs::File;
pub type BlockingIpcRead = std::fs::File;
pub type BlockingStderr = std::fs::File;

/// A contained worker child whose binary IPC stream is a dedicated inherited pipe separate from
/// stdout, and whose stdout is redirected into `stderr` diagnostics.
pub struct BlockingChild {
    pub process: BlockingProcess,
    pub stdin: BlockingStdin,
    pub ipc_read: BlockingIpcRead,
    pub stderr: BlockingStderr,
}

#[cfg(windows)]
impl ContainedChild {
    fn from_owner(
        mut owner: perchcore_service_utils::windows_process::OwnedWindowsChild,
    ) -> anyhow::Result<Self> {
        use std::os::windows::io::OwnedHandle;
        let stdin = tokio::process::ChildStdin::from_std(std::process::ChildStdin::from(
            OwnedHandle::from(
                owner
                    .stdin
                    .take()
                    .context("contained child stdin missing")?,
            ),
        ))?;
        let stdout = tokio::process::ChildStdout::from_std(std::process::ChildStdout::from(
            OwnedHandle::from(
                owner
                    .stdout
                    .take()
                    .context("contained child stdout missing")?,
            ),
        ))?;
        let stderr = tokio::process::ChildStderr::from_std(std::process::ChildStderr::from(
            OwnedHandle::from(
                owner
                    .stderr
                    .take()
                    .context("contained child stderr missing")?,
            ),
        ))?;
        Ok(Self {
            owner,
            stdin: Some(stdin),
            stdout: Some(stdout),
            stderr: Some(stderr),
        })
    }

    pub fn start_kill(&mut self) -> std::io::Result<()> {
        self.owner.start_kill()
    }

    pub async fn wait(&mut self) -> std::io::Result<std::process::ExitStatus> {
        loop {
            if let Some(status) = self.owner.try_retirement()? {
                return Ok(status);
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }
}

impl WorkerLauncher {
    /// Children of the running service executable.
    pub fn current() -> anyhow::Result<Self> {
        Ok(Self {
            executable: std::env::current_exe()
                .context("failed to locate the service executable")?,
        })
    }

    /// The role command, run on `threads` (the child's share of the machine, its
    /// `--threads`) for `duty`, with parent-lifetime protection and child telemetry disabled;
    /// the caller appends the role's own arguments.
    pub fn command(&self, role: WorkerRole, duty: Duty, threads: ThreadShare) -> anyhow::Result<Command> {
        let mut command = Command::new(&self.executable);
        configure_parent_lifetime(&mut command)?;
        let duty_arg = match duty {
            Duty::Serving => "serving",
            Duty::Background => "background",
        };
        command
            .arg(role.subcommand())
            .arg("--threads")
            .arg(threads.get().to_string())
            .arg("--duty")
            .arg(duty_arg)
            .env("PERCHCORE_OTEL", "0")
            // The engine's own reports stay on the stream the service keeps.
            .env("RUST_LOG", "error,perchcore_engine=info,perchcore_executor=info,perchcore_generation=info,perchcore_scheduler=info,seismic_vulkan=warn")
            .env_remove("PERCHCORE_OTEL_ENDPOINT")
            .env_remove("OTEL_EXPORTER_OTLP_ENDPOINT")
            .env_remove("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
            .env_remove("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT")
            .env_remove("RAYON_NUM_THREADS");
        Ok(command)
    }

    /// Spawn `command` (from [`Self::command`]) contained, with piped standard streams.
    pub fn spawn(&self, command: Command) -> anyhow::Result<ContainedChild> {
        #[cfg(unix)]
        {
            use std::process::Stdio;
            tokio::process::Command::from(command)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .context("failed to spawn the contained child")
        }
        #[cfg(windows)]
        {
            ContainedChild::from_owner(self.spawn_owned(command)?)
        }
    }

    /// Spawn `command` (from [`Self::command`]) contained, with a dedicated inherited IPC write
    /// pipe (blocking handles) and stdout redirected to the diagnostic `stderr` pipe.
    pub fn spawn_blocking_io(&self, command: Command) -> anyhow::Result<BlockingChild> {
        self.spawn_blocking_io_with_duty(Duty::Serving, command)
    }

    /// Spawn `command` contained at the OS scheduling priority matching `duty` (normal priority
    /// for [`Duty::Serving`], reduced priority for [`Duty::Background`]).
    pub fn spawn_blocking_io_with_duty(
        &self,
        duty: Duty,
        command: Command,
    ) -> anyhow::Result<BlockingChild> {
        use perchcore_service_utils::worker_ipc::{
            SpawnedWorkerChild, WorkerDiagnostics, spawn_worker_child,
        };
        let SpawnedWorkerChild {
            process,
            stdin,
            ipc_read,
            stderr,
        } = priority::spawn_with_duty(duty, move || {
            spawn_worker_child(command, WorkerDiagnostics::Piped)
        })
        .context("failed to spawn the contained child")?;
        let stderr = stderr.context("contained child stderr missing")?;
        Ok(BlockingChild {
            process,
            stdin,
            ipc_read,
            stderr,
        })
    }

    #[cfg(windows)]
    pub fn spawn_owned(
        &self,
        command: Command,
    ) -> anyhow::Result<perchcore_service_utils::windows_process::OwnedWindowsChild> {
        use perchcore_service_utils::windows_process::{OwnedWindowsChild, merge_environment};
        // This composition constructs only executable, arguments and inherited-environment edits;
        // it never sets opaque std::Command flags or a shell command line.
        let environment = merge_environment(
            std::env::vars_os().collect(),
            command
                .get_envs()
                .map(|(key, value)| (key.to_owned(), value.map(ToOwned::to_owned))),
        )?;
        let arguments = command
            .get_args()
            .map(ToOwned::to_owned)
            .collect::<Vec<_>>();
        OwnedWindowsChild::spawn(
            std::path::Path::new(command.get_program()),
            &arguments,
            &environment,
        )
        .context("failed to acquire the contained child")
    }
}

#[cfg(unix)]
fn core_limit_refused(error: &std::io::Error) -> bool {
    matches!(
        error.raw_os_error(),
        Some(libc::EPERM | libc::EACCES | libc::ENOSYS | libc::EINVAL | libc::EOPNOTSUPP)
    )
}

#[cfg(unix)]
fn configure_parent_lifetime(command: &mut Command) -> anyhow::Result<()> {
    use std::os::unix::process::CommandExt as _;
    let parent = std::process::id() as libc::pid_t;
    command.env("PERCHCORE_ICN_PARENT_PID", parent.to_string());
    // SAFETY: only async-signal-safe libc calls execute between fork and exec.
    unsafe {
        command.pre_exec(move || {
            let limit = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            if libc::setrlimit(libc::RLIMIT_CORE, &limit) != 0 {
                let error = std::io::Error::last_os_error();
                if !core_limit_refused(&error) {
                    return Err(error);
                }
            }
            // Linux PDEATHSIG follows the spawning thread, which may be a temporary
            // blocking-pool thread. The worker's process-parent watchdog owns lifetime.
            if libc::getppid() != parent {
                return Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe));
            }
            Ok(())
        });
    }
    Ok(())
}

#[cfg(windows)]
fn configure_parent_lifetime(command: &mut Command) -> anyhow::Result<()> {
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: GetCurrentProcess returns a borrowed pseudo-handle; it is never closed.
    let creation = unsafe { windows_process_creation(GetCurrentProcess()) }?;
    command.env("PERCHCORE_ICN_PARENT_PID", std::process::id().to_string());
    command.env("PERCHCORE_ICN_PARENT_CREATION", creation.to_string());
    Ok(())
}

#[cfg(windows)]
unsafe fn windows_process_creation(
    handle: windows_sys::Win32::Foundation::HANDLE,
) -> std::io::Result<u64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetProcessTimes;
    let mut created = FILETIME::default();
    let mut exited = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    // SAFETY: the caller retains a query-capable process handle for this invocation.
    if unsafe { GetProcessTimes(handle, &mut created, &mut exited, &mut kernel, &mut user) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok((u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime))
}

/// Both worker roles install protection before telemetry or native backend initialization.
#[cfg(unix)]
pub fn install_parent_watchdog() -> anyhow::Result<()> {
    let parent: libc::pid_t = std::env::var("PERCHCORE_ICN_PARENT_PID")
        .context("native worker has no owning ICN identity")?
        .parse()
        .context("invalid owning ICN identity")?;
    anyhow::ensure!(parent > 1, "invalid owning ICN identity");
    // Preserve the spawning parent's identity across exec; never accept an already-reparented PID.
    anyhow::ensure!(
        unsafe { libc::getppid() } == parent,
        "owning ICN exited during worker startup"
    );
    seismic::threads::spawn("icn-worker-parent-watchdog", move || {
        loop {
            if unsafe { libc::getppid() } != parent {
                unsafe { libc::_exit(91) };
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    })
    .context("cannot start native worker parent watchdog")?;
    Ok(())
}

#[cfg(windows)]
pub fn install_parent_watchdog() -> anyhow::Result<()> {
    use std::os::windows::io::{AsRawHandle as _, FromRawHandle as _, OwnedHandle};
    use windows_sys::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, INFINITE, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        PROCESS_SYNCHRONIZE, TerminateProcess, WaitForSingleObject,
    };
    let parent: u32 = std::env::var("PERCHCORE_ICN_PARENT_PID")
        .context("native worker has no owning ICN identity")?
        .parse()
        .context("invalid owning ICN identity")?;
    let creation: u64 = std::env::var("PERCHCORE_ICN_PARENT_CREATION")
        .context("native worker has no owning ICN creation identity")?
        .parse()
        .context("invalid owning ICN creation identity")?;
    anyhow::ensure!(parent > 0 && creation > 0, "invalid owning ICN identity");
    // SAFETY: acquire only query/synchronization rights, with inheritance disabled.
    let raw = unsafe {
        OpenProcess(
            PROCESS_SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION,
            0,
            parent,
        )
    };
    if raw.is_null() {
        return Err(std::io::Error::last_os_error()).context("cannot observe owning ICN");
    }
    // SAFETY: this successful OpenProcess handle is uniquely owned and CloseHandle-compatible.
    let owner = unsafe { OwnedHandle::from_raw_handle(raw) };
    anyhow::ensure!(
        unsafe { windows_process_creation(owner.as_raw_handle()) }? == creation,
        "owning ICN identity changed during worker startup"
    );
    // SAFETY: owner retains the synchronization handle; zero timeout does not block startup.
    let initial = unsafe { WaitForSingleObject(owner.as_raw_handle(), 0) };
    anyhow::ensure!(
        initial == WAIT_TIMEOUT,
        "owning ICN is not alive during worker startup"
    );
    seismic::threads::spawn("icn-worker-parent-watchdog", move || {
        // SAFETY: the native thread owns the handle for its entire blocking wait.
        let result = unsafe { WaitForSingleObject(owner.as_raw_handle(), INFINITE) };
        if result != WAIT_OBJECT_0 {
            eprintln!("ICN parent observation failed");
        }
        // Both parent loss and observation failure terminate immediately without running
        // CRT/DLL teardown (matching Unix `libc::_exit(91)`), so GPU/driver destructors
        // cannot hang an orphaned worker.
        // SAFETY: GetCurrentProcess returns a pseudo-handle valid for self-termination.
        unsafe {
            TerminateProcess(GetCurrentProcess(), 91);
        }
        std::process::abort();
    })
    .context("cannot start native worker parent watchdog")?;
    Ok(())
}
