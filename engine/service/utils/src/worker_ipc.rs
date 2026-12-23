//! Dedicated inherited IPC write pipe for spawned worker processes.
//!
//! Binary worker IPC must never share `stdout` (`fd 1` on Unix, `STD_OUTPUT_HANDLE` on Windows):
//! injected DLLs, overlay hooks, implicit Vulkan layers, GPU drivers, or C/C++ libraries may
//! write arbitrary text to `stdout` before or during `main()`. Every worker process therefore
//! receives a dedicated inherited write pipe via [`WORKER_IPC_WRITE_ENV`], while its `stdout` is
//! redirected to its diagnostic `stderr` stream at spawn time.

use std::fs::File;
use std::io;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};

/// Environment variable naming the inherited IPC write descriptor (Unix fd) or handle (Windows
/// `HANDLE`) as an unsigned decimal integer.
pub const WORKER_IPC_WRITE_ENV: &str = "PERCHCORE_WORKER_IPC_WRITE";

/// How a spawned worker's diagnostic stream (`stderr` plus redirected `stdout`) is wired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerDiagnostics {
    /// Capture worker `stderr` (and redirected `stdout`) in a pipe returned to the host.
    Piped,
    /// Forward worker `stderr` (and redirected `stdout`) to this process's `stderr`.
    Inherited,
}

/// Platform child process handle owned by the host.
#[cfg(unix)]
pub type WorkerChildProcess = std::process::Child;

/// Platform child process handle owned by the host.
#[cfg(windows)]
pub type WorkerChildProcess = crate::windows_process::OwnedWindowsChild;

/// A spawned worker child with its dedicated IPC pipes and optional diagnostic pipe.
pub struct SpawnedWorkerChild {
    pub process: WorkerChildProcess,
    pub stdin: File,
    pub ipc_read: File,
    pub stderr: Option<File>,
}

/// Clone a [`Command`]'s executable, arguments, environment edits, and working directory without
/// copying one-shot spawn hooks (so callers holding `&mut Command` can spawn repeatedly).
pub fn clone_command(source: &Command) -> Command {
    let mut cloned = Command::new(source.get_program());
    cloned.args(source.get_args());
    for (key, value) in source.get_envs() {
        match value {
            Some(value) => {
                cloned.env(key, value);
            }
            None => {
                cloned.env_remove(key);
            }
        }
    }
    if let Some(dir) = source.get_current_dir() {
        cloned.current_dir(dir);
    }
    cloned
}

/// Spawn `command` as a worker process with:
/// - `stdin` piped (host -> worker binary frames),
/// - a dedicated inherited IPC write pipe whose numeric fd/handle is passed in
///   [`WORKER_IPC_WRITE_ENV`] (worker -> host binary frames),
/// - `stdout` redirected to `stderr` BEFORE the child executes any code, so foreign writes to
///   `stdout` land in worker diagnostics and can never corrupt IPC framing.
///
/// The parent's copy of the child's IPC write end is closed immediately after spawn so host reads
/// observe clean `EOF` as soon as the worker exits or crashes.
#[cfg(unix)]
pub fn spawn_worker_child(
    mut command: Command,
    diagnostics: WorkerDiagnostics,
) -> io::Result<SpawnedWorkerChild> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
    use std::os::unix::process::CommandExt as _;
    use std::process::Stdio;

    let (parent_ipc_read, child_ipc_write) = cloexec_pipe()?;
    // Keep the dedicated IPC fd strictly above standard streams (0, 1, 2).
    let child_ipc_write = if child_ipc_write.as_raw_fd() <= 2 {
        // SAFETY: `child_ipc_write` is an open fd; F_DUPFD_CLOEXEC allocates an fd >= 3.
        let duplicated =
            unsafe { libc::fcntl(child_ipc_write.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 3) };
        if duplicated < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `duplicated` is a newly allocated owned fd.
        unsafe { OwnedFd::from_raw_fd(duplicated) }
    } else {
        child_ipc_write
    };

    let raw_write_fd = child_ipc_write.as_raw_fd();
    command
        .env(WORKER_IPC_WRITE_ENV, raw_write_fd.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(match diagnostics {
            WorkerDiagnostics::Piped => Stdio::piped(),
            WorkerDiagnostics::Inherited => Stdio::inherit(),
        });

    let allow_closed_stderr = diagnostics == WorkerDiagnostics::Inherited;
    // SAFETY: only async-signal-safe libc functions (`dup2`, `fcntl`) execute between fork/exec.
    unsafe {
        command.pre_exec(move || {
            // Redirect child stdout (fd 1) to child stderr (fd 2) before exec so any pre-main
            // or runtime stdout write lands in diagnostics rather than touching IPC.
            if libc::dup2(libc::STDERR_FILENO, libc::STDOUT_FILENO) < 0 {
                let error = io::Error::last_os_error();
                if !(allow_closed_stderr && error.raw_os_error() == Some(libc::EBADF)) {
                    return Err(error);
                }
            }
            // Clear FD_CLOEXEC ONLY in this child so concurrent spawns in other parent threads
            // can never inherit `raw_write_fd`.
            if libc::fcntl(raw_write_fd, libc::F_SETFD, 0) < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let mut process = command.spawn()?;
    // Immediately close the parent's copy of the child write end so host reads see EOF on exit.
    drop(child_ipc_write);

    let stdin = process
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("spawned worker missing stdin pipe"))?;
    let stderr = match diagnostics {
        WorkerDiagnostics::Piped => Some(File::from(OwnedFd::from(
            process
                .stderr
                .take()
                .ok_or_else(|| io::Error::other("spawned worker missing stderr pipe"))?,
        ))),
        WorkerDiagnostics::Inherited => None,
    };
    Ok(SpawnedWorkerChild {
        process,
        stdin: File::from(OwnedFd::from(stdin)),
        ipc_read: File::from(parent_ipc_read),
        stderr,
    })
}

#[cfg(unix)]
fn cloexec_pipe() -> io::Result<(std::os::fd::OwnedFd, std::os::fd::OwnedFd)> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
    let mut fds = [0 as libc::c_int; 2];
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `fds` is a valid 2-element array for `pipe2`.
        if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `pipe2` succeeded and returned two newly owned descriptors.
        Ok(unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) })
    }
    #[cfg(not(target_os = "linux"))]
    {
        // SAFETY: `fds` is a valid 2-element array for `pipe`.
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `pipe` succeeded and returned two newly owned descriptors.
        let read = unsafe { OwnedFd::from_raw_fd(fds[0]) };
        let write = unsafe { OwnedFd::from_raw_fd(fds[1]) };
        for fd in [read.as_raw_fd(), write.as_raw_fd()] {
            // SAFETY: `fd` is a newly created open pipe descriptor.
            if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok((read, write))
    }
}

/// Spawn `command` as a contained Windows worker process with a dedicated inherited IPC write
/// pipe and `STD_OUTPUT_HANDLE` redirected to `stderr`.
#[cfg(windows)]
pub fn spawn_worker_child(
    command: Command,
    diagnostics: WorkerDiagnostics,
) -> io::Result<SpawnedWorkerChild> {
    use crate::windows_process::{ChildDiagnostics, OwnedWindowsChild, merge_environment};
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
    let executable = std::path::Path::new(command.get_program());
    let executable = if executable.is_absolute() {
        executable.to_path_buf()
    } else {
        std::path::absolute(executable)?
    };
    let diag = match diagnostics {
        WorkerDiagnostics::Piped => ChildDiagnostics::Piped,
        WorkerDiagnostics::Inherited => ChildDiagnostics::Inherited,
    };
    let spawned = OwnedWindowsChild::spawn_ipc(
        &executable,
        &arguments,
        &environment,
        command.get_current_dir(),
        WORKER_IPC_WRITE_ENV,
        diag,
    )?;
    Ok(SpawnedWorkerChild {
        process: spawned.process,
        stdin: spawned.stdin,
        ipc_read: spawned.ipc_read,
        stderr: spawned.stderr,
    })
}

static IPC_WRITER_CLAIMED: AtomicBool = AtomicBool::new(false);

fn claim_once() -> io::Result<()> {
    if IPC_WRITER_CLAIMED
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "worker IPC write stream was already claimed in this process",
        ));
    }
    Ok(())
}

/// Claim this worker process's dedicated inherited IPC write stream from [`WORKER_IPC_WRITE_ENV`],
/// marking it non-inheritable so grandchildren spawned by the worker cannot keep the pipe open.
///
/// Returns `Ok(None)` if [`WORKER_IPC_WRITE_ENV`] is unset. Returns `Err` if the variable is set
/// to an invalid value, if the OS rejects the descriptor/handle, or if already claimed.
pub fn take_inherited_ipc_writer() -> io::Result<Option<File>> {
    let raw = match std::env::var(WORKER_IPC_WRITE_ENV) {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => return Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{WORKER_IPC_WRITE_ENV} is not valid UTF-8"),
            ));
        }
    };
    claim_once()?;
    adopt_inherited_writer(&raw).map(Some)
}

/// Claim the dedicated inherited IPC write stream if [`WORKER_IPC_WRITE_ENV`] is set; otherwise
/// (for direct standalone stdio invocation) duplicate `stdout` onto a private non-inheritable
/// descriptor/handle and redirect `stdout` to `stderr` before returning.
pub fn take_or_detach_stdout_ipc_writer() -> io::Result<File> {
    if let Some(writer) = take_inherited_ipc_writer()? {
        return Ok(writer);
    }
    claim_once()?;
    detach_stdout_to_stderr()
}

#[cfg(unix)]
fn adopt_inherited_writer(raw: &str) -> io::Result<File> {
    use std::os::fd::{FromRawFd as _, OwnedFd};
    let fd: libc::c_int = raw.parse().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid {WORKER_IPC_WRITE_ENV} file descriptor"),
        )
    })?;
    if fd <= 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{WORKER_IPC_WRITE_ENV} must not be a standard stream fd ({fd})"),
        ));
    }
    // Validate that `fd` is open and mark it FD_CLOEXEC so no grandchild can inherit it.
    // SAFETY: `fcntl(F_SETFD)` validates `fd` and updates only its close-on-exec flag.
    if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` was inherited from the host exclusively for this worker's IPC, validated
    // above, and claimed at most once via `claim_once`.
    Ok(File::from(unsafe { OwnedFd::from_raw_fd(fd) }))
}

#[cfg(unix)]
fn detach_stdout_to_stderr() -> io::Result<File> {
    use std::os::fd::{FromRawFd as _, OwnedFd};
    // SAFETY: duplicates fd 1 onto a fresh non-inheritable fd >= 3.
    let duplicated = unsafe { libc::fcntl(libc::STDOUT_FILENO, libc::F_DUPFD_CLOEXEC, 3) };
    if duplicated < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `duplicated` is a newly allocated owned fd.
    let writer = File::from(unsafe { OwnedFd::from_raw_fd(duplicated) });
    // Redirect fd 1 to fd 2 so subsequent stdout writes go to diagnostics instead of IPC.
    // SAFETY: standard POSIX dup2 of fd 2 onto fd 1.
    if unsafe { libc::dup2(libc::STDERR_FILENO, libc::STDOUT_FILENO) } < 0 {
        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::EBADF) {
            return Err(error);
        }
    }
    Ok(writer)
}

#[cfg(windows)]
fn adopt_inherited_writer(raw: &str) -> io::Result<File> {
    use std::os::windows::io::{FromRawHandle as _, OwnedHandle};
    use windows_sys::Win32::Foundation::{
        HANDLE, HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE, SetHandleInformation,
    };
    let value: usize = raw.parse().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid {WORKER_IPC_WRITE_ENV} handle"),
        )
    })?;
    let handle = value as HANDLE;
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("invalid {WORKER_IPC_WRITE_ENV} handle value"),
        ));
    }
    // Validate `handle` and clear HANDLE_FLAG_INHERIT so no grandchild can inherit it.
    // SAFETY: SetHandleInformation validates `handle` and disables inheritance.
    if unsafe { SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `handle` was inherited from the host exclusively for this worker's IPC, validated
    // above, and claimed at most once via `claim_once`.
    Ok(File::from(unsafe { OwnedHandle::from_raw_handle(handle) }))
}

#[cfg(windows)]
fn detach_stdout_to_stderr() -> io::Result<File> {
    use std::os::windows::io::{AsRawHandle as _, FromRawHandle as _, OwnedHandle};
    use std::ptr::null_mut;
    use windows_sys::Win32::Foundation::{
        DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetStdHandle(n_std_handle: u32, h_handle: HANDLE) -> i32;
    }

    // SAFETY: GetCurrentProcess returns a pseudo-handle.
    let current = unsafe { GetCurrentProcess() };
    let raw_stdout = std::io::stdout().as_raw_handle();
    if raw_stdout.is_null() || raw_stdout == INVALID_HANDLE_VALUE {
        return Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "worker process has no valid stdout handle",
        ));
    }
    let mut duplicated: HANDLE = null_mut();
    // SAFETY: duplicates `raw_stdout` into a fresh non-inheritable handle owned by this process.
    if unsafe {
        DuplicateHandle(
            current,
            raw_stdout,
            current,
            &mut duplicated,
            0,
            0,
            DUPLICATE_SAME_ACCESS,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: DuplicateHandle succeeded and produced a uniquely owned handle.
    let writer = File::from(unsafe { OwnedHandle::from_raw_handle(duplicated) });
    // SAFETY: redirect STD_OUTPUT_HANDLE to STD_ERROR_HANDLE so subsequent stdout writes land in
    // diagnostics rather than the detached IPC pipe.
    let raw_stderr = std::io::stderr().as_raw_handle();
    if !raw_stderr.is_null() && raw_stderr != INVALID_HANDLE_VALUE {
        let _ = unsafe { SetStdHandle(STD_OUTPUT_HANDLE, raw_stderr) };
    }
    Ok(writer)
}
