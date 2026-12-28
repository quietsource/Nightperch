//! Nothing Nightperch manages outlives it. The app puts itself in a job object at startup, so every
//! process it starts, and everything those start, belongs to the job. Windows ends them all when the
//! last handle to the job closes, which happens however the app ends: quit, crash or forced kill.
use crate::data;
use std::path::PathBuf;
use sysinfo::{ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};
use windows_sys::Win32::System::JobObjects::*;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Creation flag for what belongs to the user and not to Nightperch (a link, a folder window, an app
/// the model was asked to open): it starts outside the job and stays open after the app closes.
pub const OUTSIDE: u32 = 0x0100_0000; // CREATE_BREAKAWAY_FROM_JOB

/// Call once, before anything is started. The handle is never closed: the process ending does that.
pub fn contain() {
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
        if SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            std::ptr::from_ref(&info).cast(),
            std::mem::size_of_val(&info) as u32,
        ) != 0
        {
            AssignProcessToJobObject(job, GetCurrentProcess());
        }
    }
}

/// Start something that is the user's own.
pub fn open_outside(c: &mut std::process::Command) -> std::io::Result<std::process::Child> {
    use std::os::windows::process::CommandExt;
    // a job Nightperch was itself started in may forbid leaving; opening it inside beats not opening it
    c.creation_flags(OUTSIDE).spawn().or_else(|_| c.creation_flags(0).spawn())
}

fn key(p: &std::path::Path) -> String {
    p.to_string_lossy().replace('\\', "/").to_lowercase()
}

/// End anything still running from the folders that hold Nightperch's own programs: left by a version
/// without the job, or by an update. Only one Nightperch runs at a time, so none of it is in use.
pub fn sweep_strays() {
    let mut ours: Vec<PathBuf> = vec![data::runtime_dir(), data::embed_dir()];
    ours.extend(crate::engine::installation().map(|d| d.join("bin")));
    ours.extend(crate::search::bundle());
    let ours: Vec<String> = ours.iter().map(|d| key(d) + "/").collect();
    let mut sys = System::new();
    sys.refresh_processes_specifics(
        ProcessesToUpdate::All,
        true,
        ProcessRefreshKind::new().with_exe(UpdateKind::Always),
    );
    for (pid, p) in sys.processes() {
        if pid.as_u32() == std::process::id() {
            continue;
        }
        if p.exe().is_some_and(|e| {
            let e = key(e);
            ours.iter().any(|d| e.starts_with(d))
        }) {
            p.kill();
        }
    }
}
