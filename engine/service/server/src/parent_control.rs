use anyhow::Context;
use perchcore_service_contracts::bootstrap_protocol::{IcnParentCommand, IcnParentCommandType};
use std::io::{self, Read};
use tokio::sync::watch;

// Bounded framing on the lifetime thread: malformed input never disables parent-loss protection.
fn read_commands(mut input: impl Read, mut shutdown: impl FnMut()) -> io::Result<()> {
    let mut frame = Vec::with_capacity(256);
    let mut bytes = [0_u8; 64];
    loop {
        let length = match input.read(&mut bytes) {
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if length == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "parent lifetime channel closed",
            ));
        }
        for byte in &bytes[..length] {
            if *byte == b'\n' {
                let command: IcnParentCommand = serde_json::from_slice(&frame).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid parent command")
                })?;
                match command.command_type {
                    IcnParentCommandType::Shutdown => shutdown(),
                }
                frame.clear();
            } else {
                if frame.len() == 256 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "parent command too large",
                    ));
                }
                frame.push(*byte);
            }
        }
    }
}

pub fn install() -> anyhow::Result<watch::Receiver<bool>> {
    #[cfg(unix)]
    anyhow::ensure!(
        unsafe { libc::getpgrp() == libc::getpid() },
        "managed ICN must lead its owned process group"
    );
    let (shutdown, receiver) = watch::channel(false);
    seismic::threads::spawn("icn-parent-channel-watchdog", move || {
        let _ = read_commands(std::io::stdin().lock(), || {
            shutdown.send_replace(true);
        });
        // This path is independent of Tokio and remains armed during orderly shutdown.
        #[cfg(unix)]
        unsafe {
            libc::kill(-libc::getpid(), libc::SIGKILL);
            libc::_exit(91);
        }
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
            TerminateProcess(GetCurrentProcess(), 91);
            std::process::abort();
        }
    })
    .context("cannot start ICN parent-channel watchdog")?;
    Ok(receiver)
}
