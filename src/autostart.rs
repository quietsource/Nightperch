//! Starting Nightperch when the person signs in: with its window, or resting in the tray.
//! The system's own list of start-up programs is what is written to, so it can be seen
//! and switched off there too.

/// Not at all.
pub const OFF: u8 = 0;
/// With the window shown.
pub const WINDOW: u8 = 1;
/// In the tray, with no window until it is asked for.
pub const TRAY: u8 = 2;

/// Given to a copy started at sign-in that should keep its window away.
pub const TRAY_FLAG: &str = "--tray";

/// Was this copy asked to start in the tray?
pub fn in_tray() -> bool {
    std::env::args().skip(1).any(|a| a == TRAY_FLAG)
}

/// Add, change or remove the start-up entry.
pub fn set(mode: u8) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    write((mode != OFF).then(|| exe.to_string_lossy().into_owned()), mode == TRAY)
}

/// The command line saved in the start-up list.
#[cfg(any(windows, test))]
fn command(exe: &str, tray: bool) -> String {
    if tray {
        format!("\"{exe}\" {TRAY_FLAG}")
    } else {
        format!("\"{exe}\"")
    }
}

#[cfg(windows)]
fn write(exe: Option<String>, tray: bool) -> Result<(), String> {
    use windows_sys::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
    use windows_sys::Win32::System::Registry::{RegDeleteKeyValueW, RegSetKeyValueW, HKEY_CURRENT_USER, REG_SZ};
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let key = wide(r"Software\Microsoft\Windows\CurrentVersion\Run");
    // the installer removes this name when Nightperch is uninstalled
    let name = wide("Nightperch");
    let status = match exe {
        Some(exe) => {
            let value = wide(&command(&exe, tray));
            unsafe {
                RegSetKeyValueW(
                    HKEY_CURRENT_USER,
                    key.as_ptr(),
                    name.as_ptr(),
                    REG_SZ,
                    value.as_ptr().cast(),
                    (value.len() * 2) as u32,
                )
            }
        }
        None => match unsafe { RegDeleteKeyValueW(HKEY_CURRENT_USER, key.as_ptr(), name.as_ptr()) } {
            ERROR_FILE_NOT_FOUND => ERROR_SUCCESS,
            s => s,
        },
    };
    if status == ERROR_SUCCESS {
        Ok(())
    } else {
        Err(format!("Windows refused the change (error {status})"))
    }
}

/// Linux desktops read `~/.config/autostart`; macOS reads `~/Library/LaunchAgents`.
#[cfg(not(windows))]
fn write(exe: Option<String>, tray: bool) -> Result<(), String> {
    let home = dirs::home_dir().ok_or("no home folder")?;
    let file = if cfg!(target_os = "macos") {
        home.join("Library/LaunchAgents/app.nightperch.plist")
    } else {
        dirs::config_dir().unwrap_or_else(|| home.join(".config")).join("autostart/nightperch.desktop")
    };
    let Some(exe) = exe else {
        return match std::fs::remove_file(&file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
            _ => Ok(()),
        };
    };
    let body = if cfg!(target_os = "macos") {
        let exe = exe.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
        let flag = if tray { format!("<string>{TRAY_FLAG}</string>") } else { String::new() };
        format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<plist version=\"1.0\"><dict><key>Label</key><string>app.nightperch</string><key>ProgramArguments</key><array><string>{exe}</string>{flag}</array><key>RunAtLoad</key><true/></dict></plist>\n")
    } else {
        let flag = if tray { format!(" {TRAY_FLAG}") } else { String::new() };
        let exe = exe.replace('\\', "\\\\").replace('"', "\\\"");
        format!("[Desktop Entry]\nType=Application\nName=Nightperch\nExec=\"{exe}\"{flag}\n")
    };
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(&file, body).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_with_spaces_stays_one_program() {
        assert_eq!(command(r"C:\My Apps\Nightperch.exe", false), r#""C:\My Apps\Nightperch.exe""#);
        assert_eq!(command(r"C:\My Apps\Nightperch.exe", true), r#""C:\My Apps\Nightperch.exe" --tray"#);
    }
}
