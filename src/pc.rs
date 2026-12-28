//! Using the computer the way a person does: see the screen and what is on it (through Windows
//! accessibility), then click, type and scroll with real input. Every action answers with what the
//! screen looks like afterwards, so the model keeps its eyes open instead of asking again.
use crate::{data, overlay};
use serde_json::Value;
use std::sync::Mutex;
use std::time::Duration;
use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED};
use windows::Win32::UI::Accessibility::*;
use windows_sys::Win32::Foundation::{HWND, LPARAM, POINT, RECT};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

#[derive(Clone)]
struct El {
    rect: RECT,
    role: &'static str,
    name: String,
    value: String,
    password: bool,
}

/// What the last look showed: screenshot pixels map to the screen as `origin + pixel / scale`.
struct View {
    els: Vec<El>,
    ox: i32,
    oy: i32,
    scale: f32,
    window: String,
}
static VIEW: Mutex<View> = Mutex::new(View { els: Vec::new(), ox: 0, oy: 0, scale: 1.0, window: String::new() });
static HIDDEN: Mutex<Vec<isize>> = Mutex::new(Vec::new());

const SHOT_WIDTH: i32 = 1366;
const MAX_ELEMENTS: usize = 140;

// ------------------------------------------------------------------ windows
fn wstr(b: &[u16]) -> String {
    String::from_utf16_lossy(&b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())])
}
/// Read without messaging the window: GetWindowText would ask our own windows to answer, and a
/// helper window on a thread that isn't listening never does, which froze the whole app.
unsafe fn title(w: HWND) -> String {
    let mut b = [0u16; 256];
    InternalGetWindowText(w, b.as_mut_ptr(), 256);
    wstr(&b)
}
unsafe fn pid_of(w: HWND) -> u32 {
    let mut p = 0;
    GetWindowThreadProcessId(w, &mut p);
    p
}
unsafe fn app_of(w: HWND) -> String {
    let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid_of(w));
    if h.is_null() {
        return String::new();
    }
    let mut b = [0u16; 520];
    let mut n = 520;
    let ok = QueryFullProcessImageNameW(h, 0, b.as_mut_ptr(), &mut n);
    windows_sys::Win32::Foundation::CloseHandle(h);
    if ok == 0 {
        return String::new();
    }
    std::path::Path::new(&wstr(&b)).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
}

unsafe extern "system" fn collect(w: HWND, out: LPARAM) -> i32 {
    (*(out as *mut Vec<isize>)).push(w as isize);
    1
}
fn top_windows() -> Vec<HWND> {
    let mut v: Vec<isize> = vec![];
    unsafe {
        EnumWindows(Some(collect), &mut v as *mut _ as LPARAM);
    }
    v.into_iter().map(|w| w as HWND).collect()
}
/// Windows a person would call open: visible, titled, not ours and not a tool window.
fn user_windows() -> Vec<(HWND, String, String)> {
    let me = std::process::id();
    top_windows()
        .into_iter()
        .filter_map(|w| unsafe {
            if IsWindowVisible(w) == 0
                || pid_of(w) == me
                || GetWindowLongW(w, GWL_EXSTYLE) as u32 & WS_EX_TOOLWINDOW != 0
            {
                return None;
            }
            let t = title(w);
            if t.is_empty() || t == "Program Manager" {
                return None;
            }
            Some((w, t, app_of(w)))
        })
        .collect()
}

pub fn list_windows() -> String {
    user_windows().into_iter().map(|(_, t, a)| format!("{a}: {t}")).collect::<Vec<_>>().join("\n")
}

/// Keep Nightperch's own window out of screenshots while it works, or let it back in.
pub fn hide_from_capture(on: bool) {
    let mut hidden = HIDDEN.lock().unwrap();
    unsafe {
        if on {
            let me = std::process::id();
            for w in top_windows() {
                if pid_of(w) == me
                    && title(w) == "Nightperch"
                    && !hidden.contains(&(w as isize))
                    && SetWindowDisplayAffinity(w, WDA_EXCLUDEFROMCAPTURE) != 0
                {
                    hidden.push(w as isize);
                }
            }
        } else {
            for w in hidden.drain(..) {
                SetWindowDisplayAffinity(w as HWND, WDA_NONE);
            }
        }
    }
}

/// The window the work is in: the foreground one, unless that is Nightperch itself.
fn target() -> HWND {
    let f = unsafe { GetForegroundWindow() };
    if !f.is_null() && unsafe { pid_of(f) } != std::process::id() {
        return f;
    }
    user_windows().into_iter().find(|w| unsafe { IsIconic(w.0) } == 0).map(|w| w.0).unwrap_or(f)
}

/// Nightperch gets out of the way before input is sent, or it would receive it.
fn step_aside() {
    unsafe {
        let f = GetForegroundWindow();
        if !f.is_null() && pid_of(f) == std::process::id() {
            ShowWindow(f, SW_MINIMIZE);
            std::thread::sleep(Duration::from_millis(350));
        }
    }
}

fn bring_forward(w: HWND) {
    unsafe {
        if IsIconic(w) != 0 {
            ShowWindow(w, SW_RESTORE);
        }
        // Windows only lets the process that last saw input take the foreground
        key(VK_MENU, false);
        key(VK_MENU, true);
        SetForegroundWindow(w);
    }
    std::thread::sleep(Duration::from_millis(250));
}

pub fn focus_window(want: &str) -> Result<String, String> {
    let w = want.to_lowercase();
    let hit = user_windows()
        .into_iter()
        .find(|(_, t, a)| t.to_lowercase().contains(&w) || a.to_lowercase() == w)
        .ok_or_else(|| format!("no open window matches '{want}'. Open windows:\n{}", list_windows()))?;
    bring_forward(hit.0);
    Ok(format!("{} is in front.", hit.1))
}

// ------------------------------------------------------------------ apps and windows
/// (name, id) of everything in the Start menu, desktop and Store apps alike.
static APPS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

fn start_apps(refresh: bool) -> Vec<(String, String)> {
    let mut apps = APPS.lock().unwrap();
    if apps.is_empty() || refresh {
        use std::os::windows::process::CommandExt;
        let script = "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-StartApps | ForEach-Object { $_.Name + [char]9 + $_.AppID }";
        if let Ok(o) = std::process::Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .creation_flags(0x08000000)
            .output()
        {
            *apps = String::from_utf8_lossy(&o.stdout)
                .lines()
                .filter_map(|l| l.split_once('\t').map(|(a, b)| (a.trim().to_string(), b.trim().to_string())))
                .collect();
        }
    }
    apps.clone()
}

/// Letters and digits only, lower case: how names are compared.
fn norm(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase()
}

/// The Start menu entry a person would mean by `want`.
fn find_app(want: &str, apps: &[(String, String)]) -> Option<(String, String)> {
    let w = norm(want);
    if w.is_empty() {
        return None;
    }
    let words: Vec<String> = want.split_whitespace().map(norm).filter(|x| !x.is_empty()).collect();
    apps.iter()
        .filter_map(|(name, id)| {
            let n = norm(name);
            if ["uninstall", "readme", "help", "website", "documentation"]
                .iter()
                .any(|x| n.contains(x) && !w.contains(x))
            {
                return None;
            }
            let score = if n == w {
                100
            } else if n.starts_with(&w) {
                80
            } else if n.ends_with(&w) {
                70
            } else if words.iter().all(|x| n.contains(x.as_str())) {
                60
            } else if n.len() >= 4 && w.contains(&n) {
                40
            } else {
                return None;
            };
            Some((score, n.len(), name.clone(), id.clone()))
        })
        .max_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)))
        .map(|x| (x.2, x.3))
}

/// Open windows that belong to the app, or carry the title, a person means by `want`.
fn windows_of(want: &str) -> Vec<(HWND, String, String)> {
    let w = norm(want);
    if w.len() < 2 {
        return vec![];
    }
    let folders = w.contains("explorer") || w.contains("folder") || w == "files";
    let open = user_windows();
    let by_app: Vec<_> = open
        .iter()
        .filter(|(_, _, app)| {
            let a = norm(app);
            if a == "explorer" {
                return folders;
            }
            a != "applicationframehost" && a.len() >= 3 && (a == w || a.contains(&w) || w.contains(&a))
        })
        .cloned()
        .collect();
    if !by_app.is_empty() {
        return by_app;
    }
    open.into_iter()
        .filter(|(_, title, app)| w.len() >= 3 && norm(app) != "explorer" && norm(title).contains(&w))
        .collect()
}

fn names(list: &[(HWND, String, String)]) -> String {
    list.iter()
        .map(|(_, t, a)| format!("{a} \"{}\"", t.chars().take(50).collect::<String>()))
        .collect::<Vec<_>>()
        .join(", ")
}
fn open_now() -> String {
    let l = user_windows();
    if l.is_empty() {
        "nothing".into()
    } else {
        names(&l)
    }
}

fn launch(what: &str) -> Result<(), String> {
    let mut c = std::process::Command::new("explorer.exe");
    c.arg(what);
    crate::contain::open_outside(&mut c).map(|_| ()).map_err(|e| format!("could not start it: {e}"))
}

/// Open an app, file, folder or web address, and report what really happened.
pub fn open_app(want: &str) -> Result<String, String> {
    let want = want.trim().trim_matches('"');
    if want.is_empty() {
        return Err("say what to open, e.g. {\"name\":\"steam\"}".into());
    }
    static ADDRESS: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?i)^(https?://\S+|(www\.)?[a-z0-9-]+(\.[a-z0-9-]+)*\.(com|org|net|io|dev|app|ai|co|uk|de|gov|edu|tv|me|gg)(/\S*)?)$").unwrap()
    });
    let before: Vec<isize> = user_windows().iter().map(|w| w.0 as isize).collect();
    let fresh = || user_windows().into_iter().find(|w| !before.contains(&(w.0 as isize)));
    if ADDRESS.is_match(want) {
        let url = if want.to_lowercase().starts_with("http") { want.to_string() } else { format!("https://{want}") };
        launch(&url)?;
        pause(2500);
        if let Some(w) = fresh() {
            bring_forward(w.0);
        }
        return Ok(format!(
            "Opened {url} in the user's browser. Front window: {}. Use look to read the page.",
            front_title()
        ));
    }
    // checked before the path is looked at: a network path can give away a sign-in
    if want.starts_with("\\\\") || want.starts_with("//") {
        return Err("network paths cannot be opened".into());
    }
    let runs = std::path::Path::new(want.trim_end_matches(['.', ' '])).extension().is_some_and(|e| {
        [
            "exe", "com", "bat", "cmd", "ps1", "vbs", "vbe", "js", "jse", "wsf", "wsh", "hta", "scr", "msi", "msp",
            "lnk", "url", "reg", "cpl", "jar", "pif",
        ]
        .contains(&e.to_string_lossy().to_lowercase().as_str())
    });
    if runs && std::path::Path::new(want).exists() {
        return Err(
            "that is a program or script file: open an app by its name, or run the file with run_command".into()
        );
    }
    if std::path::Path::new(want).exists() {
        launch(want)?;
        pause(1500);
        return Ok(format!("Opened {want}. Front window: {}.", front_title()));
    }
    if let Some(w) = windows_of(want).first() {
        bring_forward(w.0);
        return Ok(format!("{want} is already open; it is now in front: \"{}\".", w.1));
    }
    let (name, id) =
        find_app(want, &start_apps(false)).or_else(|| find_app(want, &start_apps(true))).ok_or_else(|| {
            let near: Vec<String> = start_apps(false)
                .into_iter()
                .filter(|a| {
                    norm(want).chars().take(3).collect::<String>().len() == 3
                        && norm(&a.0).contains(&norm(want).chars().take(3).collect::<String>())
                })
                .take(6)
                .map(|a| a.0)
                .collect();
            format!(
                "there is no app called '{want}' on this PC.{} For a website give its address, e.g. youtube.com.",
                if near.is_empty() { String::new() } else { format!(" Similar: {}.", near.join(", ")) }
            )
        })?;
    launch(&format!("shell:AppsFolder\\{id}"))?;
    for _ in 0..60 {
        pause(250);
        let hit = windows_of(&name).into_iter().next().or_else(&fresh);
        if let Some(w) = hit {
            pause(600);
            bring_forward(w.0);
            return Ok(format!("{name} is open: window \"{}\".", unsafe { title(w.0) }));
        }
    }
    Ok(format!("{name} was started but has shown no window after 15 seconds. It may still be loading or sit in the system tray. Do not start it again; tell the user."))
}

/// Close an app's windows the way the close button does, so it can ask to save.
pub fn close_app(want: &str) -> Result<String, String> {
    let hit = windows_of(want.trim().trim_matches('"'));
    if hit.is_empty() {
        return Err(format!("nothing open matches '{want}'. Open now: {}", open_now()));
    }
    for w in &hit {
        unsafe {
            PostMessageW(w.0, WM_CLOSE, 0, 0);
        }
    }
    let left = || {
        hit.iter().filter(|w| unsafe { IsWindow(w.0) != 0 && IsWindowVisible(w.0) != 0 }).cloned().collect::<Vec<_>>()
    };
    for _ in 0..20 {
        if left().is_empty() {
            break;
        }
        pause(250);
    }
    let still = left();
    Ok(if still.is_empty() {
        format!("Closed {}.", names(&hit))
    } else {
        format!("Asked to close, but still open: {}. It is probably asking to save or confirm: use look to read the question, and ask the user what to choose.", names(&still))
    })
}

/// Focus, minimise, maximise or place an app's window.
pub fn window(want: &str, action: &str) -> Result<String, String> {
    let w = windows_of(want)
        .into_iter()
        .next()
        .ok_or_else(|| format!("nothing open matches '{want}'. Open now: {}", open_now()))?;
    unsafe {
        match action {
            "minimize" | "minimise" => {
                ShowWindow(w.0, SW_MINIMIZE);
            }
            "maximize" | "maximise" | "fullscreen" => {
                bring_forward(w.0);
                ShowWindow(w.0, SW_MAXIMIZE);
            }
            "restore" => {
                ShowWindow(w.0, SW_RESTORE);
            }
            "left" | "right" => {
                bring_forward(w.0);
                ShowWindow(w.0, SW_RESTORE);
                let mut a: RECT = std::mem::zeroed();
                SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut a as *mut RECT as *mut _, 0);
                let half = (a.right - a.left) / 2;
                SetWindowPos(
                    w.0,
                    std::ptr::null_mut(),
                    if action == "left" { a.left } else { a.left + half },
                    a.top,
                    half,
                    a.bottom - a.top,
                    SWP_NOZORDER,
                );
            }
            "close" => return close_app(want),
            _ => bring_forward(w.0),
        }
    }
    Ok(format!("Done: {} \"{}\" ({}).", w.2, w.1, if action.is_empty() { "focus" } else { action }))
}

/// Sound, media and desktop controls.
pub fn system(action: &str, amount: f64) -> Result<String, String> {
    let tap = |k: u16| {
        key(k, false);
        key(k, true);
    };
    // one volume key press is 2%
    let steps = (if amount > 0.0 { amount / 2.0 } else { 5.0 }).clamp(1.0, 50.0) as usize;
    match norm(action).as_str() {
        "volumeup" | "louder" => {
            for _ in 0..steps {
                tap(VK_VOLUME_UP)
            }
        }
        "volumedown" | "quieter" => {
            for _ in 0..steps {
                tap(VK_VOLUME_DOWN)
            }
        }
        "mute" | "unmute" => tap(VK_VOLUME_MUTE),
        "playpause" | "play" | "pause" => tap(VK_MEDIA_PLAY_PAUSE),
        "nexttrack" | "next" => tap(VK_MEDIA_NEXT_TRACK),
        "previoustrack" | "previous" => tap(VK_MEDIA_PREV_TRACK),
        "showdesktop" => {
            press("win+d")?;
        }
        "lock" => unsafe {
            windows_sys::Win32::System::Shutdown::LockWorkStation();
        },
        _ => return Err(
            "action is one of volume_up, volume_down, mute, play_pause, next_track, previous_track, show_desktop, lock"
                .into(),
        ),
    }
    Ok(format!("Done: {action}."))
}

fn front_title() -> String {
    let w = target();
    unsafe { format!("\"{}\" ({})", title(w), app_of(w)) }
}

// ------------------------------------------------------------------ seeing
/// Whether the model can be shown pictures. A blind one gets the controls as words only.
static VISION: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
pub fn set_vision(on: bool) {
    VISION.store(on, std::sync::atomic::Ordering::SeqCst);
}
fn role(t: UIA_CONTROLTYPE_ID) -> (&'static str, bool) {
    #[allow(non_upper_case_globals)]
    match t {
        UIA_ButtonControlTypeId => ("button", true),
        UIA_EditControlTypeId => ("edit", true),
        UIA_HyperlinkControlTypeId => ("link", true),
        UIA_CheckBoxControlTypeId => ("checkbox", true),
        UIA_ComboBoxControlTypeId => ("dropdown", true),
        UIA_ListItemControlTypeId => ("item", true),
        UIA_MenuItemControlTypeId => ("menu item", true),
        UIA_RadioButtonControlTypeId => ("radio", true),
        UIA_TabItemControlTypeId => ("tab", true),
        UIA_TreeItemControlTypeId => ("tree item", true),
        UIA_SliderControlTypeId => ("slider", true),
        UIA_SplitButtonControlTypeId => ("button", true),
        UIA_DataItemControlTypeId => ("row", true),
        UIA_DocumentControlTypeId => ("document", false),
        UIA_TextControlTypeId => ("text", false),
        UIA_ImageControlTypeId => ("image", false),
        _ => ("", false),
    }
}

fn elements(w: HWND) -> Result<Vec<El>, String> {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let fail = |e: windows::core::Error| format!("could not read the window's contents: {e}");
        let auto: IUIAutomation = CoCreateInstance(&CUIAutomation8, None, CLSCTX_INPROC_SERVER).map_err(fail)?;
        let root = auto.ElementFromHandle(windows::Win32::Foundation::HWND(w.cast())).map_err(fail)?;
        let cache = auto.CreateCacheRequest().map_err(fail)?;
        cache.AddPattern(UIA_ValuePatternId).map_err(fail)?;
        for p in [
            UIA_NamePropertyId,
            UIA_ControlTypePropertyId,
            UIA_BoundingRectanglePropertyId,
            UIA_IsPasswordPropertyId,
            UIA_IsOffscreenPropertyId,
            UIA_ValueValuePropertyId,
        ] {
            cache.AddProperty(p).map_err(fail)?;
        }
        let all = root
            .FindAllBuildCache(TreeScope_Descendants, &auto.ControlViewCondition().map_err(fail)?, &cache)
            .map_err(fail)?;
        let mut out: Vec<(El, bool)> = vec![];
        for i in 0..all.Length().map_err(fail)?.min(4000) {
            let Ok(e) = all.GetElement(i) else { continue };
            if e.CachedIsOffscreen().is_ok_and(|b| b.as_bool()) {
                continue;
            }
            let Ok(t) = e.CachedControlType() else { continue };
            let (role, acts) = role(t);
            if role.is_empty() {
                continue;
            }
            let Ok(r) = e.CachedBoundingRectangle() else { continue };
            if r.right - r.left < 4 || r.bottom - r.top < 4 {
                continue;
            }
            let name: String = e
                .CachedName()
                .map(|n| n.to_string())
                .unwrap_or_default()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(90)
                .collect();
            let password = e.CachedIsPassword().is_ok_and(|b| b.as_bool());
            let value: String = if password || !matches!(role, "edit" | "dropdown" | "document") {
                String::new()
            } else {
                e.GetCachedPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
                    .and_then(|p| p.CachedValue())
                    .ok()
                    .map(|b| b.to_string().split_whitespace().collect::<Vec<_>>().join(" ").chars().take(60).collect())
                    .unwrap_or_default()
            };
            if name.is_empty() && value.is_empty() && !matches!(role, "edit" | "checkbox" | "dropdown") {
                continue;
            }
            out.push((
                El {
                    rect: RECT { left: r.left, top: r.top, right: r.right, bottom: r.bottom },
                    role,
                    name,
                    value,
                    password,
                },
                acts,
            ));
        }
        // what can be used comes first when the list has to be cut
        if out.len() > MAX_ELEMENTS {
            let mut left = MAX_ELEMENTS.saturating_sub(out.iter().filter(|e| e.1).count());
            out.retain(|e| {
                e.1 || (left > 0 && {
                    left -= 1;
                    true
                })
            });
            out.truncate(MAX_ELEMENTS);
        }
        Ok(out.into_iter().map(|e| e.0).collect())
    }
}

/// The monitor `w` is on, as a JPEG no wider than `SHOT_WIDTH`, and where its pixels are.
fn capture(w: HWND) -> Result<(std::path::PathBuf, i32, i32, f32, i32, i32), String> {
    unsafe {
        let mon = MonitorFromWindow(w, MONITOR_DEFAULTTOPRIMARY);
        let mut mi: MONITORINFO = std::mem::zeroed();
        mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
        if GetMonitorInfoW(mon, &mut mi) == 0 {
            return Err("could not find the screen".into());
        }
        let r = mi.rcMonitor;
        let (sw, sh) = (r.right - r.left, r.bottom - r.top);
        let scale = (SHOT_WIDTH as f32 / sw as f32).min(1.0);
        let (dw, dh) = ((sw as f32 * scale) as i32, (sh as f32 * scale) as i32);
        let screen = GetDC(std::ptr::null_mut());
        let mem = CreateCompatibleDC(screen);
        let bmp = CreateCompatibleBitmap(screen, dw, dh);
        let old = SelectObject(mem, bmp as _);
        SetStretchBltMode(mem, HALFTONE);
        let ok = StretchBlt(mem, 0, 0, dw, dh, screen, r.left, r.top, sw, sh, SRCCOPY | CAPTUREBLT);
        SelectObject(mem, old);
        let mut bi: BITMAPINFO = std::mem::zeroed();
        bi.bmiHeader = BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: dw,
            biHeight: -dh,
            biPlanes: 1,
            biBitCount: 32,
            biCompression: BI_RGB,
            ..std::mem::zeroed()
        };
        let mut bgra = vec![0u8; (dw * dh * 4) as usize];
        let got = GetDIBits(mem, bmp, 0, dh as u32, bgra.as_mut_ptr().cast(), &mut bi, DIB_RGB_COLORS);
        DeleteObject(bmp as _);
        DeleteDC(mem);
        ReleaseDC(std::ptr::null_mut(), screen);
        if ok == 0 || got == 0 {
            return Err("the screen could not be captured (is it locked?)".into());
        }
        let rgb: Vec<u8> = bgra.as_chunks::<4>().0.iter().flat_map(|p| [p[2], p[1], p[0]]).collect();
        let path = data::shots_dir().join(format!("screen-{}-{}.jpg", data::now(), GetTickCount() % 1000));
        let file = std::fs::File::create(&path).map_err(|e| e.to_string())?;
        image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::BufWriter::new(file), 82)
            .encode(&rgb, dw as u32, dh as u32, image::ExtendedColorType::Rgb8)
            .map_err(|e| e.to_string())?;
        Ok((path, r.left, r.top, scale, dw, dh))
    }
}
use windows_sys::Win32::System::SystemInformation::GetTickCount;

/// A picture of the screen the front window is on.
pub fn screenshot() -> Result<std::path::PathBuf, String> {
    prune();
    capture(unsafe { GetForegroundWindow() }).map(|c| c.0)
}

/// Keep the screenshot folder from growing for ever.
fn prune() {
    let Ok(dir) = std::fs::read_dir(data::shots_dir()) else { return };
    let mut shots: Vec<_> =
        dir.flatten().filter(|f| f.file_name().to_string_lossy().starts_with("screen-")).map(|f| f.path()).collect();
    if shots.len() > 60 {
        shots.sort();
        for p in &shots[..shots.len() - 40] {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Screenshot plus a numbered list of what can be used in the front window.
pub fn look() -> Result<String, String> {
    let w = target();
    let mut els = elements(w).unwrap_or_default();
    // browsers only build their accessibility tree once someone asks for it
    if els.len() < 4 {
        std::thread::sleep(Duration::from_millis(600));
        els = elements(w).unwrap_or_default();
    }
    let (path, ox, oy, scale, dw, dh) = capture(w)?;
    prune();
    let (name, app) = unsafe { (title(w), app_of(w)) };
    let sees = VISION.load(std::sync::atomic::Ordering::SeqCst);
    let mut out = if sees {
        format!("Front window: {name} ({app}). Screenshot is {dw}x{dh}; numbers are x,y in it.\n")
    } else {
        format!("Front window: {name} ({app}). Controls in it:\n")
    };
    for (i, e) in els.iter().enumerate().take(if sees { MAX_ELEMENTS } else { 70 }) {
        let at = if sees {
            format!(
                " {},{}",
                (((e.rect.left + e.rect.right) / 2 - ox) as f32 * scale) as i32,
                (((e.rect.top + e.rect.bottom) / 2 - oy) as f32 * scale) as i32
            )
        } else {
            String::new()
        };
        let value = if e.password {
            " (password field)".to_string()
        } else if e.value.is_empty() || e.value == e.name {
            String::new()
        } else {
            format!(" = \"{}\"", e.value)
        };
        out.push_str(&format!("[{}] {} \"{}\"{value}{at}\n", i + 1, e.role, e.name));
    }
    if els.is_empty() {
        out.push_str("(This window exposes no controls.)\n");
    }
    let others: Vec<String> =
        user_windows().into_iter().filter(|o| o.0 != w).take(12).map(|o| o.1.chars().take(50).collect()).collect();
    if !others.is_empty() {
        out.push_str(&format!("Other windows: {}\n", others.join(" | ")));
    }
    if sees {
        out.push_str(&crate::attach::image_marker(&path));
    }
    *VIEW.lock().unwrap() = View { els, ox, oy, scale, window: format!("{name} {app}") };
    Ok(out)
}

// ------------------------------------------------------------------ where
fn num(a: &Value, k: &str) -> Option<f64> {
    a[k].as_f64()
        .or_else(|| a[k].as_str().and_then(|s| s.trim().trim_start_matches('[').trim_end_matches(']').parse().ok()))
}

/// The control whose name a person would mean by `label`, usable ones first.
fn named(label: &str) -> Option<usize> {
    let w = norm(label);
    if w.is_empty() {
        return None;
    }
    let v = VIEW.lock().unwrap();
    v.els
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            let n = norm(&e.name);
            let score = if n == w {
                100
            } else if n.starts_with(&w) {
                70
            } else if n.contains(&w) {
                50
            } else if n.len() >= 4 && w.contains(&n) {
                30
            } else if e.role == "edit"
                && ["box", "field", "bar", "input", "search", "address"].iter().any(|k| w.contains(k))
            {
                20
            } else {
                return None;
            };
            Some((score + if matches!(e.role, "text" | "image" | "document") { 0 } else { 5 }, i + 1))
        })
        .max_by_key(|x| x.0)
        .map(|x| x.1)
}

/// Small models say where in many ways: 9, "9", "[9]", "element 9", "STORE (9)", "506,46",
/// {"x":506,"y":46}, [506,46]. Reduce them all to 'element', 'x' and 'y', or a plain name.
fn tidy(a: &Value) -> Value {
    static NUMBER: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?i)^\s*(?:element|number|no\.?|#)?\s*#?\[?(\d{1,3})\]?\s*$|\[(\d{1,3})\]|\((?:element\s*)?#?(\d{1,3})\)\s*$").unwrap()
    });
    static POINT: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"^\s*[\(\[]?\s*(?:x\s*[:=]\s*)?(\d{1,5})\s*[, ]\s*(?:y\s*[:=]\s*)?(\d{1,5})\s*[\)\]]?\s*$")
            .unwrap()
    });
    let mut a = a.clone();
    if num(&a, "element").is_some() {
        return a;
    }
    for key in ["target", "element", "into", "coordinates", "position", "at", "text_of"] {
        let v = a[key].clone();
        let point = match &v {
            Value::Array(p) if p.len() == 2 => p[0].as_f64().zip(p[1].as_f64()),
            Value::Object(o) => o.get("x").and_then(Value::as_f64).zip(o.get("y").and_then(Value::as_f64)),
            Value::String(s) => POINT.captures(s).and_then(|c| c[1].parse().ok().zip(c[2].parse().ok())),
            _ => None,
        };
        if let Some((x, y)) = point {
            a["x"] = x.into();
            a["y"] = y.into();
            a[key] = Value::Null;
            return a;
        }
        let number = match &v {
            Value::Number(n) => n.as_u64(),
            Value::String(s) => {
                NUMBER.captures(s).and_then(|c| (1..=3).find_map(|i| c.get(i)).and_then(|m| m.as_str().parse().ok()))
            }
            Value::Object(o) => o.get("element").and_then(Value::as_u64),
            _ => None,
        };
        if let Some(n) = number {
            a["element"] = n.into();
            a[key] = Value::Null;
            return a;
        }
    }
    a
}

/// Turn a control given by name ("target", "into", or a non-number "element") into its number.
fn resolve(a: &Value) -> Result<Value, String> {
    let mut a = tidy(a);
    if num(&a, "element").is_some() || (num(&a, "x").is_some() && num(&a, "y").is_some()) {
        return Ok(a);
    }
    let Some(label) = ["target", "into", "element", "text_of", "name"]
        .iter()
        .find_map(|k| a[*k].as_str().filter(|s| !s.trim().is_empty()))
        .map(String::from)
    else {
        return Ok(a);
    };
    // the screen may have changed, or never been looked at
    let n = match named(&label) {
        Some(n) => n,
        None => {
            look()?;
            named(&label).ok_or_else(|| {
                format!("nothing called '{label}' is in the front window. Call look to see what is there.")
            })?
        }
    };
    a["element"] = n.into();
    Ok(a)
}

/// The element or point an action names, as a screen rectangle.
fn place(a: &Value, element: &str, x: &str, y: &str) -> Option<Result<RECT, String>> {
    let v = VIEW.lock().unwrap();
    if let Some(n) = num(a, element) {
        return Some(
            v.els
                .get((n as usize).wrapping_sub(1))
                .map(|e| e.rect)
                .ok_or_else(|| format!("there is no element [{n}]; call look for the current list")),
        );
    }
    let (px, py) = (num(a, x)?, num(a, y)?);
    let (sx, sy) = (v.ox + (px as f32 / v.scale) as i32, v.oy + (py as f32 / v.scale) as i32);
    Some(Ok(RECT { left: sx - 6, top: sy - 6, right: sx + 6, bottom: sy + 6 }))
}
fn centre(r: RECT) -> (i32, i32) {
    ((r.left + r.right) / 2, (r.top + r.bottom) / 2)
}

/// The smallest element under an action's target: what would really be hit.
fn element_at(a: &Value) -> Option<El> {
    if num(a, "element").is_none() {
        if let Some(n) = ["target", "into", "element"].iter().find_map(|k| a[*k].as_str()).and_then(named) {
            return VIEW.lock().unwrap().els.get(n - 1).cloned();
        }
    }
    if let Some(n) = num(a, "element") {
        return VIEW.lock().unwrap().els.get((n as usize).wrapping_sub(1)).cloned();
    }
    let (x, y) = centre(place(a, "element", "x", "y")?.ok()?);
    VIEW.lock()
        .unwrap()
        .els
        .iter()
        .filter(|e| x >= e.rect.left && x < e.rect.right && y >= e.rect.top && y < e.rect.bottom)
        .min_by_key(|e| (e.rect.right - e.rect.left) as i64 * (e.rect.bottom - e.rect.top) as i64)
        .cloned()
}

// ------------------------------------------------------------------ is it risky
fn risk_word(label: &str) -> Option<String> {
    let l = label.to_lowercase();
    [
        "send",
        "delete",
        "remove",
        "pay",
        "buy",
        "purchase",
        "order",
        "checkout",
        "submit",
        "publish",
        "post",
        "transfer",
        "confirm",
        "uninstall",
    ]
    .iter()
    .any(|w| l.split(|c: char| !c.is_alphanumeric()).any(|p| p == *w))
    .then(|| format!("This presses “{label}”."))
}

/// Why an action should wait for the user's yes even when they are not being asked about others:
/// it looks like sending, paying or deleting for good.
pub fn risk(name: &str, a: &Value) -> Option<String> {
    // the same reading of the target as the action itself, or a button could slip past the question
    let a = &if matches!(name, "click" | "type_text") { tidy(a) } else { a.clone() };
    if name == "click" {
        if let Some(l) = a["target"].as_str() {
            if element_at(a).is_none() {
                return risk_word(l);
            }
        }
    }
    static WORDS: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?i)\b(send|delete|remove|erase|discard|pay|buy|purchase|order|checkout|submit|publish|post|transfer|confirm|uninstall|format|sign out|unsubscribe|empty)\b").unwrap()
    });
    static MESSAGING: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?i)(slack|discord|teams|whatsapp|telegram|signal|messenger|messages|outlook|gmail|mail)")
            .unwrap()
    });
    let named = |label: &str| {
        WORDS.is_match(label).then(|| format!("This presses “{}”.", label.chars().take(60).collect::<String>()))
    };
    let chatty = || MESSAGING.is_match(&VIEW.lock().unwrap().window);
    match name {
        "click" => element_at(a).and_then(|e| named(&e.name)),
        "browser_click" => a["element"].is_null().then(|| a["target"].as_str()).flatten().and_then(named),
        "press_keys" => {
            let k = a["keys"].as_str().unwrap_or("").to_lowercase().replace(' ', "");
            if k.contains("shift+delete") || k.contains("shift+del") {
                Some("This deletes for good.".into())
            } else if k.split(',').any(|c| c == "enter" || c == "ctrl+enter") && chatty() {
                Some("Pressing Enter here may send a message.".into())
            } else {
                None
            }
        }
        "type_text" => (a["enter"].as_bool().unwrap_or(false) && chatty()).then(|| "This may send a message.".into()),
        "do_steps" => a["steps"].as_array().into_iter().flatten().find_map(|s| risk(step_tool(s), s)),
        _ => None,
    }
}

// ------------------------------------------------------------------ acting
fn send(input: INPUT) {
    unsafe {
        SendInput(1, &input, std::mem::size_of::<INPUT>() as i32);
    }
}
fn keyboard(vk: u16, scan: u16, flags: u32) -> INPUT {
    INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 { ki: KEYBDINPUT { wVk: vk, wScan: scan, dwFlags: flags, time: 0, dwExtraInfo: 0 } },
    }
}
fn key(vk: u16, up: bool) {
    let extended = matches!(
        vk,
        VK_UP | VK_DOWN | VK_LEFT | VK_RIGHT | VK_HOME | VK_END | VK_PRIOR | VK_NEXT | VK_DELETE | VK_INSERT | VK_LWIN
    );
    send(keyboard(vk, 0, if up { KEYEVENTF_KEYUP } else { 0 } | if extended { KEYEVENTF_EXTENDEDKEY } else { 0 }));
}
fn mouse(flags: u32, data: i32) {
    send(INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT { dx: 0, dy: 0, mouseData: data as u32, dwFlags: flags, time: 0, dwExtraInfo: 0 },
        },
    });
}
fn move_to(x: i32, y: i32) {
    overlay::avoid(x, y);
    overlay::glide(x, y);
    unsafe {
        SetCursorPos(x, y);
    }
    mouse(MOUSEEVENTF_MOVE, 0);
    std::thread::sleep(Duration::from_millis(40));
}
fn pause(ms: u64) {
    std::thread::sleep(Duration::from_millis(ms));
}

/// The person at the desk comes first: wait while they are using the mouse or keyboard.
fn yield_to_user() -> Result<(), String> {
    if overlay::idle_for() >= 900 {
        return Ok(());
    }
    for _ in 0..300 {
        pause(200);
        if overlay::idle_for() >= 1300 {
            return Ok(());
        }
    }
    Err("the user is using the computer; ask them before carrying on".into())
}

fn vk_of(name: &str) -> Option<u16> {
    Some(match name {
        "ctrl" | "control" => VK_CONTROL,
        "shift" => VK_SHIFT,
        "alt" => VK_MENU,
        "win" | "cmd" | "meta" | "super" => VK_LWIN,
        "enter" | "return" => VK_RETURN,
        "tab" => VK_TAB,
        "esc" | "escape" => VK_ESCAPE,
        "space" => VK_SPACE,
        "backspace" => VK_BACK,
        "delete" | "del" => VK_DELETE,
        "insert" => VK_INSERT,
        "home" => VK_HOME,
        "end" => VK_END,
        "pageup" | "pgup" => VK_PRIOR,
        "pagedown" | "pgdn" => VK_NEXT,
        "up" => VK_UP,
        "down" => VK_DOWN,
        "left" => VK_LEFT,
        "right" => VK_RIGHT,
        f if f.len() > 1 && f.starts_with('f') => {
            let n: u16 = f[1..].parse().ok()?;
            if !(1..=24).contains(&n) {
                return None;
            }
            VK_F1 + n - 1
        }
        c if c.chars().count() == 1 => {
            let v = unsafe { VkKeyScanW(c.encode_utf16().next()?) };
            if v == -1 {
                return None;
            }
            (v & 0xFF) as u16
        }
        _ => return None,
    })
}

/// "ctrl+s", or several separated by commas: "ctrl+l, ctrl+c".
fn press(spec: &str) -> Result<(), String> {
    let mut chords = vec![];
    for chord in spec.split(',').map(str::trim).filter(|c| !c.is_empty()) {
        let parts: Vec<&str> =
            if chord == "+" { vec!["+"] } else { chord.split('+').map(str::trim).filter(|p| !p.is_empty()).collect() };
        chords.push(
            parts
                .iter()
                .map(|p| {
                    vk_of(&p.to_lowercase())
                        .ok_or_else(|| format!("unknown key '{p}'. Write keys like ctrl+s, alt+f4, enter, win+r"))
                })
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    if chords.is_empty() {
        return Err("'keys' is required".into());
    }
    for c in chords {
        for &k in &c {
            key(k, false);
        }
        pause(20);
        for &k in c.iter().rev() {
            key(k, true);
        }
        pause(90);
    }
    Ok(())
}

fn type_out(text: &str) {
    for (i, u) in text.replace("\r\n", "\n").encode_utf16().enumerate() {
        match u {
            10 => {
                key(VK_RETURN, false);
                key(VK_RETURN, true);
                pause(15);
            }
            9 => {
                key(VK_TAB, false);
                key(VK_TAB, true);
                pause(15);
            }
            _ => {
                send(keyboard(0, u, KEYEVENTF_UNICODE));
                send(keyboard(0, u, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP));
            }
        }
        if i % 24 == 23 {
            pause(12);
        }
    }
}

fn click_at(r: RECT, right: bool, times: u32) {
    let (x, y) = centre(r);
    move_to(x, y);
    let (down, up) =
        if right { (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP) } else { (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP) };
    for _ in 0..times {
        mouse(down, 0);
        pause(25);
        mouse(up, 0);
        pause(60);
    }
}

fn step_tool(s: &Value) -> &'static str {
    match s["action"].as_str().or_else(|| s["tool"].as_str()).unwrap_or("") {
        "click" => "click",
        "type" | "type_text" => "type_text",
        "key" | "keys" | "press_keys" => "press_keys",
        "scroll" => "scroll",
        "wait" => "wait",
        "drag" => "drag",
        "focus" | "focus_window" => "focus_window",
        _ => "",
    }
}

/// One action, without looking afterwards.
fn act(name: &str, a: &Value) -> Result<String, String> {
    let a = &if matches!(name, "click" | "type_text" | "scroll") { resolve(a)? } else { a.clone() };
    let text = |k: &str| a[k].as_str().unwrap_or("").to_string();
    // only real mouse and keyboard work waits for the user's hands to be still
    if matches!(name, "click" | "type_text" | "press_keys" | "scroll" | "drag") {
        yield_to_user()?;
        step_aside();
    }
    Ok(match name {
        "click" => {
            let r = place(a, "element", "x", "y")
                .ok_or("say what to click, like {\"element\":9} or {\"target\":\"Store\"}")??;
            let double = a["double"].as_bool().unwrap_or(false) || a["double"] == "true";
            click_at(r, text("button") == "right", if double { 2 } else { 1 });
            match element_at(a) {
                Some(e) => format!("Clicked {} \"{}\".", e.role, e.name),
                None => "Clicked.".into(),
            }
        }
        "type_text" => {
            let t = text("text");
            let enter = a["enter"].as_bool().unwrap_or(false) || a["enter"] == "true";
            if t.is_empty() && !enter {
                return Err("'text' is required".into());
            }
            if element_at(a).is_some_and(|e| e.password) {
                return Err("that is a password field: ask the user to type it themselves".into());
            }
            if let Some(r) = place(a, "element", "x", "y") {
                click_at(r?, false, 1);
                pause(80);
            }
            if focused_is_password() {
                return Err("a password field has the keyboard: ask the user to type it themselves".into());
            }
            if a["replace"].as_bool().unwrap_or(false) {
                press("ctrl+a")?;
            }
            type_out(&t);
            if enter {
                pause(60);
                press("enter")?;
            }
            format!("Typed {} characters.", t.chars().count())
        }
        "press_keys" => {
            press(&text("keys"))?;
            "Sent.".into()
        }
        "scroll" => {
            let r = match place(a, "element", "x", "y") {
                Some(r) => r?,
                None => {
                    let mut r: RECT = unsafe { std::mem::zeroed() };
                    unsafe {
                        GetWindowRect(target(), &mut r);
                    }
                    r
                }
            };
            let (x, y) = centre(r);
            move_to(x, y);
            let n = num(a, "amount").unwrap_or(4.0).clamp(1.0, 30.0) as i32;
            let (flag, sign) = match text("direction").as_str() {
                "up" => (MOUSEEVENTF_WHEEL, 1),
                "left" => (MOUSEEVENTF_HWHEEL, -1),
                "right" => (MOUSEEVENTF_HWHEEL, 1),
                _ => (MOUSEEVENTF_WHEEL, -1),
            };
            for _ in 0..n {
                mouse(flag, sign * 120);
                pause(20);
            }
            "Scrolled.".into()
        }
        "drag" => {
            let from =
                place(a, "from", "from_x", "from_y").ok_or("'from' (element) or 'from_x','from_y' is required")??;
            let to = place(a, "to", "to_x", "to_y").ok_or("'to' (element) or 'to_x','to_y' is required")??;
            let ((x0, y0), (x1, y1)) = (centre(from), centre(to));
            move_to(x0, y0);
            mouse(MOUSEEVENTF_LEFTDOWN, 0);
            for i in 1..=14 {
                unsafe {
                    SetCursorPos(x0 + (x1 - x0) * i / 14, y0 + (y1 - y0) * i / 14);
                }
                mouse(MOUSEEVENTF_MOVE, 0);
                pause(14);
            }
            overlay::glide(x1, y1);
            mouse(MOUSEEVENTF_LEFTUP, 0);
            "Dragged.".into()
        }
        "wait" => {
            let s = num(a, "seconds").unwrap_or(2.0).clamp(0.2, 30.0);
            pause((s * 1000.0) as u64);
            format!("Waited {s}s.")
        }
        "focus_window" => focus_window(&text("title"))?,
        other => return Err(format!("unknown action '{other}'")),
    })
}

fn focused_is_password() -> bool {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        CoCreateInstance::<_, IUIAutomation>(&CUIAutomation8, None, CLSCTX_INPROC_SERVER)
            .and_then(|a| a.GetFocusedElement())
            .and_then(|e| e.CurrentIsPassword())
            .is_ok_and(|b| b.as_bool())
    }
}

/// Point something out on the screen without touching it.
fn point(a: &Value) -> Result<String, String> {
    if a["clear"].as_bool().unwrap_or(false) {
        overlay::clear_marks();
        return Ok("Marks cleared.".into());
    }
    let r = place(a, "element", "x", "y").ok_or("say what to point at: 'element' or 'x' and 'y'")??;
    let area = overlay::RECT2 { x: r.left, y: r.top, w: r.right - r.left, h: r.bottom - r.top };
    let (x, y) = centre(r);
    let shape = a["shape"].as_str().unwrap_or("circle");
    overlay::mark(match shape {
        "box" => overlay::Mark::Box(area),
        "arrow" => overlay::Mark::Arrow(x, y),
        _ => overlay::Mark::Circle(area),
    });
    if let Some(n) = a["note"].as_str().filter(|n| !n.trim().is_empty()) {
        overlay::mark(overlay::Mark::Note(r.left, r.bottom + 14, n.chars().take(220).collect()));
    }
    Ok("Marked on the user's screen.".into())
}

fn first<'a>(a: &'a Value, keys: &[&str]) -> &'a str {
    keys.iter().find_map(|k| a[*k].as_str().filter(|s| !s.trim().is_empty())).unwrap_or("")
}

/// Run a computer tool. Blocking: call it off the UI thread.
pub fn run(name: &str, a: &Value) -> Result<String, String> {
    hide_from_capture(true);
    match name {
        "look" => look(),
        "list_windows" => Ok(list_windows()),
        "open_app" => open_app(first(a, &["name", "target", "app", "url", "path", "title", "application"])),
        "close_app" => close_app(first(a, &["name", "title", "target", "app", "window", "application"])),
        "window" => {
            window(first(a, &["name", "title", "target", "app", "window"]), a["action"].as_str().unwrap_or("focus"))
        }
        "system" => system(a["action"].as_str().unwrap_or(""), num(a, "amount").unwrap_or(0.0)),
        "point" => point(a),
        "do_steps" => {
            let steps = a["steps"].as_array().filter(|s| !s.is_empty()).ok_or("'steps' must be a list of actions")?;
            let mut done = vec![];
            for (i, s) in steps.iter().take(20).enumerate() {
                let tool = step_tool(s);
                match act(tool, s) {
                    Ok(m) => {
                        done.push(format!("{}. {m}", i + 1));
                        pause(220);
                    }
                    Err(e) => {
                        done.push(format!("{}. failed: {e}. The later steps were not run.", i + 1));
                        break;
                    }
                }
            }
            Ok(format!("{}\n\n{}", done.join("\n"), look()?))
        }
        _ => {
            let said = act(name, a)?;
            pause(if matches!(name, "click" | "press_keys" | "focus_window") { 550 } else { 250 });
            Ok(format!("{said}\n\n{}", look()?))
        }
    }
}

/// Where the pointer is (used by checks).
#[allow(dead_code)]
pub fn pointer() -> (i32, i32) {
    let mut p = POINT { x: 0, y: 0 };
    unsafe {
        GetCursorPos(&mut p);
    }
    (p.x, p.y)
}

#[cfg(test)]
mod target_tests {
    use serde_json::json;
    #[test]
    fn every_way_of_saying_where() {
        for given in [
            json!(9),
            json!("9"),
            json!("[9]"),
            json!("element 9"),
            json!("#9"),
            json!("STORE (9)"),
            json!("[9] STORE"),
            json!({"element": 9}),
        ] {
            assert_eq!(super::tidy(&json!({"target": given}))["element"], 9, "{given}");
        }
        for given in [
            json!("506,46"),
            json!("506, 46"),
            json!("(506,46)"),
            json!("x=506 y=46"),
            json!([506, 46]),
            json!({"x": 506, "y": 46}),
        ] {
            let a = super::tidy(&json!({"target": given}));
            assert_eq!((a["x"].as_f64(), a["y"].as_f64()), (Some(506.0), Some(46.0)), "{given}");
        }
        for name in ["STORE", "Save 2 files", "Windows 11"] {
            assert_eq!(super::tidy(&json!({"target": name}))["target"], name);
        }
    }
}
