//! The tray icon, the system-wide shortcut that calls Nightperch up, and the guard that
//! keeps one copy running per data folder. Plain Win32 on its own thread.
use crate::app::Msg;
use futures::channel::mpsc::{unbounded, UnboundedSender};
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::Mutex;
use windows_sys::Win32::Foundation::{GetLastError, ERROR_ALREADY_EXISTS, HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Threading::CreateMutexW;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{RegisterHotKey, UnregisterHotKey, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, MOD_WIN, VK_SPACE};
use windows_sys::Win32::UI::Shell::{Shell_NotifyIconW, NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW};
use windows_sys::Win32::UI::WindowsAndMessaging::*;
/// The balloon under the pointer was clicked (`shellapi.h`).
const BALLOON_CLICK: u32 = WM_USER + 5;

const TRAY: u32 = WM_APP + 1;
const HOTKEY: u32 = WM_APP + 2;
const SUMMON: u32 = WM_APP + 3;
const NOTICE: u32 = WM_APP + 4;
const HOTKEY_ID: i32 = 1;

/// The shortcuts offered in Settings: (saved value, label).
pub const HOTKEYS: [(&str, &str); 5] = [("ctrl+alt+n", "Ctrl+Alt+N"), ("ctrl+shift+space", "Ctrl+Shift+Space"), ("alt+shift+space", "Alt+Shift+Space"), ("win+shift+n", "Win+Shift+N"), ("off", "Off")];

#[derive(Clone, Debug)]
pub enum Event { Show, Summon, NewChat, Quit, Hotkey(Result<(), String>) }

static SINK: Mutex<Option<UnboundedSender<Event>>> = Mutex::new(None);
static EARLY: Mutex<Vec<Event>> = Mutex::new(Vec::new());
static WINDOW: AtomicIsize = AtomicIsize::new(0);
static ICON_UP: AtomicBool = AtomicBool::new(false);
static SPEC: Mutex<String> = Mutex::new(String::new());

/// True once the tray icon is showing, so hiding the window cannot strand the app.
pub fn available() -> bool { ICON_UP.load(Ordering::SeqCst) }

fn send(e: Event) {
    match SINK.lock().unwrap().as_ref() {
        Some(s) => { let _ = s.unbounded_send(e); }
        None => EARLY.lock().unwrap().push(e),
    }
}

fn events() -> impl futures::Stream<Item = Msg> {
    use futures::StreamExt;
    let (tx, rx) = unbounded();
    for e in EARLY.lock().unwrap().drain(..) { let _ = tx.unbounded_send(e); }
    *SINK.lock().unwrap() = Some(tx);
    rx.map(Msg::Tray)
}
pub fn subscription() -> iced::Subscription<Msg> { iced::Subscription::run(events) }

fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain([0]).collect() }
fn put(dst: &mut [u16], s: &str) {
    let room = dst.len() - 1;
    for (d, c) in dst.iter_mut().zip(s.encode_utf16().take(room).chain([0])) { *d = c; }
}
/// A name that differs for each data folder, so a test copy never answers for the real one.
fn key() -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in crate::data::home().to_string_lossy().to_lowercase().bytes() { h = (h ^ b as u64).wrapping_mul(0x100000001b3); }
    format!("{h:016x}")
}
fn class_name() -> Vec<u16> { wide(&format!("NightperchTray-{}", key())) }

/// Claim this data folder. If another copy already holds it, ask that one to show
/// itself and return false. The handles stay open for the life of the process.
pub fn claim() -> bool {
    unsafe {
        // the installer looks for this name to ask for the app to be closed first
        CreateMutexW(std::ptr::null(), 0, wide("NightperchRunning").as_ptr());
        let m = CreateMutexW(std::ptr::null(), 0, wide(&format!("Nightperch-{}", key())).as_ptr());
        if m.is_null() || GetLastError() != ERROR_ALREADY_EXISTS { return true; }
        // the first copy may still be starting and not have its window yet
        for _ in 0..30 {
            let w = FindWindowW(class_name().as_ptr(), std::ptr::null());
            if !w.is_null() { AllowSetForegroundWindow(ASFW_ANY); PostMessageW(w, SUMMON, 0, 0); break; }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        false
    }
}

fn parse(spec: &str) -> Option<(u32, u32)> {
    let (mut mods, mut vk) = (MOD_NOREPEAT, None);
    for part in spec.split('+') {
        match part {
            "ctrl" => mods |= MOD_CONTROL,
            "alt" => mods |= MOD_ALT,
            "shift" => mods |= MOD_SHIFT,
            "win" => mods |= MOD_WIN,
            "space" => vk = Some(VK_SPACE as u32),
            k if k.len() == 1 && k.chars().all(|c| c.is_ascii_alphanumeric()) => vk = Some(k.to_ascii_uppercase().as_bytes()[0] as u32),
            _ => return None,
        }
    }
    vk.map(|v| (mods, v))
}

unsafe fn apply_hotkey(w: HWND) {
    UnregisterHotKey(w, HOTKEY_ID);
    let spec = SPEC.lock().unwrap().clone();
    let Some((mods, vk)) = parse(&spec) else { send(Event::Hotkey(Ok(()))); return };
    if RegisterHotKey(w, HOTKEY_ID, mods, vk) != 0 { send(Event::Hotkey(Ok(()))); }
    else {
        let label = HOTKEYS.iter().find(|h| h.0 == spec).map(|h| h.1).unwrap_or("That shortcut");
        send(Event::Hotkey(Err(format!("{label} is taken by another app. Pick a different shortcut in Settings."))));
    }
}

/// Change the system-wide shortcut.
pub fn set_hotkey(spec: &str) {
    *SPEC.lock().unwrap() = spec.to_string();
    let w = WINDOW.load(Ordering::SeqCst);
    if w != 0 { unsafe { PostMessageW(w as HWND, HOTKEY, 0, 0); } }
}

unsafe fn icon_data(w: HWND) -> NOTIFYICONDATAW {
    let mut d: NOTIFYICONDATAW = std::mem::zeroed();
    d.cbSize = std::mem::size_of::<NOTIFYICONDATAW>() as u32;
    d.hWnd = w;
    d.uID = 1;
    d
}
unsafe fn add_icon(w: HWND) {
    let mut d = icon_data(w);
    // no hover tooltip: Windows can leave one stranded on the desktop, even after the app has gone
    d.uFlags = NIF_MESSAGE | NIF_ICON;
    d.uCallbackMessage = TRAY;
    // resource 1 is the app icon compiled into the executable
    d.hIcon = LoadImageW(GetModuleHandleW(std::ptr::null()), 1 as *const u16, IMAGE_ICON, GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), 0) as HICON;
    if d.hIcon.is_null() { d.hIcon = LoadIconW(std::ptr::null_mut(), IDI_APPLICATION); }

    ICON_UP.store(Shell_NotifyIconW(NIM_ADD, &d) != 0, Ordering::SeqCst);
}

/// A one-off balloon from the tray icon.
pub fn notice() {
    let w = WINDOW.load(Ordering::SeqCst);
    if w != 0 { unsafe { PostMessageW(w as HWND, NOTICE, 0, 0); } }
}

pub fn remove_icon() {
    let w = WINDOW.load(Ordering::SeqCst);
    if w != 0 && ICON_UP.swap(false, Ordering::SeqCst) { unsafe { Shell_NotifyIconW(NIM_DELETE, &icon_data(w as HWND)); } }
}

unsafe fn show_menu(w: HWND) {
    let m = CreatePopupMenu();
    for (id, label) in [(1, "Open Nightperch"), (2, "New chat"), (0, ""), (3, "Quit")] {
        if id == 0 { AppendMenuW(m, MF_SEPARATOR, 0, std::ptr::null()); }
        else { AppendMenuW(m, MF_STRING, id, wide(label).as_ptr()); }
    }
    SetMenuDefaultItem(m, 1, 0);
    let mut p = POINT { x: 0, y: 0 };
    GetCursorPos(&mut p);
    SetForegroundWindow(w);
    let picked = TrackPopupMenu(m, TPM_RETURNCMD | TPM_RIGHTBUTTON, p.x, p.y, 0, w, std::ptr::null());
    PostMessageW(w, WM_NULL, 0, 0);
    DestroyMenu(m);
    match picked { 1 => send(Event::Show), 2 => send(Event::NewChat), 3 => send(Event::Quit), _ => {} }
}

unsafe extern "system" fn proc(w: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    static TASKBAR_CREATED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let restarted = *TASKBAR_CREATED.get_or_init(|| RegisterWindowMessageW(wide("TaskbarCreated").as_ptr()));
    match msg {
        TRAY => match lp as u32 {
            WM_LBUTTONUP | WM_LBUTTONDBLCLK | BALLOON_CLICK => send(Event::Show),
            WM_RBUTTONUP | WM_CONTEXTMENU => show_menu(w),
            _ => {}
        },
        WM_HOTKEY => send(Event::Summon),
        SUMMON => send(Event::Show),
        HOTKEY => apply_hotkey(w),
        NOTICE => {
            let mut d = icon_data(w);
            d.uFlags = NIF_INFO;
            put(&mut d.szInfoTitle, "Nightperch is still running");
            put(&mut d.szInfo, "It's in the system tray. Right-click the icon to quit.");
            Shell_NotifyIconW(NIM_MODIFY, &d);
        }
        // Explorer restarted and forgot every tray icon
        m if m == restarted && restarted != 0 => add_icon(w),
        _ => return DefWindowProcW(w, msg, wp, lp),
    }
    0
}

/// Put the icon in the tray and register the shortcut.
pub fn start(hotkey: &str) {
    *SPEC.lock().unwrap() = hotkey.to_string();
    std::thread::spawn(|| unsafe {
        let class = class_name();
        let instance = GetModuleHandleW(std::ptr::null());
        let mut wc: WNDCLASSW = std::mem::zeroed();
        wc.lpfnWndProc = Some(proc);
        wc.hInstance = instance;
        wc.lpszClassName = class.as_ptr();
        RegisterClassW(&wc);
        let w = CreateWindowExW(0, class.as_ptr(), wide("Nightperch").as_ptr(), 0, 0, 0, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), instance, std::ptr::null());
        if w.is_null() { return; }
        WINDOW.store(w as isize, Ordering::SeqCst);
        add_icon(w);
        apply_hotkey(w);
        let mut m: MSG = std::mem::zeroed();
        while GetMessageW(&mut m, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&m);
            DispatchMessageW(&m);
        }
    });
}
