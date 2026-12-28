//! The tray icon, the system-wide shortcut that calls Nightperch up, and the guard that
//! keeps one copy running per data folder. Plain Win32 on its own thread.
use crate::app::Msg;
use crate::overlay::{buffered, font, rgb, round, text};
use futures::channel::mpsc::{unbounded, UnboundedSender};
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::Mutex;
use windows_sys::Win32::Foundation::{GetLastError, ERROR_ALREADY_EXISTS, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Dwm::{
    DwmSetWindowAttribute, DWMWA_BORDER_COLOR, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND,
};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Threading::CreateMutexW;
use windows_sys::Win32::UI::Controls::WM_MOUSELEAVE;
use windows_sys::Win32::UI::HiDpi::GetDpiForSystem;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    RegisterHotKey, TrackMouseEvent, UnregisterHotKey, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, MOD_WIN,
    TME_LEAVE, TRACKMOUSEEVENT, VK_DOWN, VK_ESCAPE, VK_RETURN, VK_SPACE, VK_UP,
};
use windows_sys::Win32::UI::Shell::{
    Shell_NotifyIconW, NIF_ICON, NIF_INFO, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::*;
/// The balloon under the pointer was clicked (`shellapi.h`).
const BALLOON_CLICK: u32 = WM_USER + 5;

const TRAY: u32 = WM_APP + 1;
const HOTKEY: u32 = WM_APP + 2;
const SUMMON: u32 = WM_APP + 3;
const NOTICE: u32 = WM_APP + 4;
const HOTKEY_ID: i32 = 1;

/// The shortcuts offered in Settings: (saved value, label).
pub const HOTKEYS: [(&str, &str); 5] = [
    ("ctrl+alt+n", "Ctrl+Alt+N"),
    ("ctrl+shift+space", "Ctrl+Shift+Space"),
    ("alt+shift+space", "Alt+Shift+Space"),
    ("win+shift+n", "Win+Shift+N"),
    ("off", "Off"),
];

#[derive(Clone, Debug)]
pub enum Event {
    Show,
    Voice,
    Summon,
    NewChat,
    Quit,
    Assistant,
    Hotkey(Result<(), String>),
}

static SINK: Mutex<Option<UnboundedSender<Event>>> = Mutex::new(None);
/// Title and words of the next balloon.
static NOTE: Mutex<Option<(String, String)>> = Mutex::new(None);
static EARLY: Mutex<Vec<Event>> = Mutex::new(Vec::new());
static WINDOW: AtomicIsize = AtomicIsize::new(0);
static ICON_UP: AtomicBool = AtomicBool::new(false);
static SPEC: Mutex<String> = Mutex::new(String::new());

/// True once the tray icon is showing, so hiding the window cannot strand the app.
pub fn available() -> bool {
    ICON_UP.load(Ordering::SeqCst)
}

fn send(e: Event) {
    match SINK.lock().unwrap().as_ref() {
        Some(s) => {
            let _ = s.unbounded_send(e);
        }
        None => EARLY.lock().unwrap().push(e),
    }
}

fn events() -> impl futures::Stream<Item = Msg> {
    use futures::StreamExt;
    let (tx, rx) = unbounded();
    for e in EARLY.lock().unwrap().drain(..) {
        let _ = tx.unbounded_send(e);
    }
    *SINK.lock().unwrap() = Some(tx);
    rx.map(Msg::Tray)
}
pub fn subscription() -> iced::Subscription<Msg> {
    iced::Subscription::run(events)
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}
fn put(dst: &mut [u16], s: &str) {
    let room = dst.len() - 1;
    for (d, c) in dst.iter_mut().zip(s.encode_utf16().take(room).chain([0])) {
        *d = c;
    }
}
/// A name that differs for each data folder, so a test copy never answers for the real one.
fn key() -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in crate::data::home().to_string_lossy().to_lowercase().bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}
fn class_name() -> Vec<u16> {
    wide(&format!("NightperchTray-{}", key()))
}

/// Claim this data folder. If another copy already holds it, ask that one to show
/// itself and return false. The handles stay open for the life of the process.
pub fn claim(quietly: bool) -> bool {
    unsafe {
        // the installer looks for this name to ask for the app to be closed first
        CreateMutexW(std::ptr::null(), 0, wide("NightperchRunning").as_ptr());
        let m = CreateMutexW(std::ptr::null(), 0, wide(&format!("Nightperch-{}", key())).as_ptr());
        if m.is_null() || GetLastError() != ERROR_ALREADY_EXISTS {
            return true;
        }
        // a second start at sign-in that was to stay in the tray has nothing to ask for
        if quietly {
            return false;
        }
        // the first copy may still be starting and not have its window yet
        for _ in 0..30 {
            let w = FindWindowW(class_name().as_ptr(), std::ptr::null());
            if !w.is_null() {
                AllowSetForegroundWindow(ASFW_ANY);
                PostMessageW(w, SUMMON, 0, 0);
                break;
            }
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
            k if k.len() == 1 && k.chars().all(|c| c.is_ascii_alphanumeric()) => {
                vk = Some(k.to_ascii_uppercase().as_bytes()[0] as u32)
            }
            _ => return None,
        }
    }
    vk.map(|v| (mods, v))
}

unsafe fn apply_hotkey(w: HWND) {
    UnregisterHotKey(w, HOTKEY_ID);
    let spec = SPEC.lock().unwrap().clone();
    let Some((mods, vk)) = parse(&spec) else {
        send(Event::Hotkey(Ok(())));
        return;
    };
    if RegisterHotKey(w, HOTKEY_ID, mods, vk) != 0 {
        send(Event::Hotkey(Ok(())));
    } else {
        let label = HOTKEYS.iter().find(|h| h.0 == spec).map(|h| h.1).unwrap_or("That shortcut");
        send(Event::Hotkey(Err(format!("{label} is taken by another app. Pick a different shortcut in Settings."))));
    }
}

/// Change the system-wide shortcut.
pub fn set_hotkey(spec: &str) {
    *SPEC.lock().unwrap() = spec.to_string();
    let w = WINDOW.load(Ordering::SeqCst);
    if w != 0 {
        unsafe {
            PostMessageW(w as HWND, HOTKEY, 0, 0);
        }
    }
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
    d.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
    put(&mut d.szTip, "Nightperch");
    d.uCallbackMessage = TRAY;
    // resource 2 is the mark drawn for small sizes (1, the app icon, is unreadable this small)
    d.hIcon = LoadImageW(
        GetModuleHandleW(std::ptr::null()),
        2 as *const u16,
        IMAGE_ICON,
        GetSystemMetrics(SM_CXSMICON),
        GetSystemMetrics(SM_CYSMICON),
        0,
    ) as HICON;
    if d.hIcon.is_null() {
        d.hIcon = LoadIconW(std::ptr::null_mut(), IDI_APPLICATION);
    }

    ICON_UP.store(Shell_NotifyIconW(NIM_ADD, &d) != 0, Ordering::SeqCst);
}

/// A one-off balloon from the tray icon.
pub fn tell(title: &str, body: &str) {
    *NOTE.lock().unwrap() = Some((title.to_string(), body.to_string()));
    notice();
}
pub fn notice() {
    let w = WINDOW.load(Ordering::SeqCst);
    if w != 0 {
        unsafe {
            PostMessageW(w as HWND, NOTICE, 0, 0);
        }
    }
}

pub fn remove_icon() {
    let w = WINDOW.load(Ordering::SeqCst);
    if w != 0 && ICON_UP.swap(false, Ordering::SeqCst) {
        unsafe {
            // empty the tooltip first, so Windows has nothing left on screen to strand
            let mut d = icon_data(w as HWND);
            d.uFlags = NIF_TIP;
            Shell_NotifyIconW(NIM_MODIFY, &d);
            Shell_NotifyIconW(NIM_DELETE, &icon_data(w as HWND));
        }
    }
}

// The right-click menu is our own window, so that it looks like the rest of Nightperch.
/// (action, label); 0 is a dividing line.
const MENU: [(usize, &str); 6] =
    [(1, "Open Nightperch"), (5, "Desktop assistant"), (4, "Start voice"), (2, "New chat"), (0, ""), (3, "Quit")];
static POPUP: AtomicIsize = AtomicIsize::new(0);
static HOVER: AtomicIsize = AtomicIsize::new(-1);

fn px(v: i32) -> i32 {
    unsafe { v * GetDpiForSystem() as i32 / 96 }
}
/// Top and height of each row, and the height of the whole menu.
fn rows() -> (Vec<(i32, i32)>, i32) {
    let mut y = px(6);
    let out = MENU
        .iter()
        .map(|(id, _)| {
            let h = px(if *id == 0 { 11 } else { 34 });
            let top = y;
            y += h;
            (top, h)
        })
        .collect();
    (out, y + px(6))
}
fn row_at(y: i32) -> isize {
    rows()
        .0
        .iter()
        .enumerate()
        .find(|(i, (top, h))| MENU[*i].0 != 0 && y >= *top && y < top + h)
        .map(|(i, _)| i as isize)
        .unwrap_or(-1)
}

unsafe fn paint_menu(dc: HDC, r: RECT) {
    let bg = CreateSolidBrush(rgb(18, 18, 18));
    FillRect(dc, &r, bg);
    DeleteObject(bg as _);
    let plain = font(px(14), 400);
    let hover = HOVER.load(Ordering::SeqCst);
    for (i, ((id, label), (top, h))) in MENU.iter().zip(rows().0).enumerate() {
        if *id == 0 {
            let line = CreateSolidBrush(rgb(48, 48, 48));
            FillRect(
                dc,
                &RECT { left: px(14), top: top + h / 2, right: r.right - px(14), bottom: top + h / 2 + 1 },
                line,
            );
            DeleteObject(line as _);
            continue;
        }
        let at = RECT { left: px(6), top, right: r.right - px(6), bottom: top + h };
        if hover == i as isize {
            let c = rgb(45, 45, 45);
            round(dc, at, px(16), c, c, 1);
        }
        let color = rgb(255, 255, 255);
        text(dc, label, RECT { left: at.left + px(12), ..at }, plain, color, DT_VCENTER | DT_SINGLELINE);
    }
    DeleteObject(plain as _);
}

unsafe fn close_menu() {
    let m = POPUP.swap(0, Ordering::SeqCst);
    if m != 0 {
        DestroyWindow(m as HWND);
    }
}

unsafe fn pick(row: isize) {
    let Some(id) = usize::try_from(row).ok().and_then(|i| MENU.get(i)).map(|m| m.0) else { return };
    close_menu();
    match id {
        1 => send(Event::Show),
        2 => send(Event::NewChat),
        3 => send(Event::Quit),
        4 => send(Event::Voice),
        5 => send(Event::Assistant),
        _ => {}
    }
}

unsafe fn hover(w: HWND, row: isize) {
    if HOVER.swap(row, Ordering::SeqCst) != row {
        InvalidateRect(w, std::ptr::null(), 0);
    }
}

/// The next row that does something, going up or down from the highlighted one.
fn step(from: isize, down: bool) -> isize {
    let n = MENU.len() as isize;
    let mut i = if from < 0 {
        if down {
            -1
        } else {
            n
        }
    } else {
        from
    };
    loop {
        i = (i + if down { 1 } else { -1 }).rem_euclid(n);
        if MENU[i as usize].0 != 0 {
            return i;
        }
    }
}

unsafe extern "system" fn menu_proc(w: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let y = ((lp >> 16) & 0xFFFF) as i16 as i32;
    match msg {
        WM_PAINT => buffered(w, |dc, r| paint_menu(dc, r)),
        WM_MOUSEMOVE => {
            let mut t = TRACKMOUSEEVENT {
                cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                dwFlags: TME_LEAVE,
                hwndTrack: w,
                dwHoverTime: 0,
            };
            TrackMouseEvent(&mut t);
            hover(w, row_at(y));
        }
        WM_MOUSELEAVE => hover(w, -1),
        WM_LBUTTONUP | WM_RBUTTONUP => pick(row_at(y)),
        WM_KEYDOWN => match wp as u16 {
            VK_ESCAPE => close_menu(),
            VK_UP => hover(w, step(HOVER.load(Ordering::SeqCst), false)),
            VK_DOWN => hover(w, step(HOVER.load(Ordering::SeqCst), true)),
            VK_RETURN => pick(HOVER.load(Ordering::SeqCst)),
            _ => {}
        },
        // a click anywhere else puts it away
        WM_ACTIVATE if (wp & 0xFFFF) as u32 == WA_INACTIVE => close_menu(),
        _ => return DefWindowProcW(w, msg, wp, lp),
    }
    0
}

unsafe fn show_menu() {
    close_menu();
    HOVER.store(-1, Ordering::SeqCst);
    let class = wide("NightperchMenu");
    let instance = GetModuleHandleW(std::ptr::null());
    let mut wc: WNDCLASSW = std::mem::zeroed();
    wc.lpfnWndProc = Some(menu_proc);
    wc.hInstance = instance;
    wc.lpszClassName = class.as_ptr();
    wc.hCursor = LoadCursorW(std::ptr::null_mut(), IDC_ARROW);
    RegisterClassW(&wc);
    let mut p = POINT { x: 0, y: 0 };
    GetCursorPos(&mut p);
    let mut screen: MONITORINFO = std::mem::zeroed();
    screen.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
    GetMonitorInfoW(MonitorFromPoint(p, MONITOR_DEFAULTTONEAREST), &mut screen);
    let area = screen.rcWork;
    // up and to the right of the pointer, kept on the screen
    let (width, height) = (px(212), rows().1);
    let x = p.x.min(area.right - width - px(8)).max(area.left);
    let y = (p.y.min(area.bottom) - height).max(area.top);
    let w = CreateWindowExW(
        WS_EX_TOOLWINDOW | WS_EX_TOPMOST,
        class.as_ptr(),
        std::ptr::null(),
        WS_POPUP,
        x,
        y,
        width,
        height,
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        instance,
        std::ptr::null(),
    );
    if w.is_null() {
        return;
    }
    // rounded, with the app's hairline around it (Windows 11; older versions keep square corners)
    let round_corners = DWMWCP_ROUND;
    DwmSetWindowAttribute(w, DWMWA_WINDOW_CORNER_PREFERENCE as u32, &round_corners as *const _ as *const _, 4);
    let edge = rgb(52, 52, 52);
    DwmSetWindowAttribute(w, DWMWA_BORDER_COLOR as u32, &edge as *const _ as *const _, 4);
    POPUP.store(w as isize, Ordering::SeqCst);
    ShowWindow(w, SW_SHOW);
    SetForegroundWindow(w);
}

unsafe extern "system" fn proc(w: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    static TASKBAR_CREATED: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let restarted = *TASKBAR_CREATED.get_or_init(|| RegisterWindowMessageW(wide("TaskbarCreated").as_ptr()));
    match msg {
        TRAY => match lp as u32 {
            WM_LBUTTONUP | WM_LBUTTONDBLCLK | BALLOON_CLICK => send(Event::Show),
            WM_RBUTTONUP | WM_CONTEXTMENU => show_menu(),
            _ => {}
        },
        WM_HOTKEY => send(Event::Summon),
        SUMMON => send(Event::Show),
        HOTKEY => apply_hotkey(w),
        NOTICE => {
            let mut d = icon_data(w);
            d.uFlags = NIF_INFO;
            let (title, body) = NOTE.lock().unwrap().take().unwrap_or_else(|| {
                ("Nightperch is still running".into(), "It's in the system tray. Right-click the icon to quit.".into())
            });
            put(&mut d.szInfoTitle, &title);
            put(&mut d.szInfo, &body);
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
        let w = CreateWindowExW(
            0,
            class.as_ptr(),
            wide("Nightperch").as_ptr(),
            0,
            0,
            0,
            0,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            instance,
            std::ptr::null(),
        );
        if w.is_null() {
            return;
        }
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
