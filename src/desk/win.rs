//! Everything the desktop features ask of Windows, on one thread of its own: system-wide
//! shortcuts, noticing selections and typing in other apps, reading and writing there, and the
//! small windows they draw (the dictation bar, the highlight dot, the suggestion). Hooks only
//! note that something happened; nothing typed is kept or logged here.
use crate::app::Msg;
use crate::overlay::{buffered, font, rgb, round, text, wide};
use futures::channel::mpsc::{unbounded, UnboundedSender};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED};
use windows::Win32::UI::Accessibility::*;
use windows_sys::Win32::Foundation::{GlobalFree, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Dwm::{
    DwmSetWindowAttribute, DWMWA_BORDER_COLOR, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND,
};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::DataExchange::*;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock, GMEM_MOVEABLE};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows_sys::Win32::UI::HiDpi::GetDpiForSystem;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::*;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

#[derive(Clone, Debug)]
pub enum Event {
    /// The dictation shortcut went down, and whether it is still held a moment later.
    Dictate,
    Held,
    Assistant,
    /// Esc and Enter while dictating.
    Cancel,
    Submit,
    /// The stop or cancel button on the dictation bar.
    BarStop,
    BarCancel,
    /// Something was probably selected, ending at this point.
    Selected(i32, i32),
    DotClick,
    /// A key that edits text was pressed in another app.
    Typed,
    /// The pointer was clicked somewhere.
    Clicked,
    /// Tab while a suggestion was showing, and Ctrl+Right to take just its next word.
    Accept,
    AcceptWord,
    /// Another window came to the front, or focus moved.
    Focused,
    HotkeyTaken(String),
    /// An area was dragged out (or given up on).
    Area(Rect),
    AreaCancel,
}

/// What the person has switched on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Want {
    pub dictate: String,
    pub assistant: String,
    pub highlight: bool,
    pub complete: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bar {
    pub title: String,
    pub line: String,
    /// 0..1
    pub level: u8,
    pub buttons: bool,
    pub size: u8,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

static SINK: Mutex<Option<UnboundedSender<Event>>> = Mutex::new(None);
static WANT: Mutex<Option<Want>> = Mutex::new(None);
static BAR_STATE: Mutex<Option<Bar>> = Mutex::new(None);
/// The suggestion showing, and where the caret is.
static GHOST_STATE: Mutex<Option<(String, Rect, bool)>> = Mutex::new(None);
static DOT_AT: Mutex<(i32, i32)> = Mutex::new((0, 0));
static BUTTONS: Mutex<Vec<(Rect, bool)>> = Mutex::new(Vec::new());
static HOST: AtomicIsize = AtomicIsize::new(0);
static BAR: AtomicIsize = AtomicIsize::new(0);
static DOT: AtomicIsize = AtomicIsize::new(0);
static GHOST: AtomicIsize = AtomicIsize::new(0);
static GHOST_UP: AtomicBool = AtomicBool::new(false);
static ESC_KEYS: AtomicBool = AtomicBool::new(false);
static DOWN_X: AtomicIsize = AtomicIsize::new(0);
static DOWN_Y: AtomicIsize = AtomicIsize::new(0);
static LAST_UP: AtomicU64 = AtomicU64::new(0);
static FRAME: AtomicU32 = AtomicU32::new(0);
static PICK: AtomicIsize = AtomicIsize::new(0);
/// Where the drag began, and where it is now (screen pixels).
static DRAG: Mutex<Option<((i32, i32), (i32, i32))>> = Mutex::new(None);

const APPLY: u32 = WM_APP + 1;
const KEYS: u32 = WM_APP + 2;
const SHOW_DOT: u32 = WM_APP + 3;
const HIDE_DOT: u32 = WM_APP + 4;
const GHOSTS: u32 = WM_APP + 5;
const PICK_AREA: u32 = WM_APP + 6;
const DICTATE: i32 = 10;
const ASSISTANT: i32 = 11;
const ESC: i32 = 12;
const ENTER: i32 = 13;
const KEY: u32 = 0x00FF00FF;

fn emit(e: Event) {
    if let Some(s) = SINK.lock().unwrap().as_ref() {
        let _ = s.unbounded_send(e);
    }
}
fn post(msg: u32) {
    let w = HOST.load(Ordering::SeqCst);
    if w != 0 {
        unsafe {
            PostMessageW(w as HWND, msg, 0, 0);
        }
    }
}
fn events() -> impl futures::Stream<Item = Msg> {
    use futures::StreamExt;
    let (tx, rx) = unbounded();
    *SINK.lock().unwrap() = Some(tx);
    rx.map(|e| Msg::Desk(super::Act::Event(e)))
}
pub fn subscription() -> iced::Subscription<Msg> {
    iced::Subscription::run(events)
}

fn clock() -> u64 {
    static T0: std::sync::LazyLock<Instant> = std::sync::LazyLock::new(Instant::now);
    T0.elapsed().as_millis() as u64 + 10_000
}
pub fn scale() -> f32 {
    unsafe { GetDpiForSystem() as f32 / 96.0 }
}
pub fn work_area(x: i32, y: i32) -> Rect {
    let r = unsafe { area_at(POINT { x, y }) };
    Rect { x: r.left, y: r.top, w: r.right - r.left, h: r.bottom - r.top }
}

/// "ctrl+/" as modifiers and a key.
pub fn parse_hotkey(spec: &str) -> Option<(u32, u32)> {
    let (mut mods, mut vk) = (MOD_NOREPEAT, None);
    for part in spec.split('+') {
        match part {
            "ctrl" => mods |= MOD_CONTROL,
            "alt" => mods |= MOD_ALT,
            "shift" => mods |= MOD_SHIFT,
            "win" => mods |= MOD_WIN,
            "space" => vk = Some(VK_SPACE as u32),
            "/" => vk = Some(VK_OEM_2 as u32),
            "`" => vk = Some(VK_OEM_3 as u32),
            "." => vk = Some(VK_OEM_PERIOD as u32),
            k if k.len() == 1 && k.chars().all(|c| c.is_ascii_alphanumeric()) => {
                vk = Some(k.to_ascii_uppercase().as_bytes()[0] as u32)
            }
            _ => return None,
        }
    }
    vk.map(|v| (mods, v))
}

/// Start the thread (once), then keep shortcuts and hooks matching what is switched on.
pub fn configure(want: Want) {
    {
        let mut w = WANT.lock().unwrap();
        if w.as_ref() == Some(&want) {
            return;
        }
        *w = Some(want);
    }
    static STARTED: AtomicBool = AtomicBool::new(false);
    if !STARTED.swap(true, Ordering::SeqCst) {
        std::thread::spawn(|| unsafe { run() });
    }
    post(KEYS);
}

/// Take Esc and Enter for the dictation in progress, or give them back.
pub fn dictating(on: bool) {
    if ESC_KEYS.swap(on, Ordering::SeqCst) != on {
        post(KEYS);
    }
}

pub fn bar(state: Option<Bar>) {
    let mut cur = BAR_STATE.lock().unwrap();
    if *cur == state {
        return;
    }
    *cur = state;
    drop(cur);
    post(APPLY);
}

pub fn dot(at: Option<(i32, i32)>) {
    match at {
        Some(p) => {
            *DOT_AT.lock().unwrap() = p;
            post(SHOW_DOT)
        }
        None => post(HIDE_DOT),
    }
}

/// Show a suggestion beside the caret, or take it away.
pub fn ghost(s: Option<(String, Rect, bool)>) {
    GHOST_UP.store(s.is_some(), Ordering::SeqCst);
    *GHOST_STATE.lock().unwrap() = s;
    post(GHOSTS);
}

/// Let the person drag out a rectangle of the screen.
pub fn select_area() {
    post(PICK_AREA);
}

fn dragged() -> Option<Rect> {
    let (a, b) = (*DRAG.lock().unwrap())?;
    Some(Rect { x: a.0.min(b.0), y: a.1.min(b.1), w: (a.0 - b.0).abs(), h: (a.1 - b.1).abs() })
}

unsafe fn paint_pick(dc: HDC, r: RECT) {
    let (ox, oy) = (GetSystemMetrics(SM_XVIRTUALSCREEN), GetSystemMetrics(SM_YVIRTUALSCREEN));
    fill(dc, r, rgb(8, 8, 10));
    if let Some(a) = dragged() {
        let edge =
            RECT { left: a.x - ox - 2, top: a.y - oy - 2, right: a.x - ox + a.w + 2, bottom: a.y - oy + a.h + 2 };
        fill(dc, edge, rgb(235, 235, 235));
        fill(
            dc,
            RECT { left: edge.left + 2, top: edge.top + 2, right: edge.right - 2, bottom: edge.bottom - 2 },
            rgb(125, 125, 125),
        );
    }
}

unsafe extern "system" fn pick_proc(w: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let here = || pointer();
    let end = |e: Event| {
        unsafe {
            ReleaseCapture();
            ShowWindow(w, SW_HIDE);
        }
        *DRAG.lock().unwrap() = None;
        emit(e);
    };
    match msg {
        WM_LBUTTONDOWN => {
            SetCapture(w);
            *DRAG.lock().unwrap() = Some((here(), here()));
            InvalidateRect(w, std::ptr::null(), 0);
        }
        WM_MOUSEMOVE => {
            let mut d = DRAG.lock().unwrap();
            if let Some(d) = d.as_mut() {
                d.1 = here();
                InvalidateRect(w, std::ptr::null(), 0);
            }
        }
        WM_LBUTTONUP => {
            let picked = dragged().filter(|a| a.w > 8 && a.h > 8);
            end(picked.map(Event::Area).unwrap_or(Event::AreaCancel));
        }
        WM_RBUTTONUP => end(Event::AreaCancel),
        WM_KEYDOWN if wp as u16 == VK_ESCAPE => end(Event::AreaCancel),
        WM_PAINT => buffered(w, |dc, r| paint_pick(dc, r)),
        _ => return DefWindowProcW(w, msg, wp, lp),
    }
    0
}

/// The dimmed sheet the area is dragged on.
unsafe fn pick_area() {
    let mut w = PICK.load(Ordering::SeqCst) as HWND;
    if w.is_null() {
        let name = wide("NightperchArea");
        let instance = GetModuleHandleW(std::ptr::null());
        let mut wc: WNDCLASSW = std::mem::zeroed();
        wc.lpfnWndProc = Some(pick_proc);
        wc.hInstance = instance;
        wc.lpszClassName = name.as_ptr();
        wc.hCursor = LoadCursorW(std::ptr::null_mut(), IDC_CROSS);
        RegisterClassW(&wc);
        w = CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
            name.as_ptr(),
            name.as_ptr(),
            WS_POPUP,
            0,
            0,
            10,
            10,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            instance,
            std::ptr::null(),
        );
        if w.is_null() {
            emit(Event::AreaCancel);
            return;
        }
        SetLayeredWindowAttributes(w, 0, 110, LWA_ALPHA);
        PICK.store(w as isize, Ordering::SeqCst);
    }
    *DRAG.lock().unwrap() = None;
    SetWindowPos(
        w,
        HWND_TOPMOST,
        GetSystemMetrics(SM_XVIRTUALSCREEN),
        GetSystemMetrics(SM_YVIRTUALSCREEN),
        GetSystemMetrics(SM_CXVIRTUALSCREEN),
        GetSystemMetrics(SM_CYVIRTUALSCREEN),
        SWP_SHOWWINDOW,
    );
    SetForegroundWindow(w);
    InvalidateRect(w, std::ptr::null(), 0);
}

// ---------------------------------------------------------------- hooks

unsafe extern "system" fn key_hook(code: i32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if code >= 0 && (wp as u32 == WM_KEYDOWN || wp as u32 == WM_SYSKEYDOWN) {
        let k = &*(lp as *const KBDLLHOOKSTRUCT);
        if k.flags & LLKHF_INJECTED == 0 {
            let vk = k.vkCode as u16;
            let held = |v: u16| GetAsyncKeyState(v as i32) < 0;
            let chord = held(VK_CONTROL) || held(VK_MENU) || held(VK_LWIN) || held(VK_RWIN);
            if vk == VK_TAB && !chord && !held(VK_SHIFT) && GHOST_UP.swap(false, Ordering::SeqCst) {
                emit(Event::Accept);
                return 1; // the Tab was ours
            }
            let ctrl_only = held(VK_CONTROL) && !held(VK_MENU) && !held(VK_SHIFT);
            if vk == VK_RIGHT && ctrl_only && GHOST_UP.swap(false, Ordering::SeqCst) {
                emit(Event::AcceptWord);
                return 1;
            }
            if vk == VK_ESCAPE && !chord && GHOST_UP.swap(false, Ordering::SeqCst) {
                *GHOST_STATE.lock().unwrap() = None;
                post(GHOSTS);
                emit(Event::Clicked);
                return 1;
            }
            let modifier = matches!(
                vk,
                VK_SHIFT
                    | VK_LSHIFT
                    | VK_RSHIFT
                    | VK_CONTROL
                    | VK_LCONTROL
                    | VK_RCONTROL
                    | VK_MENU
                    | VK_LMENU
                    | VK_RMENU
                    | VK_LWIN
                    | VK_RWIN
                    | VK_CAPITAL
            );
            if !modifier {
                if GHOST_UP.swap(false, Ordering::SeqCst) {
                    post(GHOSTS);
                    *GHOST_STATE.lock().unwrap() = None;
                }
                // shortcuts and arrows are not writing; Enter, Backspace and characters are
                let writing = !chord
                    && (matches!(vk, VK_SPACE | VK_BACK | VK_RETURN | VK_DELETE)
                        || (0x30..=0x5A).contains(&vk)
                        || (0x60..=0x6F).contains(&vk)
                        || (0xBA..=0xE2).contains(&vk));
                emit(if writing { Event::Typed } else { Event::Clicked });
            }
        }
    }
    CallNextHookEx(std::ptr::null_mut(), code, wp, lp)
}

unsafe extern "system" fn mouse_hook(code: i32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if code >= 0 {
        let m = &*(lp as *const MSLLHOOKSTRUCT);
        if m.flags & LLMHF_INJECTED == 0 && !own(WindowFromPoint(m.pt)) {
            match wp as u32 {
                WM_LBUTTONDOWN => {
                    DOWN_X.store(m.pt.x as isize, Ordering::SeqCst);
                    DOWN_Y.store(m.pt.y as isize, Ordering::SeqCst);
                    if GHOST_UP.swap(false, Ordering::SeqCst) {
                        *GHOST_STATE.lock().unwrap() = None;
                        post(GHOSTS);
                    }
                    post(HIDE_DOT);
                    emit(Event::Clicked);
                }
                WM_LBUTTONUP => {
                    let dragged = (m.pt.x as isize - DOWN_X.load(Ordering::SeqCst)).abs()
                        + (m.pt.y as isize - DOWN_Y.load(Ordering::SeqCst)).abs()
                        > 8;
                    let double =
                        clock().saturating_sub(LAST_UP.swap(clock(), Ordering::SeqCst)) < GetDoubleClickTime() as u64;
                    if dragged || double {
                        emit(Event::Selected(m.pt.x, m.pt.y));
                    }
                }
                _ => {}
            }
        }
    }
    CallNextHookEx(std::ptr::null_mut(), code, wp, lp)
}

unsafe extern "system" fn focus_hook(
    _: windows_sys::Win32::UI::Accessibility::HWINEVENTHOOK,
    _: u32,
    _: HWND,
    _: i32,
    _: i32,
    _: u32,
    _: u32,
) {
    emit(Event::Focused);
}

/// A window of this process.
unsafe fn own(w: HWND) -> bool {
    if w.is_null() {
        return false;
    }
    let mut pid = 0;
    GetWindowThreadProcessId(w, &mut pid);
    pid == GetCurrentProcessId()
}

// ---------------------------------------------------------------- the small windows

unsafe fn fill(dc: HDC, r: RECT, color: u32) {
    let b = CreateSolidBrush(color);
    FillRect(dc, &r, b);
    DeleteObject(b as _);
}

unsafe fn paint_bar(dc: HDC, r: RECT) {
    let s = BAR_STATE.lock().unwrap().clone().unwrap_or_default();
    let k = scale() * [1.0, 1.25, 1.5, 1.8][s.size.min(3) as usize];
    let px = |v: f32| (v * k) as i32;
    fill(dc, r, KEY);
    round(dc, r, px(40.0), rgb(18, 18, 18), rgb(70, 70, 70), 1);
    // the voice, as five bars
    let t = FRAME.load(Ordering::SeqCst) as f32 * 0.55;
    for i in 0..5 {
        let wave = 0.55 + 0.45 * (t + i as f32 * 1.3).sin().abs();
        let h = px(5.0 + 30.0 * (s.level as f32 / 255.0) * wave);
        let x = px(20.0 + i as f32 * 8.0);
        round(
            dc,
            RECT { left: x, top: r.bottom / 2 - h / 2, right: x + px(4.0), bottom: r.bottom / 2 + h / 2 + 1 },
            px(4.0),
            rgb(235, 235, 235),
            rgb(235, 235, 235),
            1,
        );
    }
    let bold = font(px(13.0), 600);
    let plain = font(px(12.0), 400);
    let left = px(68.0);
    let right = if s.buttons { r.right - px(150.0) } else { r.right - px(16.0) };
    text(
        dc,
        &s.title,
        RECT { left, top: px(10.0), right, bottom: px(28.0) },
        bold,
        rgb(237, 237, 240),
        DT_SINGLELINE | DT_END_ELLIPSIS,
    );
    text(
        dc,
        &s.line,
        RECT { left, top: px(30.0), right, bottom: r.bottom - px(8.0) },
        plain,
        rgb(155, 155, 155),
        DT_SINGLELINE | DT_END_ELLIPSIS,
    );
    let mut hit = vec![];
    if s.buttons {
        for (i, (label, bg, fg, stop)) in [
            ("Cancel", rgb(45, 45, 45), rgb(230, 230, 230), false),
            ("Done", rgb(232, 232, 236), rgb(17, 17, 20), true),
        ]
        .into_iter()
        .enumerate()
        {
            let x = r.right - px(142.0) + i as i32 * px(68.0);
            let b =
                RECT { left: x, top: r.bottom / 2 - px(15.0), right: x + px(60.0), bottom: r.bottom / 2 + px(15.0) };
            round(dc, b, px(30.0), bg, bg, 1);
            text(dc, label, b, bold, fg, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
            hit.push((Rect { x: b.left, y: b.top, w: b.right - b.left, h: b.bottom - b.top }, stop));
        }
    }
    *BUTTONS.lock().unwrap() = hit;
    DeleteObject(bold as _);
    DeleteObject(plain as _);
}

/// Put the badge on the dot's window, each pixel with its own transparency.
unsafe fn show_badge(w: HWND, x: i32, y: i32, size: i32) {
    let screen = GetDC(std::ptr::null_mut());
    let dc = CreateCompatibleDC(screen);
    let mut info: BITMAPINFO = std::mem::zeroed();
    info.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
    info.bmiHeader.biWidth = size;
    info.bmiHeader.biHeight = -size; // top row first
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    let mut bits: *mut core::ffi::c_void = std::ptr::null_mut();
    let bmp = CreateDIBSection(screen, &info, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
    if !bmp.is_null() && !bits.is_null() {
        let old = SelectObject(dc, bmp as _);
        // SAFETY: the bitmap holds size * size pixels of four bytes
        let pixels = std::slice::from_raw_parts_mut(bits as *mut u8, (size * size * 4) as usize);
        for (to, from) in
            pixels.as_chunks_mut::<4>().0.iter_mut().zip(crate::art::badge(size as usize).as_chunks::<4>().0)
        {
            let a = from[3] as u32;
            let over = |c: u8| (c as u32 * a / 255) as u8;
            to.copy_from_slice(&[over(from[2]), over(from[1]), over(from[0]), from[3]]);
        }
        let (at, from, extent) =
            (POINT { x, y }, POINT { x: 0, y: 0 }, windows_sys::Win32::Foundation::SIZE { cx: size, cy: size });
        let blend = BLENDFUNCTION {
            BlendOp: AC_SRC_OVER as u8,
            BlendFlags: 0,
            SourceConstantAlpha: 255,
            AlphaFormat: AC_SRC_ALPHA as u8,
        };
        UpdateLayeredWindow(w, screen, &at, &extent, dc, &from, 0, &blend, ULW_ALPHA);
        SelectObject(dc, old);
        DeleteObject(bmp as _);
    }
    DeleteDC(dc);
    ReleaseDC(std::ptr::null_mut(), screen);
}

unsafe fn measure(s: &str, f: HFONT, width: i32) -> (i32, i32) {
    let dc = GetDC(std::ptr::null_mut());
    let old = SelectObject(dc, f as _);
    let w: Vec<u16> = s.encode_utf16().collect();
    let mut r = RECT { left: 0, top: 0, right: width, bottom: 0 };
    DrawTextW(dc, w.as_ptr(), w.len() as i32, &mut r, DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX);
    SelectObject(dc, old);
    ReleaseDC(std::ptr::null_mut(), dc);
    (r.right, r.bottom)
}

unsafe fn paint_ghost(dc: HDC, r: RECT) {
    let Some((s, _, _)) = GHOST_STATE.lock().unwrap().clone() else { return };
    let k = scale();
    let px = |v: f32| (v * k) as i32;
    fill(dc, r, rgb(18, 18, 18));
    let f = font(px(14.0), 400);
    text(
        dc,
        &s,
        RECT { left: px(10.0), top: px(6.0), right: r.right - px(46.0), bottom: r.bottom },
        f,
        rgb(196, 196, 196),
        DT_WORDBREAK | DT_NOPREFIX,
    );
    let small = font(px(10.0), 700);
    let tab = RECT { left: r.right - px(38.0), top: px(7.0), right: r.right - px(8.0), bottom: px(23.0) };
    round(dc, tab, px(6.0), rgb(45, 45, 45), rgb(45, 45, 45), 1);
    text(dc, "Tab", tab, small, rgb(235, 235, 235), DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    DeleteObject(f as _);
    DeleteObject(small as _);
}

/// The suggestion's edge: still, or slowly brightening to say it is not part of the page.
unsafe fn ghost_edge(w: HWND) {
    let glows = GHOST_STATE.lock().unwrap().as_ref().is_some_and(|g| g.2);
    let wave = (FRAME.load(Ordering::SeqCst) as f32 * 0.12).sin() * 0.5 + 0.5;
    let grey = if glows { (56.0 + 90.0 * wave) as u8 } else { 52 };
    let edge = rgb(grey, grey, grey);
    DwmSetWindowAttribute(w, DWMWA_BORDER_COLOR as u32, &edge as *const _ as *const _, 4);
}

/// `alpha`: how solid the window is; `None` for one that draws its own transparency.
unsafe fn window(class: &str, ex: u32, alpha: Option<u8>) -> HWND {
    let name = wide(class);
    let instance = GetModuleHandleW(std::ptr::null());
    let mut wc: WNDCLASSW = std::mem::zeroed();
    wc.lpfnWndProc = Some(proc);
    wc.hInstance = instance;
    wc.lpszClassName = name.as_ptr();
    wc.hCursor = LoadCursorW(std::ptr::null_mut(), IDC_ARROW);
    RegisterClassW(&wc);
    let w = CreateWindowExW(
        ex | WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
        name.as_ptr(),
        name.as_ptr(),
        WS_POPUP,
        0,
        0,
        10,
        10,
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        instance,
        std::ptr::null(),
    );
    if !w.is_null() {
        if let Some(alpha) = alpha {
            SetLayeredWindowAttributes(w, KEY, alpha, LWA_COLORKEY | LWA_ALPHA);
        }
        SetWindowDisplayAffinity(w, WDA_EXCLUDEFROMCAPTURE);
    }
    w
}

/// The work area of the screen a point is on.
unsafe fn area_at(p: POINT) -> RECT {
    let mut mi: MONITORINFO = std::mem::zeroed();
    mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
    GetMonitorInfoW(MonitorFromPoint(p, MONITOR_DEFAULTTONEAREST), &mut mi);
    mi.rcWork
}

unsafe fn keys(host: HWND) {
    let want = WANT.lock().unwrap().clone().unwrap_or_default();
    static HELD: Mutex<[String; 2]> = Mutex::new([String::new(), String::new()]);
    for (slot, id, spec) in [(0, DICTATE, &want.dictate), (1, ASSISTANT, &want.assistant)] {
        // left alone unless it changed, so another setting never repeats a complaint about it
        if HELD.lock().unwrap()[slot] == *spec {
            continue;
        }
        HELD.lock().unwrap()[slot] = spec.clone();
        UnregisterHotKey(host, id);
        if let Some((mods, vk)) = parse_hotkey(spec) {
            if RegisterHotKey(host, id, mods, vk) == 0 {
                emit(Event::HotkeyTaken(spec.clone()));
            }
        }
    }
    UnregisterHotKey(host, ESC);
    UnregisterHotKey(host, ENTER);
    if ESC_KEYS.load(Ordering::SeqCst) {
        RegisterHotKey(host, ESC, MOD_NOREPEAT, VK_ESCAPE as u32);
        RegisterHotKey(host, ENTER, MOD_NOREPEAT, VK_RETURN as u32);
    }
    static HOOKS: Mutex<(isize, isize, isize)> = Mutex::new((0, 0, 0));
    let mut h = HOOKS.lock().unwrap();
    let module = GetModuleHandleW(std::ptr::null());
    // the keyboard is only watched for autocomplete
    if want.complete && h.0 == 0 {
        h.0 = SetWindowsHookExW(WH_KEYBOARD_LL, Some(key_hook), module, 0) as isize;
    }
    if !want.complete && h.0 != 0 {
        UnhookWindowsHookEx(h.0 as HHOOK);
        h.0 = 0;
    }
    let mouse = want.complete || want.highlight;
    if mouse && h.1 == 0 {
        h.1 = SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_hook), module, 0) as isize;
    }
    if !mouse && h.1 != 0 {
        UnhookWindowsHookEx(h.1 as HHOOK);
        h.1 = 0;
    }
    if want.complete && h.2 == 0 {
        h.2 = windows_sys::Win32::UI::Accessibility::SetWinEventHook(
            EVENT_SYSTEM_FOREGROUND,
            EVENT_SYSTEM_FOREGROUND,
            std::ptr::null_mut(),
            Some(focus_hook),
            0,
            0,
            WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
        ) as isize;
    }
    if !want.complete && h.2 != 0 {
        windows_sys::Win32::UI::Accessibility::UnhookWinEvent(h.2 as _);
        h.2 = 0;
    }
    if !want.complete {
        GHOST_UP.store(false, Ordering::SeqCst);
        ShowWindow(GHOST.load(Ordering::SeqCst) as HWND, SW_HIDE);
    }
    if !want.highlight {
        ShowWindow(DOT.load(Ordering::SeqCst) as HWND, SW_HIDE);
    }
}

unsafe extern "system" fn proc(w: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let me = w as isize;
    match msg {
        KEYS => keys(w),
        PICK_AREA => pick_area(),
        APPLY => {
            let bar = BAR.load(Ordering::SeqCst) as HWND;
            match BAR_STATE.lock().unwrap().clone() {
                None => {
                    ShowWindow(bar, SW_HIDE);
                    KillTimer(w, 1);
                }
                Some(s) => {
                    let k = scale() * [1.0, 1.25, 1.5, 1.8][s.size.min(3) as usize];
                    let (width, height) = ((420.0 * k) as i32, (56.0 * k) as i32);
                    let mut p = POINT { x: 0, y: 0 };
                    GetCursorPos(&mut p);
                    let a = area_at(p);
                    SetWindowPos(
                        bar,
                        HWND_TOPMOST,
                        (a.left + a.right - width) / 2,
                        a.bottom - height - (28.0 * k) as i32,
                        width,
                        height,
                        SWP_NOACTIVATE | SWP_SHOWWINDOW,
                    );
                    SetTimer(w, 1, 50, None);
                    InvalidateRect(bar, std::ptr::null(), 0);
                }
            }
        }
        SHOW_DOT => {
            let (x, y) = *DOT_AT.lock().unwrap();
            let k = scale();
            let size = (30.0 * k) as i32;
            let a = area_at(POINT { x, y });
            let dot = DOT.load(Ordering::SeqCst) as HWND;
            let (x, y) = ((x + (8.0 * k) as i32).min(a.right - size), (y + (10.0 * k) as i32).min(a.bottom - size));
            show_badge(dot, x, y, size);
            SetWindowPos(dot, HWND_TOPMOST, x, y, size, size, SWP_NOACTIVATE | SWP_SHOWWINDOW);
            SetTimer(w, 2, 7000, None);
        }
        HIDE_DOT => {
            ShowWindow(DOT.load(Ordering::SeqCst) as HWND, SW_HIDE);
        }
        GHOSTS => {
            let g = GHOST.load(Ordering::SeqCst) as HWND;
            let state = GHOST_STATE.lock().unwrap().clone();
            match state {
                None => {
                    ShowWindow(g, SW_HIDE);
                    KillTimer(w, 3);
                }
                Some((s, caret, _)) => {
                    let k = scale();
                    let f = font((14.0 * k) as i32, 400);
                    let (tw, th) = measure(&s, f, (460.0 * k) as i32);
                    DeleteObject(f as _);
                    let (width, height) = (tw + (56.0 * k) as i32, (th + (10.0 * k) as i32).max((28.0 * k) as i32));
                    let a = area_at(POINT { x: caret.x, y: caret.y });
                    // beside the caret where it fits, otherwise on the line below
                    let beside = caret.x + caret.w + (6.0 * k) as i32;
                    let (x, y) = if beside + width <= a.right {
                        (beside, caret.y + caret.h / 2 - (14.0 * k) as i32)
                    } else {
                        ((a.right - width - 8).max(a.left), caret.y + caret.h + 4)
                    };
                    SetWindowPos(
                        g,
                        HWND_TOPMOST,
                        x,
                        y.min(a.bottom - height).max(a.top),
                        width,
                        height,
                        SWP_NOACTIVATE | SWP_SHOWWINDOW,
                    );
                    ghost_edge(g);
                    SetTimer(w, 3, 60, None);
                    InvalidateRect(g, std::ptr::null(), 0);
                }
            }
        }
        WM_TIMER => match wp {
            1 => {
                FRAME.fetch_add(1, Ordering::SeqCst);
                InvalidateRect(BAR.load(Ordering::SeqCst) as HWND, std::ptr::null(), 0);
            }
            2 => {
                KillTimer(w, 2);
                ShowWindow(DOT.load(Ordering::SeqCst) as HWND, SW_HIDE);
            }
            3 => {
                FRAME.fetch_add(1, Ordering::SeqCst);
                ghost_edge(GHOST.load(Ordering::SeqCst) as HWND);
            }
            _ => {}
        },
        WM_HOTKEY => match wp as i32 {
            DICTATE => {
                emit(Event::Dictate);
                let spec = WANT.lock().unwrap().as_ref().map(|w| w.dictate.clone()).unwrap_or_default();
                if let Some((_, vk)) = parse_hotkey(&spec) {
                    std::thread::spawn(move || {
                        let t0 = Instant::now();
                        while GetAsyncKeyState(vk as i32) < 0 {
                            if t0.elapsed() > Duration::from_millis(450) {
                                emit(Event::Held);
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(20));
                        }
                    });
                }
            }
            ASSISTANT => emit(Event::Assistant),
            ESC => emit(Event::Cancel),
            ENTER => emit(Event::Submit),
            _ => {}
        },
        WM_PAINT if me == BAR.load(Ordering::SeqCst) => buffered(w, |dc, r| paint_bar(dc, r)),
        WM_PAINT if me == GHOST.load(Ordering::SeqCst) => buffered(w, |dc, r| paint_ghost(dc, r)),
        WM_MOUSEACTIVATE => return MA_NOACTIVATE as LRESULT,
        WM_LBUTTONUP if me == DOT.load(Ordering::SeqCst) => {
            ShowWindow(w, SW_HIDE);
            emit(Event::DotClick);
        }
        WM_LBUTTONUP if me == BAR.load(Ordering::SeqCst) => {
            let (x, y) = ((lp & 0xFFFF) as i16 as i32, ((lp >> 16) & 0xFFFF) as i16 as i32);
            let hit = BUTTONS
                .lock()
                .unwrap()
                .iter()
                .find(|(r, _)| x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h)
                .map(|b| b.1);
            if let Some(stop) = hit {
                emit(if stop { Event::BarStop } else { Event::BarCancel });
            }
        }
        _ => return DefWindowProcW(w, msg, wp, lp),
    }
    0
}

unsafe fn run() {
    let host = window("NightperchDeskHost", 0, Some(0));
    BAR.store(window("NightperchDictation", 0, Some(250)) as isize, Ordering::SeqCst);
    DOT.store(window("NightperchDot", 0, None) as isize, Ordering::SeqCst);
    let ghost = window("NightperchSuggestion", WS_EX_TRANSPARENT, Some(248));
    let corners = DWMWCP_ROUND;
    DwmSetWindowAttribute(ghost, DWMWA_WINDOW_CORNER_PREFERENCE as u32, &corners as *const _ as *const _, 4);
    GHOST.store(ghost as isize, Ordering::SeqCst);
    HOST.store(host as isize, Ordering::SeqCst);
    keys(host);
    let mut m: MSG = std::mem::zeroed();
    while GetMessageW(&mut m, std::ptr::null_mut(), 0, 0) > 0 {
        TranslateMessage(&m);
        DispatchMessageW(&m);
    }
}

// ---------------------------------------------------------------- the app in front

#[derive(Clone, Debug, Default)]
pub struct Front {
    pub window: isize,
    /// the program's file name, lower case
    pub app: String,
    pub title: String,
    pub ours: bool,
}

pub fn front() -> Front {
    unsafe { describe(GetForegroundWindow()) }
}

unsafe fn describe(w: HWND) -> Front {
    if w.is_null() {
        return Front::default();
    }
    let mut pid = 0;
    GetWindowThreadProcessId(w, &mut pid);
    let mut app = String::new();
    let p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
    if !p.is_null() {
        let mut buf = [0u16; 512];
        let mut len = buf.len() as u32;
        if QueryFullProcessImageNameW(p, 0, buf.as_mut_ptr(), &mut len) != 0 {
            let full = String::from_utf16_lossy(&buf[..len as usize]);
            app = full.rsplit(['\\', '/']).next().unwrap_or("").to_lowercase();
        }
        windows_sys::Win32::Foundation::CloseHandle(p);
    }
    let mut t = [0u16; 300];
    let n = GetWindowTextW(w, t.as_mut_ptr(), t.len() as i32);
    Front {
        window: w as isize,
        app,
        title: String::from_utf16_lossy(&t[..n.max(0) as usize]),
        ours: pid == GetCurrentProcessId(),
    }
}

/// The windows a person would think of as open, front first, without this app's own.
pub fn open_windows() -> Vec<Front> {
    unsafe extern "system" fn each(w: HWND, lp: LPARAM) -> i32 {
        let list = &mut *(lp as *mut Vec<isize>);
        let mut cloaked = 0u32;
        windows_sys::Win32::Graphics::Dwm::DwmGetWindowAttribute(
            w,
            windows_sys::Win32::Graphics::Dwm::DWMWA_CLOAKED as u32,
            &mut cloaked as *mut _ as *mut _,
            4,
        );
        let tool = GetWindowLongW(w, GWL_EXSTYLE) as u32 & WS_EX_TOOLWINDOW != 0;
        if IsWindowVisible(w) != 0 && !tool && cloaked == 0 && GetWindowTextLengthW(w) > 0 {
            list.push(w as isize);
        }
        1
    }
    let mut list: Vec<isize> = vec![];
    unsafe {
        EnumWindows(Some(each), &mut list as *mut _ as LPARAM);
        list.into_iter().map(|w| describe(w as HWND)).filter(|f| !f.ours && f.title != "Program Manager").collect()
    }
}

// ---------------------------------------------------------------- clipboard and typing

const UNICODE: u32 = 13; // CF_UNICODETEXT

pub fn clipboard() -> Option<String> {
    unsafe {
        if !open_clipboard() {
            return None;
        }
        let h = GetClipboardData(UNICODE);
        let out = if h.is_null() {
            None
        } else {
            let p = GlobalLock(h) as *const u16;
            if p.is_null() {
                None
            } else {
                let max = GlobalSize(h) / 2;
                let len = (0..max).take_while(|&i| *p.add(i) != 0).count();
                let s = String::from_utf16_lossy(std::slice::from_raw_parts(p, len));
                GlobalUnlock(h);
                Some(s)
            }
        };
        CloseClipboard();
        out
    }
}
unsafe fn open_clipboard() -> bool {
    for _ in 0..20 {
        if OpenClipboard(std::ptr::null_mut()) != 0 {
            return true;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    false
}
/// Keep what is on the (open) clipboard out of clipboard history and the cloud clipboard: it is
/// only passing through, and may be something that was dictated.
unsafe fn keep_private() {
    for name in
        ["ExcludeClipboardContentFromMonitorProcessing", "CanIncludeInClipboardHistory", "CanUploadToCloudClipboard"]
    {
        let format = RegisterClipboardFormatW(wide(name).as_ptr());
        // the value 0 means "no"
        let h = GlobalAlloc(GMEM_MOVEABLE, 4);
        if format == 0 || h.is_null() {
            continue;
        }
        let p = GlobalLock(h) as *mut u32;
        if p.is_null() {
            GlobalFree(h);
            continue;
        }
        *p = 0;
        GlobalUnlock(h);
        if SetClipboardData(format, h).is_null() {
            GlobalFree(h);
        }
    }
}

pub fn set_clipboard(s: &str) {
    unsafe {
        if !open_clipboard() {
            return;
        }
        EmptyClipboard();
        keep_private();
        let w = wide(s);
        let h = GlobalAlloc(GMEM_MOVEABLE, w.len() * 2);
        if !h.is_null() {
            let p = GlobalLock(h) as *mut u16;
            if !p.is_null() {
                std::ptr::copy_nonoverlapping(w.as_ptr(), p, w.len());
                GlobalUnlock(h);
                if SetClipboardData(UNICODE, h).is_null() {
                    GlobalFree(h);
                }
            }
        }
        CloseClipboard();
    }
}

fn input(vk: u16, scan: u16, flags: u32) {
    let i = INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 { ki: KEYBDINPUT { wVk: vk, wScan: scan, dwFlags: flags, time: 0, dwExtraInfo: 0 } },
    };
    unsafe {
        SendInput(1, &i, std::mem::size_of::<INPUT>() as i32);
    }
}
/// Keys still held from a shortcut would turn what we send into something else.
fn wait_modifiers() {
    for _ in 0..100 {
        let down = [VK_CONTROL, VK_MENU, VK_SHIFT, VK_LWIN, VK_RWIN]
            .iter()
            .any(|&v| unsafe { GetAsyncKeyState(v as i32) } < 0);
        if !down {
            return;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
}
fn chord(vk: u16) {
    input(VK_CONTROL, 0, 0);
    input(vk, 0, 0);
    input(vk, 0, KEYEVENTF_KEYUP);
    input(VK_CONTROL, 0, KEYEVENTF_KEYUP);
}

/// Everything on the clipboard that is plain memory (text, pictures, files), to give back after.
fn keep_clipboard() -> Vec<(u32, Vec<u8>)> {
    let mut out = vec![];
    unsafe {
        if !open_clipboard() {
            return out;
        }
        let mut f = EnumClipboardFormats(0);
        while f != 0 {
            // these are drawing handles rather than memory; Windows remakes them from the rest
            if !matches!(f, 2 | 3 | 9 | 14 | 0x80 | 0x82 | 0x83 | 0x8E | 0x300..=0x3FF) {
                let h = GetClipboardData(f);
                let size = if h.is_null() { 0 } else { GlobalSize(h) };
                if size > 0 && size < 256 << 20 {
                    let p = GlobalLock(h) as *const u8;
                    if !p.is_null() {
                        out.push((f, std::slice::from_raw_parts(p, size).to_vec()));
                        GlobalUnlock(h);
                    }
                }
            }
            f = EnumClipboardFormats(f);
        }
        CloseClipboard();
    }
    out
}

fn give_back(kept: Vec<(u32, Vec<u8>)>) {
    unsafe {
        if !open_clipboard() {
            return;
        }
        EmptyClipboard();
        // it went into the history when it was first copied
        keep_private();
        for (f, bytes) in kept {
            let h = GlobalAlloc(GMEM_MOVEABLE, bytes.len());
            if h.is_null() {
                continue;
            }
            let p = GlobalLock(h) as *mut u8;
            if p.is_null() {
                GlobalFree(h);
                continue;
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
            GlobalUnlock(h);
            if SetClipboardData(f, h).is_null() {
                GlobalFree(h);
            }
        }
        CloseClipboard();
    }
}

/// Put text where the cursor is in the app in front, leaving the clipboard as it was.
pub fn paste(s: &str) {
    wait_modifiers();
    let before = keep_clipboard();
    set_clipboard(s);
    std::thread::sleep(Duration::from_millis(30));
    chord(b'V' as u16);
    // the app reads the clipboard when it gets round to the keys
    std::thread::sleep(Duration::from_millis(350));
    give_back(before);
}

/// Type a short piece of text key by key, without the clipboard.
pub fn type_text(s: &str) {
    wait_modifiers();
    for (i, u) in s.encode_utf16().enumerate() {
        if u == 10 {
            input(VK_RETURN, 0, 0);
            input(VK_RETURN, 0, KEYEVENTF_KEYUP);
        } else if u != 13 {
            input(0, u, KEYEVENTF_UNICODE);
            input(0, u, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP);
        }
        if i % 24 == 23 {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

/// Ask the app in front to copy its selection, and give the clipboard back.
pub fn copy_selection() -> Option<String> {
    wait_modifiers();
    let before = keep_clipboard();
    let seq = unsafe { GetClipboardSequenceNumber() };
    chord(b'C' as u16);
    let mut got = None;
    for _ in 0..30 {
        std::thread::sleep(Duration::from_millis(10));
        if unsafe { GetClipboardSequenceNumber() } != seq {
            got = clipboard();
            break;
        }
    }
    if got.is_some() {
        give_back(before);
    }
    got
}

/// Bring a window back to the front.
pub fn focus(window: isize) {
    unsafe {
        let w = window as HWND;
        if IsIconic(w) != 0 {
            ShowWindow(w, SW_RESTORE);
        }
        SetForegroundWindow(w);
    }
}

pub fn pointer() -> (i32, i32) {
    let mut p = POINT { x: 0, y: 0 };
    unsafe {
        GetCursorPos(&mut p);
    }
    (p.x, p.y)
}

// ---------------------------------------------------------------- what is being written and read

fn automation() -> Option<IUIAutomation> {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        CoCreateInstance(&CUIAutomation8, None, CLSCTX_INPROC_SERVER).ok()
    }
}

pub fn password_focused() -> bool {
    automation().is_some_and(|a| unsafe {
        a.GetFocusedElement().and_then(|e| e.CurrentIsPassword()).is_ok_and(|b| b.as_bool())
    })
}

/// The selected text of the focused control, when the app says.
pub fn selection() -> Option<String> {
    let a = automation()?;
    unsafe {
        let e = a.GetFocusedElement().ok()?;
        if e.CurrentIsPassword().is_ok_and(|b| b.as_bool()) {
            return Some(String::new());
        }
        let t: IUIAutomationTextPattern = e.GetCurrentPatternAs(UIA_TextPatternId).ok()?;
        let ranges = t.GetSelection().ok()?;
        let mut s = String::new();
        for i in 0..ranges.Length().ok()? {
            s.push_str(&ranges.GetElement(i).ok()?.GetText(20_000).ok()?.to_string());
        }
        Some(s)
    }
}

/// Whether the focused control can take text.
pub fn editable() -> bool {
    let Some(a) = automation() else { return false };
    unsafe {
        let Ok(e) = a.GetFocusedElement() else { return false };
        let value: Result<IUIAutomationValuePattern, _> = e.GetCurrentPatternAs(UIA_ValuePatternId);
        if let Ok(v) = value {
            return v.CurrentIsReadOnly().is_ok_and(|r| !r.as_bool());
        }
        e.CurrentControlType().is_ok_and(|t| t == UIA_EditControlTypeId)
    }
}

/// The text either side of the caret in the focused control, and where the caret is on screen.
pub struct Caret {
    pub before: String,
    pub after: String,
    pub at: Rect,
    pub window: isize,
}

pub fn caret() -> Option<Caret> {
    let a = automation()?;
    unsafe {
        let window = GetForegroundWindow() as isize;
        let e = a.GetFocusedElement().ok()?;
        if e.CurrentIsPassword().ok()?.as_bool() {
            return None;
        }
        let kind = e.CurrentControlType().ok()?;
        if kind != UIA_EditControlTypeId && kind != UIA_DocumentControlTypeId {
            return None;
        }
        if let Ok(v) = e.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId) {
            if v.CurrentIsReadOnly().is_ok_and(|r| r.as_bool()) {
                return None;
            }
        }
        let text: IUIAutomationTextPattern = e.GetCurrentPatternAs(UIA_TextPatternId).ok()?;
        let ranges = text.GetSelection().ok()?;
        if ranges.Length().ok()? == 0 {
            return None;
        }
        let here = ranges.GetElement(0).ok()?;
        // something selected means the person is not writing on
        if !here.GetText(2).ok()?.to_string().is_empty() {
            return None;
        }
        let back = here.Clone().ok()?;
        back.MoveEndpointByUnit(TextPatternRangeEndpoint_Start, TextUnit_Character, -1500).ok()?;
        let before = back.GetText(3000).ok()?.to_string();
        let ahead = here.Clone().ok()?;
        ahead.MoveEndpointByUnit(TextPatternRangeEndpoint_End, TextUnit_Character, 200).ok()?;
        let after = ahead.GetText(400).ok()?.to_string();
        let at = caret_rect(&here).or_else(system_caret).or_else(|| {
            let r = e.CurrentBoundingRectangle().ok()?;
            Some(Rect { x: r.left + 8, y: r.bottom, w: 0, h: 4 })
        })?;
        Some(Caret { before, after, at, window })
    }
}

/// An empty range has no size of its own, so measure the character before it.
unsafe fn caret_rect(here: &IUIAutomationTextRange) -> Option<Rect> {
    let one = here.Clone().ok()?;
    one.MoveEndpointByUnit(TextPatternRangeEndpoint_Start, TextUnit_Character, -1).ok()?;
    let array = one.GetBoundingRectangles().ok()?;
    if array.is_null() {
        return None;
    }
    let count = (*array).rgsabound[0].cElements as usize;
    let data = (*array).pvData as *const f64;
    let out = (count >= 4 && !data.is_null()).then(|| {
        let last = data.add(count - 4);
        let (x, y, w, h) = (*last, *last.add(1), *last.add(2), *last.add(3));
        Rect { x: (x + w) as i32, y: y as i32, w: 0, h: h as i32 }
    });
    let _ = windows::Win32::System::Ole::SafeArrayDestroy(array);
    out.filter(|r| r.h > 0)
}

fn system_caret() -> Option<Rect> {
    unsafe {
        let mut g: GUITHREADINFO = std::mem::zeroed();
        g.cbSize = std::mem::size_of::<GUITHREADINFO>() as u32;
        let tid = GetWindowThreadProcessId(GetForegroundWindow(), std::ptr::null_mut());
        if GetGUIThreadInfo(tid, &mut g) == 0 || g.hwndCaret.is_null() {
            return None;
        }
        let mut p = POINT { x: g.rcCaret.left, y: g.rcCaret.top };
        ClientToScreen(g.hwndCaret, &mut p);
        Some(Rect { x: p.x, y: p.y, w: g.rcCaret.right - g.rcCaret.left, h: g.rcCaret.bottom - g.rcCaret.top })
    }
}
