//! What Nightperch shows on top of the desktop while it talks or works: a status bar with its
//! buttons, a second pointer that shows where it is acting, and marks drawn to point things out.
//! Also watches for the user taking over. Plain Win32 on its own thread; none of these windows
//! appear in screen captures, so the model never sees its own furniture.
use crate::app::Msg;
use crate::art::{Art, Mood};
use futures::channel::mpsc::{unbounded, UnboundedSender};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;
use windows_sys::Win32::Graphics::Dwm::{
    DwmSetWindowAttribute, DWMWA_BORDER_COLOR, DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND,
};
use windows_sys::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::GetDpiForSystem;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    RegisterHotKey, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, VK_ESCAPE, VK_SPACE,
};
use windows_sys::Win32::UI::WindowsAndMessaging::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Button {
    Stop,
    Allow,
    Deny,
    Mute,
    Quiet,
    Open,
    End,
}
#[derive(Clone, Copy, Debug)]
pub enum Event {
    Click(Button),
    Talk,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Hud {
    pub show: bool,
    pub mood: Mood,
    pub title: String,
    pub line: String,
    pub voice: bool,
    pub muted: bool,
    pub quiet: bool,
    pub working: bool,
    pub asking: bool,
    /// 0..1, how loud
    pub level: u8,
}

/// A shape drawn over the screen, in screen pixels.
#[derive(Clone, Debug)]
pub enum Mark {
    Circle(RECT2),
    Box(RECT2),
    Arrow(i32, i32),
    Note(i32, i32, String),
}
#[derive(Clone, Copy, Debug)]
pub struct RECT2 {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

static SINK: Mutex<Option<UnboundedSender<Event>>> = Mutex::new(None);
static HUD: Mutex<Option<Hud>> = Mutex::new(None);
static MARKS: Mutex<Vec<Mark>> = Mutex::new(Vec::new());
static BUTTONS: Mutex<Vec<(RECT2, Button)>> = Mutex::new(Vec::new());
/// (from, to, started)
static GLIDE: Mutex<Option<((i32, i32), (i32, i32), Instant)>> = Mutex::new(None);
static HOST: AtomicIsize = AtomicIsize::new(0);
static BAR: AtomicIsize = AtomicIsize::new(0);
static CURSOR: AtomicIsize = AtomicIsize::new(0);
static SHEET: AtomicIsize = AtomicIsize::new(0);
static WATCH: AtomicBool = AtomicBool::new(false);
static LAST_USER: AtomicU64 = AtomicU64::new(0);
static LAST_ESC: AtomicU64 = AtomicU64::new(0);
/// which bottom corner the card sits in
static LEFT: AtomicBool = AtomicBool::new(false);

const APPLY: u32 = WM_APP + 1;
const GO: u32 = WM_APP + 2;
const DRAW: u32 = WM_APP + 3;
const HOOK: u32 = WM_APP + 4;
const KEY: COLORREF = 0x00FF00FF;
const GLIDE_MS: u128 = 170;

fn now() -> u64 {
    static T0: std::sync::LazyLock<Instant> = std::sync::LazyLock::new(Instant::now);
    T0.elapsed().as_millis() as u64 + 10_000
}
pub(crate) fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}
pub(crate) fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    r as u32 | (g as u32) << 8 | (b as u32) << 16
}
fn emit(e: Event) {
    if let Some(s) = SINK.lock().unwrap().as_ref() {
        let _ = s.unbounded_send(e);
    }
}
fn post(at: &AtomicIsize, msg: u32, wp: usize) {
    let w = at.load(Ordering::SeqCst);
    if w != 0 {
        unsafe {
            PostMessageW(w as HWND, msg, wp, 0);
        }
    }
}

fn events() -> impl futures::Stream<Item = Msg> {
    use futures::StreamExt;
    let (tx, rx) = unbounded();
    *SINK.lock().unwrap() = Some(tx);
    rx.map(Msg::Overlay)
}
pub fn subscription() -> iced::Subscription<Msg> {
    iced::Subscription::run(events)
}

/// Show this state in the bar (or hide it).
pub fn set(h: Hud) {
    let mut cur = HUD.lock().unwrap();
    if cur.as_ref() == Some(&h) {
        return;
    }
    *cur = Some(h);
    drop(cur);
    post(&HOST, APPLY, 0);
}

/// Start or stop noticing the user's own mouse and keyboard (only while something is acting for them).
pub fn watch(on: bool) {
    if WATCH.swap(on, Ordering::SeqCst) != on {
        post(&HOST, HOOK, on as usize);
    }
}

/// How long since the user touched the mouse or keyboard, in milliseconds, while watching.
pub fn idle_for() -> u64 {
    now().saturating_sub(LAST_USER.load(Ordering::SeqCst))
}

/// Move the card to the other corner if it covers a spot about to be clicked.
pub fn avoid(x: i32, y: i32) {
    let bar = BAR.load(Ordering::SeqCst) as HWND;
    let mut r: RECT = unsafe { std::mem::zeroed() };
    unsafe {
        if bar.is_null()
            || IsWindowVisible(bar) == 0
            || GetWindowRect(bar, &mut r) == 0
            || x < r.left
            || x >= r.right
            || y < r.top
            || y >= r.bottom
        {
            return;
        }
    }
    LEFT.fetch_xor(true, Ordering::SeqCst);
    post(&HOST, APPLY, 0);
    std::thread::sleep(std::time::Duration::from_millis(90));
}

/// Glide the agent's pointer to a spot and wait until it gets there.
pub fn glide(x: i32, y: i32) {
    let from = {
        let g = GLIDE.lock().unwrap();
        g.map(|g| g.1).unwrap_or_else(|| {
            let mut p = POINT { x: 0, y: 0 };
            unsafe {
                GetCursorPos(&mut p);
            }
            (p.x, p.y)
        })
    };
    *GLIDE.lock().unwrap() = Some((from, (x, y), Instant::now()));
    post(&HOST, GO, 0);
    std::thread::sleep(std::time::Duration::from_millis(GLIDE_MS as u64 + 20));
}

pub fn mark(m: Mark) {
    MARKS.lock().unwrap().push(m);
    post(&HOST, DRAW, 0);
}
pub fn clear_marks() {
    MARKS.lock().unwrap().clear();
    post(&HOST, DRAW, 0);
}

fn scale() -> f32 {
    unsafe { GetDpiForSystem() as f32 / 96.0 }
}

pub(crate) unsafe fn font(px: i32, weight: i32) -> HFONT {
    CreateFontW(
        -px,
        0,
        0,
        0,
        weight,
        0,
        0,
        0,
        DEFAULT_CHARSET as u32,
        0,
        0,
        CLEARTYPE_QUALITY as u32,
        0,
        wide("Segoe UI").as_ptr(),
    )
}
unsafe fn fill(dc: HDC, r: RECT, color: COLORREF) {
    let b = CreateSolidBrush(color);
    FillRect(dc, &r, b);
    DeleteObject(b as _);
}
pub(crate) unsafe fn round(dc: HDC, r: RECT, radius: i32, fill: COLORREF, line: COLORREF, width: i32) {
    let b = CreateSolidBrush(fill);
    let p = CreatePen(PS_SOLID, width, line);
    let (ob, op) = (SelectObject(dc, b as _), SelectObject(dc, p as _));
    RoundRect(dc, r.left, r.top, r.right, r.bottom, radius, radius);
    SelectObject(dc, ob);
    SelectObject(dc, op);
    DeleteObject(b as _);
    DeleteObject(p as _);
}
pub(crate) unsafe fn text(dc: HDC, s: &str, mut r: RECT, f: HFONT, color: COLORREF, flags: u32) {
    // an empty string has no address to give, and DrawText reads it anyway
    if s.is_empty() {
        return;
    }
    let old = SelectObject(dc, f as _);
    SetBkMode(dc, TRANSPARENT as _);
    SetTextColor(dc, color);
    let w: Vec<u16> = s.encode_utf16().collect();
    DrawTextW(dc, w.as_ptr(), w.len() as i32, &mut r, flags | DT_NOPREFIX);
    SelectObject(dc, old);
}

/// Draw at four times the size and scale down, which smooths the edges plain GDI leaves jagged.
/// `draw` is handed the enlarged canvas, already filled with `behind`.
unsafe fn smooth(dc: HDC, r: RECT, behind: COLORREF, draw: impl FnOnce(HDC, i32)) {
    const N: i32 = 4;
    let (w, h) = (r.right - r.left, r.bottom - r.top);
    if w <= 0 || h <= 0 {
        return;
    }
    let mem = CreateCompatibleDC(dc);
    let bmp = CreateCompatibleBitmap(dc, w * N, h * N);
    let old = SelectObject(mem, bmp as _);
    fill(mem, RECT { left: 0, top: 0, right: w * N, bottom: h * N }, behind);
    draw(mem, N);
    SetStretchBltMode(dc, HALFTONE);
    SetBrushOrgEx(dc, 0, 0, std::ptr::null_mut());
    StretchBlt(dc, r.left, r.top, w, h, mem, 0, 0, w * N, h * N, SRCCOPY);
    SelectObject(mem, old);
    DeleteObject(bmp as _);
    DeleteDC(mem);
}

/// Paint through a memory bitmap so nothing flickers.
pub(crate) unsafe fn buffered(w: HWND, draw: impl FnOnce(HDC, RECT)) {
    let mut ps: PAINTSTRUCT = std::mem::zeroed();
    let dc = BeginPaint(w, &mut ps);
    let mut r: RECT = std::mem::zeroed();
    GetClientRect(w, &mut r);
    let mem = CreateCompatibleDC(dc);
    let bmp = CreateCompatibleBitmap(dc, r.right.max(1), r.bottom.max(1));
    let old = SelectObject(mem, bmp as _);
    draw(mem, r);
    BitBlt(dc, 0, 0, r.right, r.bottom, mem, 0, 0, SRCCOPY);
    SelectObject(mem, old);
    DeleteObject(bmp as _);
    DeleteDC(mem);
    EndPaint(w, &ps);
}

unsafe fn paint_bar(dc: HDC, r: RECT) {
    let h = HUD.lock().unwrap().clone().unwrap_or_default();
    let k = scale();
    let px = |v: f32| (v * k) as i32;
    // black, like the tray menu; the window's own rounded corners and hairline frame it
    let back = rgb(18, 18, 18);
    fill(dc, r, back);

    // the bird, alive, on the left
    let t = (now() % 3_600_000) as f32 / 1000.0;
    let art = Art::card(t, h.mood, h.level as f32 / 255.0);
    let cell = art.cell * k;
    let size = (art.size() * k).ceil() as i32;
    let (ax, ay) = (px(9.0), (r.bottom - size) / 2);
    smooth(dc, RECT { left: ax, top: ay, right: ax + size, bottom: ay + size }, back, |mem, n| {
        let brush = GetStockObject(DC_BRUSH);
        let cell = cell * n as f32;
        for (x, y, c) in art.cells(1.0) {
            SetDCBrushColor(mem, rgb((c.r * 255.0) as u8, (c.g * 255.0) as u8, (c.b * 255.0) as u8));
            let (x0, y0) = ((x as f32 * cell) as i32, (y as f32 * cell) as i32);
            let dot = (cell - 0.6 * n as f32).max(n as f32) as i32;
            FillRect(mem, &RECT { left: x0, top: y0, right: x0 + dot, bottom: y0 + dot }, brush);
        }
    });

    let mut buttons: Vec<(Button, &str, COLORREF, COLORREF)> = vec![];
    let quiet = (rgb(45, 45, 45), rgb(255, 255, 255));
    if h.asking {
        buttons.push((Button::Deny, "Deny", quiet.0, quiet.1));
        buttons.push((Button::Allow, "Allow", rgb(255, 255, 255), rgb(11, 11, 13)));
    }
    if h.working && !h.asking {
        buttons.push((Button::Stop, "Stop", rgb(91, 38, 46), rgb(255, 255, 255)));
    }
    if h.voice && !h.asking {
        buttons.push((Button::Mute, if h.muted { "Unmute" } else { "Mute" }, quiet.0, quiet.1));
    }
    if h.voice && !h.asking {
        buttons.push((Button::Quiet, if h.quiet { "Speak" } else { "Hush" }, quiet.0, quiet.1));
    }
    buttons.push((Button::Open, "Open", quiet.0, quiet.1));
    if h.voice && !h.asking {
        buttons.push((Button::End, "End", quiet.0, quiet.1));
    }
    let bold = font(px(14.0), 600);
    let plain = font(px(12.5), 400);
    let left = px(158.0);
    let mut x = left;
    let mut hit = vec![];
    for (id, label, bg, fg) in &buttons {
        let w = px(20.0) + label.len() as i32 * px(7.5);
        let b = RECT { left: x, top: r.bottom - px(44.0), right: x + w, bottom: r.bottom - px(14.0) };
        smooth(dc, b, back, |mem, n| {
            let all = RECT { left: 0, top: 0, right: (b.right - b.left) * n, bottom: (b.bottom - b.top) * n };
            round(mem, all, px(16.0) * n, *bg, *bg, 1);
        });
        text(dc, label, b, bold, *fg, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        hit.push((RECT2 { x: b.left, y: b.top, w: b.right - b.left, h: b.bottom - b.top }, *id));
        x = b.right + px(6.0);
    }
    // the bird itself opens the window too
    hit.push((RECT2 { x: 0, y: 0, w: left - px(8.0), h: r.bottom }, Button::Open));
    *BUTTONS.lock().unwrap() = hit;
    let right = r.right - px(16.0);
    text(
        dc,
        &h.title,
        RECT { left, top: px(16.0), right, bottom: px(36.0) },
        bold,
        rgb(255, 255, 255),
        DT_SINGLELINE | DT_END_ELLIPSIS,
    );
    text(
        dc,
        &h.line,
        RECT { left, top: px(40.0), right, bottom: px(94.0) },
        plain,
        rgb(171, 171, 179),
        DT_WORDBREAK | DT_EDITCONTROL | DT_END_ELLIPSIS,
    );
    DeleteObject(bold as _);
    DeleteObject(plain as _);
}

unsafe fn paint_cursor(dc: HDC, r: RECT) {
    let k = scale();
    let px = |v: f32| (v * k) as i32;
    fill(dc, r, KEY);
    let pts = [(1.0, 1.0), (1.0, 21.0), (6.5, 16.0), (10.0, 24.0), (14.5, 22.0), (11.0, 14.5), (18.0, 14.0)]
        .map(|(x, y)| POINT { x: px(x), y: px(y) });
    let b = CreateSolidBrush(rgb(157, 176, 255));
    let p = CreatePen(PS_SOLID, px(1.5).max(1), rgb(20, 24, 40));
    let (ob, op) = (SelectObject(dc, b as _), SelectObject(dc, p as _));
    Polygon(dc, pts.as_ptr(), pts.len() as i32);
    SelectObject(dc, ob);
    SelectObject(dc, op);
    DeleteObject(b as _);
    DeleteObject(p as _);
    let tag = RECT { left: px(15.0), top: px(24.0), right: px(95.0), bottom: px(43.0) };
    round(dc, tag, px(10.0), rgb(157, 176, 255), rgb(157, 176, 255), 1);
    let f = font(px(11.0), 700);
    text(dc, "Nightperch", tag, f, rgb(16, 20, 40), DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    DeleteObject(f as _);
}

unsafe fn paint_sheet(dc: HDC, r: RECT) {
    let k = scale();
    let px = |v: f32| (v * k) as i32;
    fill(dc, r, KEY);
    let (ox, oy) = (GetSystemMetrics(SM_XVIRTUALSCREEN), GetSystemMetrics(SM_YVIRTUALSCREEN));
    let ink = rgb(255, 120, 90);
    let pen = CreatePen(PS_SOLID, px(4.0), ink);
    let hollow = GetStockObject(NULL_BRUSH);
    for m in MARKS.lock().unwrap().iter() {
        let (op, ob) = (SelectObject(dc, pen as _), SelectObject(dc, hollow));
        match m {
            Mark::Circle(a) => {
                let (x, y) = (a.x - ox, a.y - oy);
                Ellipse(dc, x - px(10.0), y - px(10.0), x + a.w + px(10.0), y + a.h + px(10.0));
            }
            Mark::Box(a) => {
                let (x, y) = (a.x - ox, a.y - oy);
                RoundRect(dc, x - px(4.0), y - px(4.0), x + a.w + px(4.0), y + a.h + px(4.0), px(12.0), px(12.0));
            }
            Mark::Arrow(x, y) => {
                let (x, y) = (x - ox, y - oy);
                let (dx, dy) = (if x > r.right / 2 { -1 } else { 1 }, if y > r.bottom / 2 { -1 } else { 1 });
                MoveToEx(dc, x + dx * px(90.0), y + dy * px(90.0), std::ptr::null_mut());
                LineTo(dc, x + dx * px(8.0), y + dy * px(8.0));
                LineTo(dc, x + dx * px(34.0), y + dy * px(14.0));
                MoveToEx(dc, x + dx * px(8.0), y + dy * px(8.0), std::ptr::null_mut());
                LineTo(dc, x + dx * px(14.0), y + dy * px(34.0));
            }
            Mark::Note(x, y, s) => {
                let f = font(px(14.0), 600);
                let old = SelectObject(dc, f as _);
                let mut want = RECT { left: 0, top: 0, right: px(300.0), bottom: 0 };
                let w: Vec<u16> = s.encode_utf16().collect();
                DrawTextW(dc, w.as_ptr(), w.len() as i32, &mut want, DT_CALCRECT | DT_WORDBREAK | DT_NOPREFIX);
                SelectObject(dc, old);
                let (bw, bh) = (want.right + px(24.0), want.bottom + px(16.0));
                let x = (x - ox).clamp(0, (r.right - bw).max(0));
                let y = (y - oy).clamp(0, (r.bottom - bh).max(0));
                round(
                    dc,
                    RECT { left: x, top: y, right: x + bw, bottom: y + bh },
                    px(14.0),
                    rgb(22, 25, 31),
                    ink,
                    px(2.0),
                );
                text(
                    dc,
                    s,
                    RECT { left: x + px(12.0), top: y + px(8.0), right: x + bw - px(12.0), bottom: y + bh },
                    f,
                    rgb(245, 246, 250),
                    DT_WORDBREAK,
                );
                DeleteObject(f as _);
            }
        }
        SelectObject(dc, op);
        SelectObject(dc, ob);
    }
    DeleteObject(pen as _);
}

unsafe extern "system" fn mouse_hook(code: i32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    // injected events are our own (or another program's), not the person at the desk
    if code >= 0 && (*(lp as *const MSLLHOOKSTRUCT)).flags & LLMHF_INJECTED == 0 {
        LAST_USER.store(now(), Ordering::SeqCst);
    }
    CallNextHookEx(std::ptr::null_mut(), code, wp, lp)
}
unsafe extern "system" fn key_hook(code: i32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if code >= 0 {
        let k = &*(lp as *const KBDLLHOOKSTRUCT);
        if k.flags & LLKHF_INJECTED == 0 {
            LAST_USER.store(now(), Ordering::SeqCst);
            // Esc twice within a second stops whatever is acting
            if k.vkCode == VK_ESCAPE as u32 && wp as u32 == WM_KEYDOWN {
                let t = now();
                if t.saturating_sub(LAST_ESC.swap(t, Ordering::SeqCst)) < 1000 {
                    LAST_ESC.store(0, Ordering::SeqCst);
                    emit(Event::Click(Button::Stop));
                }
            }
        }
    }
    CallNextHookEx(std::ptr::null_mut(), code, wp, lp)
}

unsafe fn window(class: &str, ex: u32, alpha: u8) -> HWND {
    let name = wide(class);
    let instance = GetModuleHandleW(std::ptr::null());
    let mut wc: WNDCLASSW = std::mem::zeroed();
    wc.lpfnWndProc = Some(proc);
    wc.hInstance = instance;
    wc.lpszClassName = name.as_ptr();
    wc.hCursor = LoadCursorW(std::ptr::null_mut(), IDC_ARROW);
    RegisterClassW(&wc);
    // the card is opaque, so that Windows can round its corners and draw the hairline
    let layered = if alpha == 0 && class == "NightperchBar" { 0 } else { WS_EX_LAYERED };
    let w = CreateWindowExW(
        ex | layered | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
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
        if layered != 0 {
            SetLayeredWindowAttributes(w, KEY, alpha, LWA_COLORKEY | LWA_ALPHA);
        } else {
            let round_corners = DWMWCP_ROUND;
            DwmSetWindowAttribute(w, DWMWA_WINDOW_CORNER_PREFERENCE as u32, &round_corners as *const _ as *const _, 4);
            let edge = rgb(52, 52, 52);
            DwmSetWindowAttribute(w, DWMWA_BORDER_COLOR as u32, &edge as *const _ as *const _, 4);
        }
        SetWindowDisplayAffinity(w, WDA_EXCLUDEFROMCAPTURE);
    }
    w
}

unsafe fn apply() {
    let bar = BAR.load(Ordering::SeqCst) as HWND;
    let h = HUD.lock().unwrap().clone().unwrap_or_default();
    let host = HOST.load(Ordering::SeqCst) as HWND;
    if !h.show {
        ShowWindow(bar, SW_HIDE);
        KillTimer(host, 4);
        LEFT.store(false, Ordering::SeqCst);
        return;
    }
    let k = scale();
    let (w, hh) = ((470.0 * k) as i32, (156.0 * k) as i32);
    let mut area: RECT = std::mem::zeroed();
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &mut area as *mut RECT as *mut _, 0);
    let gap = (16.0 * k) as i32;
    let x = if LEFT.load(Ordering::SeqCst) { area.left + gap } else { area.right - w - gap };
    SetWindowPos(bar, HWND_TOPMOST, x, area.bottom - hh - gap, w, hh, SWP_NOACTIVATE | SWP_SHOWWINDOW);
    SetTimer(host, 4, 40, None);
    InvalidateRect(bar, std::ptr::null(), 0);
}

unsafe extern "system" fn proc(w: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    static HOOKS: Mutex<(isize, isize)> = Mutex::new((0, 0));
    let me = w as isize;
    match msg {
        APPLY => apply(),
        GO => {
            SetTimer(w, 1, 12, None);
        }
        DRAW => {
            let sheet = SHEET.load(Ordering::SeqCst) as HWND;
            if MARKS.lock().unwrap().is_empty() {
                ShowWindow(sheet, SW_HIDE);
                KillTimer(w, 3);
            } else {
                SetWindowPos(
                    sheet,
                    HWND_TOPMOST,
                    GetSystemMetrics(SM_XVIRTUALSCREEN),
                    GetSystemMetrics(SM_YVIRTUALSCREEN),
                    GetSystemMetrics(SM_CXVIRTUALSCREEN),
                    GetSystemMetrics(SM_CYVIRTUALSCREEN),
                    SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
                InvalidateRect(sheet, std::ptr::null(), 0);
                SetTimer(w, 3, 30_000, None);
            }
        }
        HOOK => {
            let mut h = HOOKS.lock().unwrap();
            if h.0 != 0 {
                UnhookWindowsHookEx(h.0 as HHOOK);
                UnhookWindowsHookEx(h.1 as HHOOK);
                *h = (0, 0);
            }
            if wp != 0 {
                let m = GetModuleHandleW(std::ptr::null());
                *h = (
                    SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_hook), m, 0) as isize,
                    SetWindowsHookExW(WH_KEYBOARD_LL, Some(key_hook), m, 0) as isize,
                );
            }
        }
        WM_TIMER => match wp {
            1 => {
                let Some((from, to, t0)) = *GLIDE.lock().unwrap() else {
                    KillTimer(w, 1);
                    return 0;
                };
                let t = (t0.elapsed().as_millis() as f32 / GLIDE_MS as f32).min(1.0);
                let e = 1.0 - (1.0 - t).powi(3);
                let x = from.0 + ((to.0 - from.0) as f32 * e) as i32;
                let y = from.1 + ((to.1 - from.1) as f32 * e) as i32;
                let k = scale();
                SetWindowPos(
                    CURSOR.load(Ordering::SeqCst) as HWND,
                    HWND_TOPMOST,
                    x,
                    y,
                    (100.0 * k) as i32,
                    (46.0 * k) as i32,
                    SWP_NOACTIVATE | SWP_SHOWWINDOW,
                );
                if t >= 1.0 {
                    KillTimer(w, 1);
                    SetTimer(w, 2, 2500, None);
                }
            }
            2 => {
                KillTimer(w, 2);
                ShowWindow(CURSOR.load(Ordering::SeqCst) as HWND, SW_HIDE);
            }
            4 => {
                InvalidateRect(BAR.load(Ordering::SeqCst) as HWND, std::ptr::null(), 0);
            }
            3 => {
                MARKS.lock().unwrap().clear();
                PostMessageW(w, DRAW, 0, 0);
            }
            _ => {}
        },
        WM_HOTKEY => emit(Event::Talk),
        WM_PAINT if me == BAR.load(Ordering::SeqCst) => buffered(w, |dc, r| paint_bar(dc, r)),
        WM_PAINT if me == CURSOR.load(Ordering::SeqCst) => buffered(w, |dc, r| paint_cursor(dc, r)),
        WM_PAINT if me == SHEET.load(Ordering::SeqCst) => buffered(w, |dc, r| paint_sheet(dc, r)),
        WM_MOUSEACTIVATE => return MA_NOACTIVATE as LRESULT,
        WM_LBUTTONUP if me == BAR.load(Ordering::SeqCst) => {
            let (x, y) = ((lp & 0xFFFF) as i16 as i32, ((lp >> 16) & 0xFFFF) as i16 as i32);
            let hit = BUTTONS
                .lock()
                .unwrap()
                .iter()
                .find(|(r, _)| x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h)
                .map(|b| b.1);
            if let Some(b) = hit {
                emit(Event::Click(b));
            }
        }
        _ => return DefWindowProcW(w, msg, wp, lp),
    }
    0
}

/// Create the (hidden) windows and register the talk shortcut.
pub fn start() {
    std::thread::spawn(|| unsafe {
        let host = window("NightperchOverlayHost", 0, 0);
        let bar = window("NightperchBar", 0, 0);
        let cursor = window("NightperchPointer", WS_EX_TRANSPARENT, 255);
        let sheet = window("NightperchMarks", WS_EX_TRANSPARENT, 235);
        BAR.store(bar as isize, Ordering::SeqCst);
        CURSOR.store(cursor as isize, Ordering::SeqCst);
        SHEET.store(sheet as isize, Ordering::SeqCst);
        HOST.store(host as isize, Ordering::SeqCst);
        RegisterHotKey(host, 2, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_SPACE as u32);
        apply();
        let mut m: MSG = std::mem::zeroed();
        while GetMessageW(&mut m, std::ptr::null_mut(), 0, 0) > 0 {
            TranslateMessage(&m);
            DispatchMessageW(&m);
        }
    });
}
