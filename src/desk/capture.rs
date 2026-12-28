//! Pictures of what is on screen, taken when asked: a window, a display, or a dragged area. And
//! the words in a picture, read by Windows itself, for models that cannot see.
use super::win::Rect;
use crate::data;
use std::path::{Path, PathBuf};
use windows_sys::Win32::Foundation::{HWND, LPARAM, RECT};
use windows_sys::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::Storage::Xps::PrintWindow;
use windows_sys::Win32::UI::WindowsAndMessaging::*;

/// Wide enough to read, small enough to send.
const MAX_SIDE: i32 = 1800;

/// Every display, left to right.
pub fn displays() -> Vec<Rect> {
    unsafe extern "system" fn each(m: HMONITOR, _: HDC, _: *mut RECT, lp: LPARAM) -> i32 {
        let list = &mut *(lp as *mut Vec<Rect>);
        let mut mi: MONITORINFO = std::mem::zeroed();
        mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
        if GetMonitorInfoW(m, &mut mi) != 0 {
            let r = mi.rcMonitor;
            list.push(Rect { x: r.left, y: r.top, w: r.right - r.left, h: r.bottom - r.top });
        }
        1
    }
    let mut list: Vec<Rect> = vec![];
    unsafe {
        EnumDisplayMonitors(std::ptr::null_mut(), std::ptr::null(), Some(each), &mut list as *mut _ as LPARAM);
    }
    list.sort_by_key(|r| (r.x, r.y));
    list
}

unsafe fn save(mem: HDC, bmp: HBITMAP, w: i32, h: i32) -> Result<PathBuf, String> {
    let mut bi: BITMAPINFO = std::mem::zeroed();
    bi.bmiHeader = BITMAPINFOHEADER {
        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
        biWidth: w,
        biHeight: -h,
        biPlanes: 1,
        biBitCount: 32,
        biCompression: BI_RGB,
        ..std::mem::zeroed()
    };
    let mut bgra = vec![0u8; (w * h * 4) as usize];
    if GetDIBits(mem, bmp, 0, h as u32, bgra.as_mut_ptr().cast(), &mut bi, DIB_RGB_COLORS) == 0 {
        return Err("the picture could not be read".into());
    }
    let rgb: Vec<u8> = bgra.as_chunks::<4>().0.iter().flat_map(|p| [p[2], p[1], p[0]]).collect();
    let path = data::shots_dir().join(format!("capture-{}-{}.jpg", data::now(), &data::new_id()[..6]));
    let file = std::fs::File::create(&path).map_err(|e| e.to_string())?;
    image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::BufWriter::new(file), 88)
        .encode(&rgb, w as u32, h as u32, image::ExtendedColorType::Rgb8)
        .map_err(|e| e.to_string())?;
    Ok(path)
}

/// Copy part of `from` (starting at x, y) into a picture no larger than `MAX_SIDE`.
unsafe fn shrink(from: HDC, x: i32, y: i32, w: i32, h: i32) -> Result<PathBuf, String> {
    let k = (MAX_SIDE as f32 / w.max(h) as f32).min(1.0);
    let (dw, dh) = (((w as f32 * k) as i32).max(1), ((h as f32 * k) as i32).max(1));
    let screen = GetDC(std::ptr::null_mut());
    let mem = CreateCompatibleDC(screen);
    let bmp = CreateCompatibleBitmap(screen, dw, dh);
    let old = SelectObject(mem, bmp as _);
    SetStretchBltMode(mem, HALFTONE);
    let ok = StretchBlt(mem, 0, 0, dw, dh, from, x, y, w, h, SRCCOPY | CAPTUREBLT);
    SelectObject(mem, old);
    let out =
        if ok == 0 { Err("the screen could not be captured (is it locked?)".into()) } else { save(mem, bmp, dw, dh) };
    DeleteObject(bmp as _);
    DeleteDC(mem);
    ReleaseDC(std::ptr::null_mut(), screen);
    out
}

pub fn area(r: Rect) -> Result<PathBuf, String> {
    if r.w < 4 || r.h < 4 {
        return Err("that area is too small".into());
    }
    unsafe {
        let screen = GetDC(std::ptr::null_mut());
        let out = shrink(screen, r.x, r.y, r.w, r.h);
        ReleaseDC(std::ptr::null_mut(), screen);
        out
    }
}

/// One window as it looks, even when something is in front of it.
pub fn window(window: isize) -> Result<PathBuf, String> {
    let w = window as HWND;
    unsafe {
        if IsWindow(w) == 0 {
            return Err("that window has closed".into());
        }
        if IsIconic(w) != 0 {
            return Err("that window is minimised".into());
        }
        let mut whole: RECT = std::mem::zeroed();
        GetWindowRect(w, &mut whole);
        // the part that shows, without the invisible resize border
        let mut seen = whole;
        DwmGetWindowAttribute(
            w,
            DWMWA_EXTENDED_FRAME_BOUNDS as u32,
            &mut seen as *mut RECT as *mut _,
            std::mem::size_of::<RECT>() as u32,
        );
        let (ww, wh) = (whole.right - whole.left, whole.bottom - whole.top);
        if ww < 4 || wh < 4 {
            return Err("that window has no size".into());
        }
        let screen = GetDC(std::ptr::null_mut());
        let mem = CreateCompatibleDC(screen);
        let bmp = CreateCompatibleBitmap(screen, ww, wh);
        let old = SelectObject(mem, bmp as _);
        let ok = PrintWindow(w, mem, 2 /* PW_RENDERFULLCONTENT */);
        let out = if ok == 0 {
            Err("that window would not be pictured".into())
        } else {
            shrink(mem, seen.left - whole.left, seen.top - whole.top, seen.right - seen.left, seen.bottom - seen.top)
        };
        SelectObject(mem, old);
        DeleteObject(bmp as _);
        DeleteDC(mem);
        ReleaseDC(std::ptr::null_mut(), screen);
        out
    }
}

/// The words in a picture (Windows' own text recognition, on this PC).
pub fn read_text(path: &Path) -> Option<String> {
    use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
    use windows::Media::Ocr::OcrEngine;
    use windows::Storage::Streams::DataWriter;
    let mut picture = image::open(path).ok()?;
    let limit = OcrEngine::MaxImageDimension().ok()?;
    if picture.width().max(picture.height()) > limit {
        picture = picture.thumbnail(limit, limit);
    }
    let mut pixels = picture.to_rgba8();
    for p in pixels.pixels_mut() {
        p.0.swap(0, 2);
    }
    let (w, h) = pixels.dimensions();
    let out = (|| -> windows::core::Result<String> {
        let writer = DataWriter::new()?;
        writer.WriteBytes(pixels.as_raw())?;
        let bitmap = SoftwareBitmap::CreateCopyFromBuffer(
            &writer.DetachBuffer()?,
            BitmapPixelFormat::Bgra8,
            w as i32,
            h as i32,
        )?;
        let found = OcrEngine::TryCreateFromUserProfileLanguages()?.RecognizeAsync(&bitmap)?.join()?;
        let mut text = String::new();
        for line in found.Lines()? {
            text.push_str(&line.Text()?.to_string());
            text.push('\n');
        }
        Ok(text)
    })();
    out.ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
}

#[cfg(test)]
mod tests {
    #[test]
    fn displays_are_listed_left_to_right() {
        let d = super::displays();
        assert!(d.windows(2).all(|w| (w[0].x, w[0].y) <= (w[1].x, w[1].y)));
    }
}
