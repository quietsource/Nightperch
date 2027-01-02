use iced::widget::svg;
use iced::{Color, Element, Length};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

fn body(name: &str) -> &'static str {
    match name {
        "grip" => r#"<path d="M9 5h.01M15 5h.01M9 12h.01M15 12h.01M9 19h.01M15 19h.01" stroke-width="3.4"/>"#,
        "upload" => r#"<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12"/>"#,
        "gear" => {
            r#"<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>"#
        }
        "branch" => r#"<path d="M6 3v12"/><circle cx="18" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M18 9a9 9 0 0 1-9 9"/>"#,
        "at" => r#"<circle cx="12" cy="12" r="4"/><path d="M16 8v5a3 3 0 0 0 6 0v-1a10 10 0 1 0-4 8"/>"#,
        "pin" => {
            r#"<path d="M12 17v5M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/>"#
        }
        "copy" => {
            r#"<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>"#
        }
        "clock" => r#"<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>"#,
        "route" => {
            r#"<circle cx="6" cy="19" r="2.5"/><circle cx="18" cy="5" r="2.5"/><path d="M8.5 19h7a3.5 3.5 0 0 0 0-7h-7a3.5 3.5 0 0 1 0-7h7"/>"#
        }
        "undo" => r#"<path d="M3 7v6h6"/><path d="M21 17a9 9 0 0 0-9-9 9 9 0 0 0-6 2.3L3 13"/>"#,
        "refresh" => {
            r#"<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/>"#
        }
        "up" => r#"<path d="m18 15-6-6-6 6"/>"#,
        "minus" => r#"<path d="M5 12h14"/>"#,
        "pause" => r#"<path d="M9 5v14M15 5v14"/>"#,
        "play" => r#"<path d="M8 5.5v13l10-6.5z"/>"#,
        "square" => r#"<rect x="5" y="5" width="14" height="14" rx="2.5"/>"#,
        "plus" => r#"<path d="M12 5v14M5 12h14"/>"#,
        "send" => r#"<path d="M12 19V5M5 12l7-7 7 7"/>"#,
        "stop" => r##"<rect x="6" y="6" width="12" height="12" rx="2.5" fill="#fff"/>"##,
        "folder" => {
            r#"<path d="M4 20h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13c0 1.1.9 2 2 2Z"/>"#
        }
        "chat" => r#"<path d="M7.9 20A9 9 0 1 0 4 16.1L2 22Z"/>"#,
        // the studios' mark: a picture resolving out of noise
        "studio" => {
            r##"<g fill="#fff" stroke="none"><rect x="1.0" y="1.0" width="4.75" height="4.75" rx="1.1" fill-opacity=".16"/><rect x="6.75" y="1.0" width="4.75" height="4.75" rx="1.1" fill-opacity=".16"/><rect x="12.5" y="1.0" width="4.75" height="4.75" rx="1.1" fill-opacity=".3"/><rect x="18.25" y="1.0" width="4.75" height="4.75" rx="1.1" fill-opacity=".55"/><rect x="1.0" y="6.75" width="4.75" height="4.75" rx="1.1" fill-opacity=".16"/><rect x="6.75" y="6.75" width="4.75" height="4.75" rx="1.1" fill-opacity=".3"/><rect x="12.5" y="6.75" width="4.75" height="4.75" rx="1.1" fill-opacity=".55"/><rect x="18.25" y="6.75" width="4.75" height="4.75" rx="1.1" fill-opacity="1"/><rect x="1.0" y="12.5" width="4.75" height="4.75" rx="1.1" fill-opacity=".3"/><rect x="6.75" y="12.5" width="4.75" height="4.75" rx="1.1" fill-opacity=".55"/><rect x="12.5" y="12.5" width="4.75" height="4.75" rx="1.1" fill-opacity="1"/><rect x="18.25" y="12.5" width="4.75" height="4.75" rx="1.1" fill-opacity="1"/><rect x="1.0" y="18.25" width="4.75" height="4.75" rx="1.1" fill-opacity=".55"/><rect x="6.75" y="18.25" width="4.75" height="4.75" rx="1.1" fill-opacity="1"/><rect x="12.5" y="18.25" width="4.75" height="4.75" rx="1.1" fill-opacity="1"/><rect x="18.25" y="18.25" width="4.75" height="4.75" rx="1.1" fill-opacity="1"/></g>"##
        }
        "image" => r#"<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/>"#,
        "music" => r#"<path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>"#,
        "video" => r#"<rect x="2" y="5" width="15" height="14" rx="2"/><path d="m17 10 5-3v10l-5-3z"/>"#,
        "box" => r#"<path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5M12 22V12"/>"#,
        "cpu" => {
            r#"<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>"#
        }
        "layers" => {
            r#"<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>"#
        }
        "sparkles" => {
            r#"<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/><path d="M20 3v4M22 5h-4M4 17v2M5 18H3"/>"#
        }
        "sliders" => r#"<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>"#,
        "search" => r#"<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>"#,
        "download" => r#"<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3"/>"#,
        "shield" => {
            r#"<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>"#
        }
        "down" => r#"<path d="m6 9 6 6 6-6"/>"#,
        "left" => r#"<path d="m15 18-6-6 6-6"/>"#,
        "right" => r#"<path d="m9 18 6-6-6-6"/>"#,
        "x" => r#"<path d="M18 6 6 18M6 6l12 12"/>"#,
        "trash" => r#"<path d="M3 6h18M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>"#,
        "terminal" => r#"<path d="m4 17 6-6-6-6M12 19h8"/>"#,
        "pointer" => {
            r#"<path d="M4.04 4.69a.5.5 0 0 1 .65-.65l16 6.5a.5.5 0 0 1-.06.94l-6.12 1.58a2 2 0 0 0-1.44 1.44l-1.58 6.12a.5.5 0 0 1-.95.06z"/>"#
        }
        "globe" => {
            r#"<circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>"#
        }
        "mic" => r#"<rect x="9" y="2" width="6" height="12" rx="3"/><path d="M19 10v1a7 7 0 0 1-14 0v-1M12 18v4"/>"#,
        "monitor" => r#"<rect x="2" y="3" width="20" height="14" rx="2"/><path d="M8 21h8M12 17v4"/>"#,
        "check" => r#"<path d="M20 6 9 17l-5-5"/>"#,
        "plug" => r#"<path d="M12 22v-5M9 8V2M15 8V2M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8Z"/>"#,
        "grid" => {
            r#"<rect width="7" height="7" x="3" y="3" rx="1.5"/><rect width="7" height="7" x="14" y="3" rx="1.5"/><rect width="7" height="7" x="14" y="14" rx="1.5"/><rect width="7" height="7" x="3" y="14" rx="1.5"/>"#
        }
        "pencil" => r#"<path d="M17 3a2.85 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/>"#,
        "wrench" => {
            r#"<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>"#
        }
        "panel" => r#"<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M15 3v18"/>"#,
        "file" => {
            r#"<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4M8 13h8M8 17h8"/>"#
        }
        "bolt" => r#"<path d="M13 2 3 14h9l-1 8 10-12h-9z"/>"#,
        "brain" => {
            r#"<path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/><path d="M12 5v13"/>"#
        }
        _ => r#"<circle cx="12" cy="12" r="3"/>"#,
    }
}

fn window_glyph(name: &str) -> Option<&'static str> {
    Some(match name {
        "win-min" => r#"<path d="M0 5.5h10" shape-rendering="crispEdges"/>"#,
        "win-max" => r#"<rect x="0.5" y="0.5" width="9" height="9" rx="1.2"/>"#,
        "win-restore" => {
            r#"<rect x="0.5" y="2.5" width="7" height="7" rx="1.2"/><path d="M2.5 2.4V1.8A1.3 1.3 0 0 1 3.8 0.5H8A1.5 1.5 0 0 1 9.5 2v4.2a1.3 1.3 0 0 1-1.3 1.3h-.6"/>"#
        }
        "win-close" => r#"<path d="M0.5 0.5l9 9M9.5 0.5l-9 9"/>"#,
        _ => return None,
    })
}

fn handle(name: &'static str) -> svg::Handle {
    static C: OnceLock<Mutex<HashMap<&'static str, svg::Handle>>> = OnceLock::new();
    let m = C.get_or_init(|| Mutex::new(HashMap::new()));
    m.lock().unwrap().entry(name).or_insert_with(|| {
        if let Some(win) = window_glyph(name) {
            // caption buttons: drawn on a 10px grid with 1px strokes, so they stay sharp at their real size
            return svg::Handle::from_memory(format!(r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10" fill="none" stroke="#fff" stroke-width="1">{win}</svg>"##).into_bytes());
        }
        let s = format!(r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">{}</svg>"##, body(name));
        svg::Handle::from_memory(s.into_bytes())
    }).clone()
}

pub fn icon<'a, M: 'a>(name: &'static str, size: f32, color: Color) -> Element<'a, M> {
    let c = crate::theme::fade(color);
    svg(handle(name))
        .width(Length::Fixed(size))
        .height(Length::Fixed(size))
        .style(move |_, _| svg::Style { color: Some(c) })
        .into()
}
