#![windows_subsystem = "windows"]
mod anim; mod app; mod art; mod cfg; mod gguf; mod browser; mod calls; mod chat; mod contain; mod data; mod dump; mod engine; mod guard; mod monitor; mod hf; mod icons; mod live; mod livecall; mod liveui; mod llm; mod mcp; mod memory; mod menu; mod neural; mod overlay; mod pc; mod runtime; mod search; mod skills; mod slash; mod attach; mod squeeze; mod store; mod theme; mod tools; mod tray; mod ui; mod ui2; mod ui3; mod voice; mod update; mod update_ui; mod a2ui; mod blocks; mod mermaid; mod rich; mod feat; mod flight; mod receipts; mod fetch; mod hftoken; mod rewind; mod schedule;

use app::{App, Msg};
use iced::{window, Size, Task};

fn update(app: &mut App, m: Msg) -> Task<Msg> {
    let quiet = matches!(m, Msg::Frame(_) | Msg::Hover(_) | Msg::Unhover(_) | Msg::HoverMsg(_) | Msg::UnhoverMsg(_) | Msg::Scrolled(_) | Msg::ThinkScrolled(_) | Msg::ScrubHover(_) | Msg::ScrubLeave(_) | Msg::SampleUsage | Msg::Usage(_) | Msg::Voice(crate::voice::Event::Level(_) | crate::voice::Event::Out(_)));
    let t = app.update(m);
    // the task it returns unloads the engine's model when the app is resting in the tray
    let t = if quiet { t } else { Task::batch([t, app.after_update()]) };
    let t = if app.take_scan() { Task::batch([t, App::scan_task()]) } else { t };
    Task::batch([t, app.take_headers(), app.take_diagrams()])
}

fn main() -> iced::Result {
    if let Some(i) = std::env::args().position(|a| a == "--dump-prompt") {
        let out = std::env::args().nth(i + 1).unwrap_or_else(|| "Prompt.md".into());
        dump::write(&out);
        return Ok(());
    }
    // before anything can be started
    contain::contain();
    // a second launch just brings the running window forward
    if !tray::claim() { return Ok(()); }
    iced::application(App::boot, update, App::view)
        .title("Nightperch")
        .subscription(App::subscription)
        .theme(|_: &App| theme::theme())
        .default_font(ui::sans())
        .antialiasing(true)
        .window(window::Settings { icon: window::icon::from_file_data(include_bytes!("../assets/nightperch-256.png"), None).ok(), size: Size::new(1360.0, 860.0), min_size: Some(Size::new(1100.0, 700.0)), exit_on_close_request: false, decorations: false, transparent: false, position: window::Position::Centered, platform_specific: window::settings::PlatformSpecific { undecorated_shadow: true, corner_preference: window::settings::platform::CornerPreference::Round, ..Default::default() }, ..Default::default() })
        .run()
}
