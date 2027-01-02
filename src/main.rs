#![windows_subsystem = "windows"]
mod a2ui;
mod anim;
mod apiserver;
mod app;
mod art;
mod attach;
mod autostart;
mod blocks;
mod browser;
mod calls;
mod cfg;
mod chat;
mod coder;
mod codetools;
mod compare;
mod contain;
mod data;
mod desk;
mod docs;
mod dump;
mod engine;
mod enhance;
mod extract;
mod feat;
mod fetch;
mod flight;
mod flightview;
mod gguf;
mod git;
mod gitui;
mod guard;
mod hf;
mod hftoken;
mod icons;
mod live;
mod livecall;
mod liveui;
mod llm;
mod lsp;
mod mcp;
mod memory;
mod menu;
mod mermaid;
mod monitor;
mod neural;
mod newws;
mod og;
mod overlay;
mod pairing;
mod pc;
mod pixels;
mod planui;
mod receipts;
mod rewind;
mod rich;
mod runtime;
mod schedule;
mod search;
mod secret;
mod shelf;
mod side;
mod skills;
mod slash;
mod squeeze;
mod store;
mod studio;
mod theme;
mod tools;
mod tray;
mod ui;
mod ui2;
mod ui3;
mod ui_compare;
mod update;
mod update_ui;
mod voice;

use app::{App, Msg};
use iced::{window, Size, Task};

fn update(app: &mut App, m: Msg) -> Task<Msg> {
    let quiet = matches!(
        m,
        Msg::Frame(_)
            | Msg::Hover(_)
            | Msg::Unhover(_)
            | Msg::HoverMessage(_)
            | Msg::UnhoverMessage(_)
            | Msg::Scrolled(_)
            | Msg::ThinkScrolled(_)
            | Msg::ScrubHover(_)
            | Msg::ScrubLeave(_)
            | Msg::TaskHover(_)
            | Msg::TaskLeave(_)
            | Msg::SampleUsage
            | Msg::Og(og::app::Msg::AnimTick | og::app::Msg::RefreshVram | og::app::Msg::VramTick(_))
            | Msg::Usage(_)
            | Msg::Voice(crate::voice::Event::Level(_) | crate::voice::Event::Out(_))
    );
    let t = app.update(m);
    // the task it returns unloads the engine's model when the app is resting in the tray
    let t = if quiet { t } else { Task::batch([t, app.after_update()]) };
    let t = if quiet { t } else { Task::batch([t, app.git_watch()]) };
    let t = if app.take_scan() { Task::batch([t, App::scan_task()]) } else { t };
    Task::batch([t, app.take_headers(), app.take_diagrams()])
}

fn main() -> iced::Result {
    if let Some(i) = std::env::args().position(|a| a == "--dump-prompt") {
        let out = std::env::args().nth(i + 1).unwrap_or_else(|| "Prompt.md".into());
        dump::write(&out);
        return Ok(());
    }
    theme::match_screen_text();
    // Direct3D 12 keeps far less memory than the backend wgpu would pick; an explicit choice still wins
    #[cfg(windows)]
    if std::env::var_os("WGPU_BACKEND").is_none() {
        std::env::set_var("WGPU_BACKEND", "dx12");
    }
    // before anything can be started
    contain::contain();
    og::sweep_strays();
    // a second launch just brings the running window forward
    if !tray::claim(autostart::in_tray()) {
        return Ok(());
    }
    iced::daemon(boot, update, App::view_for)
        .title(|_: &App, _: window::Id| "Nightperch".to_string())
        .subscription(App::subscription)
        .theme(|_: &App, _: window::Id| theme::theme())
        .default_font(ui::sans())
        .antialiasing(true)
        .run()
}

fn boot() -> (App, Task<Msg>) {
    let (mut app, task) = App::boot();
    let mut settings = main_window();
    // started at sign-in to wait in the tray: the window is made, but not shown until asked for
    if autostart::in_tray() {
        settings.visible = false;
        app.hidden = true;
        app.focused = false;
        app.splash = None;
    }
    let (id, open) = window::open(settings);
    app.main_id = id;
    (app, Task::batch([open.map(|_| Msg::Noop), task]))
}

fn main_window() -> window::Settings {
    window::Settings {
        icon: window::icon::from_file_data(include_bytes!("../assets/nightperch-256.png"), None).ok(),
        size: Size::new(1360.0, 860.0),
        min_size: Some(Size::new(1100.0, 700.0)),
        exit_on_close_request: false,
        decorations: false,
        transparent: false,
        position: window::Position::Centered,
        platform_specific: window::settings::PlatformSpecific {
            undecorated_shadow: true,
            corner_preference: window::settings::platform::CornerPreference::Round,
            ..Default::default()
        },
        ..Default::default()
    }
}
