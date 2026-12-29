//! The window, the tray and Escape.
use super::*;

impl App {
    pub(super) fn window_msg(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            Msg::Win(id, e) => {
                let main = id == self.main_id;
                match e {
                    window::Event::FileDropped(p) => return self.update(Msg::Attach(vec![p])),
                    window::Event::Focused if main => return self.update(Msg::Focus(true)),
                    window::Event::Unfocused if main => return self.update(Msg::Focus(false)),
                    _ => {}
                }
            }
            Msg::CloseWindow(id) => {
                return if id == self.main_id { self.update(Msg::CloseRequested) } else { self.close_float() }
            }
            // Esc also goes back from a page, once nothing is open on top of it
            Msg::Escape(id)
                if self.screen.has_pages()
                    && self.sheet_layer().is_none()
                    && self.new_ws.is_none()
                    && !crate::desk::float::is_float(id)
                    && self.pop.is_none()
                    && self.dialog.is_none()
                    && self.menu.is_none() =>
            {
                return self.update(Msg::Go(self.set_back))
            }
            Msg::Escape(id) if self.feat.flight.is_some() && !crate::desk::float::is_float(id) => self.feat.flight = None,
            Msg::Escape(id) if self.new_ws.is_some() && !crate::desk::float::is_float(id) => self.new_ws = None,
            Msg::Escape(id) => {
                return if crate::desk::float::is_float(id) && self.pop.is_none() && self.dialog.is_none() {
                    self.close_float()
                } else {
                    self.update(Msg::Ui(crate::menu::Act::Cancel))
                }
            }
            Msg::WinDrag => return self.main_win().and_then(window::drag),
            Msg::WinMin => return self.main_win().and_then(|id| window::minimize(id, true)),
            Msg::WinMax => {
                self.maximized = !self.maximized;
                return self.main_win().and_then(window::toggle_maximize);
            }
            Msg::WinResize(d) => return self.main_win().and_then(move |id| window::drag_resize(id, d)),
            Msg::CloseRequested => {
                if self.settings.tray_close && crate::tray::available() {
                    if !self.tray_told && self.store.kv_get("tray_told").is_none() {
                        crate::tray::notice();
                        self.store.kv_set("tray_told", "1");
                    }
                    self.tray_told = true;
                    return self.hide_window();
                }
                return self.update(Msg::Quit);
            }
            Msg::Quit => {
                // vanish instantly, then tear down off the UI thread and exit hard (never wait on locks or the async runtime)
                crate::tray::remove_icon();
                // exiting closes the job every managed process is in, which ends them all
                std::thread::spawn(|| std::process::exit(0));
                return self.main_win().and_then(|id| window::set_mode(id, window::Mode::Hidden));
            }
            Msg::Tray(e) => match e {
                crate::tray::Event::Show => return self.show_window(),
                crate::tray::Event::Voice => return self.call_up(),
                crate::tray::Event::Assistant => return self.open_assistant(),
                // the shortcut puts the app away again when it is already in front
                crate::tray::Event::Summon => {
                    return if self.focused && !self.hidden {
                        if self.settings.tray_close && crate::tray::available() {
                            self.hide_window()
                        } else {
                            self.focused = false;
                            self.main_win().and_then(|id| window::minimize(id, true))
                        }
                    } else {
                        self.show_window()
                    }
                }
                crate::tray::Event::NewChat => {
                    let t = self.update(Msg::NewBlank);
                    return Task::batch([t, self.show_window()]);
                }
                crate::tray::Event::Quit => return self.update(Msg::Quit),
                crate::tray::Event::Hotkey(r) => {
                    if let Err(e) = r {
                        self.toast(e, true);
                    }
                }
            },
            Msg::ToggleTrayClose => {
                self.settings.tray_close = !self.settings.tray_close;
                self.save_settings();
            }
            Msg::SetAutostart(mode) => match crate::autostart::set(mode) {
                Ok(()) => {
                    self.settings.autostart = mode;
                    self.save_settings();
                }
                Err(e) => self.toast(format!("Could not change what starts at sign-in: {e}"), true),
            },
            Msg::SetHotkey(k) => {
                self.settings.hotkey = k;
                self.save_settings();
                crate::tray::set_hotkey(&self.settings.hotkey);
            }
            // `update` sends only the messages above
            _ => {}
        }
        Task::none()
    }
}
