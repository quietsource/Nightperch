//! Nightperch outside its own window: Smart Dictation, Smart Highlight, Smart Autocomplete and
//! the Desktop Assistant. All of them work with the model and the voice engine on this PC.
pub mod assistant;
pub mod capture;
pub mod complete;
pub mod dictate;
pub mod float;
pub mod highlight;
pub mod win;

use crate::app::{App, Msg};
use iced::Task;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub struct Desk {
    pub dictate: dictate::Settings,
    pub highlight: highlight::Settings,
    pub complete: complete::Settings,
    pub assistant: assistant::Settings,
}

#[derive(Clone, Debug)]
pub enum Act {
    Event(win::Event),
    Dictate(dictate::Act),
    Highlight(highlight::Act),
    Assistant(assistant::Act),
    Complete(complete::Act),
}

/// Live state, not saved.
#[derive(Default)]
pub struct State {
    pub dictate: dictate::State,
    pub highlight: highlight::State,
    pub complete: complete::State,
    pub assistant: assistant::State,
    pub float: Option<(iced::window::Id, float::Kind)>,
}

impl App {
    /// Register the shortcuts and hooks for what is switched on.
    pub fn desk_sync(&self) {
        // a look at one screen must not take keys away from the person's own Nightperch
        if std::env::var_os("NIGHTPERCH_SCREEN").is_some() {
            return;
        }
        let d = &self.settings.desk;
        win::configure(win::Want {
            dictate: if d.dictate.on { d.dictate.hotkey.clone() } else { String::new() },
            highlight: d.highlight.on,
            complete: d.complete.on,
            assistant: if d.assistant.on { d.assistant.hotkey.clone() } else { String::new() },
        });
    }

    /// Another program holds a shortcut. Dictation moves to the next free one by itself.
    fn hotkey_taken(&mut self, key: String) {
        let label = |k: &str| {
            dictate::HOTKEYS
                .iter()
                .chain(assistant::HOTKEYS.iter())
                .find(|h| h.0 == k)
                .map(|h| h.1.to_string())
                .unwrap_or_else(|| k.to_uppercase())
        };
        let why = if key == "alt+z" { " (NVIDIA's overlay uses it)" } else { "" };
        if key == self.settings.desk.dictate.hotkey {
            self.desk.dictate.taken.push(key.clone());
            let next = ["alt+shift+z", "ctrl+alt+d", "win+shift+d"]
                .into_iter()
                .find(|k| !self.desk.dictate.taken.iter().any(|t| t == k));
            if let Some(next) = next {
                self.settings.desk.dictate.hotkey = next.into();
                self.save_settings();
                self.desk_sync();
                return self
                    .toast(format!("{} is in use{why}, so Dictation is now {}.", label(&key), label(next)), false);
            }
        }
        self.toast(format!("{} is in use{why}. Pick another shortcut in Settings.", label(&key)), true);
    }

    pub fn desk_act(&mut self, a: Act) -> Task<Msg> {
        match a {
            Act::Dictate(a) => return self.dictate_act(a),
            Act::Highlight(a) => return self.highlight_act(a),
            Act::Assistant(a) => return self.assistant_act(a),
            Act::Complete(a) => return self.complete_act(a),
            Act::Event(e) => match e {
                win::Event::Dictate => return self.dictate_key(),
                win::Event::Held => self.dictate_held(),
                win::Event::Typed => return self.complete_typed(),
                win::Event::Accept => return self.complete_accept(),
                win::Event::AcceptWord => return self.complete_accept_word(),
                win::Event::Clicked | win::Event::Focused => return self.complete_focused(),
                win::Event::Selected(x, y) => return self.highlight_selected(x, y),
                win::Event::DotClick => return self.highlight_dot(),
                win::Event::Assistant => {
                    return if self.float_kind() == Some(float::Kind::Assistant) {
                        self.close_float()
                    } else {
                        self.open_assistant()
                    }
                }
                win::Event::Area(r) => return self.capture(assistant::Shot::Area(r)),
                win::Event::AreaCancel => return self.assistant_reshow(),
                win::Event::Submit | win::Event::BarStop => self.dictate_finish(),
                win::Event::Cancel | win::Event::BarCancel => self.dictate_cancel(),
                win::Event::HotkeyTaken(k) => self.hotkey_taken(k),
            },
        }
        Task::none()
    }
}
