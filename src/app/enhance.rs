//! Enhance prompts: what happens between typing a message and the chat's model reading it.
use super::*;
use crate::enhance;

#[derive(Clone, Debug)]
pub enum Enh {
    Toggle,
    Auto(bool),
    Fetched(Result<(), String>),
    /// the button beside the composer, and taking its work back
    Draft,
    Undo,
    Drafted(String, Result<String, String>),
    /// an automatic rewrite came back, for the send with this number
    Ready(u64, Result<String, String>),
    Cancel,
    /// show the other wording in a sent bubble
    Flip(i64),
}

/// A message waiting on the prompt model before it is sent.
pub struct Waiting {
    pub ticket: u64,
    typed: String,
    conv: Option<String>,
}

#[derive(Default)]
pub struct State {
    pub waiting: Option<Waiting>,
    /// the button is at work
    pub drafting: bool,
    /// what the button turned into what: (typed, enhanced)
    pub draft: Option<(String, String)>,
    /// in the open chat, the typed words of messages that were sent enhanced
    pub typed: HashMap<i64, String>,
    /// bubbles showing the typed words instead
    pub flipped: HashSet<i64>,
    tickets: u64,
}

impl App {
    fn typed_now(&self) -> String {
        self.composer.text().trim().to_string()
    }

    /// Automatic mode: hold the message back and have it rewritten first.
    pub(super) fn enhance_first(&mut self, text: &str) -> Option<Task<Msg>> {
        if !(self.settings.enhance && self.settings.enhance_auto) || self.talk.on || !enhance::worth_it(text) {
            return None;
        }
        self.enh.tickets += 1;
        let ticket = self.enh.tickets;
        self.enh.waiting = Some(Waiting { ticket, typed: text.to_string(), conv: self.cur.clone() });
        Some(Task::perform(enhance::enhance(text.to_string()), move |r| Msg::Enh(Enh::Ready(ticket, r))))
    }

    /// Send what was waiting, as `rewrite` if there is one. Dropped if the user has since changed
    /// the message or gone to another chat.
    fn send_waiting(&mut self, rewrite: Option<String>) -> Task<Msg> {
        let Some(w) = self.enh.waiting.take() else { return Task::none() };
        if w.conv != self.cur || w.typed != self.typed_now() {
            return Task::none();
        }
        match rewrite.filter(|r| *r != w.typed) {
            Some(r) => self.deliver(r, Some(w.typed)),
            None => self.deliver(w.typed, None),
        }
    }

    pub(super) fn on_enhance(&mut self, m: Enh) -> Task<Msg> {
        match m {
            Enh::Toggle => {
                self.settings.enhance = !self.settings.enhance;
                self.save_settings();
                if !self.settings.enhance {
                    self.enh.waiting = None;
                    enhance::stop();
                } else if !enhance::downloaded() {
                    return Task::perform(enhance::download(), |r| Msg::Enh(Enh::Fetched(r)));
                }
            }
            Enh::Auto(on) => {
                self.settings.enhance_auto = on;
                self.save_settings();
            }
            Enh::Fetched(Ok(())) => self.toast("The prompt model is ready", false),
            Enh::Fetched(Err(e)) => self.toast(format!("The prompt model did not download: {e}"), true),
            Enh::Draft => {
                let typed = self.typed_now();
                if !self.enh.drafting && enhance::worth_it(&typed) {
                    self.enh.drafting = true;
                    return Task::perform(enhance::enhance(typed.clone()), move |r| {
                        Msg::Enh(Enh::Drafted(typed.clone(), r))
                    });
                }
            }
            Enh::Drafted(from, result) => {
                self.enh.drafting = false;
                match result {
                    Ok(better) if from == self.typed_now() => {
                        self.composer = text_editor::Content::with_text(&better);
                        self.enh.draft = Some((from, better));
                    }
                    Ok(_) => {}
                    Err(e) => self.toast(format!("Not enhanced: {e}"), true),
                }
            }
            Enh::Undo => {
                if let Some((typed, _)) = self.enh.draft.take() {
                    self.composer = text_editor::Content::with_text(&typed);
                }
            }
            Enh::Ready(ticket, result) => {
                if self.enh.waiting.as_ref().is_some_and(|w| w.ticket == ticket) {
                    return match result {
                        Ok(better) => self.send_waiting(Some(better)),
                        Err(e) => {
                            self.toast(format!("Sent as you wrote it: {e}"), false);
                            self.send_waiting(None)
                        }
                    };
                }
            }
            Enh::Cancel => self.enh.waiting = None,
            Enh::Flip(id) => {
                if !self.enh.flipped.remove(&id) {
                    self.enh.flipped.insert(id);
                }
            }
        }
        Task::none()
    }

    /// The typed words kept for the messages on screen.
    pub(super) fn load_typed(&mut self) {
        self.enh.typed = self
            .messages
            .iter()
            .filter(|m| m.role == "user")
            .filter_map(|m| Some((m.id, self.store.kv_get(&format!("typed:{}", m.id))?)))
            .collect();
    }
}
