//! Live conversation and hands-on work, as the app sees it: turns speech into messages, reads
//! replies aloud as they are written, and keeps the on-screen bar and its buttons up to date.
use crate::app::{App, Msg, Screen};
use crate::tools::Class;
use crate::{llm, overlay, voice};
use iced::{widget::text_editor, Task};
use serde_json::json;
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct Talk {
    /// a voice conversation is open
    pub on: bool,
    /// the microphone is open (the models take a few seconds to load)
    pub ready: bool,
    pub muted: bool,
    pub level: f32,
    pub hearing: bool,
    pub speaking: bool,
    /// the last thing the user said
    pub heard: String,
    /// the last thing said back
    pub said: String,
    said_upto: usize,
    pieces: usize,
    engaged: bool,
    pub installing: Option<(f32, String)>,
    pub installed: bool,
    /// said while a tool was running: handed to the model as soon as it is done
    pub steer: Vec<String>,
    /// this turn is working on the screen or in the browser
    pub acting: bool,
    pub on_screen: bool,
    done_until: Option<Instant>,
}

fn plain(s: &str) -> String { s.to_lowercase().chars().filter(|c| c.is_alphanumeric() || *c == ' ').collect::<String>().split_whitespace().collect::<Vec<_>>().join(" ") }
fn is_stop(s: &str) -> bool { matches!(plain(s).as_str(), "stop" | "stop it" | "stop that" | "cancel" | "cancel that" | "never mind" | "nevermind" | "wait stop" | "stop stop" | "be quiet" | "quiet" | "hold on stop") }
fn yes_no(s: &str) -> Option<bool> {
    match plain(s).as_str() {
        "yes" | "yeah" | "yep" | "sure" | "ok" | "okay" | "allow" | "allow it" | "go ahead" | "do it" | "yes please" | "yes do it" | "yes go ahead" | "approve" | "confirm" | "send it" => Some(true),
        "no" | "nope" | "deny" | "dont" | "do not" | "no dont" | "no thanks" | "dont do it" | "cancel" | "stop" => Some(false),
        _ => None,
    }
}

impl App {
    pub(crate) fn voice_toggle(&mut self) -> Task<Msg> {
        if self.talk.on {
            self.talk.on = false; self.talk.ready = false; self.talk.hearing = false; self.talk.speaking = false; self.talk.steer.clear();
            voice::stop();
        } else if !voice::installed() {
            self.go(Screen::Settings); self.set_tab = 3;
            self.toast("Install the voice engine first — it takes one click.", false);
            return self.show_window();
        } else {
            self.talk.on = true; self.talk.ready = false; self.talk.muted = false; self.talk.heard.clear(); self.talk.said.clear(); self.talk.engaged = false;
            voice::listen(self.settings.voice, self.settings.voice_speed);
            if self.screen != Screen::Chat { self.go(Screen::Chat); }
        }
        self.sync_hud();
        Task::none()
    }

    pub(crate) fn on_voice(&mut self, e: voice::Event) -> Task<Msg> {
        match e {
            voice::Event::Progress(p, what) => self.talk.installing = Some((p, what)),
            voice::Event::Installed(r) => {
                self.talk.installing = None;
                self.talk.installed = voice::installed();
                match r { Ok(()) => self.toast("Voice is ready. Press the microphone, or Ctrl+Alt+Space, to talk.", false), Err(e) => self.toast(e, true) }
            }
            voice::Event::Error(e) => self.toast(e, true),
            voice::Event::Gone => if self.talk.on && self.talk.ready { self.talk.on = false; self.toast("The voice engine stopped.", true); },
            _ if !self.talk.on => if let voice::Event::Speaking(on) = e { self.talk.speaking = on },
            voice::Event::Listening => self.talk.ready = true,
            voice::Event::Level(v) => self.talk.level = (v * 9.0).min(1.0),
            voice::Event::Hearing => { self.talk.hearing = true; self.talk.done_until = None; }
            voice::Event::Idle => self.talk.hearing = false,
            voice::Event::Speaking(on) => self.talk.speaking = on,
            // talking over the reply: stop writing it; what was said so far stays in the chat
            voice::Event::BargeIn => {
                self.talk.speaking = false;
                if self.live.is_some() && self.busy_tool.is_none() { self.abort_turn(); self.refresh(); }
            }
            voice::Event::Utterance(text) => { let t = self.utterance(text); self.sync_hud(); return t; }
        }
        self.sync_hud();
        Task::none()
    }

    fn utterance(&mut self, text: String) -> Task<Msg> {
        self.talk.hearing = false;
        self.talk.heard = text.clone();
        self.talk.done_until = None;
        if self.pending.is_some() {
            return match yes_no(&text) {
                Some(true) => self.update(Msg::Approve(false)),
                Some(false) => self.update(Msg::Deny),
                // something else entirely: don't do it, and pass on what was said
                None => { self.talk.steer.push(text); self.update(Msg::Deny) }
            };
        }
        if is_stop(&text) {
            voice::send(json!({"cmd": "hush"}));
            return if self.working() { self.update(Msg::Stop) } else { Task::none() };
        }
        // a running action finishes first; the words go in right after it
        if self.busy_tool.is_some() { self.talk.steer.push(text); return Task::none(); }
        if self.live.is_some() { voice::send(json!({"cmd": "hush"})); self.abort_turn(); self.refresh(); }
        self.send_spoken(text)
    }

    /// Send words as a message, leaving whatever is half-typed in the box alone.
    pub(crate) fn send_spoken(&mut self, text: String) -> Task<Msg> {
        let typed = std::mem::replace(&mut self.composer, text_editor::Content::with_text(&text));
        let files = std::mem::take(&mut self.attachments);
        let task = self.send();
        self.composer = typed;
        self.attachments = files;
        task
    }

    /// A new reply starts: nothing of it has been said yet.
    pub(crate) fn new_reply(&mut self) { self.talk.said_upto = 0; self.talk.pieces = 0; }

    /// Say whatever whole sentences have arrived; `done` says the reply is complete.
    pub(crate) fn speak(&mut self, done: bool) {
        if !self.talk.on { return; }
        let Some(l) = &self.live else { return };
        let (_, vis) = llm::split_think(&l.text);
        // tool calls are not for reading out
        let mut end = vis.len();
        for mark in ["<tool_call", "<|", "```tool"] { if let Some(i) = vis.find(mark) { end = end.min(i); } }
        if !done { if let Some(i) = vis[..end].rfind('<') { if end - i < 14 { end = i; } } }
        if vis.trim_start().starts_with('{') { return; }
        let cut = &vis[..end];
        if !cut.is_char_boundary(self.talk.said_upto.min(cut.len())) || self.talk.said_upto > cut.len() { return; }
        let mut pieces = vec![];
        let mut rest = &cut[self.talk.said_upto..];
        while let Some(n) = voice::piece_end(rest, self.talk.pieces + pieces.len() == 0) {
            pieces.push(rest[..n].to_string());
            rest = &rest[n..];
        }
        if done && !rest.trim().is_empty() { pieces.push(rest.to_string()); }
        for p in pieces {
            self.talk.said_upto += p.len();
            self.talk.pieces += 1;
            let words = voice::speakable(&p);
            if words.chars().any(char::is_alphanumeric) { self.talk.said = words.clone(); voice::say(&words); }
        }
    }

    pub(crate) fn on_overlay(&mut self, e: overlay::Event) -> Task<Msg> {
        match e {
            overlay::Event::Talk => self.voice_toggle(),
            overlay::Event::Click(overlay::Button::Stop) => { if self.talk.on { voice::send(json!({"cmd": "hush"})); } self.talk.steer.clear(); if self.working() { self.update(Msg::Stop) } else { overlay::clear_marks(); Task::none() } }
            overlay::Event::Click(overlay::Button::Allow) => self.update(Msg::Approve(false)),
            overlay::Event::Click(overlay::Button::Deny) => self.update(Msg::Deny),
            overlay::Event::Click(overlay::Button::Mute) => self.update(Msg::VoiceMute),
            overlay::Event::Click(overlay::Button::End) => if self.talk.on { self.voice_toggle() } else { Task::none() },
        }
    }

    pub(crate) fn voice_mute(&mut self) {
        self.talk.muted = !self.talk.muted;
        voice::send(json!({"cmd": "mute", "on": self.talk.muted}));
        self.sync_hud();
    }

    /// A tool is about to run.
    pub(crate) fn note_action(&mut self, class: Class) {
        if matches!(class, Class::Computer | Class::Browser) {
            self.talk.acting = true;
            self.talk.done_until = None;
            overlay::watch(true);
            if class == Class::Computer { self.talk.on_screen = true; crate::pc::hide_from_capture(true); }
        }
    }

    /// The turn is over (finished or stopped).
    pub(crate) fn end_action(&mut self) {
        if self.talk.acting {
            self.talk.acting = false;
            overlay::watch(false);
            self.talk.done_until = Some(Instant::now() + Duration::from_secs(8));
        }
        if self.talk.on_screen { self.talk.on_screen = false; crate::pc::hide_from_capture(false); }
    }

    /// True while the "Done" bar is up, so a timer can take it down.
    pub fn hud_lingering(&self) -> bool { self.talk.done_until.is_some() }

    pub(crate) fn hud_tick(&mut self) {
        if self.talk.done_until.is_some_and(|t| Instant::now() > t) { self.talk.done_until = None; self.sync_hud(); }
    }

    /// Put the current state in the on-screen bar, and tell the ears whether talking now would interrupt.
    pub(crate) fn sync_hud(&mut self) {
        let t = &self.talk;
        let working = self.working();
        if t.on && working != t.engaged { self.talk.engaged = working; voice::send(json!({"cmd": "engaged", "on": working})); }
        let t = &self.talk;
        if !(t.on || t.acting || t.done_until.is_some()) { overlay::set(overlay::Hud::default()); return; }
        let doing = self.running.as_ref().filter(|_| self.busy_tool.is_some()).map(|c| crate::livecall::headline_of(c));
        let reply = || self.messages.iter().rev().find(|m| m.role == "assistant").map(|m| crate::tools::strip_calls(&llm::split_think(&m.content).1).split_whitespace().collect::<Vec<_>>().join(" ")).unwrap_or_default();
        let tail = |s: &str| { let n = s.chars().count(); if n > 68 { format!("…{}", s.chars().skip(n - 67).collect::<String>()) } else { s.to_string() } };
        let (orb, title, line) = if let Some(c) = &self.pending {
            (overlay::Orb::Waiting, if t.on { "Allow this? Say yes or no".to_string() } else { "Waiting for your OK".to_string() }, crate::pc::risk(&c.name, &c.args).unwrap_or_else(|| crate::livecall::headline_of(c)))
        } else if t.on && t.hearing {
            (overlay::Orb::Listening, "Listening".into(), t.heard.clone())
        } else if let Some(d) = doing {
            (overlay::Orb::Acting, if t.on_screen && overlay::idle_for() < 1500 { "Paused — you have control".into() } else { "Working".into() }, d)
        } else if t.on && t.speaking {
            (overlay::Orb::Speaking, "Speaking".into(), tail(&t.said))
        } else if working {
            (overlay::Orb::Thinking, "Thinking".into(), if t.on { t.heard.clone() } else { "Esc twice stops".into() })
        } else if t.on {
            (if t.muted { overlay::Orb::Idle } else { overlay::Orb::Listening }, if !t.ready { "Getting ready…".into() } else if t.muted { "Muted".into() } else { "Listening".into() }, if t.said.is_empty() { "Just start talking".into() } else { tail(&t.said) })
        } else {
            (overlay::Orb::Idle, "Done".into(), tail(&reply()))
        };
        overlay::set(overlay::Hud { show: true, orb, title, line, voice: t.on, muted: t.muted, working, asking: self.pending.is_some(), level: if t.on && !t.muted { (t.level * 255.0) as u8 } else { 0 } });
    }
}
