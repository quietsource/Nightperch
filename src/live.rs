//! Live conversation and hands-on work, as the app sees it: turns speech into messages, reads
//! replies aloud as they are written, and keeps the on-screen bar and its buttons up to date.
use crate::app::{App, Msg, Screen};
use crate::art::Mood;
use crate::tools::Class;
use crate::{llm, overlay, voice};
use iced::{widget::text_editor, Task};
use serde_json::json;
use std::time::{Duration, Instant};

/// What a drop-down list is choosing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pick {
    Mic,
    Speaker,
    Voice,
    Model,
}

#[derive(Default)]
pub struct Talk {
    pub mics: Vec<String>,
    pub speakers: Vec<String>,
    /// the devices in use, or what "Automatic" would use
    pub mic_now: String,
    pub speaker_now: String,
    /// the microphone delivers nothing
    pub silent: bool,
    pub picker: Option<Pick>,
    /// the window has stepped aside for the work, so the bird is on the desktop
    pub away: bool,
    /// it has already stepped aside this turn
    stepped: bool,
    /// the first-run voice offer is up
    pub setup: bool,
    /// ...and it is at the step where the assistant gets a name
    pub naming: bool,
    /// start talking once the name is settled
    then_talk: bool,
    pub name_choices: Vec<String>,
    pub name_pick: String,
    /// a name the user is typing
    pub name_typed: String,
    /// the conversation was called up without the window, so it ends without one
    pub hands_free: bool,
    /// what the voice engine was last told to listen for: (name, microphone)
    pub(crate) wake_sent: Option<(String, String)>,
    /// it died while waiting this many times
    pub wake_fails: u8,
    /// the voice engine has more than the wake word loaded
    heavy: bool,
    /// a voice conversation is open
    pub on: bool,
    /// the microphone is open (the models take a few seconds to load)
    pub ready: bool,
    pub muted: bool,
    pub level: f32,
    pub voice_level: f32,
    pub hearing: bool,
    pub speaking: bool,
    /// the last thing the user said
    pub heard: String,
    /// what is being said right now, as far as it has been made out
    pub partial: String,
    /// the last thing said back
    pub said: String,
    said_upto: usize,
    pieces: usize,
    /// this turn has had its opening words read; after those only the final answer is
    pub opened: bool,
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

fn plain(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == ' ')
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
fn is_stop(s: &str) -> bool {
    matches!(
        plain(s).as_str(),
        "stop"
            | "stop it"
            | "stop that"
            | "cancel"
            | "cancel that"
            | "never mind"
            | "nevermind"
            | "wait stop"
            | "stop stop"
            | "hold on stop"
    )
}
fn yes_no(s: &str) -> Option<bool> {
    match plain(s).as_str() {
        "yes" | "yeah" | "yep" | "sure" | "ok" | "okay" | "allow" | "allow it" | "go ahead" | "do it"
        | "yes please" | "yes do it" | "yes go ahead" | "approve" | "confirm" | "send it" => Some(true),
        "no" | "nope" | "deny" | "dont" | "do not" | "no dont" | "no thanks" | "dont do it" | "cancel" | "stop" => {
            Some(false)
        }
        _ => None,
    }
}

impl App {
    pub(crate) fn voice_toggle(&mut self) -> Task<Msg> {
        if self.talk.on {
            self.end_talk();
            self.go(Screen::Chat);
            self.sync_hud();
            return self.scroll_end();
        }
        if !voice::installed() {
            // already set up once, by an older version: bring it up to date without asking again
            if voice::outdated() && self.talk.installing.is_none() {
                self.talk.installing = Some((0.0, "updating the voice engine".into()));
                voice::install();
            }
            self.talk.setup = true;
            return self.show_window();
        }
        self.start_talk(true)
    }

    /// "Hey <name>", or Start voice in the tray: a conversation that leaves the window where it is.
    pub(crate) fn call_up(&mut self) -> Task<Msg> {
        if self.talk.on {
            if self.hidden || !self.focused {
                self.talk.away = true;
                self.sync_hud();
            }
            return Task::none();
        }
        if !voice::installed() {
            return self.voice_toggle();
        }
        let t = self.start_talk(!self.hidden && self.focused);
        self.sync_hud();
        t
    }

    /// Open the microphone. With `show` off, the card on the desktop stands in for the window.
    fn start_talk(&mut self, show: bool) -> Task<Msg> {
        if self.settings.active_model.is_none() && self.settings.active_remote.is_none() {
            self.toast("Pick a model first, then start talking.", true);
            self.go(Screen::Models);
            return self.show_window();
        }
        if !self.settings.name_asked {
            self.ask_name();
            self.talk.setup = true;
            self.talk.then_talk = true;
            return self.show_window();
        }
        let t = &mut self.talk;
        t.on = true;
        t.ready = false;
        t.muted = false;
        t.silent = false;
        t.engaged = false;
        t.setup = false;
        t.picker = None;
        t.heard.clear();
        t.said.clear();
        t.partial.clear();
        voice::listen(self.settings.voice, self.settings.voice_speed, &self.settings.mic, &self.settings.speaker);
        voice::devices(&self.settings.speaker);
        self.go(Screen::Live);
        if show {
            return self.show_window();
        }
        self.talk.away = true;
        self.talk.hands_free = true;
        Task::none()
    }

    /// Show the step that names the assistant.
    pub(crate) fn ask_name(&mut self) {
        let t = &mut self.talk;
        t.naming = true;
        t.name_choices = voice::name_choices();
        t.name_typed.clear();
        t.name_pick =
            if self.settings.assistant_name.is_empty() { "Perch".into() } else { self.settings.assistant_name.clone() };
    }

    /// Keep the chosen name, or go without one (`None`).
    pub(crate) fn set_name(&mut self, name: Option<String>) -> Task<Msg> {
        self.settings.name_asked = true;
        self.settings.wake_word = name.is_some();
        if let Some(n) = name {
            self.settings.assistant_name = n;
        }
        self.talk.wake_fails = 0;
        if self.talk.naming {
            self.talk.naming = false;
            self.talk.setup = false;
            self.settings.voice_setup = true;
        }
        self.talk.name_typed.clear();
        self.save_settings();
        if std::mem::take(&mut self.talk.then_talk) {
            self.voice_toggle()
        } else {
            Task::none()
        }
    }

    /// Keep the voice engine doing what the moment needs: waiting for the name, or nothing.
    pub(crate) fn wake_sync(&mut self) {
        if self.talk.on {
            self.talk.wake_sent = None;
            self.talk.heavy = true;
            return;
        }
        // voices are being sampled or devices listed: leave the engine be
        let busy = self.talk.setup || self.screen == Screen::Settings;
        if busy {
            self.talk.heavy = true;
        } else if self.talk.heavy {
            voice::stop();
            self.talk.heavy = false;
            self.talk.wake_sent = None;
        }
        let s = &self.settings;
        let want = (s.wake_word
            && !s.assistant_name.is_empty()
            && self.talk.installed
            && self.talk.installing.is_none()
            && !self.talk.setup
            && self.talk.wake_fails < 3)
            .then(|| (s.assistant_name.clone(), s.mic.clone()));
        match want {
            Some(w) => {
                if self.talk.wake_sent.as_ref() != Some(&w) {
                    voice::wake(&w.0, &w.1);
                    self.talk.wake_sent = Some(w);
                }
            }
            None => {
                let was = self.talk.wake_sent.take().is_some();
                if !busy {
                    voice::stop();
                } else if was {
                    voice::wake("", "");
                }
            }
        }
    }

    /// Close the microphone and the voice engine. A reply being written carries on in the chat.
    pub(crate) fn end_talk(&mut self) {
        let t = &mut self.talk;
        t.on = false;
        t.hands_free = false;
        t.away = false;
        t.ready = false;
        t.hearing = false;
        t.speaking = false;
        t.silent = false;
        t.level = 0.0;
        t.picker = None;
        t.steer.clear();
        t.partial.clear();
        voice::stop();
    }

    pub(crate) fn live_pick(&mut self, p: Option<Pick>) {
        self.talk.picker = p;
        if matches!(p, Some(Pick::Mic | Pick::Speaker)) {
            voice::devices(&self.settings.speaker);
        }
        if p == Some(Pick::Model) {
            self.want_scan = true;
        }
    }

    pub(crate) fn set_mic(&mut self, name: String) {
        self.settings.mic = name;
        self.talk.picker = None;
        self.talk.silent = false;
        self.save_settings();
        if self.talk.on {
            voice::listen(self.settings.voice, self.settings.voice_speed, &self.settings.mic, &self.settings.speaker);
        }
    }

    pub(crate) fn set_speaker(&mut self, name: String) {
        self.settings.speaker = name;
        self.talk.picker = None;
        self.save_settings();
        // a few words, so the choice can be heard
        voice::sample(self.settings.voice, self.settings.voice_speed, &self.settings.speaker);
        voice::devices(&self.settings.speaker);
    }

    #[cfg(debug_assertions)]
    /// The live screen with made-up words and no microphone, for looking at it (NIGHTPERCH_SCREEN=live).
    pub(crate) fn demo_live(&mut self) {
        self.screen = Screen::Live;
        self.anims.snap("enter", 1.0, 1.0);
        let t = &mut self.talk;
        t.on = true;
        t.ready = true;
        t.speaking = true;
        t.level = 0.35;
        t.voice_level = 0.6;
        t.mic_now = "Headset Microphone".into();
        t.speaker_now = "Headphones".into();
        t.partial = "Great, can you open".into();
        t.hearing = true;
        t.speaking = false;
        self.messages = [
            ("user", "What can you help me with today?"),
            ("assistant", "Plenty. I can answer questions, search the web, or work on your PC while you watch."),
        ]
        .iter()
        .enumerate()
        .map(|(i, (role, content))| crate::store::Msg {
            id: -1 - i as i64,
            conv_id: String::new(),
            role: (*role).into(),
            content: (*content).into(),
            created: 0,
        })
        .collect();
        for m in self.messages.clone() {
            if m.role == "assistant" {
                self.render(&m);
            }
        }
    }

    pub(crate) fn on_voice(&mut self, e: voice::Event) -> Task<Msg> {
        if let Some(t) = self.dictate_voice(&e) {
            return t;
        }
        match e {
            voice::Event::Progress(p, what) => self.talk.installing = Some((p, what)),
            voice::Event::Installed(r) => {
                self.talk.installing = None;
                self.talk.installed = voice::installed();
                match r {
                    Ok(()) => {
                        self.toast("Voice is ready. Press the microphone, or Ctrl+Alt+Space, to talk.", false);
                        voice::devices(&self.settings.speaker);
                    }
                    Err(e) => self.toast(e, true),
                }
            }
            voice::Event::Error(e) => self.toast(e, true),
            voice::Event::Devices { inputs, outputs, input, output } => {
                self.talk.mics = inputs;
                self.talk.speakers = outputs;
                if !self.talk.on {
                    self.talk.mic_now = input;
                    self.talk.speaker_now = output;
                }
            }
            voice::Event::Using(mic, name) => {
                if mic {
                    self.talk.mic_now = name
                } else {
                    self.talk.speaker_now = name
                }
            }
            voice::Event::Silent(on) => self.talk.silent = on,
            voice::Event::Wake => return self.call_up(),
            voice::Event::Gone if !self.talk.on => {
                if self.talk.wake_sent.take().is_some() {
                    self.talk.wake_fails += 1;
                }
            }
            voice::Event::Gone => {
                if self.talk.on && self.talk.ready {
                    self.end_talk();
                    self.go(Screen::Chat);
                    self.toast("The voice engine stopped.", true);
                }
            }
            _ if !self.talk.on => {
                if let voice::Event::Speaking(on) = e {
                    self.talk.speaking = on
                }
            }
            voice::Event::Listening => self.talk.ready = true,
            // fast to rise, slower to fall, so the bird doesn't twitch
            voice::Event::Level(v) => self.talk.level = (v * 9.0).min(1.0).max(self.talk.level * 0.6),
            voice::Event::Out(v) => self.talk.voice_level = (v * 6.0).min(1.0).max(self.talk.voice_level * 0.5),
            voice::Event::Hearing => {
                self.talk.hearing = true;
                self.talk.done_until = None;
            }
            voice::Event::Idle => {
                self.talk.hearing = false;
                self.talk.partial.clear();
            }
            voice::Event::Partial(text) => self.talk.partial = text,
            voice::Event::Speaking(on) => self.talk.speaking = on,
            // talking over the reply: stop writing it; what was said so far stays in the chat
            voice::Event::BargeIn => {
                self.talk.speaking = false;
                if self.live.is_some() && self.busy_tool.is_none() {
                    self.abort_turn();
                    self.refresh();
                }
            }
            voice::Event::Utterance(text) => {
                let t = self.utterance(text);
                self.sync_hud();
                return t;
            }
            voice::Event::Finishing | voice::Event::Dictated(_) => {}
        }
        self.sync_hud();
        Task::none()
    }

    fn utterance(&mut self, text: String) -> Task<Msg> {
        self.talk.hearing = false;
        self.talk.partial.clear();
        self.talk.heard = text.clone();
        self.talk.done_until = None;
        if self.pending.is_some() {
            return match yes_no(&text) {
                Some(true) => self.update(Msg::Approve(false)),
                Some(false) => self.update(Msg::Deny),
                // something else entirely: don't do it, and pass on what was said
                None => {
                    self.talk.steer.push(text);
                    self.update(Msg::Deny)
                }
            };
        }
        // only the talking: whatever is being done carries on
        if matches!(plain(&text).as_str(), "quiet" | "be quiet" | "stop talking" | "shush" | "hush") {
            voice::send(json!({"cmd": "hush"}));
            return Task::none();
        }
        if is_stop(&text) {
            voice::send(json!({"cmd": "hush"}));
            return if self.working() { self.update(Msg::Stop) } else { Task::none() };
        }
        // a running action finishes first; the words go in right after it
        if self.busy_tool.is_some() {
            self.talk.steer.push(text);
            return Task::none();
        }
        if self.live.is_some() {
            voice::send(json!({"cmd": "hush"}));
            self.abort_turn();
            self.refresh();
        }
        self.send_spoken(text)
    }

    /// Send words as a message, leaving whatever is half-typed in the box alone.
    pub(crate) fn send_spoken(&mut self, text: String) -> Task<Msg> {
        self.feat.unattended = false;
        let typed = std::mem::replace(&mut self.composer, text_editor::Content::with_text(&text));
        let files = std::mem::take(&mut self.attachments);
        let task = self.send();
        self.composer = typed;
        self.attachments = files;
        task
    }

    /// A new reply starts: nothing of it has been said yet.
    pub(crate) fn new_reply(&mut self) {
        self.talk.said_upto = 0;
        self.talk.pieces = 0;
    }

    /// Say whatever whole sentences have arrived; `done` says the reply is complete.
    pub(crate) fn speak(&mut self, done: bool) {
        if !self.talk.on || self.settings.voice_off {
            return;
        }
        let Some(l) = &self.live else { return };
        let (_, vis) = llm::split_think(&l.text);
        // what comes between is working notes: on screen, not read out
        if self.talk.opened && !(done && crate::tools::parse_calls(&vis).is_empty()) {
            return;
        }
        // tool calls are not for reading out
        let vis = crate::calls::clean(&vis);
        let mut end = crate::calls::prose_end(&vis);
        if let Some(first) = crate::calls::find(&vis).first() {
            end = end.min(first.span.start);
        }
        if !done {
            if let Some(i) = vis[..end].rfind('<') {
                if end - i < 14 {
                    end = i;
                }
            }
        }
        if vis.trim_start().starts_with('{') {
            return;
        }
        let cut = &vis[..end];
        if !cut.is_char_boundary(self.talk.said_upto.min(cut.len())) || self.talk.said_upto > cut.len() {
            return;
        }
        let mut pieces = vec![];
        let mut rest = &cut[self.talk.said_upto..];
        while let Some(n) = voice::piece_end(rest, self.talk.pieces + pieces.len() == 0) {
            pieces.push(rest[..n].to_string());
            rest = &rest[n..];
        }
        if done && !rest.trim().is_empty() {
            pieces.push(rest.to_string());
        }
        for p in pieces {
            self.talk.said_upto += p.len();
            self.talk.pieces += 1;
            let words = voice::speakable(&p);
            if words.chars().any(char::is_alphanumeric) {
                self.talk.said = words.clone();
                voice::say(&words);
            }
        }
        if done && self.talk.pieces > 0 {
            self.talk.opened = true;
        }
    }

    pub(crate) fn on_overlay(&mut self, e: overlay::Event) -> Task<Msg> {
        match e {
            // the shortcut brings a conversation forward before it ends one
            overlay::Event::Talk => {
                if self.talk.on && (self.hidden || !self.focused) {
                    self.show_window()
                } else {
                    self.voice_toggle()
                }
            }
            overlay::Event::Click(overlay::Button::Stop) => {
                if self.talk.on {
                    voice::send(json!({"cmd": "hush"}));
                }
                self.talk.steer.clear();
                if self.working() {
                    self.update(Msg::Stop)
                } else {
                    overlay::clear_marks();
                    Task::none()
                }
            }
            overlay::Event::Click(overlay::Button::Allow) => self.update(Msg::Approve(false)),
            overlay::Event::Click(overlay::Button::Deny) => self.update(Msg::Deny),
            overlay::Event::Click(overlay::Button::Mute) => self.update(Msg::VoiceMute),
            overlay::Event::Click(overlay::Button::Quiet) => self.update(Msg::VoiceOutput),
            overlay::Event::Click(overlay::Button::End) => {
                if self.talk.on {
                    let quiet = self.talk.hands_free;
                    let t = self.voice_toggle();
                    if quiet {
                        t
                    } else {
                        Task::batch([t, self.show_window()])
                    }
                } else {
                    Task::none()
                }
            }
            overlay::Event::Click(overlay::Button::Open) => {
                self.talk.away = false;
                self.show_window()
            }
        }
    }

    pub(crate) fn voice_mute(&mut self) {
        self.talk.muted = !self.talk.muted;
        voice::send(json!({"cmd": "mute", "on": self.talk.muted}));
        self.sync_hud();
    }

    /// Read replies aloud, or only write them.
    pub(crate) fn voice_output(&mut self) {
        self.settings.voice_off = !self.settings.voice_off;
        self.save_settings();
        if self.settings.voice_off {
            voice::send(json!({"cmd": "hush"}));
        }
        self.sync_hud();
    }

    /// Minimise the window the first time a turn starts working on the PC or in the browser.
    pub(crate) fn step_back(&mut self) -> Task<Msg> {
        let t = &mut self.talk;
        if !(t.on && t.acting && !t.stepped) || self.hidden {
            return Task::none();
        }
        t.stepped = true;
        t.away = true;
        self.focused = false;
        self.main_win().and_then(|id| iced::window::minimize(id, true))
    }

    /// What the bird is doing, and the word for it.
    pub(crate) fn mood(&self) -> (Mood, &'static str) {
        let t = &self.talk;
        let loading = matches!(self.server, crate::app::Server::Starting(_)) || self.eng_loading.is_some();
        if t.on && !t.ready {
            (Mood::Waking, "Getting ready")
        } else if self.pending.is_some() {
            (Mood::Waiting, "Waiting for your OK")
        } else if t.on && t.muted {
            (Mood::Muted, "Muted")
        } else if t.on && t.hearing {
            (Mood::Listening, "Listening")
        } else if t.on && t.speaking {
            (Mood::Speaking, "Speaking")
        } else if loading {
            (Mood::Waking, "Loading the model")
        } else if self.busy_tool.is_some() {
            (
                Mood::Working,
                if t.on_screen && overlay::idle_for() < 1500 { "Paused: you have control" } else { "Working" },
            )
        } else if self.working() {
            (Mood::Thinking, "Thinking")
        } else if t.on {
            (Mood::Listening, "Listening")
        } else {
            (Mood::Listening, "Done")
        }
    }

    /// A tool is about to run.
    pub(crate) fn note_action(&mut self, class: Class) {
        if matches!(class, Class::Computer | Class::Browser) {
            self.talk.acting = true;
            self.talk.done_until = None;
            overlay::watch(true);
            if class == Class::Computer {
                self.talk.on_screen = true;
                crate::pc::hide_from_capture(true);
            }
        }
    }

    /// The turn is over (finished or stopped).
    pub(crate) fn end_action(&mut self) {
        if self.talk.acting {
            self.talk.acting = false;
            self.talk.stepped = false;
            overlay::watch(false);
            self.talk.done_until = Some(Instant::now() + Duration::from_secs(8));
        }
        if self.talk.on_screen {
            self.talk.on_screen = false;
            crate::pc::hide_from_capture(false);
        }
    }

    /// True while the "Done" bar is up, so a timer can take it down.
    pub fn hud_lingering(&self) -> bool {
        self.talk.done_until.is_some()
    }

    pub(crate) fn hud_tick(&mut self) {
        if self.talk.done_until.is_some_and(|t| Instant::now() > t) {
            self.talk.done_until = None;
            self.sync_hud();
        }
    }

    /// Put the current state in the on-screen bar, and tell the ears whether talking now would interrupt.
    pub(crate) fn sync_hud(&mut self) {
        let t = &self.talk;
        let working = self.working();
        if t.on && working != t.engaged {
            self.talk.engaged = working;
            voice::send(json!({"cmd": "engaged", "on": working}));
        }
        let t = &self.talk;
        // the card is for work on the PC, or a question the user would otherwise not see
        let unseen = self.pending.is_some() && (self.hidden || !self.focused);
        if !(t.acting || t.done_until.is_some() || unseen || (t.on && t.away)) {
            overlay::set(overlay::Hud::default());
            return;
        }
        let (mood, word) = self.mood();
        let doing = self.running.as_ref().filter(|_| self.busy_tool.is_some()).map(crate::livecall::headline_of);
        let reply = self
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "assistant")
            .map(|m| {
                crate::tools::strip_calls(&llm::split_think(&m.content).1)
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default();
        let tail = |s: &str| {
            let n = s.chars().count();
            if n > 110 {
                format!("…{}", s.chars().skip(n - 109).collect::<String>())
            } else {
                s.to_string()
            }
        };
        let line = if let Some(c) = &self.pending {
            let what = crate::pc::risk(&c.name, &c.args).unwrap_or_else(|| crate::livecall::headline_of(c));
            if t.on {
                format!("{what} Say yes or no.")
            } else {
                what
            }
        } else if mood == Mood::Speaking {
            tail(&t.said)
        } else if t.hearing {
            if t.partial.is_empty() {
                "Listening…".into()
            } else {
                tail(&t.partial)
            }
        } else if let Some(d) = doing {
            d
        } else if self.working() {
            if t.on {
                tail(&t.heard)
            } else {
                "Esc twice stops".into()
            }
        } else if t.on {
            if t.said.is_empty() {
                "Just start talking".into()
            } else {
                tail(&t.said)
            }
        } else {
            tail(&reply)
        };
        let level = match mood {
            Mood::Speaking => t.voice_level,
            Mood::Listening if t.on => t.level,
            _ => 0.0,
        };
        overlay::set(overlay::Hud {
            show: true,
            mood,
            title: word.into(),
            line,
            voice: t.on,
            muted: t.muted,
            quiet: self.settings.voice_off,
            working: self.working(),
            asking: self.pending.is_some(),
            level: (level * 255.0) as u8,
        });
    }
}
