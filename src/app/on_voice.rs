//! Live voice and its setup.
use super::*;

impl App {
    pub(super) fn voice_msg(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            Msg::Voice(e) => return self.on_voice(e),
            Msg::Overlay(e) => return self.on_overlay(e),
            Msg::VoiceToggle => return self.voice_toggle(),
            Msg::VoiceMute => self.voice_mute(),
            Msg::VoiceOutput => self.voice_output(),
            Msg::VoiceSample(v) => crate::voice::sample(v, self.settings.voice_speed, &self.settings.speaker),
            Msg::LivePick(p) => self.live_pick(p),
            Msg::LiveControl => {
                self.settings.live_control = !self.settings.live_control;
                self.save_settings();
            }
            Msg::LiveAsk => {
                self.settings.live_ask = !self.settings.live_ask;
                self.save_settings();
            }
            Msg::SetMic(name) => self.set_mic(name),
            Msg::SetSpeaker(name) => self.set_speaker(name),
            Msg::SetupDone => {
                self.talk.picker = None;
                // the voice is chosen; next comes the name it answers to
                if self.talk.setup && self.talk.installed && !self.talk.naming && !self.settings.name_asked {
                    self.ask_name();
                } else {
                    self.talk.setup = false;
                    self.settings.voice_setup = true;
                    self.save_settings();
                }
            }
            Msg::NamePick(n) => {
                self.talk.name_pick = n;
                self.talk.name_typed.clear();
            }
            Msg::NameType(v) => {
                self.talk.name_typed =
                    v.chars().filter(|c| c.is_ascii_alphabetic() || *c == ' ' || *c == '\'').take(20).collect()
            }
            Msg::NameSave => {
                let typed = self.talk.name_typed.trim();
                let chosen = if !typed.is_empty() {
                    typed.to_string()
                } else if self.talk.naming {
                    self.talk.name_pick.clone()
                } else {
                    return Task::none();
                };
                match crate::voice::clean_name(&chosen) {
                    Some(n) => return self.set_name(Some(n)),
                    None => self.toast("Use a name of two letters or more.", true),
                }
            }
            Msg::NameSkip => return self.set_name(None),
            Msg::ToggleWake => {
                self.settings.wake_word = !self.settings.wake_word;
                self.talk.wake_fails = 0;
                self.save_settings();
            }
            Msg::VoiceInstall => {
                if self.talk.installing.is_none() {
                    self.talk.installing = Some((0.0, "starting".into()));
                    crate::voice::install();
                }
            }
            Msg::VoicePick(v) => {
                self.settings.voice = v;
                self.talk.picker = None;
                self.save_settings();
                crate::voice::sample(v, self.settings.voice_speed, &self.settings.speaker);
            }
            Msg::VoiceSpeed(v) => {
                self.settings.voice_speed = v;
                self.save_settings();
                crate::voice::sample(self.settings.voice, v, &self.settings.speaker);
            }
            // `update` sends only the messages above
            _ => {}
        }
        Task::none()
    }
}
