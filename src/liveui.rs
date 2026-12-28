//! What live voice looks like: the conversation screen, the device and voice lists, and the
//! first-run setup.
use crate::app::{App, Msg};
use crate::art::{Art, Mood};
use crate::icons::icon;
use crate::live::Pick;
use crate::theme::{self, *};
use crate::ui::{bold, pad, txt, Look};
use crate::voice;
use iced::widget::{column, container, mouse_area, row, scrollable, space, stack, Column};
use iced::{Alignment, Color, Length, Padding};

type El<'a> = iced::Element<'a, Msg>;

fn shade<'a>(on_press: Msg) -> El<'a> {
    mouse_area(
        container(space())
            .width(Length::Fill)
            .height(Length::Fill)
            .style(|_| container::Style { background: Some(alpha(Color::BLACK, 0.55).into()), ..Default::default() }),
    )
    .on_press(on_press)
    .into()
}

impl App {
    pub(crate) fn live_header(&self) -> El<'_> {
        let title = self.cur_conv().map(|c| c.title.clone()).unwrap_or_else(|| "New conversation".into());
        let left = mouse_area(
            container(
                row![
                    icon("mic", 15.0, MUTED),
                    bold("Live", 13.5, TEXT),
                    txt(title.chars().take(48).collect::<String>(), 13.0, FAINT)
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            )
            .padding(Padding { top: 12.0, right: 8.0, bottom: 0.0, left: 20.0 })
            .width(Length::Fill)
            .center_y(45),
        )
        .on_press(Msg::WinDrag)
        .on_double_click(Msg::WinMax);
        row![left, self.window_controls()].align_y(Alignment::Start).width(Length::Fill).into()
    }

    /// The conversation: what it is doing, what was said, and the few controls it needs.
    pub(crate) fn live_view(&self) -> El<'_> {
        let t = &self.talk;
        let tool = self.running.as_ref().filter(|_| self.busy_tool.is_some()).map(crate::livecall::headline_of);
        let (mood, state) = self.mood();
        // it moves to the sound of whoever is talking
        let level = if mood == Mood::Speaking {
            t.voice_level
        } else if mood == Mood::Listening {
            t.level
        } else {
            0.0
        };
        let bird = Art::stage(self.t0.elapsed().as_secs_f32(), mood, level).view();
        let head = column![bird, bold(state, 18.0, TEXT)].spacing(4).align_x(Alignment::Center);

        // the conversation itself, under the bird: the same messages as in the chat
        let mut talk: Column<'_, Msg> = column![].spacing(6).width(Length::Fill).max_width(760);
        let shown: Vec<_> =
            self.messages.iter().filter(|m| m.role == "user" || m.role == "assistant" || m.role == "tool").collect();
        let skip = shown.len().saturating_sub(30);
        let empty = shown.is_empty() && t.partial.is_empty() && self.live.is_none();
        for m in shown.into_iter().skip(skip) {
            talk = talk.push(self.message(m));
        }
        if let Some(l) = &self.live {
            talk = talk.push(self.streaming_reply(l));
        }
        // what is being said right now, and what waits for the current step to finish
        for said in t.steer.iter().map(String::as_str).chain((!t.partial.is_empty()).then_some(t.partial.as_str())) {
            let bubble = container(txt(said.to_string(), 16.0, MUTED))
                .padding(pad(13.0, 20.0))
                .max_width(600)
                .style(theme::card_plain(alpha(SURFACE3, 0.6), 20.0));
            talk = talk.push(row![space().width(Length::Fill), bubble]);
        }
        if let Some(what) = tool {
            talk = talk.push(
                container(row![self.spinner(18.0), txt(what, 13.0, MUTED)].spacing(10).align_y(Alignment::Center))
                    .padding(pad(8.0, 16.0))
                    .style(theme::card_plain(SURFACE2, 999.0)),
            );
        }
        let mut notes: Column<'_, Msg> = column![].spacing(8).align_x(Alignment::Center);
        if let Some(c) = &self.pending {
            let what = crate::pc::risk(&c.name, &c.args).unwrap_or_else(|| crate::livecall::headline_of(c));
            let buttons = row![
                self.btn("live-deny", None, "Don't", Some(Msg::Deny), Look::tonal().p(pad(8.0, 18.0)), TEXT),
                self.btn(
                    "live-allow",
                    None,
                    "Allow",
                    Some(Msg::Approve(false)),
                    Look::primary().p(pad(8.0, 22.0)),
                    ON_PRIMARY
                )
            ]
            .spacing(10);
            notes = notes.push(
                container(
                    column![txt(what, 14.0, TEXT).center(), buttons, txt("Or just say yes or no.", 12.0, FAINT)]
                        .spacing(10)
                        .align_x(Alignment::Center),
                )
                .padding(16)
                .style(theme::floating(hex(0x222226), 18.0)),
            );
        }
        if t.silent && !t.muted {
            let warn = format!(
                "No sound is coming from {}. Check that it is switched on, or choose another microphone below.",
                if t.mic_now.is_empty() { "the microphone" } else { &t.mic_now }
            );
            notes = notes.push(
                container(txt(warn, 13.0, AMBER).center())
                    .padding(pad(10.0, 16.0))
                    .style(theme::card_plain(alpha(AMBER, 0.10), 14.0)),
            );
        }
        let middle: El<'_> = if empty {
            container(txt(
                if t.ready { "Just start talking. Interrupt whenever you like." } else { "Waking the voice engine…" },
                14.0,
                MUTED,
            ))
            .center_x(Length::Fill)
            .center_y(Length::Fill)
            .into()
        } else {
            // stays at the newest words unless the user scrolls up
            scrollable(container(talk).center_x(Length::Fill).padding(Padding { right: 12.0, ..Padding::ZERO }))
                .anchor_bottom()
                .height(Length::Fill)
                .width(Length::Fill)
                .style(theme::scroll_style)
                .into()
        };

        let meter_w = if t.muted { 0.0 } else { (t.level * 120.0).clamp(0.0, 120.0) };
        let meter =
            container(container(space()).width(Length::Fixed(meter_w)).height(4).style(theme::card_plain(TEAL, 2.0)))
                .width(120)
                .height(4)
                .style(theme::card_plain(SURFACE3, 2.0));
        let controls = row![
            self.btn(
                "live-mute",
                Some("mic"),
                if t.muted { "Unmute mic" } else { "Mute mic" },
                Some(Msg::VoiceMute),
                Look::tonal().p(pad(11.0, 22.0)),
                if t.muted { AMBER } else { TEXT }
            ),
            self.btn(
                "live-quiet",
                Some("play"),
                if self.settings.voice_off { "Voice off" } else { "Silence voice" },
                Some(Msg::VoiceOutput),
                Look::tonal().p(pad(11.0, 22.0)),
                if self.settings.voice_off { AMBER } else { TEXT }
            ),
            self.btn(
                "live-end",
                Some("x"),
                "End",
                Some(Msg::VoiceToggle),
                Look { base: hex(0x7A2F3C), hover: hex(0x94384A), ..Look::tonal() }.p(pad(11.0, 26.0)),
                TEXT
            ),
        ]
        .spacing(12);
        let voice_name = voice::VOICES.iter().find(|v| v.0 == self.settings.voice).map(|v| v.1).unwrap_or("Voice");
        let devices = row![
            self.device_chip(Pick::Mic),
            meter,
            space().width(Length::Fixed(14.0)),
            self.device_chip(Pick::Speaker),
            self.btn(
                "live-voice",
                Some("sparkles"),
                voice_name,
                Some(Msg::LivePick(Some(Pick::Voice))),
                Look::ghost().w(Length::Shrink).p(pad(7.0, 12.0)),
                MUTED
            ),
        ]
        .spacing(8)
        .align_y(Alignment::Center);

        // which model answers, and how free it is to act
        let model = match &self.settings.active_remote {
            Some((e, id)) if e == crate::engine::ENGINE_ID => self.eng_name(id),
            Some((_, id)) => id.clone(),
            None => self
                .settings
                .active_model
                .as_deref()
                .map(|p| crate::hf::pretty(p).0)
                .unwrap_or_else(|| "Choose model".into()),
        };
        let model: String = if model.chars().count() > 34 {
            format!("{}…", model.chars().take(33).collect::<String>())
        } else {
            model
        };
        let control = self.settings.live_control;
        let mut options = row![
            self.btn(
                "live-model",
                Some("cpu"),
                &model,
                Some(Msg::LivePick(Some(Pick::Model))),
                Look::ghost().w(Length::Shrink).p(pad(7.0, 12.0)),
                TEXT
            ),
            self.btn(
                "live-control",
                Some("shield"),
                if control { "PC and browser: on" } else { "PC and browser: off" },
                Some(Msg::LiveControl),
                Look::chip(control).p(pad(7.0, 12.0)),
                if control { TEXT } else { MUTED }
            ),
        ]
        .spacing(8)
        .align_y(Alignment::Center);
        if control {
            let ask = self.settings.live_ask;
            options = options.push(self.btn(
                "live-ask",
                None,
                if ask { "Asks before each step" } else { "Asks only to send, pay or delete" },
                Some(Msg::LiveAsk),
                Look::chip(ask).p(pad(7.0, 12.0)),
                MUTED,
            ));
        }

        let body = column![head, middle, notes, controls, options, devices].spacing(14).align_x(Alignment::Center);
        container(body)
            .padding(Padding { top: 8.0, left: 24.0, right: 24.0, bottom: 22.0 })
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    /// The button that names a device and opens the list of them.
    pub(crate) fn device_chip(&self, which: Pick) -> El<'_> {
        let (chosen, now, ic) = match which {
            Pick::Mic => (&self.settings.mic, &self.talk.mic_now, "mic"),
            _ => (&self.settings.speaker, &self.talk.speaker_now, "play"),
        };
        let name = if !chosen.is_empty() {
            chosen.clone()
        } else if now.is_empty() {
            "Automatic".into()
        } else {
            now.clone()
        };
        let short: String =
            if name.chars().count() > 30 { format!("{}…", name.chars().take(29).collect::<String>()) } else { name };
        let key = if which == Pick::Mic { "dev-mic" } else { "dev-out" };
        self.btn(
            key,
            Some(ic),
            &short,
            Some(Msg::LivePick(Some(which))),
            Look::ghost().w(Length::Shrink).p(pad(7.0, 12.0)),
            MUTED,
        )
    }

    /// The open drop-down, if any.
    pub(crate) fn picker_layer(&self) -> Option<El<'_>> {
        let which = self.talk.picker?;
        let choose = |key: String, label: String, on: bool, msg: Msg| {
            let mark: El<'_> = if on { icon("check", 14.0, PRIMARY) } else { space().width(14).into() };
            self.tap(
                &key,
                row![mark, txt(label, 13.5, TEXT)].spacing(10).align_y(Alignment::Center),
                Some(msg),
                Look::ghost().p(pad(8.0, 10.0)),
            )
        };
        if which == Pick::Model {
            let card = mouse_area(
                container(self.model_panel())
                    .width(Length::Fixed(380.0))
                    .max_height(520.0)
                    .padding(10)
                    .style(theme::floating(hex(0x222226), 20.0)),
            )
            .on_press(Msg::Noop);
            return Some(
                stack![shade(Msg::LivePick(None)), container(card).center_x(Length::Fill).center_y(Length::Fill)]
                    .into(),
            );
        }
        let mut list: Column<'_, Msg> = column![].spacing(2);
        let title = match which {
            Pick::Mic | Pick::Speaker => {
                let mic = which == Pick::Mic;
                let (names, chosen) = if mic {
                    (&self.talk.mics, &self.settings.mic)
                } else {
                    (&self.talk.speakers, &self.settings.speaker)
                };
                let set = move |n: String| if mic { Msg::SetMic(n) } else { Msg::SetSpeaker(n) };
                list = list.push(choose("pk-auto".into(), "Automatic".into(), chosen.is_empty(), set(String::new())));
                for (i, n) in names.iter().enumerate() {
                    list = list.push(choose(format!("pk{i}"), n.clone(), chosen == n, set(n.clone())));
                }
                if names.is_empty() {
                    list = list.push(container(txt("Looking for devices…", 12.5, FAINT)).padding(pad(8.0, 34.0)));
                }
                if mic {
                    "Microphone"
                } else {
                    "Speakers"
                }
            }
            Pick::Voice => {
                for (id, name, about) in voice::VOICES {
                    list = list.push(choose(
                        format!("pkv{id}"),
                        format!("{name} · {about}"),
                        self.settings.voice == id,
                        Msg::VoicePick(id),
                    ));
                }
                "Voice"
            }
            Pick::Model => return None,
        };
        let head = row![
            bold(title, 15.0, TEXT),
            space().width(Length::Fill),
            self.icon_btn("pk-x", "x", Some(Msg::LivePick(None)), MUTED)
        ]
        .align_y(Alignment::Center);
        let rows = scrollable(list).style(theme::scroll_style).height(Length::Shrink);
        let card = mouse_area(
            container(column![head, container(rows).max_height(360.0)].spacing(10))
                .width(Length::Fixed(440.0))
                .padding(16)
                .style(theme::floating(hex(0x222226), 20.0)),
        )
        .on_press(Msg::Noop);
        Some(stack![shade(Msg::LivePick(None)), container(card).center_x(Length::Fill).center_y(Length::Fill)].into())
    }

    /// First run: offer to install live voice, then to choose how it sounds.
    pub(crate) fn setup_layer(&self) -> Option<El<'_>> {
        if !self.talk.setup {
            return None;
        }
        let t = &self.talk;
        let later = |label: &str| {
            self.btn("setup-later", None, label, Some(Msg::SetupDone), Look::tonal().p(pad(9.0, 18.0)), TEXT)
        };
        let mut body: Column<'_, Msg> = column![].spacing(14);
        if t.naming {
            let typed = t.name_typed.trim();
            let mut names = row![].spacing(8);
            for n in &t.name_choices {
                let on = typed.is_empty() && &t.name_pick == n;
                names = names.push(self.btn(
                    &format!("nm-{n}"),
                    None,
                    n,
                    Some(Msg::NamePick(n.clone())),
                    Look::chip(on).p(pad(9.0, 16.0)),
                    if on { TEXT } else { MUTED },
                ));
            }
            let own = iced::widget::text_input("Or type your own name", &t.name_typed)
                .on_input(Msg::NameType)
                .on_submit(Msg::NameSave)
                .padding(pad(11.0, 14.0))
                .size(14)
                .font(crate::ui::sans())
                .style(theme::input_style);
            let said = if typed.is_empty() { t.name_pick.as_str() } else { typed };
            body = body.push(bold("Name your assistant", 18.0, TEXT))
                .push(txt("Say “Hey” and the name to start talking, even while Nightperch is in the tray.", 13.5, MUTED))
                .push(names.wrap())
                .push(own)
                .push(txt(format!("You'll say “Hey {said}”. To hear it, Nightperch keeps the microphone open while it runs; the sound is checked on this PC and not saved."), 12.0, FAINT))
                .push(row![space().width(Length::Fill), self.btn("nm-skip", None, "No wake word", Some(Msg::NameSkip), Look::tonal().p(pad(9.0, 18.0)), TEXT), self.btn("nm-done", None, "Done", Some(Msg::NameSave), Look::primary().p(pad(9.0, 24.0)), ON_PRIMARY)].spacing(10).align_y(Alignment::Center));
        } else if t.installed {
            let mut voices: Column<'_, Msg> = column![].spacing(2);
            for (id, name, about) in voice::VOICES {
                let on = self.settings.voice == id;
                let pick: El<'_> = if on {
                    container(txt("Chosen", 12.0, PRIMARY)).padding(pad(6.0, 14.0)).into()
                } else {
                    self.btn(
                        &format!("su{id}"),
                        None,
                        "Choose",
                        Some(Msg::VoicePick(id)),
                        Look::tonal().p(pad(5.0, 12.0)),
                        TEXT,
                    )
                };
                let play = self.tap(
                    &format!("sh{id}"),
                    icon("play", 14.0, TEXT),
                    Some(Msg::VoiceSample(id)),
                    Look::tonal().p(pad(7.0, 7.0)),
                );
                voices = voices.push(
                    container(
                        row![play, column![txt(name, 14.0, TEXT), txt(about, 12.0, FAINT)].width(Length::Fill), pick]
                            .spacing(12)
                            .align_y(Alignment::Center),
                    )
                    .padding(pad(6.0, 4.0)),
                );
            }
            body = body
                .push(bold("Choose a voice", 18.0, TEXT))
                .push(txt("Press play to hear one. You can change it any time.", 13.0, MUTED))
                .push(
                    container(
                        scrollable(container(voices).padding(Padding { right: 14.0, ..Padding::ZERO }))
                            .style(theme::scroll_style),
                    )
                    .height(Length::Fixed(300.0)),
                )
                .push(
                    row![
                        txt("Microphone", 13.0, MUTED),
                        self.device_chip(Pick::Mic),
                        space().width(Length::Fill),
                        self.btn(
                            "setup-done",
                            None,
                            if self.settings.name_asked { "Done" } else { "Next" },
                            Some(Msg::SetupDone),
                            Look::primary().p(pad(9.0, 24.0)),
                            ON_PRIMARY
                        )
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                );
        } else {
            body = body.push(bold("Talk with Nightperch", 18.0, TEXT))
                .push(txt("A spoken conversation with your model: it listens, answers in a natural voice and stops when you talk over it. Everything runs on this PC.", 13.5, MUTED));
            match &t.installing {
                Some((p, what)) => {
                    body = body
                        .push(txt(format!("{:.0}% · {what}", p * 100.0), 12.5, MUTED))
                        .push(self.bar(*p, PRIMARY, 6.0))
                        .push(row![space().width(Length::Fill), later("Continue in the background")])
                }
                None => {
                    body = body
                        .push(txt(
                            format!("Downloads {} once. You can also do this later in Settings → Voice.", voice::SIZE),
                            12.0,
                            FAINT,
                        ))
                        .push(
                            row![
                                space().width(Length::Fill),
                                later("Not now"),
                                self.btn(
                                    "setup-install",
                                    Some("download"),
                                    "Install voice",
                                    Some(Msg::VoiceInstall),
                                    Look::primary().p(pad(9.0, 18.0)),
                                    ON_PRIMARY
                                )
                            ]
                            .spacing(10)
                            .align_y(Alignment::Center),
                        )
                }
            }
        }
        let card = container(body).width(Length::Fixed(500.0)).padding(24).style(theme::floating(hex(0x222226), 22.0));
        Some(stack![shade(Msg::Noop), container(card).center_x(Length::Fill).center_y(Length::Fill)].into())
    }
}
