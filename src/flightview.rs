//! The app side of Flight path: noting down what happens as it happens, and showing it.
use crate::app::*;
use crate::feat::Act;
use crate::flight::{self, Tone, Turn};
use crate::icons::icon;
use crate::llm::ChatMsg;
use crate::theme::{self, *};
use crate::ui::*;
use iced::widget::{column, container, mouse_area, row, scrollable, space, stack, Column};
use iced::{Alignment, Background, Border, Color, Length};
use std::collections::HashSet;
use std::time::Instant;

/// The most of one text put on screen; copying takes all of it.
const SHOWN: usize = 8000;

#[derive(Default)]
pub struct Recorder {
    /// the request being answered, and when it left
    call: Option<(flight::Call, Instant)>,
    /// why the tool about to run was allowed to
    pub approval: String,
    pub started: Option<Instant>,
}

/// The panel while it is open.
pub struct Panel {
    /// the chat's requests: (message id, what was asked)
    pub asks: Vec<(i64, String)>,
    pub turn: Turn,
    pub open: HashSet<usize>,
    /// follows the newest request as long as the reader has not picked an older one
    newest: bool,
}

impl App {
    /// A request is about to leave for the model.
    pub(crate) fn rec_sent(&mut self, msgs: &[ChatMsg], sampling: &serde_json::Value) {
        let Some(cid) = self.live.as_ref().map(|l| l.conv_id.clone()) else { return };
        let sent = msgs
            .iter()
            .map(|m| {
                let k = flight::key(&m.content);
                self.store.keep_trace_text(&cid, &k, &m.content);
                (m.role.clone(), k)
            })
            .collect();
        let mut c = flight::Call {
            at: crate::data::now(),
            model: self.model_name(),
            sampling: sampling.clone(),
            sent,
            ..Default::default()
        };
        if let Some(r) = &self.report {
            (c.budget, c.used, c.recent, c.total, c.retrieved) =
                (r.budget, r.used(), r.recent_count, r.total_msgs, r.retrieved);
            c.facts = r.facts.clone();
        }
        self.rec.call = Some((c, Instant::now()));
    }

    /// The reply ended. `shown` says it is the last message of the chat; without one the record is
    /// kept under the question.
    pub(crate) fn rec_reply(&mut self, shown: bool, error: Option<String>) {
        let Some((mut c, sent)) = self.rec.call.take() else { return };
        c.secs = sent.elapsed().as_secs_f32();
        c.error = error;
        if let Some(s) = &self.last_stat {
            (c.out, c.tok_s, c.think_secs, c.prompt, c.cached) = (s.tokens, s.tok_s, s.think_secs, s.prompt, s.cached);
            // what was left after writing is the wait for the first word
            if s.tok_s > 0.0 {
                c.first_secs = (c.secs - s.tokens as f32 / s.tok_s).max(0.0);
            }
        }
        let Some(cid) = self.cur.clone() else { return };
        let id = if shown { self.messages.last().map(|m| m.id) } else { Some(-self.turn_id()) };
        if let Some(id) = id {
            self.store.set_trace(id, &cid, &serde_json::to_string(&c).unwrap_or_default());
        }
        self.flight_refresh();
    }

    fn rec_note(&mut self, ms: u64, approval: String) {
        let (Some(cid), Some(m)) = (self.cur.clone(), self.messages.last()) else { return };
        if m.role == "tool" {
            let t = flight::Tool { ms, approval };
            self.store.set_trace(m.id, &cid, &serde_json::to_string(&t).unwrap_or_default());
            self.flight_refresh();
        }
    }

    /// The result of the tool that was running is now the last message.
    pub(crate) fn rec_tool_done(&mut self) {
        let ms = self.rec.started.take().map(|t| t.elapsed().as_millis() as u64).unwrap_or(0);
        let why = std::mem::take(&mut self.rec.approval);
        self.rec_note(ms, why);
    }

    /// A call that was not run is now the last message.
    pub(crate) fn rec_refused(&mut self, why: &str) {
        self.rec_note(0, why.to_string());
    }

    /// Work the model did after its reply.
    pub(crate) fn rec_after(&mut self, conv: &str, what: &str, result: &str) {
        let Some((id, json)) = self.store.last_trace(conv) else { return };
        let Ok(mut c) = serde_json::from_str::<flight::Call>(&json) else { return };
        c.after.push((what.to_string(), result.to_string()));
        self.store.set_trace(id, conv, &serde_json::to_string(&c).unwrap_or_default());
        self.flight_refresh();
    }

    fn build_turn(&self, id: i64) -> Turn {
        let (Some(cid), Some(i)) = (self.cur.as_deref(), self.messages.iter().position(|m| m.id == id)) else {
            return Turn::default();
        };
        let mut t = flight::load(&self.store, cid, &self.messages[i..]);
        // the check of the answer's details against what was read
        let end = self.messages[i + 1..].iter().position(|m| m.role == "user").map_or(self.messages.len(), |n| i + 1 + n);
        for m in &self.messages[i..end] {
            let Some(r) = self.feat.receipts.get(&m.id) else { continue };
            let missing = r.missing.len();
            t.steps.push(flight::Step {
                icon: "shield",
                title: "Checked the answer against what it read".into(),
                line: if missing == 0 {
                    format!("{} details traced to a source", r.traced)
                } else {
                    format!("{missing} not found in anything it read: {}", r.missing.join(", "))
                },
                note: String::new(),
                tone: if missing == 0 { Tone::Good } else { Tone::Warn },
                sections: vec![],
            });
        }
        t
    }

    /// Open the panel, on a given request or the newest.
    pub(crate) fn flight_show(&mut self, pick: Option<i64>) {
        let asks: Vec<(i64, String)> = self
            .messages
            .iter()
            .filter(|m| m.role == "user")
            .map(|m| (m.id, flight::title(&m.content)))
            .collect();
        let Some(last) = asks.last().map(|a| a.0) else {
            self.toast("Nothing has happened in this chat yet.", true);
            return;
        };
        // a reply that has not been on screen yet has not been checked yet
        let id = pick.unwrap_or(last);
        let turn = self.build_turn(id);
        self.feat.flight = Some(Panel { asks, turn, open: HashSet::new(), newest: id == last });
    }

    /// Keep an open panel up with what is happening.
    pub(crate) fn flight_refresh(&mut self) {
        let Some(p) = &self.feat.flight else { return };
        let (newest, shown, open) = (p.newest, p.turn.id, p.open.clone());
        let pick = if newest { None } else { Some(shown) };
        self.flight_show(pick);
        if let Some(p) = &mut self.feat.flight {
            if p.turn.id == shown {
                p.open = open;
            }
        }
    }

    /// The requests of the chat, listed the way the sidebar lists threads.
    fn flight_asks<'a>(&'a self, p: &'a Panel) -> El<'a> {
        let mut list: Column<'_, Msg> = column![].spacing(3);
        for (id, ask) in p.asks.iter().rev() {
            let on = *id == p.turn.id;
            let base = if on { hex(0x2A2A2E) } else { alpha(hex(0x222226), 0.0) };
            list = list.push(self.tap(
                &format!("fpa{id}"),
                txt(short(ask, 30), 13.5, if on { TEXT } else { hex(0xC4C4CA) })
                    .wrapping(iced::widget::text::Wrapping::None),
                Some(Msg::Feat(Act::FlightPick(*id))),
                Look {
                    base,
                    hover: if on { base } else { hex(0x222226) },
                    line: Color::TRANSPARENT,
                    line_hover: Color::TRANSPARENT,
                    radius: 8.0,
                    pad: pad(9.0, 11.0),
                    width: Length::Fill,
                },
            ));
        }
        let head = row![icon("route", 16.0, TEXT), bold("Flight path", 14.0, TEXT)]
            .spacing(10)
            .align_y(Alignment::Center);
        container(
            column![
                container(head).padding(pad(6.0, 8.0)),
                scrollable(list).style(theme::scroll_style).height(Length::Fill)
            ]
            .spacing(10),
        )
        .padding(10)
        .width(Length::Fixed(crate::side::WIDTH - 10.0))
        .height(Length::Fill)
        .style(panel_style)
        .into()
    }

    /// The figures of a request and what it touched.
    fn flight_glance<'a>(&'a self, t: &'a Turn) -> El<'a> {
        let stat = |n: String, what: &'static str, c: Color| {
            container(column![bold(n, 19.0, c), txt(what, 11.5, FAINT)].spacing(3))
                .padding(pad(12.0, 15.0))
                .width(Length::Fill)
                .style(card_style)
        };
        // with nothing recorded, zeros would read as measurements
        let known = t.calls > 0 || !t.unrecorded;
        let mut stats = row![stat(t.tools.to_string(), "tool calls", TEXT)].spacing(8);
        if known {
            stats = stats
                .push(stat(t.calls.to_string(), "model requests", TEXT))
                .push(stat(format!("{:.1} s", t.secs), "spent working", TEXT))
                .push(stat(count(t.prompt), "tokens read", TEXT))
                .push(stat(count(t.out), "tokens written", TEXT));
        }
        if t.failed > 0 {
            stats = stats.push(stat(t.failed.to_string(), "failed or refused", RED));
        }
        let mut touched: Column<'_, Msg> = column![].spacing(12);
        let mut any = false;
        for (name, ic, list) in [
            ("Looked at", "search", &t.looked),
            ("Changed", "file", &t.changed),
            ("Ran", "terminal", &t.ran),
            ("Drew on", "layers", &t.used),
        ] {
            if list.is_empty() {
                continue;
            }
            any = true;
            let mut items: Column<'_, Msg> = column![].spacing(4);
            for s in list.iter().take(6) {
                items = items.push(txt(short(s, 110), 12.5, TEXT));
            }
            if list.len() > 6 {
                items = items.push(txt(format!("and {} more", list.len() - 6), 12.0, FAINT));
            }
            touched = touched.push(
                row![
                    icon(ic, 14.0, MUTED),
                    txt(name, 12.5, MUTED).width(Length::Fixed(72.0)),
                    items.width(Length::Fill)
                ]
                .spacing(10),
            );
        }
        let mut all: Column<'_, Msg> = column![stats].spacing(8);
        if any {
            all = all.push(container(touched).padding(pad(14.0, 15.0)).width(Length::Fill).style(card_style));
        }
        if t.unrecorded {
            all = all.push(txt(
                "Some replies here were made before Flight path kept a record, so what the model was sent for them is not known.",
                12.0,
                AMBER,
            ));
        }
        all.into()
    }

    /// One step of the account, opened or not.
    fn flight_step<'a>(&'a self, p: &'a Panel, i: usize, s: &'a flight::Step) -> El<'a> {
        let open = p.open.contains(&i);
        let color = match s.tone {
            Tone::Plain => hex(0xC4C4CA),
            Tone::Good => TEAL,
            Tone::Warn => AMBER,
            Tone::Bad => RED,
        };
        let badge = container(icon(s.icon, 15.0, color))
            .center_x(Length::Fixed(32.0))
            .center_y(Length::Fixed(32.0))
            .style(|_| container::Style {
                background: Some(Background::Color(hex(0x2A2A2E))),
                border: Border { radius: 8.0.into(), ..Default::default() },
                ..Default::default()
            });
        let mut head = row![
            badge,
            column![
                row![bold(s.title.clone(), 13.5, TEXT), fill(), txt(s.note.clone(), 11.5, FAINT)].spacing(8),
                txt(short(&s.line, 130), 12.5, MUTED).wrapping(iced::widget::text::Wrapping::None)
            ]
            .spacing(4)
            .width(Length::Fill)
            .clip(true),
        ]
        .spacing(13)
        .align_y(Alignment::Center);
        head = head.push(
            container(if s.sections.is_empty() { space().into() } else { icon(if open { "down" } else { "right" }, 11.0, FAINT) })
                .width(Length::Fixed(12.0)),
        );
        let top = self.tap(
            &format!("fps{i}"),
            head,
            (!s.sections.is_empty()).then_some(Msg::Feat(Act::FlightOpen(i))),
            Look {
                base: alpha(hex(0x2A2A2E), 0.0),
                hover: alpha(hex(0x2A2A2E), 0.55),
                line: Color::TRANSPARENT,
                line_hover: Color::TRANSPARENT,
                radius: 10.0,
                pad: pad(9.0, 11.0),
                width: Length::Fill,
            },
        );
        let mut card: Column<'_, Msg> = column![top];
        if open {
            let mut inside: Column<'_, Msg> = column![].spacing(8);
            for (j, x) in s.sections.iter().enumerate() {
                let total = x.body.chars().count();
                let mut body: String = x.body.chars().take(SHOWN).collect();
                if total > SHOWN {
                    body.push_str(&format!("\n… {} more characters. Copy takes all of it.", total - SHOWN));
                }
                let label = row![
                    txt(x.label.clone(), 11.5, FAINT).width(Length::Fill),
                    self.icon_btn(&format!("fpc{i}.{j}"), "copy", Some(Msg::CopyText(x.body.clone())), FAINT)
                ]
                .align_y(Alignment::Center);
                inside = inside.push(
                    container(
                        column![
                            label,
                            txt(body, 12.0, hex(0xD6D6DB)).font(iced::Font::MONOSPACE).width(Length::Fill)
                        ]
                        .spacing(4),
                    )
                    .padding(iced::Padding { top: 4.0, right: 8.0, bottom: 11.0, left: 13.0 })
                    .width(Length::Fill)
                    .style(|_| container::Style {
                        background: Some(Background::Color(hex(0x141416))),
                        border: Border { radius: 9.0.into(), ..Default::default() },
                        ..Default::default()
                    }),
                );
            }
            card = card.push(
                container(inside).padding(iced::Padding { top: 0.0, right: 11.0, bottom: 11.0, left: 56.0 }),
            );
        }
        container(card).width(Length::Fill).style(card_style).into()
    }

    pub(crate) fn flight_layer(&self) -> Option<El<'_>> {
        let p = self.feat.flight.as_ref()?;
        let t = &p.turn;
        let when = chrono::DateTime::from_timestamp(t.at, 0)
            .map(|d| d.with_timezone(&chrono::Local).format("%d %b, %H:%M").to_string())
            .unwrap_or_default();

        let mut steps: Column<'_, Msg> = column![
            self.flight_glance(t),
            container(txt("Step by step", 12.0, FAINT)).padding(iced::Padding { top: 10.0, left: 2.0, bottom: 2.0, right: 0.0 })
        ]
        .spacing(6);
        for (i, s) in t.steps.iter().enumerate() {
            steps = steps.push(self.flight_step(p, i, s));
        }

        let all = !p.open.is_empty();
        let head = row![
            column![
                bold(short(&t.ask, 70), 15.0, TEXT).wrapping(iced::widget::text::Wrapping::None),
                txt(when, 11.5, FAINT)
            ]
            .spacing(3)
            .width(Length::Fill)
            .clip(true),
            self.btn(
                "fpall",
                None,
                if all { "Close all" } else { "Open all" },
                Some(Msg::Feat(Act::FlightAll(!all))),
                Look::ghost().p(pad(7.0, 13.0)).r(8.0),
                MUTED,
            ),
            self.btn(
                "fpcopy",
                Some("copy"),
                "Copy record",
                Some(Msg::Feat(Act::FlightCopy)),
                Look::tonal().p(pad(7.0, 13.0)).r(8.0),
                TEXT,
            ),
            self.icon_btn("fpx", "x", Some(Msg::Feat(Act::FlightClose)), MUTED)
        ]
        .spacing(8)
        .align_y(Alignment::Center);
        let main = container(
            column![
                head,
                scrollable(container(steps).padding(iced::Padding { right: 14.0, ..iced::Padding::ZERO }))
                    .style(theme::scroll_style)
                    .width(Length::Fill)
                    .height(Length::Fill)
            ]
            .spacing(14),
        )
        .padding(iced::Padding { top: 14.0, right: 6.0, bottom: 10.0, left: 18.0 })
        .width(Length::Fill)
        .height(Length::Fill)
        .style(panel_style);

        let frame = mouse_area(
            container(row![self.flight_asks(p), main].spacing(10))
                .max_width(1220)
                .width(Length::Fill)
                .height(Length::Fill)
                .padding(10)
                .style(|_| container::Style {
                    background: Some(Background::Color(crate::side::BACK)),
                    border: Border { color: alpha(Color::WHITE, 0.07), width: 1.0, radius: 20.0.into() },
                    ..Default::default()
                }),
        )
        .on_press(Msg::Noop);
        let shade = mouse_area(
            container(space()).width(Length::Fill).height(Length::Fill).style(|_| container::Style {
                background: Some(Background::Color(alpha(Color::BLACK, 0.55))),
                ..Default::default()
            }),
        )
        .on_press(Msg::Feat(Act::FlightClose));
        Some(stack![shade, container(frame).center_x(Length::Fill).center_y(Length::Fill).padding(30)].into())
    }
}

fn count(n: u32) -> String {
    if n >= 10_000 {
        format!("{:.1}k", n as f32 / 1000.0)
    } else {
        n.to_string()
    }
}

/// The two panels, as the app's own sidebar and page are drawn.
fn panel_style(_: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(BG)),
        border: Border { color: alpha(Color::WHITE, 0.05), width: 1.0, radius: 16.0.into() },
        ..Default::default()
    }
}

fn card_style(_: &iced::Theme) -> container::Style {
    container::Style {
        background: Some(Background::Color(hex(0x222226))),
        border: Border { radius: 12.0.into(), ..Default::default() },
        ..Default::default()
    }
}
