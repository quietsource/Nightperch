//! Chat behaviour: live markdown, follow-the-stream scrolling and the message scrubber.
use crate::app::*;
use crate::theme::{self, *};
use crate::ui::*;
use iced::advanced::widget::operation::{Outcome, Scrollable as ScrollState};
use iced::advanced::widget::{Id, Operation};
use iced::widget::scrollable::{AbsoluteOffset, Viewport};
use iced::widget::{column, container, mouse_area, operation, responsive, row, space, stack};
use iced::{mouse, Background, Border, Color, Length, Padding, Rectangle, Task, Vector};
use std::time::Instant;

pub const THINK: &str = "think-scroll";
/// Within this many pixels of the end counts as "reading the newest text".
const NEAR_END: f32 = 48.0;

/// Container id of a user message, so its position in the thread can be measured.
pub fn mark_id(id: i64) -> Id {
    Id::from(format!("um-{id}"))
}

/// Close whatever markdown is still being typed, so formatting shows while it streams
/// instead of popping in when the closing marker finally arrives.
pub fn heal(md: &str) -> String {
    let mut out = md.to_string();
    if md.lines().filter(|l| l.trim_start().starts_with("```")).count() % 2 == 1 {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("```");
        return out;
    }
    let line = md.rsplit('\n').next().unwrap_or("");
    let body = line.trim_start();
    let body = body.strip_prefix("* ").unwrap_or(body);
    if body.matches('`').count() % 2 == 1 {
        if out.ends_with('`') {
            out.pop();
        } else {
            out.push('`');
        }
        return out;
    }
    let bold = body.matches("**").count();
    if bold % 2 == 1 {
        if out.ends_with("**") {
            out.truncate(out.len() - 2);
        } else {
            out.push_str("**");
        }
    } else if (body.matches('*').count() - bold * 2) % 2 == 1 {
        if out.ends_with('*') {
            out.pop();
        } else if !out.ends_with(' ') {
            out.push('*');
        }
    }
    out
}

/// Reads where every user message sits inside the chat scroll area.
struct Measure {
    want: Vec<(Id, i64)>,
    found: Vec<(i64, f32)>,
    top: f32,
    jump: Option<i64>,
}

impl Operation<(Vec<(i64, f32)>, Option<i64>)> for Measure {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation<(Vec<(i64, f32)>, Option<i64>)>)) {
        operate(self);
    }
    fn scrollable(
        &mut self,
        id: Option<&Id>,
        _bounds: Rectangle,
        content: Rectangle,
        _t: Vector,
        _s: &mut dyn ScrollState,
    ) {
        if id == Some(&Id::new(SCROLL)) {
            self.top = content.y;
        }
    }
    fn container(&mut self, id: Option<&Id>, bounds: Rectangle) {
        let Some(id) = id else { return };
        if let Some((_, m)) = self.want.iter().find(|(w, _)| w == id) {
            self.found.push((*m, bounds.y - self.top));
        }
    }
    fn finish(&self) -> Outcome<(Vec<(i64, f32)>, Option<i64>)> {
        Outcome::Some((self.found.clone(), self.jump))
    }
}

impl App {
    fn user_ids(&self) -> Vec<i64> {
        self.messages.iter().filter(|m| m.role == "user").map(|m| m.id).collect()
    }

    pub fn measure(&self, jump: Option<i64>) -> Task<Msg> {
        let want = self.user_ids().into_iter().map(|i| (mark_id(i), i)).collect();
        iced::advanced::widget::operate(Measure { want, found: vec![], top: 0.0, jump })
            .map(|(m, j)| Msg::Measured(m, j))
    }

    /// Keep the newest text in view, but only while the reader is already there.
    pub fn follow_scroll(&self) -> Task<Msg> {
        if !self.follow {
            return Task::none();
        }
        operation::snap_to_end(SCROLL)
    }

    pub fn on_chat_scroll(&mut self, v: Viewport) -> Task<Msg> {
        let y = v.absolute_offset().y;
        let (content, view) = (v.content_bounds().height, v.bounds().height);
        let gap = (content - view - y).max(0.0);
        if self.jump.is_none() {
            if gap < NEAR_END {
                self.follow = true;
            } else if y < self.scroll_y - 0.5 {
                self.follow = false;
            }
        }
        self.scroll_y = y;
        self.scroll_h = view;
        if self.last_measure.elapsed().as_millis() > 150 && !self.follow {
            self.last_measure = Instant::now();
            return self.measure(None);
        }
        Task::none()
    }

    pub fn on_think_scroll(&mut self, v: Viewport) {
        let y = v.absolute_offset().y;
        let gap = (v.content_bounds().height - v.bounds().height - y).max(0.0);
        if gap < NEAR_END {
            self.think_follow = true;
        } else if y < self.think_y - 0.5 {
            self.think_follow = false;
        }
        self.think_y = y;
    }

    /// Re-parse the streaming reply (throttled) and keep both scroll areas pinned.
    pub fn refresh_live(&mut self, now: Instant) -> Task<Msg> {
        let Some(l) = &mut self.live else { return Task::none() };
        // the whole reply is parsed each time, so long replies are refreshed a little less often
        if now.saturating_duration_since(self.last_parse).as_millis() < (33 + l.text.len() as u128 / 500).min(160) {
            return Task::none();
        }
        if !l.dirty {
            return Task::none();
        }
        l.dirty = false;
        let (inline, vis) = crate::llm::split_think(&l.text);
        if self.think_choice.unwrap_or(vis.is_empty()) {
            let mut all = [l.think.as_str(), inline.as_str()].join("\n").trim().to_string();
            // the newest part is what is being read
            if let Some((cut, _)) = all.char_indices().rev().nth(8000) {
                all = format!("…{}", &all[cut..]);
            }
            l.think_md = iced::widget::markdown::parse(&all).collect();
        }
        let (shown, calls) = crate::livecall::scan(&vis);
        self.rich.apply_live(&shown);
        l.segs = self.rich.segments(&heal(&shown));
        // the task list moves as the model writes it, not once it has finished
        if let Some(c) = calls.iter().rev().find(|c| c.name == "todo_write") {
            let next = crate::livecall::merge_todos(&self.todos, c);
            if !next.is_empty() {
                self.todos = next;
                self.todos_hidden = false;
            }
        }
        // line counts for files being written; each old file is read once, when its path is complete
        let root = self
            .convs
            .iter()
            .find(|c| c.id == l.conv_id)
            .and_then(|c| c.ws_id.as_ref())
            .and_then(|id| self.workspaces.iter().find(|w| &w.id == id))
            .filter(|w| w.has_folder())
            .map(|w| std::path::PathBuf::from(&w.root));
        let mut counts = vec![];
        for c in &calls {
            let path = c.args["path"].as_str().or_else(|| c.args["file_path"].as_str()).unwrap_or("");
            if c.name == "write_file"
                && !c.args["content"].is_null()
                && !path.is_empty()
                && !l.before.contains_key(path)
            {
                let old = root
                    .as_ref()
                    .and_then(|r| crate::tools::resolve(r, path).ok())
                    .filter(|p| std::fs::metadata(p).is_ok_and(|m| m.len() < 2_000_000))
                    .and_then(|p| std::fs::read_to_string(p).ok())
                    .unwrap_or_default();
                l.before.insert(path.to_string(), old);
            }
            if let Some(d) = crate::livecall::diff_of(c, l.before.get(path).map(String::as_str).unwrap_or("")) {
                counts.push(d);
            }
        }
        self.in_flight = counts;
        l.calls = calls;
        self.last_parse = now;
        let think = if self.think_follow { operation::snap_to_end(THINK) } else { Task::none() };
        Task::batch([self.follow_scroll(), think])
    }

    pub fn start_jump(&mut self, marks: Vec<(i64, f32)>, to: Option<i64>) {
        self.marks = marks;
        let Some(id) = to else { return };
        let Some(&(_, y)) = self.marks.iter().find(|(m, _)| *m == id) else { return };
        self.follow = false;
        self.scrub_at = Some(id);
        self.jump = Some((self.scroll_y, (y - 24.0).max(0.0), Instant::now()));
    }

    /// One eased step of a scrubber jump.
    pub fn step_jump(&mut self, now: Instant) -> Task<Msg> {
        let Some((from, to, t0)) = self.jump else { return Task::none() };
        let k = (now.saturating_duration_since(t0).as_secs_f32() / 0.45).min(1.0);
        let e = if k < 0.5 { 4.0 * k * k * k } else { 1.0 - (-2.0 * k + 2.0).powi(3) / 2.0 };
        let y = from + (to - from) * e;
        self.scroll_y = y;
        if k >= 1.0 {
            self.jump = None;
        }
        operation::scroll_to(SCROLL, AbsoluteOffset { x: 0.0, y })
    }

    /// The dot column on the left edge of the chat: one dot per message you sent.
    pub fn scrubber(&self) -> El<'_> {
        responsive(move |size| {
            let users: Vec<&crate::store::Msg> = self.messages.iter().filter(|m| m.role == "user").collect();
            let n = users.len();
            if n < 2 {
                return space().into();
            }
            let step = ((size.height * 0.7) / n as f32).clamp(4.0, 15.0);
            let top = ((size.height - step * n as f32) / 2.0).max(8.0);
            // the dot for the message being read; at the newest text that is the latest one
            let current = if self.follow {
                users.last().map(|m| m.id)
            } else {
                self.scrub_at
                    .or_else(|| {
                        self.marks
                            .iter()
                            .filter(|(_, y)| *y <= self.scroll_y + self.scroll_h * 0.4)
                            .map(|(m, _)| *m)
                            .last()
                    })
                    .or_else(|| users.first().map(|m| m.id))
            };
            let f = theme::cur_fade();
            let mut dots = column![];
            for m in &users {
                let (cur, hot) = (current == Some(m.id), self.scrub == Some(m.id));
                let d = if hot {
                    8.0
                } else if cur {
                    7.0
                } else {
                    5.0
                };
                let d = f32::min(d, step);
                let col = if cur || hot { TEXT } else { alpha(Color::WHITE, 0.16) };
                let dot = container(space()).width(d).height(d).style(move |_| container::Style {
                    background: Some(Background::Color(fa(f, col))),
                    border: Border { radius: (d / 2.0).into(), ..Default::default() },
                    ..Default::default()
                });
                let cell = container(dot).center_x(Length::Fixed(24.0)).center_y(Length::Fixed(step));
                dots = dots.push(
                    mouse_area(cell)
                        .on_enter(Msg::ScrubHover(m.id))
                        .on_exit(Msg::ScrubLeave(m.id))
                        .on_press(Msg::Jump(m.id))
                        .interaction(mouse::Interaction::Pointer),
                );
            }
            let rail = container(dots)
                .padding(Padding { top, left: 6.0, ..Padding::ZERO })
                .width(Length::Fill)
                .height(Length::Fill);
            let mut layers = stack![rail].width(Length::Fill).height(Length::Fill);
            if let Some((i, m)) = users.iter().enumerate().find(|(_, m)| self.scrub == Some(m.id)) {
                let a = self.anims.get("scrub").clamp(0.0, 1.0);
                let y = (top + step * i as f32 - 14.0).clamp(8.0, (size.height - 110.0).max(8.0));
                let body =
                    short(&crate::slash::visible(&m.content).split_whitespace().collect::<Vec<_>>().join(" "), 180);
                let card = container(
                    column![
                        txt(format!("Message {} of {n}", i + 1), 10.5, alpha(FAINT, a)),
                        txt(body, 12.5, alpha(TEXT, a))
                    ]
                    .spacing(4),
                )
                .padding(pad(10.0, 14.0))
                .max_width(320)
                .style(theme::floating(alpha(hex(0x222226), a), 14.0));
                layers = layers.push(
                    container(row![card])
                        .padding(Padding { top: y, left: 34.0 - (1.0 - a) * 6.0, ..Padding::ZERO })
                        .width(Length::Fill)
                        .height(Length::Fill),
                );
            }
            layers.into()
        })
        .into()
    }
}
