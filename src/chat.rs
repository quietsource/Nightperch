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
/// A long conversation is drawn a stretch at a time: this many messages are brought in as the
/// reader nears an end of the stretch, and no more than `KEEP` are ever laid out at once.
pub const PAGE: usize = 30;
pub const KEEP: usize = 90;
/// How close to an end of the stretch, in pixels, the next page is fetched.
const REACH: f32 = 600.0;

/// The stretch after moving a page towards older (`up`) or newer messages.
fn slid((from, to): (usize, usize), len: usize, up: bool) -> (usize, usize) {
    if up {
        let from = from.saturating_sub(PAGE);
        (from, to.min(from + KEEP))
    } else {
        let to = (to + PAGE).min(len);
        (from.max(to.saturating_sub(KEEP)), to)
    }
}

fn anchor_id(id: i64) -> Id {
    Id::from(format!("an-{id}"))
}

/// A message as it sits in the thread, findable when the stretch around it changes.
pub fn anchored<'a>(id: i64, content: El<'a>) -> El<'a> {
    container(content).id(anchor_id(id)).into()
}

/// Finds a message in the thread. Told where it used to be, it scrolls by how far it has moved,
/// so that what is being read stays put while pages come and go around it.
struct Anchor {
    want: Id,
    id: i64,
    up: bool,
    top: f32,
    found: Option<f32>,
    was: Option<f32>,
}

impl Operation<Msg> for Anchor {
    fn traverse(&mut self, operate: &mut dyn FnMut(&mut dyn Operation<Msg>)) {
        operate(self);
    }
    fn scrollable(&mut self, id: Option<&Id>, _b: Rectangle, content: Rectangle, _t: Vector, _s: &mut dyn ScrollState) {
        if id == Some(&Id::new(SCROLL)) {
            self.top = content.y;
        }
    }
    fn container(&mut self, id: Option<&Id>, bounds: Rectangle) {
        if id == Some(&self.want) {
            self.found = Some(bounds.y - self.top);
        }
    }
    fn finish(&self) -> Outcome<Msg> {
        match (self.found, self.was) {
            (Some(y), Some(was)) => Outcome::Chain(Box::new(iced::advanced::widget::operation::scrollable::scroll_by(
                Id::new(SCROLL),
                AbsoluteOffset { x: 0.0, y: y - was },
            ))),
            (Some(y), None) => Outcome::Some(Msg::Slide(self.up, self.id, y)),
            _ => Outcome::None,
        }
    }
}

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
    /// The stretch of messages that is laid out.
    pub fn stretch(&self) -> (usize, usize) {
        let to = self.view_to.unwrap_or(usize::MAX).min(self.messages.len());
        (self.view_from.min(to), to)
    }

    /// Back to the newest messages.
    pub fn tail(&mut self) {
        self.view_to = None;
        self.view_from = self.messages.len().saturating_sub(PAGE);
        self.render_stretch();
    }

    /// Parse the replies inside the stretch and let go of the ones outside it.
    pub fn render_stretch(&mut self) {
        let (from, to) = self.stretch();
        let inside: std::collections::HashSet<i64> = self.messages[from..to].iter().map(|m| m.id).collect();
        self.rendered.retain(|id, _| inside.contains(id));
        let fresh: Vec<crate::store::Msg> = self.messages[from..to]
            .iter()
            .filter(|m| m.role == "assistant" && !self.rendered.contains_key(&m.id))
            .cloned()
            .collect();
        for m in &fresh {
            self.render(m);
            self.audit(m.id);
        }
    }

    fn set_stretch(&mut self, (from, to): (usize, usize)) {
        self.view_from = from;
        self.view_to = (to < self.messages.len()).then_some(to);
        self.render_stretch();
    }

    /// Bring a message into the stretch, for a jump to it.
    pub fn reveal(&mut self, id: i64) {
        let Some(i) = self.messages.iter().position(|m| m.id == id) else { return };
        // the jump moves the view from here on: no page may slide in under it while it is measured
        self.follow = false;
        self.last_slide = Instant::now();
        let (from, to) = self.stretch();
        // room above it too, unless it is already well inside
        if i < from || i >= to || (i < from + 2 && from > 0) {
            let from = i.saturating_sub(PAGE / 2);
            self.set_stretch((from, (from + KEEP).min(self.messages.len())));
        }
    }

    /// The reader is near an end of the stretch: note where one message is, then move.
    pub fn find_anchor(&mut self, up: bool) -> Task<Msg> {
        let (from, to) = self.stretch();
        let mut here = self.messages[from..to].iter().filter(|m| self.msg_visible(m));
        let Some(id) = (if up { here.next() } else { here.next_back() }).map(|m| m.id) else { return Task::none() };
        self.last_slide = Instant::now();
        iced::advanced::widget::operate(Anchor { want: anchor_id(id), id, up, top: 0.0, found: None, was: None })
    }

    /// Move the stretch a page, holding message `id` where it was on screen.
    pub fn slide(&mut self, up: bool, id: i64, was: f32) -> Task<Msg> {
        let now = self.stretch();
        self.set_stretch(slid(now, self.messages.len(), up));
        iced::advanced::widget::operate(Anchor { want: anchor_id(id), id, up, top: 0.0, found: None, was: Some(was) })
    }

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
            if gap < NEAR_END && self.view_to.is_none() {
                self.follow = true;
            } else if y < self.scroll_y - 0.5 && (view - self.scroll_h).abs() <= 0.5 {
                self.follow = false;
            }
        }
        // a pane that changed size moved the offset by itself: that is not the reader scrolling up
        let resized = (view - self.scroll_h).abs() > 0.5;
        let rising = !resized && y < self.scroll_y - 0.5;
        self.scroll_y = y;
        self.scroll_h = view;
        if self.jump.is_none() && self.last_slide.elapsed().as_millis() > 200 {
            if !self.follow && (rising || y < 1.0) && y < REACH && self.stretch().0 > 0 {
                return self.find_anchor(true);
            }
            if !rising && gap < REACH && self.view_to.is_some() {
                return self.find_anchor(false);
            }
        }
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
            let step = ((size.height * 0.7) / n as f32).clamp(8.0, 15.0);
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
                    // none of the measured ones is above: it is the one before the stretch
                    .or_else(|| {
                        let from = self.stretch().0;
                        self.messages[..from].iter().rev().find(|m| m.role == "user").map(|m| m.id)
                    })
                    .or_else(|| users.first().map(|m| m.id))
            };
            let newest = users.last().map(|m| m.id);
            // a very long chat has more messages than there is room for dots: those around the one
            // being read are shown, and the newest always
            let room = (((size.height * 0.85) / step) as usize).max(2);
            let at = users.iter().position(|m| current == Some(m.id)).unwrap_or(n - 1);
            let first = at.saturating_sub(room / 2).min(n.saturating_sub(room));
            let mut shown: Vec<(usize, &crate::store::Msg)> =
                users.iter().copied().enumerate().skip(first).take(room).collect();
            if shown.last().is_some_and(|(i, _)| *i != n - 1) {
                shown.pop();
                shown.push((n - 1, users[n - 1]));
            }
            let top = ((size.height - step * shown.len() as f32) / 2.0).max(8.0);
            let f = theme::cur_fade();
            let mut dots = column![];
            for (_, m) in &shown {
                let (cur, hot) = (current == Some(m.id), self.scrub == Some(m.id));
                let d = if hot {
                    8.0
                } else if cur {
                    7.0
                } else {
                    5.0
                };
                let d = f32::min(d, step);
                // the newest message is white like the New buttons; the one being read stands out too
                let col = if newest == Some(m.id) {
                    Color::WHITE
                } else if cur || hot {
                    TEXT
                } else {
                    alpha(Color::WHITE, 0.16)
                };
                let d = if newest == Some(m.id) { d.max(f32::min(7.0, step)) } else { d };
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
            if let Some((row_at, (i, m))) = shown.iter().enumerate().find(|(_, (_, m))| self.scrub == Some(m.id)) {
                let a = self.anims.get("scrub").clamp(0.0, 1.0);
                let y = (top + step * row_at as f32 - 14.0).clamp(8.0, (size.height - 110.0).max(8.0));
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
                // a plain card: no shadow and no outline around it
                .style(theme::tinted(alpha(SURFACE2, a), Color::TRANSPARENT, 14.0));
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
    /// The task list as numbers down the right edge, level with the message dots on the left.
    /// The current one is bright, finished ones are struck through, and hovering one reads it.
    pub fn task_rail(&self) -> El<'_> {
        responsive(move |size| {
            const LINE: f32 = 18.0;
            const EDGE: f32 = 14.0;
            let tasks = self.todos.len();
            if tasks == 0 {
                return space().into();
            }
            let now = self
                .todos
                .iter()
                .position(|t| t.status == "in_progress")
                .or_else(|| self.todos.iter().position(|t| t.status == "pending"));
            // those around the current one when there are too many
            let fit = (((size.height * 0.7) / LINE) as usize).max(3).min(tasks);
            let from = now.unwrap_or(tasks - 1).saturating_sub(fit / 2).min(tasks - fit);
            let top = ((size.height - LINE * fit as f32) / 2.0).max(8.0);
            let f = theme::cur_fade();
            let mut numbers = column![];
            for (i, task) in self.todos.iter().enumerate().skip(from).take(fit) {
                let over = matches!(task.status.as_str(), "done" | "cancelled");
                let col = if now == Some(i) {
                    Color::WHITE
                } else if self.task_hover == Some(i) {
                    TEXT
                } else {
                    alpha(Color::WHITE, 0.34)
                };
                let number: iced::widget::text::Span<'_, ()> =
                    iced::widget::span(format!("{}.", i + 1)).strikethrough(over);
                let cell = container(iced::widget::rich_text([number]).size(12).color(fa(f, col)))
                    .center_x(Length::Fixed(24.0))
                    .center_y(Length::Fixed(LINE));
                numbers = numbers.push(
                    mouse_area(cell)
                        .on_enter(Msg::TaskHover(i))
                        .on_exit(Msg::TaskLeave(i))
                        .interaction(mouse::Interaction::Pointer),
                );
            }
            let rail = container(numbers)
                .align_right(Length::Fill)
                .height(Length::Fill)
                .padding(Padding { top, right: EDGE, ..Padding::ZERO });
            let mut layers = stack![rail].width(Length::Fill).height(Length::Fill);
            let hovered = self.task_hover.filter(|i| (from..from + fit).contains(i));
            if let Some((i, task)) = hovered.and_then(|i| Some((i, self.todos.get(i)?))) {
                let a = self.anims.get("task").clamp(0.0, 1.0);
                let y = (top + LINE * (i - from) as f32 - 14.0).clamp(8.0, (size.height - 110.0).max(8.0));
                let state = match task.status.as_str() {
                    "done" => " · done",
                    "cancelled" => " · cancelled",
                    "in_progress" => " · in progress",
                    _ => "",
                };
                let card = container(
                    column![
                        txt(format!("Task {} of {tasks}{state}", i + 1), 10.5, alpha(FAINT, a)),
                        txt(short(&task.task, 300), 12.5, alpha(TEXT, a))
                    ]
                    .spacing(4),
                )
                .padding(pad(10.0, 14.0))
                .max_width(320)
                .style(theme::tinted(alpha(SURFACE2, a), Color::TRANSPARENT, 14.0));
                layers = layers.push(
                    container(card)
                        .align_right(Length::Fill)
                        .height(Length::Fill)
                        .padding(Padding { top: y, right: EDGE + 28.0 - (1.0 - a) * 6.0, ..Padding::ZERO }),
                );
            }
            layers.into()
        })
        .into()
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_chat_is_drawn_a_stretch_at_a_time() {
        // older pages come in at the top, and the newest go once there are too many
        assert_eq!(slid((270, 300), 300, true), (240, 300));
        assert_eq!(slid((210, 300), 300, true), (180, 270));
        assert_eq!(slid((10, 100), 300, true), (0, 90));
        // and back again
        assert_eq!(slid((0, 90), 300, false), (30, 120));
        assert_eq!(slid((200, 290), 300, false), (210, 300));
    }
}
