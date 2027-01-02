//! The app side of Rewind, Receipts and Night Shift. Flight path is in `flightview`.
use crate::app::*;
use crate::icons::icon;
use crate::schedule::{self, Job};
use crate::theme::{self, *};
use crate::ui::*;
use crate::{data, receipts, rewind, tools};
use iced::widget::{column, container, mouse_area, row, scrollable, space, stack, text_input, Column};
use iced::{Alignment, Background, Border, Color, Length, Task};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub enum Act {
    Rewind(i64),
    /// open or close the list of files a request changed
    Changes(i64),
    /// show or hide one file's diff in that list
    ChangedFile(usize),
    Details(i64),
    Verify(i64),
    Flight,
    FlightClose,
    FlightPick(i64),
    FlightOpen(usize),
    FlightAll(bool),
    FlightCopy,
    HubInput(String),
    HubSave,
    HubChecked(String, Result<String, bool>),
    HubRemove,
    Jobs(bool),
    JobText(String),
    JobAdd,
    JobToggle(String),
    JobDelete(String),
    JobRun(String),
    Tick,
}

#[derive(Default)]
pub struct Features {
    pub rewinds: rewind::Journal,
    changes: Option<Changes>,
    pub receipts: HashMap<i64, receipts::Report>,
    open: HashSet<i64>,
    pub flight: Option<crate::flightview::Panel>,
    pub jobs: Vec<Job>,
    pub jobs_open: bool,
    /// the Hugging Face token being typed, and what became of saving it
    pub hub_input: String,
    pub hub_note: Option<String>,
    pub hub_busy: bool,
    job_text: String,
    /// the reply in progress was started by a schedule: nobody is there to approve anything
    pub unattended: bool,
}

/// The list of changed files as it was last opened, worked out once rather than every frame.
struct Changes {
    turn: i64,
    open: bool,
    files: Vec<FileDiff>,
    shown: Option<usize>,
}

struct FileDiff {
    name: String,
    added: u32,
    removed: u32,
    /// `None` if either side is not text
    diff: Option<String>,
}

fn file_diffs(turn: &rewind::Turn) -> Vec<FileDiff> {
    let text = |side: &Option<String>| match side {
        None => Some(String::new()),
        Some(h) => rewind::content(h).and_then(|b| String::from_utf8(b).ok()),
    };
    turn.net()
        .into_iter()
        .map(|c| {
            let name = c.path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            let sides = text(&c.before).zip(text(&c.after));
            let (added, removed) = sides.as_ref().map(|(a, b)| crate::tools::diff_counts(a, b)).unwrap_or_default();
            let diff = sides.map(|(a, b)| crate::tools::diff_lines(&a, &b));
            FileDiff { name, added: added as u32, removed: removed as u32, diff }
        })
        .collect()
}

const JOBS_KEY: &str = "schedules";

impl App {
    pub(crate) fn load_jobs(&mut self) {
        self.feat.jobs = self.store.kv_get(JOBS_KEY).and_then(|j| serde_json::from_str(&j).ok()).unwrap_or_default();
    }
    fn save_jobs(&self) {
        self.store.kv_set(JOBS_KEY, &serde_json::to_string(&self.feat.jobs).unwrap_or_default());
    }

    /// The message that started the request now being worked on.
    pub(crate) fn turn_id(&self) -> i64 {
        self.messages.iter().rev().find(|m| m.role == "user").map(|m| m.id).unwrap_or(0)
    }

    pub(crate) fn load_rewinds(&mut self) {
        self.feat.rewinds = self.cur.as_deref().map(rewind::load).unwrap_or_default();
        // an open list follows what is now in the journal
        if let Some(c) = &mut self.feat.changes {
            match self.feat.rewinds.get(&c.turn) {
                Some(t) => c.files = file_diffs(t),
                None => self.feat.changes = None,
            }
        }
    }

    /// Check the details of a finished reply against what was read for its request.
    pub(crate) fn audit(&mut self, id: i64) {
        let Some(i) = self.messages.iter().position(|m| m.id == id) else { return };
        let m = &self.messages[i];
        if m.role != "assistant" || !tools::parse_calls(&crate::llm::split_think(&m.content).1).is_empty() {
            return;
        }
        let start = self.messages[..i].iter().rposition(|m| m.role == "user").unwrap_or(0);
        let read_something = self.messages[start..i]
            .iter()
            .any(|m| m.role == "tool" && m.content.lines().next().is_some_and(|l| l.contains("status=\"ok\"")));
        if !read_something {
            return;
        }
        let Some(reply) = self.rendered.get(&id).map(|r| r.plain.clone()) else { return };
        // what the model read, what it was told, and what it asked for; never its own earlier prose
        let mut sources = chrono::Local::now().format("%d %B %Y %Y-%m-%d\n").to_string();
        for m in &self.messages[..i] {
            match m.role.as_str() {
                "assistant" => {
                    for c in tools::parse_calls(&crate::llm::split_think(&m.content).1).into_iter().flatten() {
                        sources.push_str(&c.args.to_string().replace("\\\\", "/"));
                        sources.push('\n');
                    }
                }
                _ => {
                    sources.push_str(&m.content);
                    sources.push('\n');
                }
            }
        }
        let report = receipts::check(&reply, &sources);
        if report.traced + report.missing.len() > 0 {
            self.feat.receipts.insert(id, report);
        }
    }

    pub(crate) fn receipt_row<'a>(&'a self, id: i64) -> Option<El<'a>> {
        let r = self.feat.receipts.get(&id)?;
        let n = r.missing.len();
        if n == 0 {
            return Some(
                row![
                    icon("check", 12.0, TEAL),
                    txt(
                        format!(
                            "{} {} traced to what it read",
                            r.traced,
                            if r.traced == 1 { "detail" } else { "details" }
                        ),
                        12.0,
                        FAINT
                    )
                ]
                .spacing(7)
                .align_y(Alignment::Center)
                .into(),
            );
        }
        let open = self.feat.open.contains(&id);
        let words = format!("{n} {} not found in anything it read", if n == 1 { "detail" } else { "details" });
        let head = self.tap(
            &format!("rcpt{id}"),
            row![
                icon("shield", 13.0, AMBER),
                txt(words, 12.5, AMBER),
                icon(if open { "down" } else { "right" }, 10.0, FAINT)
            ]
            .spacing(7)
            .align_y(Alignment::Center),
            Some(Msg::Feat(Act::Details(id))),
            Look::ghost().w(Length::Shrink).p(pad(4.0, 8.0)).r(10.0),
        );
        let mut col = column![head].spacing(6);
        if open {
            let list = column(r.missing.iter().map(|m| txt(m.clone(), 12.5, TEXT).font(iced::Font::MONOSPACE).into()))
                .spacing(3);
            let ask = self.btn(
                &format!("rcpv{id}"),
                Some("search"),
                "Ask it to check these",
                Some(Msg::Feat(Act::Verify(id))),
                Look::tonal().p(pad(5.0, 12.0)),
                TEXT,
            );
            col = col.push(
                container(
                    column![
                        list,
                        txt("Matched by text, so a sum or conversion it worked out can show up here too.", 11.5, FAINT),
                        ask
                    ]
                    .spacing(8),
                )
                .padding(pad(10.0, 14.0))
                .style(theme::tinted(alpha(AMBER, 0.05), alpha(AMBER, 0.2), 12.0)),
            );
        }
        Some(col.into())
    }

    /// The latest request that changed files: its bar sits beside the composer.
    pub(crate) fn docked_rewind(&self) -> Option<i64> {
        self.feat.rewinds.iter().rev().find(|(_, t)| !t.net().is_empty()).map(|(turn, _)| *turn)
    }

    /// What a request changed, with the button to undo it. `narrow` puts the button underneath.
    pub(crate) fn rewind_bar<'a>(&'a self, turn: i64, narrow: bool) -> Option<El<'a>> {
        let t = self.feat.rewinds.get(&turn)?;
        let files = t.net();
        if files.is_empty() {
            return None;
        }
        let count = format!(
            "{} {} {}",
            files.len(),
            if files.len() == 1 { "file" } else { "files" },
            if t.undone { "put back as before" } else { "changed" }
        );
        let list = self.feat.changes.as_ref().filter(|c| c.turn == turn);
        let open = list.is_some_and(|c| c.open);
        let button = self.btn(
            &format!("rwd{turn}"),
            Some(if t.undone { "refresh" } else { "undo" }),
            if t.undone { "Redo" } else { "Undo changes" },
            (!self.working()).then_some(Msg::Feat(Act::Rewind(turn))),
            Look::tonal().p(pad(6.0, 13.0)),
            TEXT,
        );
        let head = self.tap(
            &format!("chg{turn}"),
            row![
                icon("file", 15.0, MUTED),
                txt(count, 13.0, TEXT).width(Length::Fill),
                icon(if open { "down" } else { "up" }, 11.0, FAINT)
            ]
            .spacing(9)
            .align_y(Alignment::Center),
            Some(Msg::Feat(Act::Changes(turn))),
            Look { pad: pad(6.0, 6.0), radius: 8.0, ..Look::ghost() }.w(Length::Fill),
        );
        let bar: El<'a> = if narrow {
            column![head, button].spacing(7).into()
        } else {
            row![head, button].spacing(11).align_y(Alignment::Center).into()
        };
        // the list sits above the count and grows upward, so the count and button stay put
        let mut body: iced::widget::Column<'a, Msg> = column![].spacing(7);
        let height = self.anims.get("changes").clamp(0.0, 1.0);
        if let Some(c) = list.filter(|c| c.open || height > 0.01) {
            body = body.push(container(self.change_list(c)).max_height(320.0 * height).clip(true));
        }
        let body = body.push(bar);
        Some(
            container(body)
                .padding(pad(10.0, 14.0))
                .max_width(if narrow { f32::INFINITY } else { 720.0 })
                .width(if narrow { Length::Fill } else { Length::Shrink })
                .style(theme::card_plain(theme::pick(hex(0x202024), theme::PANEL_CARD), 18.0))
                .into(),
        )
    }

    fn change_list<'a>(&'a self, c: &'a Changes) -> El<'a> {
        let wrap = iced::widget::text::Wrapping::WordOrGlyph;
        let mut rows: iced::widget::Column<'a, Msg> = column![].spacing(2);
        for (i, f) in c.files.iter().enumerate() {
            let shown = c.shown == Some(i);
            rows = rows.push(self.tap(
                &format!("chf{}-{i}", c.turn),
                row![
                    txt(f.name.clone(), 12.0, if shown { TEXT } else { MUTED }).width(Length::Fill).wrapping(wrap),
                    self.diff_chip(f.added, f.removed, 11.0)
                ]
                .spacing(8)
                .align_y(Alignment::Center),
                Some(Msg::Feat(Act::ChangedFile(i))),
                Look { pad: pad(5.0, 6.0), radius: 8.0, ..Look::ghost() }.w(Length::Fill),
            ));
            if !shown {
                continue;
            }
            let Some(diff) = &f.diff else {
                rows = rows.push(txt("Not a text file.", 11.5, FAINT));
                continue;
            };
            const LINES: usize = 300;
            let mut code: iced::widget::Column<'a, Msg> = column![].spacing(1);
            for line in diff.lines().take(LINES) {
                let color = match line.chars().next() {
                    Some('+') => TEAL,
                    Some('-') => RED,
                    Some('@') => PRIMARY,
                    _ => FAINT,
                };
                code = code.push(
                    iced::widget::text(line.chars().take(400).collect::<String>())
                        .size(11.0)
                        .font(iced::Font::MONOSPACE)
                        .color(theme::fade(color))
                        .wrapping(wrap),
                );
            }
            if diff.lines().count() > LINES {
                code = code.push(txt("Only the first 300 lines are shown.", 11.0, AMBER));
            }
            rows = rows.push(
                container(code)
                    .padding(pad(8.0, 8.0))
                    .width(Length::Fill)
                    .style(theme::card_plain(theme::pick(hex(0x141417), hex(0x101010)), 10.0)),
            );
        }
        // room on the right for the scrollbar
        iced::widget::scrollable(container(rows).padding(iced::Padding { right: 12.0, ..iced::Padding::ZERO }))
            .style(theme::scroll_style)
            .height(Length::Shrink)
            .into()
    }

    /// Commands handled here instead of going to the model. True if `text` was one.
    pub(crate) fn local_command(&mut self, text: &str) -> bool {
        let (word, rest) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
        match word {
            "/flight" => {
                let _ = self.feat_act(Act::Flight);
                true
            }
            "/schedule" => {
                if rest.trim().is_empty() {
                    self.feat.jobs_open = true;
                } else {
                    self.add_job(rest);
                }
                true
            }
            _ => false,
        }
    }

    fn add_job(&mut self, text: &str) -> bool {
        match self.make_job(text) {
            Ok(said) => {
                self.toast(said, false);
                true
            }
            Err(e) => {
                self.toast(e, true);
                false
            }
        }
    }
    pub(crate) fn make_job(&mut self, text: &str) -> Result<String, String> {
        let Some((when, next, prompt)) = schedule::parse(text.trim(), chrono::Local::now()) else {
            return Err("Start with a time: daily 08:00, weekdays 9am, every 2h, in 45m or at 17:30".into());
        };
        if prompt.trim().is_empty() {
            return Err("Say what to do after the time".into());
        }
        let job = Job {
            id: data::new_id(),
            prompt,
            when,
            next,
            enabled: true,
            ws_id: self.cur_ws().map(|w| w.id.clone()),
            last: None,
        };
        let said = format!("Scheduled: {}", schedule::describe(&job));
        self.feat.jobs.push(job);
        self.save_jobs();
        Ok(said)
    }

    /// Start a scheduled request in a chat of its own.
    fn run_job(&mut self, job: Job) -> Task<Msg> {
        let c =
            self.store.new_conversation(job.ws_id.as_deref().filter(|id| self.workspaces.iter().any(|w| w.id == *id)));
        self.refresh();
        self.load_conversation(&c.id);
        let title: String = job.prompt.chars().take(40).collect();
        self.store.rename_conversation(&c.id, &format!("Night Shift · {title}"));
        self.go(Screen::Chat);
        let t = self.send_text(&job.prompt);
        self.feat.unattended = true;
        self.toast("Night Shift started", false);
        t
    }

    /// Whether a scheduled run can start without getting in anyone's way.
    fn free_for_job(&self) -> bool {
        let engine_ready = self.selected_eng().is_none() || self.eng.is_some();
        let have_model = self.remote().is_some()
            || self.selected_eng().is_some()
            || self.settings.active_model.is_some()
            || self.port().is_some();
        engine_ready
            && have_model
            && !self.working()
            && !self.talk.on
            && self.composer.text().trim().is_empty()
            && self.attachments.is_empty()
            && self.eng_loading.is_none()
            && !matches!(self.server, Server::Starting(_))
    }

    /// A scheduled run has finished; say so if nobody was watching.
    pub(crate) fn job_done(&mut self) {
        if !std::mem::take(&mut self.feat.unattended) {
            return;
        }
        if self.hidden || !self.focused {
            let last = self
                .messages
                .iter()
                .rev()
                .find(|m| m.role == "assistant")
                .and_then(|m| self.rendered.get(&m.id))
                .map(|r| short(&r.plain.replace(['\n', '#', '*'], " "), 180))
                .unwrap_or_else(|| "Finished.".into());
            crate::tray::tell("Night Shift finished", &last);
        }
    }

    #[cfg(debug_assertions)]
    /// Sample content for looking at these screens (`NIGHTPERCH_SCREEN`); use a throwaway data folder.
    pub(crate) fn demo_features(&mut self, screen: &str) {
        let c = self.store.new_conversation(None);
        self.load_conversation(&c.id);
        self.store.rename_conversation(&c.id, "Weekend in Porto");
        self.refresh();
        self.go(Screen::Chat);
        self.anims.snap("enter", 1.0, 1.0);
        self.server = Server::On { port: 0, model: "Demo".into() };
        self.loaded_ctx = 65536;
        if matches!(screen, "rich" | "zoom") {
            self.push_msg("user", "Help me plan a weekend away, and show how booking works.");
            self.push_msg("assistant", "Tell me what you want:\n\n```a2ui\n{\"createSurface\":{\"surfaceId\":\"trip\",\"components\":[{\"id\":\"root\",\"component\":\"Card\",\"child\":\"col\"},{\"id\":\"col\",\"component\":\"Column\",\"children\":[\"t\",\"city\",\"nights\",\"pace\",\"car\",\"go\"]},{\"id\":\"t\",\"component\":\"Text\",\"text\":\"Plan a trip\",\"variant\":\"h3\"},{\"id\":\"city\",\"component\":\"TextField\",\"label\":\"Where to\",\"value\":{\"@path\":\"/city\"}},{\"id\":\"nights\",\"component\":\"Slider\",\"label\":\"Nights\",\"min\":1,\"max\":14,\"value\":{\"@path\":\"/nights\"}},{\"id\":\"pace\",\"component\":\"ChoicePicker\",\"label\":\"Pace\",\"variant\":\"mutuallyExclusive\",\"options\":[{\"label\":\"Slow\",\"value\":\"slow\"},{\"label\":\"Balanced\",\"value\":\"mid\"},{\"label\":\"Packed\",\"value\":\"full\"}],\"value\":{\"@path\":\"/pace\"}},{\"id\":\"car\",\"component\":\"CheckBox\",\"label\":\"I will have a car\",\"value\":{\"@path\":\"/car\"}},{\"id\":\"go\",\"component\":\"Button\",\"variant\":\"primary\",\"child\":\"gt\",\"action\":{\"event\":{\"name\":\"plan_trip\",\"context\":{\"city\":{\"@path\":\"/city\"}}}}},{\"id\":\"gt\",\"component\":\"Text\",\"text\":\"Plan it\"}],\"dataModel\":{\"city\":\"Porto\",\"nights\":3,\"pace\":[\"mid\"],\"car\":false}}}\n```\n\nAnd this is how a booking goes:\n\n```mermaid\nflowchart LR\n A[Choose dates] --> B{Rooms free?}\n B -->|yes| C[Hold room]\n B -->|no| A\n C --> D[Pay]\n D --> E([Confirmed])\n```");
        } else if screen != "jobs" {
            self.push_msg("user", "Tidy the trip notes and tell me what it will cost.");
            self.push_msg(
                "assistant",
                "<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"notes/trip.md\"}}</tool_call>",
            );
            self.push_msg("tool", "<tool_result name=\"read_file\" status=\"ok\">\nPorto, 3 nights. Hotel 96 EUR per night. Train 24.50 each way.\n</tool_result>");
            self.push_msg("assistant", "<tool_call>{\"name\":\"edit_file\",\"arguments\":{\"path\":\"notes/trip.md\",\"old\":\"a\",\"new\":\"b\"}}</tool_call>");
            self.push_msg("tool", "<tool_result name=\"edit_file\" status=\"ok\" diff=\"+4 -2\">\nEdit applied to notes/trip.md. [+4 -2]\n</tool_result>");
            let turn = self.turn_id();
            rewind::record(
                &c.id,
                turn,
                &data::home().join("notes").join("trip.md"),
                Some(b"a".to_vec()),
                Some(b"b".to_vec()),
            );
            self.load_rewinds();
            self.push_msg("assistant", "Done. The hotel is 96 EUR a night and the train 24.50 each way, so budget about 340 EUR. Breakfast at `Casa Ribeira` is extra.");
            self.feat.open.extend(self.feat.receipts.keys().copied());
        }
        if screen == "flight" {
            let _ = self.feat_act(Act::Flight);
        }
        if screen == "zoom" {
            if let Some(k) = self.rich.diagrams.keys().next().cloned() {
                self.rich.viewing = Some(k);
            }
        }
        if screen == "jobs" {
            if self.feat.jobs.is_empty() {
                let _ = self.make_job("weekdays 9am Summarise what changed in this project since yesterday");
                let _ = self.make_job("every 2h Check the build log and tell me if anything broke");
            }
            self.feat.jobs_open = true;
        }
    }

    /// Give the engine the token that is stored now (or none).
    pub(crate) fn engine_token_task(&self) -> Task<Msg> {
        let Some(h) = self.eng.clone() else { return Task::none() };
        Task::perform(async move { crate::engine::set_hub_token(&h, crate::hftoken::get()).await }, Msg::EngNoop)
    }

    /// The token's place in Settings.
    pub(crate) fn hub_settings(&self) -> El<'_> {
        let saved = crate::hftoken::get().is_some();
        let account = self.store.kv_get("hf_account").unwrap_or_default();
        let status = match (saved, account.is_empty()) {
            (true, false) => format!("Signed in as {account}."),
            (true, true) => "A token is saved.".into(),
            _ => "No token saved.".into(),
        };
        let field = crate::menu::ctx(
            crate::menu::Target::Field(crate::menu::Field {
                value: self.feat.hub_input.clone(),
                secret: true,
                set: std::sync::Arc::new(|t| Msg::Feat(Act::HubInput(t))),
            }),
            text_input("hf_…", &self.feat.hub_input)
                .on_input(|t| Msg::Feat(Act::HubInput(t)))
                .on_submit(Msg::Feat(Act::HubSave))
                .secure(true)
                .padding(pad(10.0, 14.0))
                .size(14)
                .style(theme::input_style),
        );
        let mut actions = row![
            container(field).width(Length::Fill),
            self.btn(
                "hf-save",
                None,
                "Save",
                Some(Msg::Feat(Act::HubSave)),
                Look::primary().p(pad(9.0, 18.0)),
                ON_PRIMARY
            )
        ]
        .spacing(10)
        .align_y(Alignment::Center);
        if saved {
            actions = actions.push(self.btn(
                "hf-remove",
                None,
                "Remove",
                Some(Msg::Feat(Act::HubRemove)),
                Look::tonal().p(pad(9.0, 16.0)),
                TEXT,
            ));
        }
        let mut col = column![txt("An access token opens gated and private models and raises Hugging Face's request limits. Make one with read access at huggingface.co/settings/tokens. It is stored encrypted and sent only to Hugging Face.", 12.0, FAINT), actions, txt(status, 12.5, MUTED)].spacing(10);
        if let Some(n) = &self.feat.hub_note {
            col = col.push(txt(n.clone(), 12.5, AMBER));
        }
        col.into()
    }

    pub(crate) fn feat_act(&mut self, a: Act) -> Task<Msg> {
        match a {
            Act::Rewind(turn) => {
                if self.working() {
                    return Task::none();
                }
                let Some(cid) = self.cur.clone() else { return Task::none() };
                let undoing = self.feat.rewinds.get(&turn).is_some_and(|t| !t.undone);
                let (done, left) = rewind::flip(&cid, turn);
                self.load_rewinds();
                if left.is_empty() {
                    self.toast(
                        format!(
                            "{} {done} {}",
                            if undoing { "Restored" } else { "Reapplied" },
                            if done == 1 { "file" } else { "files" }
                        ),
                        false,
                    );
                } else {
                    let names: Vec<String> =
                        left.iter().filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_string())).collect();
                    self.toast(format!("Left alone, changed since: {}", names.join(", ")), true);
                }
            }
            Act::Changes(turn) => {
                let open = self.feat.changes.as_ref().is_some_and(|c| c.turn == turn && c.open);
                if open {
                    if let Some(c) = &mut self.feat.changes {
                        c.open = false;
                    }
                    self.anims.set("changes", 0.0);
                } else if let Some(t) = self.feat.rewinds.get(&turn) {
                    self.feat.changes = Some(Changes { turn, open: true, files: file_diffs(t), shown: None });
                    self.anims.snap("changes", 0.0, 1.0);
                }
            }
            Act::ChangedFile(i) => {
                if let Some(c) = &mut self.feat.changes {
                    c.shown = (c.shown != Some(i)).then_some(i);
                }
            }
            Act::Details(id) => {
                if !self.feat.open.remove(&id) {
                    self.feat.open.insert(id);
                }
            }
            Act::Verify(id) => {
                let Some(r) = self.feat.receipts.get(&id) else { return Task::none() };
                let list = r.missing.join(", ");
                return self.send_text(&format!("These details in your last answer are not in anything you read: {list}. Check each with your tools. Correct what is wrong, and say which you could not confirm."));
            }
            Act::Flight => self.flight_show(None),
            Act::FlightClose => self.feat.flight = None,
            Act::FlightPick(id) => self.flight_show(Some(id)),
            Act::FlightOpen(i) => {
                if let Some(p) = &mut self.feat.flight {
                    if !p.open.remove(&i) {
                        p.open.insert(i);
                    }
                }
            }
            Act::FlightAll(on) => {
                if let Some(p) = &mut self.feat.flight {
                    p.open = if on { (0..p.turn.steps.len()).collect() } else { Default::default() };
                }
            }
            Act::FlightCopy => {
                if let Some(p) = &self.feat.flight {
                    let text = crate::flight::markdown(&p.turn);
                    self.toast("Copied the whole record.", false);
                    return iced::clipboard::write(text);
                }
            }
            Act::HubInput(t) => {
                self.feat.hub_input = t;
                self.feat.hub_note = None;
            }
            Act::HubSave => {
                let token = self.feat.hub_input.trim().to_string();
                if token.is_empty() || self.feat.hub_busy {
                    return Task::none();
                }
                self.feat.hub_busy = true;
                self.feat.hub_note = Some("Checking with Hugging Face…".into());
                return Task::perform(crate::hftoken::account(token.clone()), move |r| {
                    Msg::Feat(Act::HubChecked(token.clone(), r))
                });
            }
            Act::HubChecked(token, found) => {
                self.feat.hub_busy = false;
                if found == Err(true) {
                    self.feat.hub_note = Some("Hugging Face does not accept that token, so it was not saved.".into());
                    return Task::none();
                }
                if let Err(e) = crate::hftoken::set(Some(&token)) {
                    self.feat.hub_note = Some(format!("It could not be saved: {e}"));
                    return Task::none();
                }
                self.feat.hub_input.clear();
                let account = found.clone().unwrap_or_default();
                self.store.kv_set("hf_account", &account);
                self.feat.hub_note =
                    found.is_err().then(|| "Saved. Hugging Face could not be reached to check it.".into());
                return self.engine_token_task();
            }
            Act::HubRemove => {
                if let Err(e) = crate::hftoken::set(None) {
                    self.feat.hub_note = Some(format!("It could not be removed: {e}"));
                    return Task::none();
                }
                self.store.kv_set("hf_account", "");
                self.feat.hub_note = None;
                return self.engine_token_task();
            }
            Act::Jobs(open) => self.feat.jobs_open = open,
            Act::JobText(t) => self.feat.job_text = t,
            Act::JobAdd => {
                let t = self.feat.job_text.clone();
                if self.add_job(&t) {
                    self.feat.job_text.clear();
                }
            }
            Act::JobToggle(id) => {
                if let Some(j) = self.feat.jobs.iter_mut().find(|j| j.id == id) {
                    j.enabled = !j.enabled;
                    if j.enabled {
                        if let Some(n) = schedule::following(&j.when, chrono::Local::now()) {
                            j.next = n;
                        }
                    }
                }
                self.save_jobs();
            }
            Act::JobDelete(id) => {
                self.feat.jobs.retain(|j| j.id != id);
                self.save_jobs();
            }
            Act::JobRun(id) => {
                if !self.free_for_job() {
                    self.toast("Pick a model and let the current reply finish first.", true);
                    return Task::none();
                }
                let Some(job) = self.feat.jobs.iter().find(|j| j.id == id).cloned() else { return Task::none() };
                self.feat.jobs_open = false;
                return self.run_job(job);
            }
            Act::Tick => {
                if !self.free_for_job() {
                    return Task::none();
                }
                if let Some(job) = schedule::take_due(&mut self.feat.jobs, chrono::Local::now()) {
                    self.save_jobs();
                    return self.run_job(job);
                }
            }
        }
        Task::none()
    }

    pub(crate) fn jobs_layer(&self) -> Option<El<'_>> {
        if !self.feat.jobs_open {
            return None;
        }
        let mut list: Column<'_, Msg> = column![].spacing(8);
        if self.feat.jobs.is_empty() {
            list = list.push(txt("Nothing scheduled yet.", 13.0, FAINT));
        }
        for j in &self.feat.jobs {
            let info = column![txt(short(&j.prompt, 70), 13.5, TEXT), txt(schedule::describe(j), 11.5, FAINT)]
                .spacing(3)
                .width(Length::Fill);
            let small = |key: &str, ic: &'static str, a: Act, c: Color| {
                self.icon_btn(&format!("{key}{}", j.id), ic, Some(Msg::Feat(a)), c)
            };
            list = list.push(
                container(
                    row![
                        info,
                        small("jr", "play", Act::JobRun(j.id.clone()), TEAL),
                        small("jp", if j.enabled { "pause" } else { "refresh" }, Act::JobToggle(j.id.clone()), MUTED),
                        small("jd", "trash", Act::JobDelete(j.id.clone()), RED)
                    ]
                    .spacing(4)
                    .align_y(Alignment::Center),
                )
                .padding(pad(9.0, 13.0))
                .style(theme::tinted(alpha(Color::WHITE, 0.025), alpha(Color::WHITE, 0.07), 12.0)),
            );
        }
        let entry = text_input("daily 08:00 summarise what changed in this project", &self.feat.job_text)
            .on_input(|s| Msg::Feat(Act::JobText(s)))
            .on_submit(Msg::Feat(Act::JobAdd))
            .padding(pad(10.0, 13.0))
            .size(14)
            .font(crate::ui::sans())
            .style(theme::input_style);
        let add = self.btn(
            "jadd",
            Some("plus"),
            "Add",
            Some(Msg::Feat(Act::JobAdd)),
            Look::primary().p(pad(8.0, 16.0)),
            ON_PRIMARY,
        );
        let head = row![
            icon("clock", 18.0, PRIMARY),
            bold("Night Shift", 17.0, TEXT),
            space().width(Length::Fill),
            self.icon_btn("jx", "x", Some(Msg::Feat(Act::Jobs(false))), MUTED)
        ]
        .spacing(10)
        .align_y(Alignment::Center);
        let note = txt("Runs while Nightperch is open or in the tray, loading the model and freeing it afterwards. Anything that needs your approval is refused. Times: daily, weekdays, every 2h, in 45m, at 17:30.", 12.0, FAINT);
        let body = column![
            head,
            note,
            row![entry, add].spacing(8).align_y(Alignment::Center),
            scrollable(list).style(theme::scroll_style).height(Length::Shrink)
        ]
        .spacing(14);
        let card = mouse_area(
            container(body)
                .width(Length::Fixed(620.0))
                .max_height(560)
                .padding(22)
                .style(theme::floating(hex(0x222226), 20.0)),
        )
        .on_press(Msg::Noop);
        let shade =
            mouse_area(container(space()).width(Length::Fill).height(Length::Fill).style(|_| container::Style {
                background: Some(Background::Color(alpha(Color::BLACK, 0.5))),
                border: Border::default(),
                ..Default::default()
            }))
            .on_press(Msg::Feat(Act::Jobs(false)));
        Some(stack![shade, container(card).center_x(Length::Fill).center_y(Length::Fill)].into())
    }
}
