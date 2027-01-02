//! The conversation on screen: loading it, adding to it and sending.
use super::*;

impl App {
    pub(crate) fn render(&mut self, m: &StoredMsg) {
        let (think, vis) = llm::split_think(&m.content);
        let shown = tools::strip_calls(&vis);
        let segs = self.rich.segments(&shown);
        let think = iced::widget::markdown::parse(think.trim()).collect();
        self.rendered.insert(m.id, Rendered { think, segs, plain: shown });
    }

    pub(super) fn read_todos(&self, cid: &str) -> Vec<crate::tools::Todo> {
        self.store.kv_get(&format!("todos:{cid}")).and_then(|j| serde_json::from_str(&j).ok()).unwrap_or_default()
    }

    /// Bring the chat's surfaces up to date with one reply; returns what was wrong in it.
    pub(super) fn apply_ui(&mut self, id: i64) -> Vec<String> {
        let Some(shown) = self.rendered.get(&id).map(|r| r.plain.clone()) else { return vec![] };
        self.rich.apply(id, &shown)
    }

    /// End whatever the model is doing in the open chat, keeping what it already wrote.
    pub(crate) fn abort_turn(&mut self) {
        // what was waiting to be said goes back in the box
        if !self.queued.is_empty() {
            let mut back = std::mem::take(&mut self.queued);
            let typed = self.composer.text();
            if !typed.trim().is_empty() {
                back.push(typed.trim_end().to_string());
            }
            self.composer = text_editor::Content::with_text(&back.join("\n"));
        }
        if let Some(h) = self.live.as_mut().and_then(|l| l.handle.take()) {
            h.abort();
        }
        if let Some((cid, raw, _)) = self.take_live_raw() {
            if !raw.trim().is_empty() && self.cur.as_deref() == Some(&cid) {
                self.push_msg("assistant", raw.trim());
                self.attach_stat();
            }
        }
        if let Some(h) = self.tool_handle.take() {
            h.abort();
        }
        self.in_flight.clear();
        if let Some(c) = self.cur.clone() {
            self.todos = self.read_todos(&c);
        }
        let stopped = |name: &str| {
            format!("<tool_result name=\"{name}\" status=\"error\">\nStopped by the user before it finished.\n</tool_result>")
        };
        if let Some(t) = self.busy_tool.take() {
            let name = t.split(' ').next().unwrap_or("tool").to_string();
            self.push_msg("tool", &stopped(&name));
        }
        if let Some(c) = self.pending.take() {
            self.push_msg("tool", &stopped(&c.name));
        }
        self.queue.clear();
        self.resume_after_start = false;
        self.compaction = None;
        self.prefill = None;
        self.think_choice = None;
        self.end_action();
    }

    pub(super) fn load_conv(&mut self, id: &str) {
        if self.cur.as_deref() != Some(id) {
            self.abort_turn();
        }
        let same = self.cur.as_deref() == Some(id);
        let kept = if same { self.report.take() } else { None };
        self.cur = Some(id.to_string());
        self.follow = true;
        self.jump = None;
        self.scrub = None;
        self.scrub_at = None;
        self.marks.clear();
        self.todos = self.read_todos(id);
        self.messages = self.store.messages(id);
        self.load_typed();
        self.rendered.clear();
        self.rich.ui.clear();
        self.rich.live.clear();
        self.rich.viewing = None;
        self.feat.flight = None;
        self.load_ui(id);
        self.load_cards();
        let ms = self.messages.clone();
        self.stats.clear();
        // only the newest page is parsed for the screen; older ones are parsed as they are scrolled to
        self.view_to = None;
        self.view_from = ms.len().saturating_sub(crate::chat::PAGE);
        for (i, m) in ms.iter().enumerate() {
            if m.role == "assistant" {
                if i >= self.view_from {
                    self.render(m);
                    self.apply_ui(m.id);
                } else {
                    // surfaces build on one another, so every reply is still applied
                    let shown = tools::strip_calls(&llm::split_think(&m.content).1);
                    self.rich.apply(m.id, &shown);
                }
                if let Some(st) =
                    self.store.kv_get(&format!("stat:{}", m.id)).and_then(|j| serde_json::from_str::<Stat>(&j).ok())
                {
                    self.stats.insert(m.id, st);
                }
            }
        }
        self.report = kept;
        self.live = None;
        self.queue.clear();
        self.pending = None;
        self.rounds = 0;
        self.ctx_mark = 0;
        self.feat.receipts.clear();
        self.load_rewinds();
        for id in ms[self.view_from..].iter().filter(|m| m.role == "assistant").map(|m| m.id) {
            self.audit(id);
        }
        self.load_sources();
    }

    pub(crate) fn load_conversation(&mut self, id: &str) {
        self.load_conv(id)
    }

    pub(super) fn attach_stat(&mut self) {
        // reasoning opened while it was being written stays open on the finished reply
        if self.think_choice == Some(true) {
            if let Some(m) = self.messages.last().filter(|m| m.role == "assistant") {
                self.expanded.insert(m.id);
            }
        }
        if let (Some(st), Some(m)) = (self.last_stat.take(), self.messages.last()) {
            if m.role == "assistant" {
                self.store.kv_set(&format!("stat:{}", m.id), &serde_json::to_string(&st).unwrap_or_default());
                self.stats.insert(m.id, st);
            }
        }
    }

    pub(crate) fn push_msg(&mut self, role: &str, content: &str) {
        if role == "tool"
            && !self.in_flight.is_empty()
            && ["write_file", "edit_file"].iter().any(|n| content.starts_with(&format!("<tool_result name=\"{n}\"")))
        {
            self.in_flight.remove(0);
        }
        let Some(c) = self.cur.clone() else { return };
        let m = self.store.add_message(&c, role, content);
        let id = m.id;
        if role == "assistant" {
            self.render(&m);
        }
        self.messages.push(m);
        if role == "assistant" {
            self.ui_errors = self.apply_ui(id);
            self.audit(id);
            self.load_sources();
        }
        self.flight_refresh();
        // while the newest text is being followed, what has run far off the top is let go
        if self.follow && self.view_to.is_none() && self.messages.len() - self.stretch().0 > crate::chat::KEEP {
            self.view_from = self.messages.len() - 2 * crate::chat::PAGE;
            self.render_stretch();
        }
    }

    // ---- sending / generation ------------------------------------------
    pub(super) fn ensure_conv(&mut self) -> String {
        if let Some(c) = &self.cur {
            return c.clone();
        }
        let c = self.store.new_conversation(Some(&self.ws));
        self.refresh();
        self.load_conv(&c.id);
        c.id
    }

    /// Send words the user did not type in the box (a button on a surface, a request to fix something),
    /// leaving whatever is in the box alone.
    pub(crate) fn send_text(&mut self, text: &str) -> Task<Msg> {
        if self.working() {
            self.toast("Wait for the reply to finish first.", true);
            return Task::none();
        }
        self.ensure_conv();
        self.follow = true;
        self.jump = None;
        self.scrub_at = None;
        self.tail();
        self.fixups = 0;
        self.fresh_request();
        self.plan_view = None;
        self.rich.viewing = None;
        self.feat.unattended = false;
        self.push_msg("user", text);
        self.settle_plan(text);
        self.skill_mode = false;
        self.skill_saved = false;
        self.rounds = 0;
        self.queue.clear();
        self.talk.opened = false;
        self.refresh();
        let t = self.start_generation();
        Task::batch([t, self.scroll_end()])
    }

    pub(crate) fn send(&mut self) -> Task<Msg> {
        let text = self.composer.text().trim().to_string();
        // said while it works: kept for its next step
        if self.working() && !text.is_empty() && !self.talk.on {
            self.queued.push(text);
            self.composer = text_editor::Content::new();
            return Task::none();
        }
        if (text.is_empty() && self.attachments.is_empty())
            || self.live.is_some()
            || self.busy_tool.is_some()
            || self.pending.is_some()
        {
            return Task::none();
        }
        if self.enh.waiting.is_some() {
            return Task::none();
        }
        if self.local_command(&text) {
            self.composer = text_editor::Content::new();
            return Task::batch([self.take_diagrams()]);
        }
        if let Some(wait) = self.enhance_first(&text) {
            return wait;
        }
        // sent as the button left it: the words behind it go with it
        match self.enh.draft.take() {
            Some((typed, better)) if better == text => self.deliver(text, Some(typed)),
            _ => self.deliver(text, None),
        }
    }

    /// Put `text` in the chat and have it answered. `typed` is what the user wrote, when `text` is
    /// the prompt model's wording of it.
    pub(super) fn deliver(&mut self, text: String, typed: Option<String>) -> Task<Msg> {
        let asked = typed.clone().unwrap_or_else(|| text.clone());
        self.feat.unattended = false;
        let note = match self.slash_note(&text) {
            Ok(n) => n,
            Err(why) => {
                self.toast(why, true);
                return Task::none();
            }
        };
        let cid = self.ensure_conv();
        self.composer = text_editor::Content::new();
        self.follow = true;
        self.jump = None;
        self.scrub_at = None;
        self.tail();
        self.fixups = 0;
        self.fresh_request();
        self.no_native = false;
        // a finished list belongs to the previous request
        if !self.todos.is_empty() && crate::coder::open_steps(&self.todos).is_empty() {
            self.todos.clear();
            self.store.kv_set(&format!("todos:{cid}"), "[]");
        }
        let mut files = std::mem::take(&mut self.attachments);
        // a model without eyes still gets the words in a picture
        if !self.sees_images() {
            for f in files.iter_mut().filter(|f| f.is_image()) {
                if let Some(t) = crate::desk::capture::read_text(std::path::Path::new(&f.path)) {
                    f.add_note(&format!("Text read from it:\n```\n{}\n```", t.chars().take(8000).collect::<String>()));
                }
            }
        }
        self.push_msg("user", &format!("{text}{}{}", crate::attach::encode(&files), note.unwrap_or_default()));
        if let (Some(typed), Some(id)) = (typed, self.messages.last().map(|m| m.id)) {
            self.store.kv_set(&format!("typed:{id}"), &typed);
            self.enh.typed.insert(id, typed);
        }
        self.settle_plan(&asked);
        if self.cur_conv().map(|c| c.title == "New Thread" || c.title == "New conversation").unwrap_or(false) {
            let t: String =
                if asked.is_empty() { files.first().map(|f| f.name.clone()).unwrap_or_default() } else { asked.clone() }
                    .chars()
                    .take(44)
                    .collect();
            self.store.rename_conversation(&cid, t.trim());
        }
        for f in memory::extract_facts(&asked) {
            self.store.add_fact("global", "", &f);
        }
        self.skill_mode = skills::wants_skill(&asked);
        self.skill_saved = false;
        self.rounds = 0;
        self.queue.clear();
        self.talk.opened = false;
        self.refresh();
        let t = self.start_generation();
        Task::batch([t, self.scroll_end()])
    }
}
