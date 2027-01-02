//! One reply from start to end: the request, the stream and the tools it calls.
use super::*;

impl App {
    pub(super) fn start_generation(&mut self) -> Task<Msg> {
        if let Some((eid, model)) = self.settings.active_remote.clone() {
            if eid == crate::engine::ENGINE_ID {
                let Some(h) = self.eng.clone() else {
                    if !self.eng_installed {
                        self.toast("Nightperch Engine isn't installed with this build.", true);
                        return Task::none();
                    }
                    // carried on from EngStarted
                    self.resume_after_start = true;
                    self.eng_loading = Some(model);
                    return self.start_engine();
                };
                if self.eng_loaded.as_deref() != Some(model.as_str()) {
                    self.resume_after_start = true;
                    self.eng_loading = Some(model.clone());
                    let m = model.clone();
                    return {
                        let ctx = self.eng_ctx(&m);
                        Task::perform(
                            async move {
                                crate::engine::load(&h, &m, ctx).await?;
                                Ok(crate::engine::served_context(&h, &m).await)
                            },
                            move |r| Msg::EngLoaded(model.clone(), r),
                        )
                    };
                }
            }
        }
        if self.engine().is_some() {
            return self.generate();
        }
        if matches!(self.server, Server::Starting(_)) {
            self.resume_after_start = true;
            return Task::none();
        }
        match self.settings.active_model.clone().map(PathBuf::from).filter(|p| p.exists()) {
            Some(p) => {
                self.resume_after_start = true;
                self.start_server(p)
            }
            None => {
                self.toast("Pick a model first — open Models to download one.", true);
                self.go(Screen::Models);
                Task::none()
            }
        }
    }

    pub(super) fn generate(&mut self) -> Task<Msg> {
        let Some(conv) = self.cur_conv().cloned() else { return Task::none() };
        if self.engine().is_none() {
            return Task::none();
        }
        let ws = self.cur_ws().cloned();
        let perms = self.perms();
        let folder = ws.as_ref().is_some_and(|w| w.has_folder());
        let mut defs = tools::catalog(&perms, folder);
        if self.talk.on {
            defs.retain(|d| d.name != "todo_write");
        }
        let sk = tools::visible_skills(&self.store, ws.as_ref().map(|w| w.id.as_str()));
        let mut sys =
            format!("{}\n\nToday is {}.", self.settings.system_prompt, chrono::Local::now().format("%A, %d %B %Y"));
        // the project's own instructions, and its shape as the chat began
        let mut project = String::new();
        if let Some(w) = ws.as_ref().filter(|w| w.has_folder() && (perms.read || perms.write)) {
            let root = std::path::Path::new(&w.root);
            let roomy = self.ctx_window() >= ROOMY_CTX;
            let rules = crate::coder::rules(root, if roomy { 12_000 } else { 3_000 });
            if !rules.is_empty() {
                project.push_str(&format!("\n\n## The project's own instructions\nFollow these.\n{rules}"));
            }
            if perms.read {
                let brief =
                    self.briefs.entry(conv.id.clone()).or_insert_with(|| crate::coder::brief(root, roomy)).clone();
                project.push_str(&format!("\n\n{brief}"));
            }
        }
        if let Some(w) = &ws {
            if w.has_folder() {
                sys.push_str(&format!(
                    "\nYou are working inside the workspace “{}” at {}. File and shell tools are confined to it.",
                    w.name, w.root
                ));
            }
            if let Some(i) = self.git.info.as_ref().filter(|_| w.has_folder() && w.root == self.git.root) {
                sys.push_str(&format!("\nIt is a git repository on branch {}. Use the git tools for history and version control; commit or push only when the user asks.", i.branch));
            } else {
                sys.push_str(&format!(
                    "\nYou are in the workspace “{}”. It has no folder linked, so there are no file or shell tools.",
                    w.name
                ));
            }
            if !w.settings.prompt.trim().is_empty() {
                sys.push_str(&format!("\n## Instructions for this workspace\n{}", w.settings.prompt.trim()));
            }
        }
        sys.push_str("\n\n");
        sys.push_str(&tools::prompt(&defs, &sk));
        let coding = folder && (perms.read || perms.write || perms.shell);
        if coding {
            sys.push('\n');
            sys.push_str(&crate::coder::prompt(
                &perms,
                self.ctx_window() >= ROOMY_CTX,
                self.settings.plan_first && !self.talk.on,
            ));
            sys.push_str(&project);
        } else if !self.talk.on {
            sys.push_str("\n## Task list\nFor any job with three or more steps, call todo_write with the steps before starting, then todo_update the moment each one starts and finishes. Keeping this list true to what you are doing comes first: the user follows your work through it.\n");
        }
        // offered the tools alone, a model rarely thinks to use them
        sys.push_str("\n## Memory\nWhen the user tells you something that will still matter later (who they are, a preference, a decision, how this project is built or run), call remember with it as one short fact, without being asked. Do not save passing details or anything secret. When they refer to something you cannot see here, call recall before answering.\n");
        if perms.web {
            sys.push('\n');
            sys.push_str(crate::guard::RESEARCH);
            sys.push('\n');
        }
        if self.settings.full_code {
            sys.push('\n');
            sys.push_str(crate::guard::DIRECTIVE);
        }
        if perms.computer {
            sys.push_str("\n\n");
            sys.push_str(crate::guard::COMPUTER);
            if !self.sees_images() {
                sys.push_str("\n- You cannot see pictures: work from the control names that look gives you.");
            }
        }
        if !self.talk.on {
            // small context windows get the short form: the full one costs several hundred tokens
            // a small window only spends the room on this when the request calls for controls
            let asked = self.messages.iter().rev().find(|m| m.role == "user");
            if self.ctx_window() >= ROOMY_CTX {
                sys.push_str("\n\n");
                sys.push_str(crate::a2ui::PROMPT);
            } else if asked.is_some_and(|m| crate::a2ui::wants_ui(crate::slash::visible(&m.content))) {
                sys.push_str("\n\n");
                sys.push_str(crate::a2ui::SHORT_PROMPT);
            }
            sys.push_str("\n\n## Diagrams\nTo draw a diagram (flowchart, sequence, class, state, ER, gantt, pie, mindmap, timeline and every other Mermaid kind), write a ```mermaid fenced block; it is shown as a picture. Put labels containing brackets or punctuation in double quotes.");
            if folder {
                sys.push_str(" In project work draw one only when the user asks for a diagram: plans, task lists and reports are written as text.");
            }
        }
        if self.talk.on {
            sys.push_str("\n\n");
            sys.push_str(crate::guard::SPOKEN);
            if !self.settings.assistant_name.is_empty() {
                sys.push_str(&format!("\n- The user has named you {}; answer to it.", self.settings.assistant_name));
            }
            if perms.computer {
                sys.push_str(
                    "\n- When asked to do something on the PC, call the tool right away; never just say you will try.",
                );
            }
        }
        let last_user =
            self.messages.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone()).unwrap_or_default();
        // a skill called by name is already in the message; matching again would only repeat it
        let auto = if last_user.contains("<nightperch-command>") || last_user.contains(crate::slash::OLD_MARK) {
            ""
        } else {
            crate::slash::visible(&last_user)
        };
        for k in skills::relevant(&sk, auto) {
            sys.push_str(&format!("\n\n## Skill that applies to this request: {}\n{}\n(Follow it. It was saved earlier so you don't have to rediscover it.)", k.name, k.instructions));
            if self.rounds == 0 {
                self.store.bump_skill(&k.name);
            }
        }
        if self.skill_mode && !self.skill_saved {
            sys.push_str(&skills::creation_directive(&skills::trail(&self.messages)));
        }
        let cfg = self.active_cfg();
        let (store, convs, wsc, convc, ctx, maxt) = (
            self.store.clone(),
            self.convs.clone(),
            ws.clone(),
            conv.clone(),
            self.ctx_window(),
            (cfg.max_tokens as usize).min(self.ctx_window() / 2),
        );
        let cid = conv.id.clone();
        let plan_note = self.plan_note();
        let remind = (!self.talk.on && crate::a2ui::wants_ui(crate::slash::visible(&last_user)))
            .then(|| crate::slash::visible(&last_user).to_string());
        self.ctx_mark = self.messages.last().map(|m| m.id).unwrap_or(0);
        self.think_follow = true;
        self.think_y = 0.0;
        self.new_reply();
        self.live = Some(Live {
            conv_id: conv.id,
            text: String::new(),
            think: String::new(),
            think_md: vec![],
            handle: None,
            segs: vec![],
            calls: vec![],
            before: HashMap::new(),
            dirty: false,
            first: None,
            last: Instant::now(),
            ntok: 0,
            think_t0: None,
            think_end: None,
        });
        // memory assembly (DB + embeddings) runs off the UI thread so sending never hitches the window
        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || {
                    let docs = with_documents(&store, &convc.id, wsc.as_ref(), ctx.saturating_sub(maxt));
                    let used = docs.as_ref().map(|d| memory::tok(&d.1)).unwrap_or(0);
                    let (mut msgs, rep) =
                        memory::build(&store, &convc, wsc.as_ref(), &sys, ctx.saturating_sub(used), maxt, &convs);
                    if let Some((question, block)) = docs {
                        // beside the question it answers, wherever the tool loop has got to
                        if let Some(m) =
                            msgs.iter_mut().rev().find(|m| m.role == "user" && m.content.contains(&question))
                        {
                            m.content.push_str(&block);
                        }
                    }
                    if let Some((asked, note)) = plan_note {
                        if let Some(m) = msgs.iter_mut().rev().find(|m| m.role == "user" && m.content.contains(&asked)) {
                            m.content.push_str(note);
                        }
                    }
                    if let Some(asked) = remind {
                        if let Some(m) = msgs.iter_mut().rev().find(|m| m.role == "user" && m.content.contains(&asked)) {
                            m.content.push_str(crate::a2ui::REMINDER);
                        }
                    }
                    (msgs, rep)
                })
                .await
                .map_err(|e| e.to_string())
            },
            move |r| match r {
                Ok((m, rep)) => Msg::Built(cid.clone(), m, rep),
                Err(e) => Msg::Llm(LlmEvent::Error(e)),
            },
        )
    }

    pub(super) fn take_live_raw(&mut self) -> Option<(String, String, String)> {
        let live = self.live.take()?;
        let secs = live.first.map(|f| (live.last - f).as_secs_f32()).unwrap_or(0.0).max(0.05);
        let think_secs = match (live.think_t0, live.think_end) {
            (Some(a), Some(b)) => (b - a).as_secs_f32(),
            (Some(a), None) => (live.last - a).as_secs_f32(),
            _ => 0.0,
        };
        let (prompt, cached) = self.cache_last.unwrap_or((0, 0));
        self.last_stat = Some(Stat {
            tok_s: if live.ntok > 1 { live.ntok as f32 / secs } else { 0.0 },
            tokens: live.ntok,
            think_secs,
            prompt,
            cached,
        });
        if live.think_t0.is_some() {
            if let Some(m) = self.settings.active_model.clone() {
                if !self.settings.think_seen.contains(&m) {
                    self.settings.think_seen.push(m);
                    self.save_settings();
                }
            }
        }
        let mut raw = String::new();
        if !live.think.trim().is_empty() {
            raw.push_str(&format!("<think>{}</think>\n", live.think.trim()));
        }
        raw.push_str(&live.text);
        Some((live.conv_id, raw, live.text))
    }

    pub(super) fn on_done(&mut self) -> Task<Msg> {
        self.speak(true);
        let Some((cid, raw, text)) = self.take_live_raw() else { return Task::none() };
        if raw.trim().is_empty() {
            self.rec_reply(false, Some("The model returned an empty reply.".into()));
            if let Some(again) = (self.cur.as_deref() == Some(&cid)).then(|| self.carry_on("")).flatten() {
                return again;
            }
            self.toast("The model returned an empty reply.", true);
            return self.finish_turn();
        }
        if self.cur.as_deref() == Some(&cid) {
            self.push_msg("assistant", raw.trim());
            self.rec_reply(true, None);
            self.attach_stat();
        }
        let (_, vis) = llm::split_think(&text);
        let calls = tools::parse_calls(&vis);
        if calls.is_empty() {
            let wrong = std::mem::take(&mut self.ui_errors);
            if !wrong.is_empty() && self.fixups < 1 && self.cur.as_deref() == Some(&cid) {
                self.fixups += 1;
                self.push_msg("tool", &format!("<tool_result name=\"interface_check\" status=\"error\">\nThe a2ui block could not be shown properly:\n- {}\nSend a corrected a2ui block with the same surfaceId.\n</tool_result>", wrong.join("\n- ")));
                return Task::batch([self.generate(), self.scroll_end()]);
            }
            if self.settings.full_code && self.fixups < 2 && self.cur.as_deref() == Some(&cid) {
                if let Some(ask) = crate::guard::check_reply(&vis) {
                    self.fixups += 1;
                    self.push_msg(
                        "tool",
                        &format!("<tool_result name=\"completeness_check\" status=\"error\">\n{ask}\n</tool_result>"),
                    );
                    return Task::batch([self.generate(), self.scroll_end()]);
                }
            }
            // local models often stop partway and announce the rest instead of doing it
            if self.cur.as_deref() == Some(&cid) {
                if self.adopt_written_plan(&vis) {
                    return Task::batch([self.finish_turn(), self.scroll_end()]);
                }
                if let Some(again) = self.carry_on(&vis) {
                    return again;
                }
            }
            return self.finish_turn();
        }
        self.cut = false;
        let extra = calls.len().saturating_sub(MAX_CALLS);
        self.queue = calls.into_iter().take(MAX_CALLS).collect();
        if extra > 0 {
            self.queue
                .push(Err(format!("only the first {MAX_CALLS} tool calls were run; send the other {extra} again")));
        }
        self.next_tool()
    }

    /// Put in what was typed while the model worked. True if there was anything.
    fn take_queued(&mut self) -> bool {
        if self.queued.is_empty() {
            return false;
        }
        let said = std::mem::take(&mut self.queued).join("\n");
        self.push_msg("user", &said);
        self.settle_plan(&said);
        self.nudges = 0;
        true
    }

    pub(super) fn next_tool(&mut self) -> Task<Msg> {
        if !self.talk.steer.is_empty() {
            let said = std::mem::take(&mut self.talk.steer).join(" ");
            self.queue.clear();
            self.talk.opened = false;
            self.push_msg("user", &said);
            return Task::batch([self.start_generation(), self.scroll_end()]);
        }
        while !self.queue.is_empty() {
            match self.queue.remove(0) {
                Err(e) => self.push_msg("tool", &format!("<tool_result status=\"error\">\n{e}\n</tool_result>")),
                Ok(mut call) => {
                    let perms = self.perms();
                    if perms.computer {
                        tools::canonical(&mut call);
                    }
                    let defs = tools::catalog(&perms, self.has_folder());
                    let Some(def) = defs.iter().find(|d| d.name == call.name) else {
                        let avail = defs.iter().map(|d| d.name.clone()).collect::<Vec<_>>().join(", ");
                        self.push_msg("tool", &format!("<tool_result name=\"{}\" status=\"error\">\nTool not available in this conversation (it may be disabled by the workspace permissions). Available: {avail}\n</tool_result>", call.name));
                        continue;
                    };
                    if let Some(why) =
                        self.settings.full_code.then(|| crate::guard::check_write(&call.name, &call.args)).flatten()
                    {
                        self.push_msg(
                            "tool",
                            &format!("<tool_result name=\"{}\" status=\"error\">\n{why}\n</tool_result>", call.name),
                        );
                        continue;
                    }
                    if crate::coder::changes_things(&call.name) && self.plan_gate() {
                        self.push_msg(
                            "tool",
                            &format!("<tool_result name=\"{}\" status=\"error\">\n{}\n</tool_result>", call.name, crate::coder::PLAN_FIRST),
                        );
                        continue;
                    }
                    if let Some(why) = self.going_round(&call) {
                        let stuck = self.last_call.1 >= 6;
                        self.push_msg(
                            "tool",
                            &format!("<tool_result name=\"{}\" status=\"error\">\n{why}\n</tool_result>", call.name),
                        );
                        if stuck {
                            self.queue.clear();
                            self.toast("Stopped: the model kept repeating the same step.", true);
                            return self.finish_turn();
                        }
                        continue;
                    }
                    let cls = class_key(def.class);
                    let chat = self.cur.clone().unwrap_or_default();
                    let allowed = |c: &'static str| self.session_allow.contains(&(chat.clone(), c));
                    // the local network is asked about like a change: a page could be told to poke a router
                    let local_fetch = def.name == "web_fetch"
                        && perms.approval == Approval::Ask
                        && call.args["url"].as_str().is_some_and(tools::is_local_url);
                    // An address the model made up can carry what it has read to whoever answers it.
                    // One that could is asked about whatever the setting is.
                    // Reading a public page is part of searching and is never asked about for being new.
                    // A search engine's results page is searched for here and never visited.
                    let browser = matches!(def.class, tools::Class::Browser);
                    let new_address = matches!(def.class, tools::Class::Web | tools::Class::Browser)
                        && call.args["url"].as_str().is_some_and(|url| {
                            !(def.name == "web_fetch" && tools::searched_for(url).is_some())
                                && !self.was_given(url)
                                && ((browser && perms.approval == Approval::Ask) || tools::url_carries_data(url))
                        });
                    // sending, paying and deleting wait for a yes whatever the setting is
                    let hands_free = self.talk.on
                        && !self.settings.live_ask
                        && matches!(def.class, tools::Class::Computer | tools::Class::Browser);
                    if ((tools::needs_approval(def, &perms) || local_fetch || new_address)
                        && !hands_free
                        && !allowed(cls))
                        || (def.name == "diagram"
                            && !call.args["save_as"].is_null()
                            && perms.approval == Approval::Ask
                            && !allowed("write"))
                        || crate::pc::risk(&call.name, &call.args).is_some()
                    {
                        if self.feat.unattended {
                            self.push_msg("tool", &format!("<tool_result name=\"{}\" status=\"denied\">\nThis is a scheduled run with nobody to approve it, so it was not done. Carry on without it and say what still needs doing.\n</tool_result>", call.name));
                            self.rec_refused("nobody there to approve it");
                            continue;
                        }
                        self.pending = Some(call);
                        self.anims.snap("approve", 0.0, 1.0);
                        return self.scroll_end();
                    }
                    self.rec.approval = if allowed(cls) {
                        "allowed earlier in this chat"
                    } else if hands_free {
                        "hands-free"
                    } else {
                        "ran without asking"
                    }
                    .into();
                    return self.run_tool(call);
                }
            }
        }
        self.take_queued();
        self.rounds += 1;
        if self.rounds > MAX_ROUNDS {
            self.toast(format!("Stopped after {MAX_ROUNDS} tool rounds. Say “continue” to carry on."), true);
            return self.finish_turn();
        }
        // loads the model again first if making something unloaded it
        Task::batch([self.start_generation(), self.scroll_end()])
    }

    /// Whether this address came from the user, or from a search or a page, rather than the model.
    fn was_given(&self, url: &str) -> bool {
        self.messages.iter().any(|m| match m.role.as_str() {
            "user" => tools::url_appears_in(url, &m.content),
            "tool" if m.content.starts_with("<tool_result name=\"web_fetch\" status=\"ok\"") => {
                tools::url_appears_in(url, &m.content)
            }
            // only the address lines: a search can repeat back what it was asked
            "tool" if m.content.starts_with("<tool_result name=\"web_search\" status=\"ok\"") => {
                m.content.lines().filter(|l| l.starts_with("   http")).any(|l| tools::url_appears_in(url, l))
            }
            _ => false,
        })
    }

    /// If the model sent an old prompt for a new request: what the user asked for this time,
    /// and whether the model has already been told once.
    fn recycled_prompt(&self, call: &ToolCall) -> Option<(String, bool)> {
        let prompt = call.args["prompt"].as_str()?;
        let at = self.messages.iter().rposition(|m| m.role == "user")?;
        let earlier: Vec<String> = self.messages[..at]
            .iter()
            .filter(|m| m.role == "assistant")
            .flat_map(|m| crate::calls::parse_calls(&crate::calls::clean(&m.content)))
            .filter_map(Result::ok)
            .filter(|c| crate::studio::is_tool(&c.name))
            .filter_map(|c| c.args["prompt"].as_str().map(str::to_string))
            .collect();
        let asked = self.messages[at].content.trim();
        crate::studio::copied_prompt(prompt, &earlier, asked).then(|| {
            let told = self.messages[at..].iter().any(|m| m.role == "tool" && m.content.contains(crate::studio::COPIED));
            (asked.to_string(), told)
        })
    }

    pub(super) fn run_tool(&mut self, mut call: ToolCall) -> Task<Msg> {
        self.rec.started = Some(Instant::now());
        self.busy_tool = Some(tools::describe(&call));
        self.running = Some(call.clone());
        let perms = self.perms();
        if let Some(d) = tools::catalog(&perms, self.has_folder()).iter().find(|d| d.name == call.name) {
            self.note_action(d.class);
        }
        // get out of the way so the work can be watched; the bird moves to the desktop
        let aside = self.step_back();
        let cx = tools::Ctx {
            root: self.cur_ws().filter(|w| w.has_folder()).map(|w| PathBuf::from(&w.root)),
            ws_id: self.cur_ws().map(|w| w.id.clone()),
            conv_id: self.cur.clone().unwrap_or_default(),
            store: self.store.clone(),
            turn: self.turn_id(),
        };
        let name = call.name.clone();
        if crate::studio::is_tool(&name) {
            match self.recycled_prompt(&call) {
                // one chance to write it properly
                Some((asked, false)) => {
                    let why = format!(
                        "{} The user now asks: \"{asked}\". Call {name} again with a new prompt that describes that.",
                        crate::studio::COPIED
                    );
                    return Task::batch([aside, Task::done(Msg::ToolDone(name, Err(why)))]);
                }
                // and after that their own words, which at least are what they asked for
                Some((asked, true)) => call.args["prompt"] = serde_json::Value::String(asked),
                None => {}
            }
        }
        let engine = if crate::studio::is_tool(&name) { self.make_room() } else { None };
        if crate::studio::is_tool(&name) {
            self.shelf.making = Some(crate::shelf::Making::new(&name, &call.args));
        }
        tools::set_read_budget(self.ctx_window());
        crate::pc::set_vision(self.sees_images());
        let helper = (name == "explore").then(|| self.engine()).flatten();
        let work = async move {
            if let Some(h) = engine {
                crate::engine::unload(&h).await;
            }
            match helper {
                Some(model) => {
                    let task = tools::arg(&call.args, &["task", "question", "query", "prompt"])
                        .and_then(serde_json::Value::as_str)
                        .filter(|t| !t.trim().is_empty())
                        .ok_or("'task' is required: the question to answer")?
                        .to_string();
                    crate::coder::explore(model, task, cx, perms).await
                }
                None => tools::execute(&call, &cx, &perms).await,
            }
        };
        let (t, h) = Task::perform(work, move |r| Msg::ToolDone(name.clone(), r))
        .abortable();
        self.tool_handle = Some(h);
        Task::batch([aside, t])
    }

    /// A chat model and a picture or video model rarely fit on one card together: let go of ours.
    /// The next reply loads it again. Returns the engine that still has to unload, if that is where
    /// the model is. A model served from somewhere else is left alone.
    pub(crate) fn make_room(&mut self) -> Option<crate::engine::Handle> {
        match &self.settings.active_remote {
            Some((e, _)) if e == crate::engine::ENGINE_ID => {
                self.eng_loaded = None;
                self.server = Server::Off;
                self.loaded_ctx = 0;
                self.eng.clone()
            }
            Some(_) => None,
            None => {
                crate::runtime::stop();
                self.server = Server::Off;
                self.loaded_ctx = 0;
                None
            }
        }
    }

    pub(super) fn finish_turn(&mut self) -> Task<Msg> {
        self.think_choice = None;
        self.in_flight.clear();
        self.job_done();
        self.live = None;
        if !self.queued.is_empty() {
            let said = std::mem::take(&mut self.queued).join("\n");
            self.end_action();
            return self.send_text(&said);
        }
        // something said during the last action that has not been answered yet
        if !self.talk.steer.is_empty() {
            self.end_action();
            let said = std::mem::take(&mut self.talk.steer).join(" ");
            return self.send_spoken(said);
        }
        self.end_action();
        let mut ts = vec![self.scroll_end()];
        self.refresh();
        let Some(engine) = self.engine() else { return Task::batch(ts) };
        let cid = self.cur.clone().unwrap_or_default();
        if self.skill_mode && !self.skill_saved {
            self.skill_mode = false;
            let trail = skills::trail(&self.messages);
            let engine2 = engine.clone();
            ts.push(Task::perform(
                async move {
                    let r = llm::complete_engine(
                        engine2,
                        vec![
                            llm::ChatMsg { role: "system".into(), content: "You output only valid JSON.".into() },
                            llm::ChatMsg { role: "user".into(), content: skills::extraction_prompt(&trail) },
                        ],
                        1200,
                    )
                    .await?;
                    skills::parse_json_skill(&r)
                        .map(|(n, d, i)| format!("{n}\u{1}{d}\u{1}{i}"))
                        .ok_or_else(|| "could not distil a skill".to_string())
                },
                Msg::SkillFallback,
            ));
        }
        if let Some(c) = self.compaction.take() {
            let upto = c.upto;
            ts.push(Task::perform(async move {
                let prev = if c.prev_summary.is_empty() { "(none)".to_string() } else { c.prev_summary.clone() };
                let prompt = format!("You maintain the running memory of a long conversation between a user and an AI assistant that works with tools. Merge the new messages into the current summary. Never drop a user instruction, constraint or preference. Keep exact names, file paths, commands, numbers, versions, error messages and decisions (with the reason). Remove anything already resolved or superseded. Write dense bullet points, under 450 words, in exactly these sections:\n## Goal\n## Constraints & preferences\n## Decisions\n## Facts & state (files, values, commands)\n## Done\n## Open / next\n\nCurrent summary:\n{prev}\n\nNew messages to fold in:\n{}", c.chunk);
                match llm::complete_engine(engine, vec![llm::ChatMsg { role: "user".into(), content: prompt }], 900).await {
                    Ok(s) if s.trim().len() > 40 => s,
                    _ => memory::extractive_summary(&c.prev_summary, &c.chunk),
                }
            }, move |s| Msg::Compacted(cid.clone(), upto, s)));
        }
        Task::batch(ts)
    }
}
