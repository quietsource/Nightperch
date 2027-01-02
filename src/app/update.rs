//! Every message the app receives. Larger areas are handled in the `*_msg` handlers.
use super::*;

impl App {
    // ---- update ---------------------------------------------------------
    pub fn update(&mut self, msg: Msg) -> Task<Msg> {
        let task = self.handle(msg);
        // a paired phone that leaves the model to us gets the one chosen here
        if self.api_server.is_some() {
            crate::apiserver::set_choice(self.selected_eng().or(self.eng_loaded.as_deref()).unwrap_or_default());
        }
        // whatever happened, decode the results that are now in the chat
        let paths: Vec<std::path::PathBuf> = if matches!(self.screen, Screen::Chat | Screen::Board) {
            let (from, to) = self.stretch();
            self.messages[from..to].iter().filter(|m| m.role == "tool").filter_map(|m| crate::studio::made(&m.content)).collect()
        } else {
            vec![]
        };
        Task::batch([task, self.shelf.want(&paths)])
    }

    /// A message for the studios, and what it changes around them.
    fn studio_msg(&mut self, msg: crate::og::app::Msg) -> Task<Msg> {
        use crate::og::app::{Msg as Og, Screen as Page};
        if let Og::GalleryDelete(id) = &msg {
            self.shelf.forget(id);
        }
        // the queue and download panels open over a studio page
        let summoned = matches!(msg, Og::ToggleQueuePanel(_) | Og::ToggleDlPanel);
        let (page, busy, made) = (self.studio.screen, self.studio.busy(), self.studio.gallery_len());
        let mut tasks = vec![self.studio.update(msg).map(Msg::Og)];
        if summoned && !matches!(self.screen, Screen::Studio | Screen::Gallery) {
            self.go(Screen::Studio);
        }
        // the studio moved by itself: to Models to add one, or from the gallery into a studio
        if self.studio.screen != page && matches!(self.screen, Screen::Studio | Screen::Gallery) {
            let to = if self.studio.screen == Page::Gallery { Screen::Gallery } else { Screen::Studio };
            if to != self.screen {
                self.go(to);
            }
        }
        // a model for pictures and a chat model rarely fit on the card together
        if !busy && self.studio.busy() && self.live.is_none() {
            if let Some(h) = self.make_room() {
                tasks.push(Task::perform(async move { crate::engine::unload(&h).await }, |_| Msg::Noop));
            }
        }
        if self.studio.gallery_len() != made {
            self.shelf.reload();
        }
        Task::batch(tasks)
    }

    fn handle(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            msg @ (Msg::Win { .. }
            | Msg::CloseWindow { .. }
            | Msg::Escape { .. }
            | Msg::WinDrag
            | Msg::WinMin
            | Msg::WinMax
            | Msg::WinResize { .. }
            | Msg::CloseRequested
            | Msg::Quit
            | Msg::Tray { .. }
            | Msg::ToggleTrayClose
            | Msg::SetAutostart(_)
            | Msg::SetHotkey { .. }) => return self.window_msg(msg),
            msg @ (Msg::LlamaFound { .. }
            | Msg::RtQuiet { .. }
            | Msg::RtInstall
            | Msg::Rt { .. }
            | Msg::ServerStarted { .. }
            | Msg::SelectModel { .. }
            | Msg::SelectEng { .. }
            | Msg::DeleteEngModel { .. }
            | Msg::Unload
            | Msg::CtxKnown { .. }
            | Msg::SetEnginePref { .. }
            | Msg::EngAll { .. }
            | Msg::EngTab { .. }
            | Msg::EngStart
            | Msg::EngIdle
            | Msg::EngStarted { .. }
            | Msg::EngCatalog { .. }
            | Msg::EngPoll
            | Msg::EngPolled { .. }
            | Msg::EngDownload { .. }
            | Msg::EngFiles { .. }
            | Msg::EngTakeover { .. }
            | Msg::EngHandoff { .. }
            | Msg::EngDlCancel { .. }
            | Msg::EngDlPause { .. }
            | Msg::EngDlPauseFailed { .. }
            | Msg::EngDlResume { .. }
            | Msg::EngDlResumed { .. }
            | Msg::EngDlDiscard { .. }
            | Msg::EngDlAck { .. }
            | Msg::EngNoop { .. }
            | Msg::EngUse { .. }
            | Msg::EngLoaded { .. }
            | Msg::RtCancel
            | Msg::RtRetry
            | Msg::ReloadModel
            | Msg::Hardware { .. }
            | Msg::SetBackend { .. }) => return self.models_msg(msg),
            msg @ (Msg::HfQuery { .. }
            | Msg::HfSearch
            | Msg::HfResults { .. }
            | Msg::HfOpen { .. }
            | Msg::HfClose
            | Msg::HfDetail { .. }
            | Msg::HfQuant { .. }
            | Msg::HfDownload
            | Msg::Projectors { .. }
            | Msg::Dl { .. }
            | Msg::DlCancel { .. }
            | Msg::ToggleDlPanel
            | Msg::DlPause { .. }
            | Msg::DlResume { .. }
            | Msg::ClearDlHistory
            | Msg::DeleteModel { .. }) => return self.downloads_msg(msg),
            msg @ (Msg::ConnAdd { .. }
            | Msg::ConnTab { .. }
            | Msg::OpenEndpoints
            | Msg::EpKind { .. }
            | Msg::EpName { .. }
            | Msg::EpBase { .. }
            | Msg::EpKey { .. }
            | Msg::EpModelsTxt { .. }
            | Msg::EpCtx { .. }
            | Msg::EpPreset { .. }
            | Msg::EpAdd
            | Msg::EpRefresh { .. }
            | Msg::EpModels { .. }
            | Msg::EpDelete { .. }
            | Msg::UseRemote { .. }
            | Msg::McpName { .. }
            | Msg::McpCmd { .. }
            | Msg::McpArgs { .. }
            | Msg::McpEnv { .. }
            | Msg::McpUrl { .. }
            | Msg::McpTransport { .. }
            | Msg::McpPreset { .. }
            | Msg::McpAdd
            | Msg::McpToggle { .. }
            | Msg::McpDelete { .. }
            | Msg::McpDone { .. }) => return self.connect_msg(msg),
            msg @ (Msg::MemPage { .. }
            | Msg::MemQuery { .. }
            | Msg::MemSearch
            | Msg::FactInput { .. }
            | Msg::AddFact
            | Msg::DelFact { .. }
            | Msg::Compacted { .. }
            | Msg::SkName { .. }
            | Msg::SkDesc { .. }
            | Msg::SkIns { .. }
            | Msg::SkScope
            | Msg::SkNew
            | Msg::SkSave
            | Msg::SkEdit { .. }
            | Msg::SkDelete { .. }
            | Msg::SkToggle { .. }
            | Msg::SkImport
            | Msg::SkImported { .. }
            | Msg::SkillFallback { .. }) => return self.library_msg(msg),
            msg @ (Msg::Voice { .. }
            | Msg::Overlay { .. }
            | Msg::VoiceToggle
            | Msg::VoiceMute
            | Msg::VoiceOutput
            | Msg::VoiceSample { .. }
            | Msg::LivePick { .. }
            | Msg::LiveControl
            | Msg::LiveAsk
            | Msg::SetMic { .. }
            | Msg::SetSpeaker { .. }
            | Msg::SetupDone
            | Msg::NamePick { .. }
            | Msg::NameType { .. }
            | Msg::NameSave
            | Msg::NameSkip
            | Msg::ToggleWake
            | Msg::VoiceInstall
            | Msg::VoicePick { .. }
            | Msg::VoiceSpeed { .. }) => return self.voice_msg(msg),
            Msg::SkipSplash => {
                if let Some((start, t)) = self.splash.as_mut() {
                    let to = crate::art::SPLASH - crate::art::SPLASH_OUT;
                    if *t < to {
                        if let Some(s) = start.and_then(|s| s.checked_sub(Duration::from_secs_f32(to - *t))) {
                            *start = Some(s);
                        }
                    }
                }
            }
            msg @ (Msg::ApiToggle | Msg::ApiNetwork | Msg::ApiPortTyped(_) | Msg::ApiPortSave | Msg::ApiNewKey
            | Msg::ApiShowCode | Msg::ApiPairing(_)) => {
                return self.api_msg(msg)
            }
            Msg::Frame(now) => {
                if let Some((start, t)) = self.splash.as_mut() {
                    // a preview holds it still, to be looked at
                    *t = if preview::screen().is_some() {
                        1.2
                    } else {
                        now.saturating_duration_since(*start.get_or_insert(now)).as_secs_f32()
                    };
                    if *t >= crate::art::SPLASH {
                        self.splash = None;
                    }
                }
                self.anims.tick(now);
                self.sync_bars();
                if !self.anims.active() {
                    self.anims.idle_clock();
                }
                return Task::batch([self.refresh_live(now), self.step_jump(now)]);
            }
            Msg::Focus(f) => {
                if f {
                    self.git.stale = true;
                }
                self.focused = f;
                if f {
                    self.talk.away = false;
                }
            }
            Msg::Tick => {
                self.hud_tick();
                if self.talk.acting {
                    self.sync_hud();
                }
                if let Some((_, _, t)) = &self.toast {
                    if t.elapsed() > Duration::from_millis(3800) {
                        self.anims.set("toast", 0.0);
                    }
                    if t.elapsed() > Duration::from_millis(4400) {
                        self.toast = None;
                    }
                }
            }
            Msg::Hover(k) => {
                self.anims.set(&format!("h:{k}"), 1.0);
                self.hover.insert(k);
            }
            Msg::Unhover(k) => {
                self.anims.set(&format!("h:{k}"), 0.0);
                self.hover.remove(&k);
            }
            Msg::Go(s) => {
                self.go(s);
                if matches!(s, Screen::Studio | Screen::Gallery) {
                    use crate::og::app::{Msg as Og, Screen as Page};
                    let page = match (s, self.studio.screen) {
                        (Screen::Gallery, _) => Page::Gallery,
                        (_, Page::Gallery) => Page::Images,
                        (_, page) => page,
                    };
                    let open = self.studio.update(Og::Open).map(Msg::Og);
                    return Task::batch([open, self.studio.update(Og::Go(page)).map(Msg::Og)]);
                }
                if s == Screen::Settings || s == Screen::Models {
                    self.cfg_for = None;
                    self.cfg_edit.clear();
                }
                if s == Screen::Models {
                    self.hf_sel = None;
                    self.hf_opening = None;
                }
                // asked for from the assistant, the page is in the main window
                if s != Screen::Chat && self.float_kind() == Some(crate::desk::float::Kind::Assistant) && self.hidden {
                    return Task::batch([self.show_window(), self.update(Msg::Go(s))]);
                }
                if s == Screen::Models {
                    self.want_scan = true;
                    if self.hf_results.is_empty() && !self.hf_loading {
                        self.hf_loading = true;
                        return Task::perform(hf::search(String::new()), Msg::HfResults);
                    }
                }
                if s == Screen::Chat {
                    return self.scroll_end();
                }
            }
            Msg::Noop => {}
            Msg::Git(a) => return self.git_act(a),
            Msg::NewWs(a) => return self.new_ws_act(a),
            Msg::FocusCheck => return iced::widget::operation::is_focused(crate::ui::COMPOSER).map(Msg::ComposerFocus),
            Msg::ComposerFocus(on) => self.anims.set("lift", if on { 1.0 } else { 0.0 }),
            Msg::Ui(a) => return self.on_act(a),
            // ---------------- spaces
            Msg::Side(a) => return self.side_act(a),
            Msg::Docs(a) => return self.docs_act(a),
            Msg::Desk(a) => return self.desk_act(a),
            Msg::RemoveWorkspace(id) => {
                self.sources.clear();
                if self.cur_ws().is_some_and(|w| w.id == id) {
                    self.abort_turn();
                    self.session_allow.clear();
                }
                self.store.remove_workspace(&id);
                if self.ws == id {
                    self.ws = crate::store::HOME_WS.into();
                }
                self.refresh();
                if self.screen == Screen::Workspace {
                    self.go(Screen::Chat);
                }
                self.toast("Workspace deleted. Its threads are in My Workspace.", false);
            }
            Msg::NewChat(ws) => {
                if !self.working() {
                    self.ws = ws.unwrap_or_else(|| crate::store::HOME_WS.into());
                    self.cur = None;
                    self.messages.clear();
                    self.report = None;
                }
                self.go(Screen::Chat);
            }
            Msg::NewBlank => {
                if !self.working() {
                    if let Some(w) = self.cur_ws() {
                        self.ws = w.id.clone();
                    }
                    self.cur = None;
                    self.messages.clear();
                    self.report = None;
                }
                self.go(Screen::Chat);
            }
            Msg::ToggleSidebar => {
                self.sidebar_open = !self.sidebar_open;
                self.anims.set("side", if self.sidebar_open { 1.0 } else { 0.0 });
            }
            Msg::OpenTools => return self.update(Msg::OpenPop(Pop::Shield)),
            Msg::UserName(n) => {
                self.settings.user_name = n;
                self.save_settings();
            }
            Msg::OpenPop(p) => {
                self.pop = if self.pop == Some(p) { None } else { Some(p) };
                self.anims.snap("pop", 0.0, 1.0);
                if self.pop == Some(Pop::Model) {
                    self.want_scan = true;
                }
                self.inspector = self.pop == Some(Pop::Shield);
            }
            Msg::PickModelsDir => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("Choose your models folder")
                            .pick_folder()
                            .await
                            .map(|f| f.path().to_path_buf())
                    },
                    Msg::ModelsDirPicked,
                )
            }
            Msg::ModelsDirPicked(Some(p)) => match crate::data::set_models_dir(Some(&p)) {
                Ok(_) => {
                    self.want_scan = true;
                    self.scan_toast = true;
                }
                Err(e) => self.toast(format!("Couldn't use that folder: {e}"), true),
            },
            Msg::ModelsDirPicked(None) => {}
            Msg::ResetModelsDir => {
                let _ = crate::data::set_models_dir(None);
                self.want_scan = true;
                self.toast("Using the built-in models folder again.", false);
            }
            Msg::RescanModels => {
                self.want_scan = true;
                self.scan_toast = true;
                if let Some(h) = self.eng.clone() {
                    self.eng_warm = 8;
                    return Task::perform(async move { crate::engine::refresh_models(&h).await }, |r| match r {
                        Ok(()) => Msg::EngPoll,
                        e => Msg::EngNoop(e),
                    });
                }
            }
            Msg::Headers(read) => self.gguf.extend(read),
            // headers are read as soon as models are found, so the picker never waits for one
            Msg::Scanned(v) => {
                self.installed = v;
                for (_, p, _) in self.installed.clone() {
                    self.ensure_gguf(&p.to_string_lossy());
                }
                if self.scan_toast {
                    self.scan_toast = false;
                    let n = self.installed.len();
                    self.toast(
                        format!(
                            "{n} model{} indexed — new downloads go to this folder.",
                            if n == 1 { "" } else { "s" }
                        ),
                        false,
                    );
                }
            }
            Msg::Slide(up, id, was) => return self.slide(up, id, was),
            Msg::ShowEarlier => return self.find_anchor(true),
            Msg::Built(cid, mut msgs, rep) => {
                let ok = self.live.as_ref().map(|l| l.conv_id == cid && l.handle.is_none()).unwrap_or(false);
                if !ok {
                    return Task::none();
                }
                let Some(engine) = self.engine() else {
                    self.live = None;
                    return Task::none();
                };
                self.compaction = rep.compaction.clone();
                self.cache_last = None;
                self.prefill = None;
                self.report = Some(rep);
                let cfg = self.active_cfg();
                let mut samp = cfg.sampling();
                // an engine model keeps its own sampler defaults until the user sets some for it
                if self.selected_eng().is_some_and(|m| !self.settings.model_cfgs.contains_key(&self.eng_cfg_key(m))) {
                    if let Some(o) = samp.as_object_mut() {
                        for k in ["top_k", "min_p", "repeat_penalty"] {
                            o.remove(k);
                        }
                    }
                }
                if let Some(t) = self.cur_ws().and_then(|w| w.settings.temperature) {
                    if let Some(o) = samp.as_object_mut() {
                        o.insert("temperature".into(), serde_json::json!(t));
                    }
                }
                if matches!(engine, llm::Engine::Local(_)) {
                    if let Some(m) = &self.settings.active_model {
                        if llm::supports_reasoning(m, &self.settings.think_seen) {
                            llm::apply_reasoning(
                                &mut samp,
                                if self.talk.on { "off" } else { &self.settings.reasoning },
                            );
                        }
                    }
                }
                if !self.sees_images() {
                    for m in &mut msgs {
                        m.content = crate::attach::blind(&m.content);
                    }
                }
                // only the latest screenshots are worth their room
                let mut shots = 0;
                for m in msgs.iter_mut().rev() {
                    if m.content.contains("|screen-") {
                        shots += 1;
                        if shots > 2 {
                            m.content = crate::attach::stale(&m.content);
                        }
                    }
                }
                self.native_tools(&engine, &mut samp);
                self.rec_sent(&msgs, &samp);
                let (t, h) = Task::run(llm::stream_engine(engine, msgs, samp), Msg::Llm).abortable();
                if let Some(l) = &mut self.live {
                    l.handle = Some(h);
                    l.last = Instant::now();
                }
                return t;
            }
            Msg::ClosePop => {
                self.pop = None;
                self.inspector = false;
            }
            Msg::Scrolled(v) => return self.on_chat_scroll(v),
            Msg::ThinkScrolled(v) => self.on_think_scroll(v),
            Msg::Measured(marks, to) => self.start_jump(marks, to),
            Msg::ScrubHover(id) => {
                if self.scrub != Some(id) {
                    self.scrub = Some(id);
                    self.anims.snap("scrub", 0.0, 1.0);
                }
                return self.measure(None);
            }
            Msg::ScrubLeave(id) => {
                if self.scrub == Some(id) {
                    self.scrub = None;
                }
            }
            Msg::Jump(id) => {
                self.reveal(id);
                return self.measure(Some(id));
            }
            Msg::HoverMessage(id) => self.hmsg = Some(id),
            Msg::UnhoverMessage(id) => {
                if self.hmsg == Some(id) {
                    self.hmsg = None;
                }
            }
            Msg::CopyText(t) => {
                self.toast("Copied to clipboard.", false);
                return iced::clipboard::write(t);
            }
            Msg::SetReasoning(l) => {
                self.settings.reasoning = l.to_string();
                self.save_settings();
            }
            Msg::SampleUsage => return Task::perform(crate::monitor::sample(), Msg::Usage),
            Msg::Usage(u) => self.usage = Some(u),
            Msg::TaskHover(i) => {
                if self.task_hover != Some(i) {
                    self.task_hover = Some(i);
                    self.anims.snap("task", 0.0, 1.0);
                }
            }
            Msg::TaskLeave(i) => {
                if self.task_hover == Some(i) {
                    self.task_hover = None;
                }
            }
            Msg::OpenPlan(id) => {
                if let Some(p) = self.plans.get(&id) {
                    // the steps become the task list on Proceed, so they are read with the plan
                    let mut text = p.plan.clone();
                    if !p.steps.is_empty() && !text.to_lowercase().contains("# steps") {
                        text.push_str("\n\n## Steps\n");
                        for (i, s) in p.steps.iter().enumerate() {
                            text.push_str(&format!("{}. {s}\n", i + 1));
                        }
                    }
                    self.plan_view = Some((id, iced::widget::markdown::parse(&text).collect()));
                    self.anims.snap("sheet", 0.0, 1.0);
                }
            }
            Msg::ClosePlan => self.plan_view = None,
            Msg::ProceedPlan(id) => return self.proceed_plan(id),
            Msg::Branch(id) => {
                let made = self.cur.clone().and_then(|c| self.store.branch_conversation(&c, id));
                if let Some(new) = made {
                    self.load_conversation(&new.id);
                    self.refresh();
                    self.toast("Branched. The first chat is still as it was.", false);
                    return self.scroll_end();
                }
            }
            Msg::Unqueue(i) => {
                if i < self.queued.len() {
                    self.queued.remove(i);
                }
            }
            Msg::ToggleOutsideSkills => {
                self.settings.outside_skills = !self.settings.outside_skills;
                crate::skills::set_outside(self.settings.outside_skills);
                self.save_settings();
            }
            Msg::TogglePlanFirst => {
                self.settings.plan_first = !self.settings.plan_first;
                self.save_settings();
            }
            Msg::CloseSheet => {
                self.sk_open = false;
                self.conn_add = None;
            }
            Msg::SetTab(t) => {
                if t == 4 && self.talk.installed {
                    crate::voice::devices(&self.settings.speaker);
                }
                self.set_tab = t;
                self.cfg_for = None;
                self.cfg_edit.clear();
            }
            Msg::ToggleFullCode => {
                self.settings.full_code = !self.settings.full_code;
                self.save_settings();
            }
            Msg::ToggleStudio => {
                self.settings.studio_tools = !self.settings.studio_tools;
                crate::studio::set_enabled(self.settings.studio_tools);
                self.save_settings();
            }
            Msg::ToggleMonitor => {
                self.settings.monitor = !self.settings.monitor;
                self.save_settings();
            }
            Msg::ModelSettings => {
                self.pop = None;
                if let Some(p) = self.cfg_key() {
                    self.ensure_gguf(&p);
                    self.cfg_for = Some(p);
                    self.cfg_edit.clear();
                }
                self.want_scan = true;
                self.installed_tab = true;
                self.eng_tab = false;
                self.cmp.open = false;
                self.go(Screen::Models);
                self.anims.snap("sheet", 0.0, 1.0);
            }
            Msg::Rewind(id) => {
                if self.live.is_some() || self.busy_tool.is_some() {
                    return Task::none();
                }
                if let (Some(cid), Some(m)) = (self.cur.clone(), self.messages.iter().find(|m| m.id == id).cloned()) {
                    self.store.delete_from(&cid, id);
                    self.pending = None;
                    self.queue.clear();
                    self.refresh();
                    self.load_conv(&cid);
                    // back in the composer as it was typed, not as the prompt model put it
                    let typed = self.enh.typed.get(&id).cloned();
                    self.composer = text_editor::Content::with_text(
                        typed.as_deref().unwrap_or_else(|| crate::slash::visible(&m.content)),
                    );
                    self.attachments = crate::attach::parse(&m.content);
                }
            }
            Msg::Regen(id) => {
                if self.live.is_some() || self.busy_tool.is_some() {
                    return Task::none();
                }
                if let Some(cid) = self.cur.clone() {
                    self.store.delete_from(&cid, id);
                    self.pending = None;
                    self.queue.clear();
                    self.refresh();
                    self.load_conv(&cid);
                    self.rounds = 0;
                    self.skill_mode = false;
                    let t = self.start_generation();
                    return Task::batch([t, self.scroll_end()]);
                }
            }
            Msg::AttachPick(folder) => {
                self.pop = None;
                return Task::perform(
                    async move {
                        let d = rfd::AsyncFileDialog::new();
                        if folder {
                            d.set_title("Attach a folder").pick_folder().await.map(|f| vec![f.path().to_path_buf()])
                        } else {
                            d.set_title("Attach files or images")
                                .pick_files()
                                .await
                                .map(|v| v.into_iter().map(|f| f.path().to_path_buf()).collect())
                        }
                    },
                    |p| Msg::Attach(p.unwrap_or_default()),
                );
            }
            Msg::Attach(paths) => {
                if paths.is_empty() {
                    return Task::none();
                }
                if self.screen == Screen::Workspace && self.ws_tab == 2 {
                    let ws = self.cur_ws().map(|w| w.id.clone()).unwrap_or_default();
                    return self.add_documents(ws, paths);
                }
                if self.screen != Screen::Chat {
                    self.go(Screen::Chat);
                }
                // reading a folder or copying a large image must not stall the window
                return Task::perform(
                    async move {
                        tokio::task::spawn_blocking(move || paths.iter().map(|p| crate::attach::load(p)).collect())
                            .await
                            .unwrap_or_default()
                    },
                    Msg::Attached,
                );
            }
            Msg::Attached(items) => {
                for r in items {
                    match r {
                        Ok(it) => {
                            if it.is_image() && !self.sees_images() {
                                self.toast("The current model can't see images. Pick a vision model, or it only gets the file name.", true);
                            }
                            self.attachments.push(it);
                        }
                        Err(e) => self.toast(e, true),
                    }
                }
                return iced::widget::operation::focus(COMPOSER);
            }
            Msg::Unattach(i) => {
                if i < self.attachments.len() {
                    self.attachments.remove(i);
                }
            }
            Msg::OpenConv(id) => {
                if let Some(w) = self.convs.iter().find(|c| c.id == id).and_then(|c| c.ws_id.clone()) {
                    self.ws = w;
                }
                self.load_conv(&id);
                self.go(Screen::Chat);
                return self.scroll_end();
            }
            Msg::DeleteConv(id) => {
                let open = self.cur.as_deref() == Some(&id);
                if open {
                    self.abort_turn();
                    self.cur = None;
                    self.messages.clear();
                    self.report = None;
                }
                self.store.delete_conversation(&id);
                crate::rewind::forget(&id);
                self.refresh();
                if open {
                    self.go(Screen::Chat);
                }
            }
            Msg::MoveConv(ws) => {
                if let Some(c) = self.cur.clone() {
                    self.store.move_conversation(&c, ws.as_deref());
                    self.refresh();
                    self.session_allow.clear();
                }
            }
            Msg::ToggleThink(-1) => {
                // the reply being written: lay its reasoning out now that it is wanted
                if let Some(l) = &mut self.live {
                    let answering = !crate::llm::split_think(&l.text).1.is_empty();
                    self.think_choice = Some(!self.think_choice.unwrap_or(!answering));
                    l.dirty = true;
                }
                return self.refresh_live(Instant::now());
            }
            Msg::ToggleThink(id) => {
                if !self.expanded.remove(&id) {
                    self.expanded.insert(id);
                }
            }
            Msg::Link(u) => {
                let u = u.as_str();
                if ["http://", "https://", "mailto:"].iter().any(|p| u.starts_with(p)) {
                    let _ = crate::contain::open_outside(
                        std::process::Command::new("rundll32").args(["url.dll,FileProtocolHandler", u]),
                    );
                } else {
                    self.toast("Only web and mail links can be opened from a reply.", true);
                }
            }
            Msg::Suggest(s) => {
                self.composer = text_editor::Content::with_text(&s);
            }
            // ---------------- chat
            Msg::Composer(a) => {
                let edit = a.is_edit();
                self.composer.perform(a);
                if edit {
                    crate::neural::warm();
                    self.slash_sel = 0;
                    if !self.composer.text().starts_with('/') || self.composer.text().trim() == "/" {
                        self.slash_closed = false;
                    }
                }
            }
            Msg::SlashMove(d) => {
                let n = self.slash_items().len() as i32;
                if n > 0 {
                    self.slash_sel = (self.slash_sel as i32 + d).rem_euclid(n) as usize;
                }
            }
            Msg::SlashPick(at) => {
                if let Some(m) = self.slash_pick(at) {
                    return self.update(m);
                }
                // clicking a row takes the keyboard away from the message box
                return iced::widget::operation::focus(COMPOSER);
            }
            Msg::SlashClose => self.slash_closed = true,
            Msg::Send => return self.send(),
            Msg::Enh(m) => return self.on_enhance(m),
            Msg::Stop => {
                if self.talk.on {
                    crate::voice::send(serde_json::json!({"cmd": "hush"}));
                }
                if self.working() {
                    self.abort_turn();
                    self.refresh();
                    return self.scroll_end();
                }
            }
            Msg::Rich(a) => return self.rich_act(a),
            Msg::Feat(a) => return self.feat_act(a),
            Msg::UpdateFound(found) => {
                if let Some(r) = found {
                    self.update_found(r);
                }
            }
            Msg::UpdateOpen => self.update.open = true,
            Msg::UpdateClose => self.update.open = false,
            Msg::UpdateStart => return self.update_start(),
            Msg::UpdateCancel => self.update_cancel(),
            Msg::Updating(e) => return self.updating(e),
            Msg::ToggleUpdates => {
                self.settings.check_updates = !self.settings.check_updates;
                self.save_settings();
            }
            Msg::Llm(ev) => match ev {
                // the desktop times the reply itself
                LlmEvent::Speed(_) => {}
                LlmEvent::Cut => self.cut = true,
                LlmEvent::Token(t) => {
                    self.prefill = None;
                    if let Some(l) = &mut self.live {
                        let now = Instant::now();
                        if l.first.is_none() {
                            l.first = Some(now);
                        }
                        l.last = now;
                        l.ntok += 1;
                        l.text.push_str(&t);
                        l.dirty = true;
                        if l.think_t0.is_none() && l.text.contains("<think>") {
                            l.think_t0 = Some(now);
                        }
                        if l.think_t0.is_some()
                            && l.think_end.is_none()
                            && (!l.think.is_empty() || l.text.contains("</think>"))
                        {
                            l.think_end = Some(now);
                        }
                    }
                    self.speak(false);
                    return self.refresh_live(Instant::now());
                }
                LlmEvent::Reasoning(t) => {
                    if let Some(l) = &mut self.live {
                        let now = Instant::now();
                        if l.first.is_none() {
                            l.first = Some(now);
                        }
                        if l.think_t0.is_none() {
                            l.think_t0 = Some(now);
                        }
                        l.last = now;
                        l.ntok += 1;
                        l.think.push_str(&t);
                        l.dirty = true;
                    }
                    return self.refresh_live(Instant::now());
                }
                LlmEvent::Usage(p, c) => {
                    self.cache_last = Some((p, c));
                }
                LlmEvent::Prefill(d, t, c) => {
                    self.prefill = Some((d, t, c));
                    // an early report can say 0 before the cached prefix has been picked up, so
                    // only a count above that is shown; the final usage settles it either way
                    if t > 0 && c > 0 {
                        self.cache_last = Some((t, c));
                    }
                }
                LlmEvent::Done => {
                    self.prefill = None;
                    if let Some((p, c)) = self.cache_last {
                        if p > 0 {
                            self.cache_total.0 += p as u64;
                            self.cache_total.1 += c as u64;
                        }
                    }
                    return self.on_done();
                }
                LlmEvent::Error(e) => {
                    // not every server or model takes tools: carry on with them taught in words
                    let bare = self.live.as_ref().is_some_and(|l| l.text.is_empty() && l.think.is_empty());
                    if bare && !self.no_native && e.to_lowercase().contains("tool") {
                        self.no_native = true;
                        self.live = None;
                        return Task::batch([self.generate(), self.scroll_end()]);
                    }
                    // a dropped connection in the middle of a job is tried once more before giving up
                    if self.rounds > 0 && self.retries < 1 && e == "stream interrupted" {
                        self.retries += 1;
                        self.live = None;
                        return Task::batch([self.generate(), self.scroll_end()]);
                    }
                    // keep whatever arrived before it went wrong
                    self.in_flight.clear();
                    if let Some(c) = self.cur.clone() {
                        self.todos = self.read_todos(&c);
                    }
                    if let Some((cid, raw, _)) = self.take_live_raw() {
                        if !raw.trim().is_empty() && self.cur.as_deref() == Some(&cid) {
                            self.push_msg("assistant", raw.trim());
                            self.rec_reply(true, Some(e.clone()));
                            self.attach_stat();
                        }
                    }
                    self.rec_reply(false, Some(e.clone()));
                    self.resume_after_start = false;
                    self.prefill = None;
                    self.toast(e, true);
                    self.end_action();
                }
            },
            Msg::Shelf(act) => return self.shelf_act(act),
            Msg::Og(m) => return self.studio_msg(m),
            Msg::ToolDone(name, r) => {
                if crate::studio::is_tool(&name) {
                    self.shelf.making = None;
                    self.shelf.reload();
                }
                if self.busy_tool.take().is_none() {
                    return Task::none();
                }
                self.tool_handle = None;
                let (status, mut body) = match &r {
                    Ok(s) => ("ok", s.clone()),
                    Err(e) => ("error", e.clone()),
                };
                if matches!(name.as_str(), "todo_write" | "todo_update") && r.is_ok() {
                    if let Some(c) = self.cur.clone() {
                        self.todos = self.read_todos(&c);
                    }
                }
                if name == "skill_create" && r.is_ok() {
                    self.skill_saved = true;
                    self.toast("Skill saved to your library.", false);
                }
                let dattr = tools::parse_diff(&body).map(|(a, r)| format!(" diff=\"+{a} -{r}\"")).unwrap_or_default();
                if let Some(reminder) = self.list_reminder(&name, r.is_ok()) {
                    body.push_str(reminder);
                }
                self.push_msg(
                    "tool",
                    &format!("<tool_result name=\"{name}\" status=\"{status}\"{dattr}>\n{body}\n</tool_result>"),
                );
                let args = self.running.as_ref().map(|c| c.args.clone()).unwrap_or_default();
                self.track_progress(&name, r.is_ok(), &args);
                self.keep_diff(&name);
                self.rec_tool_done();
                // a proposed plan ends the turn: the next word is the user's
                if name == "propose_plan" && r.is_ok() {
                    self.keep_plan(&args);
                    self.queue.clear();
                    return self.finish_turn();
                }
                if name == "schedule_task" {
                    self.load_jobs();
                }
                if matches!(
                    name.as_str(),
                    "write_file" | "edit_file" | "move_file" | "delete_file" | "diagram" | "run_command" | "check_code"
                )
                    || name.starts_with("git_")
                {
                    self.load_rewinds();
                    self.git.stale = true;
                }
                return self.next_tool();
            }
            Msg::Approve(always) => {
                if let Some(call) = self.pending.take() {
                    if always {
                        let perms = self.perms();
                        if let Some(d) = tools::catalog(&perms, self.has_folder()).iter().find(|d| d.name == call.name)
                        {
                            self.session_allow.insert((self.cur.clone().unwrap_or_default(), class_key(d.class)));
                        }
                    }
                    self.rec.approval =
                        if always { "you approved it for this chat" } else { "you approved it" }.into();
                    return self.run_tool(call);
                }
            }
            Msg::Deny => {
                if let Some(c) = self.pending.take() {
                    self.push_msg("tool", &format!("<tool_result name=\"{}\" status=\"denied\">\nThe user denied this action. Do not retry it; ask what they would prefer.\n</tool_result>", c.name));
                    self.rec_refused("you said no");
                    return self.next_tool();
                }
            }
            Msg::TogglePerm(k) => {
                let mut p = self.perms();
                match k {
                    "read" => p.read = !p.read,
                    "write" => p.write = !p.write,
                    "shell" => p.shell = !p.shell,
                    "browser" => p.browser = !p.browser,
                    "computer" => p.computer = !p.computer,
                    "mcp" => p.mcp = !p.mcp,
                    "web" => p.web = !p.web,
                    _ => {}
                }
                self.set_perms(p);
            }
            Msg::ToggleRamBuffer => {
                self.settings.ram_buffer = !self.settings.ram_buffer;
                self.save_settings();
                crate::engine::RAM_BUFFER.store(self.settings.ram_buffer, Ordering::SeqCst);
                if let Some(h) = self.eng.clone() {
                    return Task::perform(async move { crate::engine::apply_memory_limits(&h).await }, Msg::EngNoop);
                }
            }
            Msg::ToggleApproval => {
                let mut p = self.perms();
                p.approval = if p.approval == Approval::Ask { Approval::Auto } else { Approval::Ask };
                self.session_allow.clear();
                self.set_perms(p);
            }
            Msg::Compare(m) => return self.compare_msg(m),
            Msg::ModelsTab(b) => {
                self.cmp.open = false;
                self.eng_tab = false;
                self.installed_tab = b;
                if b {
                    self.want_scan = true;
                    return self.engine_poll_task();
                }
            }
            // ---------------- settings
            Msg::Cfg(k, v) => {
                self.cfg_edit.insert(k.to_string(), v.clone());
                let target = self.cfg_for.clone();
                let mut c = self.settings.cfg_for(target.as_deref());
                c.set(k, &v);
                match &target {
                    Some(p) => {
                        self.settings.model_cfgs.insert(p.clone(), c);
                    }
                    None => self.settings.cfg = c,
                }
                self.save_settings();
                // the engine applies a new context length the next time the model loads
                if (k == "eng_ctx" || k == "ctx")
                    && self
                        .eng_loaded
                        .as_deref()
                        .is_some_and(|m| target.as_deref() == Some(self.eng_cfg_key(m).as_str()))
                {
                    self.eng_loaded = None;
                    self.loaded_ctx = 0;
                }
                let affects_loaded =
                    self.port().is_some() && (target.is_none() || target == self.settings.active_model);
                if LOAD_KEYS.contains(&k) && affects_loaded {
                    self.cfg_dirty = true;
                }
            }
            Msg::CfgFor(t) => {
                if t.is_some() && self.cfg_for.is_none() {
                    self.anims.snap("sheet", 0.0, 1.0);
                }
                if let Some(p) = &t {
                    self.ensure_gguf(p);
                }
                self.cfg_for = t;
                self.cfg_edit.clear();
            }
            Msg::CfgReset => {
                match self.cfg_for.clone() {
                    Some(p) => {
                        self.settings.model_cfgs.remove(&p);
                    }
                    None => self.settings.cfg = ModelCfg::default(),
                }
                self.cfg_edit.clear();
                self.save_settings();
                if self.port().is_some() {
                    self.cfg_dirty = true;
                }
            }
            Msg::CfgTemplate => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("Chat template (Jinja) file")
                            .pick_file()
                            .await
                            .map(|f| f.path().to_string_lossy().to_string())
                    },
                    |p| Msg::Cfg("template", p.unwrap_or_default()),
                )
            }
            Msg::SysPrompt(s) => {
                self.settings.system_prompt = s;
                self.save_settings();
            }
        }
        Task::none()
    }
}
