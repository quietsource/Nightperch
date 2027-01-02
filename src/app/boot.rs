//! Starting up, the subscriptions, the window and the tray.
use super::*;

impl App {
    pub fn boot() -> (App, Task<Msg>) {
        crate::contain::sweep_strays();
        std::thread::spawn(crate::rewind::sweep);
        let store = Store::open().expect("database");
        store.seal_secrets();
        crate::neural::attach(&store);
        let settings = store.settings();
        crate::skills::set_outside(settings.outside_skills);
        crate::studio::set_enabled(settings.studio_tools);
        let mut app = App {
            settings,
            rich: Default::default(),
            feat: Default::default(),
            ui_errors: vec![],
            screen: Screen::Board,
            splash: Some((None, 0.0)),
            set_back: Screen::Chat,
            git: Default::default(),
            new_ws: None,
            anims: Anims::default(),
            hover: HashSet::new(),
            t0: Instant::now(),
            workspaces: store.workspaces(),
            convs: store.conversations(),
            cur: None,
            messages: vec![],
            rendered: HashMap::new(),
            expanded: HashSet::new(),
            think_choice: None,
            composer: text_editor::Content::new(),
            live: None,
            report: None,
            inspector: false,
            queue: vec![],
            pending: None,
            session_allow: HashSet::new(),
            busy_tool: None,
            running: None,
            in_flight: vec![],
            tool_handle: None,
            focused: true,
            rounds: 0,
            skill_mode: false,
            skill_saved: false,
            resume_after_start: false,
            compaction: None,
            rt: match runtime::installed() {
                Some(i) => RtState::Ready(i),
                None => RtState::Missing,
            },
            rt_progress: 0.0,
            server: Server::Off,
            hf_query: String::new(),
            hf_results: vec![],
            hf_loading: false,
            hf_sel: None,
            hf_quant: None,
            hf_err: None,
            hf_opening: None,
            downloads: vec![],
            installed: vec![],
            installed_tab: false,
            ram: hf::system_ram(),
            mem_query: String::new(),
            mem_results: vec![],
            fact_input: String::new(),
            sk_name: String::new(),
            sk_desc: String::new(),
            sk_ins: text_editor::Content::new(),
            sk_global: true,
            sk_editing: None,
            mcp_name: String::new(),
            mcp_cmd: String::new(),
            mcp_args: String::new(),
            mcp_env: String::new(),
            mcp_url: String::new(),
            mcp_http: false,
            mcp_busy: HashSet::new(),
            toast: None,
            pop: None,
            eng_state: EngState::Off,
            eng: None,
            eng_paused: vec![],
            eng_warm: 0,
            eng_models: vec![],
            eng_dismissed: vec![],
            eng_hw: None,
            eng_recs: vec![],
            eng_dls: vec![],
            eng_have: HashSet::new(),
            eng_loading: None,
            eng_loaded: None,
            eng_taken: HashSet::new(),
            eng_tab: false,
            cmp: Default::default(),
            eng_installed: false,
            eng_idle_since: Instant::now(),
            eng_polling: false,
            eng_cataloging: false,
            eng_local: Default::default(),
            eng_all: false,
            eng_cat_err: None,
            update: Default::default(),
            conn_tab: 0,
            ep_kind: "openai".into(),
            ep_name: String::new(),
            ep_base: String::new(),
            ep_key: String::new(),
            ep_models: String::new(),
            ep_ctx: "128000".into(),
            ep_busy: HashSet::new(),
            ep_err: Default::default(),
            cache_last: None,
            prefill: None,
            cache_total: (0, 0),
            dl_panel: false,
            rt_seen: false,
            rt_handle: None,
            loaded_ctx: 0,
            want_scan: false,
            scan_toast: false,
            ctx_mark: 0,
            rec: Default::default(),
            view_from: 0,
            view_to: None,
            last_slide: Instant::now(),
            last_parse: Instant::now(),
            hmsg: None,
            stats: HashMap::new(),
            last_stat: None,
            follow: true,
            think_follow: true,
            scroll_y: 0.0,
            scroll_h: 0.0,
            think_y: 0.0,
            jump: None,
            marks: vec![],
            scrub: None,
            scrub_at: None,
            last_measure: Instant::now(),
            sk_open: false,
            conn_add: None,
            set_tab: 0,
            mem_search: false,
            api_server: None,
            pairing: None,
            pairing_shown: false,
            pairing_code: None,
            api_error: None,
            api_port: String::new(),
            attachments: vec![],
            slash_sel: 0,
            slash_closed: false,
            talk: Default::default(),
            todos: vec![],
            task_hover: None,
            unlisted: 0,
            fixups: 0,
            nudges: 0,
            pushes: 0,
            cut: false,
            unchecked: false,
            asked_check: false,
            no_native: false,
            force_call: false,
            untested: false,
            asked_plan: false,
            last_reply: Default::default(),
            retries: 0,
            last_call: Default::default(),
            new_files: Default::default(),
            briefs: Default::default(),
            plans: Default::default(),
            diffs: Default::default(),
            queued: Default::default(),
            enh: Default::default(),
            plan_view: None,
            menu: None,
            dialog: None,
            hidden: false,
            tray_told: false,
            usage: None,
            shelf: Default::default(),
            studio: Box::new(crate::og::app::App::boot().0),
            main_id: window::Id::unique(),
            desk: Default::default(),
            sources: HashMap::new(),
            src_open: HashSet::new(),
            docs_busy: 0,
            ws: crate::store::HOME_WS.into(),
            ws_search: String::new(),
            ws_hits: HashSet::new(),
            ws_drag: None,
            ws_more: HashSet::new(),
            ws_tab: 0,
            sidebar_open: true,
            maximized: false,
            hw: Hardware::default(),
            cfg_for: None,
            cfg_edit: HashMap::new(),
            cfg_dirty: false,
            gguf: HashMap::new(),
            gguf_want: vec![],
            store,
        };
        app.load_jobs();
        if let Some(r) = app.remote() {
            app.server = Server::On { port: 0, model: r.model.clone() };
            app.loaded_ctx = r.ep.ctx.max(1024);
        }
        app.anims.snap("enter", 0.0, 1.0);
        app.anims.snap("side", 1.0, 1.0);
        // once: the old defaults cut long code off mid-file and penalised repeated lines
        if app.store.kv_get("cfg_v2").is_none() {
            let s = &mut app.settings;
            for c in std::iter::once(&mut s.cfg).chain(s.model_cfgs.values_mut()) {
                if c.max_tokens == 2048 {
                    c.max_tokens = 8192;
                }
                if c.repeat_penalty == 1.1 {
                    c.repeat_penalty = 1.05;
                }
            }
            app.save_settings();
            app.store.kv_set("cfg_v2", "1");
        }
        // web search began switched off, and its switch was easy to miss: it is on from here
        if app.store.kv_get("web_on_v1").is_none() {
            app.settings.free_perms.web = true;
            app.save_settings();
            for w in &mut app.workspaces {
                w.perms.web = true;
                app.store.save_workspace_perms(&w.id, &w.perms);
            }
            app.store.kv_set("web_on_v1", "1");
        }
        crate::engine::RAM_BUFFER.store(app.settings.ram_buffer, Ordering::SeqCst);
        // the engine is started when something needs it, not at every launch
        app.eng_installed = crate::engine::installation().is_some();
        // very first launch: land on the engine's startup checks and recommendations
        if app.eng_installed && app.store.kv_get("engine_onboarded").is_none() && preview::screen().is_none() {
            app.screen = Screen::Models;
            app.eng_tab = true;
            app.anims.snap("enter", 1.0, 1.0);
        }
        let mut tasks = vec![
            Self::scan_task(),
            Task::perform(
                async { tokio::task::spawn_blocking(runtime::detect_hardware).await.unwrap_or_default() },
                Msg::Hardware,
            ),
        ];
        if app.screen == Screen::Models && !app.installed_tab {
            app.hf_loading = true;
            tasks.push(Task::perform(hf::search(String::new()), Msg::HfResults));
        }
        if let Some(p) = app.settings.active_model.clone() {
            app.ensure_gguf(&p);
        }
        crate::tray::start(&app.settings.hotkey);
        // an installed copy that has moved since it was asked to start at sign-in is pointed at again
        if app.settings.autostart != crate::autostart::OFF && crate::update::installed_copy() {
            let _ = crate::autostart::set(app.settings.autostart);
        }
        crate::update::clean();
        // before any model server exists to hold its files
        runtime::clean_old();
        if app.settings.check_updates && crate::update::installed_copy() {
            // said once, so it is never a surprise
            if app.store.kv_get("update_told").is_none() {
                app.store.kv_set("update_told", "1");
                app.toast("Nightperch checks GitHub for new versions of itself and llama.cpp once each time it starts. You can turn that off in Settings.", false);
            }
            tasks.push(Task::perform(crate::update::check(), Msg::UpdateFound));
        }
        // llama.cpp is looked at in the same pass, for copies built from source too
        if let (true, Some(i), None) = (app.settings.check_updates, runtime::installed(), preview::screen()) {
            tasks.push(Task::perform(runtime::newer_than(i.tag), Msg::LlamaFound));
        }
        crate::overlay::start();
        app.desk_sync();
        app.talk.installed = crate::voice::installed();
        // the wake word has to work from the tray, so an older voice install is brought up to date now
        if crate::voice::outdated() && app.settings.wake_word && !app.settings.assistant_name.is_empty() {
            app.talk.installing = Some((0.0, "updating the voice engine".into()));
            crate::voice::install();
        }
        // once: offer live voice
        let shot = preview::screen();
        app.talk.setup = shot.is_none() && !app.settings.voice_setup;
        app.api_port = app.settings.api.port.to_string();
        tasks.push(app.sync_api_server());
        // A download the engine was part way through when the app closed, or a model folder it has yet to
        // move to one name for each file, which it does as it starts.
        let models = crate::engine::engine_models_dir();
        let unconverted = models.join("hub").is_dir() && !models.join(".single-names").is_file();
        if app.eng_installed && (unconverted || app.store.kv_get("eng_downloading").as_deref() == Some("1")) {
            tasks.push(app.start_engine());
        }
        if !preview::replaces_downloads() {
            tasks.extend(app.restore_downloads());
        }
        if matches!(app.rt, RtState::Missing) && app.settings.auto_runtime && shot.is_none() {
            tasks.push(app.start_install());
        }
        for s in app.store.mcp_servers().into_iter().filter(|s| s.enabled) {
            app.mcp_busy.insert(s.id.clone());
            let id = s.id.clone();
            tasks.push(Task::perform(mcp::connect(s), move |r| Msg::McpDone(id.clone(), r)));
        }
        // once: fetch the vision files for models downloaded before they came along by themselves
        if app.store.kv_get("mmproj_backfill").is_none() && std::env::var_os("NIGHTPERCH_HOME").is_none() {
            tasks.push(Task::perform(hf::missing_projectors(), Msg::Projectors));
        }
        tasks.extend(preview::arrange(&mut app));
        (app, Task::batch(tasks))
    }

    pub fn subscription(&self) -> Subscription<Msg> {
        let mut s = vec![
            window::close_requests().map(Msg::CloseWindow),
            crate::tray::subscription(),
            crate::voice::subscription(),
            crate::overlay::subscription(),
            crate::desk::win::subscription(),
        ];
        if self.hud_lingering() || (self.talk.acting && self.talk.on_screen) {
            s.push(iced::time::every(Duration::from_millis(500)).map(|_| Msg::Tick));
        }
        s.push(iced::event::listen_with(|e, _, id| match e {
            iced::Event::Mouse(iced::mouse::Event::CursorMoved { position }) => {
                if !crate::desk::float::is_float(id) {
                    crate::menu::track_cursor(position);
                }
                None
            }
            iced::Event::Keyboard(iced::keyboard::Event::KeyPressed {
                key: iced::keyboard::Key::Named(iced::keyboard::key::Named::Escape),
                ..
            }) => Some(Msg::Escape(id)),
            // Ctrl and a number picks an action in the highlight panel
            iced::Event::Keyboard(iced::keyboard::Event::KeyPressed {
                key: iced::keyboard::Key::Character(c),
                modifiers,
                ..
            }) if modifiers.control() && crate::desk::float::is_float(id) => c
                .parse()
                .ok()
                .filter(|n| (1..=9).contains(n))
                .map(|n| Msg::Desk(crate::desk::Act::Highlight(crate::desk::highlight::Act::Number(n)))),
            _ => None,
        }));
        // the composer rises while it has the keyboard; clicks and keys are what move that
        s.push(iced::event::listen_with(|e, _, _| {
            use iced::keyboard::{key::Named, Event as K, Key};
            matches!(
                e,
                iced::Event::Mouse(iced::mouse::Event::ButtonReleased(_))
                    | iced::Event::Keyboard(K::KeyPressed { key: Key::Named(Named::Escape | Named::Tab), .. })
            )
            .then_some(Msg::FocusCheck)
        }));
        // a workspace being dragged is let go wherever the pointer is
        if self.ws_drag.is_some() {
            s.push(iced::event::listen_with(|e, _, _| {
                matches!(e, iced::Event::Mouse(iced::mouse::Event::ButtonReleased(iced::mouse::Button::Left)))
                    .then_some(Msg::Side(crate::side::Act::DragEnd))
            }));
        }
        s.push(window::events().filter_map(|(id, e)| {
            matches!(e, window::Event::FileDropped(_) | window::Event::Focused | window::Event::Unfocused)
                .then_some(Msg::Win(id, e))
        }));
        // transitions run at the display's rate; the slow-moving art and spinners need far less
        if self.hidden && self.desk.float.is_none() {
        } else if self.splash.is_some() || self.anims.active() || self.jump.is_some() {
            s.push(window::frames().map(Msg::Frame));
        } else if self.screen == Screen::Live {
            s.push(iced::time::every(Duration::from_millis(40)).map(Msg::Frame));
        } else if self.busy() || self.loading_any() {
            s.push(iced::time::every(Duration::from_millis(if self.focused { 45 } else { 100 })).map(Msg::Frame));
        }
        if self.eng.is_some()
            && (self.screen == Screen::Models
                || self.eng_tab
                || self.eng_dls.iter().any(|d| !d.finished && d.failed.is_none())
                || self.eng_loading.is_some()
                || self.eng_warm > 0)
        {
            s.push(iced::time::every(Duration::from_millis(1500)).map(|_| Msg::EngPoll));
        }
        if self.eng.is_some() {
            s.push(iced::time::every(Duration::from_secs(30)).map(|_| Msg::EngIdle));
        }
        if self.settings.monitor && !self.hidden {
            s.push(iced::time::every(Duration::from_millis(2000)).map(|_| Msg::SampleUsage));
        }
        let studio_shown = matches!(self.screen, Screen::Studio | Screen::Gallery) && !self.hidden;
        s.push(self.studio.subscription(studio_shown).map(Msg::Og));
        if self.shelf.waiting() {
            s.push(iced::time::every(Duration::from_millis(700)).map(|_| Msg::Shelf(crate::shelf::Act::Poll)));
        }
        if self.shelf.moving() && !self.hidden {
            s.push(iced::time::every(Duration::from_millis(33)).map(|_| Msg::Shelf(crate::shelf::Act::Anim)));
        }
        if self.feat.jobs.iter().any(|j| j.enabled) {
            s.push(iced::time::every(Duration::from_secs(20)).map(|_| Msg::Feat(crate::feat::Act::Tick)));
        }
        if self.toast.is_some() {
            s.push(iced::time::every(Duration::from_millis(400)).map(|_| Msg::Tick));
        }
        Subscription::batch(s)
    }

    /// Keep toggle-switch animations in sync with the real permission state.
    pub(super) fn sync_bars(&mut self) {
        for d in &self.downloads {
            if d.total > 0 {
                self.anims.set(&format!("dl:{}", d.key), d.done as f32 / d.total as f32);
            }
        }
        self.anims.set("rt", self.rt_progress);
        let (_, f, _, act, _) = self.dl_summary_pub();
        if act {
            self.anims.set("dlbar", f);
        }
    }

    /// The main window, ready to be handed to a window task.
    pub(crate) fn main_win(&self) -> Task<Option<window::Id>> {
        Task::done(Some(self.main_id))
    }

    pub(super) fn hide_window(&mut self) -> Task<Msg> {
        self.hidden = true;
        self.focused = false;
        self.menu = None;
        // no open microphone behind a window that isn't there
        if self.talk.on && !self.talk.acting {
            self.end_talk();
            self.go(Screen::Chat);
        }
        self.main_win().and_then(|id| window::set_mode(id, window::Mode::Hidden))
    }

    /// Bring the window to the front with the message box ready for typing.
    pub(crate) fn show_window(&mut self) -> Task<Msg> {
        self.hidden = false;
        self.focused = true;
        self.talk.away = false;
        self.talk.hands_free = false;
        let chat = matches!(self.screen, Screen::Chat | Screen::Board);
        let maximized = self.maximized;
        let show = self.main_win().and_then(move |id| {
            Task::batch([
                window::set_mode(id, window::Mode::Windowed),
                window::minimize(id, false),
                if maximized { window::maximize(id, true) } else { Task::none() },
                window::gain_focus(id),
            ])
        });
        if chat {
            Task::batch([show, iced::widget::operation::focus(COMPOSER)])
        } else {
            show
        }
    }

    /// Closed to the tray with nothing left to do: give the model's memory back. The next
    /// message loads it again.
    pub(super) fn rest_in_tray(&mut self) -> Task<Msg> {
        // the desktop features need the model while the window is away
        let lent = self.desk.float.is_some()
            || self.desk.dictate.phase != crate::desk::dictate::Phase::Idle
            || self.settings.desk.highlight.on
            || (self.settings.desk.complete.on && self.settings.desk.complete.tier == 0);
        let idle = self.hidden && !self.working() && !self.talk.on && !lent;
        crate::neural::rest(idle);
        if idle {
            crate::enhance::stop();
        } else {
            crate::enhance::stop_if_idle();
        }
        if !idle || self.eng_loading.is_some() || matches!(self.server, Server::Starting(_)) {
            return Task::none();
        }
        // a model served by someone else's endpoint is not ours to unload
        let local = self.port().is_some();
        let ours = self.eng_loaded.take().is_some();
        if !local && !ours {
            return Task::none();
        }
        if local || self.selected_eng().is_some() {
            self.server = Server::Off;
        }
        self.loaded_ctx = 0;
        runtime::stop();
        match self.eng.clone().filter(|_| ours) {
            Some(h) => Task::perform(async move { crate::engine::unload(&h).await }, |_| Msg::Noop),
            None => Task::none(),
        }
    }

    pub fn after_update(&mut self) -> Task<Msg> {
        let resting = self.rest_in_tray();
        self.sync_hud();
        // the search engine lives only as long as the turn that is using it
        if !self.working() {
            crate::search::stop();
        }
        // a conversation is its own screen: leaving it ends it
        if self.talk.on && self.screen != Screen::Live {
            self.end_talk();
        }
        if !self.talk.on && self.screen == Screen::Live {
            self.go(Screen::Chat);
        }
        self.wake_sync();
        self.sync_bars();
        // the Models screen and engine downloads need it running
        let engine = if self.eng_installed
            && self.eng_state == EngState::Off
            && (self.screen == Screen::Models
                || self.eng_tab
                || self.downloads.iter().any(|d| d.eng.is_some() && d.err.is_none()))
        {
            self.start_engine()
        } else {
            Task::none()
        };
        let p = self.perms();
        for (k, v) in [
            ("read", p.read),
            ("write", p.write),
            ("shell", p.shell),
            ("browser", p.browser),
            ("computer", p.computer),
            ("mcp", p.mcp),
            ("web", p.web),
            ("approval", p.approval == Approval::Ask),
            ("rambuf", self.settings.ram_buffer),
            ("updates", self.settings.check_updates),
        ] {
            let key = format!("tg:{k}");
            let tv = if v { 1.0 } else { 0.0 };
            if self.anims.has(&key) {
                self.anims.set(&key, tv)
            } else {
                self.anims.snap(&key, tv, tv)
            }
        }
        let c = self.settings.cfg_for(self.cfg_for.as_deref());
        for (k, v) in [("kv_offload", c.kv_offload), ("mmap", c.mmap), ("mlock", c.mlock)] {
            let key = format!("tg:cfg-{k}");
            let tv = if v { 1.0 } else { 0.0 };
            if self.anims.has(&key) {
                self.anims.set(&key, tv)
            } else {
                self.anims.snap(&key, tv, tv)
            }
        }
        Task::batch([resting, engine])
    }
}
