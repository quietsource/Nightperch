//! Puts the app straight into one screen or a sample state, so that it can be looked at while it is being
//! worked on. Debug builds only; a release ignores the `NIGHTPERCH_SCREEN` and `NIGHTPERCH_DEMO_*` variables.
use super::*;

/// The screen asked for, if any.
pub(super) fn screen() -> Option<String> {
    std::env::var("NIGHTPERCH_SCREEN").ok()
}

/// The sample downloads stand in for the saved ones.
pub(super) fn replaces_downloads() -> bool {
    std::env::var("NIGHTPERCH_DEMO_DL").is_ok()
}

pub(super) fn arrange(app: &mut App) -> Vec<Task<Msg>> {
    let mut tasks = vec![];
    let shot = screen();
    if let Ok(s) = std::env::var("NIGHTPERCH_SCREEN") {
        if s != "splash" {
            app.splash = None;
        }
        if let Some(sc) = Screen::ALL.iter().find(|x| x.label().eq_ignore_ascii_case(&s)) {
            app.screen = *sc;
            app.anims.snap("enter", 1.0, 1.0);
        }
        // the studios load their pages when gone to: "studio", or "studio:Models" and the like
        let (screen, page) = s.split_once(':').unwrap_or((&s, ""));
        if screen.eq_ignore_ascii_case("studio") || screen.eq_ignore_ascii_case("gallery") {
            use crate::og::app::{Msg as Og, Screen as Page};
            let to = if screen.eq_ignore_ascii_case("studio") { Screen::Studio } else { Screen::Gallery };
            app.screen = to;
            app.anims.snap("enter", 1.0, 1.0);
            tasks.push(Task::done(Msg::Go(to)));
            let all = [Page::Images, Page::Audio, Page::Video, Page::Model3d, Page::Models, Page::Settings];
            if let Some(p) = all.into_iter().find(|p| p.label().eq_ignore_ascii_case(page)) {
                tasks.push(Task::done(Msg::Og(Og::Page(p, 0))));
            }
        }
        // "compare", or "compare:first,second" to fetch a comparison straight away
        if screen.eq_ignore_ascii_case("compare") {
            use crate::ui_compare::CompareMsg;
            app.screen = Screen::Models;
            app.cmp.open = true;
            app.anims.snap("enter", 1.0, 1.0);
            if let Some((a, b)) = page.split_once(',') {
                let (b, ctx) = b.split_once(',').unwrap_or((b, "3"));
                (app.cmp.a, app.cmp.b, app.cmp.ctx) = (a.into(), b.into(), ctx.parse().unwrap_or(3));
                tasks.push(Task::done(Msg::Compare(CompareMsg::Run)));
            }
        }
        if s == "installed" {
            app.screen = Screen::Models;
            app.installed_tab = true;
            app.installed = hf::installed();
            app.anims.snap("enter", 1.0, 1.0);
        }
        if s == "voice" {
            app.screen = Screen::Settings;
            app.set_tab = 3;
            app.anims.snap("enter", 1.0, 1.0);
        }
        if s == "assistant" {
            app.screen = Screen::Settings;
            app.set_tab = 7;
            app.anims.snap("enter", 1.0, 1.0);
        }
        if s == "highlight" {
            app.screen = Screen::Settings;
            app.set_tab = 5;
            app.anims.snap("enter", 1.0, 1.0);
        }
        if s == "autocomplete" {
            app.screen = Screen::Settings;
            app.set_tab = 6;
            app.anims.snap("enter", 1.0, 1.0);
        }
        if s == "dictation" {
            app.screen = Screen::Settings;
            app.set_tab = 4;
            app.anims.snap("enter", 1.0, 1.0);
        }
        if s == "clone" {
            app.new_ws = Some(crate::newws::Form {
                kind: crate::newws::Kind::Clone,
                parent: dirs::home_dir().unwrap_or_default().join("Nightperch"),
                ..Default::default()
            });
            app.anims.snap("enter", 1.0, 1.0);
        }
        if s == "tools" || s == "general" || s == "chatset" {
            app.screen = Screen::Workspace;
            app.ws_tab = match s.as_str() {
                "tools" => 3,
                "chatset" => 1,
                _ => 0,
            };
            app.anims.snap("enter", 1.0, 1.0);
        }
        if s == "api" {
            app.screen = Screen::Settings;
            app.set_tab = 10;
            app.settings.api =
                crate::apiserver::Config { enabled: true, key: crate::apiserver::new_key(), ..Default::default() };
            app.api_port = app.settings.api.port.to_string();
            tasks.push(app.sync_api_server());
            app.anims.snap("enter", 1.0, 1.0);
        }
        if s == "skills" || s == "providers" {
            app.screen = Screen::Connect;
            app.conn_tab = if s == "skills" { 0 } else { 2 };
            app.anims.snap("enter", 1.0, 1.0);
        }
        if s == "documents" {
            app.screen = Screen::Workspace;
            app.ws_tab = 2;
            app.anims.snap("enter", 1.0, 1.0);
        }
        if s == "engine" {
            app.screen = Screen::Models;
            app.eng_tab = true;
            app.anims.snap("enter", 1.0, 1.0);
        }
        if s == "cfg" {
            app.screen = Screen::Models;
            app.installed_tab = true;
            app.installed = hf::installed();
            if let Some((_, p, _)) = app.installed.first().cloned() {
                let ps = p.to_string_lossy().to_string();
                app.ensure_gguf(&ps);
                app.cfg_for = Some(ps);
                app.anims.snap("sheet", 1.0, 1.0);
            }
        }
    }
    // visual check of the floating windows (test stores only)
    let float_demo = std::env::var("NIGHTPERCH_DEMO_FLOAT").ok().filter(|_| std::env::var("NIGHTPERCH_HOME").is_ok()).map(|k| {
        if k.starts_with("highlight") {
            let h = &mut app.desk.highlight;
            h.text = "The quick brown fox jumps over the lazy dog, and then it sit down for a long rest because it were tired.".into();
            h.editable = true; h.app = "notepad.exe".into(); h.ran = "Fix grammar".into();
            h.result = "The quick brown fox jumps over the lazy dog, and then it sits down for a long rest because it was tired.".into();
            if k == "highlight-list" {
                h.ran.clear();
                h.result.clear();
            }
            app.server = Server::On { port: 0, model: "Demo".into() };
            app.open_float(crate::desk::float::Kind::Highlight, Some((500, 300)))
        } else { app.open_assistant() }
    });
    tasks.extend(float_demo);
    if std::env::var("NIGHTPERCH_DEMO_EP").is_ok() {
        // visual check of the endpoints screen (in memory only, never saved)
        app.screen = Screen::Connect;
        app.conn_tab = 2;
        app.anims.snap("enter", 1.0, 1.0);
        app.settings.endpoints = vec![
            llm::Endpoint {
                id: "d1".into(),
                name: "OpenAI".into(),
                kind: "openai".into(),
                base: "https://api.openai.com/v1".into(),
                key: String::new(),
                models: vec!["gpt-4o".into(), "gpt-4o-mini".into(), "o3-mini".into()],
                ctx: 128000,
            },
            llm::Endpoint {
                id: "d2".into(),
                name: "Anthropic".into(),
                kind: "anthropic".into(),
                base: "https://api.anthropic.com".into(),
                key: String::new(),
                models: vec!["claude-sonnet-4-5".into(), "claude-opus-4-1".into()],
                ctx: 200000,
            },
        ];
        app.settings.active_remote = Some(("d2".into(), "claude-sonnet-4-5".into()));
        app.server = Server::On { port: 0, model: "claude-sonnet-4-5".into() };
        app.loaded_ctx = 200000;
    }
    if std::env::var("NIGHTPERCH_DEMO_POP").is_ok() {
        app.pop = Some(Pop::Shield);
        app.inspector = true;
        app.anims.snap("pop", 1.0, 1.0);
        app.anims.snap("enter", 1.0, 1.0);
    }
    if std::env::var("NIGHTPERCH_DEMO_ON").is_ok() {
        app.server = Server::On { port: 0, model: "Mistral 5 Nano 95B".into() };
        app.loaded_ctx = 131072;
        app.anims.snap("enter", 1.0, 1.0);
        if let Some(id) = app.convs.first().map(|c| c.id.clone()) {
            app.load_conv(&id);
        }
    }
    if let Ok(t) = std::env::var("NIGHTPERCH_DEMO_SLASH") {
        app.composer = text_editor::Content::with_text(&t);
        app.screen = Screen::Chat;
        app.anims.snap("enter", 1.0, 1.0);
    }
    if std::env::var("NIGHTPERCH_DEMO_DL").is_ok() {
        // visual check of the downloads indicator/panel with sample entries (no network)
        let mk = |key: &str,
                  repo: &str,
                  quant: &str,
                  done: u64,
                  total: u64,
                  fin: bool,
                  paused: bool,
                  err: Option<&str>,
                  speed: f32| Download {
            key: key.into(),
            repo: repo.into(),
            quant: quant.into(),
            done,
            total,
            cancel: Arc::new(AtomicBool::new(false)),
            handle: None,
            finished: fin,
            err: err.map(|e| e.to_string()),
            paused,
            files: vec![],
            eng: None,
            speed,
            t_mark: Instant::now(),
            d_mark: 0,
        };
        app.downloads = vec![
            mk("a", "Qwen/Qwen3-8B-GGUF", "Q4_K_M", 2_100_000_000, 5_030_000_000, false, false, None, 31_000_000.0),
            mk("b", "unsloth/gemma-3-4b-it-GGUF", "Q8_0", 1_200_000_000, 4_100_000_000, false, true, None, 0.0),
            mk("c", "ggml-org/tiny-llamas", "Q8_0", 27_000_000, 27_000_000, true, false, None, 0.0),
            mk(
                "d",
                "bartowski/Llama-3.2-3B-Instruct-GGUF",
                "Q6_K",
                0,
                2_600_000_000,
                false,
                false,
                Some("Cancelled"),
                0.0,
            ),
        ];
        app.rt_seen = true;
        app.dl_panel = true;
        app.anims.snap("dlpop", 1.0, 1.0);
    }
    if shot.as_deref() == Some("setup") {
        app.talk.setup = true;
    }
    if shot.as_deref() == Some("update") {
        app.update_found(crate::update::Release { version: "0.2.2".into(), notes: "## Example release\n\n- This is how the notes of a new version appear.\n- **Bold**, lists and [links](https://github.com/quietsource/Nightperch) work.".into(), url: String::new(), size: 152_000_000, sha256: String::new() });
        app.update.open = true;
    }
    if shot.as_deref() == Some("name") {
        app.talk.setup = true;
        app.ask_name();
    }
    if shot.as_deref() == Some("live") {
        app.demo_live();
    }
    if let Some(s @ ("rich" | "proof" | "flight" | "jobs" | "zoom")) = shot.as_deref() {
        app.demo_features(s);
        tasks.push(app.take_diagrams());
    }
    if std::env::var("NIGHTPERCH_DEMO_STREAM").is_ok() && std::env::var_os("NIGHTPERCH_HOME").is_some() {
        tasks.push(app.demo_stream());
    }
    tasks
}

impl App {
    fn demo_stream(&mut self) -> Task<Msg> {
        let cid = self.ensure_conv();
        for (q, a) in [
            ("How do I read a file in Rust?", "Use `std::fs::read_to_string`."),
            ("And write one?", "Use `std::fs::write(path, contents)`."),
            ("Append instead?", "Open it with `OpenOptions::new().append(true)`."),
            ("Show me a small logger with levels", ""),
        ] {
            self.push_msg("user", q);
            if !a.is_empty() {
                self.push_msg("assistant", a);
            }
        }
        self.store.kv_set(&format!("todos:{cid}"), r#"[{"task":"Define the log levels","status":"done"},{"task":"Write the logger","status":"in_progress"},{"task":"Show how to use it","status":"pending"}]"#);
        self.todos = self.read_todos(&cid);
        self.server = Server::On { port: 0, model: "Demo".into() };
        self.loaded_ctx = 65536;
        self.screen = Screen::Chat;
        self.anims.snap("enter", 1.0, 1.0);
        self.cache_last = Some((1065, 1001));
        self.live = Some(Live {
            conv_id: cid,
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
        let reply = "## A small logger\n\nIt has **three levels** and writes to `stderr`:\n\n```rust\n#[derive(Debug, PartialEq, PartialOrd)]\npub enum Level { Info, Warn, Error }\n\npub fn log(min: &Level, level: Level, msg: &str) {\n    if level >= *min {\n        eprintln!(\"[{level:?}] {msg}\");\n    }\n}\n```\n\n- **Info** is for progress.\n- **Warn** is for things you can recover from.\n- **Error** means it failed, and this **bold text is still being typ".to_string();
        // a reply that is mostly tool calls, to watch them being written
        let reply = if std::env::var("NIGHTPERCH_DEMO_TOOL").is_ok() {
            let code: String =
                (1..=40).map(|n| format!("pub fn step_{n}(value: u32) -> u32 {{\\n    value + {n}\\n}}\\n")).collect();
            format!("I'll update the list and write the file.\n<tool_call>{{\"name\":\"todo_write\",\"arguments\":{{\"todos\":[{{\"task\":\"Define the log levels\",\"status\":\"done\"}},{{\"task\":\"Write the logger\",\"status\":\"done\"}},{{\"task\":\"Show how to use it\",\"status\":\"in_progress\"}}]}}}}</tool_call>\n<tool_call>{{\"name\":\"write_file\",\"arguments\":{{\"path\":\"src/steps.rs\",\"content\":\"{code}")
        } else {
            reply
        };
        let chunks: Vec<String> = reply.chars().collect::<Vec<_>>().chunks(3).map(|c| c.iter().collect()).collect();
        let first = self.messages.first().map(|m| m.id).unwrap_or(0);
        let jump = if std::env::var("NIGHTPERCH_DEMO_JUMP").is_ok() {
            Task::perform(async { tokio::time::sleep(Duration::from_secs(9)).await }, move |_| first)
                .then(|id| Task::batch([Task::done(Msg::ScrubHover(id)), Task::done(Msg::Jump(id))]))
        } else {
            Task::none()
        };
        let feed = Task::run(
            iced::stream::channel(8, async move |mut out: futures::channel::mpsc::Sender<LlmEvent>| {
                use futures::SinkExt;
                for i in 0..70 {
                    tokio::time::sleep(Duration::from_millis(40)).await;
                    let _ = out
                        .send(LlmEvent::Reasoning(format!("Thought {i}: weigh the levels and the output format.\n")))
                        .await;
                }
                for c in chunks {
                    tokio::time::sleep(Duration::from_millis(40)).await;
                    let _ = out.send(LlmEvent::Token(c)).await;
                }
                tokio::time::sleep(Duration::from_secs(600)).await;
            }),
            Msg::Llm,
        );
        Task::batch([feed, jump])
    }
}
