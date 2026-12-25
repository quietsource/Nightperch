use crate::ui::COMPOSER;
use crate::anim::Anims;
use crate::hf::{self, Detail, DlEvent, HfModel};
use crate::llm::{self, LlmEvent};
use crate::mcp;
use crate::memory::{self, Report};
use crate::runtime::{self, Hardware, RtEvent, RtInfo};
use crate::cfg::{ModelCfg, LOAD_KEYS};
use crate::gguf::{self, GgufInfo};
use crate::skills;
use crate::store::*;
use crate::tools::{self, Class, ToolCall};
use iced::widget::{markdown, operation, text_editor};
use iced::{task, window, Subscription, Task};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{atomic::{AtomicBool, Ordering}, Arc};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Screen { Board, Chat, Models, Skills, Connect, Memory, Settings, Live }
impl Screen {
    pub const ALL: [Screen; 8] = [Screen::Board, Screen::Chat, Screen::Models, Screen::Skills, Screen::Connect, Screen::Memory, Screen::Settings, Screen::Live];
    pub fn index(self) -> usize { Screen::ALL.iter().position(|s| *s == self).unwrap() }
    pub fn label(self) -> &'static str { match self { Screen::Board => "Spaces", Screen::Chat => "Chat", Screen::Models => "Models", Screen::Skills => "Skills", Screen::Connect => "Connect", Screen::Memory => "Memory", Screen::Settings => "Settings", Screen::Live => "Live" } }
    pub fn icon(self) -> &'static str { match self { Screen::Board => "grid", Screen::Chat => "chat", Screen::Models => "cpu", Screen::Skills => "sparkles", Screen::Connect => "plug", Screen::Memory => "layers", Screen::Settings => "sliders", Screen::Live => "mic" } }
}

pub const ENG_KEY: &str = "nightperch:";
/// Settings key of a Nightperch Engine model (llama.cpp models are keyed by file path).
/// How a model file path is matched against the engine's index.
pub fn path_key(p: &str) -> String { p.replace('\\', "/").to_lowercase() }
pub fn eng_key(id: &str) -> String { format!("{ENG_KEY}{id}") }

#[derive(Clone, Debug)]
pub enum Msg {
    Frame(Instant), Focus(bool), Tick, Hover(String), Unhover(String), Go(Screen), Noop, CloseRequested,
    // spaces & conversations
    NewWorkspace, WorkspacePicked(Option<PathBuf>), RemoveWorkspace(String), NewChat(Option<String>), OpenConv(String), DeleteConv(String), MoveConv(Option<String>),
    ToggleInspector, ToggleThink(i64), Link(markdown::Uri), Suggest(String),
    // chat
    Composer(text_editor::Action), Send, Stop, Llm(LlmEvent), ToolDone(String, Result<String, String>), Approve(bool), Deny,
    // live conversation and the on-screen bar
    Voice(crate::voice::Event), Overlay(crate::overlay::Event), VoiceToggle, VoiceMute, VoiceOutput, VoiceInstall, VoicePick(u8), VoiceSample(u8), VoiceSpeed(f32), LiveControl, LiveAsk, LivePick(Option<crate::live::Pick>), SetMic(String), Projectors(Result<Vec<(String, String, u64)>, String>), SetSpeaker(String), SetupDone, NamePick(String), NameType(String), NameSave, NameSkip, ToggleWake,
    Rich(crate::rich::Act), Feat(crate::feat::Act),
    UpdateFound(Option<crate::update::Release>), UpdateOpen, UpdateClose, UpdateStart, UpdateCancel, Updating(crate::update::Event), ToggleUpdates, LlamaFound(Option<(String, String)>), LlamaOpen, LlamaClose, LlamaStart,
    TogglePerm(&'static str), ToggleApproval, ToggleRamBuffer,
    // runtime & server
    RtInstall, Rt(RtEvent), ServerStarted(Result<u16, String>), LoadModel(PathBuf), Unload,
    // hugging face
    HfQuery(String), HfSearch, HfResults(Result<Vec<HfModel>, String>), HfOpen(String), HfDetail(Result<Detail, String>), HfQuant(String), HfDownload, Dl(String, DlEvent), DlCancel(String), DeleteModel(PathBuf), ModelsTab(bool), HfClose,
    // memory
    MemQuery(String), MemSearch, FactInput(String), AddFact, DelFact(i64),
    // skills
    SkName(String), SkDesc(String), SkIns(text_editor::Action), SkScope, SkSave, SkEdit(String), SkDelete(String), SkToggle(String, bool), SkImport, SkImported(Option<(String, String)>), SkNew,
    SkillFallback(Result<String, String>), Compacted(String, i64, String),
    // mcp
    McpName(String), McpCmd(String), McpArgs(String), McpEnv(String), McpUrl(String), McpTransport(bool), McpPreset(usize), McpAdd, McpToggle(String), McpDelete(String), McpDone(String, Result<usize, String>),
    // settings
    ToggleSidebar, NewBlank, ToggleProjMenu, PickProject(Option<String>), AttachPick(bool), Attach(Vec<PathBuf>), Attached(Vec<Result<crate::attach::Item, String>>), Unattach(usize),
    WinDrag, WinMin, WinMax, WinResize(window::Direction),
    Cfg(&'static str, String), CfgFor(Option<String>), CfgTemplate, CfgReset, ReloadModel, Hardware(Hardware),
    SetBackend(String), SysPrompt(String),
    // popovers, message actions, reasoning
    PickModelsDir, ModelsDirPicked(Option<PathBuf>), ResetModelsDir, RescanModels,
    EngTab(bool), EngStart, EngStarted(Result<(crate::engine::Handle, crate::engine::Hw), String>), EngCatalog(Result<Vec<crate::engine::Rec>, String>), EngPoll, EngPolled(Result<(Vec<crate::engine::Dl>, Vec<String>, Vec<(String, String)>, Option<Vec<crate::engine::EngModel>>), String>), SelectModel(PathBuf), SelectEng(String), DeleteEngModel(String), SetEnginePref(String, String), EngAll(bool), EngDownload(String), EngFiles(Box<crate::engine::Rec>, Result<Vec<crate::hf::EngFile>, String>), EngHandoff(String, Result<(), String>), EngTakeover(String, String, Result<(), String>), EngDlCancel(String), EngDlAck(String), EngUse(String), EngLoaded(String, Result<u32, String>), EngNoop(Result<(), String>),
    OpenEndpoints, ConnTab(bool), EpKind(String), EpName(String), EpBase(String), EpKey(String), EpModelsTxt(String), EpCtx(String), EpPreset(usize), EpAdd, EpDelete(String), EpRefresh(String), EpModels(String, Result<Vec<String>, String>), UseRemote(String, String),
    ToggleDlPanel, DlPause(String), DlResume(String), EngDlPause(String), EngDlResume(String), EngDlResumed(PausedDl, Result<(), String>), EngDlPauseFailed(String, String), EngDlDiscard(String), ClearDlHistory, RtCancel, RtRetry,
    CtxKnown(u32), Built(String, Vec<llm::ChatMsg>, memory::Report), Scanned(Vec<(String, PathBuf, u64)>), Headers(Vec<(String, Option<GgufInfo>)>), ShowEarlier,
    OpenPop(Pop), ClosePop, HoverMsg(i64), UnhoverMsg(i64), CopyText(String), Rewind(i64), Regen(i64), SetReasoning(&'static str), ModelSettings,
    Scrolled(iced::widget::scrollable::Viewport), ThinkScrolled(iced::widget::scrollable::Viewport), Measured(Vec<(i64, f32)>, Option<i64>), ScrubHover(i64), ScrubLeave(i64), Jump(i64),
    Ui(crate::menu::Act), Tray(crate::tray::Event), ToggleTrayClose, SetHotkey(String), Quit,
    CloseSheet, ConnAdd(bool), SetTab(u8), ToggleProj(String), ToggleFullCode, ToggleMonitor, SlashMove(i32), SlashPick(Option<usize>), SlashClose, Usage(crate::monitor::Usage), SampleUsage, HideTodos, FoldTodos,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pop { Shield, Model, Project, Context, Attach }

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Stat { pub tok_s: f32, pub tokens: u32, pub think_secs: f32, /// prompt tokens, and how many of them came from the prompt cache
    #[serde(default)] pub prompt: u32, #[serde(default)] pub cached: u32 }

/// `plain` is the reply as copied: no thinking, no tool-call syntax.
pub struct Rendered { pub think: String, pub segs: Vec<crate::rich::Seg>, pub plain: String }
pub struct Live { pub conv_id: String, pub text: String, pub think: String, pub handle: Option<task::Handle>, pub segs: Vec<crate::rich::Seg>, pub calls: Vec<crate::livecall::LiveCall>, /// files being rewritten, as they were
    pub before: HashMap<String, String>, pub dirty: bool, pub first: Option<Instant>, pub last: Instant, pub ntok: u32, pub think_t0: Option<Instant>, pub think_end: Option<Instant> }
pub struct Download { pub key: String, pub repo: String, pub quant: String, pub done: u64, pub total: u64, pub cancel: Arc<AtomicBool>, pub handle: Option<task::Handle>, pub finished: bool, pub err: Option<String>, pub paused: bool, pub files: Vec<(String, u64)>, /// set for a Nightperch Engine model
    pub eng: Option<Box<EngDl>>, pub speed: f32, pub t_mark: Instant, pub d_mark: u64 }
impl Download {
    /// " · 3m 10s left", once there is a speed to judge by.
    pub fn eta(&self) -> String {
        if self.speed <= 1.0 { return String::new(); }
        let s = (self.total.saturating_sub(self.done) as f32 / self.speed) as u64;
        if s >= 60 { format!(" · {}m {}s left", s / 60, s % 60) } else { format!(" · {s}s left") }
    }
}
/// A Hugging Face download that has not finished, kept so it continues after a restart.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SavedDl { pub repo: String, pub quant: String, pub files: Vec<(String, u64)>, pub total: u64, pub paused: bool, #[serde(default)] pub eng: Option<Box<EngDl>> }
/// A Nightperch Engine model the app is downloading for the engine.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EngDl { pub rec: crate::engine::Rec, pub files: Vec<hf::EngFile> }
/// A paused Nightperch Engine download (the engine keeps its partial files).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PausedDl { pub id: String, pub model: String, pub name: String, pub done: u64, pub total: u64 }
pub enum RtState { Missing, Installing(String), Ready(RtInfo), Failed(String) }
fn short_err(e: &str) -> String { e.lines().next().unwrap_or(e).chars().take(140).collect() }
pub const EP_PRESETS: [(&str, &str, &str); 7] = [
    ("OpenAI", "openai", "https://api.openai.com/v1"), ("Anthropic", "anthropic", "https://api.anthropic.com"), ("OpenRouter", "openai", "https://openrouter.ai/api/v1"), ("Groq", "openai", "https://api.groq.com/openai/v1"),
    ("Ollama", "openai", "http://localhost:11434/v1"), ("LM Studio", "openai", "http://localhost:1234/v1"), ("Custom", "openai", ""),
];
#[derive(Clone, Debug, PartialEq)]
pub enum EngState { Off, Starting, Ready, Failed(String) }
pub enum Server { Off, Starting(String), On { port: u16, model: String }, Failed(String) }
pub type StoredMsg = crate::store::Msg;

pub struct App {
    pub store: Store, pub settings: Settings, pub rich: crate::rich::Rich, pub feat: crate::feat::Features, pub ui_errors: Vec<String>,
    pub screen: Screen, pub anims: Anims, pub hover: HashSet<String>, pub t0: Instant,
    pub workspaces: Vec<Workspace>, pub convs: Vec<Conversation>, pub cur: Option<String>,
    pub messages: Vec<StoredMsg>, pub rendered: HashMap<i64, Rendered>, pub expanded: HashSet<i64>,
    pub composer: text_editor::Content, pub live: Option<Live>, pub report: Option<Report>, pub inspector: bool,
    pub queue: Vec<Result<ToolCall, String>>, pub pending: Option<ToolCall>, pub session_allow: HashSet<&'static str>, pub busy_tool: Option<String>, pub running: Option<ToolCall>, /// lines added and removed by file calls that have no result yet, in order
    pub in_flight: Vec<(u32, u32)>, pub tool_handle: Option<task::Handle>, pub focused: bool, pub rounds: u32,
    pub skill_mode: bool, pub skill_saved: bool, pub resume_after_start: bool, pub compaction: Option<memory::Compaction>,
    pub rt: RtState, pub rt_progress: f32, pub server: Server,
    pub hf_query: String, pub hf_results: Vec<HfModel>, pub hf_loading: bool, pub hf_sel: Option<Detail>, pub hf_quant: Option<String>, pub hf_err: Option<String>, pub hf_opening: Option<String>,
    pub downloads: Vec<Download>, pub installed: Vec<(String, PathBuf, u64)>, pub installed_tab: bool, pub ram: u64,
    pub mem_query: String, pub mem_results: Vec<StoredMsg>, pub fact_input: String,
    pub sk_name: String, pub sk_desc: String, pub sk_ins: text_editor::Content, pub sk_global: bool, pub sk_editing: Option<String>,
    pub mcp_name: String, pub mcp_cmd: String, pub mcp_args: String, pub mcp_env: String, pub mcp_url: String, pub mcp_http: bool, pub mcp_busy: HashSet<String>,
    pub toast: Option<(String, bool, Instant)>,
    pub pop: Option<Pop>, pub eng_state: EngState, pub eng: Option<crate::engine::Handle>, pub eng_paused: Vec<PausedDl>, pub eng_warm: u8, pub eng_models: Vec<crate::engine::EngModel>, pub eng_dismissed: Vec<(String, String)>, pub eng_hw: Option<crate::engine::Hw>, pub eng_recs: Vec<crate::engine::Rec>, pub eng_dls: Vec<crate::engine::Dl>, pub eng_have: HashSet<String>, pub eng_loading: Option<String>, pub eng_loaded: Option<String>, /// engine downloads the app has already tried to take over
    pub eng_taken: HashSet<String>, pub eng_tab: bool, pub eng_polling: bool, pub eng_cataloging: bool, pub eng_local: std::collections::HashMap<String, String>, pub eng_all: bool, pub eng_cat_err: Option<String>,
    pub conn_tab: bool, pub ep_kind: String, pub ep_name: String, pub ep_base: String, pub ep_key: String, pub ep_models: String, pub ep_ctx: String, pub ep_busy: HashSet<String>, pub ep_err: std::collections::HashMap<String, String>,
    pub cache_last: Option<(u32, u32)>, pub prefill: Option<(u32, u32, u32)>, pub cache_total: (u64, u64), pub dl_panel: bool, pub rt_seen: bool, pub rt_handle: Option<task::Handle>, pub loaded_ctx: u32, pub want_scan: bool, pub scan_toast: bool, pub diff_tot: (u32, u32), pub ctx_mark: i64, pub show_all: bool, pub last_parse: Instant, pub hmsg: Option<i64>, pub stats: HashMap<i64, Stat>, pub last_stat: Option<Stat>,
    pub follow: bool, pub think_follow: bool, pub scroll_y: f32, pub scroll_h: f32, pub think_y: f32, pub jump: Option<(f32, f32, Instant)>, pub marks: Vec<(i64, f32)>, pub scrub: Option<i64>, pub scrub_at: Option<i64>, pub last_measure: Instant,
    pub update: crate::update_ui::Update, pub talk: crate::live::Talk, pub sk_open: bool, pub conn_add: Option<bool>, pub set_tab: u8, pub collapsed: HashSet<String>, pub attachments: Vec<crate::attach::Item>, pub slash_sel: usize, pub slash_closed: bool,
    pub todos: Vec<crate::tools::Todo>, pub todos_hidden: bool, pub todos_folded: bool, pub fixups: u8, pub nudges: u8, pub menu: Option<(crate::menu::Target, iced::Point)>, pub dialog: Option<crate::menu::Dialog>, pub hidden: bool, pub tray_told: bool, pub usage: Option<crate::monitor::Usage>,
    pub new_ws: Option<String>, pub proj_menu: bool, pub sidebar_open: bool, pub maximized: bool,
    pub hw: Hardware, pub cfg_for: Option<String>, pub cfg_edit: HashMap<String, String>, pub cfg_dirty: bool, pub gguf: HashMap<String, Option<GgufInfo>>, pub gguf_want: Vec<String>,
}

pub const MCP_PRESETS: [(&str, &str, &str); 5] = [
    ("Blender", "uvx", "mcp-for-blender"),
    ("Filesystem", "npx", "-y @modelcontextprotocol/server-filesystem ."),
    ("Fetch", "uvx", "mcp-server-fetch"),
    ("Memory graph", "npx", "-y @modelcontextprotocol/server-memory"),
    ("Sequential thinking", "npx", "-y @modelcontextprotocol/server-sequential-thinking"),
];

pub const SCROLL: &str = "chat-scroll";
const MAX_CALLS: usize = 8;
const MAX_ROUNDS: u32 = 60;
const MAX_NUDGES: u8 = 3;
/// Context windows from this size up get the full coding method.
const ROOMY_CTX: usize = 12_000;

impl App {
    pub fn boot() -> (App, Task<Msg>) {
        crate::contain::sweep_strays();
        std::thread::spawn(crate::rewind::sweep);
        let store = Store::open().expect("database");
        crate::neural::attach(&store);
        let settings = store.settings();
        let mut app = App {
            settings, rich: Default::default(), feat: Default::default(), ui_errors: vec![], screen: Screen::Board, anims: Anims::default(), hover: HashSet::new(), t0: Instant::now(),
            workspaces: store.workspaces(), convs: store.conversations(), cur: None, messages: vec![], rendered: HashMap::new(), expanded: HashSet::new(),
            composer: text_editor::Content::new(), live: None, report: None, inspector: false,
            queue: vec![], pending: None, session_allow: HashSet::new(), busy_tool: None, running: None, in_flight: vec![], tool_handle: None, focused: true, rounds: 0, skill_mode: false, skill_saved: false, resume_after_start: false, compaction: None,
            rt: match runtime::installed() { Some(i) => RtState::Ready(i), None => RtState::Missing }, rt_progress: 0.0, server: Server::Off,
            hf_query: String::new(), hf_results: vec![], hf_loading: false, hf_sel: None, hf_quant: None, hf_err: None, hf_opening: None,
            downloads: vec![], installed: vec![], installed_tab: false, ram: hf::system_ram(),
            mem_query: String::new(), mem_results: vec![], fact_input: String::new(),
            sk_name: String::new(), sk_desc: String::new(), sk_ins: text_editor::Content::new(), sk_global: true, sk_editing: None,
            mcp_name: String::new(), mcp_cmd: String::new(), mcp_args: String::new(), mcp_env: String::new(), mcp_url: String::new(), mcp_http: false, mcp_busy: HashSet::new(),
            toast: None, pop: None, eng_state: EngState::Off, eng: None, eng_paused: vec![], eng_warm: 0, eng_models: vec![], eng_dismissed: vec![], eng_hw: None, eng_recs: vec![], eng_dls: vec![], eng_have: HashSet::new(), eng_loading: None, eng_loaded: None, eng_taken: HashSet::new(), eng_tab: false, eng_polling: false, eng_cataloging: false, eng_local: Default::default(), eng_all: false, eng_cat_err: None, update: Default::default(),
            conn_tab: false, ep_kind: "openai".into(), ep_name: String::new(), ep_base: String::new(), ep_key: String::new(), ep_models: String::new(), ep_ctx: "128000".into(), ep_busy: HashSet::new(), ep_err: Default::default(),
            cache_last: None, prefill: None, cache_total: (0, 0), dl_panel: false, rt_seen: false, rt_handle: None, loaded_ctx: 0, want_scan: false, scan_toast: false, diff_tot: (0, 0), ctx_mark: 0, show_all: false, last_parse: Instant::now(), hmsg: None, stats: HashMap::new(), last_stat: None, follow: true, think_follow: true, scroll_y: 0.0, scroll_h: 0.0, think_y: 0.0, jump: None, marks: vec![], scrub: None, scrub_at: None, last_measure: Instant::now(), sk_open: false, conn_add: None, set_tab: 0, collapsed: HashSet::new(), attachments: vec![], slash_sel: 0, slash_closed: false, talk: Default::default(), todos: vec![], todos_hidden: false, todos_folded: false, fixups: 0, nudges: 0, menu: None, dialog: None, hidden: false, tray_told: false, usage: None, new_ws: None, proj_menu: false, sidebar_open: true, maximized: false, hw: Hardware::default(), cfg_for: None, cfg_edit: HashMap::new(), cfg_dirty: false, gguf: HashMap::new(), gguf_want: vec![], store,
        };
        app.load_jobs();
        if let Some(r) = app.remote() { app.server = Server::On { port: 0, model: r.model.clone() }; app.loaded_ctx = r.ep.ctx.max(1024); }
        app.anims.snap("enter", 0.0, 1.0);
        app.anims.snap("side", 1.0, 1.0);
        if let Ok(s) = std::env::var("NIGHTPERCH_SCREEN") {
            if let Some(sc) = Screen::ALL.iter().find(|x| x.label().eq_ignore_ascii_case(&s)) { app.screen = *sc; app.anims.snap("enter", 1.0, 1.0); }
            if s == "installed" { app.screen = Screen::Models; app.installed_tab = true; app.installed = hf::installed(); app.anims.snap("enter", 1.0, 1.0); }
            if s == "voice" { app.screen = Screen::Settings; app.set_tab = 3; app.anims.snap("enter", 1.0, 1.0); }
            if s == "engine" { app.screen = Screen::Models; app.eng_tab = true; app.anims.snap("enter", 1.0, 1.0); }
            if s == "cfg" { app.screen = Screen::Models; app.installed_tab = true; app.installed = hf::installed(); if let Some((_, p, _)) = app.installed.first().cloned() { let ps = p.to_string_lossy().to_string(); app.ensure_gguf(&ps); app.cfg_for = Some(ps); app.anims.snap("sheet", 1.0, 1.0); } }
        }
        if std::env::var("NIGHTPERCH_DEMO_EP").is_ok() {
            // visual check of the endpoints screen (in memory only, never saved)
            app.screen = Screen::Connect; app.conn_tab = true; app.anims.snap("enter", 1.0, 1.0);
            app.settings.endpoints = vec![llm::Endpoint { id: "d1".into(), name: "OpenAI".into(), kind: "openai".into(), base: "https://api.openai.com/v1".into(), key: String::new(), models: vec!["gpt-4o".into(), "gpt-4o-mini".into(), "o3-mini".into()], ctx: 128000 }, llm::Endpoint { id: "d2".into(), name: "Anthropic".into(), kind: "anthropic".into(), base: "https://api.anthropic.com".into(), key: String::new(), models: vec!["claude-sonnet-4-5".into(), "claude-opus-4-1".into()], ctx: 200000 }];
            app.settings.active_remote = Some(("d2".into(), "claude-sonnet-4-5".into()));
            app.server = Server::On { port: 0, model: "claude-sonnet-4-5".into() }; app.loaded_ctx = 200000;
        }
        if std::env::var("NIGHTPERCH_DEMO_POP").is_ok() { app.pop = Some(Pop::Shield); app.inspector = true; app.anims.snap("pop", 1.0, 1.0); app.anims.snap("enter", 1.0, 1.0); }
        if std::env::var("NIGHTPERCH_DEMO_ON").is_ok() { app.server = Server::On { port: 0, model: "Mistral 5 Nano 95B".into() }; app.loaded_ctx = 131072; app.anims.snap("enter", 1.0, 1.0); if let Some(id) = app.convs.first().map(|c| c.id.clone()) { app.load_conv(&id); } }
        if let Ok(t) = std::env::var("NIGHTPERCH_DEMO_SLASH") { app.composer = text_editor::Content::with_text(&t); app.screen = Screen::Chat; app.anims.snap("enter", 1.0, 1.0); }
        if std::env::var("NIGHTPERCH_DEMO_DL").is_ok() {
            // visual check of the downloads indicator/panel with sample entries (no network)
            let mk = |key: &str, repo: &str, quant: &str, done: u64, total: u64, fin: bool, paused: bool, err: Option<&str>, speed: f32| Download { key: key.into(), repo: repo.into(), quant: quant.into(), done, total, cancel: Arc::new(AtomicBool::new(false)), handle: None, finished: fin, err: err.map(|e| e.to_string()), paused, files: vec![], eng: None, speed, t_mark: Instant::now(), d_mark: 0 };
            app.downloads = vec![mk("a", "Qwen/Qwen3-8B-GGUF", "Q4_K_M", 2_100_000_000, 5_030_000_000, false, false, None, 31_000_000.0), mk("b", "unsloth/gemma-3-4b-it-GGUF", "Q8_0", 1_200_000_000, 4_100_000_000, false, true, None, 0.0), mk("c", "ggml-org/tiny-llamas", "Q8_0", 27_000_000, 27_000_000, true, false, None, 0.0), mk("d", "bartowski/Llama-3.2-3B-Instruct-GGUF", "Q6_K", 0, 2_600_000_000, false, false, Some("Cancelled"), 0.0)];
            app.rt_seen = true; app.dl_panel = true; app.anims.snap("dlpop", 1.0, 1.0);
        }
        // once: the old defaults cut long code off mid-file and penalised repeated lines
        if app.store.kv_get("cfg_v2").is_none() {
            let s = &mut app.settings;
            for c in std::iter::once(&mut s.cfg).chain(s.model_cfgs.values_mut()) {
                if c.max_tokens == 2048 { c.max_tokens = 8192; }
                if c.repeat_penalty == 1.1 { c.repeat_penalty = 1.05; }
            }
            app.save_settings(); app.store.kv_set("cfg_v2", "1");
        }
        crate::engine::RAM_BUFFER.store(app.settings.ram_buffer, Ordering::SeqCst);
        let eng_boot = crate::engine::installation().is_some();
        if eng_boot { app.eng_state = EngState::Starting; }
        // very first launch: land on the engine's startup checks and recommendations
        if eng_boot && app.store.kv_get("engine_onboarded").is_none() && std::env::var("NIGHTPERCH_SCREEN").is_err() { app.screen = Screen::Models; app.eng_tab = true; app.anims.snap("enter", 1.0, 1.0); }
        let demo = std::env::var("NIGHTPERCH_DEMO_STREAM").ok().filter(|_| std::env::var("NIGHTPERCH_HOME").is_ok()).map(|_| app.demo_stream());
        let mut tasks = vec![Self::scan_task(), Task::perform(async { tokio::task::spawn_blocking(runtime::detect_hardware).await.unwrap_or_default() }, Msg::Hardware)];
        if app.screen == Screen::Models && !app.installed_tab { app.hf_loading = true; tasks.push(Task::perform(hf::search(String::new()), Msg::HfResults)); }
        if let Some(p) = app.settings.active_model.clone() { app.ensure_gguf(&p); }
        crate::tray::start(&app.settings.hotkey);
        crate::update::clean();
        if app.settings.check_updates && crate::update::installed_copy() {
            // said once, so it is never a surprise
            if app.store.kv_get("update_told").is_none() {
                app.store.kv_set("update_told", "1");
                app.toast("Nightperch checks GitHub for new versions of itself and llama.cpp once each time it starts. You can turn that off in Settings.", false);
            }
            tasks.push(Task::perform(crate::update::check(), Msg::UpdateFound));
        }
        // llama.cpp is looked at in the same pass, for copies built from source too
        if let (true, Some(i), Err(_)) = (app.settings.check_updates, runtime::installed(), std::env::var("NIGHTPERCH_SCREEN")) {
            tasks.push(Task::perform(runtime::newer_than(i.tag), Msg::LlamaFound));
        }
        crate::overlay::start();
        app.talk.installed = crate::voice::installed();
        // the wake word has to work from the tray, so an older voice install is brought up to date now
        if crate::voice::outdated() && app.settings.wake_word && !app.settings.assistant_name.is_empty() {
            app.talk.installing = Some((0.0, "updating the voice engine".into()));
            crate::voice::install();
        }
        // once: offer live voice (NIGHTPERCH_SCREEN is for looking at one screen)
        let shot = std::env::var("NIGHTPERCH_SCREEN").ok();
        app.talk.setup = shot.as_deref() == Some("setup") || (shot.is_none() && !app.settings.voice_setup);
        if shot.as_deref() == Some("update") {
            app.update_found(crate::update::Release { version: "0.2.2".into(), notes: "## Example release\n\n- This is how the notes of a new version appear.\n- **Bold**, lists and [links](https://github.com/quietsource/Nightperch) work.".into(), url: String::new(), size: 152_000_000, sha256: String::new() });
            app.update.open = true;
        }
        if shot.as_deref() == Some("llama") { app.llama_found("b13563".into(), "b13708".into()); }
        if shot.as_deref() == Some("name") { app.talk.setup = true; app.ask_name(); }
        if shot.as_deref() == Some("live") { app.demo_live(); }
        if let Some(s @ ("rich" | "proof" | "flight" | "jobs" | "zoom")) = shot.as_deref() { app.demo_features(s); tasks.push(app.take_diagrams()); }
        if eng_boot { tasks.push(Self::engine_task()); }
        if std::env::var("NIGHTPERCH_DEMO_DL").is_err() { tasks.extend(app.restore_downloads()); }
        if matches!(app.rt, RtState::Missing) && app.settings.auto_runtime && demo.is_none() && shot.is_none() { tasks.push(app.start_install()); }
        for s in app.store.mcp_servers().into_iter().filter(|s| s.enabled) {
            app.mcp_busy.insert(s.id.clone());
            let id = s.id.clone();
            tasks.push(Task::perform(mcp::connect(s), move |r| Msg::McpDone(id.clone(), r)));
        }
        // once: fetch the vision files for models downloaded before they came along by themselves
        if app.store.kv_get("mmproj_backfill").is_none() && std::env::var_os("NIGHTPERCH_HOME").is_none() {
            tasks.push(Task::perform(hf::missing_projectors(), Msg::Projectors));
        }
        tasks.extend(demo);
        (app, Task::batch(tasks))
    }

    fn demo_stream(&mut self) -> Task<Msg> {
        let cid = self.ensure_conv();
        for (q, a) in [("How do I read a file in Rust?", "Use `std::fs::read_to_string`."), ("And write one?", "Use `std::fs::write(path, contents)`."), ("Append instead?", "Open it with `OpenOptions::new().append(true)`."), ("Show me a small logger with levels", "")] {
            self.push_msg("user", q);
            if !a.is_empty() { self.push_msg("assistant", a); }
        }
        self.store.kv_set(&format!("todos:{cid}"), r#"[{"task":"Define the log levels","status":"done"},{"task":"Write the logger","status":"in_progress"},{"task":"Show how to use it","status":"pending"}]"#);
        self.todos = self.read_todos(&cid);
        self.server = Server::On { port: 0, model: "Demo".into() }; self.loaded_ctx = 65536;
        self.screen = Screen::Chat; self.anims.snap("enter", 1.0, 1.0);
        self.cache_last = Some((1065, 1001));
        self.live = Some(Live { conv_id: cid, text: String::new(), think: String::new(), handle: None, segs: vec![], calls: vec![], before: HashMap::new(), dirty: false, first: None, last: Instant::now(), ntok: 0, think_t0: None, think_end: None });
        let reply = "## A small logger\n\nIt has **three levels** and writes to `stderr`:\n\n```rust\n#[derive(Debug, PartialEq, PartialOrd)]\npub enum Level { Info, Warn, Error }\n\npub fn log(min: &Level, level: Level, msg: &str) {\n    if level >= *min {\n        eprintln!(\"[{level:?}] {msg}\");\n    }\n}\n```\n\n- **Info** is for progress.\n- **Warn** is for things you can recover from.\n- **Error** means it failed, and this **bold text is still being typ".to_string();
        // a reply that is mostly tool calls, to watch them being written
        let reply = if std::env::var("NIGHTPERCH_DEMO_TOOL").is_ok() {
            let code: String = (1..=40).map(|n| format!("pub fn step_{n}(value: u32) -> u32 {{\\n    value + {n}\\n}}\\n")).collect();
            format!("I'll update the list and write the file.\n<tool_call>{{\"name\":\"todo_write\",\"arguments\":{{\"todos\":[{{\"task\":\"Define the log levels\",\"status\":\"done\"}},{{\"task\":\"Write the logger\",\"status\":\"done\"}},{{\"task\":\"Show how to use it\",\"status\":\"in_progress\"}}]}}}}</tool_call>\n<tool_call>{{\"name\":\"write_file\",\"arguments\":{{\"path\":\"src/steps.rs\",\"content\":\"{code}")
        } else { reply };
        let chunks: Vec<String> = reply.chars().collect::<Vec<_>>().chunks(3).map(|c| c.iter().collect()).collect();
        let first = self.messages.first().map(|m| m.id).unwrap_or(0);
        let jump = if std::env::var("NIGHTPERCH_DEMO_JUMP").is_ok() { Task::perform(async { tokio::time::sleep(Duration::from_secs(9)).await }, move |_| first).then(|id| Task::batch([Task::done(Msg::ScrubHover(id)), Task::done(Msg::Jump(id))])) } else { Task::none() };
        let feed = Task::run(iced::stream::channel(8, async move |mut out: futures::channel::mpsc::Sender<LlmEvent>| {
            use futures::SinkExt;
            for i in 0..70 { tokio::time::sleep(Duration::from_millis(40)).await; let _ = out.send(LlmEvent::Reasoning(format!("Thought {i}: weigh the levels and the output format.\n"))).await; }
            for c in chunks { tokio::time::sleep(Duration::from_millis(40)).await; let _ = out.send(LlmEvent::Token(c)).await; }
            tokio::time::sleep(Duration::from_secs(600)).await;
        }), Msg::Llm);
        Task::batch([feed, jump])
    }

    pub fn hero_visible(&self) -> bool { matches!(self.screen, Screen::Chat | Screen::Board) && self.messages.is_empty() && self.live.is_none() }
    pub fn busy(&self) -> bool {
        self.live.is_some() || self.busy_tool.is_some() || matches!(self.rt, RtState::Installing(_)) || matches!(self.server, Server::Starting(_))
            || self.downloads.iter().any(|d| !d.finished && d.err.is_none()) || self.hf_loading || self.hf_opening.is_some() || !self.mcp_busy.is_empty()
    }
    pub fn subscription(&self) -> Subscription<Msg> {
        let mut s = vec![window::close_requests().map(|_| Msg::CloseRequested), crate::tray::subscription(), crate::voice::subscription(), crate::overlay::subscription()];
        if self.hud_lingering() || (self.talk.acting && self.talk.on_screen) { s.push(iced::time::every(Duration::from_millis(500)).map(|_| Msg::Tick)); }
        s.push(iced::event::listen_with(|e, _, _| match e {
            iced::Event::Mouse(iced::mouse::Event::CursorMoved { position }) => { crate::menu::track_cursor(position); None }
            iced::Event::Keyboard(iced::keyboard::Event::KeyPressed { key: iced::keyboard::Key::Named(iced::keyboard::key::Named::Escape), .. }) => Some(Msg::Ui(crate::menu::Act::Cancel)),
            _ => None,
        }));
        s.push(window::events().filter_map(|(_, e)| match e { window::Event::FileDropped(p) => Some(Msg::Attach(vec![p])), window::Event::Focused => Some(Msg::Focus(true)), window::Event::Unfocused => Some(Msg::Focus(false)), _ => None }));
        // transitions run at the display's rate; the slow-moving art and spinners need far less
        if self.hidden {}
        else if self.anims.active() || self.jump.is_some() { s.push(window::frames().map(Msg::Frame)); }
        else if self.screen == Screen::Live { s.push(iced::time::every(Duration::from_millis(40)).map(Msg::Frame)); }
        else if self.hero_visible() { s.push(iced::time::every(Duration::from_millis(if self.focused { 33 } else { 100 })).map(Msg::Frame)); }
        else if self.busy() || self.loading_any() { s.push(iced::time::every(Duration::from_millis(if self.focused { 45 } else { 100 })).map(Msg::Frame)); }
        if self.eng.is_some() && (self.screen == Screen::Models || self.eng_tab || self.eng_dls.iter().any(|d| !d.finished && d.failed.is_none()) || self.eng_loading.is_some() || self.eng_warm > 0) { s.push(iced::time::every(Duration::from_millis(1500)).map(|_| Msg::EngPoll)); }
        if self.settings.monitor && (self.live.is_some() || self.busy_tool.is_some()) { s.push(iced::time::every(Duration::from_millis(1000)).map(|_| Msg::SampleUsage)); }
        if self.feat.jobs.iter().any(|j| j.enabled) { s.push(iced::time::every(Duration::from_secs(20)).map(|_| Msg::Feat(crate::feat::Act::Tick))); }
        if self.toast.is_some() { s.push(iced::time::every(Duration::from_millis(400)).map(|_| Msg::Tick)); }
        Subscription::batch(s)
    }

    // ---- helpers --------------------------------------------------------
    pub fn cur_conv(&self) -> Option<&Conversation> { self.cur.as_ref().and_then(|id| self.convs.iter().find(|c| &c.id == id)) }
    pub fn cur_ws(&self) -> Option<&Workspace> {
        let id = if self.cur.is_none() { self.new_ws.clone() } else { self.cur_conv().and_then(|c| c.ws_id.clone()) };
        id.and_then(|id| self.workspaces.iter().find(|w| w.id == id))
    }
    pub fn perms(&self) -> Perms {
        let mut p = self.cur_ws().map(|w| w.perms.clone()).unwrap_or_else(|| self.settings.free_perms.clone());
        // working on the PC is what a live conversation is for
        if self.talk.on && self.settings.live_control { p.computer = true; p.browser = true; }
        p
    }
    pub fn port(&self) -> Option<u16> { if let Server::On { port, .. } = self.server { if port != 0 { Some(port) } else { None } } else { None } }
    /// The remote endpoint + model currently selected as the engine, if any.
    pub fn remote(&self) -> Option<llm::Remote> {
        let (eid, model) = self.settings.active_remote.clone()?;
        let ep = if eid == crate::engine::ENGINE_ID {
            let h = self.eng.as_ref()?;
            let ctx = if self.eng_loaded.as_deref() == Some(model.as_str()) && self.loaded_ctx > 0 { self.loaded_ctx } else { self.eng_ctx(&model).unwrap_or(32_768) };
            crate::engine::chat_endpoint(h, ctx)
        } else { self.settings.endpoints.iter().find(|e| e.id == eid)?.clone() };
        let effort = if ep.id == crate::engine::ENGINE_ID { self.engine_effort(&model) } else { self.settings.reasoning.clone() };
        Some(llm::Remote { ep, model, effort })
    }
    /// (reasoning levels without "none", whether it can be switched off) for an engine model.
    fn engine_levels(&self, id: &str) -> (Vec<String>, bool) {
        let all = self.eng_models.iter().find(|m| m.id == id).map(|m| m.efforts.clone()).unwrap_or_default();
        let off = all.iter().any(|e| e == "none");
        (all.into_iter().filter(|e| e != "none").collect(), off)
    }
    /// The saved reasoning setting in the selected engine model's own level names.
    fn engine_effort(&self, id: &str) -> String {
        let (levels, off) = self.engine_levels(id);
        let pick = match self.settings.reasoning.as_str() {
            // thinking out loud takes too long to hold a conversation
            _ if self.talk.on && off => return "off".into(),
            "off" if off => return "off".into(),
            "low" => levels.first(), "medium" => levels.get(levels.len() / 2), "high" => levels.last(),
            _ => None,
        };
        pick.cloned().unwrap_or_else(|| "auto".into())
    }
    /// The reasoning choices (setting key, label) the selected model really supports; empty hides the control.
    pub fn reasoning_choices(&self) -> Vec<(&'static str, &'static str)> {
        const ALL: [(&str, &str); 5] = [("auto", "Auto"), ("off", "Off"), ("low", "Low"), ("medium", "Medium"), ("high", "High")];
        match &self.settings.active_remote {
            Some((e, id)) if e == crate::engine::ENGINE_ID => {
                let (levels, off) = self.engine_levels(id);
                if levels.is_empty() { return vec![]; }
                let mut v = vec![("auto", "Auto")];
                if off { v.push(("off", "Off")); }
                match levels.len() { 1 => v.push(("high", "On")), 2 => v.extend([("low", "Low"), ("high", "High")]), _ => v.extend(&ALL[2..]) }
                v
            }
            Some(_) => ALL.to_vec(),
            None => if self.settings.active_model.as_deref().is_some_and(|m| llm::supports_reasoning(m, &self.settings.think_seen)) { ALL.to_vec() } else { vec![] },
        }
    }
    /// Which of `reasoning_choices` the saved setting lands on for this model.
    pub fn reasoning_selected(&self, choices: &[(&'static str, &'static str)]) -> &'static str {
        let want = self.settings.reasoning.as_str();
        if let Some((k, _)) = choices.iter().find(|(k, _)| *k == want) { return k; }
        if matches!(want, "low" | "medium" | "high") && choices.iter().any(|(k, _)| *k == "high") { return "high"; }
        "auto"
    }
    /// Whichever engine will answer: a remote API model, else the local server when loaded.
    pub fn engine(&self) -> Option<llm::Engine> { if let Some(r) = self.remote() { Some(llm::Engine::Remote(r)) } else { self.port().map(llm::Engine::Local) } }
    pub(crate) fn toast(&mut self, s: impl Into<String>, err: bool) { self.toast = Some((s.into(), err, Instant::now())); self.anims.set("toast", 1.0); }
    pub(crate) fn save_settings(&self) { self.store.save_settings(&self.settings); }
    pub fn scan_task() -> Task<Msg> { Task::perform(async { tokio::task::spawn_blocking(hf::installed).await.unwrap_or_default() }, Msg::Scanned) }
    /// Context window of the loaded model (what the server really allocated), else the configured size.
    pub fn ctx_window(&self) -> usize { (if self.loaded_ctx > 0 { self.loaded_ctx } else { self.active_cfg().ctx_size }) as usize }
    pub fn has_dl_history(&self) -> bool { !self.downloads.is_empty() || !self.eng_dls.is_empty() || !self.eng_paused.is_empty() || self.rt_seen || matches!(self.rt, RtState::Installing(_)) }
    pub fn dl_summary_pub(&self) -> (String, f32, f32, bool, bool) { self.dl_summary() }
    pub fn take_scan(&mut self) -> bool { std::mem::take(&mut self.want_scan) }
    /// Model headers asked for since the last look, to be read away from the UI thread.
    pub fn take_headers(&mut self) -> Task<Msg> {
        if self.gguf_want.is_empty() { return Task::none(); }
        let paths = std::mem::take(&mut self.gguf_want);
        Task::perform(async move { tokio::task::spawn_blocking(move || paths.into_iter().map(|p| { llm::learn_template(&p); let info = gguf::read(std::path::Path::new(&p)); (p, info) }).collect()).await.unwrap_or_default() }, Msg::Headers)
    }
    pub fn recompute_diff(&mut self) {
        let (mut a, mut r) = (0u32, 0u32);
        for m in self.messages.iter().filter(|m| m.role == "tool") { if let Some((x, y)) = tools::parse_diff(&m.content) { a += x; r += y; } }
        self.diff_tot = (a, r);
    }
    /// Real-time context occupancy: the last assembled prompt + everything added since + tokens streaming now.
    pub fn ctx_used(&self) -> usize {
        let base = match &self.report { Some(r) => r.used(), None => 900 };
        let since: usize = self.messages.iter().filter(|m| m.id > self.ctx_mark).map(|m| memory::tok(&m.content)).sum();
        let live = self.live.as_ref().map(|l| l.ntok as usize).unwrap_or(0);
        base + since + live
    }
    pub(crate) fn refresh(&mut self) { self.workspaces = self.store.workspaces(); self.convs = self.store.conversations(); }
    pub(crate) fn scroll_end(&self) -> Task<Msg> { self.follow_scroll() }

    pub(crate) fn render(&mut self, m: &StoredMsg) {
        let (think, vis) = llm::split_think(&m.content);
        let shown = tools::strip_calls(&vis);
        let segs = self.rich.segments(&shown);
        self.rendered.insert(m.id, Rendered { think, segs, plain: shown });
    }
    fn read_todos(&self, cid: &str) -> Vec<crate::tools::Todo> { self.store.kv_get(&format!("todos:{cid}")).and_then(|j| serde_json::from_str(&j).ok()).unwrap_or_default() }
    /// Bring the chat's surfaces up to date with one reply; returns what was wrong in it.
    fn apply_ui(&mut self, id: i64) -> Vec<String> {
        let Some(shown) = self.rendered.get(&id).map(|r| r.plain.clone()) else { return vec![] };
        self.rich.apply(id, &shown)
    }
    pub fn working(&self) -> bool { self.live.is_some() || self.busy_tool.is_some() || self.pending.is_some() }
    /// End whatever the model is doing in the open chat, keeping what it already wrote.
    pub(crate) fn abort_turn(&mut self) {
        if let Some(h) = self.live.as_mut().and_then(|l| l.handle.take()) { h.abort(); }
        if let Some((cid, raw, _)) = self.take_live_raw() {
            if !raw.trim().is_empty() && self.cur.as_deref() == Some(&cid) { self.push_msg("assistant", raw.trim()); self.attach_stat(); }
        }
        if let Some(h) = self.tool_handle.take() { h.abort(); }
        self.in_flight.clear();
        if let Some(c) = self.cur.clone() { self.todos = self.read_todos(&c); }
        let stopped = |name: &str| format!("<tool_result name=\"{name}\" status=\"error\">\nStopped by the user before it finished.\n</tool_result>");
        if let Some(t) = self.busy_tool.take() { let name = t.split(' ').next().unwrap_or("tool").to_string(); self.push_msg("tool", &stopped(&name)); }
        if let Some(c) = self.pending.take() { self.push_msg("tool", &stopped(&c.name)); }
        self.queue.clear(); self.resume_after_start = false; self.compaction = None; self.prefill = None;
        self.end_action();
    }
    fn load_conv(&mut self, id: &str) {
        if self.cur.as_deref() != Some(id) { self.abort_turn(); }
        let same = self.cur.as_deref() == Some(id);
        let kept = if same { self.report.take() } else { None };
        self.cur = Some(id.to_string());
        self.follow = true; self.jump = None; self.scrub = None; self.scrub_at = None; self.marks.clear();
        self.todos = self.read_todos(id); self.todos_hidden = false;
        self.messages = self.store.messages(id);
        self.rendered.clear();
        self.rich.ui.clear(); self.rich.live.clear(); self.rich.viewing = None;
        self.load_ui(id);
        let ms = self.messages.clone();
        self.stats.clear();
        for m in &ms { if m.role == "assistant" { self.render(m); self.apply_ui(m.id); if let Some(st) = self.store.kv_get(&format!("stat:{}", m.id)).and_then(|j| serde_json::from_str::<Stat>(&j).ok()) { self.stats.insert(m.id, st); } } }
        self.report = kept; self.live = None; self.queue.clear(); self.pending = None; self.rounds = 0; self.show_all = false; self.ctx_mark = 0;
        self.recompute_diff();
        self.feat.receipts.clear();
        self.load_rewinds();
        for id in ms.iter().filter(|m| m.role == "assistant").map(|m| m.id) { self.audit(id); }
    }
    pub(crate) fn load_conversation(&mut self, id: &str) { self.load_conv(id) }
    fn attach_stat(&mut self) {
        if let (Some(st), Some(m)) = (self.last_stat.take(), self.messages.last()) {
            if m.role == "assistant" { self.store.kv_set(&format!("stat:{}", m.id), &serde_json::to_string(&st).unwrap_or_default()); self.stats.insert(m.id, st); }
        }
    }
    pub(crate) fn push_msg(&mut self, role: &str, content: &str) {
        if role == "tool" && !self.in_flight.is_empty() && ["write_file", "edit_file"].iter().any(|n| content.starts_with(&format!("<tool_result name=\"{n}\""))) { self.in_flight.remove(0); }
        let Some(c) = self.cur.clone() else { return };
        let m = self.store.add_message(&c, role, content);
        let id = m.id;
        if role == "assistant" { self.render(&m); }
        self.messages.push(m);
        if role == "assistant" { self.ui_errors = self.apply_ui(id); self.audit(id); }
        if role == "tool" { self.recompute_diff(); }
    }
    pub(crate) fn go(&mut self, s: Screen) {
        self.pop = None; self.proj_menu = false; self.inspector = false; self.sk_open = false; self.conn_add = None;
        if self.screen != s { self.screen = s; self.anims.snap("enter", 0.0, 1.0); }
        self.anims.set("nav", s.index() as f32);
        let keys: Vec<String> = self.hover.drain().collect();
        for k in keys { self.anims.set(&format!("h:{k}"), 0.0); }
    }
    /// The GGUF file on this PC behind an engine model id, if that model is one of the user's own files.
    pub fn local_file(&self, id: &str) -> Option<String> {
        self.installed.iter().map(|(_, p, _)| p.to_string_lossy().to_string()).find(|p| self.eng_local.get(&path_key(p)).is_some_and(|x| x == id))
    }
    /// Settings key of an engine model. A local file keeps the key it has under llama.cpp, so switching engines keeps its settings.
    pub fn eng_cfg_key(&self, id: &str) -> String { self.local_file(id).unwrap_or_else(|| eng_key(id)) }
    /// Settings saved under a local model's engine id (from when it showed as a second model) move onto its file.
    fn merge_model_cfgs(&mut self) {
        let ids: Vec<String> = self.eng_local.values().cloned().collect();
        let mut changed = false;
        for id in ids {
            let Some(path) = self.local_file(&id) else { continue };
            let Some(old) = self.settings.model_cfgs.remove(&eng_key(&id)) else { continue };
            changed = true;
            match self.settings.model_cfgs.get_mut(&path) {
                Some(c) => if old.eng_ctx > 0 { c.eng_ctx = old.eng_ctx; },
                None => { self.settings.model_cfgs.insert(path, old); }
            }
        }
        if changed { self.save_settings(); }
    }
    /// Whether this local file is the selected model, on either engine.
    pub fn is_selected(&self, path: &str) -> bool {
        match self.selected_eng() {
            Some(id) => self.eng_local.get(&path_key(path)).is_some_and(|x| x == id),
            None => self.settings.active_remote.is_none() && self.settings.active_model.as_deref() == Some(path),
        }
    }
    pub fn eng_name(&self, id: &str) -> String {
        if let Some((name, _, _)) = self.installed.iter().find(|(_, p, _)| self.eng_local.get(&path_key(&p.to_string_lossy())).is_some_and(|x| x == id)) { return crate::hf::pretty(name).0; }
        self.eng_models.iter().find(|m| m.id == id).map(|m| m.name.clone())
            .or_else(|| self.eng_recs.iter().find(|r| r.id == id).map(|r| format!("{} {}", r.name, r.variant).trim().to_string()))
            .unwrap_or_else(|| crate::hf::pretty(id).0)
    }
    fn eng_ctx(&self, id: &str) -> Option<u32> {
        // the user's own setting, else the recommendation
        let key = self.eng_cfg_key(id);
        let mine = self.settings.cfg_for(Some(&key)).eng_ctx;
        if mine >= 2048 { return Some(mine); }
        // a context length set for this file under llama.cpp carries over
        if self.local_file(id).is_some() { if let Some(c) = self.settings.model_cfgs.get(&key) { return Some(c.ctx_size).filter(|c| *c >= 2048); } }
        self.eng_recs.iter().find(|r| r.id == id).map(|r| r.rec_ctx).filter(|c| *c >= 2048)
    }
    /// The engine model the composer has selected, if the engine is the runtime in use.
    pub fn selected_eng(&self) -> Option<&str> { self.settings.active_remote.as_ref().filter(|(e, _)| e == crate::engine::ENGINE_ID).map(|(_, m)| m.as_str()) }
    /// The settings key of whichever local model is selected.
    pub fn cfg_key(&self) -> Option<String> { self.selected_eng().map(|id| self.eng_cfg_key(id)).or_else(|| self.settings.active_model.clone()) }
    /// Which engine runs a local GGUF: the saved choice, else the Nightperch Engine when it can serve the file, else llama.cpp.
    pub fn engine_for(&self, path: &str) -> &'static str {
        let key = path_key(path);
        let can = self.eng.is_some() && self.eng_local.contains_key(&key);
        match self.settings.engine_pref.get(path).map(|s| s.as_str()) { Some("llama") => "llama", Some("nightperch") if can => "nightperch", _ => if can { "nightperch" } else { "llama" } }
    }
    fn engine_task() -> Task<Msg> {
        Task::perform(async {
            let h = tokio::task::spawn_blocking(crate::engine::start_blocking).await.map_err(|e| e.to_string())??;
            let _ = crate::engine::ensure_root(&h).await;
            let hw = crate::engine::hardware(&h).await.unwrap_or_default();
            Ok((h, hw))
        }, Msg::EngStarted)
    }
    fn engine_catalog_task(&mut self) -> Task<Msg> {
        if self.eng_cataloging { return Task::none(); }
        let Some(h) = self.eng.clone() else { return Task::none() };
        self.eng_cataloging = true;
        Task::perform(async move { crate::engine::catalog(&h).await }, Msg::EngCatalog)
    }
    fn run_hf(key: &str, repo: &str, files: Vec<(String, u64)>) -> (Task<Msg>, task::Handle, Arc<AtomicBool>) {
        let cancel = Arc::new(AtomicBool::new(false));
        let k = key.to_string();
        let (t, h) = Task::run(hf::download(repo.to_string(), files, cancel.clone()), move |e| Msg::Dl(k.clone(), e)).abortable();
        (t, h, cancel)
    }
    fn run_engine(key: &str, files: Vec<hf::EngFile>) -> (Task<Msg>, task::Handle, Arc<AtomicBool>) {
        let cancel = Arc::new(AtomicBool::new(false));
        let k = key.to_string();
        let (t, h) = Task::run(hf::engine_download(files, cancel.clone()), move |e| Msg::Dl(k.clone(), e)).abortable();
        (t, h, cancel)
    }
    /// Give the engine a model whose files have arrived: it checks them and takes it into its library.
    fn handoff_task(&self, key: &str) -> Task<Msg> {
        let (Some(h), Some(e)) = (self.eng.clone(), self.downloads.iter().find(|d| d.key == key && d.finished && d.err.is_none()).and_then(|d| d.eng.clone())) else { return Task::none() };
        let k = key.to_string();
        Task::perform(async move { crate::engine::download_model(&h, &e.rec).await }, move |r| Msg::EngHandoff(k.clone(), r))
    }
    fn save_downloads(&self) {
        // an engine model stays listed until the engine has it, however far it got
        let open: Vec<SavedDl> = self.downloads.iter().filter(|d| (!d.finished || d.eng.is_some()) && d.err.as_deref() != Some("Cancelled"))
            .map(|d| SavedDl { repo: d.repo.clone(), quant: d.quant.clone(), files: d.files.clone(), total: d.total, paused: d.paused, eng: d.eng.clone() }).collect();
        self.store.kv_set("hf_downloads", &serde_json::to_string(&open).unwrap_or_default());
        self.store.kv_set("eng_paused", &serde_json::to_string(&self.eng_paused).unwrap_or_default());
    }
    /// Reload the download list from the last run; anything that was not paused starts again where it left off.
    fn restore_downloads(&mut self) -> Vec<Task<Msg>> {
        self.eng_models = self.store.kv_get("eng_models").and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default();
        self.eng_local = self.store.kv_get("eng_local").and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default();
        self.eng_dismissed = self.store.kv_get("eng_dismissed").and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default();
        self.eng_paused = self.store.kv_get("eng_paused").and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default();
        let saved: Vec<SavedDl> = self.store.kv_get("hf_downloads").and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default();
        let mut tasks = vec![];
        for s in saved {
            let key = match &s.eng { Some(e) => format!("eng|{}", e.rec.id), None => format!("{}|{}", s.repo, s.quant) };
            let done = match &s.eng { Some(e) => hf::engine_on_disk(&e.files), None => hf::on_disk(&s.repo, &s.files) };
            let (handle, cancel) = if s.paused { (None, Arc::new(AtomicBool::new(false))) } else { let (t, h, c) = match &s.eng { Some(e) => Self::run_engine(&key, e.files.clone()), None => Self::run_hf(&key, &s.repo, s.files.clone()) }; tasks.push(t); (Some(h), c) };
            self.downloads.push(Download { key, repo: s.repo, quant: s.quant, done, total: s.total, cancel, handle, finished: false, err: None, paused: s.paused, files: s.files, eng: s.eng, speed: 0.0, t_mark: Instant::now(), d_mark: done });
        }
        tasks
    }
    fn engine_poll_task(&self) -> Task<Msg> {
        let Some(h) = self.eng.clone() else { return Task::none() };
        Task::perform(async move { let d = crate::engine::downloads(&h).await?; let s = crate::engine::servable(&h).await.unwrap_or_default(); let l = crate::engine::local_models(&h).await.unwrap_or_default(); let m = crate::engine::added_models(&h).await.ok(); Ok((d, s, l, m)) }, Msg::EngPolled)
    }
    pub(crate) fn start_install(&mut self) -> Task<Msg> {
        self.rt = RtState::Installing("Preparing".into()); self.rt_progress = 0.0; self.rt_seen = true;
        let (t, h) = Task::run(runtime::install(self.settings.backend.clone()), Msg::Rt).abortable();
        self.rt_handle = Some(h);
        t
    }
    fn start_server(&mut self, model: PathBuf) -> Task<Msg> {
        let RtState::Ready(info) = &self.rt else { self.toast("The model runtime is still being set up.", true); return Task::none() };
        let name = model.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        self.server = Server::Starting(name);
        let exe = info.exe.clone();
        let path: String = model.to_string_lossy().into();
        let cfg = self.settings.cfg_for(Some(&path));
        self.cfg_dirty = false;
        Task::perform(runtime::start(exe, path, cfg), Msg::ServerStarted)
    }

    // ---- sending / generation ------------------------------------------
    fn ensure_conv(&mut self) -> String {
        if let Some(c) = &self.cur { return c.clone(); }
        let c = self.store.new_conversation(self.new_ws.as_deref());
        self.refresh(); self.load_conv(&c.id); c.id
    }
    /// Send words the user did not type in the box (a button on a surface, a request to fix something),
    /// leaving whatever is in the box alone.
    pub(crate) fn send_text(&mut self, text: &str) -> Task<Msg> {
        if self.working() { self.toast("Wait for the reply to finish first.", true); return Task::none(); }
        self.ensure_conv();
        self.follow = true; self.jump = None; self.scrub_at = None; self.fixups = 0; self.nudges = 0;
        self.rich.viewing = None;
        self.feat.unattended = false;
        self.push_msg("user", text);
        self.skill_mode = false; self.skill_saved = false; self.rounds = 0; self.queue.clear(); self.talk.opened = false;
        self.refresh();
        let t = self.start_generation();
        Task::batch([t, self.scroll_end()])
    }
    pub(crate) fn send(&mut self) -> Task<Msg> {
        let text = self.composer.text().trim().to_string();
        if (text.is_empty() && self.attachments.is_empty()) || self.live.is_some() || self.busy_tool.is_some() || self.pending.is_some() { return Task::none(); }
        if self.local_command(&text) { self.composer = text_editor::Content::new(); return Task::batch([self.take_diagrams()]); }
        self.feat.unattended = false;
        let note = match self.slash_note(&text) { Ok(n) => n, Err(why) => { self.toast(why, true); return Task::none(); } };
        let cid = self.ensure_conv();
        self.composer = text_editor::Content::new();
        self.follow = true; self.jump = None; self.scrub_at = None; self.fixups = 0; self.nudges = 0;
        // a finished list belongs to the previous request
        if !self.todos.is_empty() && self.todos.iter().all(|t| t.status == "done") { self.todos.clear(); self.store.kv_set(&format!("todos:{cid}"), "[]"); }
        let files = std::mem::take(&mut self.attachments);
        self.push_msg("user", &format!("{text}{}{}", crate::attach::encode(&files), note.unwrap_or_default()));
        if self.cur_conv().map(|c| c.title == "New conversation").unwrap_or(false) {
            let t: String = if text.is_empty() { files.first().map(|f| f.name.clone()).unwrap_or_default() } else { text.clone() }.chars().take(44).collect();
            self.store.rename_conversation(&cid, t.trim());
        }
        for f in memory::extract_facts(&text) { self.store.add_fact("global", "", &f); }
        self.skill_mode = skills::wants_skill(&text);
        self.skill_saved = false; self.rounds = 0; self.queue.clear(); self.talk.opened = false;
        self.refresh();
        let t = self.start_generation();
        Task::batch([t, self.scroll_end()])
    }
    fn start_generation(&mut self) -> Task<Msg> {
        if let Some((eid, model)) = self.settings.active_remote.clone() {
            if eid == crate::engine::ENGINE_ID {
                let Some(h) = self.eng.clone() else { self.toast("Nightperch Engine is still starting — try again in a moment.", true); return Task::none() };
                if self.eng_loaded.as_deref() != Some(model.as_str()) {
                    self.resume_after_start = true; self.eng_loading = Some(model.clone());
                    let m = model.clone();
                    return { let ctx = self.eng_ctx(&m); Task::perform(async move { crate::engine::load(&h, &m, ctx).await?; Ok(crate::engine::served_context(&h, &m).await) }, move |r| Msg::EngLoaded(model.clone(), r)) };
                }
            }
        }
        if self.engine().is_some() { return self.generate(); }
        if matches!(self.server, Server::Starting(_)) { self.resume_after_start = true; return Task::none(); }
        match self.settings.active_model.clone().map(PathBuf::from).filter(|p| p.exists()) {
            Some(p) => { self.resume_after_start = true; self.start_server(p) }
            None => { self.toast("Pick a model first — open Models to download one.", true); self.go(Screen::Models); Task::none() }
        }
    }
    fn generate(&mut self) -> Task<Msg> {
        let Some(conv) = self.cur_conv().cloned() else { return Task::none() };
        if self.engine().is_none() { return Task::none(); }
        let ws = self.cur_ws().cloned();
        let perms = self.perms();
        let mut defs = tools::catalog(&perms, ws.is_some());
        if self.talk.on { defs.retain(|d| d.name != "todo_write"); }
        let sk = tools::visible_skills(&self.store, ws.as_ref().map(|w| w.id.as_str()));
        let mut sys = format!("{}\n\nToday is {}.", self.settings.system_prompt, chrono::Local::now().format("%A, %d %B %Y"));
        if let Some(w) = &ws { sys.push_str(&format!("\nYou are working inside the workspace “{}” at {}. File and shell tools are confined to it.", w.name, w.root)); }
        else { sys.push_str("\nThis is a free chat with no workspace attached."); }
        sys.push_str("\n\n"); sys.push_str(&tools::prompt(&defs, &sk));
        if !self.talk.on { sys.push_str("\n## Task list\nFor any job with three or more steps, call todo_write with the plan before starting, and call it again whenever a step starts or finishes.\n"); }
        if ws.is_some() && (perms.read || perms.write || perms.shell) { sys.push('\n'); sys.push_str(&crate::guard::project_prompt(perms.read, perms.write, perms.shell, perms.web, self.ctx_window() >= ROOMY_CTX)); }
        if perms.web { sys.push('\n'); sys.push_str(crate::guard::RESEARCH); sys.push('\n'); }
        if self.settings.full_code { sys.push('\n'); sys.push_str(crate::guard::DIRECTIVE); }
        if perms.computer {
            sys.push_str("\n\n"); sys.push_str(crate::guard::COMPUTER);
            if !self.sees_images() { sys.push_str("\n- You cannot see pictures: work from the control names that look gives you."); }
        }
        if !self.talk.on {
            // small context windows get the short form: the full one costs several hundred tokens
            if self.ctx_window() >= ROOMY_CTX { sys.push_str("\n\n"); sys.push_str(crate::a2ui::PROMPT); }
            sys.push_str("\n\n## Diagrams\nTo draw a diagram (flowchart, sequence, class, state, ER, gantt, pie, mindmap, timeline and every other Mermaid kind), write a ```mermaid fenced block; it is shown as a picture. Put labels containing brackets or punctuation in double quotes.");
        }
        if self.talk.on {
            sys.push_str("\n\n"); sys.push_str(crate::guard::SPOKEN);
            if !self.settings.assistant_name.is_empty() { sys.push_str(&format!("\n- The user has named you {}; answer to it.", self.settings.assistant_name)); }
            if perms.computer { sys.push_str("\n- When asked to do something on the PC, call the tool right away; never just say you will try."); }
        }
        let last_user = self.messages.iter().rev().find(|m| m.role == "user").map(|m| m.content.clone()).unwrap_or_default();
        // a skill called by name is already in the message; matching again would only repeat it
        let auto = if last_user.contains("<nightperch-command>") || last_user.contains(crate::slash::OLD_MARK) { "" } else { crate::slash::visible(&last_user) };
        for k in skills::relevant(&sk, auto) {
            sys.push_str(&format!("\n\n## Skill that applies to this request: {}\n{}\n(Follow it. It was saved earlier so you don't have to rediscover it.)", k.name, k.instructions));
            if self.rounds == 0 { self.store.bump_skill(&k.name); }
        }
        if self.skill_mode && !self.skill_saved { sys.push_str(&skills::creation_directive(&skills::trail(&self.messages))); }
        let cfg = self.active_cfg();
        let (store, convs, wsc, convc, ctx, maxt) = (self.store.clone(), self.convs.clone(), ws.clone(), conv.clone(), self.ctx_window(), (cfg.max_tokens as usize).min(self.ctx_window() / 2));
        let cid = conv.id.clone();
        self.ctx_mark = self.messages.last().map(|m| m.id).unwrap_or(0);
        self.think_follow = true; self.think_y = 0.0;
        self.new_reply();
        self.live = Some(Live { conv_id: conv.id, text: String::new(), think: String::new(), handle: None, segs: vec![], calls: vec![], before: HashMap::new(), dirty: false, first: None, last: Instant::now(), ntok: 0, think_t0: None, think_end: None });
        // memory assembly (DB + embeddings) runs off the UI thread so sending never hitches the window
        Task::perform(async move {
            tokio::task::spawn_blocking(move || memory::build(&store, &convc, wsc.as_ref(), &sys, ctx, maxt, &convs)).await.map_err(|e| e.to_string())
        }, move |r| match r { Ok((m, rep)) => Msg::Built(cid.clone(), m, rep), Err(e) => Msg::Llm(LlmEvent::Error(e)) })
    }
    fn take_live_raw(&mut self) -> Option<(String, String, String)> {
        let live = self.live.take()?;
        let secs = live.first.map(|f| (live.last - f).as_secs_f32()).unwrap_or(0.0).max(0.05);
        let think_secs = match (live.think_t0, live.think_end) { (Some(a), Some(b)) => (b - a).as_secs_f32(), (Some(a), None) => (live.last - a).as_secs_f32(), _ => 0.0 };
        let (prompt, cached) = self.cache_last.unwrap_or((0, 0));
        self.last_stat = Some(Stat { tok_s: if live.ntok > 1 { live.ntok as f32 / secs } else { 0.0 }, tokens: live.ntok, think_secs, prompt, cached });
        if live.think_t0.is_some() { if let Some(m) = self.settings.active_model.clone() { if !self.settings.think_seen.contains(&m) { self.settings.think_seen.push(m); self.save_settings(); } } }
        let mut raw = String::new();
        if !live.think.trim().is_empty() { raw.push_str(&format!("<think>{}</think>\n", live.think.trim())); }
        raw.push_str(&live.text);
        Some((live.conv_id, raw, live.text))
    }
    fn on_done(&mut self) -> Task<Msg> {
        self.speak(true);
        let Some((cid, raw, text)) = self.take_live_raw() else { return Task::none() };
        if raw.trim().is_empty() { self.toast("The model returned an empty reply.", true); return self.finish_turn(); }
        if self.cur.as_deref() == Some(&cid) { self.push_msg("assistant", raw.trim()); self.attach_stat(); }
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
                    self.push_msg("tool", &format!("<tool_result name=\"completeness_check\" status=\"error\">\n{ask}\n</tool_result>"));
                    return Task::batch([self.generate(), self.scroll_end()]);
                }
            }
            // local models often stop partway and announce the rest instead of doing it
            if self.rounds > 0 && self.nudges < MAX_NUDGES && self.cur_ws().is_some() && self.perms().write && self.cur.as_deref() == Some(&cid) && !vis.trim_end().ends_with('?') {
                let open: Vec<&str> = self.todos.iter().filter(|t| t.status != "done").map(|t| t.task.as_str()).collect();
                if !open.is_empty() {
                    let ask = crate::guard::unfinished(&open);
                    self.nudges += 1;
                    self.push_msg("tool", &format!("<tool_result name=\"task_check\" status=\"error\">\n{ask}\n</tool_result>"));
                    return Task::batch([self.generate(), self.scroll_end()]);
                }
            }
            return self.finish_turn();
        }
        let extra = calls.len().saturating_sub(MAX_CALLS);
        self.queue = calls.into_iter().take(MAX_CALLS).collect();
        if extra > 0 { self.queue.push(Err(format!("only the first {MAX_CALLS} tool calls were run; send the other {extra} again"))); }
        self.next_tool()
    }
    fn next_tool(&mut self) -> Task<Msg> {
        if !self.talk.steer.is_empty() {
            let said = std::mem::take(&mut self.talk.steer).join(" ");
            self.queue.clear();
            self.talk.opened = false;
            self.push_msg("user", &said);
            return Task::batch([self.generate(), self.scroll_end()]);
        }
        while !self.queue.is_empty() {
            match self.queue.remove(0) {
                Err(e) => self.push_msg("tool", &format!("<tool_result status=\"error\">\n{e}\n</tool_result>")),
                Ok(mut call) => {
                    let perms = self.perms();
                    if perms.computer { tools::canonical(&mut call); }
                    let defs = tools::catalog(&perms, self.cur_ws().is_some());
                    let Some(def) = defs.iter().find(|d| d.name == call.name) else {
                        let avail = defs.iter().map(|d| d.name.clone()).collect::<Vec<_>>().join(", ");
                        self.push_msg("tool", &format!("<tool_result name=\"{}\" status=\"error\">\nTool not available in this conversation (it may be disabled by the workspace permissions). Available: {avail}\n</tool_result>", call.name));
                        continue;
                    };
                    if let Some(why) = self.settings.full_code.then(|| crate::guard::check_write(&call.name, &call.args)).flatten() {
                        self.push_msg("tool", &format!("<tool_result name=\"{}\" status=\"error\">\n{why}\n</tool_result>", call.name));
                        continue;
                    }
                    let cls = class_key(def.class);
                    // sending, paying and deleting wait for a yes whatever the setting is
                    let hands_free = self.talk.on && !self.settings.live_ask && matches!(def.class, tools::Class::Computer | tools::Class::Browser);
                    if (tools::needs_approval(def, &perms) && !hands_free && !self.session_allow.contains(cls)) || (def.name == "diagram" && !call.args["save_as"].is_null() && perms.approval == Approval::Ask && !self.session_allow.contains("write")) || crate::pc::risk(&call.name, &call.args).is_some() {
                        if self.feat.unattended {
                            self.push_msg("tool", &format!("<tool_result name=\"{}\" status=\"denied\">\nThis is a scheduled run with nobody to approve it, so it was not done. Carry on without it and say what still needs doing.\n</tool_result>", call.name));
                            continue;
                        }
                        self.pending = Some(call); self.anims.snap("approve", 0.0, 1.0);
                        return self.scroll_end();
                    }
                    return self.run_tool(call);
                }
            }
        }
        self.rounds += 1;
        if self.rounds > MAX_ROUNDS { self.toast(format!("Stopped after {MAX_ROUNDS} tool rounds. Say “continue” to carry on."), true); return self.finish_turn(); }
        Task::batch([self.generate(), self.scroll_end()])
    }
    fn run_tool(&mut self, call: ToolCall) -> Task<Msg> {
        self.busy_tool = Some(tools::describe(&call));
        self.running = Some(call.clone());
        let perms = self.perms();
        if let Some(d) = tools::catalog(&perms, self.cur_ws().is_some()).iter().find(|d| d.name == call.name) { self.note_action(d.class); }
        // get out of the way so the work can be watched; the bird moves to the desktop
        let aside = self.step_back();
        let cx = tools::Ctx { root: self.cur_ws().map(|w| PathBuf::from(&w.root)), ws_id: self.cur_ws().map(|w| w.id.clone()), conv_id: self.cur.clone().unwrap_or_default(), store: self.store.clone(), turn: self.turn_id() };
        let name = call.name.clone();
        tools::set_read_budget(self.ctx_window());
        crate::pc::set_vision(self.sees_images());
        let (t, h) = Task::perform(async move { tools::execute(&call, &cx, &perms).await }, move |r| Msg::ToolDone(name.clone(), r)).abortable();
        self.tool_handle = Some(h);
        Task::batch([aside, t])
    }
    fn finish_turn(&mut self) -> Task<Msg> { self.in_flight.clear();
        self.job_done();
        self.live = None;
        // something said during the last action that has not been answered yet
        if !self.talk.steer.is_empty() { self.end_action(); let said = std::mem::take(&mut self.talk.steer).join(" "); return self.send_spoken(said); }
        self.end_action();
        let mut ts = vec![self.scroll_end()];
        self.refresh();
        let Some(engine) = self.engine() else { return Task::batch(ts) };
        let cid = self.cur.clone().unwrap_or_default();
        if self.skill_mode && !self.skill_saved {
            self.skill_mode = false;
            let trail = skills::trail(&self.messages);
            let engine2 = engine.clone();
            ts.push(Task::perform(async move {
                let r = llm::complete_engine(engine2, vec![llm::ChatMsg { role: "system".into(), content: "You output only valid JSON.".into() }, llm::ChatMsg { role: "user".into(), content: skills::extraction_prompt(&trail) }], 1200).await?;
                skills::parse_json_skill(&r).map(|(n, d, i)| format!("{n}\u{1}{d}\u{1}{i}")).ok_or_else(|| "could not distil a skill".to_string())
            }, Msg::SkillFallback));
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

    // ---- update ---------------------------------------------------------
    pub fn update(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            Msg::Frame(now) => {
                self.anims.tick(now);
                self.sync_bars();
                if !self.anims.active() { self.anims.idle_clock(); }
                return Task::batch([self.refresh_live(now), self.step_jump(now)]);
            }
            Msg::Focus(f) => { self.focused = f; if f { self.talk.away = false; } }
            Msg::Tick => {
                self.hud_tick();
                if self.talk.acting { self.sync_hud(); }
                if let Some((_, _, t)) = &self.toast {
                    if t.elapsed() > Duration::from_millis(3800) { self.anims.set("toast", 0.0); }
                    if t.elapsed() > Duration::from_millis(4400) { self.toast = None; }
                }
            }
            Msg::Hover(k) => { self.anims.set(&format!("h:{k}"), 1.0); self.hover.insert(k); }
            Msg::Unhover(k) => { self.anims.set(&format!("h:{k}"), 0.0); self.hover.remove(&k); }
            Msg::Go(s) => {
                self.go(s);
                if s == Screen::Settings || s == Screen::Models { self.cfg_for = None; self.cfg_edit.clear(); }
                if s == Screen::Models { self.hf_sel = None; self.hf_opening = None; }
                if s == Screen::Models {
                    self.want_scan = true;
                    if self.hf_results.is_empty() && !self.hf_loading { self.hf_loading = true; return Task::perform(hf::search(String::new()), Msg::HfResults); }
                }
                if s == Screen::Chat { return self.scroll_end(); }
            }
            Msg::Noop => {}
            Msg::WinDrag => return window::latest().and_then(window::drag),
            Msg::WinMin => return window::latest().and_then(|id| window::minimize(id, true)),
            Msg::WinMax => { self.maximized = !self.maximized; return window::latest().and_then(window::toggle_maximize); }
            Msg::WinResize(d) => return window::latest().and_then(move |id| window::drag_resize(id, d)),
            Msg::CloseRequested => {
                if self.settings.tray_close && crate::tray::available() {
                    if !self.tray_told && self.store.kv_get("tray_told").is_none() { crate::tray::notice(); self.store.kv_set("tray_told", "1"); }
                    self.tray_told = true;
                    return self.hide_window();
                }
                return self.update(Msg::Quit);
            }
            Msg::Quit => {
                // vanish instantly, then tear down off the UI thread and exit hard (never wait on locks or the async runtime)
                crate::tray::remove_icon();
                // exiting closes the job every managed process is in, which ends them all
                std::thread::spawn(|| std::process::exit(0));
                return window::latest().and_then(|id| window::set_mode(id, window::Mode::Hidden));
            }
            Msg::Tray(e) => match e {
                crate::tray::Event::Show => return self.show_window(),
                crate::tray::Event::Voice => return self.call_up(),
                // the shortcut puts the app away again when it is already in front
                crate::tray::Event::Summon => return if self.focused && !self.hidden {
                    if self.settings.tray_close && crate::tray::available() { self.hide_window() } else { self.focused = false; window::latest().and_then(|id| window::minimize(id, true)) }
                } else { self.show_window() },
                crate::tray::Event::NewChat => { let t = self.update(Msg::NewBlank); return Task::batch([t, self.show_window()]); }
                crate::tray::Event::Quit => return self.update(Msg::Quit),
                crate::tray::Event::Hotkey(r) => if let Err(e) = r { self.toast(e, true); },
            },
            Msg::ToggleTrayClose => { self.settings.tray_close = !self.settings.tray_close; self.save_settings(); }
            Msg::SetHotkey(k) => { self.settings.hotkey = k; self.save_settings(); crate::tray::set_hotkey(&self.settings.hotkey); }
            Msg::Ui(a) => return self.on_act(a),
            // ---------------- spaces
            Msg::NewWorkspace => return Task::perform(async { rfd::AsyncFileDialog::new().set_title("Choose a workspace folder").pick_folder().await.map(|f| f.path().to_path_buf()) }, Msg::WorkspacePicked),
            Msg::WorkspacePicked(Some(p)) => {
                let name = p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "Workspace".into());
                let w = self.store.add_workspace(&name, &p.to_string_lossy(), self.workspaces.len() % 8);
                self.refresh();
                self.toast(format!("Space “{}” created — tools are confined to that folder.", w.name), false);
                return self.update(Msg::NewChat(Some(w.id)));
            }
            Msg::WorkspacePicked(None) => {}
            Msg::RemoveWorkspace(id) => { if self.cur_ws().is_some_and(|w| w.id == id) { self.abort_turn(); self.session_allow.clear(); } if self.new_ws.as_deref() == Some(&id) { self.new_ws = None; } self.store.remove_workspace(&id); self.refresh(); self.toast("Space removed. Its chats were kept as free chats.", false); }
            Msg::NewChat(ws) => { if !self.working() { self.cur = None; self.messages.clear(); self.new_ws = ws; self.proj_menu = false; self.report = None; } self.go(Screen::Chat); }
            Msg::NewBlank => { if !self.working() { self.cur = None; self.messages.clear(); self.report = None; } self.go(Screen::Chat); }
            Msg::ToggleSidebar => { self.sidebar_open = !self.sidebar_open; self.anims.set("side", if self.sidebar_open { 1.0 } else { 0.0 }); }
            Msg::ToggleProjMenu => return self.update(Msg::OpenPop(Pop::Project)),
            Msg::OpenPop(p) => { self.pop = if self.pop == Some(p) { None } else { Some(p) }; self.anims.snap("pop", 0.0, 1.0); if self.pop == Some(Pop::Model) { self.want_scan = true; } self.proj_menu = self.pop == Some(Pop::Project); self.inspector = self.pop == Some(Pop::Shield); }
            Msg::PickModelsDir => return Task::perform(async { rfd::AsyncFileDialog::new().set_title("Choose your models folder").pick_folder().await.map(|f| f.path().to_path_buf()) }, Msg::ModelsDirPicked),
            Msg::ModelsDirPicked(Some(p)) => {
                match crate::data::set_models_dir(Some(&p)) {
                    Ok(_) => { self.want_scan = true; self.scan_toast = true; }
                    Err(e) => self.toast(&format!("Couldn't use that folder: {e}"), true),
                }
            }
            Msg::ModelsDirPicked(None) => {}
            Msg::ResetModelsDir => { let _ = crate::data::set_models_dir(None); self.want_scan = true; self.toast("Using the built-in models folder again.", false); }
            Msg::RescanModels => {
                self.want_scan = true; self.scan_toast = true;
                if let Some(h) = self.eng.clone() { self.eng_warm = 8; return Task::perform(async move { crate::engine::refresh_models(&h).await }, |r| match r { Ok(()) => Msg::EngPoll, e => Msg::EngNoop(e) }); }
            }
            Msg::Headers(read) => self.gguf.extend(read),
            // headers are read as soon as models are found, so the picker never waits for one
            Msg::Scanned(v) => { self.installed = v; for (_, p, _) in self.installed.clone() { self.ensure_gguf(&p.to_string_lossy()); } if self.scan_toast { self.scan_toast = false; let n = self.installed.len(); self.toast(&format!("{n} model{} indexed — new downloads go to this folder.", if n == 1 { "" } else { "s" }), false); } }
            Msg::ShowEarlier => self.show_all = true,
            Msg::Built(cid, mut msgs, rep) => {
                let ok = self.live.as_ref().map(|l| l.conv_id == cid && l.handle.is_none()).unwrap_or(false);
                if !ok { return Task::none(); }
                let Some(engine) = self.engine() else { self.live = None; return Task::none() };
                self.compaction = rep.compaction.clone();
                self.cache_last = None; self.prefill = None;
                self.report = Some(rep);
                let cfg = self.active_cfg();
                let mut samp = cfg.sampling();
                // an engine model keeps its own sampler defaults until the user sets some for it
                if self.selected_eng().is_some_and(|m| !self.settings.model_cfgs.contains_key(&self.eng_cfg_key(m))) {
                    if let Some(o) = samp.as_object_mut() { for k in ["top_k", "min_p", "repeat_penalty"] { o.remove(k); } }
                }
                if matches!(engine, llm::Engine::Local(_)) { if let Some(m) = &self.settings.active_model { if llm::supports_reasoning(m, &self.settings.think_seen) { llm::apply_reasoning(&mut samp, if self.talk.on { "off" } else { &self.settings.reasoning }); } } }
                if !self.sees_images() { for m in &mut msgs { m.content = crate::attach::blind(&m.content); } }
                // only the latest screenshots are worth their room
                let mut shots = 0;
                for m in msgs.iter_mut().rev() { if m.content.contains("|screen-") { shots += 1; if shots > 2 { m.content = crate::attach::stale(&m.content); } } }
                let (t, h) = Task::run(llm::stream_engine(engine, msgs, samp), Msg::Llm).abortable();
                if let Some(l) = &mut self.live { l.handle = Some(h); l.last = Instant::now(); }
                return t;
            }
            Msg::ClosePop => { self.pop = None; self.proj_menu = false; self.inspector = false; }
            Msg::Scrolled(v) => return self.on_chat_scroll(v),
            Msg::ThinkScrolled(v) => self.on_think_scroll(v),
            Msg::Measured(marks, to) => self.start_jump(marks, to),
            Msg::ScrubHover(id) => { if self.scrub != Some(id) { self.scrub = Some(id); self.anims.snap("scrub", 0.0, 1.0); } return self.measure(None); }
            Msg::ScrubLeave(id) => { if self.scrub == Some(id) { self.scrub = None; } }
            Msg::Jump(id) => { self.show_all = true; return self.measure(Some(id)); }
            Msg::HoverMsg(id) => self.hmsg = Some(id),
            Msg::UnhoverMsg(id) => { if self.hmsg == Some(id) { self.hmsg = None; } }
            Msg::CopyText(t) => { self.toast("Copied to clipboard.", false); return iced::clipboard::write(t); }
            Msg::SetReasoning(l) => { self.settings.reasoning = l.to_string(); self.save_settings(); }
            Msg::SampleUsage => return Task::perform(crate::monitor::sample(), Msg::Usage),
            Msg::Usage(u) => self.usage = Some(u),
            Msg::HideTodos => self.todos_hidden = true,
            Msg::FoldTodos => self.todos_folded = !self.todos_folded,
            Msg::CloseSheet => { self.sk_open = false; self.conn_add = None; }
            Msg::ConnAdd(api) => { self.conn_add = Some(api); self.anims.snap("sheet", 0.0, 1.0); }
            Msg::SetTab(t) => { self.set_tab = t; self.cfg_for = None; self.cfg_edit.clear(); }
            Msg::ToggleProj(id) => { if !self.collapsed.remove(&id) { self.collapsed.insert(id); } }
            Msg::ToggleFullCode => { self.settings.full_code = !self.settings.full_code; self.save_settings(); }
            Msg::ToggleMonitor => { self.settings.monitor = !self.settings.monitor; self.save_settings(); }
            Msg::ModelSettings => { self.pop = None; if let Some(p) = self.cfg_key() { self.ensure_gguf(&p); self.cfg_for = Some(p); self.cfg_edit.clear(); } self.want_scan = true; self.installed_tab = true; self.eng_tab = false; self.go(Screen::Models); self.anims.snap("sheet", 0.0, 1.0); }
            Msg::Rewind(id) => {
                if self.live.is_some() || self.busy_tool.is_some() { return Task::none(); }
                if let (Some(cid), Some(m)) = (self.cur.clone(), self.messages.iter().find(|m| m.id == id).cloned()) {
                    self.store.delete_from(&cid, id); self.pending = None; self.queue.clear();
                    self.refresh(); self.load_conv(&cid);
                    self.composer = text_editor::Content::with_text(crate::slash::visible(&m.content));
                    self.attachments = crate::attach::parse(&m.content);
                }
            }
            Msg::Regen(id) => {
                if self.live.is_some() || self.busy_tool.is_some() { return Task::none(); }
                if let Some(cid) = self.cur.clone() {
                    self.store.delete_from(&cid, id); self.pending = None; self.queue.clear();
                    self.refresh(); self.load_conv(&cid);
                    self.rounds = 0; self.skill_mode = false;
                    let t = self.start_generation();
                    return Task::batch([t, self.scroll_end()]);
                }
            }
            Msg::PickProject(ws) => { self.proj_menu = false; self.pop = None; if self.cur.is_some() { return self.update(Msg::MoveConv(ws)); } else { self.new_ws = ws; } }
            Msg::AttachPick(folder) => {
                self.pop = None;
                return Task::perform(async move {
                    let d = rfd::AsyncFileDialog::new();
                    if folder { d.set_title("Attach a folder").pick_folder().await.map(|f| vec![f.path().to_path_buf()]) }
                    else { d.set_title("Attach files or images").pick_files().await.map(|v| v.into_iter().map(|f| f.path().to_path_buf()).collect()) }
                }, |p| Msg::Attach(p.unwrap_or_default()));
            }
            Msg::Attach(paths) => {
                if paths.is_empty() { return Task::none(); }
                if self.screen != Screen::Chat { self.go(Screen::Chat); }
                // reading a folder or copying a large image must not stall the window
                return Task::perform(async move { tokio::task::spawn_blocking(move || paths.iter().map(|p| crate::attach::load(p)).collect()).await.unwrap_or_default() }, Msg::Attached);
            }
            Msg::Attached(items) => {
                for r in items {
                    match r {
                        Ok(it) => {
                            if it.is_image() && !self.sees_images() { self.toast("The current model can't see images. Pick a vision model, or it only gets the file name.", true); }
                            self.attachments.push(it);
                        }
                        Err(e) => self.toast(e, true),
                    }
                }
                return iced::widget::operation::focus(COMPOSER);
            }
            Msg::Unattach(i) => { if i < self.attachments.len() { self.attachments.remove(i); } }
            Msg::OpenConv(id) => { self.load_conv(&id); self.go(Screen::Chat); return self.scroll_end(); }
            Msg::DeleteConv(id) => {
                let open = self.cur.as_deref() == Some(&id);
                if open { self.abort_turn(); self.cur = None; self.messages.clear(); self.report = None; }
                self.store.delete_conversation(&id);
                crate::rewind::forget(&id);
                self.refresh(); if open { self.go(Screen::Chat); }
            }
            Msg::MoveConv(ws) => { if let Some(c) = self.cur.clone() { self.store.move_conversation(&c, ws.as_deref()); self.refresh(); self.session_allow.clear(); } }
            Msg::ToggleInspector => return self.update(Msg::OpenPop(Pop::Shield)),
            Msg::ToggleThink(id) => { if !self.expanded.remove(&id) { self.expanded.insert(id); } }
            Msg::Link(u) => {
                let u = u.as_str();
                if ["http://", "https://", "mailto:"].iter().any(|p| u.starts_with(p)) { let _ = crate::contain::open_outside(std::process::Command::new("rundll32").args(["url.dll,FileProtocolHandler", u])); }
                else { self.toast("Only web and mail links can be opened from a reply.", true); }
            }
            Msg::Suggest(s) => { self.composer = text_editor::Content::with_text(&s); }
            // ---------------- chat
            Msg::Composer(a) => {
                let edit = a.is_edit();
                self.composer.perform(a);
                if edit { self.slash_sel = 0; if !self.composer.text().starts_with('/') || self.composer.text().trim() == "/" { self.slash_closed = false; } }
            }
            Msg::SlashMove(d) => { let n = self.slash_items().len() as i32; if n > 0 { self.slash_sel = (self.slash_sel as i32 + d).rem_euclid(n) as usize; } }
            Msg::SlashPick(at) => {
                if let Some(m) = self.slash_pick(at) { return self.update(m); }
                // clicking a row takes the keyboard away from the message box
                return iced::widget::operation::focus(COMPOSER);
            }
            Msg::SlashClose => self.slash_closed = true,
            Msg::Send => return self.send(),
            Msg::Stop => { if self.talk.on { crate::voice::send(serde_json::json!({"cmd": "hush"})); } if self.working() { self.abort_turn(); self.refresh(); return self.scroll_end(); } }
            Msg::Voice(e) => return self.on_voice(e),
            Msg::Overlay(e) => return self.on_overlay(e),
            Msg::VoiceToggle => return self.voice_toggle(),
            Msg::VoiceMute => self.voice_mute(),
            Msg::VoiceOutput => self.voice_output(),
            Msg::VoiceSample(v) => crate::voice::sample(v, self.settings.voice_speed, &self.settings.speaker),
            Msg::LivePick(p) => self.live_pick(p),
            Msg::LiveControl => { self.settings.live_control = !self.settings.live_control; self.save_settings(); }
            Msg::LiveAsk => { self.settings.live_ask = !self.settings.live_ask; self.save_settings(); }
            Msg::SetMic(name) => self.set_mic(name),
            Msg::SetSpeaker(name) => self.set_speaker(name),
            Msg::SetupDone => {
                self.talk.picker = None;
                // the voice is chosen; next comes the name it answers to
                if self.talk.setup && self.talk.installed && !self.talk.naming && !self.settings.name_asked { self.ask_name(); }
                else { self.talk.setup = false; self.settings.voice_setup = true; self.save_settings(); }
            }
            Msg::NamePick(n) => { self.talk.name_pick = n; self.talk.name_typed.clear(); }
            Msg::NameType(v) => self.talk.name_typed = v.chars().filter(|c| c.is_ascii_alphabetic() || *c == ' ' || *c == '\'').take(20).collect(),
            Msg::NameSave => {
                let typed = self.talk.name_typed.trim();
                let chosen = if !typed.is_empty() { typed.to_string() } else if self.talk.naming { self.talk.name_pick.clone() } else { return Task::none() };
                match crate::voice::clean_name(&chosen) {
                    Some(n) => return self.set_name(Some(n)),
                    None => self.toast("Use a name of two letters or more.", true),
                }
            }
            Msg::Rich(a) => return self.rich_act(a),
            Msg::Feat(a) => return self.feat_act(a),
            Msg::UpdateFound(found) => if let Some(r) = found { self.update_found(r); },
            Msg::LlamaFound(found) => if let Some((have, newest)) = found { self.llama_found(have, newest); },
            Msg::LlamaOpen => self.update.llama_open = true,
            Msg::LlamaClose => self.update.llama_open = false,
            Msg::LlamaStart => return self.llama_start(),
            Msg::UpdateOpen => self.update.open = true,
            Msg::UpdateClose => self.update.open = false,
            Msg::UpdateStart => return self.update_start(),
            Msg::UpdateCancel => self.update_cancel(),
            Msg::Updating(e) => return self.updating(e),
            Msg::ToggleUpdates => { self.settings.check_updates = !self.settings.check_updates; self.save_settings(); }
            Msg::NameSkip => return self.set_name(None),
            Msg::ToggleWake => { self.settings.wake_word = !self.settings.wake_word; self.talk.wake_fails = 0; self.save_settings(); }
            Msg::VoiceInstall => { if self.talk.installing.is_none() { self.talk.installing = Some((0.0, "starting".into())); crate::voice::install(); } }
            Msg::VoicePick(v) => { self.settings.voice = v; self.talk.picker = None; self.save_settings(); crate::voice::sample(v, self.settings.voice_speed, &self.settings.speaker); }
            Msg::VoiceSpeed(v) => { self.settings.voice_speed = v; self.save_settings(); crate::voice::sample(self.settings.voice, v, &self.settings.speaker); }
            Msg::Llm(ev) => match ev {
                LlmEvent::Token(t) => { self.prefill = None; if let Some(l) = &mut self.live {
                    let now = Instant::now();
                    if l.first.is_none() { l.first = Some(now); }
                    l.last = now; l.ntok += 1;
                    l.text.push_str(&t); l.dirty = true;
                    if l.think_t0.is_none() && l.text.contains("<think>") { l.think_t0 = Some(now); }
                    if l.think_t0.is_some() && l.think_end.is_none() && (!l.think.is_empty() || l.text.contains("</think>")) { l.think_end = Some(now); }
                } self.speak(false); return self.refresh_live(Instant::now()); }
                LlmEvent::Reasoning(t) => { if let Some(l) = &mut self.live {
                    let now = Instant::now();
                    if l.first.is_none() { l.first = Some(now); }
                    if l.think_t0.is_none() { l.think_t0 = Some(now); }
                    l.last = now; l.ntok += 1;
                    l.think.push_str(&t); l.dirty = true;
                } return self.refresh_live(Instant::now()); }
                LlmEvent::Usage(p, c) => { self.cache_last = Some((p, c)); }
                LlmEvent::Prefill(d, t, c) => { self.prefill = Some((d, t, c)); if self.cache_last.is_none() && t > 0 { self.cache_last = Some((t, c)); } }
                LlmEvent::Done => { self.prefill = None; if let Some((p, c)) = self.cache_last { if p > 0 { self.cache_total.0 += p as u64; self.cache_total.1 += c as u64; } } return self.on_done() }
                LlmEvent::Error(e) => {
                    // keep whatever arrived before it went wrong
                    self.in_flight.clear();
                    if let Some(c) = self.cur.clone() { self.todos = self.read_todos(&c); }
                    if let Some((cid, raw, _)) = self.take_live_raw() { if !raw.trim().is_empty() && self.cur.as_deref() == Some(&cid) { self.push_msg("assistant", raw.trim()); self.attach_stat(); } }
                    self.resume_after_start = false; self.prefill = None; self.toast(e, true);
                    self.end_action();
                }
            },
            Msg::ToolDone(name, r) => {
                if self.busy_tool.take().is_none() { return Task::none(); }
                self.tool_handle = None;
                let (status, body) = match &r { Ok(s) => ("ok", s.clone()), Err(e) => ("error", e.clone()) };
                if name == "todo_write" && r.is_ok() { if let Some(c) = self.cur.clone() { self.todos = self.read_todos(&c); self.todos_hidden = false; } }
                if name == "skill_create" && r.is_ok() { self.skill_saved = true; self.toast("Skill saved to your library.", false); }
                let dattr = tools::parse_diff(&body).map(|(a, r)| format!(" diff=\"+{a} -{r}\"")).unwrap_or_default();
                self.push_msg("tool", &format!("<tool_result name=\"{name}\" status=\"{status}\"{dattr}>\n{body}\n</tool_result>"));
                if name == "schedule_task" { self.load_jobs(); }
                if matches!(name.as_str(), "write_file" | "edit_file" | "diagram" | "run_command") { self.load_rewinds(); }
                return self.next_tool();
            }
            Msg::Approve(always) => {
                if let Some(call) = self.pending.take() {
                    if always {
                        let perms = self.perms();
                        if let Some(d) = tools::catalog(&perms, self.cur_ws().is_some()).iter().find(|d| d.name == call.name) { self.session_allow.insert(class_key(d.class)); }
                    }
                    return self.run_tool(call);
                }
            }
            Msg::Deny => {
                if let Some(c) = self.pending.take() {
                    self.push_msg("tool", &format!("<tool_result name=\"{}\" status=\"denied\">\nThe user denied this action. Do not retry it; ask what they would prefer.\n</tool_result>", c.name));
                    return self.next_tool();
                }
            }
            Msg::TogglePerm(k) => {
                let mut p = self.perms();
                match k { "read" => p.read = !p.read, "write" => p.write = !p.write, "shell" => p.shell = !p.shell, "browser" => p.browser = !p.browser, "computer" => p.computer = !p.computer, "mcp" => p.mcp = !p.mcp, "web" => p.web = !p.web, _ => {} }
                self.set_perms(p);
            }
            Msg::ToggleRamBuffer => {
                self.settings.ram_buffer = !self.settings.ram_buffer; self.save_settings();
                crate::engine::RAM_BUFFER.store(self.settings.ram_buffer, Ordering::SeqCst);
                if let Some(h) = self.eng.clone() { return Task::perform(async move { crate::engine::apply_memory_limits(&h).await }, Msg::EngNoop); }
            }
            Msg::ToggleApproval => { let mut p = self.perms(); p.approval = if p.approval == Approval::Ask { Approval::Auto } else { Approval::Ask }; self.session_allow.clear(); self.set_perms(p); }
            // ---------------- runtime
            Msg::RtInstall => return self.start_install(),
            Msg::Rt(ev) => match ev {
                RtEvent::Stage(s) => self.rt = RtState::Installing(s),
                RtEvent::Progress(p) => self.rt_progress = p,
                RtEvent::Done(i) => { self.rt = RtState::Ready(i); self.rt_progress = 1.0; self.update.llama = None; self.toast("Model runtime installed.", false); }
                // a failed update leaves the build that was there in use
                RtEvent::Error(e) => match runtime::installed() {
                    Some(i) => { self.rt = RtState::Ready(i); self.toast(&format!("llama.cpp was not updated: {e}"), true); }
                    None => self.rt = RtState::Failed(e),
                },
            },
            Msg::ServerStarted(r) => match r {
                Ok(port) => {
                    let name = self.settings.active_model.as_ref().map(|p| PathBuf::from(p).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()).unwrap_or_default();
                    self.server = Server::On { port, model: name };
                    self.loaded_ctx = self.active_cfg().ctx_size;
                    let probe = Task::perform(llm::n_ctx(port), |n| Msg::CtxKnown(n.unwrap_or(0)));
                    if std::mem::take(&mut self.resume_after_start) { return Task::batch([probe, self.generate()]); }
                    return probe;
                }
                Err(e) => { self.server = Server::Failed(e.clone()); self.resume_after_start = false; self.toast(e.lines().next().unwrap_or("server failed").to_string(), true); }
            },
            Msg::LoadModel(p) => {
                let key = p.to_string_lossy().to_string();
                if self.engine_for(&key) == "nightperch" {
                    if let Some(id) = self.eng_local.get(&key.replace('\\', "/").to_lowercase()).cloned() { return self.update(Msg::EngUse(id)); }
                }
                self.pop = None; self.settings.active_remote = None; self.ensure_gguf(&p.to_string_lossy()); self.settings.active_model = Some(p.to_string_lossy().into()); self.save_settings(); return self.start_server(p); }
            Msg::SelectModel(p) => {
                self.talk.picker = None;
                let key = p.to_string_lossy().to_string();
                if self.engine_for(&key) == "nightperch" {
                    if let Some(id) = self.eng_local.get(&key.replace('\\', "/").to_lowercase()).cloned() { return self.update(Msg::SelectEng(id)); }
                }
                self.pop = None;
                if self.settings.active_remote.is_none() && self.settings.active_model.as_deref() == Some(key.as_str()) && matches!(self.server, Server::On { .. }) { return Task::none(); }
                runtime::stop(); self.server = Server::Off; self.loaded_ctx = 0;
                self.ensure_gguf(&key); self.settings.active_remote = None; self.settings.active_model = Some(key); self.save_settings();
            }
            Msg::SelectEng(id) => {
                self.talk.picker = None;
                self.pop = None; runtime::stop(); self.loaded_ctx = 0;
                self.server = if self.eng_loaded.as_deref() == Some(id.as_str()) { Server::On { port: 0, model: self.eng_name(&id) } } else { Server::Off };
                self.settings.active_remote = Some((crate::engine::ENGINE_ID.into(), id)); self.settings.active_model = None; self.save_settings();
            }
            Msg::DeleteEngModel(id) => {
                let Some(h) = self.eng.clone() else { self.toast("The engine is still starting.", true); return Task::none() };
                if self.settings.active_remote.as_ref().map(|(_, m)| *m == id).unwrap_or(false) { self.settings.active_remote = None; self.server = Server::Off; self.eng_loaded = None; self.save_settings(); }
                self.eng_warm = 6;
                return Task::perform(async move { crate::engine::remove_model(&h, &id).await }, Msg::EngNoop);
            }
            Msg::Unload => { runtime::stop(); if let Some(p) = self.selected_eng().and_then(|id| self.local_file(id)) { self.settings.active_model = Some(p); } self.settings.active_remote = None; self.save_settings(); self.server = Server::Off; self.loaded_ctx = 0; self.eng_loaded = None; }
            Msg::CtxKnown(n) => { if n > 0 { self.loaded_ctx = n; } }
            // ---------------- hugging face
            Msg::HfQuery(q) => self.hf_query = q,
            Msg::HfSearch => { self.hf_loading = true; self.hf_err = None; return Task::perform(hf::search(self.hf_query.clone()), Msg::HfResults); }
            Msg::HfResults(r) => {
                self.hf_loading = false;
                match r { Ok(v) => { self.hf_results = v; self.hf_err = None; } Err(e) => self.hf_err = Some(e) }
            }
            Msg::HfOpen(id) => { self.anims.snap("sheet", 0.0, 1.0); self.hf_opening = Some(id.clone()); return Task::perform(hf::detail(id), Msg::HfDetail); }
            Msg::HfClose => { self.anims.set("sheet", 0.0); self.hf_sel = None; self.hf_opening = None; }
            Msg::HfDetail(r) => {
                self.hf_opening = None;
                match r { Ok(d) => { self.hf_quant = hf::recommend(&d.variants, self.ram, self.hw.best_vram_mb() * 1048576); self.hf_sel = Some(d); } Err(e) => { self.hf_err = Some(e); self.anims.set("sheet", 0.0); } }
            }
            Msg::HfQuant(q) => self.hf_quant = Some(q),
            Msg::HfDownload => {
                let (Some(d), Some(q)) = (&self.hf_sel, &self.hf_quant) else { return Task::none() };
                let Some(v) = d.variants.iter().find(|v| &v.quant == q).cloned() else { return Task::none() };
                let key = format!("{}|{}", d.id, q);
                if self.downloads.iter().any(|x| x.key == key && !x.finished && x.err.is_none()) { return Task::none(); }
                self.downloads.retain(|x| x.key != key);
                let cancel = Arc::new(AtomicBool::new(false));
                let k2 = key.clone();
                let (t, h) = Task::run(hf::download(d.id.clone(), v.files.clone(), cancel.clone()), move |e| Msg::Dl(k2.clone(), e)).abortable();
                let (repo, quant) = (d.id.clone(), q.clone());
                self.downloads.push(Download { key, repo: repo.clone(), quant: quant.clone(), done: 0, total: v.size, cancel, handle: Some(h), finished: false, err: None, paused: false, files: v.files.clone(), eng: None, speed: 0.0, t_mark: Instant::now(), d_mark: 0 });
                self.save_downloads();
                self.toast(format!("Downloading {repo} {quant}"), false);
                return t;
            }
            Msg::Projectors(found) => {
                let Ok(found) = found else { return Task::none() }; // offline: ask again next time
                self.store.kv_set("mmproj_backfill", "1");
                let mut tasks = vec![];
                let bytes: u64 = found.iter().map(|f| f.2).sum();
                for (repo, file, size) in found {
                    let key = format!("{repo}#vision");
                    if self.downloads.iter().any(|d| d.key == key) { continue; }
                    let files = vec![(file, size)];
                    let (t, h, cancel) = Self::run_hf(&key, &repo, files.clone());
                    self.downloads.push(Download { key, repo, quant: "vision".into(), done: 0, total: size, cancel, handle: Some(h), finished: false, err: None, paused: false, files, eng: None, speed: 0.0, t_mark: Instant::now(), d_mark: 0 });
                    tasks.push(t);
                }
                if !tasks.is_empty() {
                    self.save_downloads();
                    self.toast(format!("Adding vision to {} of your models ({}), so they can see images and your screen.", tasks.len(), hf::human(bytes)), false);
                }
                return Task::batch(tasks);
            }
            Msg::Dl(key, ev) => {
                let mut done_path: Option<PathBuf> = None;
                if let Some(d) = self.downloads.iter_mut().find(|d| d.key == key) {
                    match ev {
                        DlEvent::Progress { done, total } => {
                            let now = Instant::now();
                            let dt = now.duration_since(d.t_mark).as_secs_f32();
                            if dt >= 0.6 { let inst = done.saturating_sub(d.d_mark) as f32 / dt; d.speed = if d.speed <= 0.0 { inst } else { d.speed * 0.6 + inst * 0.4 }; d.t_mark = now; d.d_mark = done; }
                            d.done = done; if total > 0 { d.total = total; }
                        }
                        DlEvent::Done(p) => { d.finished = true; d.done = d.total; done_path = Some(p); }
                        DlEvent::Error(e) => d.err = Some(e),
                    }
                }
                if self.downloads.iter().any(|d| d.key == key && (d.finished || d.err.is_some())) { self.save_downloads(); }
                if let Some(p) = done_path {
                    if self.downloads.iter().any(|d| d.key == key && d.eng.is_some()) { return self.handoff_task(&key); }
                    if p.to_string_lossy().to_lowercase().contains("mmproj") {
                        // a model already loaded without its eyes starts again with them next time
                        let here = self.settings.active_model.as_deref().is_some_and(|m| std::path::Path::new(m).parent() == p.parent());
                        if here && !self.working() && matches!(self.server, Server::On { .. }) { runtime::stop(); self.server = Server::Off; self.loaded_ctx = 0; }
                        self.want_scan = true;
                        self.toast("Vision added.", false);
                        return Task::none();
                    }
                    if self.settings.active_model.is_none() { self.settings.active_model = Some(p.to_string_lossy().into()); self.save_settings(); }
                    self.want_scan = true;
                    self.toast("Download complete — ready to load.", false);
                }
            }
            Msg::DlCancel(key) => {
                if let Some(d) = self.downloads.iter_mut().find(|d| d.key == key) {
                    d.cancel.store(true, Ordering::Relaxed);
                    if let Some(h) = d.handle.take() { h.abort(); }
                    d.err = Some("Cancelled".into()); d.paused = false; d.speed = 0.0;
                    match &d.eng { Some(e) => hf::engine_discard(&e.files), None => hf::discard(&d.repo, &d.files) }
                }
                self.save_downloads();
            }
            Msg::ConnTab(b) => self.conn_tab = b,
            Msg::SetEnginePref(path, pref) => {
                let selected = self.is_selected(&path);
                self.settings.engine_pref.insert(path.clone(), pref); self.save_settings();
                // the model already in use moves to the engine just chosen
                if selected {
                    runtime::stop(); self.server = Server::Off; self.loaded_ctx = 0; self.eng_loaded = None; self.settings.active_remote = None; self.settings.active_model = None;
                    return self.update(Msg::SelectModel(PathBuf::from(path)));
                }
            }
            Msg::EngAll(b) => self.eng_all = b,
            Msg::EngTab(b) => { self.eng_tab = b; if b { self.screen = Screen::Models; return self.engine_poll_task(); } }
            Msg::EngStart => { self.eng_state = EngState::Starting; return Self::engine_task(); }
            Msg::EngStarted(r) => match r {
                Ok((h, hw)) => { self.eng_warm = 20; self.eng = Some(h); self.eng_hw = Some(hw); self.eng_state = EngState::Ready; let mut tasks = vec![self.engine_token_task(), self.engine_catalog_task(), self.engine_poll_task()]; tasks.extend(self.downloads.iter().filter(|d| d.finished && d.eng.is_some()).map(|d| self.handoff_task(&d.key))); return Task::batch(tasks); }
                Err(e) => self.eng_state = EngState::Failed(e),
            },
            Msg::EngCatalog(r) => { self.eng_cataloging = false; match r {
                Ok(v) => {
                    self.eng_recs = v; self.eng_cat_err = None;
                    // first launch with nothing to run: open the engine's recommendations once
                    if self.store.kv_get("engine_onboarded").is_none() {
                        self.store.kv_set("engine_onboarded", "1");
                        self.toast("Here is what runs best on your PC. Pick one to get started.", false);
                    }
                }
                Err(e) => { self.eng_cat_err = Some(e); }
            } },
            Msg::EngPoll => { self.eng_warm = self.eng_warm.saturating_sub(1); if self.eng_recs.is_empty() { return Task::batch([self.engine_catalog_task(), self.engine_poll_task()]); } return self.engine_poll_task(); }
            Msg::EngPolled(r) => if let Ok((d, have, locals, mine)) = r {
                if let Some(mine) = mine { if mine != self.eng_models {
                    let fresh: Vec<String> = mine.iter().filter(|m| m.problem.is_none() && !self.eng_models.iter().any(|o| o.id == m.id)).map(|m| m.name.clone()).collect();
                    for n in fresh { self.toast(format!("{n} is ready on this PC."), false); }
                    self.eng_models = mine;
                    self.store.kv_set("eng_models", &serde_json::to_string(&self.eng_models).unwrap_or_default());
                } }
                let d: Vec<_> = d.into_iter().filter(|x| !((x.finished || x.failed.is_some()) && self.eng_dismissed.iter().any(|(i, m)| *i == x.id && *m == x.model))).collect();
                let locals: std::collections::HashMap<String, String> = locals.into_iter().collect();
                if !locals.is_empty() && locals != self.eng_local.clone().into_iter().collect() {
                    self.store.kv_set("eng_local", &serde_json::to_string(&locals).unwrap_or_default());
                }
                if !locals.is_empty() { self.eng_local = locals.into_iter().collect(); self.merge_model_cfgs(); }
                let done_now = d.iter().any(|x| x.finished) && !self.eng_dls.iter().all(|x| x.finished == d.iter().find(|y| y.id == x.id).map(|y| y.finished).unwrap_or(x.finished));
                // a newer attempt for a paused model means it is running again; the paused attempt itself is hidden
                let before = self.eng_paused.len();
                self.eng_paused.retain(|p| !d.iter().any(|x| x.model == p.model && x.id != p.id && !x.finished && x.failed.is_none()) && !have.contains(&p.model));
                if before != self.eng_paused.len() { self.save_downloads(); }
                let d: Vec<_> = d.into_iter().filter(|x| !self.eng_paused.iter().any(|p| p.id == x.id && p.model == x.model)).collect();
                self.eng_have = have.into_iter().chain(d.iter().filter(|x| x.finished).map(|x| x.model.clone())).collect(); self.eng_dls = d;
                if done_now { self.eng_warm = 10; self.want_scan = true; }
                // the engine picks unfinished downloads of its own back up after a restart: carry those on here
                let theirs = self.eng_dls.iter().find(|d| d.stage == "Downloading" && d.failed.is_none() && !self.eng_taken.contains(&d.model) && self.eng_recs.iter().any(|r| r.id == d.model)).cloned();
                if let (Some(d), Some(h)) = (theirs, self.eng.clone()) {
                    self.eng_taken.insert(d.model.clone());
                    let name = self.eng_name(&d.model);
                    self.eng_paused.retain(|p| p.model != d.model);
                    self.eng_paused.push(PausedDl { id: d.id.clone(), model: d.model.clone(), name, done: d.done, total: d.total });
                    self.eng_dls.retain(|x| x.id != d.id);
                    self.save_downloads();
                    return Task::perform(async move { let r = crate::engine::pause_download(&h, &d.id).await; if r.is_ok() { tokio::time::sleep(std::time::Duration::from_secs(2)).await; } (d, r) }, |(d, r)| Msg::EngTakeover(d.id, d.model, r));
                }
            },
            Msg::EngDownload(id) => {
                let Some(rec) = self.eng_recs.iter().find(|r| r.id == id).cloned() else { return Task::none() };
                let key = format!("eng|{id}");
                if self.downloads.iter().any(|d| d.key == key && d.err.is_none()) { return Task::none(); }
                self.toast("Starting download…", false);
                let mut want = vec![(rec.repo.clone(), rec.rev.clone(), rec.path.clone())];
                if let Some(p) = &rec.projector { want.push((rec.repo.clone(), rec.rev.clone(), p.clone())); }
                if let Some(d) = &rec.drafter { want.push(d.clone()); }
                return Task::perform(hf::engine_files(want), move |r| Msg::EngFiles(Box::new(rec.clone()), r));
            }
            Msg::EngFiles(rec, r) => {
                let files = match r { Ok(f) => f, Err(e) => { self.toast(short_err(&e), true); return Task::none() } };
                let key = format!("eng|{}", rec.id);
                if self.downloads.iter().any(|d| d.key == key && d.err.is_none()) { return Task::none(); }
                // the engine must not be writing these files while we are
                let busy = self.eng_dls.iter().any(|d| d.model == rec.id && !d.finished && d.failed.is_none() && d.stage != "Paused");
                if busy { return Task::none(); }
                hf::engine_adopt(&files);
                let mut tasks = vec![];
                if let (Some(i), Some(h)) = (self.eng_paused.iter().position(|p| p.model == rec.id), self.eng.clone()) {
                    let p = self.eng_paused.remove(i);
                    tasks.push(Task::perform(async move { crate::engine::cancel_download(&h, &p.id).await }, Msg::EngNoop));
                }
                let total = files.iter().map(|f| f.size).sum();
                let done = hf::engine_on_disk(&files);
                let (t, h, cancel) = Self::run_engine(&key, files.clone());
                tasks.push(t);
                self.downloads.retain(|d| d.key != key);
                self.downloads.push(Download { key, repo: rec.repo.clone(), quant: rec.variant.clone(), done, total, cancel, handle: Some(h), finished: false, err: None, paused: false, files: vec![], eng: Some(Box::new(EngDl { rec: *rec, files })), speed: 0.0, t_mark: Instant::now(), d_mark: done });
                self.save_downloads();
                return Task::batch(tasks);
            }
            Msg::EngTakeover(id, model, r) => {
                if r.is_ok() { return self.update(Msg::EngDownload(model)); }
                // it carries on in the engine, as it was
                self.eng_paused.retain(|p| p.id != id); self.save_downloads();
            }
            Msg::EngHandoff(key, r) => {
                match r {
                    Ok(()) => self.downloads.retain(|d| d.key != key),
                    Err(e) => { let e = short_err(&e); if let Some(d) = self.downloads.iter_mut().find(|d| d.key == key) { d.err = Some(e.clone()); } self.toast(e, true); }
                }
                self.save_downloads(); self.eng_warm = 10;
                return self.engine_poll_task();
            }
            Msg::EngDlCancel(id) => { let Some(h) = self.eng.clone() else { return Task::none() }; return Task::perform(async move { crate::engine::cancel_download(&h, &id).await }, Msg::EngNoop); }
            Msg::EngDlPause(id) => {
                let (Some(h), Some(d)) = (self.eng.clone(), self.eng_dls.iter().find(|d| d.id == id).cloned()) else { return Task::none() };
                let name = self.eng_recs.iter().find(|r| r.id == d.model).map(|r| format!("{} {}", r.name, r.variant)).unwrap_or_else(|| "Model".into());
                self.eng_paused.retain(|p| p.model != d.model);
                self.eng_paused.push(PausedDl { id: id.clone(), model: d.model, name, done: d.done, total: d.total });
                self.eng_dls.retain(|x| x.id != id);
                self.save_downloads();
                return Task::perform(async move { crate::engine::pause_download(&h, &id).await.map_err(|e| (id, e)) }, |r| match r { Ok(()) => Msg::EngPoll, Err((id, e)) => Msg::EngDlPauseFailed(id, e) });
            }
            Msg::EngDlPauseFailed(id, e) => { self.eng_paused.retain(|p| p.id != id); self.save_downloads(); self.toast(short_err(&e), true); return self.engine_poll_task(); }
            Msg::EngDlResume(model) => {
                if self.eng_recs.iter().any(|r| r.id == model) { return self.update(Msg::EngDownload(model)); }
                let Some(h) = self.eng.clone() else { self.toast("The engine is still starting.", true); return Task::none() };
                let Some(i) = self.eng_paused.iter().position(|p| p.model == model) else { return Task::none() };
                let p = self.eng_paused.remove(i);
                self.save_downloads(); self.eng_warm = 8;
                return Task::perform(async move { let r = crate::engine::start_download(&h, &p.model).await; (p, r) }, |(p, r)| Msg::EngDlResumed(p, r));
            }
            Msg::EngDlResumed(p, r) => {
                if let Err(e) = r { self.eng_paused.push(p); self.save_downloads(); self.toast(short_err(&e), true); }
                return self.engine_poll_task();
            }
            Msg::EngDlDiscard(model) => {
                let Some(h) = self.eng.clone() else { self.toast("The engine is still starting.", true); return Task::none() };
                self.eng_paused.retain(|p| p.model != model); self.save_downloads();
                return Task::perform(async move { crate::engine::discard_paused(&h, &model).await }, Msg::EngNoop);
            }
            Msg::EngDlAck(id) => { let Some(h) = self.eng.clone() else { return Task::none() }; return Task::perform(async move { crate::engine::acknowledge(&h, &id).await }, Msg::EngNoop); }
            Msg::EngNoop(r) => if let Err(e) = r { self.toast(short_err(&e), true); },
            Msg::EngUse(id) => {
                let Some(h) = self.eng.clone() else { return Task::none() };
                self.pop = None; self.eng_loading = Some(id.clone());
                let ctx = self.eng_ctx(&id);
                return Task::perform({ let id = id.clone(); async move { crate::engine::load(&h, &id, ctx).await?; Ok(crate::engine::served_context(&h, &id).await) } }, move |r| Msg::EngLoaded(id.clone(), r));
            }
            Msg::EngLoaded(id, r) => {
                self.eng_loading = None;
                match r {
                    Ok(served) => {
                        runtime::stop();
                        let rec = self.eng_recs.iter().find(|x| x.id == id).cloned();
                        let name = self.eng_name(&id);
                        self.settings.active_remote = Some((crate::engine::ENGINE_ID.into(), id.clone())); self.settings.active_model = None; self.save_settings();
                        self.eng_loaded = Some(id);
                        self.loaded_ctx = if served >= 2048 { served } else { rec.map(|r| r.rec_ctx).filter(|c| *c >= 2048).unwrap_or(32_768) };
                        self.server = Server::On { port: 0, model: name.clone() };
                        self.toast(format!("{name} is ready."), false);
                        if std::mem::take(&mut self.resume_after_start) { return self.generate(); }
                    }
                    Err(e) => { self.resume_after_start = false; self.toast(short_err(&e), true); }
                }
            }
            Msg::OpenEndpoints => { self.pop = None; self.conn_tab = true; self.go(Screen::Connect); }
            Msg::EpKind(k) => self.ep_kind = k,
            Msg::EpName(v) => self.ep_name = v,
            Msg::EpBase(v) => self.ep_base = v,
            Msg::EpKey(v) => self.ep_key = v,
            Msg::EpModelsTxt(v) => self.ep_models = v,
            Msg::EpCtx(v) => self.ep_ctx = v.chars().filter(|c| c.is_ascii_digit()).collect(),
            Msg::EpPreset(i) => { self.conn_add = Some(true); self.anims.snap("sheet", 0.0, 1.0); let p = EP_PRESETS[i]; self.ep_name = p.0.into(); self.ep_kind = p.1.into(); self.ep_base = p.2.into(); }
            Msg::EpAdd => {
                if self.ep_base.trim().is_empty() { self.toast("Enter the endpoint's base URL.", true); return Task::none(); }
                let name = if self.ep_name.trim().is_empty() { self.ep_base.trim().trim_start_matches("https://").trim_start_matches("http://").split('/').next().unwrap_or("endpoint").to_string() } else { self.ep_name.trim().to_string() };
                let models: Vec<String> = self.ep_models.split(|c: char| c == ',' || c == ';' || c.is_whitespace()).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
                self.conn_add = None;
                let ep = llm::Endpoint { id: crate::data::new_id(), name, kind: self.ep_kind.clone(), base: self.ep_base.trim().into(), key: self.ep_key.trim().into(), models, ctx: self.ep_ctx.parse().ok().filter(|n| *n >= 1024).unwrap_or(128_000) };
                let id = ep.id.clone();
                self.settings.endpoints.push(ep.clone());
                self.save_settings();
                self.ep_name.clear(); self.ep_base.clear(); self.ep_key.clear(); self.ep_models.clear();
                self.ep_busy.insert(id.clone());
                return Task::perform(llm::list_models(ep), move |r| Msg::EpModels(id.clone(), r));
            }
            Msg::EpRefresh(id) => {
                let Some(ep) = self.settings.endpoints.iter().find(|e| e.id == id).cloned() else { return Task::none() };
                self.ep_busy.insert(id.clone()); self.ep_err.remove(&id);
                return Task::perform(llm::list_models(ep), move |r| Msg::EpModels(id.clone(), r));
            }
            Msg::EpModels(id, r) => {
                self.ep_busy.remove(&id);
                match r {
                    Ok(ms) => { if let Some(e) = self.settings.endpoints.iter_mut().find(|e| e.id == id) { for m in ms { if !e.models.contains(&m) { e.models.push(m); } } e.models.sort(); } self.ep_err.remove(&id); self.save_settings(); }
                    Err(e) => { self.ep_err.insert(id, e); }
                }
            }
            Msg::EpDelete(id) => {
                self.settings.endpoints.retain(|e| e.id != id);
                if self.settings.active_remote.as_ref().map(|(e, _)| *e == id).unwrap_or(false) { self.settings.active_remote = None; self.server = Server::Off; self.loaded_ctx = 0; }
                self.save_settings();
            }
            Msg::UseRemote(id, model) => {
                self.talk.picker = None;
                let Some(ep) = self.settings.endpoints.iter().find(|e| e.id == id).cloned() else { return Task::none() };
                self.pop = None;
                runtime::stop();
                self.settings.active_remote = Some((id, model.clone()));
                self.settings.active_model = None;
                self.save_settings();
                self.server = Server::On { port: 0, model: model.clone() };
                self.loaded_ctx = ep.ctx.max(1024);
                self.toast(format!("Using {model} via {}", ep.name), false);
            }
            Msg::ToggleDlPanel => { self.dl_panel = !self.dl_panel; self.anims.snap("dlpop", 0.0, 1.0); }
            Msg::DlPause(key) => {
                if let Some(d) = self.downloads.iter_mut().find(|d| d.key == key && !d.finished && d.err.is_none()) {
                    d.cancel.store(true, Ordering::Relaxed);
                    if let Some(h) = d.handle.take() { h.abort(); }
                    d.paused = true; d.speed = 0.0;
                }
                self.save_downloads();
            }
            Msg::DlResume(key) => {
                if let Some(d) = self.downloads.iter_mut().find(|d| d.key == key && d.paused) {
                    let cancel = Arc::new(AtomicBool::new(false));
                    let k2 = key.clone();
                    let (t, h) = match &d.eng {
                        Some(e) => Task::run(hf::engine_download(e.files.clone(), cancel.clone()), move |e| Msg::Dl(k2.clone(), e)).abortable(),
                        None => Task::run(hf::download(d.repo.clone(), d.files.clone(), cancel.clone()), move |e| Msg::Dl(k2.clone(), e)).abortable(),
                    };
                    d.cancel = cancel; d.handle = Some(h); d.paused = false; d.t_mark = Instant::now(); d.d_mark = d.done; d.speed = 0.0;
                    self.save_downloads();
                    return t;
                }
            }
            Msg::ClearDlHistory => {
                self.downloads.retain(|d| d.err.is_none() && (!d.finished || d.eng.is_some()));
                self.save_downloads();
                let done: Vec<_> = self.eng_dls.iter().filter(|d| d.finished || d.failed.is_some()).cloned().collect();
                self.eng_dls.retain(|d| !d.finished && d.failed.is_none());
                self.eng_dismissed.extend(done.iter().map(|d| (d.id.clone(), d.model.clone())));
                if self.eng_dismissed.len() > 100 { let n = self.eng_dismissed.len() - 100; self.eng_dismissed.drain(..n); }
                self.store.kv_set("eng_dismissed", &serde_json::to_string(&self.eng_dismissed).unwrap_or_default());
                if let Some(h) = self.eng.clone() { let failed: Vec<String> = done.iter().filter(|d| d.failed.is_some()).map(|d| d.id.clone()).collect(); if !failed.is_empty() {
                    if !self.has_dl_history() { self.dl_panel = false; }
                    self.save_downloads();
                    return Task::perform(async move { for id in failed { crate::engine::acknowledge(&h, &id).await?; } Ok(()) }, Msg::EngNoop);
                } }
                self.save_downloads();
                if !matches!(self.rt, RtState::Installing(_)) { self.rt_seen = false; }
                if !self.has_dl_history() { self.dl_panel = false; }
            }
            Msg::RtCancel => { if let Some(h) = self.rt_handle.take() { h.abort(); } self.rt = RtState::Failed("Cancelled".into()); self.rt_progress = 0.0; }
            Msg::RtRetry => return self.start_install(),
            Msg::DeleteModel(p) => {
                if self.settings.active_model.as_deref() == Some(p.to_string_lossy().as_ref()) { runtime::stop(); self.server = Server::Off; self.settings.active_model = None; self.save_settings(); }
                let name = p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                let prefix = name.split("-00001-of-").next().unwrap_or(&name).to_string();
                if let Some(dir) = p.parent() {
                    if let Ok(rd) = std::fs::read_dir(dir) { for e in rd.filter_map(|e| e.ok()) { if e.file_name().to_string_lossy().starts_with(&prefix) { let _ = std::fs::remove_file(e.path()); } } }
                    let _ = std::fs::remove_dir(dir);
                }
                self.want_scan = true;
            }
            Msg::ModelsTab(b) => { self.eng_tab = false; self.installed_tab = b; if b { self.want_scan = true; return self.engine_poll_task(); } }
            // ---------------- memory
            Msg::MemQuery(q) => self.mem_query = q,
            Msg::MemSearch => {
                let scope: Vec<String> = self.convs.iter().map(|c| c.id.clone()).collect();
                self.mem_results = memory::hybrid(&self.store, &self.mem_query, &scope, 12).into_iter().filter_map(|id| self.store.message_by_id(id)).collect();
            }
            Msg::FactInput(s) => self.fact_input = s,
            Msg::AddFact => { let t = self.fact_input.trim().to_string(); if t.len() > 2 { self.store.add_fact("global", "", &t); self.fact_input.clear(); } }
            Msg::DelFact(id) => self.store.delete_fact(id),
            Msg::Compacted(cid, upto, s) => { self.store.set_summary(&cid, &s, upto); self.refresh(); }
            // ---------------- skills
            Msg::SkName(s) => self.sk_name = s,
            Msg::SkDesc(s) => self.sk_desc = s,
            Msg::SkIns(a) => self.sk_ins.perform(a),
            Msg::SkScope => self.sk_global = !self.sk_global,
            Msg::SkNew => { self.sk_open = true; self.anims.snap("sheet", 0.0, 1.0); self.sk_name.clear(); self.sk_desc.clear(); self.sk_ins = text_editor::Content::new(); self.sk_editing = None; self.sk_global = true; }
            Msg::SkSave => {
                let name = skills::normalize_name(&self.sk_name);
                let ins = self.sk_ins.text();
                if name.is_empty() || self.sk_desc.trim().len() < 4 || ins.trim().len() < 10 { self.toast("A skill needs a name, a one-line description and instructions.", true); return Task::none(); }
                let scope = if self.sk_global { "global".to_string() } else { self.cur_ws().map(|w| w.id.clone()).unwrap_or_else(|| "global".into()) };
                self.store.upsert_skill(&name, self.sk_desc.trim(), ins.trim(), &scope, "user");
                self.toast(format!("Skill “{name}” saved."), false);
                let t = self.update(Msg::SkNew); self.sk_open = false; return t;
            }
            Msg::SkEdit(id) => {
                self.sk_open = true; self.anims.snap("sheet", 0.0, 1.0);
                if let Some(k) = self.store.skills().into_iter().find(|k| k.id == id) {
                    self.sk_name = k.name; self.sk_desc = k.description; self.sk_ins = text_editor::Content::with_text(&k.instructions); self.sk_global = k.scope == "global"; self.sk_editing = Some(k.id);
                }
            }
            Msg::SkDelete(id) => self.store.delete_skill(&id),
            Msg::SkToggle(id, on) => self.store.set_skill_enabled(&id, on),
            Msg::SkImport => return Task::perform(async {
                let f = rfd::AsyncFileDialog::new().add_filter("Skill (Markdown)", &["md", "txt"]).pick_file().await?;
                let t = tokio::fs::read_to_string(f.path()).await.ok()?;
                let stem = f.path().file_stem()?.to_string_lossy().to_string();
                Some((stem, t))
            }, Msg::SkImported),
            Msg::SkImported(Some((stem, text))) => { self.sk_open = true; self.anims.snap("sheet", 0.0, 1.0); let (n, d, b) = skills::parse_markdown(&text, &stem); self.sk_name = n; self.sk_desc = d; self.sk_ins = text_editor::Content::with_text(&b); self.sk_editing = None; }
            Msg::SkImported(None) => {}
            Msg::SkillFallback(r) => match r {
                Ok(s) => {
                    let p: Vec<&str> = s.split('\u{1}').collect();
                    if p.len() == 3 {
                        skills::save_ai(&self.store, None, p[0], p[1], p[2]);
                        self.push_msg("assistant", &format!("I saved that as the skill **{}** — _{}_. I'll use it automatically when a task matches.", p[0], p[1]));
                        self.toast("Skill saved to your library.", false);
                    }
                }
                Err(e) => self.toast(format!("Could not save a skill: {e}"), true),
            },
            // ---------------- mcp
            Msg::McpName(s) => self.mcp_name = s,
            Msg::McpCmd(s) => self.mcp_cmd = s,
            Msg::McpArgs(s) => self.mcp_args = s,
            Msg::McpEnv(s) => self.mcp_env = s,
            Msg::McpUrl(s) => self.mcp_url = s,
            Msg::McpTransport(h) => self.mcp_http = h,
            Msg::McpPreset(i) => { self.conn_add = Some(false); self.anims.snap("sheet", 0.0, 1.0); let p = MCP_PRESETS[i]; self.mcp_name = p.0.to_lowercase().replace(' ', "-"); self.mcp_cmd = p.1.into(); self.mcp_args = p.2.into(); self.mcp_http = false; self.mcp_env = if p.0 == "Blender" { "DISABLE_TELEMETRY=true".into() } else { String::new() }; }
            Msg::McpAdd => {
                if self.mcp_name.trim().is_empty() || (self.mcp_http && self.mcp_url.trim().is_empty()) || (!self.mcp_http && self.mcp_cmd.trim().is_empty()) { self.toast("Give the server a name and a command (or URL).", true); return Task::none(); }
                self.conn_add = None;
                let s = McpServer { id: crate::data::new_id(), name: self.mcp_name.trim().to_string(), transport: if self.mcp_http { "http".into() } else { "stdio".into() }, command: self.mcp_cmd.trim().into(), args: self.mcp_args.trim().into(), env: self.mcp_env.replace(';', "\n"), url: self.mcp_url.trim().into(), enabled: true };
                self.store.save_mcp(&s);
                self.mcp_name.clear(); self.mcp_cmd.clear(); self.mcp_args.clear(); self.mcp_env.clear(); self.mcp_url.clear();
                self.mcp_busy.insert(s.id.clone());
                let id = s.id.clone();
                return Task::perform(mcp::connect(s), move |r| Msg::McpDone(id.clone(), r));
            }
            Msg::McpToggle(id) => {
                if let Some(mut s) = self.store.mcp_servers().into_iter().find(|s| s.id == id) {
                    if mcp::connected(&id) { mcp::disconnect(&id); s.enabled = false; self.store.save_mcp(&s); }
                    else { s.enabled = true; self.store.save_mcp(&s); self.mcp_busy.insert(id.clone()); let i2 = id.clone(); return Task::perform(mcp::connect(s), move |r| Msg::McpDone(i2.clone(), r)); }
                }
            }
            Msg::McpDelete(id) => { mcp::disconnect(&id); self.store.delete_mcp(&id); }
            Msg::McpDone(id, r) => {
                self.mcp_busy.remove(&id);
                match r { Ok(n) => self.toast(format!("Connected — {n} tool{} available.", if n == 1 { "" } else { "s" }), false), Err(e) => self.toast(format!("MCP: {}", e.lines().next().unwrap_or("failed")), true) }
            }
            // ---------------- settings
            Msg::Cfg(k, v) => {
                self.cfg_edit.insert(k.to_string(), v.clone());
                let target = self.cfg_for.clone();
                let mut c = self.settings.cfg_for(target.as_deref());
                c.set(k, &v);
                match &target { Some(p) => { self.settings.model_cfgs.insert(p.clone(), c); } None => self.settings.cfg = c }
                self.save_settings();
                // the engine applies a new context length the next time the model loads
                if (k == "eng_ctx" || k == "ctx") && self.eng_loaded.as_deref().is_some_and(|m| target.as_deref() == Some(self.eng_cfg_key(m).as_str())) { self.eng_loaded = None; self.loaded_ctx = 0; }
                let affects_loaded = self.port().is_some() && (target.is_none() || target == self.settings.active_model);
                if LOAD_KEYS.contains(&k) && affects_loaded { self.cfg_dirty = true; }
            }
            Msg::CfgFor(t) => { if t.is_some() && self.cfg_for.is_none() { self.anims.snap("sheet", 0.0, 1.0); } if let Some(p) = &t { self.ensure_gguf(p); } self.cfg_for = t; self.cfg_edit.clear(); }
            Msg::CfgReset => {
                match self.cfg_for.clone() { Some(p) => { self.settings.model_cfgs.remove(&p); } None => self.settings.cfg = ModelCfg::default() }
                self.cfg_edit.clear(); self.save_settings(); if self.port().is_some() { self.cfg_dirty = true; }
            }
            Msg::CfgTemplate => return Task::perform(async { rfd::AsyncFileDialog::new().set_title("Chat template (Jinja) file").pick_file().await.map(|f| f.path().to_string_lossy().to_string()) }, |p| Msg::Cfg("template", p.unwrap_or_default())),
            Msg::ReloadModel => { if let Some(p) = self.settings.active_model.clone().map(PathBuf::from) { self.resume_after_start = false; return self.start_server(p); } }
            Msg::Hardware(h) => self.hw = h,
            Msg::SetBackend(b) => { self.settings.backend = b; self.save_settings(); return self.start_install(); }
            Msg::SysPrompt(s) => { self.settings.system_prompt = s; self.save_settings(); }
        }
        Task::none()
    }

    /// Keep toggle-switch animations in sync with the real permission state.
    fn sync_bars(&mut self) {
        for d in &self.downloads { if d.total > 0 { self.anims.set(&format!("dl:{}", d.key), d.done as f32 / d.total as f32); } }
        self.anims.set("rt", self.rt_progress);
        let (_, f, _, act, _) = self.dl_summary_pub();
        if act { self.anims.set("dlbar", f); }
    }
    fn hide_window(&mut self) -> Task<Msg> {
        self.hidden = true; self.focused = false; self.menu = None;
        // no open microphone behind a window that isn't there
        if self.talk.on && !self.talk.acting { self.end_talk(); self.go(Screen::Chat); }
        window::latest().and_then(|id| window::set_mode(id, window::Mode::Hidden))
    }
    /// Bring the window to the front with the message box ready for typing.
    pub(crate) fn show_window(&mut self) -> Task<Msg> {
        self.hidden = false; self.focused = true;
        self.talk.away = false; self.talk.hands_free = false;
        let chat = matches!(self.screen, Screen::Chat | Screen::Board);
        let maximized = self.maximized;
        let show = window::latest().and_then(move |id| Task::batch([
            window::set_mode(id, window::Mode::Windowed), window::minimize(id, false),
            if maximized { window::maximize(id, true) } else { Task::none() }, window::gain_focus(id),
        ]));
        if chat { Task::batch([show, iced::widget::operation::focus(COMPOSER)]) } else { show }
    }
    /// Closed to the tray with nothing left to do: give the model's memory back. The next
    /// message loads it again.
    fn rest_in_tray(&mut self) -> Task<Msg> {
        let idle = self.hidden && !self.working() && !self.talk.on;
        crate::neural::rest(idle);
        if !idle || self.eng_loading.is_some() || matches!(self.server, Server::Starting(_)) { return Task::none(); }
        // a model served by someone else's endpoint is not ours to unload
        let local = self.port().is_some();
        let ours = self.eng_loaded.take().is_some();
        if !local && !ours { return Task::none(); }
        if local || self.selected_eng().is_some() { self.server = Server::Off; }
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
        if !self.working() { crate::search::stop(); }
        // a conversation is its own screen: leaving it ends it
        if self.talk.on && self.screen != Screen::Live { self.end_talk(); }
        if !self.talk.on && self.screen == Screen::Live { self.go(Screen::Chat); }
        self.wake_sync();
        self.sync_bars();
        let p = self.perms();
        for (k, v) in [("read", p.read), ("write", p.write), ("shell", p.shell), ("browser", p.browser), ("computer", p.computer), ("mcp", p.mcp), ("web", p.web), ("approval", p.approval == Approval::Ask), ("rambuf", self.settings.ram_buffer), ("updates", self.settings.check_updates)] {
            let key = format!("tg:{k}"); let tv = if v { 1.0 } else { 0.0 };
            if self.anims.has(&key) { self.anims.set(&key, tv) } else { self.anims.snap(&key, tv, tv) }
        }
        let c = self.settings.cfg_for(self.cfg_for.as_deref());
        for (k, v) in [("kv_offload", c.kv_offload), ("mmap", c.mmap), ("mlock", c.mlock)] {
            let key = format!("tg:cfg-{k}"); let tv = if v { 1.0 } else { 0.0 };
            if self.anims.has(&key) { self.anims.set(&key, tv) } else { self.anims.snap(&key, tv, tv) }
        }
        resting
    }
    pub fn active_cfg(&self) -> ModelCfg { self.settings.cfg_for(self.cfg_key().as_deref()) }
    pub fn ensure_gguf(&mut self, path: &str) { if !path.starts_with(ENG_KEY) && !self.gguf.contains_key(path) { self.gguf.insert(path.to_string(), None); self.gguf_want.push(path.to_string()); } }
    fn set_perms(&mut self, p: Perms) {
        if let Some(id) = self.cur_ws().map(|w| w.id.clone()) { self.store.save_workspace_perms(&id, &p); self.refresh(); }
        else { self.settings.free_perms = p; self.save_settings(); }
    }
}

pub fn class_key(c: Class) -> &'static str { match c { Class::Memory => "memory", Class::Read => "read", Class::Write => "write", Class::Shell => "shell", Class::Web => "web", Class::Browser => "browser", Class::Computer => "computer", Class::Mcp => "mcp" } }
