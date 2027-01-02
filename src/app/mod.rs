//! The application: its state, and (in the child modules) how it changes.
mod boot;
mod chat;
pub mod enhance;
mod models;
mod on_api;
mod on_connect;
mod on_downloads;
mod on_library;
mod on_models;
mod on_voice;
mod on_window;
#[cfg(debug_assertions)]
mod preview;
mod transfers;
mod agent;
mod turn;
mod update;
#[cfg(not(debug_assertions))]
mod preview {
    use super::*;
    pub(super) fn screen() -> Option<String> {
        None
    }
    pub(super) fn replaces_downloads() -> bool {
        false
    }
    pub(super) fn arrange(_: &mut App) -> Vec<Task<Msg>> {
        vec![]
    }
}

use crate::anim::Anims;
use crate::cfg::{ModelCfg, LOAD_KEYS};
use crate::gguf::{self, GgufInfo};
use crate::hf::{self, Detail, DlEvent, HfModel};
use crate::llm::{self, LlmEvent};
use crate::mcp;
use crate::memory::{self, Report};
use crate::runtime::{self, Hardware, RtEvent, RtInfo};
use crate::skills;
use crate::store::*;
use crate::tools::{self, Class, ToolCall};
use crate::ui::COMPOSER;
use iced::widget::{markdown, text_editor};
use iced::{task, window, Subscription, Task};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Screen {
    Board,
    Chat,
    Models,
    /// skills, tool servers and API providers
    Connect,
    Memory,
    Settings,
    Live,
    Workspace,
    /// everything the studios have made
    Gallery,
    /// images, audio, video and 3D, with their models and settings
    Studio,
}
impl Screen {
    pub const ALL: [Screen; 10] = [
        Screen::Board,
        Screen::Chat,
        Screen::Models,
        Screen::Connect,
        Screen::Memory,
        Screen::Settings,
        Screen::Live,
        Screen::Workspace,
        Screen::Gallery,
        Screen::Studio,
    ];
    pub fn index(self) -> usize {
        Screen::ALL.iter().position(|s| *s == self).unwrap()
    }
    /// Screens with pages of their own: the sidebar lists them, with the way back on top.
    pub fn has_pages(self) -> bool {
        matches!(self, Self::Settings | Self::Workspace | Self::Models | Self::Connect | Self::Memory | Self::Studio)
    }
    pub fn label(self) -> &'static str {
        match self {
            Screen::Board => "Spaces",
            Screen::Chat => "Chat",
            Screen::Models => "Models",
            Screen::Connect => "Skills & Connect",
            Screen::Memory => "Memory",
            Screen::Settings => "Settings",
            Screen::Live => "Live",
            Screen::Workspace => "Workspace",
            Screen::Gallery => "Gallery",
            Screen::Studio => "Studio",
        }
    }
    pub fn icon(self) -> &'static str {
        match self {
            Screen::Board => "grid",
            Screen::Chat => "chat",
            Screen::Models => "cpu",
            Screen::Connect => "plug",
            Screen::Memory => "layers",
            Screen::Settings => "sliders",
            Screen::Live => "mic",
            Screen::Workspace => "gear",
            Screen::Gallery => "grid",
            Screen::Studio => "studio",
        }
    }
}

pub const ENG_KEY: &str = "nightperch:";
/// Settings key of a Nightperch Engine model (llama.cpp models are keyed by file path).
/// How a model file path is matched against the engine's index.
pub fn path_key(p: &str) -> String {
    p.replace('\\', "/").to_lowercase()
}
pub fn eng_key(id: &str) -> String {
    format!("{ENG_KEY}{id}")
}

#[derive(Clone, Debug)]
pub enum Msg {
    Git(crate::gitui::Act),
    NewWs(crate::newws::Act),
    SkipSplash,
    FocusCheck,
    ComposerFocus(bool),
    /// an event of one window; a floating window closing or pressing Escape
    Win(window::Id, window::Event),
    Escape(window::Id),
    CloseWindow(window::Id),
    Frame(Instant),
    Focus(bool),
    Tick,
    Hover(String),
    Unhover(String),
    Go(Screen),
    Noop,
    CloseRequested,
    // spaces & conversations
    RemoveWorkspace(String),
    Side(crate::side::Act),
    Docs(crate::docs::Act),
    Desk(crate::desk::Act),
    NewChat(Option<String>),
    OpenConv(String),
    DeleteConv(String),
    MoveConv(Option<String>),
    ToggleThink(i64),
    Link(markdown::Uri),
    Suggest(String),
    // chat
    Composer(text_editor::Action),
    Send,
    Stop,
    Llm(LlmEvent),
    ToolDone(String, Result<String, String>),
    Approve(bool),
    Deny,
    // live conversation and the on-screen bar
    Voice(crate::voice::Event),
    Overlay(crate::overlay::Event),
    VoiceToggle,
    VoiceMute,
    VoiceOutput,
    VoiceInstall,
    VoicePick(u8),
    VoiceSample(u8),
    VoiceSpeed(f32),
    LiveControl,
    LiveAsk,
    LivePick(Option<crate::live::Pick>),
    SetMic(String),
    Projectors(Result<Vec<(String, String, u64)>, String>),
    SetSpeaker(String),
    SetupDone,
    NamePick(String),
    NameType(String),
    NameSave,
    NameSkip,
    ToggleWake,
    Rich(crate::rich::Act),
    Feat(crate::feat::Act),
    UpdateFound(Option<crate::update::Release>),
    UpdateOpen,
    UpdateClose,
    UpdateStart,
    UpdateCancel,
    Updating(crate::update::Event),
    ToggleUpdates,
    LlamaFound(Option<(String, String)>),
    RtQuiet(RtEvent),
    TogglePerm(&'static str),
    ToggleApproval,
    ToggleRamBuffer,
    // runtime & server
    RtInstall,
    Rt(RtEvent),
    ServerStarted(Result<u16, String>),
    Unload,
    // hugging face
    HfQuery(String),
    HfSearch,
    HfResults(Result<Vec<HfModel>, String>),
    HfOpen(String),
    HfDetail(Result<Detail, String>),
    HfQuant(String),
    HfDownload,
    Dl(String, DlEvent),
    DlCancel(String),
    DeleteModel(PathBuf),
    ModelsTab(bool),
    Compare(crate::ui_compare::CompareMsg),
    HfClose,
    // memory
    /// the Memory screen: what it knows, or searching past chats
    MemPage(bool),
    ApiToggle,
    ApiNetwork,
    ApiPortTyped(String),
    ApiPortSave,
    ApiNewKey,
    ApiShowCode,
    ApiPairing(crate::pairing::Addresses),
    MemQuery(String),
    MemSearch,
    FactInput(String),
    AddFact,
    DelFact(i64),
    // skills
    SkName(String),
    SkDesc(String),
    SkIns(text_editor::Action),
    SkScope,
    SkSave,
    SkEdit(String),
    SkDelete(String),
    SkToggle(String, bool),
    SkImport,
    SkImported(Option<(String, String)>),
    SkNew,
    SkillFallback(Result<String, String>),
    Compacted(String, i64, String),
    // mcp
    McpName(String),
    McpCmd(String),
    McpArgs(String),
    McpEnv(String),
    McpUrl(String),
    McpTransport(bool),
    McpPreset(usize),
    McpAdd,
    McpToggle(String),
    McpDelete(String),
    McpDone(String, Result<usize, String>),
    // settings
    ToggleSidebar,
    NewBlank,
    OpenTools,
    AttachPick(bool),
    Attach(Vec<PathBuf>),
    Attached(Vec<Result<crate::attach::Item, String>>),
    Unattach(usize),
    WinDrag,
    WinMin,
    WinMax,
    WinResize(window::Direction),
    Cfg(&'static str, String),
    CfgFor(Option<String>),
    CfgTemplate,
    CfgReset,
    ReloadModel,
    Hardware(Hardware),
    SetBackend(String),
    SysPrompt(String),
    // popovers, message actions, reasoning
    PickModelsDir,
    ModelsDirPicked(Option<PathBuf>),
    ResetModelsDir,
    RescanModels,
    EngTab(bool),
    EngStart,
    EngIdle,
    EngStarted(Result<(crate::engine::Handle, crate::engine::Hw), String>),
    EngCatalog(Result<Vec<crate::engine::Rec>, String>),
    EngPoll,
    EngPolled(
        Result<
            (Vec<crate::engine::Dl>, Vec<String>, Vec<(String, String)>, Option<Vec<crate::engine::EngModel>>),
            String,
        >,
    ),
    SelectModel(PathBuf),
    SelectEng(String),
    DeleteEngModel(String),
    SetEnginePref(String, String),
    EngAll(bool),
    EngDownload(String),
    EngFiles(Box<crate::engine::Rec>, Result<Vec<crate::hf::EngFile>, String>),
    EngHandoff(String, Result<(), String>),
    EngTakeover(String, String, Result<(), String>),
    EngDlCancel(String),
    EngDlAck(String),
    EngUse(String),
    EngLoaded(String, Result<u32, String>),
    EngNoop(Result<(), String>),
    OpenEndpoints,
    /// open one of the Skills & Connect pages
    ConnTab(u8),
    EpKind(String),
    EpName(String),
    EpBase(String),
    EpKey(String),
    EpModelsTxt(String),
    EpCtx(String),
    EpPreset(usize),
    EpAdd,
    EpDelete(String),
    EpRefresh(String),
    EpModels(String, Result<Vec<String>, String>),
    UseRemote(String, String),
    ToggleDlPanel,
    DlPause(String),
    DlResume(String),
    EngDlPause(String),
    EngDlResume(String),
    EngDlResumed(PausedDl, Result<(), String>),
    EngDlPauseFailed(String, String),
    EngDlDiscard(String),
    ClearDlHistory,
    RtCancel,
    RtRetry,
    CtxKnown(u32),
    Built(String, Vec<llm::ChatMsg>, memory::Report),
    Scanned(Vec<(String, PathBuf, u64)>),
    Headers(Vec<(String, Option<GgufInfo>)>),
    ShowEarlier,
    /// move the stretch of a long chat: (older?, anchor message, where it was)
    Slide(bool, i64, f32),
    OpenPop(Pop),
    ClosePop,
    HoverMessage(i64),
    UnhoverMessage(i64),
    CopyText(String),
    Rewind(i64),
    Regen(i64),
    SetReasoning(&'static str),
    ModelSettings,
    Scrolled(iced::widget::scrollable::Viewport),
    ThinkScrolled(iced::widget::scrollable::Viewport),
    Measured(Vec<(i64, f32)>, Option<i64>),
    ScrubHover(i64),
    ScrubLeave(i64),
    TaskHover(usize),
    TaskLeave(usize),
    Jump(i64),
    Ui(crate::menu::Act),
    Tray(crate::tray::Event),
    ToggleTrayClose,
    SetAutostart(u8),
    SetHotkey(String),
    Quit,
    CloseSheet,
    ConnAdd(bool),
    SetTab(u8),
    UserName(String),
    ToggleFullCode,
    ToggleStudio,
    ToggleMonitor,
    SlashMove(i32),
    SlashPick(Option<usize>),
    SlashClose,
    Usage(crate::monitor::Usage),
    Shelf(crate::shelf::Act),
    Og(crate::og::app::Msg),
    SampleUsage,
    OpenPlan(i64),
    ClosePlan,
    ProceedPlan(i64),
    Branch(i64),
    Unqueue(usize),
    ToggleOutsideSkills,
    TogglePlanFirst,
    Enh(enhance::Enh),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pop {
    Shield,
    Model,
    Context,
    Attach,
    Changes,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Stat {
    pub tok_s: f32,
    pub tokens: u32,
    pub think_secs: f32,
    /// prompt tokens, and how many of them came from the prompt cache
    #[serde(default)]
    pub prompt: u32,
    #[serde(default)]
    pub cached: u32,
}

/// `plain` is the reply as copied: no thinking, no tool-call syntax.
pub struct Rendered {
    /// the reasoning, laid out
    pub think: Vec<iced::widget::markdown::Item>,
    pub segs: Vec<crate::rich::Seg>,
    pub plain: String,
}
pub struct Live {
    pub conv_id: String,
    pub text: String,
    pub think: String,
    /// the reasoning laid out, kept up to date only while it is being looked at
    pub think_md: Vec<iced::widget::markdown::Item>,
    pub handle: Option<task::Handle>,
    pub segs: Vec<crate::rich::Seg>,
    pub calls: Vec<crate::livecall::LiveCall>,
    /// files being rewritten, as they were
    pub before: HashMap<String, String>,
    pub dirty: bool,
    pub first: Option<Instant>,
    pub last: Instant,
    pub ntok: u32,
    pub think_t0: Option<Instant>,
    pub think_end: Option<Instant>,
}
pub struct Download {
    pub key: String,
    pub repo: String,
    pub quant: String,
    pub done: u64,
    pub total: u64,
    pub cancel: Arc<AtomicBool>,
    pub handle: Option<task::Handle>,
    pub finished: bool,
    pub err: Option<String>,
    pub paused: bool,
    pub files: Vec<(String, u64)>,
    /// set for a Nightperch Engine model
    pub eng: Option<Box<EngDl>>,
    pub speed: f32,
    pub t_mark: Instant,
    pub d_mark: u64,
}
impl Download {
    /// " · 3m 10s left", once there is a speed to judge by.
    pub fn eta(&self) -> String {
        if self.speed <= 1.0 {
            return String::new();
        }
        let s = (self.total.saturating_sub(self.done) as f32 / self.speed) as u64;
        if s >= 60 {
            format!(" · {}m {}s left", s / 60, s % 60)
        } else {
            format!(" · {s}s left")
        }
    }
}
/// A Hugging Face download that has not finished, kept so it continues after a restart.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SavedDl {
    pub repo: String,
    pub quant: String,
    pub files: Vec<(String, u64)>,
    pub total: u64,
    pub paused: bool,
    #[serde(default)]
    pub eng: Option<Box<EngDl>>,
}
/// A Nightperch Engine model the app is downloading for the engine.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EngDl {
    pub rec: crate::engine::Rec,
    pub files: Vec<hf::EngFile>,
}
/// A paused Nightperch Engine download (the engine keeps its partial files).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PausedDl {
    pub id: String,
    pub model: String,
    pub name: String,
    pub done: u64,
    pub total: u64,
}
pub enum RtState {
    Missing,
    Installing(String),
    Ready(RtInfo),
    Failed(String),
}
fn short_err(e: &str) -> String {
    e.lines().next().unwrap_or(e).chars().take(140).collect()
}
pub const EP_PRESETS: [(&str, &str, &str); 7] = [
    ("OpenAI", "openai", "https://api.openai.com/v1"),
    ("Anthropic", "anthropic", "https://api.anthropic.com"),
    ("OpenRouter", "openai", "https://openrouter.ai/api/v1"),
    ("Groq", "openai", "https://api.groq.com/openai/v1"),
    ("Ollama", "openai", "http://localhost:11434/v1"),
    ("LM Studio", "openai", "http://localhost:1234/v1"),
    ("Custom", "openai", ""),
];
#[derive(Clone, Debug, PartialEq)]
pub enum EngState {
    Off,
    Starting,
    Ready,
    Failed(String),
}
pub enum Server {
    Off,
    Starting(String),
    On { port: u16, model: String },
    Failed,
}
pub type StoredMsg = crate::store::Msg;

pub struct App {
    pub store: Store,
    pub settings: Settings,
    pub rich: crate::rich::Rich,
    pub feat: crate::feat::Features,
    pub ui_errors: Vec<String>,
    /// the boot splash while it runs: when its first frame came, and how far in it is
    pub splash: Option<(Option<Instant>, f32)>,
    pub git: crate::gitui::State,
    pub new_ws: Option<crate::newws::Form>,
    /// the screen Settings was opened from
    pub set_back: Screen,
    pub screen: Screen,
    pub anims: Anims,
    pub hover: HashSet<String>,
    pub t0: Instant,
    pub workspaces: Vec<Workspace>,
    pub convs: Vec<Conversation>,
    pub cur: Option<String>,
    pub messages: Vec<StoredMsg>,
    pub rendered: HashMap<i64, Rendered>,
    pub expanded: HashSet<i64>,
    /// whether they opened or closed the reasoning of the reply being written; until they do, it
    /// is open while the model reasons and closes when the answer starts
    pub think_choice: Option<bool>,
    pub composer: text_editor::Content,
    pub live: Option<Live>,
    pub report: Option<Report>,
    pub inspector: bool,
    pub queue: Vec<Result<ToolCall, String>>,
    pub pending: Option<ToolCall>,
    pub session_allow: HashSet<(String, &'static str)>,
    pub busy_tool: Option<String>,
    pub running: Option<ToolCall>,
    /// lines added and removed by file calls that have no result yet, in order
    pub in_flight: Vec<(u32, u32)>,
    pub tool_handle: Option<task::Handle>,
    pub focused: bool,
    pub rounds: u32,
    pub skill_mode: bool,
    pub skill_saved: bool,
    pub resume_after_start: bool,
    pub compaction: Option<memory::Compaction>,
    pub rt: RtState,
    pub rt_progress: f32,
    pub server: Server,
    pub hf_query: String,
    pub hf_results: Vec<HfModel>,
    pub hf_loading: bool,
    pub hf_sel: Option<Detail>,
    pub hf_quant: Option<String>,
    pub hf_err: Option<String>,
    pub hf_opening: Option<String>,
    pub downloads: Vec<Download>,
    pub installed: Vec<(String, PathBuf, u64)>,
    pub installed_tab: bool,
    pub ram: u64,
    pub mem_query: String,
    pub mem_results: Vec<StoredMsg>,
    pub fact_input: String,
    pub sk_name: String,
    pub sk_desc: String,
    pub sk_ins: text_editor::Content,
    pub sk_global: bool,
    pub sk_editing: Option<String>,
    pub mcp_name: String,
    pub mcp_cmd: String,
    pub mcp_args: String,
    pub mcp_env: String,
    pub mcp_url: String,
    pub mcp_http: bool,
    pub mcp_busy: HashSet<String>,
    pub toast: Option<(String, bool, Instant)>,
    pub pop: Option<Pop>,
    pub eng_state: EngState,
    pub eng: Option<crate::engine::Handle>,
    pub eng_paused: Vec<PausedDl>,
    pub eng_warm: u8,
    pub eng_models: Vec<crate::engine::EngModel>,
    pub eng_dismissed: Vec<(String, String)>,
    pub eng_hw: Option<crate::engine::Hw>,
    pub eng_recs: Vec<crate::engine::Rec>,
    pub eng_dls: Vec<crate::engine::Dl>,
    pub eng_have: HashSet<String>,
    pub eng_loading: Option<String>,
    pub eng_loaded: Option<String>,
    /// engine downloads the app has already tried to take over
    pub eng_taken: HashSet<String>,
    pub eng_tab: bool,
    pub cmp: crate::ui_compare::State,
    pub eng_installed: bool,
    pub eng_idle_since: Instant,
    pub eng_polling: bool,
    pub eng_cataloging: bool,
    pub eng_local: std::collections::HashMap<String, String>,
    pub eng_all: bool,
    pub eng_cat_err: Option<String>,
    /// which Skills & Connect page: 0 skills, 1 tool servers, 2 API providers
    pub conn_tab: u8,
    pub ep_kind: String,
    pub ep_name: String,
    pub ep_base: String,
    pub ep_key: String,
    pub ep_models: String,
    pub ep_ctx: String,
    pub ep_busy: HashSet<String>,
    pub ep_err: std::collections::HashMap<String, String>,
    pub cache_last: Option<(u32, u32)>,
    pub prefill: Option<(u32, u32, u32)>,
    pub cache_total: (u64, u64),
    pub dl_panel: bool,
    pub rt_seen: bool,
    pub rt_handle: Option<task::Handle>,
    pub loaded_ctx: u32,
    pub want_scan: bool,
    pub scan_toast: bool,
    pub ctx_mark: i64,
    /// the stretch of the chat that is laid out; `view_to` none means through the newest
    /// what is being noted down for Flight path while a reply is written
    pub rec: crate::flightview::Recorder,
    pub view_from: usize,
    pub view_to: Option<usize>,
    pub last_slide: Instant,
    pub last_parse: Instant,
    pub hmsg: Option<i64>,
    pub stats: HashMap<i64, Stat>,
    pub last_stat: Option<Stat>,
    pub follow: bool,
    pub think_follow: bool,
    pub scroll_y: f32,
    pub scroll_h: f32,
    pub think_y: f32,
    pub jump: Option<(f32, f32, Instant)>,
    pub marks: Vec<(i64, f32)>,
    pub scrub: Option<i64>,
    pub scrub_at: Option<i64>,
    pub last_measure: Instant,
    pub update: crate::update_ui::Update,
    pub talk: crate::live::Talk,
    pub sk_open: bool,
    pub conn_add: Option<bool>,
    pub set_tab: u8,
    pub mem_search: bool,
    pub api_server: Option<crate::apiserver::Server>,
    /// where a phone can reach this PC, and the code that tells it; hidden until asked for,
    /// since it carries the key
    pub pairing: Option<crate::pairing::Addresses>,
    pub pairing_shown: bool,
    pub pairing_code: Option<iced::widget::qr_code::Data>,
    pub api_error: Option<String>,
    /// the port as it is being typed
    pub api_port: String,
    pub attachments: Vec<crate::attach::Item>,
    pub slash_sel: usize,
    pub slash_closed: bool,
    pub todos: Vec<crate::tools::Todo>,
    /// the task whose number the pointer is on
    pub task_hover: Option<usize>,
    /// file changes made since the task list was last updated
    pub unlisted: u32,
    pub fixups: u8,
    pub nudges: u8,
    /// how often this request has sent the model back in all
    pub pushes: u8,
    /// the reply in progress ran out of room
    pub cut: bool,
    /// code was changed and nothing has checked it since
    pub unchecked: bool,
    pub asked_check: bool,
    /// the server turned the tools down, so they are only taught in words
    pub no_native: bool,
    pub force_call: bool,
    /// tests were written and have not been run since
    pub untested: bool,
    pub asked_plan: bool,
    /// the last reply that stopped without a tool call
    pub last_reply: String,
    pub retries: u8,
    /// the last tool call and how many times in a row it has been made
    pub last_call: (String, u32),
    pub new_files: HashSet<String>,
    /// each chat's picture of its project, made once so the prompt cache holds
    pub briefs: HashMap<String, String>,
    pub plans: HashMap<i64, crate::coder::Plan>,
    /// what each file change in the open chat did, shown on its card
    pub diffs: HashMap<i64, String>,
    /// said while the model was working; goes in at its next step
    pub queued: Vec<String>,
    pub enh: enhance::State,
    /// the plan open for reading
    pub plan_view: Option<(i64, Vec<iced::widget::markdown::Item>)>,
    pub menu: Option<(crate::menu::Target, iced::Point)>,
    pub dialog: Option<crate::menu::Dialog>,
    pub hidden: bool,
    pub tray_told: bool,
    pub usage: Option<crate::monitor::Usage>,
    pub shelf: crate::shelf::Shelf,
    pub studio: Box<crate::og::app::App>,
    /// the workspace in view when no thread is open yet
    /// sources of each answer in the open thread, and which of their passages are unfolded
    pub main_id: window::Id,
    pub desk: crate::desk::State,
    pub sources: HashMap<i64, (Vec<crate::docs::Source>, HashSet<u32>)>,
    pub src_open: HashSet<(i64, u32)>,
    pub docs_busy: u32,
    pub ws: String,
    pub ws_search: String,
    pub ws_hits: HashSet<String>,
    pub ws_drag: Option<String>,
    pub ws_more: HashSet<String>,
    pub ws_tab: u8,
    pub sidebar_open: bool,
    pub maximized: bool,
    pub hw: Hardware,
    pub cfg_for: Option<String>,
    pub cfg_edit: HashMap<String, String>,
    pub cfg_dirty: bool,
    pub gguf: HashMap<String, Option<GgufInfo>>,
    pub gguf_want: Vec<String>,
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
const MAX_ROUNDS: u32 = 200;
/// Context windows from this size up get the full coding method.
const ROOMY_CTX: usize = 12_000;

impl App {
    pub fn busy(&self) -> bool {
        self.live.is_some()
            || self.busy_tool.is_some()
            || matches!(self.rt, RtState::Installing(_))
            || matches!(self.server, Server::Starting(_))
            || self.downloads.iter().any(|d| !d.finished && d.err.is_none())
            || self.hf_loading
            || self.hf_opening.is_some()
            || !self.mcp_busy.is_empty()
    }

    // ---- helpers --------------------------------------------------------
    pub fn cur_conv(&self) -> Option<&Conversation> {
        self.cur.as_ref().and_then(|id| self.convs.iter().find(|c| &c.id == id))
    }

    pub fn cur_ws(&self) -> Option<&Workspace> {
        let id = self.cur_conv().and_then(|c| c.ws_id.clone()).unwrap_or_else(|| self.ws.clone());
        self.workspaces
            .iter()
            .find(|w| w.id == id)
            .or_else(|| self.workspaces.iter().find(|w| w.id == crate::store::HOME_WS))
    }

    pub fn has_folder(&self) -> bool {
        self.cur_ws().is_some_and(|w| w.has_folder())
    }

    pub fn perms(&self) -> Perms {
        let mut p = self.cur_ws().map(|w| w.perms.clone()).unwrap_or_else(crate::store::Perms::free_default);
        // working on the PC is what a live conversation is for
        if self.talk.on && self.settings.live_control {
            p.computer = true;
            p.browser = true;
        }
        p
    }

    pub(crate) fn toast(&mut self, s: impl Into<String>, err: bool) {
        self.toast = Some((s.into(), err, Instant::now()));
        self.anims.set("toast", 1.0);
    }

    pub(crate) fn save_settings(&self) {
        self.store.save_settings(&self.settings);
    }

    pub fn scan_task() -> Task<Msg> {
        Task::perform(async { tokio::task::spawn_blocking(hf::installed).await.unwrap_or_default() }, Msg::Scanned)
    }

    pub fn take_scan(&mut self) -> bool {
        std::mem::take(&mut self.want_scan)
    }

    /// Model headers asked for since the last look, to be read away from the UI thread.
    pub fn take_headers(&mut self) -> Task<Msg> {
        if self.gguf_want.is_empty() {
            return Task::none();
        }
        let paths = std::mem::take(&mut self.gguf_want);
        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || {
                    paths
                        .into_iter()
                        .map(|p| {
                            llm::learn_template(&p);
                            let info = gguf::read(std::path::Path::new(&p));
                            (p, info)
                        })
                        .collect()
                })
                .await
                .unwrap_or_default()
            },
            Msg::Headers,
        )
    }

    pub(crate) fn refresh(&mut self) {
        self.workspaces = self.store.workspaces();
        self.convs = self.store.conversations();
    }

    pub(crate) fn scroll_end(&self) -> Task<Msg> {
        self.follow_scroll()
    }

    pub fn working(&self) -> bool {
        self.live.is_some() || self.busy_tool.is_some() || self.pending.is_some()
    }

    pub(crate) fn go(&mut self, s: Screen) {
        self.pop = None;
        self.inspector = false;
        self.sk_open = false;
        self.conn_add = None;
        if self.screen != s {
            if s.has_pages() && !self.screen.has_pages() {
                self.set_back = if self.screen == Screen::Live { Screen::Chat } else { self.screen };
            }
            self.screen = s;
            self.anims.snap("enter", 0.0, 1.0);
        }
        self.anims.set("nav", s.index() as f32);
        let keys: Vec<String> = self.hover.drain().collect();
        for k in keys {
            self.anims.set(&format!("h:{k}"), 0.0);
        }
    }

    fn set_perms(&mut self, p: Perms) {
        if let Some(id) = self.cur_ws().map(|w| w.id.clone()) {
            self.store.save_workspace_perms(&id, &p);
            self.refresh();
        }
    }
}

/// The document passages that travel with the latest question: (the start of the question as it
/// will appear in the prompt, the block to add). Chosen once per question and kept, so the steps of
/// a tool loop all see the same ones.
fn with_documents(store: &Store, conv: &str, ws: Option<&Workspace>, budget: usize) -> Option<(String, String)> {
    let ws = ws?;
    let m = store.messages(conv).into_iter().rev().find(|m| m.role == "user")?;
    let typed = crate::slash::visible(&m.content).trim().to_string();
    let start: String = typed.chars().take(60).collect();
    let block = match store.kv_get(&format!("doc:{}", m.id)) {
        Some(b) => b,
        None => {
            let meaning = crate::neural::embed_query(&typed);
            let (block, sources) = store.retrieve(ws, &typed, meaning.as_deref(), budget / 2);
            store.kv_set(&format!("doc:{}", m.id), &block);
            if !sources.is_empty() {
                store.kv_set(&format!("src:{}", m.id), &serde_json::to_string(&sources).unwrap_or_default());
            }
            block
        }
    };
    (!block.is_empty()).then_some((start, block))
}

pub fn class_key(c: Class) -> &'static str {
    match c {
        Class::Memory => "memory",
        Class::Read => "read",
        Class::Write => "write",
        Class::Shell => "shell",
        Class::Web => "web",
        Class::Browser => "browser",
        Class::Computer => "computer",
        Class::Mcp => "mcp",
    }
}
