//! The studios: Open Generation, living inside Nightperch. Engines are fetched the first time
//! something needs them and repaired when they break; nothing is downloaded before that.
use crate::og::apiserver;
use crate::og::data;
use crate::og::progress;
use crate::og::media::{self, Media};
use crate::og::models;
use crate::og::engines::py_env;
use crate::og::engines::run;
use crate::og::engines::sd_cpp::{self, ProgressEvent, RuntimeInfo};
use crate::og::engines::{default_engine_for, engine_label};
use crate::og::hardware::{self, Hardware};
use crate::og::hf::{self, HfRepo, Kind, RepoDetail};
use crate::og::hftoken;
use crate::og::icons::icon;
use crate::og::store::{GalleryItem, InstalledModel, Settings, Store};
use crate::og::theme::*;
use crate::og::viewers::{image_view, mesh_view};
use iced::font::Weight;
use iced::widget::{
    button, column, container, image, mouse_area, pick_list, progress_bar, row, scrollable, slider, space, stack, text,
    text_editor, text_input, Column,
};
use iced::{Alignment, Background, Border, Color, Element, Font, Length, Padding, Subscription, Task};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[path = "app_feed.rs"]
mod feed;


fn sans() -> Font {
    Font::with_name("Segoe UI")
}
fn semi() -> Font {
    Font { weight: Weight::Semibold, ..Font::with_name("Segoe UI") }
}
fn txt<'a>(s: impl Into<String>, size: f32, c: Color) -> text::Text<'a> {
    text(s.into()).size(size).font(sans()).color(c)
}
fn bold<'a>(s: impl Into<String>, size: f32, c: Color) -> text::Text<'a> {
    text(s.into()).size(size).font(semi()).color(c)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Screen {
    Images,
    Audio,
    Video,
    Model3d,
    Gallery,
    Models,
    Settings,
}

impl Screen {
    pub const STUDIO: [Screen; 4] = [Screen::Images, Screen::Audio, Screen::Video, Screen::Model3d];

    pub fn label(self) -> &'static str {
        match self {
            Screen::Images => "Images",
            Screen::Audio => "Audio",
            Screen::Video => "Video",
            Screen::Model3d => "3D",
            Screen::Gallery => "Gallery",
            Screen::Models => "Models",
            Screen::Settings => "Settings",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            Screen::Images => "image",
            Screen::Audio => "music",
            Screen::Video => "video",
            Screen::Model3d => "box",
            Screen::Gallery => "grid",
            Screen::Models => "cpu",
            Screen::Settings => "gear",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModelChoice {
    pub id: String,
    pub label: String,
}

impl std::fmt::Display for ModelChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.label)
    }
}
impl PartialEq for ModelChoice {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}
impl Eq for ModelChoice {}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum JobKind {
    Image,
    Audio,
    Video,
    Model3d,
}

impl JobKind {
    fn db_key(self) -> &'static str {
        match self {
            JobKind::Image => "image",
            JobKind::Audio => "audio",
            JobKind::Video => "video",
            JobKind::Model3d => "3d",
        }
    }
}

#[derive(Clone, Debug)]
pub struct QueueJob {
    pub id: String,
    pub kind: JobKind,
    pub subtype: String,
    pub prompt: String,
    pub negative_prompt: String,
    pub source_image: String,
    pub model: InstalledModel,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub fps: u32,
    pub duration_secs: f32,
    pub output_ext: String,
    pub steps: u32,
    pub cfg: f32,
    pub seed: i64,
    pub status: String,
    pub progress: f32,
    pub tracker: Option<progress::Tracker>,
    pub done: bool,
    pub failed: Option<String>,
    pub offload_to_cpu: bool,
    /// fetching something before it can run
    pub fetching: bool,
    /// something was fetched, so how long it took says nothing about the next one
    pub fetched: bool,
}

impl QueueJob {
    fn eta_text(&self) -> String {
        match &self.tracker {
            _ if self.done || self.failed.is_some() => String::new(),
            None => "Queued".into(),
            Some(_) if self.fetching => "first time only".into(),
            Some(t) => t.timing(Instant::now()),
        }
    }

    /// Jobs with the same model and settings take about as long as each other.
    fn timing_key(&self) -> String {
        format!("{}|{}x{}|{}|{}|{:.0}|{}", self.model.id, self.width, self.height, self.steps, self.frames, self.duration_secs, self.offload_to_cpu)
    }
}

#[derive(Clone, Debug)]
pub struct PendingDownload {
    pub repo_id: String,
    pub file_path: Option<String>,
    pub kind: Kind,
    pub license: String,
}

#[derive(Clone, Debug)]
pub struct DownloadItem {
    pub id: String,
    pub label: String,
    pub stage: String,
    pub done: u64,
    pub total: u64,
    pub speed: u64,
    pub active: bool,
    pub finished: bool,
    pub err: Option<String>,
    pub pending: Option<PendingDownload>,
    /// an engine or model file being fetched for a job, which has a fraction and no byte counts
    pub setup: Option<f32>,
}

#[derive(Clone, Debug)]
pub enum ViewingState {
    Image { item: GalleryItem, zoom: f32 },
    Media { item: GalleryItem },
}

#[derive(Clone, Debug)]
pub enum Msg {
    Noop,
    /// a studio page is being shown, or a job asked for from outside
    Open,
    /// a page from the sidebar, and which of its tabs
    Page(Screen, u8),
    /// a generation the chat or the API asked for
    External(Ticket),
    AnimTick,
    Go(Screen),
    HwLoaded(Hardware),
    RefreshVram,
    VramTick(Option<(u64, u64)>),
    ToastDismiss,

    // Shared prompt/advanced controls
    PromptChanged(text_editor::Action),
    NegPromptChanged(String),
    WidthChanged(u32),
    HeightChanged(u32),
    SetAspect(u32, u32),
    StepsChanged(u32),
    CfgChanged(f32),
    SeedChanged(String),
    RandomSeed,
    ToggleAdvanced,
    ToggleOffload(bool),
    PickSourceImage,
    SourceImagePicked(Option<PathBuf>),
    ClearSourceImage,

    // Studio selectors & actions
    SelectImageModel(ModelChoice),
    EnqueueImage,
    AudioSubtype(&'static str),
    AudioDuration(f32),
    SelectAudioModel(ModelChoice),
    EnqueueAudio,
    VideoFrames(u32),
    VideoFps(u32),
    SelectVideoModel(ModelChoice),
    EnqueueVideo,
    MeshFormat(&'static str),
    Select3dModel(ModelChoice),
    Enqueue3d,

    // Queue
    CancelJob(String),
    JobTick(String, ProgressEvent),
    StartNextJob,

    // Engine runtimes
    InstallSdEngine,
    SdEngineProgress(String, f32),
    SdEngineDone(Result<RuntimeInfo, String>),
    InstallPyEngine,
    PyEngineProgress(String, f32),
    PyEngineDone(Result<(), String>),

    // HF Browser & Models
    HfKind(Kind),
    HfQuery(String),
    HfSearch,
    HfSearchResult(Result<Vec<HfRepo>, String>),
    HfOpenRepo(String),
    HfCloseSheet,
    HfDetailResult(Result<RepoDetail, String>),
    ModelsTab(bool),
    HfAddRepoPipeline(String, String),
    HfDownloadFile(String, String, u64, String),
    StartNextDownload,
    HfDlProgress(String, String, u64, u64, u64),
    HfDlDone(String, Result<InstalledModel, String>),
    HfCancelDownload(String),
    ToggleDlPanel,
    ClearDlHistory,
    ImportLocalModel,
    LocalModelPicked(Option<PathBuf>),
    DeleteModel(String),
    ToggleModelEngine(String),
    PickCompanion(String, &'static str),
    CompanionPicked(String, &'static str, Option<PathBuf>),

    // Gallery & Viewers
    GalleryOpen(GalleryItem),
    GalleryClose,
    GalleryZoom(f32),
    MediaLoaded(String, Media),
    PlayVideo(String),
    AudioToggle(GalleryItem),
    AudioSeek(GalleryItem, f32),
    Reveal(GalleryItem),
    PickOutDir(JobKind),
    OutDirPicked(JobKind, Option<PathBuf>),
    OpenOutDir(JobKind),
    ToggleQueuePanel(JobKind),
    DismissJob(String),
    ShowOlder,
    GalleryReuse(GalleryItem),
    GalleryVary(GalleryItem),
    GalleryExport(GalleryItem),
    GalleryExportDone(Result<String, String>),
    GalleryDelete(String),

    // Settings
    IdleUnloadChanged(u64),
    VramReserveChanged(u64),
    HfTokenInput(String),
    HfTokenSave,
    HfTokenClear,
    HfTokenChecked(Result<String, bool>),
    PickModelsDir,
    ModelsDirPicked(Option<PathBuf>),
    ApiToggle(bool),
    ApiPortInput(String),
    ApiRegenKey,
    ApiRevealKey,
    CopyText(String, &'static str),
}

pub struct App {
    /// set once the studios have been used in this run
    opened: bool,
    /// who is waiting on which job
    waiting_on: HashMap<String, tokio::sync::oneshot::Sender<Result<PathBuf, String>>>,
    pub screen: Screen,
    back_screen: Screen,
    pub models_library_tab: bool,
    pub settings_tab: u8,
    store: Store,
    settings: Settings,
    hw: Hardware,
    sd_rt: Option<RuntimeInfo>,
    sd_installing: Option<(String, f32)>,
    py_installed: bool,
    py_installing: Option<(String, f32)>,
    toast: Option<(String, bool, Instant)>,

    // Models
    models: Vec<InstalledModel>,
    hf_kind: Kind,
    hf_query: String,
    hf_searching: bool,
    hf_results: Vec<HfRepo>,
    hf_error: Option<String>,
    hf_detail: Option<RepoDetail>,
    hf_detail_loading: bool,
    downloads: Vec<DownloadItem>,
    dl_panel: bool,
    active_dl: Option<(String, Arc<AtomicBool>)>,

    // Studio state
    prompt: text_editor::Content,
    neg_prompt: String,
    source_image: String,
    width: u32,
    height: u32,
    steps: u32,
    cfg: f32,
    seed: String,
    show_advanced: bool,
    offload_to_cpu: bool,
    audio_subtype: &'static str,
    audio_duration: f32,
    video_frames: u32,
    video_fps: u32,
    mesh_format: &'static str,

    // Queue
    queue: Vec<QueueJob>,
    active_job: Option<String>,
    job_cancel: Option<Arc<AtomicBool>>,
    anim_t: f32,

    // Result cards
    media: HashMap<String, Media>,
    loading: HashSet<String>,
    player: media::Player,
    queue_panel: Option<JobKind>,
    timings: HashMap<String, progress::Timing>,
    feed_limit: usize,
    /// Each studio keeps its own unsent prompt.
    drafts: HashMap<&'static str, String>,
    draft_of: &'static str,

    // Gallery
    gallery: Vec<GalleryItem>,
    pub viewing: Option<ViewingState>,

    // Settings
    hf_token_input: String,
    hf_token_status: String,
    api_port_input: String,
    api_server: Option<apiserver::Server>,
    api_error: Option<String>,
    api_key_visible: bool,
}

impl App {
    fn queue_download(&mut self, repo_id: String, file_path: Option<String>, total: u64, license: String) {
        let fname = file_path.as_deref().map(|f| f.rsplit('/').next().unwrap_or(f).to_string()).unwrap_or_default();
        let (pretty_n, quant) = hf::pretty_model(&fname, &repo_id);
        let label = if quant.is_empty() { pretty_n.clone() } else { format!("{pretty_n} · {quant}") };
        self.downloads.push(DownloadItem {
            id: data::new_id(),
            label,
            stage: if self.active_dl.is_some() { "Queued".into() } else { String::new() },
            done: 0,
            total,
            speed: 0,
            active: false,
            finished: false,
            err: None,
            pending: Some(PendingDownload { repo_id, file_path, kind: self.hf_kind, license }),
            setup: None,
        });
        self.hf_detail = None;
        self.set_toast(format!("Queued {pretty_n}"), false);
    }

    fn switch_draft(&mut self, to: Screen) {
        let studio = |s: Screen| Screen::STUDIO.contains(&s).then(|| s.label());
        let Some(next) = studio(to) else { return };
        // the composer still holds the last studio's text while on a library page
        if next != self.draft_of {
            self.drafts.insert(self.draft_of, self.prompt.text().trim_end().to_string());
            self.prompt = text_editor::Content::with_text(self.drafts.get(next).map_or("", String::as_str));
            self.source_image.clear();
            self.draft_of = next;
        }
    }

    fn clear_composer(&mut self) {
        self.prompt = text_editor::Content::new();
        self.source_image.clear();
    }

    pub fn boot() -> (Self, Task<Msg>) {
        let store = Store::open().expect("failed to open SQLite store");
        let settings = store.load_settings();
        repair_kinds(&store, &data::models_dir());
        repair_engines(&store);
        let models = store.list_models(None);
        let gallery = store.list_gallery(None);
        let sd_rt = sd_cpp::installed();
        let py_installed = py_env::is_installed();
        let hf_token_status = if hftoken::get().is_some() {
            "Token saved (encrypted)".into()
        } else {
            "Not set (only needed for gated repos)".into()
        };
        let api_port_input = settings.api_port.to_string();
        let mut api_server = None;
        let mut api_error = None;
        if settings.api_enabled && !settings.api_key.is_empty() {
            match apiserver::start(settings.api_port, &settings.api_key) {
                Ok(s) => api_server = Some(s),
                Err(e) => api_error = Some(e),
            }
        }
        let app = Self {
            opened: false,
            waiting_on: HashMap::new(),
            screen: Screen::Images,
            back_screen: Screen::Images,
            models_library_tab: true,
            settings_tab: 0,
            store,
            settings,
            hw: Hardware::default(),
            sd_rt,
            sd_installing: None,
            py_installed,
            py_installing: None,
            toast: None,
            models,
            hf_kind: Kind::Image,
            hf_query: String::new(),
            hf_searching: false,
            hf_results: vec![],
            hf_error: None,
            hf_detail: None,
            hf_detail_loading: false,
            downloads: vec![],
            dl_panel: false,
            active_dl: None,
            prompt: text_editor::Content::new(),
            neg_prompt: String::new(),
            source_image: String::new(),
            width: 1024,
            height: 1024,
            steps: 8,
            cfg: 1.0,
            seed: String::new(),
            show_advanced: false,
            offload_to_cpu: false,
            audio_subtype: "sfx",
            audio_duration: 8.0,
            video_frames: 25,
            video_fps: 16,
            mesh_format: "obj",
            queue: vec![],
            active_job: None,
            job_cancel: None,
            anim_t: 0.0,
            media: HashMap::new(),
            loading: HashSet::new(),
            player: media::Player::new(),
            queue_panel: None,
            timings: progress::load(),
            feed_limit: 20,
            drafts: HashMap::new(),
            draft_of: "Images",
            gallery,
            viewing: None,
            hf_token_input: String::new(),
            hf_token_status,
            api_port_input,
            api_server,
            api_error,
            api_key_visible: false,
        };
        (app, Task::none())
    }

    /// The first time the studios are used in a run: look at the hardware, and bring whatever is
    /// already installed up to date. Nothing that was never needed is fetched.
    fn open(&mut self) -> Task<Msg> {
        if std::mem::replace(&mut self.opened, true) {
            return Task::none();
        }
        let hw_task = Task::perform(async { tokio::task::spawn_blocking(hardware::detect).await.unwrap_or_default() }, Msg::HwLoaded);
        let update_task = Task::perform(run::auto_update(), |_| Msg::Noop);
        Task::batch([hw_task, update_task])
    }

    /// `shown` is whether a studio page is on screen.
    pub fn subscription(&self, shown: bool) -> Subscription<Msg> {
        let mut subs = vec![Subscription::run(bridge::listen).map(Msg::External)];
        if shown {
            subs.push(iced::time::every(Duration::from_secs(5)).map(|_| Msg::RefreshVram));
        }
        if self.active_job.is_some() || (shown && self.animating()) {
            subs.push(iced::time::every(Duration::from_millis(33)).map(|_| Msg::AnimTick));
        }
        if self.toast.is_some() {
            subs.push(iced::time::every(Duration::from_secs(4)).map(|_| Msg::ToastDismiss));
        }
        Subscription::batch(subs)
    }

    pub fn busy(&self) -> bool {
        self.active_job.is_some()
    }

    pub fn gallery_len(&self) -> usize {
        self.gallery.len()
    }

    /// How far along the job someone outside the studio is waiting on: a fraction, what it is
    /// doing, and the time.
    pub fn waited_progress(&self) -> Option<(f32, String, String)> {
        let job = self.queue.iter().rev().find(|j| self.waiting_on.contains_key(&j.id) && !j.done)?;
        Some((job.progress, job.status.clone(), job.eta_text()))
    }

    /// The side bar's rows for jobs and downloads under way.
    pub fn indicators(&self) -> Vec<Element<'_, Msg>> {
        self.view_queue_indicators().into_iter().chain(self.view_dl_indicator()).collect()
    }

    /// Show a fetch in Downloads, beside the models.
    fn setup_row(&mut self, what: &str, detail: String, fraction: f32) {
        let id = format!("setup:{what}");
        if !self.downloads.iter().any(|d| d.id == id && !d.finished && d.err.is_none()) {
            self.downloads.retain(|d| d.id != id);
            self.downloads.push(DownloadItem {
                id: id.clone(),
                label: what.to_string(),
                stage: String::new(),
                done: 0,
                total: 0,
                speed: 0,
                active: true,
                finished: false,
                err: None,
                pending: None,
                setup: Some(0.0),
            });
        }
        if let Some(d) = self.downloads.iter_mut().find(|d| d.id == id) {
            d.stage = detail;
            d.setup = Some(fraction.clamp(0.0, 1.0));
        }
    }

    /// Whatever was being fetched is over: in place, or not.
    fn setup_end(&mut self, error: Option<String>) {
        for d in self.downloads.iter_mut().filter(|d| d.setup.is_some() && d.active) {
            d.active = false;
            d.stage.clear();
            match &error {
                Some(e) => d.err = Some(e.clone()),
                None => d.finished = true,
            }
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>, is_err: bool) {
        self.toast = Some((msg.into(), is_err, Instant::now()));
    }

    fn find_model(&self, id: &str) -> Option<&InstalledModel> {
        self.models.iter().find(|m| m.id == id)
    }

    fn random_seed_val(&self) -> i64 {
        self.seed
            .trim()
            .parse::<i64>()
            .unwrap_or_else(|_| (uuid::Uuid::new_v4().as_u128() % 2_147_483_647) as i64)
    }

    pub fn update(&mut self, msg: Msg) -> Task<Msg> {
        let tick = matches!(msg, Msg::AnimTick);
        let task = self.handle(msg);
        if tick {
            task
        } else {
            Task::batch([task, self.want_media()])
        }
    }

    fn handle(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            Msg::Noop => Task::none(),
            Msg::Open => self.open(),
            Msg::Page(screen, tab) => {
                let first = self.open();
                if screen == Screen::Settings {
                    self.settings_tab = tab;
                }
                let go = self.update(Msg::Go(screen));
                let tabbed = if screen == Screen::Models { self.update(Msg::ModelsTab(tab == 0)) } else { Task::none() };
                Task::batch([first, go, tabbed])
            }
            Msg::External(ticket) => {
                let Some((job, reply)) = ticket.take() else { return Task::none() };
                let first = self.open();
                self.waiting_on.insert(job.id.clone(), reply);
                self.queue.insert(0, job);
                Task::batch([first, self.update(Msg::StartNextJob)])
            }
            Msg::AnimTick => {
                // the bar keeps moving through the phases engines don't count
                if let Some(j) = self.active_job.as_ref().and_then(|id| self.queue.iter_mut().find(|j| &j.id == id)) {
                    if let Some(t) = &mut j.tracker {
                        if !j.fetching {
                            j.progress = t.fraction(Instant::now());
                        }
                    }
                }
                self.anim_t += 0.033;
                // whoever asked for a job and stopped waiting no longer wants it
                let gone: Vec<String> = self.waiting_on.iter().filter(|(_, r)| r.is_closed()).map(|(id, _)| id.clone()).collect();
                let tasks: Vec<_> = gone.into_iter().map(|id| {
                    self.waiting_on.remove(&id);
                    self.update(Msg::CancelJob(id))
                }).collect();
                Task::batch(tasks)
            }
            Msg::Go(s) => {
                self.viewing = None;
                self.queue_panel = None;
                self.feed_limit = 20;
                self.switch_draft(s);
                if self.api_server.is_some() {
                    self.gallery = self.store.list_gallery(None);
                }
                if !matches!(self.screen, Screen::Models | Screen::Settings) && matches!(s, Screen::Models | Screen::Settings) {
                    self.back_screen = self.screen;
                }
                self.screen = s;
                if s == Screen::Models && !self.models_library_tab && self.hf_results.is_empty() && !self.hf_searching {
                    return self.update(Msg::HfSearch);
                }
                Task::none()
            }
            Msg::ModelsTab(lib) => {
                self.models_library_tab = lib;
                self.hf_detail = None;
                if !lib && self.hf_results.is_empty() && !self.hf_searching {
                    return self.update(Msg::HfSearch);
                }
                Task::none()
            }
            Msg::HfCloseSheet => {
                self.hf_detail = None;
                self.hf_detail_loading = false;
                Task::none()
            }
            Msg::HwLoaded(hw) => {
                self.hw = hw;
                Task::none()
            }
            Msg::RefreshVram => {
                if self.api_server.is_some() {
                    self.gallery = self.store.list_gallery(None);
                }
                Task::perform(async { tokio::task::spawn_blocking(hardware::probe_free_vram_mb).await.ok().flatten() }, Msg::VramTick)
            }
            Msg::VramTick(Some((free, total))) => {
                if let Some(g) = self.hw.gpus.iter_mut().max_by_key(|g| g.vram_mb) {
                    g.free_vram_mb = free;
                    if total > 0 {
                        g.vram_mb = total;
                    }
                }
                Task::none()
            }
            Msg::VramTick(None) => Task::none(),
            Msg::ToastDismiss => {
                if self.toast.as_ref().is_some_and(|(_, _, t)| t.elapsed() >= Duration::from_secs(4)) {
                    self.toast = None;
                }
                Task::none()
            }

            // Shared controls
            Msg::PromptChanged(a) => { self.prompt.perform(a); Task::none() }
            Msg::NegPromptChanged(s) => { self.neg_prompt = s; Task::none() }
            Msg::WidthChanged(w) => { self.width = w; Task::none() }
            Msg::HeightChanged(h) => { self.height = h; Task::none() }
            Msg::SetAspect(w, h) => { self.width = w; self.height = h; Task::none() }
            Msg::StepsChanged(s) => { self.steps = s; Task::none() }
            Msg::CfgChanged(c) => { self.cfg = c; Task::none() }
            Msg::SeedChanged(s) => { self.seed = s; Task::none() }
            Msg::RandomSeed => { self.seed = (data::now().unsigned_abs() % 2_147_483_647).to_string(); Task::none() }
            Msg::ToggleAdvanced => { self.show_advanced = !self.show_advanced; Task::none() }
            Msg::ToggleOffload(v) => { self.offload_to_cpu = v; Task::none() }
            Msg::PickSourceImage => Task::perform(
                async {
                    rfd::AsyncFileDialog::new()
                        .set_title("Choose source image")
                        .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
                        .pick_file()
                        .await
                        .map(|h| h.path().to_path_buf())
                },
                Msg::SourceImagePicked,
            ),
            Msg::SourceImagePicked(Some(p)) => {
                self.source_image = p.to_string_lossy().to_string();
                Task::none()
            }
            Msg::SourceImagePicked(None) => Task::none(),
            Msg::ClearSourceImage => { self.source_image.clear(); Task::none() }

            // Studio selectors
            Msg::SelectImageModel(c) => { self.settings.last_image_model = c.id; self.store.save_settings(&self.settings); Task::none() }
            Msg::AudioSubtype(st) => { self.audio_subtype = st; Task::none() }
            Msg::AudioDuration(d) => { self.audio_duration = d; Task::none() }
            Msg::SelectAudioModel(c) => {
                match self.audio_subtype {
                    "speech" => self.settings.last_speech_model = c.id,
                    "music" => self.settings.last_music_model = c.id,
                    _ => self.settings.last_sfx_model = c.id,
                }
                self.store.save_settings(&self.settings);
                Task::none()
            }
            Msg::VideoFrames(f) => { self.video_frames = f; Task::none() }
            Msg::VideoFps(f) => { self.video_fps = f; Task::none() }
            Msg::SelectVideoModel(c) => { self.settings.last_video_model = c.id; self.store.save_settings(&self.settings); Task::none() }
            Msg::MeshFormat(fmt) => { self.mesh_format = fmt; Task::none() }
            Msg::Select3dModel(c) => { self.settings.last_3d_model = c.id; self.store.save_settings(&self.settings); Task::none() }

            // Enqueue jobs
            Msg::EnqueueImage => {
                let prompt = self.prompt.text().trim().to_string();
                if prompt.is_empty() {
                    self.set_toast("Enter a prompt first.", true);
                    return Task::none();
                }
                let Some(model) = self.find_model(&self.settings.last_image_model).cloned() else {
                    self.set_toast("Choose or add an image model in Models first.", true);
                    self.screen = Screen::Models;
                    return Task::none();
                };
                let job = QueueJob {
                    id: data::new_id(),
                    kind: JobKind::Image,
                    subtype: String::new(),
                    prompt,
                    negative_prompt: self.neg_prompt.clone(),
                    source_image: String::new(),
                    model,
                    width: self.width,
                    height: self.height,
                    frames: 1,
                    fps: 1,
                    duration_secs: 0.0,
                    output_ext: "png".into(),
                    steps: self.steps,
                    cfg: self.cfg,
                    seed: self.random_seed_val(),
                    status: "Queued".into(),
                    progress: 0.0,
                    tracker: None,
                    done: false,
                    failed: None,
                    offload_to_cpu: self.offload_to_cpu,
                    fetching: false,
                    fetched: false,
                };
                self.queue.insert(0, job);
                self.clear_composer();
                self.update(Msg::StartNextJob)
            }
            Msg::EnqueueAudio => {
                let prompt = self.prompt.text().trim().to_string();
                if prompt.is_empty() {
                    self.set_toast("Enter a prompt or text first.", true);
                    return Task::none();
                }
                let id = match self.audio_subtype {
                    "speech" => &self.settings.last_speech_model,
                    "music" => &self.settings.last_music_model,
                    _ => &self.settings.last_sfx_model,
                };
                let Some(model) = self.find_model(id).cloned() else {
                    self.set_toast("Choose or add an audio model in Models first.", true);
                    self.screen = Screen::Models;
                    return Task::none();
                };
                let job = QueueJob {
                    id: data::new_id(),
                    kind: JobKind::Audio,
                    subtype: self.audio_subtype.into(),
                    prompt,
                    negative_prompt: self.neg_prompt.clone(),
                    source_image: String::new(),
                    model,
                    width: 0,
                    height: 0,
                    frames: 0,
                    fps: 0,
                    duration_secs: self.audio_duration,
                    output_ext: "wav".into(),
                    steps: self.steps.max(10),
                    cfg: self.cfg,
                    seed: self.random_seed_val(),
                    status: "Queued".into(),
                    progress: 0.0,
                    tracker: None,
                    done: false,
                    failed: None,
                    offload_to_cpu: self.offload_to_cpu,
                    fetching: false,
                    fetched: false,
                };
                self.queue.insert(0, job);
                self.clear_composer();
                self.update(Msg::StartNextJob)
            }
            Msg::EnqueueVideo => {
                let prompt = self.prompt.text().trim().to_string();
                if prompt.is_empty() && self.source_image.is_empty() {
                    self.set_toast("Enter a prompt or choose a source image.", true);
                    return Task::none();
                }
                let Some(model) = self.find_model(&self.settings.last_video_model).cloned() else {
                    self.set_toast("Choose or add a video model in Models first.", true);
                    self.screen = Screen::Models;
                    return Task::none();
                };
                let job = QueueJob {
                    id: data::new_id(),
                    kind: JobKind::Video,
                    subtype: String::new(),
                    prompt,
                    negative_prompt: self.neg_prompt.clone(),
                    source_image: self.source_image.clone(),
                    model,
                    width: self.width.min(1280),
                    height: self.height.min(720),
                    frames: self.video_frames,
                    fps: self.video_fps,
                    duration_secs: 0.0,
                    output_ext: "mp4".into(),
                    steps: self.steps.max(4),
                    cfg: self.cfg,
                    seed: self.random_seed_val(),
                    status: "Queued".into(),
                    progress: 0.0,
                    tracker: None,
                    done: false,
                    failed: None,
                    offload_to_cpu: self.offload_to_cpu,
                    fetching: false,
                    fetched: false,
                };
                self.queue.insert(0, job);
                self.clear_composer();
                self.update(Msg::StartNextJob)
            }
            Msg::Enqueue3d => {
                let prompt = self.prompt.text().trim().to_string();
                if prompt.is_empty() && self.source_image.is_empty() {
                    self.set_toast("Enter a prompt or choose a source image.", true);
                    return Task::none();
                }
                let Some(model) = self.find_model(&self.settings.last_3d_model).cloned() else {
                    self.set_toast("Choose or add a 3D model in Models first.", true);
                    self.screen = Screen::Models;
                    return Task::none();
                };
                let job = QueueJob {
                    id: data::new_id(),
                    kind: JobKind::Model3d,
                    subtype: String::new(),
                    prompt,
                    negative_prompt: String::new(),
                    source_image: self.source_image.clone(),
                    model,
                    width: 0,
                    height: 0,
                    frames: 0,
                    fps: 0,
                    duration_secs: 0.0,
                    output_ext: self.mesh_format.into(),
                    steps: self.steps.max(8),
                    cfg: self.cfg,
                    seed: self.random_seed_val(),
                    status: "Queued".into(),
                    progress: 0.0,
                    tracker: None,
                    done: false,
                    failed: None,
                    offload_to_cpu: self.offload_to_cpu,
                    fetching: false,
                    fetched: false,
                };
                self.queue.insert(0, job);
                self.clear_composer();
                self.update(Msg::StartNextJob)
            }

            // Job runner
            Msg::StartNextJob => {
                if self.active_job.is_some() {
                    return Task::none();
                }
                let Some(idx) = self.queue.iter().rposition(|j| !j.done && j.failed.is_none()) else {
                    return Task::none();
                };
                let j = self.queue[idx].clone();
                let out_path = self.settings.output_dir(j.kind.db_key()).join(format!("{}.{}", j.id, j.output_ext));
                let known = self.timings.get(&j.timing_key()).copied();
                self.queue[idx].tracker = Some(progress::Tracker::new(known, Instant::now()));
                self.queue[idx].status = "Starting…".into();
                let cancel = Arc::new(AtomicBool::new(false));
                self.active_job = Some(j.id.clone());
                self.job_cancel = Some(cancel.clone());
                let request = run::Request {
                    kind: match j.kind.db_key() { "speech" | "music" | "sfx" => "audio", k => k }.into(),
                    subtype: j.subtype.clone(),
                    model: j.model.clone(),
                    prompt: j.prompt.clone(),
                    negative_prompt: j.negative_prompt.clone(),
                    source_image: j.source_image.clone(),
                    width: j.width,
                    height: j.height,
                    frames: j.frames,
                    fps: j.fps,
                    steps: j.steps,
                    cfg: j.cfg,
                    seed: j.seed,
                    duration_secs: j.duration_secs,
                    offload_to_cpu: j.offload_to_cpu,
                    output_path: out_path,
                };
                let id_worker = j.id.clone();

                Task::run(
                    iced::stream::channel(64, move |mut out: futures::channel::mpsc::Sender<Msg>| async move {
                        use futures::SinkExt;
                        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
                        let events = tx.clone();
                        tokio::spawn(async move {
                            let emit: run::Emit = Arc::new(move |ev| { let _ = events.send(ev); });
                            let done = match run::generate(request, cancel.clone(), emit).await {
                                Ok(p) => ProgressEvent::Finished(p),
                                Err(_) if cancel.load(Ordering::Relaxed) => ProgressEvent::Cancelled,
                                Err(e) => ProgressEvent::Error(e),
                            };
                            let _ = tx.send(done);
                        });
                        while let Some(ev) = rx.recv().await {
                            let last = matches!(ev, ProgressEvent::Finished(_) | ProgressEvent::Error(_) | ProgressEvent::Cancelled);
                            let _ = out.send(Msg::JobTick(id_worker.clone(), ev)).await;
                            if last {
                                break;
                            }
                        }
                    }),
                    |m| m,
                )
            }
            Msg::JobTick(id, ev) => {
                let mut next = false;
                match &ev {
                    ProgressEvent::Setup(what, detail, p) => self.setup_row(what, detail.clone(), *p),
                    ProgressEvent::Error(e) => self.setup_end(Some(e.clone())),
                    ProgressEvent::Cancelled => self.setup_end(Some("Cancelled".into())),
                    _ => self.setup_end(None),
                }
                if let Some(j) = self.queue.iter_mut().find(|j| j.id == id) {
                    match ev {
                        ProgressEvent::Setup(_, detail, p) => {
                            j.fetching = true;
                            j.fetched = true;
                            j.status = detail;
                            j.progress = p.clamp(0.0, 1.0);
                        }
                        ProgressEvent::Stage(s) => {
                            j.fetching = false;
                            if let Some(t) = &mut j.tracker {
                                t.stage(&s);
                            }
                            j.status = s;
                        }
                        ProgressEvent::Step { current, total, .. } => {
                            j.fetching = false;
                            if let Some(t) = &mut j.tracker {
                                t.step(current, total, Instant::now());
                                j.status = if t.finishing() { "Finishing up…".into() } else { format!("Step {current} of {total}") };
                                j.progress = t.fraction(Instant::now());
                            }
                        }
                        ProgressEvent::Finished(path) => {
                            if let Some(took) = j.tracker.as_ref().filter(|_| !j.fetched).and_then(|t| t.result(Instant::now())) {
                                self.timings.insert(j.timing_key(), took);
                                progress::save(&self.timings);
                            }
                            j.done = true;
                            j.progress = 1.0;
                            j.status = "Done".into();
                            let item = GalleryItem {
                                id: j.id.clone(),
                                kind: j.kind.db_key().into(),
                                prompt: j.prompt.clone(),
                                negative_prompt: j.negative_prompt.clone(),
                                model_id: j.model.id.clone(),
                                model_name: j.model.name.clone(),
                                seed: j.seed,
                                width: j.width,
                                height: j.height,
                                steps: j.steps,
                                cfg: j.cfg,
                                file_path: path.to_string_lossy().to_string(),
                                extra_json: "{}".into(),
                                created_at: data::now(),
                            };
                            self.store.add_gallery_item(&item);
                            if let Some(reply) = self.waiting_on.remove(&id) {
                                let _ = reply.send(Ok(path.clone()));
                            }
                            self.gallery.insert(0, item);
                            self.active_job = None;
                            self.job_cancel = None;
                            let saved_kind = j.kind.db_key();
                            self.set_toast(format!("Saved {saved_kind} to gallery."), false);
                            next = true;
                        }
                        ProgressEvent::Error(e) => {
                            if let Some(reply) = self.waiting_on.remove(&id) {
                                let _ = reply.send(Err(e.clone()));
                            }
                            j.failed = Some(e.clone());
                            j.status = "Failed".into();
                            self.active_job = None;
                            self.job_cancel = None;
                            self.set_toast(e, true);
                            next = true;
                        }
                        ProgressEvent::Cancelled => {
                            if let Some(reply) = self.waiting_on.remove(&id) {
                                let _ = reply.send(Err("Cancelled".into()));
                            }
                            j.failed = Some("Cancelled".into());
                            j.status = "Cancelled".into();
                            self.active_job = None;
                            self.job_cancel = None;
                            next = true;
                        }
                    }
                }
                self.queue.retain(|j| !j.done && j.failed.as_deref() != Some("Cancelled"));
                if next { self.update(Msg::StartNextJob) } else { Task::none() }
            }
            Msg::CancelJob(id) => {
                if self.active_job.as_deref() == Some(id.as_str()) {
                    if let Some(c) = &self.job_cancel {
                        c.store(true, Ordering::Relaxed);
                    }
                } else if let Some(j) = self.queue.iter_mut().find(|j| j.id == id && !j.done) {
                    j.failed = Some("Cancelled".into());
                    j.status = "Cancelled".into();
                    if let Some(reply) = self.waiting_on.remove(&id) {
                        let _ = reply.send(Err("Cancelled".into()));
                    }
                }
                self.queue.retain(|j| j.failed.as_deref() != Some("Cancelled"));
                Task::none()
            }

            // Engine installs
            Msg::InstallSdEngine => {
                if self.sd_installing.is_some() {
                    return Task::none();
                }
                let hw = self.hw.clone();
                let cancel = Arc::new(AtomicBool::new(false));
                self.sd_installing = Some(("Starting…".into(), 0.0));
                Task::run(
                    iced::stream::channel(32, move |mut out: futures::channel::mpsc::Sender<Msg>| async move {
                        use futures::SinkExt;
                        let (tx, mut rx) = tokio::sync::mpsc::channel(32);
                        tokio::spawn(async move {
                            let res = sd_cpp::install_latest(hw, cancel, |s, p| {
                                let _ = tx.try_send(Msg::SdEngineProgress(s, p));
                            })
                            .await;
                            let _ = tx.send(Msg::SdEngineDone(res)).await;
                        });
                        while let Some(m) = rx.recv().await {
                            let _ = out.send(m).await;
                        }
                    }),
                    |m| m,
                )
            }
            Msg::SdEngineProgress(s, p) => { self.setup_row("Image and video engine", s.clone(), p); self.sd_installing = Some((s, p)); Task::none() }
            Msg::SdEngineDone(res) => {
                self.sd_installing = None;
                self.setup_end(res.as_ref().err().cloned());
                match res {
                    Ok(info) => {
                        self.set_toast(format!("Installed sd.cpp ({})", info.backend), false);
                        self.sd_rt = Some(info);
                    }
                    Err(e) => {
                        self.set_toast(e.clone(), true);
                    }
                }
                Task::none()
            }
            Msg::InstallPyEngine => {
                if self.py_installing.is_some() {
                    return Task::none();
                }
                let hw = self.hw.clone();
                let cancel = Arc::new(AtomicBool::new(false));
                self.py_installing = Some(("Starting…".into(), 0.0));
                Task::run(
                    iced::stream::channel(32, move |mut out: futures::channel::mpsc::Sender<Msg>| async move {
                        use futures::SinkExt;
                        let (tx, mut rx) = tokio::sync::mpsc::channel(32);
                        tokio::spawn(async move {
                            let res = py_env::install(hw, cancel, |s, p| {
                                let _ = tx.try_send(Msg::PyEngineProgress(s, p));
                            })
                            .await;
                            let _ = tx.send(Msg::PyEngineDone(res)).await;
                        });
                        while let Some(m) = rx.recv().await {
                            let _ = out.send(m).await;
                        }
                    }),
                    |m| m,
                )
            }
            Msg::PyEngineProgress(s, p) => { self.setup_row("Python runtime", s.clone(), p); self.py_installing = Some((s, p)); Task::none() }
            Msg::PyEngineDone(res) => {
                self.py_installing = None;
                self.setup_end(res.as_ref().err().cloned());
                match res {
                    Ok(()) => {
                        self.py_installed = true;
                        self.set_toast("Managed Python runtime ready.", false);
                    }
                    Err(e) => {
                        self.set_toast(e.clone(), true);
                    }
                }
                Task::none()
            }

            // HF Browser & Models
            Msg::HfKind(k) => {
                self.hf_kind = k;
                self.hf_results.clear();
                self.hf_detail = None;
                self.update(Msg::HfSearch)
            }
            Msg::HfQuery(q) => { self.hf_query = q; Task::none() }
            Msg::HfSearch => {
                self.hf_searching = true;
                self.hf_error = None;
                Task::perform(hf::search(self.hf_query.clone(), self.hf_kind), Msg::HfSearchResult)
            }
            Msg::HfSearchResult(res) => {
                self.hf_searching = false;
                match res { Ok(l) => self.hf_results = l, Err(e) => self.hf_error = Some(e) }
                Task::none()
            }
            Msg::HfOpenRepo(id) => {
                self.hf_detail_loading = true;
                self.hf_error = None;
                Task::perform(hf::repo_detail(id, self.hf_kind), Msg::HfDetailResult)
            }
            Msg::HfDetailResult(res) => {
                self.hf_detail_loading = false;
                match res {
                    Ok(d) => {
                        if d.is_pipeline {
                            let (id, lic) = (d.id.clone(), d.license.clone());
                            self.hf_detail = None;
                            return self.update(Msg::HfAddRepoPipeline(id, lic));
                        }
                        self.hf_detail = Some(d);
                    }
                    Err(e) => self.hf_error = Some(e),
                }
                Task::none()
            }
            Msg::HfAddRepoPipeline(repo_id, license) => {
                self.queue_download(repo_id, None, 0, license);
                self.update(Msg::StartNextDownload)
            }
            Msg::HfDownloadFile(repo_id, file_path, total, license) => {
                self.queue_download(repo_id, Some(file_path), total, license);
                self.update(Msg::StartNextDownload)
            }
            Msg::StartNextDownload => {
                if self.active_dl.is_some() {
                    return Task::none();
                }
                let Some(idx) = self.downloads.iter().position(|d| !d.finished && d.err.is_none() && d.pending.is_some()) else {
                    return Task::none();
                };
                let dl_id = self.downloads[idx].id.clone();
                let p = self.downloads[idx].pending.take().unwrap();
                self.downloads[idx].active = true;
                self.downloads[idx].stage.clear();

                let cancel = Arc::new(AtomicBool::new(false));
                self.active_dl = Some((dl_id.clone(), cancel.clone()));

                Task::run(
                    iced::stream::channel(64, move |mut out: futures::channel::mpsc::Sender<Msg>| async move {
                        use futures::SinkExt;
                        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
                        let id = dl_id;
                        tokio::spawn(async move {
                            let (id_p, tx_p) = (id.clone(), tx.clone());
                            let res = models::install(p.repo_id, p.kind, p.file_path, p.license, cancel, |stage, d, t, sp| {
                                let _ = tx_p.try_send(Msg::HfDlProgress(id_p.clone(), stage, d, t, sp));
                            })
                            .await;
                            let _ = tx.send(Msg::HfDlDone(id, res)).await;
                        });
                        while let Some(m) = rx.recv().await {
                            let _ = out.send(m).await;
                        }
                    }),
                    |m| m,
                )
            }
            Msg::HfDlProgress(id, stage, d, tot, sp) => {
                if let Some(dl) = self.downloads.iter_mut().find(|x| x.id == id) {
                    dl.stage = stage;
                    dl.done = d;
                    dl.total = tot;
                    dl.speed = sp;
                }
                Task::none()
            }
            Msg::HfDlDone(id, res) => {
                self.active_dl = None;
                match res {
                    Ok(m) => {
                        if let Some(dl) = self.downloads.iter_mut().find(|x| x.id == id) {
                            dl.active = false;
                            dl.finished = true;
                            dl.total = dl.total.max(m.size_bytes);
                            dl.done = dl.total;
                            dl.speed = 0;
                            dl.stage.clear();
                        }
                        let (pretty_n, _) = hf::pretty_model(&m.name, &m.repo_id);
                        // the same repository file installed again replaces its old entry
                        for old in self.models.iter().filter(|o| o.file_path == m.file_path && o.kind == m.kind) {
                            self.store.delete_model(&old.id);
                        }
                        self.models.retain(|o| !(o.file_path == m.file_path && o.kind == m.kind));
                        self.store.add_model(&m);
                        self.models.insert(0, m);
                        self.set_toast(format!("Installed {pretty_n}"), false);
                    }
                    Err(e) => {
                        if let Some(dl) = self.downloads.iter_mut().find(|x| x.id == id) {
                            dl.active = false;
                            dl.err = Some(e.clone());
                            dl.speed = 0;
                        }
                        self.set_toast(e, true);
                    }
                }
                self.update(Msg::StartNextDownload)
            }
            Msg::HfCancelDownload(id) => {
                // what a job is waiting for stops with the job
                if id.starts_with("setup:") {
                    return match self.active_job.clone() {
                        Some(job) => self.update(Msg::CancelJob(job)),
                        None => Task::none(),
                    };
                }
                if let Some((ref active_id, ref c)) = self.active_dl {
                    if active_id == &id {
                        c.store(true, Ordering::Relaxed);
                        return Task::none();
                    }
                }
                if let Some(dl) = self.downloads.iter_mut().find(|x| x.id == id && !x.finished) {
                    dl.pending = None;
                    dl.active = false;
                    dl.err = Some("Cancelled".into());
                    dl.stage.clear();
                }
                Task::none()
            }
            Msg::ToggleDlPanel => {
                self.dl_panel = !self.dl_panel;
                Task::none()
            }
            Msg::ClearDlHistory => {
                self.downloads.retain(|d| !d.finished && d.err.is_none());
                if self.downloads.is_empty() {
                    self.dl_panel = false;
                }
                Task::none()
            }
            Msg::ImportLocalModel => Task::perform(
                async {
                    rfd::AsyncFileDialog::new()
                        .set_title("Import local model file")
                        .add_filter("Models", &["gguf", "safetensors", "onnx", "pt", "ckpt", "bin"])
                        .pick_file()
                        .await
                        .map(|h| h.path().to_path_buf())
                },
                Msg::LocalModelPicked,
            ),
            Msg::LocalModelPicked(Some(p)) => {
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("model").to_string();
                let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                let ps = p.to_string_lossy().to_string();
                // the Library tab shows no type picker, so go by the name before the tab last browsed
                let kind = Kind::guess(&name).unwrap_or(self.hf_kind);
                let engine = default_engine_for(kind, &ps).to_string();
                let m = InstalledModel {
                    id: data::new_id(),
                    name: name.clone(),
                    kind: kind.db_key().into(),
                    engine,
                    repo_id: "local".into(),
                    file_path: ps,
                    vae_path: String::new(),
                    t5xxl_path: String::new(),
                    clip_l_path: String::new(),
                    llm_path: String::new(),
                    size_bytes: size,
                    license: String::new(),
                    added_at: data::now(),
                };
                self.store.add_model(&m);
                self.models.insert(0, m);
                self.set_toast(format!("Imported {name} ({})", kind.label()), false);
                Task::none()
            }
            Msg::LocalModelPicked(None) => Task::none(),
            Msg::DeleteModel(id) => {
                self.store.delete_model(&id);
                self.models.retain(|m| m.id != id);
                Task::none()
            }
            Msg::ToggleModelEngine(id) => {
                if let Some(m) = self.models.iter_mut().find(|m| m.id == id) {
                    m.engine = match (m.kind.as_str(), m.engine.as_str()) {
                        ("image", "sd_cpp") => "diffusers".into(),
                        ("image", _) => "sd_cpp".into(),
                        ("video", "sd_cpp") => "diffusers_video".into(),
                        ("video", _) => "sd_cpp".into(),
                        _ => m.engine.clone(),
                    };
                    self.store.add_model(m);
                }
                Task::none()
            }
            Msg::PickCompanion(id, slot) => Task::perform(
                async move {
                    let p = rfd::AsyncFileDialog::new()
                        .set_title(format!("Choose {slot} companion file"))
                        .add_filter("Models", &["gguf", "safetensors", "pt"])
                        .pick_file()
                        .await
                        .map(|h| h.path().to_path_buf());
                    (id, slot, p)
                },
                |(id, slot, p)| Msg::CompanionPicked(id, slot, p),
            ),
            Msg::CompanionPicked(id, slot, Some(p)) => {
                if let Some(m) = self.models.iter_mut().find(|m| m.id == id) {
                    let ps = p.to_string_lossy().to_string();
                    match slot {
                        "vae" => m.vae_path = ps,
                        "t5xxl" => m.t5xxl_path = ps,
                        "clip_l" => m.clip_l_path = ps,
                        "llm" => m.llm_path = ps,
                        _ => {}
                    }
                    self.store.update_model_companions(&m.id, &m.vae_path, &m.t5xxl_path, &m.clip_l_path, &m.llm_path);
                    self.set_toast(format!("Linked {slot} file."), false);
                }
                Task::none()
            }
            Msg::CompanionPicked(_, _, None) => Task::none(),

            // Gallery & Viewers
            Msg::GalleryOpen(item) => {
                self.viewing = Some(if item.kind == "image" {
                    ViewingState::Image { item, zoom: 1.0 }
                } else {
                    ViewingState::Media { item }
                });
                Task::none()
            }
            Msg::GalleryClose => { self.viewing = None; Task::none() }
            Msg::GalleryZoom(z) => {
                if let Some(ViewingState::Image { zoom, .. }) = &mut self.viewing {
                    *zoom = z.clamp(0.25, 4.0);
                }
                Task::none()
            }
            Msg::MediaLoaded(id, m) => {
                self.loading.remove(&id);
                self.media.insert(id, m);
                Task::none()
            }
            Msg::PlayVideo(id) => self.play_video(&id),
            Msg::AudioToggle(item) => {
                self.player.toggle(&item);
                Task::none()
            }
            Msg::AudioSeek(item, from) => {
                self.player.play(&item, from);
                Task::none()
            }
            Msg::Reveal(item) => {
                reveal(std::path::Path::new(&item.file_path), true);
                Task::none()
            }
            Msg::OpenOutDir(kind) => {
                reveal(&self.settings.output_dir(kind.db_key()), false);
                Task::none()
            }
            Msg::PickOutDir(kind) => {
                let start = self.settings.output_dir(kind.db_key());
                Task::perform(
                    async move {
                        rfd::AsyncFileDialog::new()
                            .set_title("Save this studio's results to")
                            .set_directory(start)
                            .pick_folder()
                            .await
                            .map(|f| f.path().to_path_buf())
                    },
                    move |p| Msg::OutDirPicked(kind, p),
                )
            }
            Msg::OutDirPicked(kind, Some(p)) => {
                let dir = p.to_string_lossy().to_string();
                match kind {
                    JobKind::Image => self.settings.out_image = dir,
                    JobKind::Audio => self.settings.out_audio = dir,
                    JobKind::Video => self.settings.out_video = dir,
                    JobKind::Model3d => self.settings.out_3d = dir,
                }
                self.store.save_settings(&self.settings);
                Task::none()
            }
            Msg::OutDirPicked(_, None) => Task::none(),
            Msg::ToggleQueuePanel(kind) => {
                self.queue_panel = if self.queue_panel == Some(kind) { None } else { Some(kind) };
                Task::none()
            }
            Msg::DismissJob(id) => {
                self.queue.retain(|j| j.id != id);
                Task::none()
            }
            Msg::ShowOlder => {
                self.feed_limit += 20;
                Task::none()
            }
            Msg::GalleryReuse(item) => {
                self.prompt = text_editor::Content::with_text(&item.prompt);
                self.neg_prompt = item.negative_prompt;
                if item.width > 0 { self.width = item.width; }
                if item.height > 0 { self.height = item.height; }
                if item.steps > 0 { self.steps = item.steps; }
                self.cfg = item.cfg;
                self.seed = item.seed.to_string();
                self.viewing = None;
                let prompt = std::mem::replace(&mut self.prompt, text_editor::Content::new());
                self.switch_draft(match item.kind.as_str() {
                    "audio" => Screen::Audio,
                    "video" => Screen::Video,
                    "3d" => Screen::Model3d,
                    _ => Screen::Images,
                });
                self.prompt = prompt;
                self.screen = match item.kind.as_str() {
                    "audio" => Screen::Audio,
                    "video" => Screen::Video,
                    "3d" => Screen::Model3d,
                    _ => Screen::Images,
                };
                self.set_toast("Settings loaded into studio.", false);
                Task::none()
            }
            Msg::GalleryVary(item) => {
                self.prompt = text_editor::Content::with_text(&item.prompt);
                self.neg_prompt = item.negative_prompt;
                self.seed.clear();
                self.viewing = None;
                let prompt = std::mem::replace(&mut self.prompt, text_editor::Content::new());
                self.switch_draft(match item.kind.as_str() {
                    "audio" => Screen::Audio,
                    "video" => Screen::Video,
                    "3d" => Screen::Model3d,
                    _ => Screen::Images,
                });
                self.prompt = prompt;
                self.screen = match item.kind.as_str() {
                    "audio" => Screen::Audio,
                    "video" => Screen::Video,
                    "3d" => Screen::Model3d,
                    _ => Screen::Images,
                };
                self.set_toast("Loaded with random seed.", false);
                Task::none()
            }
            Msg::GalleryExport(item) => {
                let src = PathBuf::from(&item.file_path);
                let ext = src.extension().and_then(|s| s.to_str()).unwrap_or("bin").to_string();
                let suggested = format!("opengeneration-{}.{ext}", item.id);
                let kind = item.kind.clone();
                Task::perform(
                    async move {
                        let dialog = rfd::AsyncFileDialog::new().set_file_name(&suggested);
                        let Some(dst) = dialog.save_file().await else {
                            return Err("Export cancelled.".into());
                        };
                        let dst_path = dst.path().to_path_buf();
                        if kind == "image" {
                            tokio::task::spawn_blocking(move || image_view::export_image(&src, &dst_path))
                                .await
                                .map_err(|e| e.to_string())??;
                        } else {
                            std::fs::copy(&src, &dst_path).map_err(|e| e.to_string())?;
                        }
                        Ok(format!("Exported to {}", dst.path().display()))
                    },
                    Msg::GalleryExportDone,
                )
            }
            Msg::GalleryExportDone(res) => {
                match res {
                    Ok(s) => self.set_toast(s, false),
                    Err(e) if e != "Export cancelled." => self.set_toast(e, true),
                    _ => {}
                }
                Task::none()
            }
            Msg::GalleryDelete(id) => {
                if let Some(pos) = self.gallery.iter().position(|g| g.id == id) {
                    let item = self.gallery.remove(pos);
                    if self.player.now().id == id {
                        self.player.stop();
                    }
                    let _ = std::fs::remove_file(&item.file_path);
                }
                self.media.remove(&id);
                self.store.delete_gallery_item(&id);
                self.viewing = None;
                Task::none()
            }

            // Settings
            Msg::IdleUnloadChanged(s) => { self.settings.idle_unload_secs = s; self.store.save_settings(&self.settings); Task::none() }
            Msg::VramReserveChanged(mb) => { self.settings.vram_reserve_mb = mb; self.store.save_settings(&self.settings); Task::none() }
            Msg::HfTokenInput(s) => { self.hf_token_input = s; Task::none() }
            Msg::HfTokenSave => {
                let tok = self.hf_token_input.trim().to_string();
                if tok.is_empty() { return Task::none(); }
                if let Err(e) = hftoken::set(Some(&tok)) {
                    self.set_toast(e, true);
                    return Task::none();
                }
                self.hf_token_input.clear();
                self.hf_token_status = "Checking with huggingface.co…".into();
                Task::perform(hftoken::account(tok), Msg::HfTokenChecked)
            }
            Msg::HfTokenClear => { let _ = hftoken::set(None); self.hf_token_status = "Removed.".into(); Task::none() }
            Msg::HfTokenChecked(res) => {
                self.hf_token_status = match res {
                    Ok(user) => format!("Signed in as {user} (stored encrypted)"),
                    Err(true) => "Saved, but Hugging Face rejected this token.".into(),
                    Err(false) => "Saved (could not verify right now).".into(),
                };
                Task::none()
            }
            Msg::PickModelsDir => Task::perform(
                async { rfd::AsyncFileDialog::new().set_title("Choose models folder").pick_folder().await.map(|f| f.path().to_path_buf()) },
                Msg::ModelsDirPicked,
            ),
            Msg::ModelsDirPicked(Some(p)) => {
                if let Err(e) = data::set_models_dir(Some(&p)) {
                    self.set_toast(e.to_string(), true);
                } else {
                    self.set_toast("Models folder updated.", false);
                }
                Task::none()
            }
            Msg::ModelsDirPicked(None) => Task::none(),
            Msg::ApiToggle(enabled) => {
                self.settings.api_enabled = enabled;
                if enabled && self.settings.api_key.len() < 16 {
                    self.settings.api_key = apiserver::new_key();
                }
                self.api_server = None;
                self.api_error = None;
                if enabled {
                    match apiserver::start(self.settings.api_port, &self.settings.api_key) {
                        Ok(s) => self.api_server = Some(s),
                        Err(e) => { self.api_error = Some(e); self.settings.api_enabled = false; }
                    }
                }
                self.store.save_settings(&self.settings);
                Task::none()
            }
            Msg::ApiPortInput(s) => {
                self.api_port_input = s.clone();
                if let Ok(p) = s.trim().parse::<u16>() {
                    if p >= 1024 {
                        self.settings.api_port = p;
                        self.store.save_settings(&self.settings);
                    }
                }
                Task::none()
            }
            Msg::ApiRegenKey => {
                self.settings.api_key = apiserver::new_key();
                self.store.save_settings(&self.settings);
                if self.settings.api_enabled {
                    self.api_server = None;
                    match apiserver::start(self.settings.api_port, &self.settings.api_key) {
                        Ok(s) => self.api_server = Some(s),
                        Err(e) => self.api_error = Some(e),
                    }
                }
                self.set_toast("Generated new API key.", false);
                Task::none()
            }
            Msg::ApiRevealKey => {
                self.api_key_visible = !self.api_key_visible;
                Task::none()
            }
            Msg::CopyText(text, label) => {
                self.set_toast(format!("Copied {label}."), false);
                iced::clipboard::write(text)
            }
        }
    }

    /// The studio page that is showing, with its sheets and panels over it.
    pub fn view(&self) -> Element<'_, Msg> {
        let content: Element<'_, Msg> = if let Some(ref v) = self.viewing {
            match v {
                ViewingState::Image { item, zoom } => self.view_image_viewer(item, *zoom),
                ViewingState::Media { item } => self.view_media_viewer(item),
            }
        } else {
            match self.screen {
                Screen::Images => self.view_images(),
                Screen::Audio => self.view_audio(),
                Screen::Video => self.view_video(),
                Screen::Model3d => self.view_3d(),
                Screen::Gallery => self.view_gallery(),
                Screen::Models => self.view_models(),
                Screen::Settings => self.view_settings(),
            }
        };

        let page = container(content).width(Length::Fill).height(Length::Fill).padding(Padding::from([20.0, 26.0]));
        let mut layers: Vec<Element<'_, Msg>> = vec![page.into()];
        if let Some(sheet) = self.view_download_sheet() {
            layers.push(sheet);
        }
        if self.dl_panel && !self.downloads.is_empty() {
            layers.push(self.view_dl_panel());
        }
        if let Some(panel) = self.queue_panel.and_then(|k| self.view_queue_panel(k)) {
            layers.push(panel);
        }
        if let Some((ref t, is_err, _)) = self.toast {
            let col = if is_err { RED } else { TEAL };
            let pill = container(
                row![icon(if is_err { "x" } else { "check" }, 15.0, col), txt(t.clone(), 13.0, TEXT)]
                    .spacing(10)
                    .align_y(Alignment::Center),
            )
            .padding(Padding::from([11.0, 15.0]))
            .max_width(440)
            .style(toast_style());
            layers.push(
                container(pill)
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .align_x(Alignment::End)
                    .align_y(Alignment::End)
                    .padding(Padding { top: 0.0, right: 22.0, bottom: 22.0, left: 0.0 })
                    .into(),
            );
        }
        stack(layers).width(Length::Fill).height(Length::Fill).into()
    }

    fn primary_btn<'a>(&self, label: impl Into<String>, msg: Msg) -> Element<'a, Msg> {
        button(bold(label, 13.5, ON_PRIMARY))
            .padding(Padding::from([10.0, 20.0]))
            .style(|_t, status| {
                let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
                button::Style {
                    background: Some(Background::Color(if hover { hex(0xFFFFFF) } else { PRIMARY })),
                    border: Border { radius: 999.0.into(), ..Default::default() },
                    ..Default::default()
                }
            })
            .on_press(msg)
            .into()
    }

    fn tonal_btn<'a>(&self, label: impl Into<String>, msg: Msg) -> Element<'a, Msg> {
        button(txt(label, 13.0, TEXT))
            .padding(Padding::from([8.0, 14.0]))
            .style(|_t, status| {
                let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
                button::Style {
                    background: Some(Background::Color(if hover { SURFACE3 } else { alpha(SURFACE3, 0.6) })),
                    border: Border { radius: 999.0.into(), ..Default::default() },
                    ..Default::default()
                }
            })
            .on_press(msg)
            .into()
    }

    fn engine_badges(&self) -> Element<'_, Msg> {
        let sd: Element<'_, Msg> = if let Some(ref rt) = self.sd_rt {
            container(txt(format!("sd.cpp {}", rt.backend), 11.5, TEAL))
                .padding(Padding::from([4.0, 9.0]))
                .style(card_plain(alpha(TEAL, 0.12), 999.0))
                .into()
        } else if let Some((ref st, f)) = self.sd_installing {
            row![txt(st.clone(), 11.5, MUTED), space().width(6), progress_bar(0.0..=1.0, f).length(80).girth(4.0)].align_y(Alignment::Center).into()
        } else {
            self.tonal_btn("Install sd.cpp", Msg::InstallSdEngine)
        };
        let py: Element<'_, Msg> = if self.py_installed {
            container(txt("Python ready", 11.5, TEAL))
                .padding(Padding::from([4.0, 9.0]))
                .style(card_plain(alpha(TEAL, 0.12), 999.0))
                .into()
        } else if let Some((ref st, f)) = self.py_installing {
            row![txt(st.clone(), 11.5, MUTED), space().width(6), progress_bar(0.0..=1.0, f).length(80).girth(4.0)].align_y(Alignment::Center).into()
        } else {
            self.tonal_btn("Install Python runtime", Msg::InstallPyEngine)
        };
        row![sd, space().width(6), py].align_y(Alignment::Center).into()
    }

    fn model_picker_row(&self, kind_filter: &[&str], selected_id: &str, on_select: fn(ModelChoice) -> Msg, empty_msg: &str) -> Element<'_, Msg> {
        let choices: Vec<ModelChoice> = self
            .models
            .iter()
            .filter(|m| kind_filter.contains(&m.kind.as_str()))
            .map(|m| {
                let (pretty, quant) = hf::pretty_model(&m.name, &m.repo_id);
                let label = if quant.is_empty() { pretty } else { format!("{pretty} · {quant}") };
                ModelChoice { id: m.id.clone(), label }
            })
            .collect();
        if choices.is_empty() {
            return container(txt(empty_msg.to_string(), 12.5, FAINT))
                .padding(Padding::from([7.0, 12.0]))
                .style(card_tonal(SURFACE2, 10.0))
                .into();
        }
        let selected = choices.iter().find(|c| c.id == selected_id).cloned();
        pick_list(choices, selected, on_select)
            .placeholder("Select model…")
            .padding(Padding::from([7.0, 12.0]))
            .text_size(13.0)
            .width(Length::Fixed(320.0))
            .style(pick_style)
            .menu_style(pick_menu_style)
            .into()
    }

    fn advanced_box(&self) -> Element<'_, Msg> {
        container(
            column![
                row![
                    column![
                        txt("Negative prompt", 12.0, MUTED),
                        text_input("What to avoid…", &self.neg_prompt).on_input(Msg::NegPromptChanged).padding(9).style(input_style),
                    ]
                    .spacing(4)
                    .width(Length::FillPortion(2)),
                    space().width(12),
                    column![
                        txt("Seed (empty = random)", 12.0, MUTED),
                        row![
                            text_input("Random", &self.seed).on_input(Msg::SeedChanged).padding(9).style(input_style),
                            space().width(6),
                            self.tonal_btn("Dice", Msg::RandomSeed),
                        ]
                        .align_y(Alignment::Center),
                    ]
                    .spacing(4)
                    .width(Length::FillPortion(1)),
                ],
                space().height(8),
                row![
                    column![
                        txt(format!("CFG Scale: {:.1}", self.cfg), 12.0, MUTED),
                        slider(1.0..=15.0, self.cfg, Msg::CfgChanged).step(0.5_f32).style(slider_style),
                    ]
                    .spacing(4)
                    .width(Length::Fixed(240.0)),
                    space().width(24),
                    button(txt(
                        if self.offload_to_cpu { "✓ Offload to RAM (slower, less VRAM)" } else { "Offload to RAM (slower, less VRAM)" },
                        12.5,
                        if self.offload_to_cpu { TEAL } else { MUTED },
                    ))
                    .padding(Padding::from([6.0, 12.0]))
                    .style(|_, _| button::Style {
                        background: Some(Background::Color(SURFACE2)),
                        border: Border { color: OUTLINE, width: 1.0, radius: 8.0.into() },
                        ..Default::default()
                    })
                    .on_press(Msg::ToggleOffload(!self.offload_to_cpu)),
                ]
                .align_y(Alignment::Center),
            ]
            .spacing(6),
        )
        .padding(14)
        .width(Length::Fill)
        .style(card_tonal(SURFACE, 12.0))
        .into()
    }

    fn chip_btn<'a>(&self, label: impl Into<String>, active: bool, msg: Msg) -> Element<'a, Msg> {
        button(txt(label, 12.0, if active { TEXT } else { MUTED }))
            .padding(Padding::from([5.0, 11.0]))
            .style(move |_t, status| {
                let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
                button::Style {
                    background: Some(Background::Color(if active {
                        alpha(PRIMARY, 0.14)
                    } else if hover {
                        alpha(SURFACE3, 0.7)
                    } else {
                        Color::TRANSPARENT
                    })),
                    border: Border { radius: 999.0.into(), ..Default::default() },
                    ..Default::default()
                }
            })
            .on_press(msg)
            .into()
    }

    fn view_images(&self) -> Element<'_, Msg> {
        // Minimal top strip: model picker + engine status
        let model_row = self.model_picker_row(
            &["image"],
            &self.settings.last_image_model,
            Msg::SelectImageModel,
            "No image models installed yet. Browse Hugging Face to pick one.",
        );
        let mut composer_col = Column::new().spacing(8).width(Length::Fill).max_width(820.0);
        if self.show_advanced {
            let size_sliders = container(
                column![
                    row![
                        column![txt(format!("Width: {}", self.width), 12.0, MUTED), slider(256..=2048, self.width, Msg::WidthChanged).step(64u32).style(slider_style)].spacing(4).width(Length::Fill),
                        space().width(14),
                        column![txt(format!("Height: {}", self.height), 12.0, MUTED), slider(256..=2048, self.height, Msg::HeightChanged).step(64u32).style(slider_style)].spacing(4).width(Length::Fill),
                        space().width(14),
                        column![txt(format!("Steps: {}", self.steps), 12.0, MUTED), slider(1..=50, self.steps, Msg::StepsChanged).style(slider_style)].spacing(4).width(Length::Fill),
                    ],
                    space().height(8),
                    self.advanced_box(),
                ]
                .spacing(4),
            )
            .padding(12)
            .width(Length::Fill)
            .style(card_tonal(SURFACE, 14.0));
            composer_col = composer_col.push(size_sliders);
        }

        let prompt_editor = text_editor(&self.prompt)
            .placeholder("Describe the image you want to create…")
            .on_action(Msg::PromptChanged)
            .height(Length::Fixed(76.0))
            .padding(Padding::from([10.0, 12.0]))
            .style(|_t, _s| iced::widget::text_editor::Style {
                background: Background::Color(Color::TRANSPARENT),
                border: Border::default(),
                placeholder: FAINT,
                value: TEXT,
                selection: alpha(PRIMARY, 0.35),
            });

        let bar = row![
            self.chip_btn("1:1", self.width == 1024 && self.height == 1024, Msg::SetAspect(1024, 1024)),
            self.chip_btn("16:9", self.width == 1344 && self.height == 768, Msg::SetAspect(1344, 768)),
            self.chip_btn("9:16", self.width == 768 && self.height == 1344, Msg::SetAspect(768, 1344)),
            self.chip_btn("4:3", self.width == 1152 && self.height == 896, Msg::SetAspect(1152, 896)),
            space().width(6),
            self.chip_btn(format!("{} steps", self.steps), self.show_advanced, Msg::ToggleAdvanced),
            self.chip_btn("Settings", self.show_advanced, Msg::ToggleAdvanced),
            space().width(Length::Fill),
            self.primary_btn("Generate", Msg::EnqueueImage),
        ]
        .spacing(4)
        .align_y(Alignment::Center);

        let composer = container(column![prompt_editor, bar].spacing(6))
            .padding(Padding::from([8.0, 12.0]))
            .width(Length::Fill)
            .style(card_tonal(SURFACE, 18.0));
        composer_col = composer_col.push(composer);

        self.studio(JobKind::Image, model_row, ("Create an image", "Write a prompt below and press Generate. Everything runs locally on your GPU."), composer_col.into())
    }

    fn np_page<'a>(&self, title: &'a str, sub: &'a str, action: Element<'a, Msg>, body: Element<'a, Msg>) -> Element<'a, Msg> {
        let head = row![
            column![bold(title, 30.0, TEXT), txt(sub, 13.5, MUTED)].spacing(6).width(Length::Fill),
            action,
        ]
        .spacing(16)
        .align_y(Alignment::Center);
        let col = container(column![head, body].spacing(26))
            .max_width(900.0)
            .width(Length::Fill)
            .padding(Padding { top: 22.0, bottom: 54.0, left: 28.0, right: 28.0 });
        scrollable(container(col).center_x(Length::Fill))
            .style(scroll_style)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn np_hair<'a>(&self) -> Element<'a, Msg> {
        container(space())
            .width(Length::Fill)
            .height(1)
            .style(|_| container::Style { background: Some(Background::Color(alpha(Color::WHITE, 0.055))), ..Default::default() })
            .into()
    }

    fn np_card<'a>(&self, title: &'a str, rows: Vec<Element<'a, Msg>>) -> Element<'a, Msg> {
        let mut c: Column<'a, Msg> = Column::new().width(Length::Fill);
        for (i, r) in rows.into_iter().enumerate() {
            if i > 0 {
                c = c.push(self.np_hair());
            }
            c = c.push(r);
        }
        let body = container(c)
            .padding(Padding::from([4.0, 18.0]))
            .width(Length::Fill)
            .style(|_| container::Style {
                background: Some(Background::Color(hex(0x212125))),
                border: Border { color: alpha(Color::WHITE, 0.055), width: 1.0, radius: 14.0.into() },
                ..Default::default()
            });
        if title.is_empty() {
            body.into()
        } else {
            column![
                container(txt(title.to_uppercase(), 10.5, FAINT)).padding(Padding { bottom: 6.0, left: 4.0, top: 0.0, right: 0.0 }),
                body,
            ]
            .width(Length::Fill)
            .into()
        }
    }

    fn np_glyph<'a>(&self, ic: &'static str, c: Color) -> Element<'a, Msg> {
        container(icon(ic, 17.0, c))
            .width(38)
            .height(38)
            .center_x(38)
            .center_y(38)
            .style(card_plain(alpha(c, 0.09), 12.0))
            .into()
    }

    fn view_dl_indicator(&self) -> Option<Element<'_, Msg>> {
        if self.downloads.is_empty() {
            return None;
        }
        let active_item = self.downloads.iter().find(|d| d.active).or_else(|| self.downloads.iter().find(|d| !d.finished && d.err.is_none()));
        let queued_count = self.downloads.iter().filter(|d| !d.finished && d.err.is_none()).count();
        let active = active_item.is_some();
        let errs = self.downloads.iter().any(|d| d.err.as_deref().is_some_and(|e| e != "Cancelled"));
        let cur = active_item.or_else(|| self.downloads.last())?;
        let frac = if cur.finished { 1.0 } else if let Some(f) = cur.setup { f } else if cur.total > 0 { (cur.done as f32 / cur.total as f32).clamp(0.0, 1.0) } else { 0.0 };
        let col = if active { PRIMARY } else if errs { RED } else { TEAL };
        let right: Element<'_, Msg> = if active {
            let pct = format!("{:.0}%", frac * 100.0);
            let txt_r = if queued_count > 1 { format!("{pct} (+{})", queued_count - 1) } else { pct };
            txt(txt_r, 11.5, MUTED).into()
        } else {
            icon(if errs { "x" } else { "check" }, 13.0, col)
        };
        let label = if !cur.stage.is_empty() && cur.setup.is_none() { cur.stage.clone() } else { cur.label.clone() };
        let mut body = column![
            row![icon("download", 14.0, col), txt(label, 12.5, TEXT).width(Length::Fill), right]
                .spacing(8)
                .align_y(Alignment::Center),
            progress_bar(0.0..=1.0, frac).girth(3.0),
        ]
        .spacing(8);
        if active && cur.speed > 0 {
            body = body.push(txt(format!("{}/s", data::fmt_bytes(cur.speed)), 11.0, FAINT));
        }
        let open = self.dl_panel;
        Some(
            button(body)
                .width(Length::Fill)
                .padding(Padding::from([10.0, 12.0]))
                .style(move |_t, status| {
                    let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
                    button::Style {
                        background: Some(Background::Color(alpha(SURFACE3, if open || hover { 0.7 } else { 0.35 }))),
                        border: Border { radius: 14.0.into(), ..Default::default() },
                        ..Default::default()
                    }
                })
                .on_press(Msg::ToggleDlPanel)
                .into(),
        )
    }

    fn view_dl_panel(&self) -> Element<'_, Msg> {
        let mut rows = Column::new().spacing(14).width(Length::Fill);
        let clear = button(txt("Clear", 12.0, MUTED))
            .padding(Padding::from([4.0, 10.0]))
            .style(|_t, status| {
                let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
                button::Style {
                    background: Some(Background::Color(if hover { SURFACE3 } else { Color::TRANSPARENT })),
                    border: Border { radius: 8.0.into(), ..Default::default() },
                    ..Default::default()
                }
            })
            .on_press(Msg::ClearDlHistory);
        let head = row![bold("Downloads", 14.0, TEXT), space().width(Length::Fill), clear].align_y(Alignment::Center);

        for d in self.downloads.iter().rev() {
            let frac = if d.finished { 1.0 } else if let Some(f) = d.setup { f } else if d.total > 0 { (d.done as f32 / d.total as f32).clamp(0.0, 1.0) } else { 0.0 };
            let (status, col): (String, Color) = if let Some(ref e) = d.err {
                (e.clone(), if e == "Cancelled" { FAINT } else { RED })
            } else if d.setup.is_some() {
                (if d.finished { "Done".into() } else { d.stage.clone() }, if d.finished { FAINT } else { MUTED })
            } else if d.finished {
                (format!("Done · {}", data::fmt_bytes(d.total)), FAINT)
            } else if !d.active {
                ("Queued".into(), FAINT)
            } else {
                let st = if d.stage.is_empty() { String::new() } else { format!("{} · ", d.stage) };
                let sp = if d.speed > 0 { format!(" · {}/s", data::fmt_bytes(d.speed)) } else { String::new() };
                (format!("{st}{} of {}{sp}", data::fmt_bytes(d.done), data::fmt_bytes(d.total)), MUTED)
            };
            let mut top = row![txt(d.label.clone(), 13.5, TEXT).width(Length::Fill)].align_y(Alignment::Center);
            if !d.finished && d.err.is_none() {
                top = top.push(
                    button(icon("x", 13.0, MUTED))
                        .padding(6)
                        .style(|_, _| button::Style { background: None, ..Default::default() })
                        .on_press(Msg::HfCancelDownload(d.id.clone())),
                );
            }
            rows = rows.push(column![top, progress_bar(0.0..=1.0, frac).girth(3.0), txt(status, 11.5, col)].spacing(6));
        }

        let panel = container(column![head, scrollable(rows).style(scroll_style).height(Length::Shrink)].spacing(14))
            .padding(16)
            .width(Length::Fixed(340.0))
            .max_height(420.0)
            .style(|_| container::Style {
                background: Some(Background::Color(hex(0x202024))),
                border: Border { color: alpha(Color::WHITE, 0.07), width: 1.0, radius: 16.0.into() },
                shadow: iced::Shadow {
                    color: Color { a: 0.5, ..Color::BLACK },
                    offset: iced::Vector::new(0.0, 8.0),
                    blur_radius: 28.0,
                },
                ..Default::default()
            });

        let placed = container(mouse_area(panel).on_press(Msg::Noop))
            .align_x(Alignment::Start)
            .align_y(Alignment::End)
            .width(Length::Fill)
            .height(Length::Fill)
            .padding(Padding { left: 10.0, bottom: 18.0, top: 0.0, right: 0.0 });

        let scrim = mouse_area(container(space()).width(Length::Fill).height(Length::Fill))
            .on_press(Msg::ToggleDlPanel);

        stack![scrim, placed].width(Length::Fill).height(Length::Fill).into()
    }

    fn np_setting_row<'a>(&self, label: &'a str, sub: impl Into<String>, ctrl: Element<'a, Msg>) -> Element<'a, Msg> {
        container(
            row![
                column![bold(label, 14.0, TEXT), txt(sub, 12.0, MUTED)].spacing(3).width(Length::Fill),
                ctrl,
            ]
            .spacing(16)
            .align_y(Alignment::Center),
        )
        .padding(Padding::from([14.0, 4.0]))
        .width(Length::Fill)
        .into()
    }

    fn view_audio(&self) -> Element<'_, Msg> {
        let (kind_filter, sel_id): (&[&str], &str) = match self.audio_subtype {
            "speech" => (&["speech"], &self.settings.last_speech_model),
            "music" => (&["music"], &self.settings.last_music_model),
            _ => (&["sfx"], &self.settings.last_sfx_model),
        };
        let model_row = self.model_picker_row(kind_filter, sel_id, Msg::SelectAudioModel, "No audio model installed");
        let mut composer_col = Column::new().spacing(8).width(Length::Fill).max_width(820.0);
        if self.show_advanced {
            let extra = container(
                column![
                    row![
                        column![txt(format!("Duration: {:.0}s", self.audio_duration), 12.0, MUTED), slider(2.0..=60.0, self.audio_duration, Msg::AudioDuration).step(1.0_f32).style(slider_style)].spacing(4).width(Length::Fill),
                        space().width(16),
                        column![txt(format!("Steps: {}", self.steps.max(10)), 12.0, MUTED), slider(10..=100, self.steps.max(10), Msg::StepsChanged).style(slider_style)].spacing(4).width(Length::Fill),
                    ],
                    space().height(8),
                    self.advanced_box(),
                ]
                .spacing(4),
            )
            .padding(12)
            .width(Length::Fill)
            .style(card_tonal(SURFACE, 14.0));
            composer_col = composer_col.push(extra);
        }

        let prompt_editor = text_editor(&self.prompt)
            .placeholder(if self.audio_subtype == "speech" { "Enter text to speak…" } else { "Describe the sound or music…" })
            .on_action(Msg::PromptChanged)
            .height(Length::Fixed(76.0))
            .padding(Padding::from([10.0, 12.0]))
            .style(|_t, _s| iced::widget::text_editor::Style {
                background: Background::Color(Color::TRANSPARENT),
                border: Border::default(),
                placeholder: FAINT,
                value: TEXT,
                selection: alpha(PRIMARY, 0.35),
            });

        let bar = row![
            self.chip_btn("Speech", self.audio_subtype == "speech", Msg::AudioSubtype("speech")),
            self.chip_btn("Music", self.audio_subtype == "music", Msg::AudioSubtype("music")),
            self.chip_btn("SFX", self.audio_subtype == "sfx", Msg::AudioSubtype("sfx")),
            space().width(6),
            self.chip_btn("5s", (self.audio_duration - 5.0).abs() < 0.5, Msg::AudioDuration(5.0)),
            self.chip_btn("10s", (self.audio_duration - 10.0).abs() < 0.5, Msg::AudioDuration(10.0)),
            self.chip_btn("30s", (self.audio_duration - 30.0).abs() < 0.5, Msg::AudioDuration(30.0)),
            space().width(6),
            self.chip_btn("Settings", self.show_advanced, Msg::ToggleAdvanced),
            space().width(Length::Fill),
            self.primary_btn("Generate", Msg::EnqueueAudio),
        ]
        .spacing(4)
        .align_y(Alignment::Center);

        composer_col = composer_col.push(
            container(column![prompt_editor, bar].spacing(6))
                .padding(Padding::from([8.0, 12.0]))
                .width(Length::Fill)
                .style(card_tonal(SURFACE, 18.0)),
        );

        self.studio(JobKind::Audio, model_row, ("Create audio", "Generate speech, music, or sound effects locally."), composer_col.into())
    }

    fn view_video(&self) -> Element<'_, Msg> {
        let model_row = self.model_picker_row(&["video"], &self.settings.last_video_model, Msg::SelectVideoModel, "No video model installed");
        let mut composer_col = Column::new().spacing(8).width(Length::Fill).max_width(820.0);
        if self.show_advanced {
            let extra = container(
                column![
                    row![
                        column![txt(format!("Width: {}", self.width.min(1280)), 12.0, MUTED), slider(256..=1280, self.width.min(1280), Msg::WidthChanged).step(64u32).style(slider_style)].spacing(4).width(Length::Fill),
                        space().width(12),
                        column![txt(format!("Height: {}", self.height.min(720)), 12.0, MUTED), slider(256..=720, self.height.min(720), Msg::HeightChanged).step(64u32).style(slider_style)].spacing(4).width(Length::Fill),
                        space().width(12),
                        column![txt(format!("Frames: {}", self.video_frames), 12.0, MUTED), slider(9..=121, self.video_frames, Msg::VideoFrames).step(4u32).style(slider_style)].spacing(4).width(Length::Fill),
                        space().width(12),
                        column![txt(format!("FPS: {}", self.video_fps), 12.0, MUTED), slider(8..=30, self.video_fps, Msg::VideoFps).style(slider_style)].spacing(4).width(Length::Fill),
                    ],
                    space().height(8),
                    self.advanced_box(),
                ]
                .spacing(4),
            )
            .padding(12)
            .width(Length::Fill)
            .style(card_tonal(SURFACE, 14.0));
            composer_col = composer_col.push(extra);
        }

        let prompt_editor = text_editor(&self.prompt)
            .placeholder("Describe the motion and scene…")
            .on_action(Msg::PromptChanged)
            .height(Length::Fixed(76.0))
            .padding(Padding::from([10.0, 12.0]))
            .style(|_t, _s| iced::widget::text_editor::Style {
                background: Background::Color(Color::TRANSPARENT),
                border: Border::default(),
                placeholder: FAINT,
                value: TEXT,
                selection: alpha(PRIMARY, 0.35),
            });

        let img_chip_label = if self.source_image.is_empty() { "+ Image".to_string() } else { "Image ✓".to_string() };
        let bar = row![
            self.chip_btn(img_chip_label, !self.source_image.is_empty(), if self.source_image.is_empty() { Msg::PickSourceImage } else { Msg::ClearSourceImage }),
            space().width(4),
            self.chip_btn("16:9", self.width == 832 && self.height == 480, Msg::SetAspect(832, 480)),
            self.chip_btn("9:16", self.width == 480 && self.height == 832, Msg::SetAspect(480, 832)),
            self.chip_btn(format!("{}f", self.video_frames), self.show_advanced, Msg::ToggleAdvanced),
            self.chip_btn("Settings", self.show_advanced, Msg::ToggleAdvanced),
            space().width(Length::Fill),
            self.primary_btn("Generate", Msg::EnqueueVideo),
        ]
        .spacing(4)
        .align_y(Alignment::Center);

        composer_col = composer_col.push(
            container(column![prompt_editor, bar].spacing(6))
                .padding(Padding::from([8.0, 12.0]))
                .width(Length::Fill)
                .style(card_tonal(SURFACE, 18.0)),
        );

        self.studio(JobKind::Video, model_row, ("Create a video", "Describe a scene or attach a starting image below."), composer_col.into())
    }

    fn view_3d(&self) -> Element<'_, Msg> {
        let model_row = self.model_picker_row(&["3d"], &self.settings.last_3d_model, Msg::Select3dModel, "No 3D model installed");
        let mut composer_col = Column::new().spacing(8).width(Length::Fill).max_width(820.0);
        if self.show_advanced {
            let extra = container(
                column![
                    column![txt(format!("Steps: {}", self.steps.max(8)), 12.0, MUTED), slider(8..=80, self.steps.max(8), Msg::StepsChanged).style(slider_style)].spacing(4).width(Length::Fixed(260.0)),
                    space().height(8),
                    self.advanced_box(),
                ]
                .spacing(4),
            )
            .padding(12)
            .width(Length::Fill)
            .style(card_tonal(SURFACE, 14.0));
            composer_col = composer_col.push(extra);
        }

        let prompt_editor = text_editor(&self.prompt)
            .placeholder("Describe the 3D object…")
            .on_action(Msg::PromptChanged)
            .height(Length::Fixed(76.0))
            .padding(Padding::from([10.0, 12.0]))
            .style(|_t, _s| iced::widget::text_editor::Style {
                background: Background::Color(Color::TRANSPARENT),
                border: Border::default(),
                placeholder: FAINT,
                value: TEXT,
                selection: alpha(PRIMARY, 0.35),
            });

        let img_chip_label = if self.source_image.is_empty() { "+ Image".to_string() } else { "Image ✓".to_string() };
        let bar = row![
            self.chip_btn(img_chip_label, !self.source_image.is_empty(), if self.source_image.is_empty() { Msg::PickSourceImage } else { Msg::ClearSourceImage }),
            space().width(4),
            self.chip_btn("OBJ", self.mesh_format == "obj", Msg::MeshFormat("obj")),
            self.chip_btn("GLB", self.mesh_format == "glb", Msg::MeshFormat("glb")),
            self.chip_btn("STL", self.mesh_format == "stl", Msg::MeshFormat("stl")),
            space().width(4),
            self.chip_btn("Settings", self.show_advanced, Msg::ToggleAdvanced),
            space().width(Length::Fill),
            self.primary_btn("Generate", Msg::Enqueue3d),
        ]
        .spacing(4)
        .align_y(Alignment::Center);

        composer_col = composer_col.push(
            container(column![prompt_editor, bar].spacing(6))
                .padding(Padding::from([8.0, 12.0]))
                .width(Length::Fill)
                .style(card_tonal(SURFACE, 18.0)),
        );

        self.studio(JobKind::Model3d, model_row, ("Create a 3D model", "Describe an object or attach a reference image below."), composer_col.into())
    }

    fn view_image_viewer(&self, item: &GalleryItem, zoom: f32) -> Element<'_, Msg> {
        let top = row![
            self.tonal_btn("← Back", Msg::GalleryClose),
            space().width(10),
            txt(item.prompt.clone(), 13.5, TEXT),
            space().width(Length::Fill),
            self.tonal_btn("−", Msg::GalleryZoom(zoom - 0.25)),
            txt(format!("{:.0}%", zoom * 100.0), 12.5, MUTED),
            self.tonal_btn("+", Msg::GalleryZoom(zoom + 0.25)),
            space().width(10),
            self.tonal_btn("Vary seed", Msg::GalleryVary(item.clone())),
            self.tonal_btn("Reuse settings", Msg::GalleryReuse(item.clone())),
            self.primary_btn("Export", Msg::GalleryExport(item.clone())),
            self.tonal_btn("Delete", Msg::GalleryDelete(item.id.clone())),
        ]
        .spacing(6)
        .align_y(Alignment::Center);

        let w = (item.width.max(512) as f32 * zoom).min(3200.0);
        let img = scrollable(
            container(image(image::Handle::from_path(PathBuf::from(&item.file_path))).width(Length::Fixed(w))).width(Length::Fill).center_x(Length::Fill),
        )
        .style(scroll_style)
        .width(Length::Fill)
        .height(Length::Fill);

        let meta = txt(format!("Model: {}  ·  {}×{}  ·  Steps: {}  ·  CFG: {:.1}  ·  Seed: {}", item.model_name, item.width, item.height, item.steps, item.cfg, item.seed), 12.0, FAINT);
        column![top, space().height(10), img, space().height(6), meta].width(Length::Fill).height(Length::Fill).into()
    }

    fn view_download_sheet(&self) -> Option<Element<'_, Msg>> {
        if self.screen != Screen::Models || self.models_library_tab {
            return None;
        }
        if self.hf_detail.is_none() && !self.hf_detail_loading {
            return None;
        }

        let body: Element<'_, Msg> = if self.hf_detail_loading {
            container(txt("Loading repository files…", 13.5, MUTED)).padding(24).into()
        } else if let Some(ref d) = self.hf_detail {
            let mut rows: Vec<Element<'_, Msg>> = Vec::new();
            for f in &d.files {
                let fname = f.path.rsplit('/').next().unwrap_or(&f.path).to_string();
                let (pretty, quant) = hf::pretty_model(&fname, &d.id);
                let title = if quant.is_empty() { pretty } else { format!("{pretty} · {quant}") };
                rows.push(
                    container(
                        row![
                            column![
                                bold(title, 13.5, TEXT),
                                txt(data::fmt_bytes(f.size), 12.0, MUTED),
                            ]
                            .spacing(3)
                            .width(Length::Fill),
                            self.tonal_btn(
                                "Download",
                                Msg::HfDownloadFile(d.id.clone(), f.path.clone(), f.size, d.license.clone()),
                            ),
                        ]
                        .spacing(10)
                        .align_y(Alignment::Center),
                    )
                    .padding(Padding::from([12.0, 4.0]))
                    .into(),
                );
            }
            let mut c = Column::new().spacing(14).width(Length::Fill);
            let sub = if d.license.is_empty() {
                "Choose a file to download.".to_string()
            } else {
                format!("License: {}", d.license)
            };
            c = c.push(column![bold(d.id.clone(), 16.0, TEXT), txt(sub, 12.5, MUTED)].spacing(3));
            if rows.is_empty() {
                c = c.push(self.primary_btn("Install", Msg::HfAddRepoPipeline(d.id.clone(), d.license.clone())));
            } else {
                c = c.push(self.np_card("Files", rows));
            }
            c.into()
        } else {
            return None;
        };

        let head = row![
            bold("Download", 16.0, TEXT),
            space().width(Length::Fill),
            button(icon("x", 15.0, MUTED))
                .padding(6)
                .style(|_, _| button::Style { background: None, ..Default::default() })
                .on_press(Msg::HfCloseSheet),
        ]
        .align_y(Alignment::Center);

        let content = scrollable(container(body).padding(Padding { right: 12.0, left: 2.0, bottom: 20.0, top: 0.0 }))
            .style(scroll_style)
            .height(Length::Fill);

        let panel = container(column![head, content].spacing(16))
            .padding(Padding { top: 18.0, left: 22.0, right: 12.0, bottom: 8.0 })
            .width(Length::Fixed(480.0))
            .height(Length::Fill)
            .style(|_| container::Style {
                background: Some(Background::Color(hex(0x202024))),
                border: Border { color: alpha(Color::WHITE, 0.07), width: 1.0, radius: 22.0.into() },
                shadow: iced::Shadow {
                    color: Color { a: 0.5, ..Color::BLACK },
                    offset: iced::Vector::new(-8.0, 0.0),
                    blur_radius: 36.0,
                },
                ..Default::default()
            });

        let placed = container(mouse_area(panel).on_press(Msg::Noop))
            .align_x(Alignment::End)
            .width(Length::Fill)
            .height(Length::Fill)
            .padding(Padding { top: 46.0, bottom: 10.0, right: 10.0, left: 0.0 });

        let scrim = mouse_area(
            container(space()).width(Length::Fill).height(Length::Fill).style(|_| container::Style {
                background: Some(Background::Color(alpha(Color::BLACK, 0.34))),
                ..Default::default()
            }),
        )
        .on_press(Msg::HfCloseSheet);

        Some(stack![scrim, placed].width(Length::Fill).height(Length::Fill).into())
    }

    fn view_models(&self) -> Element<'_, Msg> {
        if self.models_library_tab {
            let disk = data::dir_size(&data::models_dir());
            let action = row![
                self.tonal_btn("Import file", Msg::ImportLocalModel),
                space().width(8),
                self.primary_btn("Discover", Msg::ModelsTab(false)),
            ]
            .align_y(Alignment::Center)
            .into();

            let mut body = Column::new().spacing(20).width(Length::Fill);
            if self.models.is_empty() {
                body = body.push(
                    container(
                        column![
                            icon("cpu", 26.0, FAINT),
                            txt("No models yet.", 13.5, MUTED),
                            space().height(4),
                            self.primary_btn("Find a model", Msg::ModelsTab(false)),
                        ]
                        .spacing(10)
                        .align_x(Alignment::Center),
                    )
                    .padding(Padding::from([56.0, 20.0]))
                    .width(Length::Fill)
                    .center_x(Length::Fill),
                );
            } else {
                let mut rows: Vec<Element<'_, Msg>> = Vec::new();
                for m in &self.models {
                    let can_toggle = m.kind == "image" || m.kind == "video";
                    let (pretty, quant) = hf::pretty_model(&m.name, &m.repo_id);
                    let mut parts: Vec<String> = Vec::new();
                    if !quant.is_empty() { parts.push(quant); }
                    if m.size_bytes > 0 { parts.push(data::fmt_bytes(m.size_bytes)); }
                    parts.push(m.kind.clone());
                    parts.push(engine_label(&m.engine).to_string());
                    let mut r = row![
                        self.np_glyph("cpu", MUTED),
                        column![
                            bold(pretty, 14.0, TEXT),
                            txt(parts.join("  ·  "), 12.0, MUTED),
                        ]
                        .spacing(3)
                        .width(Length::Fill),
                    ]
                    .spacing(12)
                    .align_y(Alignment::Center);
                    if can_toggle {
                        r = r.push(self.tonal_btn("Switch engine", Msg::ToggleModelEngine(m.id.clone())));
                    }
                    r = r.push(
                        button(icon("trash", 15.0, FAINT))
                            .padding(8)
                            .style(|_, _| button::Style { background: None, ..Default::default() })
                            .on_press(Msg::DeleteModel(m.id.clone())),
                    );

                    let mut item_col = column![r].spacing(8);
                    if (m.kind == "image" || m.kind == "video") && m.engine == "sd_cpp" {
                        let lbl = |n: &str, p: &str| if p.is_empty() { format!("+ {n}") } else { format!("{n} ✓") };
                        item_col = item_col.push(
                            row![
                                space().width(50),
                                self.chip_btn(lbl("VAE", &m.vae_path), !m.vae_path.is_empty(), Msg::PickCompanion(m.id.clone(), "vae")),
                                self.chip_btn(lbl("LLM", &m.llm_path), !m.llm_path.is_empty(), Msg::PickCompanion(m.id.clone(), "llm")),
                                self.chip_btn(lbl("T5-XXL", &m.t5xxl_path), !m.t5xxl_path.is_empty(), Msg::PickCompanion(m.id.clone(), "t5xxl")),
                                self.chip_btn(lbl("CLIP-L", &m.clip_l_path), !m.clip_l_path.is_empty(), Msg::PickCompanion(m.id.clone(), "clip_l")),
                            ]
                            .spacing(4),
                        );
                    }
                    rows.push(container(item_col).padding(Padding::from([14.0, 4.0])).into());
                }
                body = body.push(self.np_card("Installed", rows));
                body = body.push(txt(format!("Storage used: {}  ·  {}", data::fmt_bytes(disk), data::models_dir().display()), 12.0, FAINT));
            }
            self.np_page("Library", "The models on this PC. Everything runs on your own hardware.", action, body.into())
        } else {
            // Nightperch Discover page: full-pill search bar, category chips, flat rows -> slide-over sheet
            let mut kind_tabs = row![].spacing(4);
            for k in [Kind::Image, Kind::AudioSpeech, Kind::AudioMusic, Kind::AudioSfx, Kind::Video, Kind::Model3d] {
                kind_tabs = kind_tabs.push(self.chip_btn(k.label(), self.hf_kind == k, Msg::HfKind(k)));
            }

            let search_input = text_input("Search Hugging Face…", &self.hf_query)
                .on_input(Msg::HfQuery)
                .on_submit(Msg::HfSearch)
                .padding(Padding::from([2.0, 0.0]))
                .size(14.0)
                .font(sans())
                .width(Length::Fill)
                .style(|t, s| {
                    let mut st = input_style(t, s);
                    st.background = Background::Color(Color::TRANSPARENT);
                    st.border = Border { color: Color::TRANSPARENT, width: 0.0, radius: 0.0.into() };
                    st
                });
            let search_pill = container(
                row![icon("search", 16.0, FAINT), search_input]
                    .spacing(12)
                    .align_y(Alignment::Center),
            )
            .padding(Padding::from([12.0, 18.0]))
            .width(Length::Fill)
            .style(card_plain(SURFACE2, 999.0));

            let mut body = Column::new().spacing(16).width(Length::Fill);
            body = body.push(search_pill);
            body = body.push(kind_tabs);

            if let Some(ref err) = self.hf_error {
                body = body.push(txt(err.clone(), 13.0, RED));
            } else if self.hf_searching {
                body = body.push(container(txt("Searching Hugging Face…", 13.5, MUTED)).padding(Padding::from([32.0, 0.0])).center_x(Length::Fill));
            } else if !self.hf_results.is_empty() {
                let rows: Vec<Element<'_, Msg>> = self
                    .hf_results
                    .iter()
                    .map(|r| {
                        let lic = if r.license.is_empty() { String::new() } else { format!("  ·  {}", r.license) };
                        let line = row![
                            self.np_glyph("download", MUTED),
                            column![
                                bold(r.id.clone(), 14.0, TEXT),
                                txt(format!("{} downloads  ·  {} likes{}", r.downloads, r.likes, lic), 12.0, MUTED),
                            ]
                            .spacing(3)
                            .width(Length::Fill),
                            icon("right", 15.0, FAINT),
                        ]
                        .spacing(12)
                        .align_y(Alignment::Center);
                        button(line)
                            .width(Length::Fill)
                            .padding(Padding::from([12.0, 6.0]))
                            .style(|_t, status| {
                                let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
                                button::Style {
                                    background: Some(Background::Color(if hover { alpha(SURFACE3, 0.45) } else { Color::TRANSPARENT })),
                                    border: Border { radius: 10.0.into(), ..Default::default() },
                                    ..Default::default()
                                }
                            })
                            .on_press(Msg::HfOpenRepo(r.id.clone()))
                            .into()
                    })
                    .collect();
                body = body.push(self.np_card("Popular on Hugging Face", rows));
            }

            self.np_page("Discover", "Find models on Hugging Face.", space().into(), body.into())
        }
    }

    fn view_settings(&self) -> Element<'_, Msg> {
        match self.settings_tab {
            0 => {
                // General: Runtimes + Storage
                let body = column![
                    self.np_card(
                        "Engines",
                        vec![self.np_setting_row(
                            "Managed runtimes",
                            "Native sd.cpp and isolated uv Python environment inside app data.",
                            self.engine_badges(),
                        )],
                    ),
                    self.np_card(
                        "Storage",
                        vec![self.np_setting_row(
                            "Models folder",
                            data::models_dir().to_string_lossy().to_string(),
                            self.tonal_btn("Choose folder", Msg::PickModelsDir),
                        )],
                    ),
                ]
                .spacing(22);
                self.np_page("Engines & storage", "What the studios run on and where models are kept.", space().into(), body.into())
            }
            1 => {
                // Hardware: GPU Sharing
                let idle_label = if self.settings.idle_unload_secs == 0 {
                    "Immediately when queue empties".to_string()
                } else {
                    format!("{} seconds after queue empties", self.settings.idle_unload_secs)
                };
                let body = column![self.np_card(
                    "GPU & Memory",
                    vec![
                        self.np_setting_row("Detected hardware", self.hw.summary(), space().into()),
                        self.np_setting_row(
                            "Idle unload timeout",
                            idle_label,
                            container(slider(0u32..=300u32, self.settings.idle_unload_secs as u32, |v| Msg::IdleUnloadChanged(v as u64)).step(15u32).style(slider_style)).width(Length::Fixed(220.0)).into(),
                        ),
                        self.np_setting_row(
                            "VRAM headroom reserve",
                            format!("{} MB left free for desktop and Nightperch", self.settings.vram_reserve_mb),
                            container(slider(512u32..=4096u32, self.settings.vram_reserve_mb as u32, |v| Msg::VramReserveChanged(v as u64)).step(256u32).style(slider_style)).width(Length::Fixed(220.0)).into(),
                        ),
                    ],
                )]
                .spacing(22);
                self.np_page("Hardware", "What runs your models and how GPU memory is shared.", space().into(), body.into())
            }
            2 => {
                // Hugging Face token
                let token_row = container(
                    column![
                        txt(self.hf_token_status.clone(), 12.5, MUTED),
                        row![
                            text_input("hf_…", &self.hf_token_input).secure(true).on_input(Msg::HfTokenInput).padding(10).style(input_style).width(Length::Fill),
                            space().width(8),
                            self.primary_btn("Save", Msg::HfTokenSave),
                            space().width(6),
                            self.tonal_btn("Remove", Msg::HfTokenClear),
                        ]
                        .align_y(Alignment::Center),
                        txt("Encrypted with OS credentials. Never stored in settings or database. Sent only to huggingface.co.", 11.5, FAINT),
                    ]
                    .spacing(10),
                )
                .padding(Padding::from([14.0, 4.0]))
                .width(Length::Fill)
                .into();
                let body = column![self.np_card("Access token", vec![token_row])].spacing(22);
                self.np_page("Hugging Face", "Where models are downloaded from.", space().into(), body.into())
            }
            _ => {
                // API & MCP
                let base_url = format!("http://127.0.0.1:{}", self.settings.api_port);
                let mcp_url = format!("{base_url}/mcp");
                let status_text = if let Some(ref e) = self.api_error {
                    e.clone()
                } else if let Some(ref s) = self.api_server {
                    format!("Running on http://{} (REST + MCP)", s.addr)
                } else {
                    "Off (bound to 127.0.0.1 only when enabled)".into()
                };
                let shown_key = if self.settings.api_key.is_empty() {
                    "Generated when turned on".to_string()
                } else if self.api_key_visible {
                    self.settings.api_key.clone()
                } else {
                    let tail: String = self.settings.api_key.chars().rev().take(6).collect::<String>().chars().rev().collect();
                    format!("og-••••••••••••••••••••{tail}")
                };
                let body = column![self.np_card(
                    "Local server",
                    vec![
                        self.np_setting_row(
                            "Enable API & MCP server",
                            status_text,
                            self.tonal_btn(if self.settings.api_enabled { "Turn off" } else { "Turn on" }, Msg::ApiToggle(!self.settings.api_enabled)),
                        ),
                        self.np_setting_row(
                            "Port",
                            format!("REST: {base_url}/v1/*  ·  MCP: {mcp_url}"),
                            row![
                                text_input("11510", &self.api_port_input).on_input(Msg::ApiPortInput).padding(8).style(input_style).width(Length::Fixed(92.0)),
                                space().width(8),
                                self.tonal_btn("Copy MCP URL", Msg::CopyText(mcp_url, "MCP URL")),
                            ]
                            .align_y(Alignment::Center)
                            .into(),
                        ),
                        self.np_setting_row(
                            "Bearer key",
                            shown_key,
                            row![
                                self.tonal_btn(if self.api_key_visible { "Hide" } else { "Reveal" }, Msg::ApiRevealKey),
                                space().width(6),
                                self.tonal_btn("Copy", Msg::CopyText(self.settings.api_key.clone(), "API key")),
                                space().width(6),
                                self.tonal_btn("Regenerate", Msg::ApiRegenKey),
                            ]
                            .align_y(Alignment::Center)
                            .into(),
                        ),
                    ],
                )]
                .spacing(22);
                self.np_page("API & MCP", "Let Nightperch and other local apps use your models.", space().into(), body.into())
            }
        }
    }
}

/// Models listed by older versions under engines that no longer exist.
fn repair_engines(store: &Store) {
    for mut m in store.list_models(None) {
        let now = match m.engine.as_str() {
            "mesh_py" if m.repo_id.to_lowercase().contains("hunyuan3d") => "hunyuan3d",
            "mesh_py" | "diffusers_video" => "diffusers",
            "audio_py" => "transformers",
            _ => continue,
        };
        m.engine = now.into();
        store.add_model(&m);
    }
}

/// Downloads are saved in a folder named after their type. Early builds could list one under another
/// type (the tab open when it finished), so the folder settles it.
fn repair_kinds(store: &Store, models_dir: &std::path::Path) {
    const KINDS: [Kind; 6] = [Kind::Image, Kind::AudioSpeech, Kind::AudioMusic, Kind::AudioSfx, Kind::Video, Kind::Model3d];
    for mut m in store.list_models(None) {
        let file = std::path::Path::new(&m.file_path);
        let Some(kind) = KINDS.into_iter().find(|k| file.starts_with(models_dir.join(k.db_key()))) else { continue };
        if m.kind != kind.db_key() {
            m.engine = default_engine_for(kind, &m.file_path).to_string();
            m.kind = kind.db_key().into();
            store.add_model(&m);
        }
    }
}

/// Show a file selected in its folder, or open a folder.
fn reveal(path: &std::path::Path, select: bool) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut cmd = std::process::Command::new("explorer");
        if select {
            // explorer parses its own command line: the path must be quoted after the comma
            cmd.raw_arg(format!("/select,\"{}\"", path.display()));
        } else {
            cmd.arg(path);
        }
        let _ = cmd.spawn();
    }
    #[cfg(not(windows))]
    {
        let target = if select { path.parent().unwrap_or(path) } else { path };
        let opener = if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
        let _ = std::process::Command::new(opener).arg(target).spawn();
    }
}

#[cfg(test)]
mod repair_tests {
    use super::*;

    #[test]
    fn a_model_listed_under_the_wrong_type_goes_back_to_its_folder() {
        let dir = std::env::temp_dir().join(format!("og-repair-{}", data::new_id()));
        let store = Store::open_at(dir.join("db.sqlite")).unwrap();
        let file = dir.join("image").join("repo").join("z-image-turbo.gguf");
        store.add_model(&InstalledModel {
            id: "a".into(), name: "z".into(), kind: "3d".into(), engine: "mesh_py".into(), repo_id: "r".into(),
            file_path: file.to_string_lossy().to_string(), vae_path: String::new(), t5xxl_path: String::new(),
            clip_l_path: String::new(), llm_path: String::new(), size_bytes: 0, license: String::new(), added_at: 0,
        });
        repair_kinds(&store, &dir);
        let m = &store.list_models(None)[0];
        assert_eq!((m.kind.as_str(), m.engine.as_str()), ("image", "sd_cpp"));
        assert_eq!(store.list_models(None).len(), 1);
        drop(store);
        let _ = std::fs::remove_dir_all(dir);
    }
}

/// A job on its way in from the chat or the API, with the way to answer it.
#[derive(Clone, Debug)]
pub struct Ticket(Arc<std::sync::Mutex<Option<Waiting>>>);

type Waiting = (QueueJob, tokio::sync::oneshot::Sender<Result<PathBuf, String>>);

impl Ticket {
    fn take(&self) -> Option<Waiting> {
        self.0.lock().ok()?.take()
    }
}

/// How the chat and the API hand their generations to the one queue, so only one model is on the
/// graphics card at a time and everything made shows in the studios.
pub mod bridge {
    use super::{QueueJob, Ticket};
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex, OnceLock};
    use tokio::sync::{mpsc, oneshot};

    type Inbox = (mpsc::UnboundedSender<Ticket>, Mutex<Option<mpsc::UnboundedReceiver<Ticket>>>);

    fn inbox() -> &'static Inbox {
        static INBOX: OnceLock<Inbox> = OnceLock::new();
        INBOX.get_or_init(|| {
            let (tx, rx) = mpsc::unbounded_channel();
            (tx, Mutex::new(Some(rx)))
        })
    }

    pub(super) fn listen() -> impl futures::Stream<Item = Ticket> {
        let rx = inbox().1.lock().ok().and_then(|mut r| r.take());
        futures::stream::unfold(rx, |rx| async move {
            let mut rx = match rx {
                Some(rx) => rx,
                None => std::future::pending().await,
            };
            let ticket = rx.recv().await?;
            Some((ticket, Some(rx)))
        })
    }

    /// Queue `job` and wait for its file. Giving up (dropping the future) cancels it.
    pub async fn submit(job: QueueJob) -> Result<PathBuf, String> {
        let (reply, done) = oneshot::channel();
        let ticket = Ticket(Arc::new(Mutex::new(Some((job, reply)))));
        inbox().0.send(ticket).map_err(|_| "The studio is not running.".to_string())?;
        done.await.map_err(|_| "The studio stopped before finishing.".to_string())?
    }
}
