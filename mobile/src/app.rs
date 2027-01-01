//! The full-screen app: chats, models, documents, memory, scheduled tasks, connections, settings.
use crate::catalog::CATALOG;
use crate::core::Event;
use crate::icons::icon;
use crate::llm::{self, Endpoint};
use crate::store::{Approvals, Conv, Named, Settings};
use crate::theme::*;
use iced::widget::{button, column, container, image, markdown, row, scrollable, space, text, text_editor, text_input, toggler, Column, Row};
use iced::{Alignment, Background, Border, Color, Element, Length, Padding, Subscription, Task};
use serde_json::json;
use std::collections::{HashMap, HashSet};

const PAGE: Color = hex(0x121212);
const CARD: Color = hex(0x1C1C1C);
const RAISED: Color = hex(0x272727);
const COMPOSER: &str = "composer";
/// From this width on (an unfolded foldable, a tablet, a phone on its side) there are two panes.
const WIDE: f32 = 600.0;
/// The widest a column of text is let grow.
const READABLE: f32 = 720.0;

/// How wide the side pane is in a window of this size. An unfolded book-style foldable is close to
/// square, and there the panes meet in the middle so that nothing is written across the hinge.
fn side_width(width: f32, height: f32) -> Option<f32> {
    if width < WIDE {
        return None;
    }
    let shape = width / height.max(1.0);
    Some(if (0.75..=1.35).contains(&shape) { width / 2.0 } else { (width * 0.32).clamp(240.0, 340.0) })
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Screen {
    Chat,
    History,
    Models,
    Documents,
    Memory,
    Tasks,
    Connect,
    Settings,
}

const PAGES: [(Screen, &str, &str); 8] = [
    (Screen::Chat, "Chat", "chat"),
    (Screen::History, "Chats and workspaces", "clock"),
    (Screen::Models, "Models", "cpu"),
    (Screen::Documents, "Documents", "file"),
    (Screen::Memory, "Memory and skills", "brain"),
    (Screen::Tasks, "Scheduled tasks", "refresh"),
    (Screen::Connect, "Connect", "plug"),
    (Screen::Settings, "Settings", "sliders"),
];

struct Shown {
    role: String,
    content: String,
    md: Vec<markdown::Item>,
    pictures: Vec<String>,
    thought: Vec<markdown::Item>,
    speed: Option<f64>,
}

/// The place in `unfolded` of the reply still being written.
const LIVE: usize = usize::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Field {
    Search,
    Workspace,
    Memory,
    SkillName,
    SkillText,
    TaskWhen,
    TaskPrompt,
    ProviderName,
    ProviderUrl,
    ProviderKey,
    ServerName,
    ServerUrl,
    ServerToken,
    UserName,
    Instructions,
    HfQuery,
    HfToken,
    WorkspacePrompt,
}

#[derive(Clone, Copy, Debug)]
pub enum Flag {
    Web,
    Device,
    ScreenControl,
    SeeScreen,
    Think,
    AutoListen,
    Speak,
    Share,
}

#[derive(Clone, Debug)]
pub enum Msg {
    Core(Event),
    Insets(iced_android::Insets),
    Foreground(bool),
    Go(Screen),
    Drawer(bool),
    /// the list of models under the top of the chat
    Picker(bool),
    /// show or hide the reasoning behind the reply at this place
    Unfold(usize),
    /// typing and moving about in the composer
    Compose(text_editor::Action),
    /// the next frame of the thinking animation
    Tick,
    Back,
    Edit(Field, String),
    Send,
    Stop,
    Retry,
    NewChat,
    Open(String),
    Delete(String),
    Export(String, &'static str),
    Fork(usize),
    Copy(String),
    Speak(String),
    Link(String),
    Approve(bool),
    AllowAll,
    Approvals(Approvals),
    Java(&'static str),
    Unattach(usize),
    Suggest(&'static str),
    Get(usize),
    Cancel(String),
    UseLocal(String),
    RemoveModel(String),
    HfSearch,
    HfFound(Result<Vec<String>, String>),
    HfOpen(String),
    HfFiles(String, Result<Vec<(String, Vec<(String, u64, String)>)>, String>),
    HfGet(usize),
    UseProvider(String, String),
    AddProvider,
    Preset(&'static str, &'static str, &'static str),
    Listed(String, Result<Vec<String>, String>),
    RemoveProvider(String),
    AddServer,
    RemoveItem(String),
    AddMemory,
    AddSkill,
    AddTask,
    AddWorkspace,
    Workspace(String),
    SaveWorkspacePrompt,
    Set(Flag, bool),
    Context(u32),
    SaveToken,
}

/// What is shown while they speak.
struct Hearing {
    ready: bool,
    level: f32,
    words: String,
}

pub struct App {
    screen: Screen,
    drawer: bool,
    s: Settings,
    conv: String,
    shown: Vec<Shown>,
    live: String,
    thinking: String,
    /// the same, laid out
    thinking_md: markdown::Content,
    status: String,
    note: String,
    approval: Option<(u64, String)>,
    attached: Vec<String>,
    files: Vec<String>,
    fields: HashMap<Field, String>,
    downloads: HashMap<String, (u64, u64)>,
    found: Vec<String>,
    repo: (String, Vec<(String, Vec<(String, u64, String)>)>),
    insets: iced_android::Insets,
    busy: bool,
    /// the microphone is open in the chat
    hearing: Option<Hearing>,
    picking: bool,
    unfolded: HashSet<usize>,
    /// whether they opened or closed the reasoning of the reply being written; until they do, it
    /// is open while the model reasons and closes when the answer starts
    live_choice: Option<bool>,
    /// the reply being written, laid out, and how much of it that covers
    live_md: Vec<markdown::Item>,
    laid_out: usize,
    composer: text_editor::Content,
    pulse: u32,
}

fn events() -> impl futures::Stream<Item = Msg> {
    iced::stream::channel(256, async move |mut out: futures::channel::mpsc::Sender<Msg>| {
        use futures::SinkExt;
        let mut rx = crate::core::get().subscribe();
        loop {
            match rx.recv().await {
                Ok(e) => {
                    let _ = out.send(Msg::Core(e)).await;
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                Err(_) => break,
            }
        }
    })
}

pub fn run() -> iced::Result {
    let mut app = iced::application(App::new, App::update, App::view)
        .subscription(App::subscription)
        .theme(App::theme)
        .default_font(iced_android::DEFAULT_FONT);
    for font in iced_android::fonts() {
        app = app.font(font);
    }
    app.run()
}

fn size(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1} GB", bytes as f64 / 1e9)
    } else {
        format!("{} MB", bytes / 1_000_000)
    }
}

// ---- small pieces of the look ----

type El<'a> = Element<'a, Msg>;

/// A rounded, neutral text box.
fn field<'a>(hint: &str, value: &str) -> iced::widget::TextInput<'a, Msg> {
    text_input(hint, value).style(|_, status| {
        let focused = matches!(status, text_input::Status::Focused { .. });
        text_input::Style {
            background: Background::Color(CARD),
            border: Border { radius: 22.0.into(), width: 1.0, color: if focused { hex(0x4A4A4A) } else { CARD } },
            icon: MUTED,
            placeholder: FAINT,
            value: TEXT,
            selection: hex(0x505050),
        }
    })
}

/// A scrolling column with a hairline bar: a finger does the scrolling.
fn scroll<'a>(content: impl Into<El<'a>>) -> iced::widget::Scrollable<'a, Msg> {
    let bar = scrollable::Scrollbar::new().width(3).scroller_width(3).margin(1);
    scrollable(content).direction(scrollable::Direction::Vertical(bar))
}

fn label<'a>(s: impl Into<String>, px: f32, color: Color) -> iced::widget::Text<'a> {
    text(s.into()).size(px).color(color)
}

fn press<'a>(content: impl Into<El<'a>>, msg: Msg, base: Color, radius: f32, pad: [u16; 2]) -> iced::widget::Button<'a, Msg> {
    button(content)
        .on_press(msg)
        .padding(pad)
        .style(move |_, status| {
            let down = matches!(status, button::Status::Pressed | button::Status::Hovered);
            button::Style {
                background: Some(Background::Color(if down { RAISED } else { base })),
                text_color: TEXT,
                border: Border { radius: radius.into(), ..Default::default() },
                ..Default::default()
            }
        })
}

fn chip<'a>(s: impl Into<String>, msg: Msg) -> El<'a> {
    press(label(s, 13.0, TEXT), msg, RAISED, 999.0, [8, 14]).into()
}

fn main_button<'a>(s: impl Into<String>, msg: Msg) -> El<'a> {
    button(label(s, 14.0, ON_PRIMARY))
        .on_press(msg)
        .padding([9, 18])
        .style(|_, _| button::Style {
            background: Some(Background::Color(PRIMARY)),
            text_color: ON_PRIMARY,
            border: Border { radius: 999.0.into(), ..Default::default() },
            ..Default::default()
        })
        .into()
}

fn tool<'a>(name: &'static str, msg: Msg) -> El<'a> {
    press(icon(name, 20.0, TEXT), msg, Color::TRANSPARENT, 999.0, [10, 10]).into()
}

fn card<'a>(content: impl Into<El<'a>>) -> El<'a> {
    container(content)
        .padding(14)
        .width(Length::Fill)
        .style(|_| container::Style {
            background: Some(Background::Color(CARD)),
            border: Border { radius: 16.0.into(), ..Default::default() },
            ..Default::default()
        })
        .into()
}

fn head<'a>(s: &str) -> El<'a> {
    label(s.to_string(), 12.0, FAINT).into()
}

impl App {
    fn new() -> (App, Task<Msg>) {
        let core = crate::core::get();
        let s = core.store.settings();
        mark(&s);
        core.rt.spawn(crate::agent::warm(core.clone()));
        let conv = core.store.convs(&s.workspace, "").first().map(|c| c.id.clone()).unwrap_or_default();
        let mut app = App {
            picking: false,
            unfolded: HashSet::new(),
            live_choice: None,
            live_md: vec![],
            laid_out: 0,
            composer: text_editor::Content::new(),
            pulse: 0,
            screen: Screen::Chat,
            drawer: false,
            s,
            conv,
            shown: vec![],
            live: String::new(),
            thinking: String::new(),
            thinking_md: markdown::Content::new(),
            status: String::new(),
            note: String::new(),
            hearing: None,
            approval: None,
            attached: vec![],
            files: vec![],
            fields: HashMap::new(),
            downloads: HashMap::new(),
            found: vec![],
            repo: Default::default(),
            insets: Default::default(),
            busy: false,
        };
        app.fields.insert(Field::UserName, app.s.user_name.clone());
        app.fields.insert(Field::Instructions, app.s.instructions.clone());
        app.load();
        if app.s.provider.is_empty() && crate::local::models().is_empty() {
            app.screen = Screen::Models;
            app.note = "Download a model to begin, or connect a provider.".into();
        }
        crate::tools::arm(&core.store);
        (app, Task::none())
    }

    fn theme(&self) -> iced::Theme {
        crate::theme::theme()
    }

    fn subscription(&self) -> Subscription<Msg> {
        let pulse = if self.busy && self.screen == Screen::Chat {
            iced::time::every(std::time::Duration::from_millis(60)).map(|_| Msg::Tick)
        } else {
            Subscription::none()
        };
        Subscription::batch([
            pulse,
            Subscription::run(events),
            iced_android::insets().map(Msg::Insets),
            iced_android::foreground().map(Msg::Foreground),
            iced::keyboard::listen().filter_map(|e| match e {
                iced::keyboard::Event::KeyPressed {
                    key: iced::keyboard::Key::Named(iced::keyboard::key::Named::BrowserBack),
                    ..
                } => Some(Msg::Back),
                _ => None,
            }),
        ])
    }

    fn get(&self, f: Field) -> &str {
        self.fields.get(&f).map_or("", String::as_str)
    }

    fn take(&mut self, f: Field) -> String {
        self.fields.remove(&f).unwrap_or_default().trim().to_string()
    }

    fn save(&self) {
        crate::core::get().store.save_settings(&self.s);
        mark(&self.s);
    }

    /// Write the conversation out as a file and offer it to other apps.
    fn export(&mut self, id: &str, format: &str) {
        let core = crate::core::get();
        let messages: Vec<(String, String)> = core
            .store
            .messages(id)
            .into_iter()
            .filter(|m| m.role != "tool")
            .map(|m| (m.role, crate::calls::strip_calls(&llm::split_think(&crate::attach::blind(&m.content)).1)))
            .filter(|m| !m.1.trim().is_empty())
            .collect();
        let body = match format {
            "json" => serde_json::to_string_pretty(
                &messages.iter().map(|(r, c)| json!({"role": r, "content": c})).collect::<Vec<_>>(),
            )
            .unwrap_or_default(),
            _ => messages
                .iter()
                .map(|(r, c)| format!("{}:\n{c}\n", if r == "user" { "You" } else { "Nightperch" }))
                .collect::<Vec<_>>()
                .join("\n"),
        };
        let path = crate::data::dir("documents").join(format!("chat-{id}.{format}"));
        let path = path.to_string_lossy().into_owned();
        let written = if format == "pdf" {
            crate::bridge::call("make_pdf", json!({"path": path, "content": body})).map(drop)
        } else {
            std::fs::write(&path, body).map_err(|e| e.to_string())
        };
        if let Err(e) = written.and_then(|_| crate::bridge::call("share_files", json!({ "paths": [path] })).map(drop)) {
            self.note = e;
        }
    }

    /// A new chat that starts as this one did, up to the given message.
    fn fork(&mut self, upto: usize) {
        let core = crate::core::get();
        let id = core.store.new_conv(&self.s.workspace);
        for m in core.store.messages(&self.conv).into_iter().take(upto + 1) {
            core.store.add(&id, &m.role, &m.content);
        }
        self.conv = id;
        self.note = "Branched into a new chat.".into();
        self.load();
    }

    /// Read the conversation back from the store.
    fn load(&mut self) {
        let core = crate::core::get();
        self.shown = core
            .store
            .messages(&self.conv)
            .into_iter()
            .map(|m| {
                let pictures = crate::attach::pictures(&m.content);
                let mut content = crate::attach::blind(&m.content);
                let mut thought = String::new();
                if m.role == "assistant" {
                    let (reasoned, said) = llm::split_think(&content);
                    thought = reasoned.trim().to_string();
                    content = crate::calls::strip_calls(&said);
                }
                let md = if m.role == "assistant" { markdown::parse(&content).collect() } else { vec![] };
                let thought = markdown::parse(&thought).collect();
                Shown { role: m.role, content, md, pictures, thought, speed: m.speed }
            })
            .collect();
        self.busy = core.busy(&self.conv);
    }

    fn send(&mut self, words: String) -> Task<Msg> {
        let core = crate::core::get();
        if words.trim().is_empty() && self.attached.is_empty() {
            return Task::none();
        }
        if self.conv.is_empty() {
            self.conv = core.store.new_conv(&self.s.workspace);
        }
        let mut content = words;
        for p in self.attached.drain(..) {
            content.push_str(&crate::attach::image_marker(&p));
        }
        core.store.add(&self.conv, "user", &content);
        self.note.clear();
        self.live.clear();
        self.thinking.clear();
        self.thinking_md = markdown::Content::new();
        self.live_choice = None;
        self.files.clear();
        core.reply(self.conv.clone());
        self.load();
        self.busy = true;
        Task::none()
    }

    fn update(&mut self, msg: Msg) -> Task<Msg> {
        let core = crate::core::get();
        match msg {
            Msg::Core(e) => return self.on_event(e),
            Msg::Insets(i) => {
                let opened = i.bottom > self.insets.bottom;
                self.insets = i;
                if opened {
                    return iced_android::scroll_to_focused();
                }
            }
            Msg::Foreground(on) => {
                if on {
                    self.s = core.store.settings();
                    self.load();
                    core.rt.spawn(crate::agent::warm(core.clone()));
                }
            }
            Msg::Go(screen) => {
                self.picking = false;
                self.screen = screen;
                self.drawer = false;
                self.note.clear();
                if screen == Screen::Chat {
                    self.load();
                }
            }
            Msg::Drawer(open) => self.drawer = open,
            Msg::Picker(open) => self.picking = open,
            Msg::Compose(action) => self.composer.perform(action),
            Msg::Unfold(LIVE) => {
                let open = self.live_open();
                self.live_choice = Some(!open);
            }
            Msg::Unfold(at) => {
                if !self.unfolded.remove(&at) {
                    self.unfolded.insert(at);
                }
            }
            Msg::Tick => {
                self.pulse = self.pulse.wrapping_add(1);
                // laid out as it arrives, at the pace of the animation rather than of every token
                if self.live.len() != self.laid_out {
                    self.laid_out = self.live.len();
                    let said = crate::calls::strip_calls(&llm::split_think(&self.live).1);
                    self.live_md = markdown::parse(&said).collect();
                }
            }
            Msg::Back => {
                if self.picking {
                    self.picking = false;
                } else if self.drawer {
                    self.drawer = false;
                } else if self.screen != Screen::Chat {
                    return self.update(Msg::Go(Screen::Chat));
                } else {
                    iced_android::move_to_background();
                }
            }
            Msg::Edit(f, v) => {
                self.fields.insert(f, v);
                match f {
                    Field::UserName => {
                        self.s.user_name = self.get(f).to_string();
                        self.save();
                    }
                    Field::Instructions => {
                        self.s.instructions = self.get(f).to_string();
                        self.save();
                    }
                    _ => {}
                }
            }
            Msg::Send => {
                let words = self.composer.text().trim().to_string();
                self.composer = text_editor::Content::new();
                return self.send(words);
            }
            Msg::Suggest(s) => return self.send(s.to_string()),
            Msg::Stop => {
                core.stop(&self.conv);
                if !self.live.is_empty() {
                    core.store.add(&self.conv, "assistant", &self.live);
                }
                self.live.clear();
                self.status.clear();
                self.approval = None;
                self.load();
                self.busy = false;
            }
            Msg::Retry => {
                core.store.rewind_to_user(&self.conv);
                core.reply(self.conv.clone());
                self.load();
                self.busy = true;
            }
            Msg::NewChat => {
                self.unfolded.clear();
                self.conv = String::new();
                self.live.clear();
                self.files.clear();
                return self.update(Msg::Go(Screen::Chat));
            }
            Msg::Open(id) => {
                self.unfolded.clear();
                self.conv = id;
                self.live.clear();
                self.files.clear();
                return self.update(Msg::Go(Screen::Chat));
            }
            Msg::Delete(id) => {
                core.stop(&id);
                core.store.delete_conv(&id);
                if self.conv == id {
                    self.conv.clear();
                    self.shown.clear();
                }
            }
            Msg::Export(id, format) => self.export(&id, format),
            Msg::Fork(n) => self.fork(n),
            Msg::Copy(t) => {
                self.note = "Copied.".into();
                return iced::clipboard::write(t);
            }
            Msg::Speak(t) => {
                let _ = crate::bridge::call("speak", json!({ "text": t }));
            }
            Msg::Link(url) => {
                let _ = crate::bridge::call("open_url", json!({ "url": url }));
            }
            Msg::Approve(yes) => {
                if let Some((id, _)) = self.approval.take() {
                    core.answer(id, yes);
                }
            }
            Msg::AllowAll => {
                core.allow_all();
                self.s.approvals = Approvals::Never;
                return self.update(Msg::Approve(true));
            }
            Msg::Approvals(level) => {
                self.s.approvals = level;
                self.save();
            }
            Msg::Java(what) => {
                if let Err(e) = crate::bridge::call(what, json!({ "paths": self.files })) {
                    self.note = e;
                }
            }
            Msg::Unattach(i) => {
                if i < self.attached.len() {
                    self.attached.remove(i);
                }
            }
            Msg::Get(i) => {
                let m = &CATALOG[i];
                let mut files = vec![crate::download::file(m.repo, m.revision, m.file.0, m.file.0, m.file.1, m.file.2)];
                if let Some(p) = m.projector {
                    let save = format!("mmproj-{}", m.file.0);
                    files.push(crate::download::file(m.repo, m.revision, p.0, &save, p.1, p.2));
                }
                self.downloads.insert(m.file.0.into(), (0, files.iter().map(|f| f.size).sum()));
                crate::download::start(m.file.0.into(), files);
            }
            Msg::Cancel(name) => crate::download::cancel(&name),
            Msg::UseLocal(name) => {
                self.picking = false;
                self.s.provider.clear();
                self.s.local_model = name;
                self.save();
                core.rt.spawn(crate::agent::warm(core.clone()));
                self.note = "This model answers from now on.".into();
            }
            Msg::RemoveModel(name) => {
                if crate::local::loaded().as_deref() == Some(&name) {
                    crate::local::stop();
                }
                if let Some(p) = crate::local::projector(&name) {
                    let _ = std::fs::remove_file(p);
                }
                let _ = std::fs::remove_file(crate::local::models_dir().join(&name));
            }
            Msg::HfSearch => {
                let q = self.get(Field::HfQuery).to_string();
                self.repo = Default::default();
                self.note = "Searching…".into();
                return Task::perform(crate::download::search(q), Msg::HfFound);
            }
            Msg::HfFound(r) => match r {
                Ok(found) => {
                    self.note.clear();
                    self.found = found;
                }
                Err(e) => self.note = e,
            },
            Msg::HfOpen(repo) => {
                let id = repo.clone();
                return Task::perform(crate::download::files(repo), move |r| Msg::HfFiles(id.clone(), r));
            }
            Msg::HfFiles(repo, r) => match r {
                Ok(files) => self.repo = (repo, files),
                Err(e) => self.note = e,
            },
            Msg::HfGet(i) => {
                if let Some((name, set)) = self.repo.1.get(i) {
                    let save = name.rsplit('/').next().unwrap_or(name).to_string();
                    let files: Vec<_> = set
                        .iter()
                        .enumerate()
                        .map(|(k, f)| {
                            let as_name = if k == 0 { save.clone() } else { format!("mmproj-{save}") };
                            crate::download::file(&self.repo.0, "main", &f.0, &as_name, f.1, &f.2)
                        })
                        .collect();
                    self.downloads.insert(save.clone(), (0, files.iter().map(|f| f.size).sum()));
                    crate::download::start(save, files);
                }
            }
            Msg::Preset(name, url, kind) => {
                self.fields.insert(Field::ProviderName, name.into());
                self.fields.insert(Field::ProviderUrl, url.into());
                let _ = kind;
            }
            Msg::AddProvider => {
                let (name, base, key) =
                    (self.take(Field::ProviderName), self.take(Field::ProviderUrl), self.take(Field::ProviderKey));
                if name.is_empty() || base.is_empty() {
                    self.note = "A name and an address are needed.".into();
                    return Task::none();
                }
                let kind = if base.contains("anthropic.com") { "anthropic" } else { "openai" };
                let ep = Endpoint { id: crate::data::new_id(), name, kind: kind.into(), base, key, ..Default::default() };
                let id = ep.id.clone();
                self.s.endpoints.push(ep.clone());
                self.save();
                self.note = "Asking for its models…".into();
                return Task::perform(llm::list_models(ep), move |r| Msg::Listed(id.clone(), r));
            }
            Msg::Listed(id, r) => match r {
                Ok(models) => {
                    self.note = format!("{} models found.", models.len());
                    if let Some(e) = self.s.endpoints.iter_mut().find(|e| e.id == id) {
                        e.models = models;
                    }
                    self.save();
                }
                Err(e) => self.note = e,
            },
            Msg::UseProvider(id, model) => {
                self.picking = false;
                self.s.provider = id;
                self.s.remote_model = model;
                self.save();
                crate::local::stop();
                self.note = "This model answers from now on.".into();
            }
            Msg::RemoveProvider(id) => {
                self.s.endpoints.retain(|e| e.id != id);
                if self.s.provider == id {
                    self.s.provider.clear();
                }
                self.save();
            }
            Msg::AddServer => {
                let (name, url, token) =
                    (self.take(Field::ServerName), self.take(Field::ServerUrl), self.take(Field::ServerToken));
                if !name.is_empty() && !url.is_empty() {
                    let item = Named { id: String::new(), name, text: url, extra: crate::secret::seal(&token) };
                    core.store.put("mcp", "", &item);
                }
            }
            Msg::RemoveItem(id) => {
                core.store.remove(&id);
                crate::tools::arm(&core.store);
            }
            Msg::AddMemory => {
                let fact = self.take(Field::Memory);
                if !fact.is_empty() {
                    let item = Named { id: String::new(), name: String::new(), text: fact, extra: String::new() };
                    core.store.put("memory", "", &item);
                }
            }
            Msg::AddSkill => {
                let (name, body) = (self.take(Field::SkillName), self.take(Field::SkillText));
                if !name.is_empty() && !body.is_empty() {
                    let item = Named { id: String::new(), name, text: body, extra: String::new() };
                    core.store.put("skill", "", &item);
                }
            }
            Msg::AddTask => {
                let line = format!("{} {}", self.get(Field::TaskWhen).trim(), self.get(Field::TaskPrompt).trim());
                match crate::schedule::parse(&line, chrono::Local::now()) {
                    Some((when, next, prompt)) => {
                        core.store.save_job(&crate::schedule::Job {
                            id: crate::data::new_id(),
                            prompt,
                            when,
                            next,
                            enabled: true,
                            ws_id: Some(self.s.workspace.clone()),
                            last: None,
                        });
                        self.take(Field::TaskWhen);
                        self.take(Field::TaskPrompt);
                        crate::tools::arm(&core.store);
                    }
                    None => self.note = "Say when as: daily 08:00, weekdays 9am, every 2h, in 45m or at 17:30.".into(),
                }
            }
            Msg::AddWorkspace => {
                let name = self.take(Field::Workspace);
                if !name.is_empty() {
                    let item = Named { id: String::new(), name, text: String::new(), extra: String::new() };
                    let id = core.store.put("workspace", "", &item);
                    return self.update(Msg::Workspace(id));
                }
            }
            Msg::Workspace(id) => {
                self.s.workspace = id;
                self.save();
                self.conv.clear();
                self.shown.clear();
                let prompt = core.store.list("workspace", None).into_iter().find(|w| w.id == self.s.workspace);
                self.fields.insert(Field::WorkspacePrompt, prompt.map(|w| w.text).unwrap_or_default());
            }
            Msg::SaveWorkspacePrompt => {
                if let Some(mut w) = core.store.list("workspace", None).into_iter().find(|w| w.id == self.s.workspace) {
                    w.text = self.get(Field::WorkspacePrompt).to_string();
                    core.store.put("workspace", "", &w);
                    self.note = "Saved.".into();
                }
            }
            Msg::Set(flag, on) => {
                match flag {
                    Flag::Web => self.s.web = on,
                    Flag::Device => self.s.device = on,
                    Flag::ScreenControl => {
                        self.s.screen_control = on;
                        if on {
                            let _ = crate::bridge::call("open_accessibility", json!({}));
                        }
                    }
                    Flag::SeeScreen => self.s.see_screen = on,
                    Flag::Think => self.s.reasoning = on,
                    Flag::AutoListen => self.s.auto_listen = on,
                    Flag::Speak => self.s.speak_replies = on,
                    Flag::Share => {
                        self.s.share_network = on;
                        if self.s.share_key.is_empty() {
                            self.s.share_key = format!("np-{}", uuid::Uuid::new_v4().simple());
                        }
                        crate::local::stop();
                    }
                }
                self.save();
            }
            Msg::Context(n) => {
                self.s.window = n;
                self.save();
                crate::local::stop();
            }
            Msg::SaveToken => {
                let t = self.take(Field::HfToken);
                self.note = match crate::hftoken::set((!t.is_empty()).then_some(t.as_str())) {
                    Ok(()) if t.is_empty() => "Token removed.".into(),
                    Ok(()) => "Token saved, encrypted.".into(),
                    Err(e) => e,
                };
            }
        }
        Task::none()
    }

    fn on_event(&mut self, e: Event) -> Task<Msg> {
        match e {
            Event::Token { conv, text } if conv == self.conv => {
                self.busy = true;
                self.live.push_str(&text);
                if self.thinking.is_empty() {
                    let inline = llm::split_think(&self.live).0;
                    if !inline.is_empty() {
                        self.thinking_md = markdown::Content::parse(&inline);
                    }
                }
            }
            Event::Reasoning { conv, text } if conv == self.conv => {
                self.thinking.push_str(&text);
                self.thinking_md.push_str(&text);
            }
            Event::Saved { conv } if conv == self.conv => {
                self.live.clear();
                let reasoned = !self.thinking_md.items().is_empty();
                self.thinking.clear();
                self.thinking_md = markdown::Content::new();
                self.load();
                self.busy = true;
                // opened while it was being written: it stays open where it now is
                if reasoned && self.live_choice == Some(true) {
                    if let Some(at) = self.shown.iter().rposition(|m| m.role == "assistant") {
                        self.unfolded.insert(at);
                    }
                }
            }
            Event::Status { conv, text } if conv == self.conv => self.status = text,
            Event::Approve { conv, id, summary } if conv == self.conv => self.approval = Some((id, summary)),
            Event::Done { conv, text } if conv == self.conv => {
                self.live_choice = None;
                self.live.clear();
                self.status.clear();
                self.load();
                self.busy = false;
                if self.s.speak_replies {
                    let _ = crate::bridge::call("speak", json!({ "text": text }));
                }
            }
            Event::Failed { conv, error } if conv == self.conv => {
                self.live_choice = None;
                self.live.clear();
                self.status.clear();
                self.note = error;
                self.load();
                self.busy = false;
            }
            Event::Progress { file, done, total } => {
                self.downloads.insert(file, (done, total));
            }
            Event::Downloaded { file, error } => {
                self.downloads.remove(&file);
                match error {
                    Some(e) => self.note = format!("{file}: {e}"),
                    None => {
                        if self.s.local_model.is_empty() {
                            self.s.local_model = file.clone();
                            self.save();
                        }
                        self.note = format!("{file} is ready.");
                    }
                }
            }
            Event::File { path } => self.files.push(path),
            Event::Java { data } => {
                let s = |k: &str| data[k].as_str().unwrap_or("").to_string();
                match data["type"].as_str().unwrap_or("") {
                    "picture" => {
                        self.attached.push(s("path"));
                        self.screen = Screen::Chat;
                    }
                    "document" => {
                        let core = crate::core::get();
                        match core.store.add_document(&self.s.workspace, &s("name"), std::path::Path::new(&s("path"))) {
                            Ok(_) => self.note = format!("{} added to this workspace.", s("name")),
                            Err(e) => self.note = format!("{}: {e}", s("name")),
                        }
                        let _ = std::fs::remove_file(s("path"));
                    }
                    "listening" => {
                        self.hearing = data["on"].as_bool().unwrap_or(false).then(|| Hearing {
                            ready: data["ready"].as_bool().unwrap_or(false),
                            level: data["level"].as_f64().unwrap_or(0.0) as f32,
                            words: s("text"),
                        });
                    }
                    "heard" => {
                        let words = s("text");
                        if data["send"].as_bool().unwrap_or(false) {
                            // sent as if typed, with whatever was already in the box; while a reply
                            // is still being written it waits there instead
                            let all = format!("{} {words}", self.composer.text().trim()).trim().to_string();
                            if self.busy {
                                self.compose(&all);
                                return Task::none();
                            }
                            self.compose("");
                            return self.send(all);
                        }
                        let now = format!("{} {words}", self.composer.text().trim()).trim().to_string();
                        self.compose(&now);
                        return iced::widget::operation::focus(COMPOSER);
                    }
                    "share" => {
                        self.conv.clear();
                        self.shown.clear();
                        self.screen = Screen::Chat;
                        self.compose(&s("text"));
                    }
                    "open" => return self.update(Msg::Open(s("conv"))),
                    "new" => return self.update(Msg::NewChat),
                    "note" => self.note = s("text"),
                    _ => {}
                }
            }
            _ => {}
        }
        Task::none()
    }

    // ---- views ----

    fn view(&self) -> El<'_> {
        let i = self.insets;
        container(iced::widget::responsive(move |size| {
            // the keyboard takes height away; the shape of the window is judged without that
            let side = side_width(size.width + i.left + i.right, size.height + i.top + i.bottom);
            match side {
                Some(w) => {
                    let line = container(space()).width(1).height(Length::Fill).style(|_| container::Style {
                        background: Some(Background::Color(RAISED)),
                        ..Default::default()
                    });
                    row![container(self.side()).width(w - 1.0), line, self.main(true)].into()
                }
                None => self.main(false),
            }
        }))
        .padding(Padding { top: i.top, bottom: i.bottom, left: i.left, right: i.right })
        .width(Length::Fill)
        .height(Length::Fill)
        .style(|_| container::Style { background: Some(Background::Color(PAGE)), text_color: Some(TEXT), ..Default::default() })
        .into()
    }

    /// The pane that stays beside the page on wide screens: where to go, and the chats.
    fn side(&self) -> El<'_> {
        let core = crate::core::get();
        let brand = row![image(badge()).width(30).height(30), label("Nightperch", 18.0, TEXT)]
            .spacing(10)
            .align_y(Alignment::Center);
        let mut list = column![container(brand).padding([10, 10])].spacing(2).padding([4, 10]);
        list = list.push(press(label("+  New chat", 14.0, TEXT), Msg::NewChat, RAISED, 12.0, [10, 12]).width(Length::Fill));
        for (screen, name, glyph) in PAGES {
            let line = row![icon(glyph, 17.0, TEXT), label(name, 14.0, TEXT)].spacing(12).align_y(Alignment::Center);
            let base = if screen == self.screen { CARD } else { Color::TRANSPARENT };
            list = list.push(press(line, Msg::Go(screen), base, 12.0, [9, 12]).width(Length::Fill));
        }
        list = list.push(container(head("RECENT")).padding([8, 12]));
        for c in core.store.convs(&self.s.workspace, "").into_iter().take(30) {
            let base = if c.id == self.conv { CARD } else { Color::TRANSPARENT };
            list = list.push(press(label(c.title, 13.0, MUTED), Msg::Open(c.id), base, 10.0, [8, 12]).width(Length::Fill));
        }
        scroll(list).height(Length::Fill).into()
    }

    fn main(&self, wide: bool) -> El<'_> {
        let title = PAGES.iter().find(|p| p.0 == self.screen).map_or("Nightperch", |p| p.1);
        let title = if self.screen == Screen::Chat && !wide { "Nightperch" } else { title };
        let mut bar = row![].spacing(6).align_y(Alignment::Center);
        if !wide {
            bar = bar.push(tool("panel", Msg::Drawer(true)));
        }
        // on the chat page the title is the model that answers, and opens the choice of others
        let picking = self.picking && self.screen == Screen::Chat && !(self.drawer && !wide);
        if self.screen == Screen::Chat && !(self.drawer && !wide) {
            let name = row![label(self.model_name(), 17.0, TEXT), icon("down", 16.0, MUTED)]
                .spacing(6)
                .align_y(Alignment::Center);
            bar = bar.push(press(name, Msg::Picker(!self.picking), Color::TRANSPARENT, 12.0, [8, 6]));
        } else {
            bar = bar.push(container(label(title, 18.0, TEXT)).padding([8, 6]));
        }
        bar = bar.push(space().width(Length::Fill));
        if self.screen == Screen::Chat && !wide {
            bar = bar.push(tool("plus", Msg::NewChat));
        }
        let body: El<'_> = if picking {
            self.picker()
        } else if self.drawer && !wide {
            self.drawer_view()
        } else {
            match self.screen {
                Screen::Chat => self.chat(),
                Screen::History => self.page(self.history()),
                Screen::Models => self.page(self.models()),
                Screen::Documents => self.page(self.documents()),
                Screen::Memory => self.page(self.memory()),
                Screen::Tasks => self.page(self.tasks()),
                Screen::Connect => self.page(self.connect()),
                Screen::Settings => self.page(self.settings()),
            }
        };
        let mut all = column![bar.padding([4, 8]), body];
        if !self.note.is_empty() {
            all = all.push(container(label(self.note.clone(), 12.5, MUTED)).padding([4, 16]));
        }
        container(all.max_width(READABLE)).center_x(Length::Fill).height(Length::Fill).into()
    }

    fn page<'a>(&'a self, content: Column<'a, Msg>) -> El<'a> {
        scroll(container(content.spacing(10)).padding([8, 14])).height(Length::Fill).into()
    }

    /// "Thinking", folded away until it is pressed. While the reply is being made the brain beats.
    fn reasoning<'a>(&'a self, at: usize, thought: &'a [markdown::Item], live: bool) -> El<'a> {
        let open = if at == LIVE { self.live_open() } else { self.unfolded.contains(&at) };
        let beat = if live { (self.pulse as f32 * 0.25).sin() * 0.5 + 0.5 } else { 1.0 };
        let tint = if live { Color { a: 0.45 + 0.55 * beat, ..TEAL } } else { MUTED };
        // a box of one size, so the words do not shift as the brain grows
        let brain = container(icon("brain", if live { 16.0 + 3.0 * beat } else { 16.0 }, tint))
            .width(22)
            .height(22)
            .center_x(22)
            .center_y(22);
        let name = match (live, self.status.is_empty()) {
            (true, false) => self.status.as_str(),
            (true, true) => "Thinking",
            _ => "Thought",
        };
        let mut head = row![brain, label(name.to_string(), 13.0, MUTED)].spacing(8).align_y(Alignment::Center);
        if !thought.is_empty() {
            head = head.push(icon(if open { "up" } else { "down" }, 14.0, FAINT));
        }
        let mut all = column![press(head, Msg::Unfold(at), Color::TRANSPARENT, 10.0, [6, 4])].spacing(4);
        if open && !thought.is_empty() {
            let words = markdown::view(thought, markdown::Settings::with_text_size(12.5, crate::theme::theme())).map(Msg::Link);
            let text = container(words)
                .padding(12)
                .width(Length::Fill)
                .style(|_| container::Style {
                    background: Some(Background::Color(CARD)),
                    border: Border { radius: 12.0.into(), ..Default::default() },
                    ..Default::default()
                });
            // while it is being written it stays a window on the newest lines
            if at == LIVE {
                all = all.push(container(scroll(text).anchor_bottom().height(Length::Shrink)).max_height(260));
            } else {
                all = all.push(text);
            }
        }
        all.into()
    }

    /// Whether the reasoning of the reply being written is showing.
    fn live_open(&self) -> bool {
        self.live_choice.unwrap_or_else(|| crate::calls::strip_calls(&llm::split_think(&self.live).1).is_empty())
    }

    /// Put words in the composer, with the cursor after them.
    fn compose(&mut self, words: &str) {
        self.composer = text_editor::Content::with_text(words);
        self.composer.perform(text_editor::Action::Move(text_editor::Motion::DocumentEnd));
    }

    fn model_name(&self) -> String {
        let name = if self.s.provider.is_empty() { &self.s.local_model } else { &self.s.remote_model };
        if name.is_empty() {
            return "Choose a model".into();
        }
        let short = pretty(name);
        match short.char_indices().nth(26) {
            Some((at, _)) => format!("{}…", &short[..at]),
            None => short,
        }
    }

    /// Every model that can answer: those on the phone, then those of each provider.
    fn picker(&self) -> El<'_> {
        let choice = |name: String, on: bool, msg: Msg| {
            let base = if on { CARD } else { Color::TRANSPARENT };
            let line = row![label(name, 15.0, TEXT).width(Length::Fill), label(if on { "✓" } else { "" }, 15.0, TEAL)];
            press(line, msg, base, 14.0, [12, 14]).width(Length::Fill)
        };
        let mut list = column![container(head("ON THIS PHONE")).padding([4, 14])].spacing(4).padding([4, 12]);
        let have = crate::local::models();
        if have.is_empty() {
            list = list.push(container(label("Nothing downloaded yet.", 13.0, MUTED)).padding([4, 14]));
        }
        for (name, _) in have {
            let on = self.s.provider.is_empty() && self.s.local_model == name;
            list = list.push(choice(pretty(&name), on, Msg::UseLocal(name)));
        }
        for e in &self.s.endpoints {
            list = list.push(container(label(e.name.clone(), 11.0, FAINT)).padding([8, 14]));
            for m in e.models.iter().take(30) {
                let on = self.s.provider == e.id && self.s.remote_model == *m;
                list = list.push(choice(m.clone(), on, Msg::UseProvider(e.id.clone(), m.clone())));
            }
        }
        list = list.push(press(label("Get more models", 15.0, MUTED), Msg::Go(Screen::Models), Color::TRANSPARENT, 14.0, [12, 14]));
        scroll(list).height(Length::Fill).into()
    }

    fn drawer_view(&self) -> El<'_> {
        let mut list = column![].spacing(4).padding([8, 12]);
        for (screen, name, glyph) in PAGES {
            let line = row![icon(glyph, 20.0, TEXT), label(name, 16.0, TEXT)].spacing(14).align_y(Alignment::Center);
            let base = if screen == self.screen { CARD } else { Color::TRANSPARENT };
            list = list.push(press(line, Msg::Go(screen), base, 14.0, [14, 14]).width(Length::Fill));
        }
        scroll(list).height(Length::Fill).into()
    }

    fn chat(&self) -> El<'_> {
        let mut log = column![].spacing(12).padding([8, 14]);
        if self.shown.is_empty() && self.live.is_empty() {
            let mut start = column![
                container(image(badge()).width(88).height(88)).center_x(Length::Fill),
                container(label("What can I do for you?", 21.0, TEXT)).center_x(Length::Fill),
            ]
            .spacing(14)
            .padding([40, 0]);
            for s in [
                "What's on my calendar this week?",
                "Set a timer for 10 minutes",
                "Search the web for today's news",
                "Draft a text saying I'm running late",
            ] {
                start = start.push(container(chip(s, Msg::Suggest(s))).center_x(Length::Fill));
            }
            log = log.push(start);
        }
        let last = self.shown.len().saturating_sub(1);
        for (n, m) in self.shown.iter().enumerate() {
            match m.role.as_str() {
                "user" => {
                    let mut inner = column![label(m.content.clone(), 15.0, TEXT)].spacing(6);
                    for p in &m.pictures {
                        inner = inner.push(image(image::Handle::from_path(p)).width(180));
                    }
                    let bubble = container(inner).padding([10, 14]).max_width(300).style(|_| container::Style {
                        background: Some(Background::Color(RAISED)),
                        border: Border { radius: 18.0.into(), ..Default::default() },
                        ..Default::default()
                    });
                    log = log.push(row![space().width(Length::Fill), bubble]);
                }
                "assistant" => {
                    if !m.thought.is_empty() {
                        log = log.push(self.reasoning(n, &m.thought, false));
                    }
                    if m.content.trim().is_empty() {
                        continue;
                    }
                    let md = markdown::view(&m.md, markdown::Settings::with_text_size(15.0, crate::theme::theme()))
                        .map(Msg::Link);
                    let mut part = column![md].spacing(4);
                    let mut actions = row![
                        press(icon("copy", 15.0, FAINT), Msg::Copy(m.content.clone()), Color::TRANSPARENT, 99.0, [6, 8]),
                        press(icon("play", 15.0, FAINT), Msg::Speak(m.content.clone()), Color::TRANSPARENT, 99.0, [6, 8]),
                    ];
                    actions = actions.push(press(icon("route", 15.0, FAINT), Msg::Fork(n), Color::TRANSPARENT, 99.0, [6, 8]));
                    if n == last && !self.busy {
                        actions = actions.push(press(icon("refresh", 15.0, FAINT), Msg::Retry, Color::TRANSPARENT, 99.0, [6, 8]));
                    }
                    if let Some(speed) = m.speed {
                        actions = actions.push(container(label(format!("{speed:.1} tok/s"), 11.5, FAINT)).padding([0, 6]));
                    }
                    let actions = actions.align_y(Alignment::Center);
                    part = part.push(actions);
                    log = log.push(part);
                }
                _ => {
                    let name = m.content.split('"').nth(1).unwrap_or("tool");
                    let failed = m.content.contains("status=\"error\"");
                    let line = format!("{} {}", if failed { "✗" } else { "✓" }, name.replace('_', " "));
                    log = log.push(label(line, 12.0, FAINT));
                }
            }
        }
        let said = crate::calls::strip_calls(&llm::split_think(&self.live).1);
        let thought = self.thinking_md.items();
        if said.is_empty() {
            if self.busy && self.approval.is_none() {
                log = log.push(self.reasoning(LIVE, thought, true));
            }
        } else {
            if !thought.is_empty() {
                log = log.push(self.reasoning(LIVE, thought, false));
            }
            let md = markdown::view(&self.live_md, markdown::Settings::with_text_size(15.0, crate::theme::theme()));
            log = log.push(md.map(Msg::Link));
        }
        for path in &self.files {
            let name = path.rsplit('/').next().unwrap_or(path);
            log = log.push(row![chip(format!("Share {name}"), Msg::Java("share_files"))]);
        }
        let mut bottom = column![].spacing(8).padding([8, 10]);
        if let Some((_, what)) = &self.approval {
            bottom = bottom.push(card(
                column![
                    label("Allow this?", 12.0, FAINT),
                    label(what.clone(), 14.0, TEXT),
                    row![
                        main_button("Allow", Msg::Approve(true)),
                        chip("Don't", Msg::Approve(false)),
                        chip("Stop asking", Msg::AllowAll)
                    ]
                    .spacing(8)
                ]
                .spacing(8),
            ));
        }
        if !self.attached.is_empty() {
            let mut thumbs = Row::new().spacing(8);
            for (i, p) in self.attached.iter().enumerate() {
                thumbs = thumbs.push(press(image(image::Handle::from_path(p)).width(56).height(56), Msg::Unattach(i), CARD, 10.0, [2, 2]));
            }
            bottom = bottom.push(thumbs);
        }
        // grows a line at a time with what is typed, then scrolls
        let input = text_editor(&self.composer)
            .id(COMPOSER)
            .placeholder("Message Nightperch")
            .on_action(Msg::Compose)
            .padding([12, 14])
            .size(15)
            .max_height(160)
            .style(|_, status| {
                let focused = matches!(status, text_editor::Status::Focused { .. });
                text_editor::Style {
                    background: Background::Color(CARD),
                    border: Border { radius: 22.0.into(), width: 1.0, color: if focused { hex(0x4A4A4A) } else { CARD } },
                    placeholder: FAINT,
                    value: TEXT,
                    selection: hex(0x505050),
                }
            });
        if let Some(h) = &self.hearing {
            let size = 12.0 + 14.0 * h.level;
            let dot = container(space()).width(size).height(size).style(|_| container::Style {
                background: Some(Background::Color(PRIMARY)),
                border: Border { radius: 99.0.into(), ..Default::default() },
                ..Default::default()
            });
            let what = if h.ready { "Listening, speak now" } else { "Starting the microphone…" };
            let mut said = column![label(what, 15.0, TEXT)].spacing(3).width(Length::Fill);
            if !h.words.is_empty() {
                said = said.push(label(h.words.clone(), 13.0, FAINT));
            }
            bottom = bottom.push(card(
                row![container(dot).center_x(28).center_y(28), said, chip("Cancel", Msg::Java("stop_listening"))]
                    .spacing(10)
                    .align_y(Alignment::Center),
            ));
        }
        let mic = if self.hearing.is_some() { Msg::Java("stop_listening") } else { Msg::Java("listen") };
        let go = if self.busy { tool("stop", Msg::Stop) } else { tool("send", Msg::Send) };
        bottom = bottom.push(row![input, go].spacing(4).align_y(Alignment::End));
        bottom = bottom.push(
            row![
                chip("Photo", Msg::Java("take_photo")),
                chip("Image", Msg::Java("pick_picture")),
                chip("File", Msg::Java("pick_document")),
                space().width(Length::Fill),
                tool("mic", mic),
                tool("globe", Msg::Java("voice_mode")),
            ]
            .spacing(6)
            .align_y(Alignment::Center),
        );
        column![scroll(log).anchor_bottom().height(Length::Fill), bottom].into()
    }

    fn history(&self) -> Column<'_, Msg> {
        let core = crate::core::get();
        let mut c = column![head("WORKSPACE")];
        let mut spaces = Row::new().spacing(8);
        let mut all = vec![Named { id: "main".into(), name: "My Workspace".into(), text: String::new(), extra: String::new() }];
        all.extend(core.store.list("workspace", None));
        for w in all {
            let on = w.id == self.s.workspace;
            spaces = spaces.push(if on { main_button(w.name, Msg::Workspace(w.id)) } else { chip(w.name, Msg::Workspace(w.id)) });
        }
        c = c.push(spaces.wrap());
        c = c.push(
            row![
                field("New workspace", self.get(Field::Workspace))
                    .on_input(|v| Msg::Edit(Field::Workspace, v))
                    .on_submit(Msg::AddWorkspace)
                    .padding(10),
                chip("Add", Msg::AddWorkspace)
            ]
            .spacing(8)
            .align_y(Alignment::Center),
        );
        if self.s.workspace != "main" {
            c = c.push(
                row![
                    field("Instructions for this workspace", self.get(Field::WorkspacePrompt))
                        .on_input(|v| Msg::Edit(Field::WorkspacePrompt, v))
                        .padding(10),
                    chip("Save", Msg::SaveWorkspacePrompt)
                ]
                .spacing(8)
                .align_y(Alignment::Center),
            );
        }
        if !self.conv.is_empty() {
            c = c.push(head("SHARE THE OPEN CHAT AS"));
            let mut formats = Row::new().spacing(6);
            for f in ["md", "txt", "json", "pdf"] {
                formats = formats.push(chip(f.to_uppercase(), Msg::Export(self.conv.clone(), f)));
            }
            c = c.push(formats.wrap());
        }
        c = c.push(head("CHATS")).push(
            field("Search chats", self.get(Field::Search)).on_input(|v| Msg::Edit(Field::Search, v)).padding(10),
        );
        for Conv { id, title, updated } in core.store.convs(&self.s.workspace, self.get(Field::Search)) {
            let when = chrono::DateTime::from_timestamp(updated, 0)
                .map(|t| t.with_timezone(&chrono::Local).format("%-d %b %H:%M").to_string())
                .unwrap_or_default();
            let line = column![label(title, 14.0, TEXT), label(when, 11.0, FAINT)].spacing(2);
            c = c.push(
                row![
                    press(line, Msg::Open(id.clone()), CARD, 12.0, [10, 12]).width(Length::Fill),
                    tool("trash", Msg::Delete(id))
                ]
                .spacing(4)
                .align_y(Alignment::Center),
            );
        }
        c
    }

    fn progress<'a>(&'a self, name: &str) -> Option<El<'a>> {
        let (done, total) = *self.downloads.get(name)?;
        Some(
            row![
                label(format!("{} of {}", size(done), size(total)), 13.0, TEAL).width(Length::Fill),
                chip("Cancel", Msg::Cancel(name.to_string()))
            ]
            .align_y(Alignment::Center)
            .into(),
        )
    }

    fn models(&self) -> Column<'_, Msg> {
        let have = crate::local::models();
        let mut c = column![head("ON THIS PHONE")];
        if have.is_empty() {
            c = c.push(label("Nothing downloaded yet.", 13.0, MUTED));
        }
        for (name, bytes) in &have {
            let used = self.s.provider.is_empty() && self.s.local_model == *name;
            let action = if used { label("Answering", 13.0, TEAL).into() } else { chip("Use", Msg::UseLocal(name.clone())) };
            let eyes = if crate::local::projector(name).is_some() { " · sees pictures" } else { "" };
            c = c.push(card(
                row![
                    column![label(name.clone(), 13.5, TEXT), label(format!("{}{eyes}", size(*bytes)), 11.0, FAINT)]
                        .width(Length::Fill),
                    action,
                    tool("trash", Msg::RemoveModel(name.clone()))
                ]
                .spacing(6)
                .align_y(Alignment::Center),
            ));
        }
        c = c.push(head("MADE FOR PHONES"));
        for (i, m) in CATALOG.iter().enumerate() {
            if have.iter().any(|h| h.0 == m.file.0) && !self.downloads.contains_key(m.file.0) {
                continue;
            }
            let total = m.file.1 + m.projector.map_or(0, |p| p.1);
            let action = self.progress(m.file.0).unwrap_or_else(|| main_button(format!("Get · {}", size(total)), Msg::Get(i)));
            c = c.push(card(column![label(m.name, 15.0, TEXT), label(m.about, 12.0, MUTED), action].spacing(6)));
        }
        c = c.push(head("FROM HUGGING FACE")).push(
            row![
                field("Search GGUF models", self.get(Field::HfQuery))
                    .on_input(|v| Msg::Edit(Field::HfQuery, v))
                    .on_submit(Msg::HfSearch)
                    .padding(10),
                tool("search", Msg::HfSearch)
            ]
            .align_y(Alignment::Center),
        );
        for name in self.downloads.keys().filter(|n| !CATALOG.iter().any(|m| m.file.0 == n.as_str())) {
            if let Some(p) = self.progress(name) {
                c = c.push(card(column![label(name.clone(), 13.0, TEXT), p].spacing(6)));
            }
        }
        if self.repo.0.is_empty() {
            for repo in &self.found {
                c = c.push(press(label(repo.clone(), 13.0, TEXT), Msg::HfOpen(repo.clone()), CARD, 12.0, [12, 12]).width(Length::Fill));
            }
        } else {
            c = c.push(label(self.repo.0.clone(), 14.0, TEXT));
            for (i, (name, set)) in self.repo.1.iter().enumerate() {
                c = c.push(card(
                    row![
                        label(name.clone(), 12.5, TEXT).width(Length::Fill),
                        chip(format!("Get · {}", size(set.iter().map(|f| f.1).sum())), Msg::HfGet(i))
                    ]
                    .spacing(6)
                    .align_y(Alignment::Center),
                ));
            }
        }
        c = c.push(head("HUGGING FACE TOKEN (for gated models)")).push(
            row![
                field("hf_…", self.get(Field::HfToken))
                    .on_input(|v| Msg::Edit(Field::HfToken, v))
                    .secure(true)
                    .padding(10),
                chip("Save", Msg::SaveToken)
            ]
            .spacing(8)
            .align_y(Alignment::Center),
        );
        c
    }

    fn documents(&self) -> Column<'_, Msg> {
        let core = crate::core::get();
        let mut c = column![
            label("Documents in this workspace. Replies use the passages that match what you ask, and name the file.", 13.0, MUTED),
            main_button("Add a document", Msg::Java("pick_document")),
        ];
        for d in core.store.list("doc", Some(&self.s.workspace)) {
            c = c.push(card(
                row![label(d.name, 14.0, TEXT).width(Length::Fill), tool("trash", Msg::RemoveItem(d.id))]
                    .align_y(Alignment::Center),
            ));
        }
        c
    }

    fn items<'a>(&'a self, mut c: Column<'a, Msg>, kind: &str, empty: &'a str) -> Column<'a, Msg> {
        let all = crate::core::get().store.list(kind, None);
        if all.is_empty() {
            c = c.push(label(empty, 13.0, MUTED));
        }
        for m in all {
            let mut words = column![].spacing(2).width(Length::Fill);
            if !m.name.is_empty() && kind != "job" {
                words = words.push(label(m.name.clone(), 14.0, TEXT));
            }
            let body = if kind == "mcp" { m.text.clone() } else { m.text.chars().take(200).collect() };
            words = words.push(label(body, 12.5, MUTED));
            c = c.push(card(row![words, tool("trash", Msg::RemoveItem(m.id))].align_y(Alignment::Center)));
        }
        c
    }

    fn entry<'a>(&'a self, hint: &str, f: Field) -> iced::widget::TextInput<'a, Msg> {
        field(hint, self.get(f)).on_input(move |v| Msg::Edit(f, v)).padding(10)
    }

    fn memory(&self) -> Column<'_, Msg> {
        let mut c = column![head("WHAT IT KNOWS ABOUT YOU")];
        c = self.items(c, "memory", "Nothing yet. It saves facts as you talk, or add one here.");
        c = c.push(
            row![self.entry("Add a fact", Field::Memory).on_submit(Msg::AddMemory), chip("Add", Msg::AddMemory)]
                .spacing(8)
                .align_y(Alignment::Center),
        );
        c = c.push(head("SKILLS"));
        c = self.items(c, "skill", "A skill is a procedure it follows when a request matches.");
        c.push(self.entry("Skill name", Field::SkillName))
            .push(self.entry("What to do, step by step", Field::SkillText))
            .push(chip("Add skill", Msg::AddSkill))
    }

    fn tasks(&self) -> Column<'_, Msg> {
        let core = crate::core::get();
        let mut c = column![label(
            "Requests that run by themselves; you get a notification with the answer. Anything your approval level would ask about is skipped.",
            13.0,
            MUTED
        )];
        c = c
            .push(self.entry("When: daily 08:00, every 2h, in 45m…", Field::TaskWhen))
            .push(self.entry("What to do", Field::TaskPrompt))
            .push(main_button("Schedule", Msg::AddTask));
        for j in core.store.jobs() {
            c = c.push(card(
                row![
                    column![label(j.prompt.clone(), 14.0, TEXT), label(crate::schedule::describe(&j), 12.0, MUTED)]
                        .width(Length::Fill),
                    tool("trash", Msg::RemoveItem(j.id))
                ]
                .align_y(Alignment::Center),
            ));
        }
        c
    }

    fn connect(&self) -> Column<'_, Msg> {
        let mut c = column![head("PROVIDERS AND YOUR PC")];
        for e in &self.s.endpoints {
            let mut inner = column![row![
                column![label(e.name.clone(), 14.0, TEXT), label(e.base.clone(), 11.0, FAINT)].width(Length::Fill),
                tool("trash", Msg::RemoveProvider(e.id.clone()))
            ]]
            .spacing(6);
            let mut models = Row::new().spacing(6);
            for m in e.models.iter().take(30) {
                let on = self.s.provider == e.id && self.s.remote_model == *m;
                let msg = Msg::UseProvider(e.id.clone(), m.clone());
                models = models.push(if on { main_button(m.clone(), msg) } else { chip(m.clone(), msg) });
            }
            inner = inner.push(models.wrap());
            c = c.push(card(inner));
        }
        c = c.push(label(
            "Your PC: in Nightperch on the desktop, turn on Settings → API server with other devices allowed, then enter its address and key.",
            12.0,
            MUTED,
        ));
        let mut presets = Row::new().spacing(6);
        for (name, url) in [
            ("My PC", "http://192.168.1.10:11500/v1"),
            ("OpenAI", "https://api.openai.com/v1"),
            ("Anthropic", "https://api.anthropic.com/v1"),
            ("OpenRouter", "https://openrouter.ai/api/v1"),
            ("Groq", "https://api.groq.com/openai/v1"),
            ("Ollama", "http://192.168.1.10:11434/v1"),
            ("LM Studio", "http://192.168.1.10:1234/v1"),
        ] {
            presets = presets.push(chip(name, Msg::Preset(name, url, "")));
        }
        c = c
            .push(presets.wrap())
            .push(self.entry("Name", Field::ProviderName))
            .push(self.entry("Address", Field::ProviderUrl))
            .push(self.entry("Key", Field::ProviderKey).secure(true))
            .push(main_button("Add provider", Msg::AddProvider))
            .push(head("TOOL SERVERS (MCP over HTTP)"));
        c = self.items(c, "mcp", "None yet.");
        c.push(self.entry("Name", Field::ServerName))
            .push(self.entry("Address", Field::ServerUrl))
            .push(self.entry("Token (optional)", Field::ServerToken).secure(true))
            .push(chip("Add tool server", Msg::AddServer))
    }

    fn approval_levels(&self) -> El<'_> {
        let mut levels = Row::new().spacing(6);
        for (name, level) in [("Never ask", Approvals::Never), ("Risky only", Approvals::Risky), ("Always ask", Approvals::Always)] {
            let msg = Msg::Approvals(level);
            levels = levels.push(if self.s.approvals == level { main_button(name, msg) } else { chip(name, msg) });
        }
        let about = match self.s.approvals {
            Approvals::Never => "It just does what you ask, screen control included.",
            Approvals::Risky => "Asks before messages, calls, sharing, links, tool servers and pressing things in other apps.",
            Approvals::Always => "Asks before anything is changed or sent.",
        };
        card(column![label("Approvals", 14.0, TEXT), levels.wrap(), label(about, 11.5, MUTED)].spacing(8))
    }

    fn settings(&self) -> Column<'_, Msg> {
        let s = &self.s;
        let switch = |name: &'static str, about: &'static str, on: bool, flag: Flag| -> El<'_> {
            card(
                row![
                    column![label(name, 14.0, TEXT), label(about, 11.5, MUTED)].spacing(3).width(Length::Fill),
                    toggler(on).on_toggle(move |v| Msg::Set(flag, v)).size(26)
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            )
        };
        let mut c = column![
            head("ASSISTANT"),
            main_button("Make Nightperch the device assistant", Msg::Java("open_assistant_settings")),
            label("Then hold the power button or swipe from a bottom corner to call it over any app.", 12.0, MUTED),
            switch("Look at the screen", "When called, it gets what is on your screen to work with.", s.see_screen, Flag::SeeScreen),
            switch("Listen at once", "Start listening as soon as the assistant opens.", s.auto_listen, Flag::AutoListen),
            switch("Read replies aloud", "Uses the phone's own voice.", s.speak_replies, Flag::Speak),
            head("WHAT IT MAY DO"),
            self.approval_levels(),
            switch("Use the web", "Search and read pages.", s.web, Flag::Web),
            switch("Use the phone", "Apps, alarms, calendar, contacts, messages, torch, volume.", s.device, Flag::Device),
            switch("Control other apps", "Read the screen, press and type. Needs the accessibility switch.", s.screen_control, Flag::ScreenControl),
            chip("Allow reading notifications", Msg::Java("open_notification_access")),
            chip("Grant calendar, contacts, microphone and location", Msg::Java("request_permissions")),
            head("MODEL ON THIS PHONE"),
        ];
        let mut sizes = Row::new().spacing(6);
        for n in [2048u32, 4096, 8192, 16384] {
            let l = format!("{}k context", n / 1024);
            sizes = sizes.push(if s.window == n { main_button(l, Msg::Context(n)) } else { chip(l, Msg::Context(n)) });
        }
        c = c.push(sizes.wrap());
        c = c.push(switch("Think before answering", "Better answers; replies take longer. Open Thinking to read it.", s.reasoning, Flag::Think));
        c = c.push(switch(
            "Share this model on your network",
            "Other devices can use it with the key below. Plain HTTP: trusted networks only.",
            s.share_network,
            Flag::Share,
        ));
        if s.share_network {
            let at = format!("http://<this phone's address>:{}/v1\nKey: {}", crate::local::SHARED_PORT, s.share_key);
            c = c.push(label(at, 12.0, MUTED)).push(chip("Copy key", Msg::Copy(s.share_key.clone())));
        }
        c.push(head("ABOUT YOU"))
            .push(self.entry("Your name", Field::UserName))
            .push(self.entry("How should it behave?", Field::Instructions))
            .push(label("Nightperch 0.4.0 · by quietsource · GPL-3.0\nEmoji: Twemoji by Twitter, CC-BY 4.0. Model server: llama.cpp (MIT).", 11.0, FAINT))
    }
}

/// The assistant panel is Java and reads these switches as files.
fn mark(s: &Settings) {
    for (name, on) in [("see-screen", s.see_screen), ("auto-listen", s.auto_listen)] {
        let flag = crate::data::home().join(name);
        if on {
            let _ = std::fs::write(flag, "");
        } else {
            let _ = std::fs::remove_file(flag);
        }
    }
}

/// The catalog's name for a model file, else the file's name without its ending.
fn pretty(file: &str) -> String {
    match crate::catalog::CATALOG.iter().find(|m| m.file.0 == file) {
        Some(m) => m.name.into(),
        None => file.trim_end_matches(".gguf").into(),
    }
}

pub fn badge() -> image::Handle {
    static BADGE: std::sync::LazyLock<image::Handle> =
        std::sync::LazyLock::new(|| image::Handle::from_bytes(include_bytes!("../../assets/nightperch-256.png").as_slice()));
    BADGE.clone()
}

