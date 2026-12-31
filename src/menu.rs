//! Right-click menus for everything on screen, and the small dialog they open for
//! renaming and for confirming anything that cannot be undone.
use crate::app::{App, Msg, Screen, Server};
use crate::icons::icon;
use crate::theme::{self, *};
use crate::ui::{bold, pad, short, txt, Look};
use iced::widget::{column, container, mouse_area, responsive, row, space, stack, text_editor, text_input};
use iced::{Alignment, Element, Length, Padding, Point, Task};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

type El<'a> = Element<'a, Msg>;

const WIDTH: f32 = 236.0;
const ROW: f32 = 32.0;
const RULE: f32 = 9.0;
const DIALOG_INPUT: &str = "dialog-input";

/// Where the pointer last was, in window coordinates. Written by the event listener
/// without sending a message, so following the pointer costs no redraws.
static CURSOR: AtomicU64 = AtomicU64::new(0);

pub fn track_cursor(p: Point) {
    CURSOR.store(((p.x.to_bits() as u64) << 32) | p.y.to_bits() as u64, Ordering::Relaxed);
}
fn cursor() -> Point {
    let v = CURSOR.load(Ordering::Relaxed);
    Point::new(f32::from_bits((v >> 32) as u32), f32::from_bits(v as u32))
}

/// A single-line text box that can be right-clicked: its value and how to change it.
#[derive(Clone)]
pub struct Field {
    pub value: String,
    pub secret: bool,
    pub set: Arc<dyn Fn(String) -> Msg + Send + Sync>,
}
impl std::fmt::Debug for Field {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Field")
    }
}

/// The multi-line editors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Editor {
    Composer,
    Skill,
}

/// What was right-clicked.
#[derive(Clone, Debug)]
pub enum Target {
    App,
    Chat(String),
    Project(String),
    Message(i64),
    Editor(Editor),
    Field(Field),
    Model(PathBuf),
    EngModel(String),
    CatalogModel(String),
    HfModel(String),
    Download(String),
    EngDownload(String),
    EngPaused(String),
    Skill(String),
    Fact(i64),
    Found(i64),
    Mcp(String),
    Endpoint(String),
    Attachment(String, Option<usize>),
}

#[derive(Clone, Debug)]
pub enum Then {
    Send(Box<Msg>),
    RenameChat(String),
    RenameProject(String),
}

#[derive(Clone, Debug)]
pub struct Dialog {
    pub title: String,
    pub body: String,
    pub ok: String,
    pub danger: bool,
    pub input: Option<String>,
    pub then: Then,
}

#[derive(Clone, Debug)]
pub enum Act {
    Open(Target),
    Close,
    Pick(Box<Msg>),
    Ask(Box<Dialog>),
    Input(String),
    Ok,
    Cancel,
    Pin(String, bool),
    MoveChat(String, Option<String>),
    Export(String),
    Exported(Result<String, String>),
    CopyChat(String),
    ShowFolder(PathBuf),
    Reveal(PathBuf),
    /// open a file with its usual program
    OpenFile(PathBuf),
    OpenUrl(String),
    Copy(Editor),
    Cut(Editor),
    SelectAll(Editor),
    Paste(Editor),
    Pasted(Editor, Option<String>),
    FieldPaste(Field),
    FieldPasted(Field, Option<String>),
}

struct Item {
    icon: &'static str,
    label: String,
    msg: Option<Msg>,
    danger: bool,
}
enum Entry {
    Item(Item),
    Rule,
}

fn item(icon: &'static str, label: impl Into<String>, msg: Msg) -> Entry {
    Entry::Item(Item { icon, label: label.into(), msg: Some(msg), danger: false })
}
fn danger(icon: &'static str, label: impl Into<String>, msg: Msg) -> Entry {
    Entry::Item(Item { icon, label: label.into(), msg: Some(msg), danger: true })
}
fn act(a: Act) -> Msg {
    Msg::Ui(a)
}
fn ask(title: impl Into<String>, body: impl Into<String>, ok: &str, then: Msg) -> Msg {
    act(Act::Ask(Box::new(Dialog {
        title: title.into(),
        body: body.into(),
        ok: ok.into(),
        danger: true,
        input: None,
        then: Then::Send(Box::new(then)),
    })))
}

/// Wrap anything so that right-clicking it opens the menu for `t`. The innermost one wins.
pub fn ctx<'a>(t: Target, content: impl Into<El<'a>>) -> El<'a> {
    mouse_area(content).on_right_press(Msg::Ui(Act::Open(t))).into()
}

/// The fenced code blocks of a reply, joined.
pub fn code_of(text: &str) -> String {
    let (mut out, mut cur, mut open) = (Vec::new(), Vec::new(), false);
    for l in text.lines() {
        if l.trim_start().starts_with("```") {
            if open {
                out.push(cur.join("\n"));
                cur.clear();
            }
            open = !open;
        } else if open {
            cur.push(l);
        }
    }
    if open && !cur.is_empty() {
        out.push(cur.join("\n"));
    }
    out.join("\n\n")
}

impl App {
    fn editor_mut(&mut self, e: Editor) -> &mut text_editor::Content {
        match e {
            Editor::Composer => &mut self.composer,
            Editor::Skill => &mut self.sk_ins,
        }
    }
    fn editor(&self, e: Editor) -> &text_editor::Content {
        match e {
            Editor::Composer => &self.composer,
            Editor::Skill => &self.sk_ins,
        }
    }

    /// A chat as Markdown, without tool chatter or hidden reasoning.
    fn chat_markdown(&self, id: &str) -> String {
        let title = self.convs.iter().find(|c| c.id == id).map(|c| c.title.clone()).unwrap_or_else(|| "Chat".into());
        let mut out = format!("# {title}\n");
        for m in self.store.messages(id) {
            let (who, text) = match m.role.as_str() {
                "user" => ("You", crate::slash::visible(&m.content).to_string()),
                "assistant" => ("Nightperch", crate::tools::strip_calls(&crate::llm::split_think(&m.content).1)),
                _ => continue,
            };
            if !text.trim().is_empty() {
                out.push_str(&format!("\n## {who}\n\n{}\n", text.trim()));
            }
        }
        out
    }

    pub fn on_act(&mut self, a: Act) -> Task<Msg> {
        match a {
            Act::Open(t) => {
                self.pop = None;
                self.inspector = false;
                self.dl_panel =
                    self.dl_panel && matches!(t, Target::Download(_) | Target::EngDownload(_) | Target::EngPaused(_));
                self.menu = Some((t, cursor()));
            }
            Act::Close => self.menu = None,
            Act::Pick(m) => {
                self.menu = None;
                return self.update(*m);
            }
            Act::Ask(d) => {
                let focus = d.input.is_some();
                self.dialog = Some(*d);
                if focus {
                    return Task::batch([
                        iced::widget::operation::focus(DIALOG_INPUT),
                        iced::widget::operation::select_all(DIALOG_INPUT),
                    ]);
                }
            }
            Act::Input(s) => {
                if let Some(d) = &mut self.dialog {
                    d.input = Some(s);
                }
            }
            Act::Cancel => {
                if self.menu.take().is_none() {
                    self.dialog = None;
                }
            }
            Act::Ok => {
                let Some(d) = self.dialog.take() else { return Task::none() };
                let typed = d.input.unwrap_or_default().trim().to_string();
                match d.then {
                    Then::Send(m) => return self.update(*m),
                    Then::RenameChat(id) => {
                        if !typed.is_empty() {
                            self.store.rename_conversation(&id, &typed);
                            self.refresh();
                        }
                    }
                    Then::RenameProject(id) => {
                        if !typed.is_empty() {
                            self.store.rename_workspace(&id, &typed);
                            self.refresh();
                        }
                    }
                }
            }
            Act::Pin(id, on) => {
                self.store.pin_conversation(&id, on);
                self.refresh();
            }
            Act::MoveChat(id, ws) => {
                if self.cur.as_deref() == Some(&id) {
                    if self.working() {
                        self.toast("Stop the reply before moving this chat.", true);
                        return Task::none();
                    }
                    self.session_allow.clear();
                }
                self.store.move_conversation(&id, ws.as_deref());
                self.refresh();
            }
            Act::CopyChat(id) => return self.update(Msg::CopyText(self.chat_markdown(&id))),
            Act::Export(id) => {
                let md = self.chat_markdown(&id);
                let name: String = self
                    .convs
                    .iter()
                    .find(|c| c.id == id)
                    .map(|c| c.title.chars().filter(|c| c.is_alphanumeric() || " -_".contains(*c)).take(60).collect())
                    .unwrap_or_default();
                let name = if name.trim().is_empty() { "chat".into() } else { name.trim().to_string() };
                return Task::perform(
                    async move {
                        let Some(f) = rfd::AsyncFileDialog::new()
                            .set_title("Export chat")
                            .set_file_name(format!("{name}.md"))
                            .add_filter("Markdown", &["md"])
                            .save_file()
                            .await
                        else {
                            return Ok(String::new());
                        };
                        f.write(md.as_bytes()).await.map(|_| f.path().display().to_string()).map_err(|e| e.to_string())
                    },
                    |r| Msg::Ui(Act::Exported(r)),
                );
            }
            Act::Exported(r) => match r {
                Ok(p) => {
                    if !p.is_empty() {
                        self.toast("Chat exported.", false);
                    }
                }
                Err(e) => self.toast(format!("Couldn't export: {e}"), true),
            },
            Act::ShowFolder(p) => {
                if p.is_dir() {
                    let _ = crate::contain::open_outside(std::process::Command::new("explorer").arg(p));
                } else {
                    self.toast("That folder is no longer there.", true);
                }
            }
            Act::OpenFile(p) => {
                if p.is_file() {
                    let _ = crate::contain::open_outside(std::process::Command::new("explorer").arg(p.display().to_string().replace('/', "\\")));
                } else {
                    self.toast("That file is no longer there.", true);
                }
            }
            Act::Reveal(p) => {
                use std::os::windows::process::CommandExt;
                if p.exists() {
                    let _ = crate::contain::open_outside(
                        std::process::Command::new("explorer")
                            .raw_arg(format!("/select,\"{}\"", p.display().to_string().replace('/', "\\"))),
                    );
                } else {
                    self.toast("That file is no longer there.", true);
                }
            }
            Act::OpenUrl(u) => return self.update(Msg::Link(u)),
            Act::Copy(e) => {
                if let Some(s) = self.editor(e).selection() {
                    return iced::clipboard::write(s);
                }
                return iced::clipboard::write(self.editor(e).text().trim_end().to_string());
            }
            Act::Cut(e) => {
                let Some(s) = self.editor(e).selection() else { return Task::none() };
                self.editor_mut(e).perform(text_editor::Action::Edit(text_editor::Edit::Delete));
                return iced::clipboard::write(s);
            }
            Act::SelectAll(e) => {
                self.editor_mut(e).perform(text_editor::Action::SelectAll);
            }
            Act::Paste(e) => return iced::clipboard::read().map(move |s| Msg::Ui(Act::Pasted(e, s))),
            Act::Pasted(e, s) => {
                if let Some(s) = s {
                    self.editor_mut(e).perform(text_editor::Action::Edit(text_editor::Edit::Paste(Arc::new(s))));
                }
            }
            Act::FieldPaste(f) => return iced::clipboard::read().map(move |s| Msg::Ui(Act::FieldPasted(f.clone(), s))),
            Act::FieldPasted(f, s) => {
                if let Some(s) = s {
                    let line: String = s.trim().chars().filter(|c| *c != '\r' && *c != '\n').collect();
                    return self.update((f.set)(format!("{}{line}", f.value)));
                }
            }
        }
        Task::none()
    }

    fn entries(&self, t: &Target) -> Vec<Entry> {
        let copy = |label: &str, s: String| item("copy", label, Msg::CopyText(s));
        let mut v: Vec<Entry> = vec![];
        let busy = self.live.is_some() || self.busy_tool.is_some();
        match t {
            Target::App => {
                v.push(item("pencil", "New chat", Msg::NewBlank));
                v.push(item("folder", "New workspace…", Msg::Side(crate::side::Act::New)));
                v.push(Entry::Rule);
                for s in [Screen::Models, Screen::Settings] {
                    v.push(item(s.icon(), s.label(), Msg::Go(s)));
                }
                v.push(item(
                    "panel",
                    if self.sidebar_open { "Hide sidebar" } else { "Show sidebar" },
                    Msg::ToggleSidebar,
                ));
            }
            Target::Chat(id) => {
                let Some(c) = self.convs.iter().find(|c| &c.id == id) else { return v };
                v.push(item("right", "Open", Msg::OpenConv(id.clone())));
                v.push(item(
                    "pin",
                    if c.pinned { "Unpin" } else { "Pin to top" },
                    act(Act::Pin(id.clone(), !c.pinned)),
                ));
                v.push(item(
                    "pencil",
                    "Rename…",
                    act(Act::Ask(Box::new(Dialog {
                        title: "Rename chat".into(),
                        body: String::new(),
                        ok: "Rename".into(),
                        danger: false,
                        input: Some(c.title.clone()),
                        then: Then::RenameChat(id.clone()),
                    }))),
                ));
                v.push(Entry::Rule);
                v.push(item("copy", "Copy conversation", act(Act::CopyChat(id.clone()))));
                v.push(item("download", "Export as Markdown…", act(Act::Export(id.clone()))));
                let moves: Vec<_> =
                    self.workspaces.iter().filter(|w| c.ws_id.as_deref() != Some(&w.id)).take(5).collect();
                if !moves.is_empty() {
                    v.push(Entry::Rule);
                    for w in moves {
                        v.push(item(
                            "folder",
                            format!("Move to {}", short(&w.name, 18)),
                            act(Act::MoveChat(id.clone(), Some(w.id.clone()))),
                        ));
                    }
                }
                v.push(Entry::Rule);
                v.push(danger(
                    "trash",
                    "Delete chat…",
                    ask(
                        "Delete this chat?",
                        format!("“{}” and its messages will be deleted for good.", short(&c.title, 60)),
                        "Delete",
                        Msg::DeleteConv(id.clone()),
                    ),
                ));
            }
            Target::Project(id) => {
                let Some(w) = self.workspaces.iter().find(|w| &w.id == id) else { return v };
                v.push(item("pencil", "New thread here", Msg::Side(crate::side::Act::NewThread(id.clone()))));
                v.push(item("upload", "Documents", Msg::Side(crate::side::Act::Upload(id.clone()))));
                v.push(item("gear", "Workspace settings", Msg::Side(crate::side::Act::Settings(id.clone()))));
                v.push(Entry::Rule);
                v.push(item(
                    "pencil",
                    "Rename…",
                    act(Act::Ask(Box::new(Dialog {
                        title: "Rename workspace".into(),
                        body: String::new(),
                        ok: "Rename".into(),
                        danger: false,
                        input: Some(w.name.clone()),
                        then: Then::RenameProject(id.clone()),
                    }))),
                ));
                if w.has_folder() {
                    v.push(item("folder", "Open folder in Explorer", act(Act::ShowFolder(PathBuf::from(&w.root)))));
                    v.push(copy("Copy folder path", w.root.clone()));
                }
                if !w.built_in() {
                    v.push(Entry::Rule);
                    v.push(danger("trash", "Delete workspace…", ask("Delete this workspace?", format!("“{}” and its documents are removed. Its threads move to My Workspace. A linked folder is not touched.", short(&w.name, 40)), "Delete", Msg::RemoveWorkspace(id.clone()))));
                }
            }
            Target::Message(id) => {
                let Some(m) = self.messages.iter().find(|m| m.id == *id) else { return v };
                match m.role.as_str() {
                    "user" => {
                        v.push(copy("Copy message", crate::slash::visible(&m.content).to_string()));
                        if !busy {
                            v.push(item("undo", "Rewind to here", Msg::Rewind(*id)));
                        }
                    }
                    "tool" => {
                        v.push(copy("Copy result", m.content.clone()));
                        v.push(item(
                            "down",
                            if self.expanded.contains(id) { "Collapse" } else { "Expand" },
                            Msg::ToggleThink(*id),
                        ));
                    }
                    _ => {
                        let plain = self.rendered.get(id).map(|r| r.plain.clone()).unwrap_or_default();
                        let code = code_of(&plain);
                        v.push(copy("Copy reply", plain));
                        if !code.is_empty() {
                            v.push(copy("Copy code only", code));
                        }
                        if !busy {
                            v.push(item("refresh", "Regenerate", Msg::Regen(*id)));
                        }
                    }
                }
                if let Some(c) = &self.cur {
                    v.push(Entry::Rule);
                    v.push(item("copy", "Copy conversation", act(Act::CopyChat(c.clone()))));
                    v.push(item("download", "Export as Markdown…", act(Act::Export(c.clone()))));
                }
            }
            Target::Editor(e) => {
                let has_sel = self.editor(*e).selection().is_some();
                let empty = self.editor(*e).text().trim().is_empty();
                if has_sel {
                    v.push(item("x", "Cut", act(Act::Cut(*e))));
                }
                if !empty {
                    v.push(item("copy", if has_sel { "Copy" } else { "Copy all" }, act(Act::Copy(*e))));
                }
                v.push(item("file", "Paste", act(Act::Paste(*e))));
                if !empty {
                    v.push(item("check", "Select all", act(Act::SelectAll(*e))));
                }
                if *e == Editor::Composer {
                    v.push(Entry::Rule);
                    v.push(item("plus", "Attach files or images…", Msg::AttachPick(false)));
                    v.push(item("folder", "Attach folder…", Msg::AttachPick(true)));
                }
            }
            Target::Field(f) => {
                v.push(item("file", "Paste", act(Act::FieldPaste(f.clone()))));
                if !f.value.is_empty() {
                    if !f.secret {
                        v.push(copy("Copy", f.value.clone()));
                    }
                    v.push(item("x", "Clear", (f.set)(String::new())));
                }
            }
            Target::Model(p) => {
                let s = p.to_string_lossy().to_string();
                let active =
                    self.settings.active_model.as_deref() == Some(s.as_str()) && self.settings.active_remote.is_none();
                if active && matches!(self.server, Server::On { .. }) {
                    v.push(item("stop", "Unload", Msg::Unload));
                } else {
                    v.push(item("play", "Use this model", Msg::SelectModel(p.clone())));
                }
                v.push(item("sliders", "Model settings", Msg::CfgFor(Some(s.clone()))));
                v.push(Entry::Rule);
                v.push(item("folder", "Show in Explorer", act(Act::Reveal(p.clone()))));
                v.push(copy("Copy file path", s));
                v.push(Entry::Rule);
                let name = p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                v.push(danger(
                    "trash",
                    "Delete from disk…",
                    ask(
                        "Delete this model?",
                        format!("{} will be deleted from your PC.", short(&name, 60)),
                        "Delete",
                        Msg::DeleteModel(p.clone()),
                    ),
                ));
            }
            Target::EngModel(id) => {
                let name = self.eng_name(id);
                if self.eng_loaded.as_deref() == Some(id.as_str()) && matches!(self.server, Server::On { .. }) {
                    v.push(item("stop", "Unload", Msg::Unload));
                } else {
                    v.push(item("play", "Use this model", Msg::SelectEng(id.clone())));
                }
                v.push(item("sliders", "Model settings", Msg::CfgFor(Some(crate::app::eng_key(id)))));
                v.push(copy("Copy name", name.clone()));
                v.push(Entry::Rule);
                v.push(danger(
                    "trash",
                    "Delete from disk…",
                    ask(
                        "Delete this model?",
                        format!("{name} will be deleted from your PC."),
                        "Delete",
                        Msg::DeleteEngModel(id.clone()),
                    ),
                ));
            }
            Target::CatalogModel(id) => {
                let Some(r) = self.eng_recs.iter().find(|r| &r.id == id) else { return v };
                if self.eng_have.contains(id) {
                    v.push(item("play", "Use this model", Msg::EngUse(id.clone())));
                } else if r.fit != crate::engine::Fit::No {
                    v.push(item("download", "Download", Msg::EngDownload(id.clone())));
                }
                v.push(copy("Copy name", format!("{} {}", r.name, r.variant)));
                v.push(item(
                    "globe",
                    "Open on Hugging Face",
                    act(Act::OpenUrl(format!("https://huggingface.co/{}", r.repo))),
                ));
            }
            Target::HfModel(id) => {
                v.push(item("right", "View versions", Msg::HfOpen(id.clone())));
                v.push(copy("Copy name", id.clone()));
                v.push(item(
                    "globe",
                    "Open on Hugging Face",
                    act(Act::OpenUrl(format!("https://huggingface.co/{id}"))),
                ));
            }
            Target::Download(key) => {
                let Some(d) = self.downloads.iter().find(|d| &d.key == key) else { return v };
                if !d.finished && d.err.is_none() {
                    if d.paused {
                        v.push(item("play", "Resume", Msg::DlResume(key.clone())));
                    } else {
                        v.push(item("pause", "Pause", Msg::DlPause(key.clone())));
                    }
                    v.push(danger("x", "Cancel download", Msg::DlCancel(key.clone())));
                }
                v.push(copy("Copy model name", d.repo.clone()));
                v.push(item("check", "Clear finished", Msg::ClearDlHistory));
            }
            Target::EngDownload(id) => {
                let Some(d) = self.eng_dls.iter().find(|d| &d.id == id) else { return v };
                if !d.finished && d.failed.is_none() {
                    if !d.tuning {
                        v.push(item("pause", "Pause", Msg::EngDlPause(id.clone())));
                    }
                    v.push(danger("x", "Cancel download", Msg::EngDlCancel(id.clone())));
                }
                v.push(copy(
                    "Copy model name",
                    self.eng_recs
                        .iter()
                        .find(|r| r.id == d.model)
                        .map(|r| format!("{} {}", r.name, r.variant))
                        .unwrap_or_else(|| d.model.clone()),
                ));
                v.push(item("check", "Clear finished", Msg::ClearDlHistory));
            }
            Target::EngPaused(model) => {
                v.push(item("play", "Resume", Msg::EngDlResume(model.clone())));
                v.push(danger("x", "Discard download", Msg::EngDlDiscard(model.clone())));
            }
            Target::Skill(id) => {
                let Some(k) = self.store.skills().into_iter().find(|k| &k.id == id) else { return v };
                v.push(item("pencil", "Edit", Msg::SkEdit(id.clone())));
                v.push(item(
                    if k.enabled { "stop" } else { "play" },
                    if k.enabled { "Turn off" } else { "Turn on" },
                    Msg::SkToggle(id.clone(), !k.enabled),
                ));
                v.push(copy("Copy instructions", k.instructions.clone()));
                v.push(Entry::Rule);
                v.push(danger(
                    "trash",
                    "Delete skill…",
                    ask(
                        "Delete this skill?",
                        format!("“{}” will be deleted.", k.name),
                        "Delete",
                        Msg::SkDelete(id.clone()),
                    ),
                ));
            }
            Target::Fact(id) => {
                let Some(f) = self.store.all_facts().into_iter().find(|f| f.id == *id) else { return v };
                v.push(copy("Copy", f.text.clone()));
                v.push(danger("trash", "Forget this", Msg::DelFact(*id)));
            }
            Target::Found(id) => {
                let Some(m) = self.store.message_by_id(*id) else { return v };
                v.push(item("right", "Open chat", Msg::OpenConv(m.conv_id.clone())));
                v.push(copy("Copy text", crate::slash::visible(&m.content).to_string()));
            }
            Target::Mcp(id) => {
                let Some(s) = self.store.mcp_servers().into_iter().find(|s| &s.id == id) else { return v };
                if !self.mcp_busy.contains(id) {
                    v.push(item(
                        "plug",
                        if crate::mcp::connected(id) { "Disconnect" } else { "Connect" },
                        Msg::McpToggle(id.clone()),
                    ));
                }
                v.push(copy(
                    if s.transport == "http" { "Copy address" } else { "Copy command" },
                    if s.transport == "http" { s.url.clone() } else { format!("{} {}", s.command, s.args) },
                ));
                v.push(Entry::Rule);
                v.push(danger(
                    "trash",
                    "Remove server…",
                    ask(
                        "Remove this tool server?",
                        format!("“{}” will be removed.", s.name),
                        "Remove",
                        Msg::McpDelete(id.clone()),
                    ),
                ));
            }
            Target::Endpoint(id) => {
                let Some(e) = self.settings.endpoints.iter().find(|e| &e.id == id) else { return v };
                if !self.ep_busy.contains(id) {
                    v.push(item("refresh", "Fetch models", Msg::EpRefresh(id.clone())));
                }
                v.push(copy("Copy address", e.base.clone()));
                v.push(Entry::Rule);
                v.push(danger(
                    "trash",
                    "Remove provider…",
                    ask(
                        "Remove this provider?",
                        format!("“{}” and its saved key will be removed.", e.name),
                        "Remove",
                        Msg::EpDelete(id.clone()),
                    ),
                ));
            }
            Target::Attachment(path, index) => {
                let p = PathBuf::from(path);
                if p.exists() {
                    v.push(item("folder", "Show in Explorer", act(Act::Reveal(p))));
                    v.push(copy("Copy path", path.clone()));
                }
                if let Some(i) = index {
                    v.push(danger("x", "Remove attachment", Msg::Unattach(*i)));
                }
            }
        }
        v
    }

    pub fn menu_layer(&self) -> Option<El<'_>> {
        let (target, at) = self.menu.as_ref()?;
        let (target, at) = (target.clone(), *at);
        Some(
            responsive(move |size| {
                let entries = self.entries(&target);
                if entries.is_empty() {
                    return space().into();
                }
                let height: f32 =
                    12.0 + entries.iter().map(|e| if matches!(e, Entry::Rule) { RULE } else { ROW }).sum::<f32>();
                let x = at.x.min(size.width - WIDTH - 8.0).max(8.0);
                let y = if at.y + height > size.height - 8.0 { at.y - height } else { at.y }
                    .min(size.height - height - 8.0)
                    .max(8.0);
                let mut c = column![];
                for (i, e) in entries.into_iter().enumerate() {
                    c = c.push(match e {
                        Entry::Rule => {
                            container(container(space()).width(Length::Fill).height(1).style(|_| container::Style {
                                background: Some(alpha(iced::Color::WHITE, 0.07).into()),
                                ..Default::default()
                            }))
                            .padding(pad(4.0, 8.0))
                            .into()
                        }
                        Entry::Item(it) => {
                            let (fg, ic) = if it.danger { (RED, RED) } else { (TEXT, MUTED) };
                            let line = row![icon(it.icon, 14.0, ic), txt(it.label, 13.0, fg)]
                                .spacing(11)
                                .align_y(Alignment::Center)
                                .height(18);
                            let msg = it.msg.map(|m| Msg::Ui(Act::Pick(Box::new(m))));
                            self.tap(
                                &format!("ctx{i}"),
                                line,
                                msg,
                                Look {
                                    pad: pad(7.0, 10.0),
                                    radius: 9.0,
                                    hover: if it.danger { alpha(RED, 0.16) } else { alpha(SURFACE3, 0.95) },
                                    ..Look::ghost()
                                }
                                .w(Length::Fill),
                            )
                        }
                    });
                }
                let panel = mouse_area(
                    container(c).width(Length::Fixed(WIDTH)).padding(6).style(theme::floating(hex(0x222226), 14.0)),
                )
                .on_press(Msg::Ui(Act::Open(target.clone())))
                .on_right_press(Msg::Ui(Act::Close));
                let placed = container(panel).width(Length::Fill).height(Length::Fill).padding(Padding {
                    left: x,
                    top: y,
                    right: 0.0,
                    bottom: 0.0,
                });
                let scrim = mouse_area(container(space()).width(Length::Fill).height(Length::Fill))
                    .on_press(Msg::Ui(Act::Close))
                    .on_right_press(Msg::Ui(Act::Close));
                stack![scrim, placed].into()
            })
            .into(),
        )
    }

    pub fn dialog_layer(&self) -> Option<El<'_>> {
        let d = self.dialog.as_ref()?;
        let mut body = column![bold(d.title.clone(), 16.0, TEXT)].spacing(14);
        if !d.body.is_empty() {
            body = body.push(txt(d.body.clone(), 13.0, MUTED));
        }
        if let Some(v) = &d.input {
            body = body.push(
                text_input("Name", v)
                    .id(DIALOG_INPUT)
                    .on_input(|s| Msg::Ui(Act::Input(s)))
                    .on_submit(Msg::Ui(Act::Ok))
                    .padding(pad(10.0, 13.0))
                    .size(14)
                    .font(crate::ui::sans())
                    .style(theme::input_style),
            );
        }
        let ok_look = if d.danger {
            Look { base: alpha(RED, 0.2), hover: alpha(RED, 0.34), ..Look::danger() }
        } else {
            Look::primary()
        };
        let buttons = row![
            space().width(Length::Fill),
            self.btn("dlg-no", None, "Cancel", Some(Msg::Ui(Act::Cancel)), Look::tonal().p(pad(8.0, 16.0)), TEXT),
            self.btn(
                "dlg-ok",
                None,
                &d.ok,
                Some(Msg::Ui(Act::Ok)),
                ok_look.p(pad(8.0, 18.0)),
                if d.danger { RED } else { ON_PRIMARY }
            )
        ]
        .spacing(8);
        let card = mouse_area(
            container(body.push(buttons))
                .width(Length::Fixed(400.0))
                .padding(20)
                .style(theme::floating(hex(0x222226), 20.0)),
        )
        .on_press(Msg::Ui(Act::Input(d.input.clone().unwrap_or_default())));
        let shade = mouse_area(container(space()).width(Length::Fill).height(Length::Fill).style(|_| {
            container::Style { background: Some(alpha(iced::Color::BLACK, 0.5).into()), ..Default::default() }
        }))
        .on_press(Msg::Ui(Act::Cancel));
        Some(stack![shade, container(card).center_x(Length::Fill).center_y(Length::Fill)].into())
    }
}
