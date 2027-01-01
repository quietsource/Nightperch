//! The sidebar (workspaces and their threads) and each workspace's own settings page.
use crate::app::*;
use crate::icons::icon;
use crate::menu::{ctx, Dialog, Target, Then};
use crate::store::{Conversation, Workspace, ASSISTANT_WS, HOME_WS};
use crate::theme::{self, *};
use crate::ui::*;
use crate::ui2::{card, cell};
use iced::widget::{column, container, mouse_area, row, scrollable, space, text_input, Column};
use iced::{mouse, Alignment, Background, Border, Color, Length, Padding, Task};
use std::path::PathBuf;

pub const WIDTH: f32 = 262.0;
/// Behind everything: the window the two panels float on.
pub const BACK: Color = hex(0x0B0B0D);
const ROW: Color = hex(0x2A2A2E);
const ROW_DIM: Color = hex(0x222226);

/// Threads listed under a workspace before the rest fold away.
const THREADS: usize = 12;

#[derive(Clone, Debug)]
pub enum Act {
    Search(String),
    New,
    Open(String),
    NewThread(String),
    More(String),
    DragStart(String),
    DragOver(String),
    DragEnd,
    Settings(String),
    Upload(String),
    Tab(u8),
    Name(String),
    Prompt(String),
    QueryOnly(bool),
    Temp(Option<f32>),
    TopK(usize),
    Threshold(u8),
    Model(Option<String>),
    PickFolder,
    Folder(Option<PathBuf>),
    Unlink,
}

fn flat(base: Color, hover: Color, radius: f32, p: Padding, width: Length) -> Look {
    Look { base, hover, line: Color::TRANSPARENT, line_hover: Color::TRANSPARENT, radius, pad: p, width }
}
fn filled<'a>(c: impl Into<El<'a>>, bg: Color, radius: f32) -> iced::widget::Container<'a, Msg> {
    let f = theme::cur_fade();
    container(c).style(move |_| container::Style {
        background: Some(Background::Color(fa(f, bg))),
        border: Border { radius: radius.into(), ..Default::default() },
        ..Default::default()
    })
}

/// The workspace settings pages: (icon, name, what it is for).
const WS_PAGES: [(&str, &str, &str); 5] = [
    ("gear", "General", "Its name and folder."),
    ("chat", "Chat", "How models answer here."),
    ("file", "Documents", "Files that answers can draw on."),
    ("bolt", "Tools", "What a model may do here."),
    ("route", "Git", "Changes and history of the linked folder."),
];

impl App {
    pub fn side_act(&mut self, a: Act) -> Task<Msg> {
        match a {
            Act::Search(s) => {
                // titles are matched as they are drawn; this adds the threads whose messages mention it
                let all: Vec<String> = self.convs.iter().map(|c| c.id.clone()).collect();
                self.ws_hits = if s.trim().len() < 3 {
                    Default::default()
                } else {
                    self.store
                        .fts_search(&s, &all, i64::MAX, 60)
                        .into_iter()
                        .filter_map(|(id, _)| self.store.message_by_id(id))
                        .map(|m| m.conv_id)
                        .collect()
                };
                self.ws_search = s;
            }
            Act::New => return self.new_ws_act(crate::newws::Act::Open),
            Act::Open(id) => return self.open_workspace(&id),
            Act::NewThread(id) => {
                if self.working() {
                    self.toast("Wait for the reply to finish first.", true);
                    return Task::none();
                }
                let c = self.store.new_conversation(Some(&id));
                self.ws = id;
                self.refresh();
                return self.update(Msg::OpenConv(c.id));
            }
            Act::More(id) => {
                if !self.ws_more.remove(&id) {
                    self.ws_more.insert(id);
                }
            }
            Act::DragStart(id) => self.ws_drag = Some(id),
            Act::DragOver(over) => {
                let Some(held) = self.ws_drag.clone() else { return Task::none() };
                let (Some(from), Some(to)) = (
                    self.workspaces.iter().position(|w| w.id == held),
                    self.workspaces.iter().position(|w| w.id == over),
                ) else {
                    return Task::none();
                };
                if from != to {
                    let w = self.workspaces.remove(from);
                    self.workspaces.insert(to, w);
                }
            }
            Act::DragEnd => {
                if self.ws_drag.take().is_some() {
                    self.store.order_workspaces(&self.workspaces.iter().map(|w| w.id.clone()).collect::<Vec<_>>());
                }
            }
            Act::Settings(id) => {
                let open = self.open_workspace(&id);
                self.ws_tab = 0;
                self.go(Screen::Workspace);
                return open;
            }
            Act::Upload(id) => {
                let open = self.open_workspace(&id);
                self.ws_tab = 2;
                self.go(Screen::Workspace);
                return open;
            }
            Act::Tab(t) => self.ws_tab = t,
            Act::Name(s) => {
                let id = self.ws.clone();
                if !s.trim().is_empty() {
                    self.store.rename_workspace(&id, &s);
                }
                if let Some(w) = self.workspaces.iter_mut().find(|w| w.id == id) {
                    w.name = s;
                }
            }
            Act::Prompt(s) => self.edit_ws(|w| w.prompt = s),
            Act::QueryOnly(on) => self.edit_ws(|w| w.query_only = on),
            Act::Temp(t) => self.edit_ws(|w| w.temperature = t),
            Act::TopK(k) => self.edit_ws(|w| w.top_k = k),
            Act::Threshold(t) => self.edit_ws(|w| w.threshold = t),
            Act::Model(m) => {
                self.edit_ws(|w| w.model = m.clone());
                if let Some(m) = m {
                    return self.use_workspace_model(&m);
                }
            }
            Act::PickFolder => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("Choose the folder this workspace works in")
                            .pick_folder()
                            .await
                            .map(|f| f.path().to_path_buf())
                    },
                    |p| Msg::Side(Act::Folder(p)),
                )
            }
            Act::Folder(Some(p)) => {
                let id = self.ws.clone();
                self.store.set_workspace_folder(&id, &p.to_string_lossy());
                // a folder is linked to be worked in
                self.store.save_workspace_perms(&id, &crate::store::Perms::workspace_default());
                self.session_allow.clear();
                self.refresh();
                self.toast("Folder linked. File and shell tools are confined to it.", false);
            }
            Act::Folder(None) => {}
            Act::Unlink => {
                let id = self.ws.clone();
                self.store.set_workspace_folder(&id, "");
                self.store.save_workspace_perms(&id, &crate::store::Perms::free_default());
                self.session_allow.clear();
                self.refresh();
            }
        }
        Task::none()
    }

    fn edit_ws(&mut self, f: impl FnOnce(&mut crate::store::WsSettings)) {
        let id = self.ws.clone();
        if let Some(w) = self.workspaces.iter_mut().find(|w| w.id == id) {
            f(&mut w.settings);
            self.store.save_workspace_settings(&id, &w.settings);
        }
    }

    /// Show a workspace: its latest thread, or an empty one ready to type into.
    pub fn open_workspace(&mut self, id: &str) -> Task<Msg> {
        let Some(w) = self.workspaces.iter().find(|w| w.id == id) else { return Task::none() };
        let model = w.settings.model.clone();
        let here = self.cur_conv().is_some_and(|c| c.ws_id.as_deref() == Some(id));
        if !here && self.working() {
            self.toast("Wait for the reply to finish first.", true);
            return Task::none();
        }
        self.ws = id.to_string();
        let mut tasks = vec![];
        if !here {
            let latest = self.convs.iter().find(|c| c.ws_id.as_deref() == Some(id)).map(|c| c.id.clone());
            match latest {
                Some(c) => tasks.push(self.update(Msg::OpenConv(c))),
                None => tasks.push(self.update(Msg::NewChat(Some(id.to_string())))),
            }
            if let Some(m) = model {
                tasks.push(self.use_workspace_model(&m));
            }
        } else {
            self.go(Screen::Chat);
        }
        Task::batch(tasks)
    }

    pub(crate) fn use_workspace_model(&mut self, key: &str) -> Task<Msg> {
        match key.split_once('|') {
            Some((ep, model)) if ep == crate::engine::ENGINE_ID => {
                if self.selected_eng() != Some(model) {
                    return self.update(Msg::SelectEng(model.to_string()));
                }
            }
            Some((ep, model)) => {
                if self.settings.active_remote.as_ref() != Some(&(ep.to_string(), model.to_string()))
                    && self.settings.endpoints.iter().any(|e| e.id == ep)
                {
                    return self.update(Msg::UseRemote(ep.to_string(), model.to_string()));
                }
            }
            None => {
                if !self.is_selected(key) && std::path::Path::new(key).is_file() {
                    return self.update(Msg::SelectModel(PathBuf::from(key)));
                }
            }
        }
        Task::none()
    }

    /// The models a workspace can be pinned to: (key, label).
    pub(crate) fn model_choices(&self) -> Vec<(String, String)> {
        let mut v: Vec<(String, String)> =
            self.installed.iter().map(|(n, p, _)| (p.to_string_lossy().to_string(), crate::hf::pretty(n).0)).collect();
        v.extend(
            self.eng_models
                .iter()
                .filter(|m| m.problem.is_none())
                .map(|m| (format!("{}|{}", crate::engine::ENGINE_ID, m.id), m.name.clone())),
        );
        for e in &self.settings.endpoints {
            v.extend(e.models.iter().map(|m| (format!("{}|{m}", e.id), format!("{m} · {}", e.name))));
        }
        v
    }

    // ------------------------------------------------------------------ sidebar
    fn sidebar_frame<'a>(&self, head: El<'a>, body: El<'a>) -> El<'a> {
        let f = theme::cur_fade();
        let card =
            container(body).padding(10).width(Length::Fill).height(Length::Fill).style(move |_| container::Style {
                background: Some(Background::Color(fa(f, BG))),
                border: Border { radius: 16.0.into(), ..Default::default() },
                ..Default::default()
            });
        container(column![head, card].spacing(4))
            .padding(Padding { left: 10.0, right: 0.0, top: 4.0, bottom: 10.0 })
            .width(Length::Fixed(WIDTH))
            .height(Length::Fill)
            .into()
    }

    /// The pages of the current screen, as the sidebar lists them: (group, [(icon, name, shown, go)]).
    fn page_list(&self) -> Vec<(String, Vec<(&'static str, &'static str, bool, Msg)>)> {
        let one = |group: &str, pages| vec![(group.to_string(), pages)];
        match self.screen {
            Screen::Workspace => {
                let name = self.cur_ws().map(|w| short(&w.name, 26)).unwrap_or_default();
                let pages = WS_PAGES
                    .iter()
                    .enumerate()
                    .map(|(i, p)| (p.0, p.1, self.ws_tab == i as u8, Msg::Side(Act::Tab(i as u8))));
                vec![(name, pages.collect())]
            }
            Screen::Studio => {
                use crate::og::app::{Msg as Og, Screen as Page};
                let now = self.studio.screen;
                let tab = self.studio.settings_tab;
                let library = self.studio.models_library_tab;
                let page = |ic, name, to: Page| (ic, name, now == to, Msg::Og(Og::Page(to, 0)));
                let models = |ic, name, t: u8| (ic, name, now == Page::Models && library == (t == 0), Msg::Og(Og::Page(Page::Models, t)));
                let setting = |ic, name, t: u8| (ic, name, now == Page::Settings && tab == t, Msg::Og(Og::Page(Page::Settings, t)));
                vec![
                    (
                        "Studio".to_string(),
                        vec![
                            page("image", "Images", Page::Images),
                            page("music", "Audio", Page::Audio),
                            page("video", "Video", Page::Video),
                            page("box", "3D", Page::Model3d),
                        ],
                    ),
                    ("Studio models".to_string(), vec![models("cpu", "Library", 0), models("search", "Discover", 1)]),
                    (
                        "Studio settings".to_string(),
                        vec![
                            setting("folder", "Engines & storage", 0),
                            setting("monitor", "Graphics memory", 1),
                            setting("download", "Hugging Face", 2),
                            setting("plug", "API & MCP", 3),
                        ],
                    ),
                ]
            }
            Screen::Models => {
                let mut pages = vec![
                    ("cpu", "Library", !self.cmp.open && !self.eng_tab && self.installed_tab, Msg::ModelsTab(true)),
                    ("search", "Discover", !self.cmp.open && !self.eng_tab && !self.installed_tab, Msg::ModelsTab(false)),
                ];
                if self.eng_installed {
                    pages.push(("bolt", "For this PC", !self.cmp.open && self.eng_tab, Msg::EngTab(true)));
                }
                let compare = Msg::Compare(crate::ui_compare::CompareMsg::Open);
                pages.push(("layers", "Compare", self.cmp.open, compare));
                one("Models", pages)
            }
            Screen::Connect => one(
                "Skills & Connect",
                vec![
                    ("sparkles", "Skills", self.conn_tab == 0, Msg::ConnTab(0)),
                    ("plug", "Tool servers", self.conn_tab == 1, Msg::ConnTab(1)),
                    ("globe", "API providers", self.conn_tab == 2, Msg::ConnTab(2)),
                ],
            ),
            Screen::Memory => one(
                "Memory",
                vec![
                    ("layers", "What it knows", !self.mem_search, Msg::MemPage(false)),
                    ("search", "Search chats", self.mem_search, Msg::MemPage(true)),
                ],
            ),
            _ => crate::ui2::PAGES
                .iter()
                .map(|(group, pages)| {
                    let pages = pages.iter().map(|&(id, ic, name, _)| (ic, name, self.set_tab == id, Msg::SetTab(id)));
                    (group.to_string(), pages.collect())
                })
                .collect(),
        }
    }

    /// On a screen with pages the sidebar lists them, with the way back on top.
    fn page_nav<'a>(&'a self) -> El<'a> {
        let back = row![icon("left", 15.0, TEXT), bold("Back", 14.0, TEXT)].spacing(9).align_y(Alignment::Center);
        let back = self.tap(
            "set-back",
            back,
            Some(Msg::Go(self.set_back)),
            flat(ROW_DIM, ROW, 8.0, pad(9.0, 11.0), Length::Fill),
        );
        let mut list: Column<'a, Msg> = column![].spacing(2);
        for (group, pages) in self.page_list() {
            list = list.push(container(txt(group.to_uppercase(), 10.5, FAINT)).padding(Padding {
                top: 14.0,
                bottom: 4.0,
                left: 11.0,
                right: 0.0,
            }));
            for (ic, name, on, go) in pages {
                let line = row![
                    icon(ic, 16.0, if on { TEXT } else { hex(0xBDBDC3) }),
                    txt(name, 13.5, if on { TEXT } else { hex(0xD4D4D8) })
                ]
                .spacing(11)
                .align_y(Alignment::Center);
                list = list.push(self.tap(
                    &format!("page-{group}-{name}"),
                    line,
                    Some(go),
                    flat(if on { hex(0x34343A) } else { alpha(ROW, 0.0) }, ROW, 8.0, pad(8.0, 11.0), Length::Fill),
                ));
            }
        }
        let mut page = column![back, scrollable(list).style(theme::scroll_style).height(Length::Fill)].spacing(2);
        if self.screen == Screen::Studio {
            for ind in self.studio.indicators() {
                page = page.push(ind.map(Msg::Og));
            }
        }
        page.into()
    }

    fn nav<'a>(&self, s: Screen) -> El<'a> {
        let on = self.screen == s;
        let body = row![
            icon(s.icon(), 16.0, if on { TEXT } else { hex(0xD4D4D8) }),
            txt(s.label(), 13.5, if on { TEXT } else { hex(0xD4D4D8) })
        ]
        .spacing(11)
        .align_y(Alignment::Center);
        let msg = if on { Msg::Go(Screen::Chat) } else { Msg::Go(s) };
        self.tap(
            &format!("nav{}", s.index()),
            body,
            Some(msg),
            flat(if on { hex(0x34343A) } else { alpha(ROW, 0.0) }, ROW, 8.0, pad(8.0, 11.0), Length::Fill),
        )
    }

    fn thread_row<'a>(&self, c: &Conversation) -> El<'a> {
        let on = self.cur.as_deref() == Some(&c.id) && matches!(self.screen, Screen::Chat | Screen::Board);
        let mut inside = row![].spacing(6).align_y(Alignment::Center);
        if c.pinned {
            inside = inside.push(icon("pin", 11.0, MUTED));
        }
        inside = inside.push(
            if on { bold(short(&c.title, 24), 13.0, TEXT) } else { txt(short(&c.title, 24), 13.0, hex(0xBDBDC3)) }
                .wrapping(iced::widget::text::Wrapping::None),
        );
        let item = self.tap(
            &format!("sc{}", c.id),
            container(inside).width(Length::Fill).clip(true),
            Some(Msg::OpenConv(c.id.clone())),
            flat(if on { ROW_DIM } else { alpha(ROW_DIM, 0.0) }, ROW_DIM, 6.0, pad(6.0, 9.0), Length::Fill),
        );
        // room on the left for the rail
        row![space().width(24), ctx(Target::Chat(c.id.clone()), item)].spacing(2).align_y(Alignment::Center).into()
    }

    fn workspace_block<'a>(&'a self, w: &'a Workspace, open: bool, query: &str) -> Option<El<'a>> {
        let mine: Vec<&Conversation> = self.convs.iter().filter(|c| c.ws_id.as_deref() == Some(&w.id)).collect();
        let named = w.name.to_lowercase().contains(query);
        let hits: Vec<&Conversation> = mine
            .iter()
            .copied()
            .filter(|c| {
                query.is_empty() || named || c.title.to_lowercase().contains(query) || self.ws_hits.contains(&c.id)
            })
            .collect();
        if !query.is_empty() && !named && hits.is_empty() {
            return None;
        }
        let grip = mouse_area(container(icon("grip", 13.0, hex(0xB4B4BA))).padding(pad(4.0, 2.0)))
            .on_press(Msg::Side(Act::DragStart(w.id.clone())))
            .interaction(if self.ws_drag.is_some() { mouse::Interaction::Grabbing } else { mouse::Interaction::Grab });
        let name = container(
            if open { bold(short(&w.name, 19), 14.0, TEXT) } else { txt(short(&w.name, 22), 14.0, hex(0xE4E4E7)) }
                .wrapping(iced::widget::text::Wrapping::None),
        )
        .width(Length::Fill)
        .clip(true);
        let mut head = row![
            grip,
            self.tap(
                &format!("wsn{}", w.id),
                name,
                Some(Msg::Side(Act::Open(w.id.clone()))),
                flat(Color::TRANSPARENT, Color::TRANSPARENT, 6.0, pad(9.0, 2.0), Length::Fill)
            )
        ]
        .spacing(4)
        .align_y(Alignment::Center);
        if open {
            let small = |key: String, ic: &'static str, msg: Msg| {
                self.tap(
                    &key,
                    icon(ic, 15.0, hex(0xC4C4CA)),
                    Some(msg),
                    flat(Color::TRANSPARENT, hex(0x3A3A3F), 6.0, pad(4.0, 4.0), Length::Shrink),
                )
            };
            head = head
                .push(small(format!("wsu{}", w.id), "upload", Msg::Side(Act::Upload(w.id.clone()))))
                .push(small(format!("wsg{}", w.id), "gear", Msg::Side(Act::Settings(w.id.clone()))));
        }
        let held = self.ws_drag.as_deref() == Some(&w.id);
        let head = filled(
            head,
            if held {
                hex(0x3C3C42)
            } else if open {
                hex(0x2D2D31)
            } else {
                ROW_DIM
            },
            6.0,
        )
        .padding(Padding { left: 6.0, right: 6.0, top: 0.0, bottom: 0.0 })
        .width(Length::Fill);
        let head = mouse_area(head).on_enter(Msg::Side(Act::DragOver(w.id.clone())));
        let mut c: Column<'a, Msg> = column![ctx(Target::Project(w.id.clone()), head)].spacing(3);
        if open || (!query.is_empty() && !hits.is_empty()) {
            let mut list: Vec<&Conversation> = hits;
            list.sort_by_key(|c| !c.pinned);
            let all = self.ws_more.contains(&w.id) || !query.is_empty();
            let shown = if all { list.len() } else { list.len().min(THREADS) };
            let mut threads = column![].spacing(3);
            for t in list.iter().take(shown) {
                threads = threads.push(self.thread_row(t));
            }
            if list.len() > THREADS && query.is_empty() {
                let label = if all { "Show fewer".to_string() } else { format!("{} more", list.len() - shown) };
                threads = threads.push(
                    container(self.tap(
                        &format!("wsm{}", w.id),
                        txt(label, 12.0, MUTED),
                        Some(Msg::Side(Act::More(w.id.clone()))),
                        flat(Color::TRANSPARENT, ROW_DIM, 6.0, pad(4.0, 9.0), Length::Shrink),
                    ))
                    .padding(Padding { left: 26.0, ..Padding::ZERO }),
                );
            }
            if shown > 0 {
                // room under the last row for the line to turn into
                let threads = threads.padding(Padding { bottom: 8.0, ..Padding::ZERO });
                let rail = iced::widget::canvas(Rail).width(Length::Fixed(44.0)).height(Length::Fill);
                c = c.push(iced::widget::stack![threads, rail]);
            }
            if query.is_empty() {
                let plus = filled(icon("plus", 14.0, hex(0x0B0B0D)), Color::WHITE, 6.0).padding(5);
                let line = row![plus, bold("New Thread", 13.0, TEXT)].spacing(9).align_y(Alignment::Center);
                c = c.push(
                    container(self.tap(
                        &format!("wst{}", w.id),
                        line,
                        Some(Msg::Side(Act::NewThread(w.id.clone()))),
                        flat(Color::TRANSPARENT, ROW_DIM, 8.0, pad(5.0, 7.0), Length::Fill),
                    ))
                    .padding(Padding { left: 16.0, top: 3.0, bottom: 6.0, right: 0.0 }),
                );
            }
        }
        Some(c.into())
    }

    /// The mark, the name and the version: at the top of the sidebar, or of the window without it.
    pub(crate) fn brand<'a>(&self) -> iced::widget::Row<'a, Msg> {
        let name = row![
            container(iced::widget::image(crate::art::logo()).width(22).height(22)),
            bold("Nightperch", 17.0, TEXT)
        ]
        .spacing(8)
        .align_y(Alignment::Center);
        row![name, txt(concat!("v", env!("CARGO_PKG_VERSION")), 10.5, FAINT)].spacing(6).align_y(Alignment::Center)
    }

    pub fn sidebar(&self) -> El<'_> {
        let pages = self.screen.has_pages();
        // the name and collapse button are drawn over this space, and stay while the sidebar slides
        let head = || mouse_area(space().width(Length::Fill).height(40)).on_press(Msg::WinDrag);

        if pages {
            return self.sidebar_frame(head().into(), self.page_nav());
        }

        let search = text_input("Search", &self.ws_search)
            .on_input(|s| Msg::Side(Act::Search(s)))
            .padding(pad(2.0, 0.0))
            .size(14)
            .font(sans())
            .width(Length::Fill)
            .style(|t: &iced::Theme, s| {
                let mut st = theme::input_style(t, s);
                st.background = Background::Color(Color::TRANSPARENT);
                st.border = Border { color: Color::TRANSPARENT, width: 0.0, radius: 0.0.into() };
                st
            });
        let search = filled(row![icon("search", 14.0, MUTED), search].spacing(9).align_y(Alignment::Center), ROW, 8.0)
            .padding(pad(7.0, 11.0))
            .width(Length::Fill);
        let add = self.tap(
            "sb-new",
            container(icon("plus", 17.0, hex(0x0B0B0D))).center_x(Length::Fixed(33.0)).center_y(Length::Fixed(33.0)),
            Some(Msg::Side(Act::New)),
            flat(Color::WHITE, hex(0xD9D9DE), 8.0, pad(0.0, 0.0), Length::Shrink),
        );

        let query = self.ws_search.trim().to_lowercase();
        let active = self.cur_ws().map(|w| w.id.clone()).unwrap_or_else(|| HOME_WS.into());
        let mut list: Column<'_, Msg> = column![].spacing(6);
        for w in &self.workspaces {
            if let Some(b) = self.workspace_block(w, w.id == active, &query) {
                list = list.push(b);
            }
        }

        let mut card: Column<'_, Msg> = column![
            row![search, add].spacing(6).align_y(Alignment::Center),
            scrollable(list).style(theme::scroll_style).height(Length::Fill)
        ]
        .spacing(12);
        if let Some(ind) = self.dl_indicator() {
            card = card.push(ind);
        }
        for ind in self.studio.indicators() {
            card = card.push(ind.map(Msg::Og));
        }
        if let Some(b) = self.update_button() {
            card = card.push(b);
        }
        let nav = column![
            self.nav(Screen::Studio),
            self.nav(Screen::Gallery),
            self.nav(Screen::Models),
            self.nav(Screen::Connect),
            self.nav(Screen::Memory),
            self.nav(Screen::Settings)
        ]
        .spacing(2);
        card = card.push(nav);
        self.sidebar_frame(head().into(), card.into())
    }

    // ------------------------------------------------------------------ workspace settings
    fn choice<'a>(&self, key: String, label: &str, on: bool, msg: Msg) -> El<'a> {
        self.tap(
            &key,
            txt(label.to_string(), 12.5, if on { TEXT } else { MUTED }),
            Some(msg),
            Look::chip(on).p(pad(6.0, 12.0)),
        )
    }

    pub fn workspace_view(&self) -> El<'_> {
        let Some(w) = self.cur_ws() else { return space().into() };
        let (_, title, about) = WS_PAGES[(self.ws_tab as usize).min(WS_PAGES.len() - 1)];
        let (action, body) = match self.ws_tab {
            1 => (space().into(), self.ws_chat(w)),
            2 => (self.add_button(w), self.documents_view(w)),
            3 => (space().into(), self.ws_tools(w)),
            4 => (space().into(), self.git_view()),
            _ => (space().into(), self.ws_general(w)),
        };
        crate::ui2::page(title, &format!("{} · {about}", short(&w.name, 40)), action, body)
    }

    fn ws_general<'a>(&'a self, w: &'a Workspace) -> El<'a> {
        let name = text_input("Workspace name", &w.name)
            .on_input(|s| Msg::Side(Act::Name(s)))
            .padding(pad(10.0, 13.0))
            .size(14)
            .font(sans())
            .style(theme::input_style)
            .width(Length::Fixed(320.0));
        let folder: El<'a> = if w.has_folder() {
            row![
                self.btn(
                    "ws-fopen",
                    Some("folder"),
                    "Open",
                    Some(Msg::Ui(crate::menu::Act::ShowFolder(PathBuf::from(&w.root)))),
                    Look::tonal().p(pad(7.0, 13.0)),
                    TEXT
                ),
                self.btn("ws-fun", None, "Unlink", Some(Msg::Side(Act::Unlink)), Look::tonal().p(pad(7.0, 13.0)), TEXT)
            ]
            .spacing(8)
            .into()
        } else {
            self.btn(
                "ws-fpick",
                Some("folder"),
                "Link a folder",
                Some(Msg::Side(Act::PickFolder)),
                Look::tonal().p(pad(7.0, 15.0)),
                TEXT,
            )
        };
        let mut cards = vec![card(
            "Workspace",
            vec![
                self.setting("Name", "", name.into()),
                self.setting(
                    "Folder",
                    &if w.has_folder() {
                        w.root.clone()
                    } else {
                        "Link a folder to let this workspace read, write and run commands there, and nowhere else."
                            .to_string()
                    },
                    folder,
                ),
            ],
        )];
        if !w.built_in() {
            let ask = crate::menu::Act::Ask(Box::new(Dialog { title: "Delete this workspace?".into(), body: format!("“{}” and its documents are removed. Its threads move to My Workspace. A linked folder and its files are not touched.", short(&w.name, 40)), ok: "Delete".into(), danger: true, input: None, then: Then::Send(Box::new(Msg::RemoveWorkspace(w.id.clone()))) }));
            cards.push(card(
                "Remove",
                vec![self.setting(
                    "Delete workspace",
                    "Threads are kept and move to My Workspace.",
                    self.btn("ws-del", Some("trash"), "Delete", Some(Msg::Ui(ask)), Look::danger(), RED),
                )],
            ));
        } else if w.id == ASSISTANT_WS {
            cards.push(txt("Threads you start in the desktop assistant are saved here.", 12.0, FAINT).into());
        }
        Column::with_children(cards).spacing(22).into()
    }

    fn ws_chat<'a>(&'a self, w: &'a Workspace) -> El<'a> {
        let s = &w.settings;
        let prompt = text_input("For example: answer as a patent attorney, and be brief", &s.prompt)
            .on_input(|v| Msg::Side(Act::Prompt(v)))
            .padding(pad(10.0, 13.0))
            .size(14)
            .font(sans())
            .style(theme::input_style);
        let mode = row![
            self.choice("wm0".into(), "Chat", !s.query_only, Msg::Side(Act::QueryOnly(false))),
            self.choice("wm1".into(), "Query", s.query_only, Msg::Side(Act::QueryOnly(true)))
        ]
        .spacing(4);
        let mut temps = row![].spacing(4);
        for (i, (l, t)) in
            [("Model's own", None), ("0.0", Some(0.0f32)), ("0.3", Some(0.3)), ("0.7", Some(0.7)), ("1.0", Some(1.0))]
                .into_iter()
                .enumerate()
        {
            temps = temps.push(self.choice(format!("wtp{i}"), l, s.temperature == t, Msg::Side(Act::Temp(t))));
        }
        let mut models = row![self.choice(
            "wmd-none".into(),
            "Whichever is selected",
            s.model.is_none(),
            Msg::Side(Act::Model(None))
        )]
        .spacing(4);
        for (i, (key, label)) in self.model_choices().into_iter().enumerate() {
            let on = s.model.as_deref() == Some(key.as_str());
            models =
                models.push(self.choice(format!("wmd{i}"), &short(&label, 34), on, Msg::Side(Act::Model(Some(key)))));
        }
        column![
            card(
                "Instructions",
                vec![cell(
                    column![txt("Added to the persona for every thread here.", 12.0, FAINT), prompt].spacing(10)
                )]
            ),
            card("Answers", vec![
                self.setting("Mode", if s.query_only { "Query: answers come only from this workspace's documents, and it says so when they don't hold the answer." } else { "Chat: the model uses what it knows together with this workspace's documents." }, mode.into()),
                self.setting("Temperature", "Lower is more exact, higher is more varied.", temps.into()),
            ]),
            card(
                "Model",
                vec![cell(
                    column![txt("Opening the workspace switches to this model.", 12.0, FAINT), models.wrap()]
                        .spacing(10)
                )]
            ),
        ]
        .spacing(22)
        .into()
    }

    fn ws_tools<'a>(&'a self, w: &'a Workspace) -> El<'a> {
        let p = self.perms();
        let folder = w.has_folder();
        let mut rows: Vec<El<'a>> = vec![];
        for (k, label, hint, on, needs) in [
            ("read", "Read files", "Open and search files in the linked folder.", p.read, true),
            ("write", "Write files", "Create and edit files there.", p.write, true),
            ("shell", "Run commands", "Run shell commands there.", p.shell, true),
            ("web", "Web search", "Search the web and read pages.", p.web, false),
            ("browser", "Browser control", "Drive a separate, clean browser.", p.browser, false),
            ("computer", "PC control", "Work your apps with real clicks and typing.", p.computer, false),
            ("mcp", "MCP tools", "Tools from the servers you connected.", p.mcp, false),
        ] {
            let off = needs && !folder;
            rows.push(self.setting(
                label,
                if off { "Link a folder first (General)." } else { hint },
                if off {
                    txt("—", 13.0, FAINT).into()
                } else {
                    self.switch(&format!("wsp{k}"), on, Some(Msg::TogglePerm(k)))
                },
            ));
        }
        let ask = self.setting(
            "Ask before acting",
            "Changes and commands wait for your yes.",
            self.switch("wsapproval", p.approval == crate::store::Approval::Ask, Some(Msg::ToggleApproval)),
        );
        let beyond = rows.split_off(3);
        column![card("In the linked folder", rows), card("Beyond the folder", beyond), card("Safety", vec![ask])]
            .spacing(22)
            .into()
    }
}

/// The white line that hangs a workspace's threads from it: down from the name, round into the
/// list, straight down beside every row, and round again under the last one.
struct Rail;

impl<M> iced::widget::canvas::Program<M> for Rail {
    type State = ();

    fn draw(
        &self,
        _: &(),
        renderer: &iced::Renderer,
        _: &iced::Theme,
        bounds: iced::Rectangle,
        _: mouse::Cursor,
    ) -> Vec<iced::widget::canvas::Geometry> {
        use iced::widget::canvas::{Frame, LineCap, Path, Stroke};
        use iced::Point;
        let mut frame = Frame::new(renderer, bounds.size());
        let end = bounds.height - 3.0;
        let line = Path::new(|p| {
            p.move_to(Point::new(10.5, 1.0));
            p.line_to(Point::new(10.5, 9.0));
            p.quadratic_curve_to(Point::new(10.5, 15.0), Point::new(16.5, 15.0));
            p.line_to(Point::new(19.0, 15.0));
            p.quadratic_curve_to(Point::new(24.5, 15.0), Point::new(24.5, 21.0));
            p.line_to(Point::new(24.5, (end - 6.0).max(21.0)));
            p.quadratic_curve_to(Point::new(24.5, end), Point::new(30.5, end));
            p.line_to(Point::new(40.0, end));
        });
        frame.stroke(&line, Stroke::default().with_width(1.8).with_color(hex(0xC9C9CF)).with_line_cap(LineCap::Round));
        vec![frame.into_geometry()]
    }
}
