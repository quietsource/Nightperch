//! The Desktop Assistant: Nightperch in a small window over whatever you are doing. It is the
//! same thread view, tools and documents as the main window; its threads live in "Assistant Chats".
use super::float::Kind;
use super::{capture, win};
use crate::app::{App, Msg, Screen};
use crate::icons::icon;
use crate::store::ASSISTANT_WS;
use crate::theme::{self, *};
use crate::ui::*;
use crate::ui2::{card, cell};
use iced::widget::{column, container, mouse_area, row, scrollable, space, Column};
use iced::{window, Alignment, Background, Length, Padding, Task};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(default)]
pub struct Settings {
    pub on: bool,
    pub hotkey: String,
    /// open on a fresh thread, or go on with the last one
    pub new_thread: bool,
    /// bring a picture of the app you are in along with the question
    pub see_app: bool,
    /// attach a picture of that app's window when it opens
    pub screenshot: bool,
    /// the model it switches to when it opens ("" keeps whichever is selected)
    pub model: String,
    /// 0 solid, 1 a little see-through, 2 more
    pub see_through: u8,
}
impl Default for Settings {
    fn default() -> Self {
        Settings {
            on: true,
            hotkey: "ctrl+/".into(),
            new_thread: true,
            see_app: true,
            screenshot: true,
            model: String::new(),
            see_through: 1,
        }
    }
}

pub const HOTKEYS: [(&str, &str); 4] = [
    ("ctrl+/", "Ctrl+/"),
    ("ctrl+shift+/", "Ctrl+Shift+/"),
    ("ctrl+alt+a", "Ctrl+Alt+A"),
    ("win+shift+a", "Win+Shift+A"),
];

#[derive(Default)]
pub struct State {
    /// the thread the main window was showing
    pub back: Option<(Option<String>, String)>,
    /// the window that was in front when the assistant was called
    pub target: win::Front,
    pub listing: bool,
    /// the window's handle, once it exists
    pub hwnd: u64,
    /// the picture brought along automatically, so it can be taken back
    pub brought: Option<String>,
    pub turn: u32,
}

#[derive(Clone, Debug)]
pub enum Shot {
    Window(isize),
    Display(usize),
    Area(win::Rect),
}

#[derive(Clone, Debug)]
pub enum Act {
    Close,
    Drag,
    NewThread,
    OpenInMain,
    Threads,
    Open(String),
    Shot(Shot),
    PickArea,
    Captured(Result<PathBuf, String>),
    On(bool),
    Hotkey(String),
    NewEachTime(bool),
    SeeApp(bool),
    Screenshot(bool),
    Model(String),
    SeeThrough(u8),
    Handle(u64),
    Context(u32, Result<PathBuf, String>),
    Ask(String),
}

/// Nothing is pictured here on its own.
pub(super) const PRIVATE: [&str; 6] =
    ["1password.exe", "bitwarden.exe", "keepass.exe", "keepassxc.exe", "lastpass.exe", "dashlane.exe"];

/// What people call a program.
pub fn app_name(exe: &str) -> String {
    let stem = exe.trim_end_matches(".exe");
    match stem {
        "code" => "VS Code",
        "devenv" => "Visual Studio",
        "winword" => "Word",
        "excel" => "Excel",
        "powerpnt" => "PowerPoint",
        "outlook" | "olk" => "Outlook",
        "msedge" => "Edge",
        "chrome" => "Chrome",
        "firefox" => "Firefox",
        "windowsterminal" => "Terminal",
        "explorer" => "File Explorer",
        "ms-teams" => "Teams",
        "notepad" => "Notepad",
        "unrealeditor" => "Unreal Editor",
        "obs64" => "OBS",
        _ => {
            return stem
                .split(['-', '_', ' '])
                .filter(|w| !w.is_empty())
                .map(|w| w[..1].to_uppercase() + &w[w.chars().next().map_or(1, char::len_utf8)..])
                .collect::<Vec<_>>()
                .join(" ")
        }
    }
    .into()
}

/// A few things worth asking, going by the kind of app: (chip, what gets asked).
fn ideas(exe: &str) -> [(&'static str, &'static str); 3] {
    let is = |list: &[&str]| list.contains(&exe.trim_end_matches(".exe"));
    if is(&["chrome", "msedge", "firefox", "brave", "opera", "arc", "vivaldi"]) {
        [
            ("Summarize this page", "Summarize the page I'm looking at."),
            ("Key points", "What are the key points on this page?"),
            ("Explain it", "Explain what I'm looking at in plain words."),
        ]
    } else if is(&[
        "code",
        "devenv",
        "cursor",
        "windowsterminal",
        "cmd",
        "powershell",
        "pwsh",
        "rider64",
        "idea64",
        "pycharm64",
        "sublime_text",
    ]) {
        [
            ("Explain this", "Explain the code or output on my screen."),
            ("Find the bug", "Is there a bug or error on my screen? How do I fix it?"),
            ("Next step", "What should I do next here?"),
        ]
    } else if is(&[
        "outlook",
        "olk",
        "slack",
        "discord",
        "ms-teams",
        "thunderbird",
        "telegram",
        "whatsapp",
        "claude",
        "chatgpt",
    ]) {
        [
            ("Draft a reply", "Draft a reply to the conversation on my screen."),
            ("Summarize", "Summarize the conversation on my screen."),
            ("Explain it", "Explain what's being discussed on my screen."),
        ]
    } else if is(&["winword", "excel", "powerpnt", "notepad", "notepad++", "obsidian", "notion", "acrobat", "acrord32"])
    {
        [
            ("Proofread", "Proofread what's on my screen and list the fixes."),
            ("Summarize", "Summarize the document on my screen."),
            ("Improve it", "How could what's on my screen be better?"),
        ]
    } else {
        [
            ("What's this?", "What am I looking at?"),
            ("Help me with it", "Help me with what's on my screen."),
            ("Next step", "What should I do next here?"),
        ]
    }
}

/// Make a window a little see-through (the whole window, evenly).
pub(super) fn set_alpha(hwnd: u64, level: u8) {
    use windows_sys::Win32::UI::WindowsAndMessaging::*;
    if hwnd == 0 {
        return;
    }
    let alpha = [255u8, 238, 218][level.min(2) as usize];
    unsafe {
        let w = hwnd as usize as windows_sys::Win32::Foundation::HWND;
        SetWindowLongPtrW(w, GWL_EXSTYLE, GetWindowLongPtrW(w, GWL_EXSTYLE) | WS_EX_LAYERED as isize);
        SetLayeredWindowAttributes(w, 0, alpha, LWA_ALPHA);
    }
}

impl App {
    /// The greeting's extra lines are wanted: the assistant knows what you were doing.
    pub fn assistant_knows(&self) -> bool {
        self.float_kind() == Some(Kind::Assistant)
            && self.settings.desk.assistant.see_app
            && !self.desk.assistant.target.app.is_empty()
    }

    /// What you were in, and things to ask about it.
    pub fn assistant_context(&self) -> El<'_> {
        let t = &self.desk.assistant.target;
        let mut chips = row![].spacing(6);
        for (i, (label, ask)) in ideas(&t.app).into_iter().enumerate() {
            chips = chips.push(self.tap(
                &format!("idea{i}"),
                txt(label, 12.5, TEXT),
                Some(Msg::Desk(super::Act::Assistant(Act::Ask(ask.into())))),
                Look::tonal().p(pad(6.0, 12.0)),
            ));
        }
        column![txt(short(&t.title, 64), 12.0, MUTED), chips].spacing(10).align_x(Alignment::Center).into()
    }

    fn drop_brought(&mut self) {
        if let Some(p) = self.desk.assistant.brought.take() {
            self.attachments.retain(|a| a.path != p);
        }
    }

    /// Picture the app that was in front, to go with whatever is asked.
    fn bring_context(&mut self) -> Task<Msg> {
        self.drop_brought();
        self.desk.assistant.turn += 1;
        let turn = self.desk.assistant.turn;
        let t = &self.desk.assistant.target;
        if !self.settings.desk.assistant.screenshot || t.app.is_empty() || PRIVATE.contains(&t.app.as_str()) {
            return Task::none();
        }
        let window = t.window;
        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || capture::window(window))
                    .await
                    .map_err(|e| e.to_string())
                    .and_then(|r| r)
            },
            move |r| Msg::Desk(super::Act::Assistant(Act::Context(turn, r))),
        )
    }

    /// Show the assistant, on a fresh thread or the last one.
    pub fn open_assistant(&mut self) -> Task<Msg> {
        let front = win::front();
        // called from our own window or the desktop: there is nothing to look at
        self.desk.assistant.target =
            if !front.ours && !front.app.is_empty() && !front.title.is_empty() && front.title != "Program Manager" {
                front
            } else {
                Default::default()
            };
        if self.float_kind() == Some(Kind::Assistant) {
            return self.open_float(Kind::Assistant, None);
        }
        let mut tasks = vec![self.open_float(Kind::Assistant, None)];
        self.desk.assistant.listing = false;
        if !self.working() {
            self.desk.assistant.back = Some((self.cur.clone(), self.ws.clone()));
            self.screen = Screen::Chat;
            let last = self
                .convs
                .iter()
                .find(|c| c.ws_id.as_deref() == Some(ASSISTANT_WS))
                .map(|c| c.id.clone())
                .filter(|_| !self.settings.desk.assistant.new_thread);
            tasks.push(match last {
                Some(id) => self.update(Msg::OpenConv(id)),
                None => self.update(Msg::NewChat(Some(ASSISTANT_WS.into()))),
            });
        }
        let model = self.settings.desk.assistant.model.clone();
        if !model.is_empty() && !self.working() {
            tasks.push(self.use_workspace_model(&model));
        }
        tasks.push(self.bring_context());
        tasks.push(iced::widget::operation::focus(COMPOSER).chain(Task::done(Msg::FocusCheck)));
        Task::batch(tasks)
    }

    pub fn assistant_closed(&mut self) -> Task<Msg> {
        self.drop_brought();
        self.desk.assistant.turn += 1;
        self.desk.assistant.hwnd = 0;
        let Some((cur, ws)) = self.desk.assistant.back.take() else { return Task::none() };
        if self.working() {
            return Task::none();
        }
        match cur {
            Some(id) if self.convs.iter().any(|c| c.id == id) => self.update(Msg::OpenConv(id)),
            _ => self.update(Msg::NewChat(Some(ws))),
        }
    }

    /// A new thread in the assistant, asked straight away.
    pub fn assistant_ask(&mut self, text: String) -> Task<Msg> {
        if self.working() {
            self.toast("Wait for the reply to finish first.", true);
            return Task::none();
        }
        let open = self.open_assistant();
        let new = self.update(Msg::NewChat(Some(ASSISTANT_WS.into())));
        let send = self.send_text(&text);
        Task::batch([open, new, send])
    }

    /// A question already answered elsewhere, as a thread to go on with.
    pub fn assistant_carry(&mut self, question: String, answer: String) -> Task<Msg> {
        if self.working() {
            self.toast("Wait for the reply to finish first.", true);
            return Task::none();
        }
        let open = self.open_assistant();
        let c = self.store.new_conversation(Some(ASSISTANT_WS));
        self.store.add_message(&c.id, "user", &question);
        self.store.add_message(&c.id, "assistant", &answer);
        self.store.rename_conversation(&c.id, &short(question.lines().next().unwrap_or("Highlight"), 44));
        self.refresh();
        let show = self.update(Msg::OpenConv(c.id));
        Task::batch([open, show])
    }

    fn assistant_mode(&self, mode: window::Mode) -> Task<Msg> {
        match self.desk.float {
            Some((id, Kind::Assistant)) => window::set_mode(id, mode),
            _ => Task::none(),
        }
    }
    pub fn assistant_reshow(&mut self) -> Task<Msg> {
        match self.desk.float {
            Some((id, Kind::Assistant)) => {
                Task::batch([window::set_mode(id, window::Mode::Windowed), window::gain_focus(id)])
            }
            _ => Task::none(),
        }
    }

    /// Take a picture and put it on the message being written.
    pub fn capture(&mut self, shot: Shot) -> Task<Msg> {
        // a window is pictured through whatever covers it; the screen needs the assistant out of the way
        let hide =
            if matches!(shot, Shot::Window(_)) { Task::none() } else { self.assistant_mode(window::Mode::Hidden) };
        let take = Task::perform(
            async move {
                tokio::task::spawn_blocking(move || {
                    if !matches!(shot, Shot::Window(_)) {
                        std::thread::sleep(std::time::Duration::from_millis(250));
                    }
                    match shot {
                        Shot::Window(w) => capture::window(w),
                        Shot::Display(i) => capture::area(*capture::displays().get(i).ok_or("that display is gone")?),
                        Shot::Area(r) => capture::area(r),
                    }
                })
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r)
            },
            |r| Msg::Desk(super::Act::Assistant(Act::Captured(r))),
        );
        Task::batch([hide, take])
    }

    pub fn assistant_act(&mut self, a: Act) -> Task<Msg> {
        match a {
            Act::Close => return self.close_float(),
            Act::Drag => {
                return match self.desk.float {
                    Some((id, _)) => window::drag(id),
                    None => Task::none(),
                }
            }
            Act::NewThread => {
                self.desk.assistant.listing = false;
                let t = self.update(Msg::NewChat(Some(ASSISTANT_WS.into())));
                return Task::batch([t, iced::widget::operation::focus(COMPOSER)]);
            }
            Act::Threads => self.desk.assistant.listing = !self.desk.assistant.listing,
            Act::Open(id) => {
                self.desk.assistant.listing = false;
                return self.update(Msg::OpenConv(id));
            }
            Act::OpenInMain => {
                // keep the thread on screen instead of going back
                self.desk.assistant.back = None;
                let close = self.close_float();
                return Task::batch([close, self.show_window()]);
            }
            Act::Shot(s) => {
                self.pop = None;
                return self.capture(s);
            }
            Act::PickArea => {
                self.pop = None;
                let hide = self.assistant_mode(window::Mode::Hidden);
                return Task::batch([
                    hide,
                    Task::perform(
                        async {
                            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                            win::select_area()
                        },
                        |_| Msg::Noop,
                    ),
                ]);
            }
            Act::Captured(r) => {
                match r.and_then(|p| crate::attach::load(&p)) {
                    Ok(item) => self.attachments.push(item),
                    Err(e) => self.toast(e, true),
                }
                let show = self.assistant_reshow();
                return Task::batch([show, iced::widget::operation::focus(COMPOSER)]);
            }
            Act::Handle(h) => {
                self.desk.assistant.hwnd = h;
                set_alpha(h, self.settings.desk.assistant.see_through);
            }
            Act::Context(turn, r) => {
                if turn != self.desk.assistant.turn {
                    return Task::none();
                }
                if let Ok(mut item) = r.and_then(|p| crate::attach::load(&p)) {
                    let t = &self.desk.assistant.target;
                    item.name = format!("{} window", app_name(&t.app));
                    item.add_note(&format!("This is the {} window titled \"{}\", which the person was using when they called you. Use it if the question is about what they are doing.", app_name(&t.app), t.title.replace('"', "'")));
                    self.desk.assistant.brought = Some(item.path.clone());
                    self.attachments.push(item);
                }
            }
            Act::Ask(q) => {
                self.composer = iced::widget::text_editor::Content::with_text(&q);
                return self.update(Msg::Send);
            }
            Act::SeeApp(v) => {
                self.settings.desk.assistant.see_app = v;
                self.save_settings();
            }
            Act::Screenshot(v) => {
                self.settings.desk.assistant.screenshot = v;
                self.save_settings();
            }
            Act::Model(m) => {
                self.settings.desk.assistant.model = m;
                self.save_settings();
            }
            Act::SeeThrough(v) => {
                self.settings.desk.assistant.see_through = v;
                self.save_settings();
                set_alpha(self.desk.assistant.hwnd, v);
            }
            Act::On(v) => {
                self.settings.desk.assistant.on = v;
                self.save_settings();
                self.desk_sync();
            }
            Act::Hotkey(k) => {
                self.settings.desk.assistant.hotkey = k;
                self.save_settings();
                self.desk_sync();
            }
            Act::NewEachTime(v) => {
                self.settings.desk.assistant.new_thread = v;
                self.save_settings();
            }
        }
        Task::none()
    }

    /// The pictures the "+" menu offers in the assistant.
    pub fn capture_menu(&self) -> El<'_> {
        let act = |a: Act| Msg::Desk(super::Act::Assistant(a));
        let item = |key: String, ic: &'static str, label: String, msg: Msg| {
            let line = row![icon(ic, 15.0, MUTED), txt(label, 13.0, TEXT)].spacing(10).align_y(Alignment::Center);
            self.tap(
                &key,
                line,
                Some(msg),
                Look { pad: pad(8.0, 10.0), radius: 12.0, ..Look::chip(false) }.w(Length::Fill),
            )
        };
        let label = |t: &str| {
            container(txt(t.to_uppercase(), 10.5, FAINT)).padding(Padding { top: 8.0, left: 10.0, ..Padding::ZERO })
        };
        let mut c: Column<'_, Msg> = column![label("Screen")].spacing(2);
        let target = &self.desk.assistant.target;
        if target.window != 0 {
            c = c.push(item(
                "cap-front".into(),
                "monitor",
                format!("Picture of {}", short(target.app.trim_end_matches(".exe"), 18)),
                act(Act::Shot(Shot::Window(target.window))),
            ));
        }
        c = c.push(item("cap-area".into(), "square", "Capture an area".into(), act(Act::PickArea)));
        let displays = capture::displays();
        for i in 0..displays.len() {
            let name = if displays.len() == 1 {
                "Whole screen".to_string()
            } else {
                format!("Screen {} ({}×{})", i + 1, displays[i].w, displays[i].h)
            };
            c = c.push(item(format!("cap-d{i}"), "monitor", name, act(Act::Shot(Shot::Display(i)))));
        }
        c = c.push(label("Open windows"));
        for (i, w) in win::open_windows().into_iter().take(10).enumerate() {
            c = c.push(item(
                format!("cap-w{i}"),
                "panel",
                short(&format!("{} · {}", w.app.trim_end_matches(".exe"), w.title), 30),
                act(Act::Shot(Shot::Window(w.window))),
            ));
        }
        c.into()
    }

    pub fn assistant_view(&self) -> El<'_> {
        let act = |a: Act| Msg::Desk(super::Act::Assistant(a));
        let title = self.cur_conv().map(|c| c.title.clone()).unwrap_or_else(|| "New Thread".into());
        let threads = self.tap(
            "as-threads",
            row![txt(short(&title, 24), 12.0, MUTED), icon("down", 10.0, FAINT)].spacing(5).align_y(Alignment::Center),
            Some(act(Act::Threads)),
            Look { pad: pad(3.0, 7.0), radius: 8.0, width: Length::Shrink, ..Look::ghost() },
        );
        let head = row![
            container(iced::widget::image(crate::art::logo()).width(18).height(18)),
            bold("Nightperch Assistant", 13.0, TEXT),
            threads,
            space().width(Length::Fill),
            self.icon_btn("as-new", "plus", Some(act(Act::NewThread)), MUTED),
            self.icon_btn("as-main", "panel", Some(act(Act::OpenInMain)), MUTED),
            self.icon_btn("as-x", "x", Some(act(Act::Close)), MUTED)
        ]
        .spacing(8)
        .align_y(Alignment::Center);
        let head = mouse_area(container(head).padding(Padding { top: 8.0, bottom: 2.0, left: 14.0, right: 10.0 }))
            .on_press(act(Act::Drag));
        let body: El<'_> = if self.desk.assistant.listing {
            let mut list: Column<'_, Msg> = column![].spacing(2);
            for c in self.convs.iter().filter(|c| c.ws_id.as_deref() == Some(ASSISTANT_WS)).take(60) {
                let on = self.cur.as_deref() == Some(&c.id);
                list = list.push(self.tap(
                    &format!("as-t{}", c.id),
                    txt(short(&c.title, 50), 13.0, TEXT),
                    Some(act(Act::Open(c.id.clone()))),
                    Look { pad: pad(9.0, 11.0), radius: 10.0, ..Look::chip(on) }.w(Length::Fill),
                ));
            }
            scrollable(container(list).padding(pad(6.0, 14.0))).style(theme::scroll_style).height(Length::Fill).into()
        } else {
            column![container(self.model_chip()).padding(Padding { left: 8.0, ..Padding::ZERO }), self.chat()]
                .spacing(2)
                .into()
        };
        let mut page = column![head, body].spacing(2);
        if let Some((msg, err, _)) = &self.toast {
            page = page.push(container(txt(msg.clone(), 12.0, if *err { RED } else { TEAL })).padding(pad(6.0, 14.0)));
        }
        container(page)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(|_| container::Style { background: Some(Background::Color(theme::PANEL)), ..Default::default() })
            .into()
    }

    pub fn assistant_settings(&self) -> El<'_> {
        let s = &self.settings.desk.assistant;
        let act = |a: Act| Msg::Desk(super::Act::Assistant(a));
        let chip = |key: String, label: &str, on: bool, msg: Msg| {
            self.tap(
                &key,
                txt(label.to_string(), 12.0, if on { TEXT } else { MUTED }),
                Some(msg),
                Look::chip(on).p(pad(5.0, 11.0)),
            )
        };
        let mut keys = row![].spacing(4);
        for (v, l) in HOTKEYS {
            keys = keys.push(chip(format!("ak{v}"), l, s.hotkey == v, act(Act::Hotkey(v.into()))));
        }
        let thread = row![
            chip("at1".into(), "New thread", s.new_thread, act(Act::NewEachTime(true))),
            chip("at0".into(), "The last one", !s.new_thread, act(Act::NewEachTime(false)))
        ]
        .spacing(4);
        let mut models =
            row![chip("am".into(), "Whichever is selected", s.model.is_empty(), act(Act::Model(String::new())))]
                .spacing(4);
        for (i, (key, label)) in self.model_choices().into_iter().enumerate() {
            models =
                models.push(chip(format!("am{i}"), &short(&label, 34), s.model == key, act(Act::Model(key.clone()))));
        }
        let mut see = row![].spacing(4);
        for (i, l) in ["Solid", "A little", "More"].into_iter().enumerate() {
            see = see.push(chip(format!("ast{i}"), l, s.see_through == i as u8, act(Act::SeeThrough(i as u8))));
        }
        column![
            card("Desktop Assistant", vec![
                self.setting("Desktop Assistant", "Call Nightperch up over any app. Press the shortcut again, or Esc, to put it away. Its + button adds pictures of your windows or screen; files can be dropped on it.", self.switch("as-on", s.on, Some(act(Act::On(!s.on))))),
                cell(column![txt("Shortcut", 14.0, TEXT), txt(if s.hotkey == "ctrl+/" { "Ctrl+/ also comments out lines in code editors. Pick another if you use one." } else { "Works from any app." }, 12.0, FAINT), keys.wrap()].spacing(8)),
                self.setting("Try it", "", self.btn("as-open", Some("panel"), "Open the assistant", Some(Msg::Tray(crate::tray::Event::Assistant)), Look::tonal().p(pad(7.0, 15.0)), TEXT)),
            ]),
            card("When it opens", vec![
                self.setting("Thread", "Its threads are kept in the Assistant Chats workspace, where you can give it instructions and documents.", thread.into()),
                cell(column![txt("Model", 14.0, TEXT), txt("The assistant switches to this one when it opens.", 12.0, FAINT), models.wrap()].spacing(8)),
                self.setting("Know which app you're in", "Greets you by app and suggests things to ask about it.", self.switch("as-see", s.see_app, Some(act(Act::SeeApp(!s.see_app))))),
                self.setting("Include a screenshot", "Attaches a picture of that app's window to your question (remove it with the x). An online model receives it.", self.switch("as-shot", s.screenshot, Some(act(Act::Screenshot(!s.screenshot))))),
            ]),
            card("Appearance", vec![self.setting("See-through", "How much shows through the assistant and the Smart Highlight panel.", see.into())]),
        ].spacing(22).into()
    }
}
