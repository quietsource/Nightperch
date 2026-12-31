//! What a reply can hold beyond words: Mermaid diagrams and A2UI interfaces.
use crate::a2ui::{self, At, Surface};
use crate::app::*;
use crate::blocks::{self, Block};
use crate::icons::icon;
use crate::mermaid::{self, Drawing};
use crate::theme::{self, *};
use crate::ui::*;
use iced::widget::{
    checkbox, column, container, markdown, mouse_area, row, slider, space, stack, text_input, Column, Row,
};
use iced::{Alignment, Background, Border, Color, Font, Length, Task};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

/// Most parts one surface may draw, so a component that contains itself cannot run away.
const BUDGET: usize = 900;

pub enum Seg {
    Md(Vec<markdown::Item>),
    Diagram { source: String, closed: bool },
    Ui,
    Writing,
}

#[derive(Debug, Clone)]
pub enum Act {
    Drawn(String, Result<Drawing, String>),
    Open(String),
    Close,
    Save(String, &'static str),
    Saved(Result<Option<String>, String>),
    Source(String),
    Fix(String, String),
    /// surface, path, value
    Edit(String, String, Value),
    Tab(String, String, usize),
    Modal(String),
    /// surface, component, scope, index
    Press(String, String, String, usize),
    Image(String),
    Fetched(String, Option<Vec<u8>>),
}

#[derive(Default)]
pub struct Rich {
    /// by source hash; `None` while it is being drawn
    pub diagrams: HashMap<String, Option<Result<Drawing, String>>>,
    want: Vec<(String, String)>,
    pub viewing: Option<String>,
    source_shown: HashSet<String>,
    pub ui: a2ui::Store,
    /// surfaces of the reply still being written
    pub live: a2ui::Store,
}

impl Rich {
    pub fn drawing(&self) -> bool {
        self.diagrams.values().any(Option::is_none)
    }
    pub fn want(&mut self, source: &str) {
        let k = mermaid::key(source);
        if !self.diagrams.contains_key(&k) {
            self.diagrams.insert(k.clone(), None);
            self.want.push((k, source.to_string()));
        }
    }
    fn want_in(&mut self, store_live: bool) {
        let store = if store_live { &self.live } else { &self.ui };
        let sources: Vec<String> = store
            .surfaces
            .iter()
            .flat_map(|s| {
                let data = store.data(s);
                s.parts
                    .values()
                    .filter(|c| c["component"] == "Mermaid")
                    .map(move |c| At { data: &data, scope: "", index: 0 }.string(&c["source"]))
                    .collect::<Vec<_>>()
            })
            .filter(|s| !s.is_empty())
            .collect();
        for s in sources {
            self.want(&s);
        }
    }
    /// Cut a reply into what each part of the screen draws, asking for its diagrams.
    pub fn segments(&mut self, shown: &str) -> Vec<Seg> {
        let mut ui_placed = false;
        blocks::split(shown)
            .into_iter()
            .filter_map(|b| match b {
                Block::Text(t) => Some(Seg::Md(markdown::parse(&t).collect())),
                Block::Diagram { source, closed } => {
                    if closed {
                        self.want(&source);
                    }
                    Some(Seg::Diagram { source, closed })
                }
                Block::Ui { closed, .. } => {
                    if !closed {
                        Some(Seg::Writing)
                    } else if ui_placed {
                        None
                    } else {
                        ui_placed = true;
                        Some(Seg::Ui)
                    }
                }
            })
            .collect()
    }
    /// Read a finished reply's interface blocks into the chat's surfaces.
    pub fn apply(&mut self, home: i64, shown: &str) -> Vec<String> {
        let mut errors = vec![];
        for b in blocks::split(shown) {
            if let Block::Ui { source, .. } = b {
                errors.extend(self.ui.apply(home, &source));
            }
        }
        self.want_in(false);
        errors
    }
    pub fn apply_live(&mut self, shown: &str) {
        self.live.clear();
        for b in blocks::split(shown) {
            if let Block::Ui { source, .. } = b {
                self.live.apply(-1, &source);
            }
        }
    }
}

fn panel<'a>(inner: El<'a>, line: Color) -> El<'a> {
    let f = theme::cur_fade();
    container(inner)
        .padding(14)
        .width(Length::Fill)
        .style(move |_| container::Style {
            background: Some(Background::Color(fa(f, theme::pick(theme::SURFACE, theme::PANEL_CARD)))),
            border: Border { color: fa(f, line), width: 1.0, radius: 16.0.into() },
            ..Default::default()
        })
        .into()
}

fn icon_name(n: &str) -> &'static str {
    match n {
        "check" | "done" => "check",
        "close" | "cancel" => "x",
        "delete" => "trash",
        "edit" => "pencil",
        "search" => "search",
        "send" => "send",
        "settings" => "sliders",
        "folder" => "folder",
        "download" | "fileDownload" => "download",
        "add" => "plus",
        "mail" | "chat" => "chat",
        "lock" => "shield",
        "refresh" => "refresh",
        "play" => "play",
        "pause" => "pause",
        "attachFile" => "file",
        "star" | "favorite" | "info" | "help" => "sparkles",
        "arrowForward" => "right",
        "arrowBack" | "arrowDownward" => "down",
        "arrowUpward" | "upload" => "up",
        "call" | "phone" | "mic" => "mic",
        "visibility" | "photo" | "camera" => "monitor",
        "locationOn" => "pointer",
        "public" | "language" => "globe",
        _ => "bolt",
    }
}

/// One surface being drawn.
struct Draw<'s> {
    s: &'s Surface,
    data: Value,
    key: String,
    budget: usize,
    live: bool,
    /// Inside a button, where words must leave the press to the button.
    pressed: bool,
}

impl App {
    /// The body of a reply: words, diagrams and interfaces in the order written.
    pub(crate) fn reply_body<'a>(
        &'a self,
        mut b: Column<'a, Msg>,
        segs: &'a [Seg],
        home: i64,
        live: bool,
    ) -> Column<'a, Msg> {
        for s in segs {
            b = match s {
                Seg::Md(items) => b.push(
                    iced_selection::markdown(items, markdown::Settings::with_text_size(16.0, theme::theme()))
                        .map(Msg::Link),
                ),
                Seg::Diagram { source, closed } => b.push(self.diagram(source, *closed)),
                Seg::Writing => b.push(panel(
                    row![self.spinner(18.0), txt(format!("Building the interface{}", self.dots()), 13.0, MUTED)]
                        .spacing(10)
                        .align_y(Alignment::Center)
                        .into(),
                    alpha(Color::WHITE, 0.07),
                )),
                Seg::Ui => {
                    let store = if live { &self.rich.live } else { &self.rich.ui };
                    let mut shown = 0;
                    for surface in store.at(home) {
                        shown += 1;
                        b = b.push(self.surface(store, surface, live));
                    }
                    if shown == 0 && !live {
                        b.push(txt("Updated the panel above.", 12.5, FAINT))
                    } else {
                        b
                    }
                }
            };
        }
        b
    }

    pub(crate) fn diagram<'a>(&'a self, source: &str, closed: bool) -> El<'a> {
        let k = mermaid::key(source);
        let code = |s: &str| -> El<'a> {
            container(txt(s.to_string(), 12.5, MUTED).font(Font::MONOSPACE))
                .padding(pad(10.0, 12.0))
                .width(Length::Fill)
                .style(theme::tinted(alpha(Color::BLACK, 0.25), Color::TRANSPARENT, 10.0))
                .into()
        };
        match self.rich.diagrams.get(&k) {
            _ if !closed => panel(
                row![self.spinner(18.0), txt(format!("Writing a diagram{}", self.dots()), 13.0, MUTED)]
                    .spacing(10)
                    .align_y(Alignment::Center)
                    .into(),
                alpha(Color::WHITE, 0.07),
            ),
            Some(Some(Ok(d))) => {
                let width = (d.width as f32).min(720.0);
                let height = width * d.height as f32 / d.width as f32;
                // tall drawings are shown smaller rather than filling screens of the chat
                let (width, height) = if height > 560.0 { (width * 560.0 / height, 560.0) } else { (width, height) };
                let picture = mouse_area(
                    iced::widget::image(iced::widget::image::Handle::from_path(&d.png))
                        .width(Length::Fixed(width))
                        .height(Length::Fixed(height)),
                )
                .on_press(Msg::Rich(Act::Open(k.clone())))
                .interaction(iced::mouse::Interaction::Pointer);
                let small = |id: &str, ic: &'static str, label: &str, a: Act| {
                    self.btn(
                        &format!("{id}{k}"),
                        Some(ic),
                        label,
                        Some(Msg::Rich(a)),
                        Look::ghost().w(Length::Shrink).p(pad(4.0, 9.0)).r(9.0),
                        MUTED,
                    )
                };
                let tools = row![
                    small("dgo", "search", "Zoom", Act::Open(k.clone())),
                    small("dgp", "download", "PNG", Act::Save(k.clone(), "png")),
                    small("dgs", "download", "SVG", Act::Save(k.clone(), "svg")),
                    small("dgc", "file", "Source", Act::Source(k.clone()))
                ]
                .spacing(2);
                let mut c = column![container(picture).center_x(Length::Fill), tools].spacing(8);
                if self.rich.source_shown.contains(&k) {
                    c = c.push(code(source)).push(self.btn(
                        &format!("dgcp{k}"),
                        Some("copy"),
                        "Copy source",
                        Some(Msg::CopyText(source.to_string())),
                        Look::tonal().p(pad(5.0, 11.0)),
                        MUTED,
                    ));
                }
                panel(c.into(), alpha(Color::WHITE, 0.07))
            }
            Some(Some(Err(e))) => {
                let head = row![icon("x", 13.0, AMBER), txt("This diagram could not be drawn", 13.5, TEXT)]
                    .spacing(9)
                    .align_y(Alignment::Center);
                let fix = self.btn(
                    &format!("dgf{k}"),
                    Some("wrench"),
                    "Ask to fix it",
                    Some(Msg::Rich(Act::Fix(source.to_string(), e.clone()))),
                    Look::tonal().p(pad(6.0, 13.0)),
                    TEXT,
                );
                panel(
                    column![head, txt(short(e, 400), 12.0, FAINT), code(source), fix].spacing(8).into(),
                    alpha(AMBER, 0.3),
                )
            }
            _ => panel(
                row![self.spinner(18.0), txt(format!("Drawing{}", self.dots()), 13.0, MUTED)]
                    .spacing(10)
                    .align_y(Alignment::Center)
                    .into(),
                alpha(Color::WHITE, 0.07),
            ),
        }
    }

    /// A diagram at full size, to pan and zoom.
    pub(crate) fn viewer_layer(&self) -> Option<El<'_>> {
        let k = self.rich.viewing.as_ref()?;
        let drawn = match self.rich.diagrams.get(k) {
            Some(Some(Ok(d))) => Some(d),
            _ => None,
        };
        let shade =
            mouse_area(container(space()).width(Length::Fill).height(Length::Fill).style(|_| container::Style {
                background: Some(alpha(Color::BLACK, 0.86).into()),
                ..Default::default()
            }))
            .on_press(Msg::Rich(Act::Close));
        let view: El<'_> = match (drawn, self.rich.diagrams.get(k)) {
            (Some(d), _) => iced::widget::image::viewer(iced::widget::image::Handle::from_path(&d.png))
                .width(Length::Fill)
                .height(Length::Fill)
                .max_scale(12.0)
                .into(),
            (_, Some(Some(Err(e)))) => {
                container(txt(e.clone(), 13.0, AMBER)).center_x(Length::Fill).center_y(Length::Fill).into()
            }
            _ => container(row![self.spinner(22.0), txt(format!("Drawing{}", self.dots()), 14.0, MUTED)].spacing(10))
                .center_x(Length::Fill)
                .center_y(Length::Fill)
                .into(),
        };
        let bar = row![
            txt("Scroll to zoom, drag to move", 12.5, MUTED),
            space().width(Length::Fill),
            self.btn(
                "vwp",
                Some("download"),
                "PNG",
                Some(Msg::Rich(Act::Save(k.clone(), "png"))),
                Look::tonal().p(pad(6.0, 13.0)),
                TEXT
            ),
            self.btn(
                "vws",
                Some("download"),
                "SVG",
                Some(Msg::Rich(Act::Save(k.clone(), "svg"))),
                Look::tonal().p(pad(6.0, 13.0)),
                TEXT
            ),
            self.btn("vwx", Some("x"), "Close", Some(Msg::Rich(Act::Close)), Look::tonal().p(pad(6.0, 13.0)), TEXT)
        ]
        .spacing(8)
        .align_y(Alignment::Center);
        Some(
            stack![
                shade,
                column![bar, view].spacing(10).padding(iced::Padding {
                    top: 48.0,
                    right: 22.0,
                    bottom: 16.0,
                    left: 22.0
                })
            ]
            .into(),
        )
    }

    fn surface<'a>(&'a self, store: &'a a2ui::Store, s: &'a Surface, live: bool) -> El<'a> {
        let mut d = Draw { s, data: store.data(s), key: a2ui::key(s), budget: BUDGET, live, pressed: false };
        let body = self.part(&mut d, "root", "", 0, 0);
        // a root that is already a card draws its own frame
        if s.parts.get("root").is_some_and(|c| c["component"] == "Card") {
            container(body).max_width(720).into()
        } else {
            container(panel(body, alpha(Color::WHITE, 0.07))).max_width(720).into()
        }
    }

    fn children<'a>(
        &'a self,
        d: &mut Draw<'a>,
        c: &Value,
        scope: &str,
        index: usize,
        depth: usize,
    ) -> Vec<(El<'a>, Value)> {
        let spec = &c["children"];
        if let Some(list) = spec.as_array() {
            return list
                .iter()
                .filter_map(Value::as_str)
                .map(|id| {
                    let meta = d.s.parts.get(id).cloned().unwrap_or(Value::Null);
                    (self.part(d, id, scope, index, depth + 1), meta)
                })
                .collect();
        }
        let (Some(template), Some(path)) =
            (spec["componentId"].as_str(), spec["path"].as_str().or_else(|| spec["@path"].as_str()))
        else {
            return vec![];
        };
        let at = a2ui::absolute(path, scope);
        let found = d.data.pointer(&at);
        let scopes: Vec<String> = match found {
            Some(Value::Array(a)) => (0..a.len().min(a2ui::MAX_ITEMS)).map(|i| format!("{at}/{i}")).collect(),
            Some(Value::Object(o)) => o.keys().take(a2ui::MAX_ITEMS).map(|k| format!("{at}/{k}")).collect(),
            _ => vec![],
        };
        let meta = d.s.parts.get(template).cloned().unwrap_or(Value::Null);
        scopes.iter().enumerate().map(|(i, sc)| (self.part(d, template, sc, i, depth + 1), meta.clone())).collect()
    }

    fn part<'a>(&'a self, d: &mut Draw<'a>, id: &str, scope: &str, index: usize, depth: usize) -> El<'a> {
        if depth > a2ui::MAX_DEPTH || d.budget == 0 {
            return space().into();
        }
        d.budget -= 1;
        // not there yet while the reply streams in
        let Some(c) = d.s.parts.get(id) else {
            return if d.live {
                txt("…", 13.0, FAINT).into()
            } else {
                txt(format!("missing \"{id}\""), 12.0, AMBER).into()
            };
        };
        let data = d.data.clone();
        let at = At { data: &data, scope, index };
        let kind = c["component"].as_str().unwrap_or("");
        let hk = format!("ui:{}:{id}:{scope}", d.key);
        let skey = d.key.clone();
        // where an input's value lives: its binding, or a private place if it has none
        let path = a2ui::bound(&c["value"])
            .map(|p| a2ui::absolute(p, scope))
            .unwrap_or_else(|| format!("/_ui/{id}{}", scope.replace('/', "-")));
        let current = data.pointer(&path).cloned().unwrap_or_else(|| {
            if a2ui::bound(&c["value"]).is_some() {
                Value::Null
            } else {
                at.value(&c["value"])
            }
        });
        let label = at.string(&c["label"]);
        let problem = a2ui::failing(c, at);
        let edit = {
            let (skey, path) = (skey.clone(), path.clone());
            move |v: Value| Msg::Rich(Act::Edit(skey.clone(), path.clone(), v))
        };
        let field = |inner: El<'a>, label: &str, problem: Option<&str>| -> El<'a> {
            let mut col = column![].spacing(5).width(Length::Fill);
            if !label.is_empty() {
                col = col.push(txt(label.to_string(), 12.5, MUTED));
            }
            col = col.push(inner);
            if let Some(p) = problem {
                col = col.push(txt(p.to_string(), 11.5, AMBER));
            }
            col.into()
        };
        match kind {
            "Text" => {
                let t = at.string(if c["text"].is_null() { &c["content"] } else { &c["text"] });
                let variant = c["variant"].as_str().or_else(|| c["usageHint"].as_str()).unwrap_or("body");
                let t = t.trim_start_matches('#').trim_start().replace("**", "");
                if d.pressed {
                    return txt(t, 13.5, TEXT).into();
                }
                let heading = |size| words(t.clone(), size, TEXT).font(semi()).into();
                match variant {
                    "h1" => heading(24.0),
                    "h2" => heading(20.0),
                    "h3" => heading(17.0),
                    "h4" => heading(15.0),
                    "h5" => heading(13.5),
                    "caption" => words(t, 12.0, MUTED).into(),
                    _ => words(t, 14.5, TEXT).into(),
                }
            }
            "Icon" => icon(icon_name(&at.string(&c["name"])), 17.0, PRIMARY),
            "Divider" => {
                let f = theme::cur_fade();
                let line = move |_: &iced::Theme| container::Style {
                    background: Some(Background::Color(fa(f, alpha(Color::WHITE, 0.09)))),
                    ..Default::default()
                };
                if c["axis"] == "vertical" {
                    container(space()).width(1).height(22).style(line).into()
                } else {
                    container(space()).width(Length::Fill).height(1).style(line).into()
                }
            }
            "Card" => panel(
                match c["child"].as_str() {
                    Some(ch) => self.part(d, ch, scope, index, depth + 1),
                    None => {
                        column(self.children(d, c, scope, index, depth).into_iter().map(|x| x.0)).spacing(10).into()
                    }
                },
                alpha(Color::WHITE, 0.08),
            ),
            "Column" | "List" if !(kind == "List" && c["direction"] == "horizontal") => {
                let items = self.children(d, c, scope, index, depth);
                let style = if kind == "List" { c["listStyle"].as_str().unwrap_or("none") } else { "none" };
                let mut col = Column::new().spacing(10).width(Length::Fill);
                col = col.align_x(match c["align"].as_str() {
                    Some("center") => Alignment::Center,
                    Some("end") => Alignment::End,
                    _ => Alignment::Start,
                });
                for (i, (el, _)) in items.into_iter().enumerate() {
                    col = match style {
                        "ordered" => col.push(row![txt(format!("{}.", i + 1), 13.5, MUTED), el].spacing(8)),
                        "unordered" => col.push(row![txt("•", 13.5, MUTED), el].spacing(8)),
                        _ => col.push(el),
                    };
                }
                col.into()
            }
            "Row" | "List" => {
                let items = self.children(d, c, scope, index, depth);
                let justify = c["justify"].as_str().unwrap_or("start");
                let wide = |m: &Value| {
                    m["weight"].as_f64().is_some()
                        || matches!(
                            m["component"].as_str(),
                            Some(
                                "TextField" | "Slider" | "Column" | "Card" | "List" | "ChoicePicker" | "DateTimeInput"
                            )
                        )
                };
                let stretching = items.iter().any(|(_, m)| wide(m));
                let mut r = Row::new().spacing(10).align_y(match c["align"].as_str() {
                    Some("start") => Alignment::Start,
                    Some("end") => Alignment::End,
                    _ => Alignment::Center,
                });
                let edge = matches!(justify, "end" | "center" | "spaceAround" | "spaceEvenly");
                if edge && !stretching {
                    r = r.push(space().width(Length::Fill));
                }
                let n = items.len();
                for (i, (el, m)) in items.into_iter().enumerate() {
                    r =
                        if wide(&m) {
                            r.push(container(el).width(Length::FillPortion(
                                m["weight"].as_f64().unwrap_or(1.0).clamp(1.0, 100.0) as u16,
                            )))
                        } else {
                            r.push(el)
                        };
                    if !stretching && i + 1 < n && matches!(justify, "spaceBetween" | "spaceAround" | "spaceEvenly") {
                        r = r.push(space().width(Length::Fill));
                    }
                }
                if matches!(justify, "center" | "spaceAround" | "spaceEvenly") && !stretching {
                    r = r.push(space().width(Length::Fill));
                }
                if stretching || justify != "start" {
                    r.width(Length::Fill).into()
                } else {
                    r.wrap().into()
                }
            }
            "Tabs" => {
                let tabs = c["tabs"].as_array().cloned().unwrap_or_default();
                let on = if d.live { 0 } else { *self.rich.ui.tabs.get(&format!("{skey}:{id}")).unwrap_or(&0) }
                    .min(tabs.len().saturating_sub(1));
                let mut head = Row::new().spacing(4);
                for (i, t) in tabs.iter().enumerate() {
                    head = head.push(self.btn(
                        &format!("{hk}t{i}"),
                        None,
                        &at.string(&t["title"]),
                        Some(Msg::Rich(Act::Tab(skey.clone(), id.to_string(), i))),
                        Look::chip(i == on),
                        if i == on { TEXT } else { MUTED },
                    ));
                }
                let body = tabs
                    .get(on)
                    .and_then(|t| t["child"].as_str())
                    .map(|ch| self.part(d, ch, scope, index, depth + 1))
                    .unwrap_or_else(|| space().into());
                column![head.wrap(), body].spacing(12).into()
            }
            "Modal" => {
                let name = format!("{skey}:{id}{scope}");
                let open = self.rich.ui.open.contains(&name);
                let trigger = c["trigger"].as_str().unwrap_or("");
                let words =
                    d.s.parts
                        .get(trigger)
                        .and_then(|t| t["child"].as_str())
                        .and_then(|ch| d.s.parts.get(ch))
                        .map(|t| at.string(&t["text"]))
                        .filter(|w| !w.is_empty())
                        .unwrap_or_else(|| "Open".into());
                let mut col = column![self.btn(
                    &hk,
                    Some(if open { "down" } else { "right" }),
                    &words,
                    Some(Msg::Rich(Act::Modal(name))),
                    Look::tonal().p(pad(7.0, 14.0)),
                    TEXT
                )]
                .spacing(10);
                if open {
                    if let Some(ch) = c["content"].as_str() {
                        col = col.push(panel(self.part(d, ch, scope, index, depth + 1), alpha(PRIMARY, 0.3)));
                    }
                }
                col.into()
            }
            "Button" => {
                let primary = c["variant"] == "primary" || c["primary"] == true;
                let borderless = c["variant"] == "borderless";
                let fg = if primary {
                    ON_PRIMARY
                } else if borderless {
                    PRIMARY
                } else {
                    TEXT
                };
                let inner: El<'a> = match c["child"].as_str().and_then(|ch| d.s.parts.get(ch)) {
                    Some(t) if t["component"] == "Text" => bold(at.string(&t["text"]), 13.5, fg).into(),
                    Some(_) => {
                        let was = std::mem::replace(&mut d.pressed, true);
                        let inner = self.part(d, c["child"].as_str().unwrap_or(""), scope, index, depth + 1);
                        d.pressed = was;
                        inner
                    }
                    None => bold("OK", 13.5, fg).into(),
                };
                let a = &c["action"];
                let call = if a["functionCall"].is_object() { Some(&a["functionCall"]) } else { None };
                let msg = if d.live || problem.is_some() {
                    None
                } else {
                    match call {
                        Some(f) if f["@call"] == "openUrl" || f["call"] == "openUrl" => {
                            at.string(&f["args"]["url"]).parse().ok().map(Msg::Link)
                        }
                        Some(_) => None,
                        None => Some(Msg::Rich(Act::Press(skey.clone(), id.to_string(), scope.to_string(), index))),
                    }
                };
                let look = if primary {
                    Look::primary().p(pad(9.0, 18.0))
                } else if borderless {
                    Look::ghost().w(Length::Shrink).p(pad(7.0, 10.0))
                } else {
                    Look::tonal().p(pad(9.0, 16.0))
                };
                let button = self.tap(&hk, inner, msg, look);
                match problem {
                    Some(p) => column![button, txt(p, 11.5, AMBER)].spacing(4).into(),
                    None => button,
                }
            }
            "TextField" => {
                let variant = c["variant"].as_str().unwrap_or("shortText");
                let value = a2ui::text(&current);
                let hint = at.string(&c["placeholder"]);
                let number = variant == "number";
                let mut input = text_input(&hint, &value)
                    .padding(pad(10.0, 13.0))
                    .size(14)
                    .font(crate::ui::sans())
                    .style(theme::input_style)
                    .secure(variant == "obscured");
                if !d.live {
                    let edit = edit.clone();
                    input = input.on_input(move |s| {
                        edit(if number {
                            a2ui::number(&json!(s))
                                .filter(|_| !s.ends_with('.') && !s.ends_with('-'))
                                .map(|n| json!(n))
                                .unwrap_or(Value::String(s))
                        } else {
                            Value::String(s)
                        })
                    });
                }
                field(input.into(), &label, problem.as_deref().filter(|_| !value.is_empty()))
            }
            "DateTimeInput" => {
                let value = a2ui::text(&current);
                let hint = match (c["enableDate"].as_bool().unwrap_or(true), c["enableTime"] == true) {
                    (true, true) => "YYYY-MM-DD HH:MM",
                    (false, true) => "HH:MM",
                    _ => "YYYY-MM-DD",
                };
                let mut input = text_input(hint, &value)
                    .padding(pad(10.0, 13.0))
                    .size(14)
                    .font(crate::ui::sans())
                    .style(theme::input_style);
                if !d.live {
                    let edit = edit.clone();
                    input = input.on_input(move |s| edit(Value::String(s)));
                }
                field(input.into(), &label, problem.as_deref())
            }
            "CheckBox" => {
                let on = a2ui::truthy(&current);
                let mut b = checkbox(on).label(label.clone()).size(17).text_size(14).font(crate::ui::sans());
                if !d.live {
                    let edit = edit.clone();
                    b = b.on_toggle(move |v| edit(Value::Bool(v)));
                }
                field(b.into(), "", problem.as_deref())
            }
            "Slider" => {
                let (min, max) = (
                    a2ui::number(&at.value(&c["min"])).unwrap_or(0.0),
                    a2ui::number(&at.value(&c["max"])).unwrap_or(100.0),
                );
                let max = max.max(min + 1e-9);
                let now = a2ui::number(&current).unwrap_or(min).clamp(min, max);
                let whole = min.fract() == 0.0 && max.fract() == 0.0 && max - min >= 2.0;
                let step = a2ui::number(&c["step"]).filter(|s| *s > 0.0).unwrap_or(if whole {
                    1.0
                } else {
                    (max - min) / 100.0
                });
                let edit = edit.clone();
                let live = d.live;
                let bar = slider(min..=max, now, move |v| {
                    if live {
                        Msg::Noop
                    } else {
                        edit(if whole { json!(v.round() as i64) } else { json!((v * 1000.0).round() / 1000.0) })
                    }
                })
                .step(step);
                let shown = if whole { format!("{}", now.round()) } else { format!("{now:.2}") };
                field(
                    row![bar, txt(shown, 13.0, TEXT)].spacing(12).align_y(Alignment::Center).into(),
                    &label,
                    problem.as_deref(),
                )
            }
            "ChoicePicker" => {
                let many = c["variant"] == "multipleSelection";
                let picked: Vec<String> = match &current {
                    Value::Array(a) => a.iter().map(a2ui::text).collect(),
                    Value::Null => vec![],
                    v => vec![a2ui::text(v)],
                };
                let options = at.value(&c["options"]);
                let mut r = Row::new().spacing(6);
                for (i, o) in options.as_array().into_iter().flatten().take(60).enumerate() {
                    let value = o.get("value").map(a2ui::text).unwrap_or_else(|| a2ui::text(o));
                    let words = o.get("label").map(|l| at.string(l)).unwrap_or_else(|| value.clone());
                    let on = picked.contains(&value);
                    let next = if many {
                        let mut p = picked.clone();
                        if on {
                            p.retain(|v| v != &value);
                        } else {
                            p.push(value.clone());
                        }
                        json!(p)
                    } else {
                        json!([value])
                    };
                    let look = if on {
                        Look::chip(true)
                    } else {
                        Look {
                            line: alpha(Color::WHITE, 0.1),
                            line_hover: alpha(Color::WHITE, 0.2),
                            ..Look::chip(false)
                        }
                    };
                    r = r.push(self.btn(
                        &format!("{hk}o{i}"),
                        on.then_some("check"),
                        &words,
                        (!d.live).then(|| edit(next)),
                        look,
                        if on { TEXT } else { MUTED },
                    ));
                }
                field(r.wrap().into(), &label, problem.as_deref())
            }
            "Image" => {
                let url = at.string(&c["url"]);
                let size = match c["variant"].as_str() {
                    Some("icon") => 32.0,
                    Some("avatar") => 48.0,
                    Some("smallFeature") => 120.0,
                    Some("largeFeature" | "header") => 640.0,
                    _ => 320.0,
                };
                match self.rich.ui.images.get(&url) {
                    Some(Some(h)) => iced::widget::image(h.clone()).width(Length::Fixed(size)).into(),
                    Some(None) => txt("The picture could not be loaded.", 12.0, FAINT).into(),
                    None if url.starts_with("http") || url.starts_with("data:image/") => {
                        let host = url.split('/').nth(2).unwrap_or("this reply").to_string();
                        let words = if url.starts_with("data:") {
                            "Show picture".to_string()
                        } else {
                            format!("Load picture from {host}")
                        };
                        // nothing is fetched until asked: an address can carry data out with it
                        self.btn(
                            &hk,
                            Some("download"),
                            &words,
                            Some(Msg::Rich(Act::Image(url.clone()))),
                            Look::tonal().p(pad(7.0, 13.0)),
                            MUTED,
                        )
                    }
                    None => txt(at.string(&c["description"]), 12.0, FAINT).into(),
                }
            }
            "Video" | "AudioPlayer" => {
                let url = at.string(&c["url"]);
                let what = if kind == "Video" { "Play video in browser" } else { "Play audio in browser" };
                let words = Some(at.string(&c["description"])).filter(|w| !w.is_empty()).unwrap_or_else(|| what.into());
                self.btn(
                    &hk,
                    Some("play"),
                    &words,
                    url.parse().ok().map(Msg::Link),
                    Look::tonal().p(pad(8.0, 14.0)),
                    TEXT,
                )
            }
            "Mermaid" => {
                let source = at.string(&c["source"]);
                self.diagram(&source, true)
            }
            other => txt(format!("Unsupported component: {other}"), 12.0, AMBER).into(),
        }
    }

    pub(crate) fn rich_act(&mut self, a: Act) -> Task<Msg> {
        match a {
            Act::Drawn(k, r) => { self.rich.diagrams.insert(k, Some(r)); if self.follow { return self.scroll_end(); } }
            Act::Open(k) => self.rich.viewing = Some(k),
            Act::Close => self.rich.viewing = None,
            Act::Source(k) => { if !self.rich.source_shown.remove(&k) { self.rich.source_shown.insert(k); } }
            Act::Save(k, kind) => {
                let Some(Some(Ok(d))) = self.rich.diagrams.get(&k) else { return Task::none() };
                let from = if kind == "svg" { d.svg.clone() } else { d.png.clone() };
                return Task::perform(async move {
                    let Some(to) = rfd::AsyncFileDialog::new().set_title("Save diagram").set_file_name(format!("diagram.{kind}")).add_filter(kind.to_uppercase(), &[kind]).save_file().await else { return Ok(None) };
                    std::fs::copy(&from, to.path()).map(|_| Some(to.file_name())).map_err(|e| e.to_string())
                }, |r| Msg::Rich(Act::Saved(r)));
            }
            Act::Saved(Ok(Some(name))) => self.toast(format!("Saved {name}"), false),
            Act::Saved(Ok(None)) => {}
            Act::Saved(Err(e)) => self.toast(format!("Could not save: {e}"), true),
            Act::Fix(source, error) => return self.send_text(&format!("That Mermaid diagram failed to draw. Error:\n{error}\n\nSource:\n```\n{source}\n```\nReply with a corrected ```mermaid block.")),
            Act::Edit(skey, path, v) => {
                self.rich.ui.edits.entry(skey).or_default().insert(path, v);
                self.save_ui();
                self.rich.want_in(false);
            }
            Act::Tab(skey, id, i) => { self.rich.ui.tabs.insert(format!("{skey}:{id}"), i); }
            Act::Modal(name) => { if !self.rich.ui.open.remove(&name) { self.rich.ui.open.insert(name); } }
            Act::Press(skey, id, scope, index) => {
                let Some(s) = self.rich.ui.get(&skey) else { return Task::none() };
                let Some(m) = a2ui::action_message(s, &self.rich.ui.data(s), &id, &scope, index) else { return Task::none() };
                if self.working() { self.toast("Wait for the reply to finish, then press it again.", true); return Task::none(); }
                return self.send_text(&format!("{}{m}{}", a2ui::ACTION_OPEN, a2ui::ACTION_CLOSE));
            }
            Act::Image(url) => {
                if let Some(data) = url.strip_prefix("data:") {
                    use base64::Engine;
                    let bytes = data.split_once(";base64,").and_then(|(_, b)| base64::engine::general_purpose::STANDARD.decode(b.trim()).ok());
                    self.rich.ui.images.insert(url, bytes.map(iced::widget::image::Handle::from_bytes));
                } else {
                    let u = url.clone();
                    return Task::perform(async move {
                        let r = crate::llm::http().get(&u).timeout(std::time::Duration::from_secs(20)).send().await.ok()?;
                        if r.content_length().is_some_and(|n| n > 12_000_000) || !r.status().is_success() { return None; }
                        r.bytes().await.ok().filter(|b| b.len() <= 12_000_000).map(|b| b.to_vec())
                    }, move |b| Msg::Rich(Act::Fetched(url.clone(), b)));
                }
            }
            Act::Fetched(url, bytes) => { self.rich.ui.images.insert(url, bytes.map(iced::widget::image::Handle::from_bytes)); }
        }
        Task::none()
    }

    /// Drawings asked for since the last look, made away from the UI thread.
    pub fn take_diagrams(&mut self) -> Task<Msg> {
        let want = std::mem::take(&mut self.rich.want);
        Task::batch(
            want.into_iter().map(|(k, source)| {
                Task::perform(mermaid::render(source), move |r| Msg::Rich(Act::Drawn(k.clone(), r)))
            }),
        )
    }

    fn save_ui(&self) {
        let Some(c) = &self.cur else { return };
        // what was typed into a password box is not written to disk
        let secret: HashSet<String> = self
            .rich
            .ui
            .surfaces
            .iter()
            .flat_map(|s| {
                s.parts.values().filter(|p| p["variant"] == "obscured").filter_map(|p| {
                    a2ui::bound(&p["value"])
                        .map(|b| a2ui::absolute(b, ""))
                        .or_else(|| p["id"].as_str().map(|i| format!("/_ui/{i}")))
                })
            })
            .collect();
        let kept: std::collections::BTreeMap<_, std::collections::BTreeMap<_, _>> = self
            .rich
            .ui
            .edits
            .iter()
            .map(|(k, m)| {
                (
                    k.clone(),
                    m.iter().filter(|(p, _)| !secret.contains(*p)).map(|(p, v)| (p.clone(), v.clone())).collect(),
                )
            })
            .collect();
        self.store.kv_set(&format!("ui:{c}"), &serde_json::to_string(&kept).unwrap_or_default());
    }
    /// The open chat's surfaces, rebuilt from its replies, with what the user had entered.
    pub(crate) fn load_ui(&mut self, conv: &str) {
        self.rich.ui.edits =
            self.store.kv_get(&format!("ui:{conv}")).and_then(|j| serde_json::from_str(&j).ok()).unwrap_or_default();
    }
}
