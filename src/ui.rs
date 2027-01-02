//! Core view primitives, the floating island, Spaces board and Chat.
use crate::app::*;
use crate::icons::icon;
use crate::menu::{ctx, Editor, Target};
use crate::store::Approval;
use crate::theme::{self, *};
use crate::tools;
use iced::font::Weight;
use iced::widget::text_editor::{Binding, Status as EdStatus};
use iced::widget::{
    column, container, mouse_area, responsive, row, scrollable, space, stack, text, text_editor, Column, Text,
};
use iced::{mouse, Alignment, Background, Border, Color, Element, Font, Length, Padding};
use std::time::Instant;

pub type El<'a> = Element<'a, Msg>;
pub const COMPOSER_W: f32 = 780.0;
pub const THREAD_W: f32 = 940.0;
const TITLE_H: f32 = 40.0;
const TITLE_GAP: f32 = 30.0;
/// The assistant's window title and suggestions, under its greeting.
const CONTEXT_H: f32 = 70.0;

pub fn sans() -> Font {
    Font::with_name("Segoe UI")
}
pub fn semi() -> Font {
    Font { weight: Weight::Semibold, ..Font::with_name("Segoe UI") }
}
/// Words that can be dragged over and copied, for what is said in a chat.
pub fn words<'a>(s: impl Into<String>, size: f32, c: Color) -> iced_selection::Text<'a> {
    let c = theme::fade(c);
    iced_selection::text(s.into())
        .size(size)
        .font(sans())
        .style(move |_: &iced::Theme| iced_selection::text::Style { color: Some(c), selection: theme::SELECTED })
}
pub fn txt<'a>(s: impl Into<String>, size: f32, c: Color) -> Text<'a> {
    text(s.into()).size(size).font(sans()).color(theme::fade(c))
}
pub fn bold<'a>(s: impl Into<String>, size: f32, c: Color) -> Text<'a> {
    text(s.into()).size(size).font(semi()).color(theme::fade(c))
}
pub fn pad(v: f32, h: f32) -> Padding {
    Padding::from([v, h])
}
pub fn gap<'a>(w: f32, h: f32) -> El<'a> {
    space().width(Length::Fixed(w)).height(Length::Fixed(h)).into()
}
pub fn fill<'a>() -> El<'a> {
    space().width(Length::Fill).into()
}

#[derive(Clone, Copy)]
pub struct Look {
    pub base: Color,
    pub hover: Color,
    pub line: Color,
    pub line_hover: Color,
    pub radius: f32,
    pub pad: Padding,
    pub width: Length,
}
impl Look {
    pub fn primary() -> Look {
        Look {
            base: PRIMARY,
            hover: hex(0xFFFFFF),
            line: Color::TRANSPARENT,
            line_hover: Color::TRANSPARENT,
            radius: 999.0,
            pad: pad(10.0, 20.0),
            width: Length::Shrink,
        }
    }
    pub fn tonal() -> Look {
        Look {
            base: alpha(theme::pick(SURFACE3, theme::hex(0x2E2E2E)), 0.55),
            hover: theme::pick(SURFACE3, theme::hex(0x2E2E2E)),
            line: Color::TRANSPARENT,
            line_hover: Color::TRANSPARENT,
            radius: 999.0,
            pad: pad(9.0, 16.0),
            width: Length::Shrink,
        }
    }
    pub fn ghost() -> Look {
        Look {
            base: alpha(theme::pick(SURFACE3, theme::hex(0x2E2E2E)), 0.0),
            hover: alpha(theme::pick(SURFACE3, theme::hex(0x2E2E2E)), 0.9),
            line: Color::TRANSPARENT,
            line_hover: Color::TRANSPARENT,
            radius: 12.0,
            pad: pad(8.0, 10.0),
            width: Length::Fill,
        }
    }
    pub fn chip(active: bool) -> Look {
        // quiet at rest: no box, no outline; a soft tint when selected, a soft wash on hover
        if active {
            Look {
                base: alpha(PRIMARY, 0.13),
                hover: alpha(PRIMARY, 0.18),
                line: Color::TRANSPARENT,
                line_hover: Color::TRANSPARENT,
                radius: 999.0,
                pad: pad(7.0, 14.0),
                width: Length::Shrink,
            }
        } else {
            Look {
                base: alpha(theme::pick(SURFACE3, theme::hex(0x2E2E2E)), 0.0),
                hover: alpha(theme::pick(SURFACE3, theme::hex(0x2E2E2E)), 0.7),
                line: Color::TRANSPARENT,
                line_hover: Color::TRANSPARENT,
                radius: 999.0,
                pad: pad(7.0, 14.0),
                width: Length::Shrink,
            }
        }
    }
    pub fn danger() -> Look {
        Look {
            base: alpha(RED, 0.0),
            hover: alpha(RED, 0.16),
            line: Color::TRANSPARENT,
            line_hover: Color::TRANSPARENT,
            radius: 999.0,
            pad: pad(9.0, 16.0),
            width: Length::Shrink,
        }
    }
    pub fn icon_btn() -> Look {
        Look {
            base: alpha(SURFACE3, 0.0),
            hover: SURFACE3,
            line: Color::TRANSPARENT,
            line_hover: Color::TRANSPARENT,
            radius: 999.0,
            pad: pad(8.0, 8.0),
            width: Length::Shrink,
        }
    }
    pub fn w(mut self, w: Length) -> Look {
        self.width = w;
        self
    }
    pub fn p(mut self, p: Padding) -> Look {
        self.pad = p;
        self
    }
    pub fn r(mut self, r: f32) -> Look {
        self.radius = r;
        self
    }
}

/// The message box, so it can be given the keyboard back.
pub const COMPOSER: &str = "composer";

impl App {
    /// Hover-animated tappable surface: the primitive every button/chip/card is built from.
    pub fn tap<'a>(&self, key: &str, content: impl Into<El<'a>>, msg: Option<Msg>, look: Look) -> El<'a> {
        let t = self.anims.get(&format!("h:{key}"));
        let f = theme::cur_fade();
        let enabled = msg.is_some();
        let (bg, line) = (
            lerp(look.base, look.hover, if enabled { t } else { 0.0 }),
            lerp(look.line, look.line_hover, if enabled { t } else { 0.0 }),
        );
        let c =
            container(content.into()).padding(look.pad).width(look.width).align_y(Alignment::Center).style(move |_| {
                container::Style {
                    background: Some(Background::Color(fa(f, if enabled { bg } else { alpha(bg, bg.a * 0.5) }))),
                    border: Border { color: fa(f, line), width: 1.0, radius: look.radius.into() },
                    ..Default::default()
                }
            });
        let mut m = mouse_area(c)
            .on_enter(Msg::Hover(key.to_string()))
            .on_exit(Msg::Unhover(key.to_string()))
            .interaction(if enabled { mouse::Interaction::Pointer } else { mouse::Interaction::NotAllowed });
        if let Some(msg) = msg {
            m = m.on_press(msg);
        }
        m.into()
    }
    pub fn btn<'a>(
        &self,
        key: &str,
        ic: Option<&'static str>,
        label: &str,
        msg: Option<Msg>,
        look: Look,
        fg: Color,
    ) -> El<'a> {
        let mut r = row![].spacing(8).align_y(Alignment::Center);
        if let Some(i) = ic {
            r = r.push(icon(i, 16.0, fg));
        }
        r = r.push(bold(label, 14.0, fg));
        self.tap(key, r, msg, look)
    }
    pub fn icon_btn<'a>(&self, key: &str, ic: &'static str, msg: Option<Msg>, color: Color) -> El<'a> {
        self.tap(key, icon(ic, 17.0, color), msg, Look::icon_btn())
    }
    pub fn switch<'a>(&self, key: &str, on: bool, msg: Option<Msg>) -> El<'a> {
        let t = if self.anims.has(&format!("tg:{key}")) {
            self.anims.get(&format!("tg:{key}"))
        } else if on {
            1.0
        } else {
            0.0
        }
        .clamp(0.0, 1.0);
        let f = theme::cur_fade();
        let track = lerp(SURFACE3, PRIMARY, t);
        let knob = lerp(MUTED, ON_PRIMARY, t);
        let l = (t * 100.0) as u16 + 1;
        let r = ((1.0 - t) * 100.0) as u16 + 1;
        let inner = row![
            space().width(Length::FillPortion(l)),
            container(space()).width(18).height(18).style(move |_| container::Style {
                background: Some(Background::Color(fa(f, knob))),
                border: Border { radius: 9.0.into(), ..Default::default() },
                ..Default::default()
            }),
            space().width(Length::FillPortion(r))
        ]
        .align_y(Alignment::Center);
        let c = container(inner).width(42).height(24).padding(3).style(move |_| container::Style {
            background: Some(Background::Color(fa(f, track))),
            border: Border { radius: 12.0.into(), ..Default::default() },
            ..Default::default()
        });
        let mut m = mouse_area(c).interaction(mouse::Interaction::Pointer);
        if let Some(msg) = msg {
            m = m.on_press(msg);
        }
        m.into()
    }
    pub fn bar<'a>(&self, frac: f32, color: Color, h: f32) -> El<'a> {
        let f = theme::cur_fade();
        let p = (frac.clamp(0.0, 1.0) * 1000.0) as u16;
        let seg = |c: Color| {
            container(space()).height(h).style(move |_| container::Style {
                background: Some(Background::Color(fa(f, c))),
                border: Border { radius: (h / 2.0).into(), ..Default::default() },
                ..Default::default()
            })
        };
        container(row![
            seg(color).width(Length::FillPortion(p.max(1))),
            space().width(Length::FillPortion(1000 - p.min(999)))
        ])
        .width(Length::Fill)
        .height(h)
        .style(move |_| container::Style {
            background: Some(Background::Color(fa(f, SURFACE3))),
            border: Border { radius: (h / 2.0).into(), ..Default::default() },
            ..Default::default()
        })
        .into()
    }

    // ------------------------------------------------------------------ shell
    /// What a window shows: the floating one is the highlight panel or the assistant.
    pub fn view_for(&self, id: iced::window::Id) -> El<'_> {
        match self.desk.float {
            Some((f, kind)) if f == id => {
                theme::set_fade(1.0);
                theme::set_in_panel(true);
                match kind {
                    crate::desk::float::Kind::Highlight => self.highlight_view(),
                    crate::desk::float::Kind::Assistant => self.assistant_view(),
                }
            }
            _ => self.view(),
        }
    }

    pub fn view(&self) -> El<'_> {
        let enter = self.anims.get("enter").clamp(0.0, 1.0);
        theme::set_fade(1.0);
        theme::set_in_panel(false);
        // pages are listed in the sidebar, so it shows there even if it was put away
        let side_t = if self.screen.has_pages() { 1.0 } else { self.anims.get("side").clamp(0.0, 1.0) };
        // the sidebar slides out past the left edge as a whole; nothing inside it re-flows
        let slid = iced::widget::pin(self.sidebar())
            .x(-crate::side::WIDTH * (1.0 - side_t))
            .width(Length::Fill)
            .height(Length::Fill);
        let sidebar = container(slid).width(Length::Fixed(crate::side::WIDTH * side_t)).clip(true).height(Length::Fill);
        theme::set_fade(enter);
        let slide = (1.0 - enter) * 14.0;
        let body = match self.screen {
            Screen::Board | Screen::Chat => self.chat(),
            Screen::Models => self.models(),
            Screen::Connect => self.connect_view(),
            Screen::Memory => self.memory_view(),
            Screen::Settings => self.settings_view(),
            Screen::Live => self.live_view(),
            Screen::Workspace => self.workspace_view(),
            Screen::Gallery | Screen::Studio => self.studio.view().map(Msg::Og),
        };
        let body =
            container(body).padding(Padding { top: slide, ..Padding::ZERO }).width(Length::Fill).height(Length::Fill);
        theme::set_fade(1.0);
        // a conversation has the window to itself
        let live = self.screen == Screen::Live;
        let side_t = if live { 0.0 } else { side_t };
        let sidebar: El<'_> = if live { gap(0.0, 0.0) } else { sidebar.into() };
        let top: El<'_> = if live { self.live_header() } else { self.topbar(crate::side::WIDTH * side_t) };
        let chat = matches!(self.screen, Screen::Chat | Screen::Board);
        let f = theme::cur_fade();
        let inside: El<'_> = if live { body.into() } else { column![self.panel_head(chat), body].into() };
        // the page floats as its own panel beside the sidebar
        let panel =
            container(inside).width(Length::Fill).height(Length::Fill).clip(true).style(move |_| container::Style {
                background: Some(Background::Color(fa(f, BG))),
                border: Border { color: fa(f, alpha(Color::WHITE, 0.05)), width: 1.0, radius: 16.0.into() },
                ..Default::default()
            });
        let panel = container(panel)
            .padding(Padding { top: 0.0, left: 10.0, right: 10.0, bottom: 10.0 })
            .width(Length::Fill)
            .height(Length::Fill);
        let main = container(column![top, panel]).width(Length::Fill).height(Length::Fill);
        let shell = container(row![sidebar, main]).width(Length::Fill).height(Length::Fill).clip(true).style(|_| {
            container::Style { background: Some(Background::Color(crate::side::BACK)), ..Default::default() }
        });
        let mut layers: Vec<El<'_>> = vec![shell.into()];
        if let Some(s) = self.sheet_layer() {
            layers.push(s);
        }
        // the name and the collapse button stay put above the sidebar
        if !live {
            layers.push(self.brand_layer());
        }
        if self.dl_panel && self.has_dl_history() && side_t > 0.5 {
            layers.push(self.dl_panel_layer());
        }
        if let Some((msg, err, _)) = &self.toast {
            let a = self.anims.get("toast").clamp(0.0, 1.0);
            let col = if *err { RED } else { TEAL };
            // a plain card in the bottom right corner: no ring, no shadow
            let t = container(
                row![icon(if *err { "x" } else { "check" }, 15.0, col), txt(msg.clone(), 13.0, TEXT)]
                    .spacing(10)
                    .align_y(Alignment::Center),
            )
            .padding(pad(11.0, 15.0))
            .max_width(420)
            .style(move |_| container::Style {
                background: Some(Background::Color(fa(a, hex(0x26262A)))),
                border: Border { radius: 10.0.into(), ..Default::default() },
                ..Default::default()
            });
            layers.push(
                container(t)
                    .align_right(Length::Fill)
                    .align_bottom(Length::Fill)
                    .padding(Padding { right: 22.0, bottom: 22.0 - 10.0 * (1.0 - a), ..Padding::ZERO })
                    .into(),
            );
        }
        if !self.maximized {
            layers.push(self.resize_edges());
        }
        if let Some(s) = self.setup_layer() {
            layers.push(s);
        }
        if let Some(p) = self.picker_layer() {
            layers.push(p);
        }
        if let Some(f) = self.flight_layer() {
            layers.push(f);
        }
        if let Some(j) = self.jobs_layer() {
            layers.push(j);
        }
        if let Some(v) = self.viewer_layer() {
            layers.push(v);
        }
        if let Some(p) = self.update_layer() {
            layers.push(p);
        }
        if let Some(n) = self.new_ws_layer() {
            layers.push(n);
        }
        if let Some(d) = self.dialog_layer() {
            layers.push(d);
        }
        if let Some(m) = self.menu_layer() {
            layers.push(m);
        }
        // anything with no menu of its own gets the general one
        if let Some((_, t)) = self.splash {
            layers.push(crate::art::splash(t));
        }
        ctx(Target::App, stack(layers))
    }

    fn resize_edges(&self) -> El<'_> {
        use iced::window::Direction as D;
        let h = |d: D, w: Length, hh: Length, it: mouse::Interaction| -> El<'_> {
            mouse_area(space().width(w).height(hh)).on_press(Msg::WinResize(d)).interaction(it).into()
        };
        let (c, e) = (Length::Fixed(10.0), Length::Fixed(5.0));
        column![
            row![
                h(D::NorthWest, c, c, mouse::Interaction::ResizingDiagonallyDown),
                h(D::North, Length::Fill, e, mouse::Interaction::ResizingVertically),
                h(D::NorthEast, c, c, mouse::Interaction::ResizingDiagonallyUp)
            ],
            row![
                h(D::West, e, Length::Fill, mouse::Interaction::ResizingHorizontally),
                space().width(Length::Fill),
                h(D::East, e, Length::Fill, mouse::Interaction::ResizingHorizontally)
            ]
            .height(Length::Fill),
            row![
                h(D::SouthWest, c, c, mouse::Interaction::ResizingDiagonallyUp),
                h(D::South, Length::Fill, e, mouse::Interaction::ResizingVertically),
                h(D::SouthEast, c, c, mouse::Interaction::ResizingDiagonallyDown)
            ],
        ]
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }

    /// (label, fraction, speed bytes/s, active, any-error) across the runtime install and model downloads.
    pub fn dl_summary(&self) -> (String, f32, f32, bool, bool) {
        let active: Vec<&Download> =
            self.downloads.iter().filter(|d| !d.finished && d.err.is_none() && !d.paused).collect();
        let eng_active: Vec<&crate::engine::Dl> =
            self.eng_dls.iter().filter(|d| !d.finished && d.failed.is_none()).collect();
        if !eng_active.is_empty() && active.is_empty() {
            // bytes and tuning work do not add up: count downloads while any is still arriving
            let arriving = eng_active.iter().any(|d| !d.tuning);
            let (done, total): (u64, u64) =
                eng_active.iter().filter(|d| d.tuning != arriving).fold((0, 0), |(a, b), d| (a + d.done, b + d.total));
            let speed: f32 = eng_active.iter().map(|d| d.speed as f32).sum();
            let label = if eng_active.len() == 1 {
                self.eng_recs
                    .iter()
                    .find(|r| r.id == eng_active[0].model)
                    .map(|r| format!("{} {}", r.name, r.variant))
                    .unwrap_or_else(|| "Model".into())
            } else {
                format!("{} downloads", eng_active.len())
            };
            return (label, if total > 0 { done as f32 / total as f32 } else { 0.0 }, speed, true, false);
        }
        let paused = self.downloads.iter().filter(|d| d.paused).count() + self.eng_paused.len();
        let errs = self.downloads.iter().any(|d| d.err.as_deref().map(|e| e != "Cancelled").unwrap_or(false))
            || matches!(&self.rt, RtState::Failed(e) if e != "Cancelled");
        if let RtState::Installing(_) = &self.rt {
            if active.is_empty() {
                return ("Setting up runtime".into(), self.rt_progress, 0.0, true, errs);
            }
        }
        if !active.is_empty() {
            let (done, total): (u64, u64) = active.iter().fold((0, 0), |(a, b), d| (a + d.done, b + d.total));
            let speed: f32 = active.iter().map(|d| d.speed).sum();
            let label = if active.len() == 1 {
                let (n, q) = crate::hf::pretty(&active[0].repo);
                if q.is_empty() {
                    format!("{} {}", n, active[0].quant)
                } else {
                    n
                }
            } else {
                format!("{} downloads", active.len())
            };
            return (label, if total > 0 { done as f32 / total as f32 } else { 0.0 }, speed, true, errs);
        }
        if paused > 0 {
            return (format!("{paused} paused"), 0.0, 0.0, false, errs);
        }
        (if errs { "Download problem".into() } else { "Downloads complete".into() }, 1.0, 0.0, false, errs)
    }

    /// Slim progress indicator pinned above the sidebar entries; hidden when there is no download history.
    pub(crate) fn dl_indicator(&self) -> Option<El<'_>> {
        if !self.has_dl_history() {
            return None;
        }
        let (label, frac, speed, active, errs) = self.dl_summary();
        let col = if errs {
            RED
        } else if active {
            PRIMARY
        } else {
            TEAL
        };
        let right: El<'_> = if active {
            txt(format!("{:.0}%", frac * 100.0), 11.5, MUTED).wrapping(iced::widget::text::Wrapping::None).into()
        } else {
            icon(if errs { "x" } else { "check" }, 13.0, col)
        };
        let name = container(txt(short(&label, 18), 12.5, TEXT).wrapping(iced::widget::text::Wrapping::None))
            .width(Length::Fill)
            .clip(true);
        let mut body = column![
            row![icon("download", 14.0, col), name, right].spacing(8).align_y(Alignment::Center),
            self.bar(if active { self.anims.get("dlbar").max(0.0) } else { frac }, col, 3.0)
        ]
        .spacing(8);
        if active && speed > 0.0 {
            body = body.push(txt(format!("{}/s", crate::hf::human(speed as u64)), 11.0, FAINT));
        }
        Some(self.tap(
            "dlind",
            body,
            Some(Msg::ToggleDlPanel),
            Look {
                base: alpha(SURFACE3, if self.dl_panel { 0.7 } else { 0.35 }),
                hover: alpha(SURFACE3, 0.7),
                line: Color::TRANSPARENT,
                line_hover: Color::TRANSPARENT,
                radius: 14.0,
                pad: pad(10.0, 12.0),
                width: Length::Fill,
            },
        ))
    }

    /// One flat entry of the downloads panel: title and actions, thin bar, status.
    fn dl_row<'a>(
        &self,
        title: String,
        status: String,
        status_col: Color,
        frac: f32,
        bar_col: Color,
        acts: Vec<El<'a>>,
    ) -> El<'a> {
        let name = container(txt(short(&title, 34), 13.5, TEXT).wrapping(iced::widget::text::Wrapping::None))
            .width(Length::Fill)
            .clip(true);
        let mut top = row![name].spacing(2).align_y(Alignment::Center).height(28);
        for a in acts {
            top = top.push(a);
        }
        column![top, self.bar(frac, bar_col, 3.0), txt(short(&status, 64), 11.5, status_col)].spacing(6).into()
    }

    fn dl_act<'a>(&self, key: &str, ic: &'static str, msg: Msg) -> El<'a> {
        self.tap(key, icon(ic, 13.0, MUTED), Some(msg), Look { pad: pad(7.0, 7.0), ..Look::icon_btn() })
    }

    /// Detail panel that pops out beside the sidebar.
    fn dl_panel_layer(&self) -> El<'_> {
        use iced::alignment::{Horizontal, Vertical};
        let a = self.anims.get("dlpop").clamp(0.0, 1.0);
        theme::set_fade(a);
        let mut rows: Column<'_, Msg> = column![].spacing(16);
        let clear = self.tap(
            "dl-clear",
            txt("Clear", 12.0, MUTED),
            Some(Msg::ClearDlHistory),
            Look { pad: pad(4.0, 10.0), ..Look::icon_btn() },
        );
        let head = row![bold("Downloads", 14.0, TEXT), fill(), clear].align_y(Alignment::Center);
        // the runtime only needs a row while it is being set up or has failed
        match &self.rt {
            RtState::Installing(st) => {
                rows = rows.push(self.dl_row(
                    "Model runtime".into(),
                    st.clone(),
                    MUTED,
                    self.anims.get("rt"),
                    PRIMARY,
                    vec![self.dl_act("rt-cancel", "x", Msg::RtCancel)],
                ))
            }
            RtState::Failed(e) => {
                rows = rows.push(self.dl_row(
                    "Model runtime".into(),
                    e.clone(),
                    RED,
                    self.anims.get("rt"),
                    RED,
                    vec![self.dl_act("rt-retry", "refresh", Msg::RtRetry)],
                ))
            }
            _ => {}
        }
        for d in self.downloads.iter().rev() {
            let (n, _) = crate::hf::pretty(&d.repo);
            let title = if d.quant.is_empty() { n } else { format!("{n} · {}", d.quant) };
            let frac = if d.total > 0 { d.done as f32 / d.total as f32 } else { 0.0 };
            let eta = d.eta();
            let (status, col): (String, Color) = if let Some(e) = &d.err {
                (e.clone(), if e == "Cancelled" { FAINT } else { RED })
            } else if d.finished {
                (format!("Done · {}", crate::hf::human(d.total)), FAINT)
            } else if d.paused {
                (format!("Paused · {} of {}", crate::hf::human(d.done), crate::hf::human(d.total)), AMBER)
            } else {
                (
                    format!(
                        "{} of {}{}{}",
                        crate::hf::human(d.done),
                        crate::hf::human(d.total),
                        if d.speed > 0.0 {
                            format!(" · {}/s", crate::hf::human(d.speed as u64))
                        } else {
                            String::new()
                        },
                        eta
                    ),
                    MUTED,
                )
            };
            let mut acts = vec![];
            if !d.finished && d.err.is_none() {
                acts.push(if d.paused {
                    self.dl_act(&format!("dlr{}", d.key), "play", Msg::DlResume(d.key.clone()))
                } else {
                    self.dl_act(&format!("dlp{}", d.key), "pause", Msg::DlPause(d.key.clone()))
                });
                acts.push(self.dl_act(&format!("dlx{}", d.key), "x", Msg::DlCancel(d.key.clone())));
            }
            let barcol = if d.err.is_some() {
                if d.err.as_deref() == Some("Cancelled") {
                    SURFACE3
                } else {
                    RED
                }
            } else if d.finished {
                TEAL
            } else if d.paused {
                AMBER
            } else {
                PRIMARY
            };
            rows = rows.push(ctx(
                Target::Download(d.key.clone()),
                self.dl_row(title, status, col, if d.finished { 1.0 } else { frac }, barcol, acts),
            ));
        }
        for p in &self.eng_paused {
            let frac = if p.total > 0 { p.done as f32 / p.total as f32 } else { 0.0 };
            let acts = vec![
                self.dl_act(&format!("epr{}", p.model), "play", Msg::EngDlResume(p.model.clone())),
                self.dl_act(&format!("epx{}", p.model), "x", Msg::EngDlDiscard(p.model.clone())),
            ];
            rows = rows.push(ctx(
                Target::EngPaused(p.model.clone()),
                self.dl_row(
                    p.name.clone(),
                    format!("Paused · {} of {}", crate::hf::human(p.done), crate::hf::human(p.total)),
                    AMBER,
                    frac,
                    AMBER,
                    acts,
                ),
            ));
        }
        for d in self.eng_dls.iter().rev() {
            let name = self
                .eng_recs
                .iter()
                .find(|r| r.id == d.model)
                .map(|r| format!("{} {}", r.name, r.variant))
                .unwrap_or_else(|| "Model".into());
            let frac = if d.total > 0 { d.done as f32 / d.total as f32 } else { 0.0 };
            let (status, col): (String, Color) = if d.tuning && !d.finished {
                (if d.total > 0 { format!("{} · {:.0}%", d.stage, frac * 100.0) } else { d.stage.clone() }, MUTED)
            } else if let Some(e) = &d.failed {
                (e.clone(), RED)
            } else if d.finished {
                (if d.total > 0 { format!("Done · {}", crate::hf::human(d.total)) } else { "Done".into() }, FAINT)
            } else {
                (
                    format!(
                        "{} of {}{}",
                        crate::hf::human(d.done),
                        crate::hf::human(d.total),
                        if d.speed > 0 { format!(" · {}/s", crate::hf::human(d.speed)) } else { String::new() }
                    ),
                    MUTED,
                )
            };
            let mut acts = vec![];
            if !d.finished && d.failed.is_none() {
                if !d.tuning {
                    acts.push(self.dl_act(&format!("edp{}", d.id), "pause", Msg::EngDlPause(d.id.clone())));
                }
                acts.push(self.dl_act(&format!("edx{}", d.id), "x", Msg::EngDlCancel(d.id.clone())));
            }
            let bc = if d.failed.is_some() {
                RED
            } else if d.finished {
                TEAL
            } else {
                PRIMARY
            };
            rows = rows.push(ctx(
                Target::EngDownload(d.id.clone()),
                self.dl_row(name, status, col, if d.finished { 1.0 } else { frac }, bc, acts),
            ));
        }
        let card = container(
            column![
                head,
                scrollable(container(rows).padding(Padding { right: 6.0, ..Padding::ZERO }))
                    .style(theme::scroll_style)
                    .height(Length::Shrink)
            ]
            .spacing(14),
        )
        .padding(16)
        .width(Length::Fixed(330.0))
        .max_height(460)
        .style(theme::floating(hex(0x222226), 18.0));
        theme::set_fade(1.0);
        let placed = container(card)
            .width(Length::Fill)
            .height(Length::Fill)
            .align_x(Horizontal::Left)
            .align_y(Vertical::Bottom)
            .padding(Padding { left: crate::side::WIDTH + 8.0 + (1.0 - a) * -8.0, bottom: 70.0, top: 0.0, right: 0.0 });
        let scrim =
            mouse_area(container(space()).width(Length::Fill).height(Length::Fill)).on_press(Msg::ToggleDlPanel);
        stack![scrim, placed].into()
    }

    /// The strip above the panel: somewhere to drag the window by, and the window's own buttons.
    /// `side` is the width of the sidebar, which this bar starts after.
    fn topbar(&self, side: f32) -> El<'_> {
        // the meters sit at the middle of the window, though this bar only starts where the sidebar
        // ends; a narrow window has them wherever there is room
        let left = iced::widget::responsive(move |room| {
            const BUTTONS: f32 = 3.0 * 46.0;
            /// about what the four meters take
            const METERS: f32 = 570.0;
            let window = side + room.width + BUTTONS;
            let off = side - BUTTONS;
            // the mark and name are drawn over this bar's left end while the sidebar is away
            let brand = (crate::side::WIDTH - side).max(0.0);
            let (mut before, mut after) = ((-off).max(0.0), off.max(0.0));
            if window / 2.0 - METERS / 2.0 - side < brand || room.width - off.abs() < METERS {
                (before, after) = (brand, 0.0);
            }
            let meters = container(self.monitor_strip().unwrap_or_else(|| space().into()))
                .padding(Padding { left: before, right: after, ..Padding::ZERO })
                .center_x(Length::Fill)
                .center_y(48)
                .clip(true);
            mouse_area(meters).on_press(Msg::WinDrag).on_double_click(Msg::WinMax).into()
        })
        .height(48);
        row![left, self.window_controls()].align_y(Alignment::Start).width(Length::Fill).into()
    }

    /// The mark, name, version and collapse button, over the top left corner.
    fn brand_layer(&self) -> El<'_> {
        // wide enough for the mark, name and version, so the button never crowds them
        const NAME: f32 = 159.0;
        let name = mouse_area(container(self.brand()).width(Length::Fixed(NAME)).center_y(48))
            .on_press(Msg::WinDrag)
            .on_double_click(Msg::WinMax);
        let mut r = row![name].align_y(Alignment::Center);
        // a screen with pages has its own way back, and nothing to collapse
        if !self.screen.has_pages() {
            r = r.push(self.icon_btn(
                "sb-toggle",
                "panel",
                Some(Msg::ToggleSidebar),
                MUTED,
            ));
        }
        container(r).padding(Padding { left: 20.0, ..Padding::ZERO }).into()
    }

    /// The top of the panel: the model in use on the left, the chat's tools on the right.
    fn panel_head(&self, chat: bool) -> El<'_> {
        let mut r = row![].spacing(8).align_y(Alignment::Center);
        if chat {
            r = r.push(self.model_chip());
            if !self.messages.is_empty() {
                r = r.push(txt(short(&self.cur_conv().map(|c| c.title.clone()).unwrap_or_default(), 44), 12.5, FAINT));
            }
            r = r.push(fill());
            if let Some(chip) = self.git_chip() {
                r = r.push(chip);
            }
            if !self.messages.is_empty() {
                r = r.push(self.icon_btn("tb-flight", "route", Some(Msg::Feat(crate::feat::Act::Flight)), MUTED));
            }
            r = r.push(self.icon_btn(
                "tb-jobs",
                "clock",
                Some(Msg::Feat(crate::feat::Act::Jobs(true))),
                if self.feat.jobs.iter().any(|j| j.enabled) { TEAL } else { MUTED },
            ));
            if let Some(w) = self.cur_ws() {
                r = r.push(self.icon_btn(
                    "tb-ws",
                    "sliders",
                    Some(Msg::Side(crate::side::Act::Settings(w.id.clone()))),
                    MUTED,
                ));
            }
        } else {
            r = r
                .push(icon(self.screen.icon(), 15.0, MUTED))
                .push(bold(self.screen.label(), 13.5, TEXT))
                .push(fill())
                .push(self.icon_btn("tb-close", "x", Some(Msg::Go(Screen::Chat)), MUTED));
        }
        container(r)
            .padding(Padding { top: 8.0, left: 12.0, right: 12.0, bottom: 0.0 })
            .height(46)
            .width(Length::Fill)
            .into()
    }

    pub(crate) fn model_chip(&self) -> El<'_> {
        let (on, mname) = match &self.server {
            Server::On { model, .. } => (
                Some(true),
                if self.settings.active_remote.is_some() { model.clone() } else { crate::hf::pretty(model).0 },
            ),
            Server::Starting(m) => (None, format!("Loading {}", crate::hf::pretty(m).0)),
            _ => (
                Some(false),
                match (&self.settings.active_model, &self.settings.active_remote) {
                    (_, Some((e, id))) if e == crate::engine::ENGINE_ID => self.eng_name(id),
                    (Some(path), _) => crate::hf::pretty(path).0,
                    _ => "Select Model".into(),
                },
            ),
        };
        let mut r = row![txt(short(&mname, 34), 13.0, if on == Some(true) { TEXT } else { MUTED })]
            .spacing(8)
            .align_y(Alignment::Center);
        if on == Some(true) {
            r = r.push(txt("On", 12.0, TEAL));
        } else if on.is_none() {
            r = r.push(txt("…", 12.0, AMBER));
        }
        r = r.push(icon("down", 11.0, FAINT));
        self.tap(
            "mchip",
            r,
            Some(Msg::OpenPop(Pop::Model)),
            Look {
                base: alpha(SURFACE3, if self.pop == Some(Pop::Model) { 0.9 } else { 0.0 }),
                hover: alpha(SURFACE3, 0.8),
                line: Color::TRANSPARENT,
                line_hover: Color::TRANSPARENT,
                radius: 999.0,
                pad: pad(6.0, 11.0),
                width: Length::Shrink,
            },
        )
    }

    pub(crate) fn window_controls(&self) -> El<'_> {
        let ctl = |key: &str, ic: &'static str, msg: Msg, danger: bool| {
            let glyph = container(icon(ic, 10.0, hex(0xC8C8CE))).width(46).height(34).center_x(46).center_y(34);
            self.tap(
                key,
                glyph,
                Some(msg),
                Look {
                    base: alpha(Color::WHITE, 0.0),
                    hover: if danger { hex(0xE81123) } else { alpha(Color::WHITE, 0.09) },
                    line: Color::TRANSPARENT,
                    line_hover: Color::TRANSPARENT,
                    radius: 0.0,
                    pad: pad(0.0, 0.0),
                    width: Length::Shrink,
                },
            )
        };
        row![
            ctl("w-min", "win-min", Msg::WinMin, false),
            ctl("w-max", if self.maximized { "win-restore" } else { "win-max" }, Msg::WinMax, false),
            ctl("w-close", "win-close", Msg::CloseRequested, true)
        ]
        .into()
    }

    // ------------------------------------------------------------------ chat
    /// Shown above the composer while a model is being loaded.
    fn model_loading_strip(&self) -> Option<El<'_>> {
        let name = match &self.server {
            Server::Starting(m) => Some(crate::hf::pretty(m).0),
            _ => self.eng_loading.as_ref().map(|m| self.eng_name(m)),
        }?;
        Some(
            container(
                row![
                    self.spinner(26.0),
                    column![
                        txt(format!("Loading {}{}", short(&name, 40), self.dots()), 13.5, TEXT),
                        txt("Moving the model onto your GPU. Your message sends as soon as it is ready.", 12.0, FAINT)
                    ]
                    .spacing(2)
                ]
                .spacing(12)
                .align_y(Alignment::Center),
            )
            .padding(pad(8.0, 18.0))
            .width(Length::Fill)
            .center_x(Length::Fill)
            .into(),
        )
    }

    /// The reply as it is being written.
    pub(crate) fn streaming_reply<'a>(&'a self, l: &'a crate::app::Live) -> Column<'a, Msg> {
        let (t2, vis) = crate::llm::split_think(&l.text);
        let think_all = if l.think.is_empty() {
            t2
        } else if t2.is_empty() {
            l.think.clone()
        } else {
            format!("{}\n{}", l.think, t2)
        };
        let mut b: Column<'_, Msg> = column![].spacing(8);
        if !think_all.is_empty() {
            let answering = !vis.is_empty();
            let open = self.think_choice.unwrap_or(!answering);
            let secs = l.think_t0.map(|t| (l.think_end.unwrap_or_else(Instant::now) - t).as_secs_f32()).unwrap_or(0.0);
            let label = if answering { format!("Thought for {}", fmt_secs(secs)) } else { "Thinking".to_string() };
            b = b.push(self.think_header("think-live", -1, open, &label, !answering));
            if open {
                b = b.push(self.think_body(&l.think_md, true));
            }
        }
        if !l.segs.is_empty() {
            b = self.reply_body(b, &l.segs, -1, true);
        } else if think_all.is_empty() && l.calls.is_empty() {
            let status = match self.prefill {
                Some((d, t, c)) if t > 0 && d < t => {
                    let skipped = if c > 0 { format!(" · {} cached", fmt_n(c as usize)) } else { String::new() };
                    format!("Reading prompt {:.0}%{skipped}{}", (d as f32 / t as f32 * 100.0).min(100.0), self.dots())
                }
                _ => "Thinking".to_string(),
            };
            b = b.push(
                row![self.brain(true), txt(status, 13.0, MUTED)].spacing(7).align_y(Alignment::Center).padding(pad(4.0, 8.0)),
            );
        }
        let mut counts = self.in_flight.iter();
        for (i, c) in l.calls.iter().enumerate() {
            let changes = matches!(c.name.as_str(), "write_file" | "edit_file")
                .then(|| counts.next())
                .flatten()
                .map(|d| self.diff_chip(d.0, d.1, 12.5));
            b = b.push(crate::livecall::card(
                c,
                changes,
                (i + 1 == l.calls.len() && !c.closed).then(|| self.spinner(13.0)),
            ));
        }
        if let Some((p, c)) = self.cache_last.filter(|(p, _)| *p > 0 && l.first.is_some()) {
            b = b.push(txt(cache_line(p, c), 12.0, FAINT));
        }
        b
    }

    pub fn chat(&self) -> El<'_> {
        let empty = self.messages.is_empty() && self.live.is_none();
        let main: El<'_> = if empty {
            self.hero()
        } else {
            {
                let mut c: Column<'_, Msg> =
                    column![stack![self.thread(), self.scrubber()].width(Length::Fill).height(Length::Fill)];
                if let Some(l) = self.model_loading_strip() {
                    c = c.push(l);
                }
                c.push(self.composer_block()).width(Length::Fill).height(Length::Fill).into()
            }
        };
        let base = container(main).width(Length::Fill).height(Length::Fill);
        // Always the same two layers: changing the shape of the tree would reset the composer and drop its focus.
        let over: El<'_> = match self.pop {
            Some(p) => responsive(move |size| self.pop_layer(p, size)).into(),
            None if !self.slash_items().is_empty() => responsive(move |size| self.slash_layer(size)).into(),
            None => space().into(),
        };
        stack![base, over].into()
    }

    fn slash_layer(&self, size: iced::Size) -> El<'_> {
        let w = size.width;
        let cardw = (w - 48.0).clamp(300.0, COMPOSER_W);
        let bottom = (size.height - self.composer_top(size) + 8.0).max(4.0);
        container(container(self.slash_panel(self.slash_items())).width(Length::Fixed(cardw)))
            .width(Length::Fill)
            .height(Length::Fill)
            .center_x(Length::Fill)
            .align_y(iced::alignment::Vertical::Bottom)
            .padding(Padding { bottom, ..Padding::ZERO })
            .into()
    }

    /// Where the composer (with whatever is docked on it) begins, measured from the top of the chat pane.
    fn composer_top(&self, size: iced::Size) -> f32 {
        let h = size.height;
        let empty = self.messages.is_empty() && self.live.is_none();
        let lines = self.composer.line_count().max(1) as f32;
        let card_h = 14.0
            + (lines * 22.0 + 16.0).clamp(52.0, 200.0)
            + 8.0
            + 38.0
            + 12.0
            + (self.attachments.len() as f32 / 9.0).ceil() * 84.0;
        // beside the composer it takes no height of its own
        let todo = if !self.todos_showing() || self.side_layout(size.width).is_some() {
            0.0
        } else if self.todos_folded {
            58.0
        } else {
            (58.0 + 22.0 * self.todos.len() as f32).min(238.0)
        };
        let changes = match self.docked_rewind() {
            Some(_) if self.side_layout(size.width).is_none() => 62.0,
            _ => 0.0,
        };
        let dock = todo + changes + if self.pending.is_some() { 66.0 } else { 0.0 };
        if empty {
            let extra = if self.assistant_knows() { CONTEXT_H } else { 0.0 };
            let free = (h - TITLE_H - extra - TITLE_GAP - card_h - dock - 20.0).max(0.0);
            free * 0.42 + TITLE_H + extra + TITLE_GAP + 10.0 + dock
        } else {
            h - 10.0 - card_h - dock
        }
    }

    /// Popover anchored directly above the composer button that opened it.
    fn pop_layer(&self, p: Pop, size: iced::Size) -> El<'_> {
        use iced::alignment::{Horizontal, Vertical};
        let a = self.anims.get("pop").clamp(0.0, 1.0);
        theme::set_fade(a);
        let (w, h) = (size.width, size.height);
        let cardw = (w - 48.0).clamp(300.0, COMPOSER_W);
        let left = ((w - cardw) / 2.0).max(0.0);
        let card_top = self.composer_top(size);
        let bottom = (h - card_top + 8.0 - (1.0 - a) * 8.0).max(4.0);
        let maxh = if p == Pop::Model { (h - 24.0).clamp(160.0, 560.0) } else { (card_top - 28.0).clamp(160.0, 560.0) };
        let (body, width, from_left, x): (El<'_>, f32, bool, f32) = match p {
            Pop::Attach => (scrollable(self.attach_menu()).style(theme::scroll_style).into(), 280.0, true, left + 16.0),
            Pop::Shield => (self.inspector(), 340.0, true, left + 88.0),
            Pop::Model => (self.model_panel(), 340.0, true, 20.0),
            Pop::Context => (self.context_panel(), 360.0, false, left + 92.0),
        };
        let panel = container(body)
            .width(Length::Fixed(width))
            .max_height(maxh)
            .padding(8)
            .style(theme::floating(hex(0x222226), 20.0));
        // the model list drops from its button at the top; the rest rise from the message box
        let (bottom, vertical) = if p == Pop::Model { (0.0, Vertical::Top) } else { (bottom, Vertical::Bottom) };
        let placed = container(panel)
            .width(Length::Fill)
            .height(Length::Fill)
            .align_y(vertical)
            .align_x(if from_left { Horizontal::Left } else { Horizontal::Right })
            .padding(Padding {
                bottom,
                left: if from_left { (x - 8.0).max(8.0) } else { 0.0 },
                right: if from_left { 0.0 } else { x },
                top: if p == Pop::Model { 4.0 } else { 0.0 },
            });
        theme::set_fade(1.0);
        let scrim = mouse_area(container(space()).width(Length::Fill).height(Length::Fill)).on_press(Msg::ClosePop);
        stack![scrim, placed].into()
    }

    fn pop_label<'a>(&self, t: &str) -> El<'a> {
        container(txt(t.to_uppercase(), 10.5, FAINT)).padding(pad(6.0, 8.0)).into()
    }

    pub(crate) fn model_panel(&self) -> El<'_> {
        let active = self.cfg_key();
        let mut list: Column<'_, Msg> = column![].spacing(2);
        if self.installed.is_empty()
            && self.eng_models.is_empty()
            && self.settings.endpoints.iter().all(|e| e.models.is_empty())
        {
            list = list.push(
                container(txt("No models yet — download one, or connect an API endpoint.", 13.0, MUTED))
                    .padding(pad(8.0, 10.0)),
            );
        }
        for (name, path, size) in &self.installed {
            let pstr = path.to_string_lossy().to_string();
            let is_active = self.is_selected(&pstr);
            let on_perch = self.engine_for(&pstr) == "nightperch";
            let eng_id = self.eng_local.get(&crate::app::path_key(&pstr));
            let loaded = is_active
                && matches!(self.server, Server::On { .. })
                && (!on_perch || eng_id == self.eng_loaded.as_ref());
            let loading = is_active
                && (matches!(self.server, Server::Starting(_))
                    || (self.eng_loading.is_some() && eng_id == self.eng_loading.as_ref()));
            let (disp, quant) = crate::hf::pretty(name);
            let st: El<'_> = if loaded {
                icon("check", 15.0, TEAL)
            } else if loading {
                txt(format!("loading{}", self.dots()), 12.0, AMBER).into()
            } else {
                space().into()
            };
            let row_ = row![
                icon("cpu", 15.0, if is_active { PRIMARY } else { MUTED }),
                column![
                    bold(short(&disp, 30), 13.5, TEXT),
                    txt(
                        format!(
                            "{}{}{}",
                            if quant.is_empty() { String::new() } else { format!("{quant} · ") },
                            crate::hf::human(*size),
                            if on_perch { " · Nightperch Engine" } else { "" }
                        ),
                        11.5,
                        MUTED
                    )
                ]
                .spacing(1)
                .width(Length::Fill),
                st
            ]
            .spacing(10)
            .align_y(Alignment::Center);
            list = list.push(self.tap(
                &format!("pm{pstr}"),
                row_,
                if loaded { None } else { Some(Msg::SelectModel(path.clone())) },
                Look { pad: pad(8.0, 10.0), radius: 12.0, ..Look::chip(is_active) }.w(Length::Fill),
            ));
        }
        for m in self.eng_models.iter().filter(|m| m.problem.is_none()) {
            let on = self
                .settings
                .active_remote
                .as_ref()
                .map(|(e, id)| e == crate::engine::ENGINE_ID && *id == m.id)
                .unwrap_or(false);
            let loaded = on && self.eng_loaded.as_deref() == Some(m.id.as_str());
            let row_ = row![
                icon("cpu", 15.0, if on { PRIMARY } else { MUTED }),
                column![
                    bold(short(&m.name, 30), 13.5, TEXT),
                    txt(format!("{} · Nightperch Engine", crate::hf::human(m.size)), 11.5, MUTED)
                ]
                .spacing(1)
                .width(Length::Fill),
                if loaded { icon("check", 15.0, TEAL) } else { space().into() }
            ]
            .spacing(10)
            .align_y(Alignment::Center);
            list = list.push(self.tap(
                &format!("pe{}", m.id),
                row_,
                Some(Msg::SelectEng(m.id.clone())),
                Look { pad: pad(8.0, 10.0), radius: 12.0, ..Look::chip(on) }.w(Length::Fill),
            ));
        }
        for ep in &self.settings.endpoints {
            if ep.models.is_empty() {
                continue;
            }
            list = list.push(
                container(txt(
                    format!("{} · {}", ep.name, if ep.kind == "anthropic" { "Anthropic API" } else { "API" }),
                    11.0,
                    FAINT,
                ))
                .padding(Padding { top: 10.0, left: 10.0, bottom: 2.0, right: 0.0 }),
            );
            for m in &ep.models {
                let on = self.settings.active_remote.as_ref().map(|(e, mm)| *e == ep.id && mm == m).unwrap_or(false);
                let row_ = row![
                    icon("globe", 15.0, if on { PRIMARY } else { MUTED }),
                    bold(short(m, 32), 13.5, TEXT).width(Length::Fill),
                    if on { icon("check", 15.0, TEAL) } else { space().into() }
                ]
                .spacing(10)
                .align_y(Alignment::Center);
                list = list.push(self.tap(
                    &format!("pr{}{m}", ep.id),
                    row_,
                    if on { None } else { Some(Msg::UseRemote(ep.id.clone(), m.clone())) },
                    Look { pad: pad(8.0, 10.0), radius: 12.0, ..Look::chip(on) }.w(Length::Fill),
                ));
            }
        }
        let mut c: Column<'_, Msg> =
            column![self.pop_label("Model"), scrollable(list).style(theme::scroll_style).height(Length::Shrink)]
                .spacing(2);
        // reasoning: only the choices the selected model supports, nothing at all otherwise
        let remote_on = self.settings.active_remote.is_some();
        let choices = self.reasoning_choices();
        if !choices.is_empty() {
            let chosen = self.reasoning_selected(&choices);
            c = c.push(gap(0.0, 6.0)).push(self.pop_label("Reasoning"));
            let mut r = row![].spacing(4);
            for (k, l) in choices {
                let sel = chosen == k;
                r = r.push(self.tap(
                    &format!("rs{k}"),
                    txt(l, 12.5, if sel { TEXT } else { MUTED }),
                    Some(Msg::SetReasoning(k)),
                    Look::chip(sel).p(pad(5.0, 10.0)),
                ));
            }
            c = c.push(
                container(column![r, txt("How long the model thinks before it answers.", 11.5, FAINT)].spacing(8))
                    .padding(pad(2.0, 8.0)),
            );
        }
        c = c.push(gap(0.0, 6.0));
        let mut foot = row![
            self.btn(
                "pm-browse",
                Some("download"),
                "Browse models",
                Some(Msg::Go(Screen::Models)),
                Look::ghost().w(Length::Shrink).p(pad(7.0, 10.0)),
                MUTED
            ),
            self.btn(
                "pm-api",
                Some("globe"),
                "API",
                Some(Msg::OpenEndpoints),
                Look::ghost().w(Length::Shrink).p(pad(7.0, 10.0)),
                MUTED
            )
        ]
        .spacing(4);
        if self.selected_eng().is_some() || (active.is_some() && !remote_on) {
            foot = foot.push(self.btn(
                "pm-cfg",
                Some("sliders"),
                "Settings",
                Some(Msg::ModelSettings),
                Look::ghost().w(Length::Shrink).p(pad(7.0, 10.0)),
                MUTED,
            ));
        }
        if matches!(self.server, Server::On { .. }) {
            foot = foot.push(fill()).push(self.btn(
                "pm-unload",
                None,
                "Unload",
                Some(Msg::Unload),
                Look::ghost().w(Length::Shrink).p(pad(7.0, 10.0)),
                MUTED,
            ));
        }
        c.push(foot).into()
    }

    fn thread(&self) -> El<'_> {
        let mut col: Column<'_, Msg> = column![].spacing(16).width(Length::Fill);
        if self.messages.is_empty() && self.live.is_none() {
            return self.hero();
        }
        let (from, to) = self.stretch();
        // scrolling brings these in by itself; the button is for a page too short to scroll
        if from > 0 {
            col = col.push(
                container(self.btn(
                    "showearlier",
                    Some("up"),
                    "Earlier messages",
                    Some(Msg::ShowEarlier),
                    Look::tonal().w(Length::Shrink).p(pad(7.0, 16.0)),
                    MUTED,
                ))
                .center_x(Length::Fill),
            );
        }
        let vis_msgs = self.messages[from..to].iter().filter(|m| self.msg_visible(m));
        // the request the first message shown belongs to
        let mut turn = self.messages[..from].iter().rev().find(|m| m.role == "user").map(|m| m.id);
        let mut rest = vis_msgs.peekable();
        while let Some(m) = rest.next() {
            col = col.push(crate::chat::anchored(m.id, self.message(m)));
            if m.role == "user" {
                turn = Some(m.id);
            }
            // the undo bar closes off the request whose files it restores
            let next = rest.peek().copied().or_else(|| self.messages.get(to));
            if next.is_none_or(|n| n.role == "user") {
                let docked = self.docked_rewind();
                if let Some(bar) = turn.filter(|t| Some(*t) != docked).and_then(|t| self.rewind_bar(t, false)) {
                    col = col.push(bar);
                }
            }
        }
        if let Some(l) = self.live.as_ref().filter(|_| self.view_to.is_none()) {
            col = col.push(self.streaming_reply(l));
        }
        // the call stays in view while it waits for approval and while it runs
        let waiting = self
            .pending
            .as_ref()
            .map(|c| (c, false))
            .or_else(|| self.running.as_ref().filter(|_| self.busy_tool.is_some()).map(|c| (c, true)));
        let making = self.shelf.making.as_ref().filter(|_| self.busy_tool.is_some() && self.view_to.is_none());
        if let Some(m) = making {
            col = col.push(container(self.making_card(m)).padding(pad(0.0, 10.0)));
        }
        if let Some((c, running)) = waiting.filter(|(_, running)| self.view_to.is_none() && !(*running && making.is_some())) {
            let changes = matches!(c.name.as_str(), "write_file" | "edit_file")
                .then(|| self.in_flight.first())
                .flatten()
                .map(|d| self.diff_chip(d.0, d.1, 12.5));
            col = col.push(crate::livecall::card(
                &crate::livecall::LiveCall { name: c.name.clone(), args: c.args.clone(), closed: true },
                changes,
                running.then(|| self.spinner(13.0)),
            ));
        }
        let inner = container(col.padding(pad(8.0, 8.0))).max_width(THREAD_W).width(Length::Fill);
        scrollable(container(inner).center_x(Length::Fill).padding(pad(10.0, 24.0)))
            .id(SCROLL)
            .on_scroll(Msg::Scrolled)
            .style(theme::scroll_style)
            .height(Length::Fill)
            .into()
    }
    pub(crate) fn msg_visible(&self, m: &crate::store::Msg) -> bool {
        match m.role.as_str() {
            "assistant" => self.rendered.get(&m.id).map(|r| !r.think.is_empty() || !r.segs.is_empty()).unwrap_or(true),
            _ => true,
        }
    }
    /// The brain beside the reasoning; it beats while the model is thinking.
    fn brain<'a>(&self, live: bool) -> El<'a> {
        let beat = if live { (self.t0.elapsed().as_secs_f32() * 4.5).sin() * 0.5 + 0.5 } else { 0.0 };
        let tint = if live { alpha(TEAL, 0.45 + 0.55 * beat) } else { FAINT };
        // a box of one size, so the words do not shift as it grows
        container(icon("brain", 14.0 + 3.0 * beat, tint)).center_x(18).center_y(18).into()
    }
    fn think_header<'a>(&self, key: &str, id: i64, open: bool, label: &str, live: bool) -> El<'a> {
        self.tap(
            key,
            row![
                self.brain(live),
                txt(label.to_string(), 12.5, MUTED),
                icon(if open { "down" } else { "right" }, 11.0, FAINT)
            ]
            .spacing(7)
            .align_y(Alignment::Center),
            Some(Msg::ToggleThink(id)),
            Look::ghost().w(Length::Shrink).p(pad(4.0, 8.0)).r(10.0),
        )
    }
    fn think_body<'a>(&self, md: &'a [iced::widget::markdown::Item], live: bool) -> El<'a> {
        let style = iced::widget::markdown::Settings::with_text_size(13.0, theme::theme());
        let said = iced_selection::markdown(md, style).map(Msg::Link);
        let text = container(said)
            .style(|_| container::Style { text_color: Some(MUTED), ..Default::default() })
            .padding(pad(2.0, 14.0))
            .width(Length::Fill);
        let mut s = scrollable(text).style(theme::scroll_style).height(Length::Shrink);
        if live {
            s = s.id(crate::chat::THINK).on_scroll(Msg::ThinkScrolled);
        }
        container(s).max_height(260).width(Length::Fill).into()
    }
    /// Small text+icon action shown under a message on hover.
    fn act<'a>(&self, key: String, ic: &'static str, label: &str, msg: Msg) -> El<'a> {
        self.tap(
            &key,
            row![icon(ic, 13.0, MUTED), txt(label.to_string(), 12.0, MUTED)].spacing(6).align_y(Alignment::Center),
            Some(msg),
            Look {
                base: alpha(SURFACE3, 0.0),
                hover: alpha(SURFACE3, 0.9),
                line: Color::TRANSPARENT,
                line_hover: Color::TRANSPARENT,
                radius: 9.0,
                pad: pad(5.0, 9.0),
                width: Length::Shrink,
            },
        )
    }
    /// The app's loading indicator: the Nightperch mark, small.
    pub fn spinner(&self, px: f32) -> El<'_> {
        crate::art::Art::mini(self.t0.elapsed().as_secs_f32(), px).view()
    }
    /// True while anything the user is waiting on is loading.
    pub fn loading_any(&self) -> bool {
        self.rich.drawing()
            || matches!(self.server, Server::Starting(_))
            || self.eng_loading.is_some()
            || matches!(self.eng_state, EngState::Starting)
            || (self.eng_tab && self.eng_recs.is_empty() && self.eng.is_some())
            || matches!(self.rt, RtState::Installing(_))
    }
    pub fn dots(&self) -> String {
        let n = ((self.t0.elapsed().as_secs_f32() * 2.5) as usize) % 4;
        ".".repeat(n)
    }
    pub(crate) fn message<'a>(&'a self, m: &'a crate::store::Msg) -> El<'a> {
        let hov = self.hmsg == Some(m.id) && self.live.is_none() && self.busy_tool.is_none();
        let hover_wrap = |c: El<'a>| -> El<'a> {
            mouse_area(c).on_enter(Msg::HoverMessage(m.id)).on_exit(Msg::UnhoverMessage(m.id)).into()
        };
        match m.role.as_str() {
            "user" => {
                // a press on a surface reads as what was pressed, not as the message the model gets
                let pressed = crate::a2ui::action_label(&m.content);
                let said = pressed.unwrap_or_else(|| crate::slash::visible(&m.content).to_string());
                let bubble = container(words(said.clone(), 16.0, TEXT).width(Length::Shrink))
                    .padding(pad(13.0, 20.0))
                    .max_width(1000)
                    .style({
                    let fill_colour = theme::pick(hex(0x2C2C31), hex(0x242424));
                    move |_: &iced::Theme| {
                        // manga speech bubble: round everywhere except the sharp corner pointing back at the speaker
                        let f = theme::cur_fade();
                        let radius = iced::border::Radius {
                            top_left: 22.0,
                            top_right: 22.0,
                            bottom_right: 2.0,
                            bottom_left: 22.0,
                        };
                        container::Style {
                            background: Some(Background::Color(fa(f, fill_colour))),
                            border: Border { color: fa(f, alpha(Color::WHITE, 0.09)), width: 1.0, radius },
                            ..Default::default()
                        }
                    }});
                let acts: El<'a> = if hov {
                    row![
                        fill(),
                        self.act(format!("cp{}", m.id), "copy", "Copy", Msg::CopyText(said.clone())),
                        self.act(format!("rw{}", m.id), "undo", "Rewind", Msg::Rewind(m.id))
                    ]
                    .spacing(2)
                    .height(30)
                    .align_y(Alignment::Center)
                    .into()
                } else {
                    space().height(30).into()
                };
                // what was sent with the message sits on top of it
                let mut sent: Column<'a, Msg> = column![].spacing(6);
                let files = crate::attach::heads(&m.content);
                if !files.is_empty() {
                    sent = sent.push(container(self.attach_cards(&files, false)).align_right(Length::Fill));
                }
                if !crate::slash::visible(&m.content).is_empty() {
                    sent = sent.push(row![space().width(Length::FillPortion(1)), bubble]);
                }
                ctx(
                    Target::Message(m.id),
                    hover_wrap(container(column![sent, acts].spacing(2)).id(crate::chat::mark_id(m.id)).into()),
                )
            }
            "tool" if crate::studio::made(&m.content).is_some() => {
                // what was generated stands in the chat as itself, not as a line about a file
                let path = crate::studio::made(&m.content).unwrap_or_default();
                ctx(Target::Message(m.id), container(self.result_card(&path)).padding(pad(0.0, 10.0)))
            }
            "tool" => {
                let first = m.content.lines().next().unwrap_or("");
                let ok = !first.contains("status=\"error\"") && !first.contains("status=\"denied\"");
                let name =
                    m.content.split("name=\"").nth(1).and_then(|s| s.split('"').next()).unwrap_or("tool").to_string();
                // only the start is ever shown: do not copy a whole file every frame
                let mut body: String = crate::attach::typed(&m.content)
                    .lines()
                    .skip(1)
                    .flat_map(|l| l.chars().chain([' ']))
                    .take(2000)
                    .collect::<String>()
                    .replace("</tool_result>", "");
                // the line counts are shown in colour beside the name; the model's copy of them stays unshown
                let counts = tools::parse_diff(&m.content);
                if counts.is_some() {
                    if let Some(at) = body.rfind("[+") {
                        if let Some(len) = body[at..].find(']') {
                            body.replace_range(at..=at + len, "");
                        }
                    }
                }
                let open = self.expanded.contains(&m.id);
                let shown = if open { body.chars().take(1800).collect::<String>() } else { short(body.trim(), 100) };
                let mut head = row![
                    icon(if ok { "check" } else { "x" }, 12.0, if ok { TEAL } else { RED }),
                    txt(name.replace('_', " "), 12.5, TEXT)
                ]
                .spacing(9)
                .align_y(Alignment::Center);
                if let Some((a, r)) = counts {
                    head = head.push(self.diff_chip(a, r, 12.0));
                }
                let head = head.push(txt(shown, 12.0, FAINT).width(Length::Fill));
                let row = ctx(
                    Target::Message(m.id),
                    self.tap(
                        &format!("tool{}", m.id),
                        head,
                        Some(Msg::ToggleThink(m.id)),
                        Look {
                            base: alpha(SURFACE, 0.0),
                            hover: alpha(SURFACE, 0.9),
                            line: Color::TRANSPARENT,
                            line_hover: Color::TRANSPARENT,
                            radius: 10.0,
                            pad: pad(5.0, 10.0),
                            width: Length::Fill,
                        },
                    ),
                );
                row
            }
            _ => {
                let mut b: Column<'a, Msg> = column![].spacing(8);
                if let Some(r) = self.rendered.get(&m.id) {
                    if !r.think.is_empty() {
                        let open = self.expanded.contains(&m.id);
                        let secs = self.stats.get(&m.id).map(|s| s.think_secs).unwrap_or(0.0);
                        let label = if secs >= 0.5 {
                            format!("Thought for {}", fmt_secs(secs))
                        } else {
                            "Thought process".to_string()
                        };
                        b = b.push(self.think_header(&format!("think{}", m.id), m.id, open, &label, false));
                        if open {
                            b = b.push(self.think_body(&r.think, false));
                        }
                    }
                    b = self.reply_body(b, &r.segs, m.id, false);
                }
                if let Some(receipts) = self.receipt_row(m.id) {
                    b = b.push(receipts);
                }
                if let Some(sources) = self.source_row(m.id) {
                    b = b.push(sources);
                }
                let mut foot = row![].spacing(2).align_y(Alignment::Center).height(30);
                if hov {
                    let plain = self.rendered.get(&m.id).map(|r| r.plain.clone()).unwrap_or_default();
                    foot = foot
                        .push(self.act(format!("cp{}", m.id), "copy", "Copy", Msg::CopyText(plain)))
                        .push(self.act(format!("rg{}", m.id), "refresh", "Regenerate", Msg::Regen(m.id)))
                        .push(gap(8.0, 0.0));
                }
                if let Some(line) = self.stats.get(&m.id).map(stat_line).filter(|l| !l.is_empty()) {
                    foot = foot.push(txt(line, 12.0, FAINT));
                }
                let acts: El<'a> = foot.into();
                ctx(Target::Message(m.id), hover_wrap(column![b, acts].spacing(2).into()))
            }
        }
    }

    /// Approval prompt docked directly above the composer.
    fn approval_dock(&self, c: &crate::tools::ToolCall) -> El<'_> {
        let a = self.anims.get("approve").clamp(0.0, 1.0);
        // all of it: a payload must not be able to hide past the end of a shortened line
        let args = crate::tools::in_full(c);
        let info = column![
            bold(format!("Allow {}?", c.name.replace('_', " ")), 13.5, TEXT),
            container(
                scrollable(txt(args, 12.0, MUTED).font(Font::MONOSPACE).width(Length::Fill)).style(theme::scroll_style)
            )
            .max_height(180)
        ]
        .spacing(3)
        .width(Length::Fill);
        let btns = row![
            self.btn("ap3", None, "Deny", Some(Msg::Deny), Look::danger().p(pad(7.0, 14.0)), RED),
            self.btn("ap2", None, "Allow for chat", Some(Msg::Approve(true)), Look::tonal().p(pad(7.0, 14.0)), TEXT),
            self.btn(
                "ap1",
                Some("check"),
                "Allow once",
                Some(Msg::Approve(false)),
                Look::primary().p(pad(7.0, 16.0)),
                ON_PRIMARY
            )
        ]
        .spacing(6)
        .align_y(Alignment::Center);
        container(row![icon("shield", 17.0, AMBER), info, btns].spacing(12).align_y(Alignment::Center))
            .padding(Padding { top: 11.0 + (1.0 - a) * 10.0, right: 14.0, bottom: 11.0, left: 14.0 })
            .width(Length::Fill)
            .style(move |_| container::Style {
                background: Some(Background::Color(fa(a, hex(0x222226)))),
                border: Border { color: fa(a, alpha(AMBER, 0.32)), width: 1.0, radius: 20.0.into() },
                ..Default::default()
            })
            .into()
    }

    fn hero(&self) -> El<'_> {
        let who = self.settings.user_name.trim();
        let greeting = if who.is_empty() {
            "What are we working on?".to_string()
        } else {
            format!("What are we working on, {who}?")
        };
        let knows = self.assistant_knows();
        let greeting = if knows {
            format!(
                "What do you need help with in {}?",
                crate::desk::assistant::app_name(&self.desk.assistant.target.app)
            )
        } else {
            greeting
        };
        // the free room above and below is shared 42 to 58, which `composer_top` counts on
        column![
            space().height(Length::FillPortion(42)),
            container(bold(greeting, if knows { 21.0 } else { 30.0 }, TEXT))
                .center_x(Length::Fill)
                .center_y(Length::Fixed(TITLE_H)),
            if knows {
                El::from(container(self.assistant_context()).center_x(Length::Fill).center_y(Length::Fixed(CONTEXT_H)))
            } else {
                space().into()
            },
            space().height(TITLE_GAP),
            self.composer_block(),
            space().height(Length::FillPortion(58))
        ]
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
    }

    /// The model's task list, beside the composer while there is work on it.
    fn todo_card(&self, max_height: f32) -> Option<El<'_>> {
        let total = self.todos.len();
        let done = self.todos.iter().filter(|t| t.status == "done").count();
        if !self.todos_showing() {
            return None;
        }
        let now = self
            .todos
            .iter()
            .find(|t| t.status == "in_progress")
            .or_else(|| self.todos.iter().find(|t| t.status != "done"));
        // open, the list below already says what is being done; folded, one line of it does
        let title = match now {
            _ if done == total => "All tasks done".to_string(),
            Some(t) if self.todos_folded => short(&t.task, 28),
            _ => "Tasks".to_string(),
        };
        let head = row![
            container(self.tap(
                "todo-fold",
                row![
                    icon(if self.todos_folded { "right" } else { "down" }, 11.0, FAINT),
                    bold(title, 13.0, TEXT)
                ]
                .spacing(9)
                .align_y(Alignment::Center),
                Some(Msg::FoldTodos),
                Look { pad: pad(4.0, 6.0), radius: 8.0, ..Look::ghost() }
            ))
            .width(Length::Fill),
            txt(format!("{done} of {total}"), 12.0, MUTED),
            self.icon_btn("todo-x", "x", Some(Msg::HideTodos), FAINT)
        ]
        .spacing(10)
        .align_y(Alignment::Center);
        let mut body: Column<'_, Msg> =
            column![head, self.bar(done as f32 / total as f32, if done == total { TEAL } else { PRIMARY }, 3.0)]
                .spacing(8);
        if !self.todos_folded {
            let mut items: Column<'_, Msg> = column![].spacing(7);
            for t in &self.todos {
                let mark: El<'_> = match t.status.as_str() {
                    "done" => icon("check", 13.0, TEAL),
                    "in_progress" if self.working() => self.spinner(13.0),
                    s => {
                        let f = theme::cur_fade();
                        let c = if s == "in_progress" { PRIMARY } else { FAINT };
                        container(space())
                            .width(9)
                            .height(9)
                            .style(move |_| container::Style {
                                border: Border { color: fa(f, c), width: 1.5, radius: 5.0.into() },
                                ..Default::default()
                            })
                            .into()
                    }
                };
                let col = match t.status.as_str() {
                    "done" => FAINT,
                    "in_progress" => TEXT,
                    _ => MUTED,
                };
                items = items.push(
                    row![
                        container(mark).center_x(Length::Fixed(16.0)).padding(pad(2.0, 0.0)),
                        txt(short(&t.task, 200), 13.0, col)
                            .width(Length::Fill)
                            .wrapping(iced::widget::text::Wrapping::WordOrGlyph)
                    ]
                    .spacing(9),
                );
            }
            body = body.push(
                // room on the right for the scrollbar
                scrollable(container(items).padding(Padding { top: 2.0, bottom: 2.0, left: 6.0, right: 14.0 }))
                    .style(theme::scroll_style)
                    .height(Length::Shrink),
            );
        }
        Some(
            container(body)
                .max_height(max_height)
                .padding(pad(10.0, 14.0))
                .width(Length::Fill)
                .style(theme::card_plain(theme::pick(hex(0x202024), theme::PANEL_CARD), 18.0))
                .into(),
        )
    }

    /// GPU, VRAM, CPU and memory, for the title bar.
    fn monitor_strip(&self) -> Option<El<'_>> {
        if !self.settings.monitor {
            return None;
        }
        let u = self.usage?;
        let gb = |b: u64| b as f64 / 1_073_741_824.0;
        let cell = |label: &str, value: String, frac: f32| -> El<'_> {
            row![
                txt(label.to_string(), 11.0, FAINT),
                container(self.bar(frac, if frac > 0.93 { AMBER } else { alpha(PRIMARY, 0.75) }, 3.0)).width(46),
                txt(value, 11.5, MUTED)
            ]
            .spacing(7)
            .align_y(Alignment::Center)
            .into()
        };
        let mut r = row![].spacing(22).align_y(Alignment::Center);
        if let Some((busy, used, total)) = u.gpu {
            r = r.push(cell("GPU", format!("{busy:.0}%"), busy / 100.0)).push(cell(
                "VRAM",
                format!("{:.1} / {:.0} GB", gb(used), gb(total)),
                used as f32 / total.max(1) as f32,
            ));
        }
        r = r.push(cell("CPU", format!("{:.0}%", u.cpu), u.cpu / 100.0)).push(cell(
            "RAM",
            format!("{:.1} / {:.0} GB", gb(u.ram_used), gb(u.ram_total)),
            u.ram_used as f32 / u.ram_total.max(1) as f32,
        ));
        Some(r.into())
    }

    fn todos_showing(&self) -> bool {
        let done = self.todos.iter().all(|t| t.status == "done");
        !self.todos.is_empty() && !self.todos_hidden && (!done || self.working())
    }

    /// The widths of the panels beside the composer and of the composer itself, in a chat pane
    /// `width` wide; `None` when there is nothing to put there or no room, so they go above it.
    fn side_layout(&self, width: f32) -> Option<(f32, f32)> {
        let shown = usize::from(self.todos_showing()) + usize::from(self.docked_rewind().is_some());
        if shown == 0 {
            return None;
        }
        let side = ((width - 48.0 - COMPOSER_W) / 2.0 - 10.0).max(230.0);
        let beside = |sides: f32| (width - 48.0 - sides * (side + 10.0)).min(COMPOSER_W);
        // room on both sides keeps the composer centred; otherwise only what is there takes room
        if beside(2.0) >= 520.0 {
            Some((side, beside(2.0)))
        } else {
            // what the composer leaves over goes to the panels
            let composer = beside(shown as f32);
            let side = (width - 48.0 - composer) / shown as f32 - 10.0;
            (composer >= 480.0).then_some((side, composer))
        }
    }

    fn composer_block(&self) -> El<'_> {
        responsive(move |size| self.composer_area(size.width)).height(Length::Shrink).into()
    }

    /// The composer, with the list of changes to its left and the task list to its right.
    fn composer_area<'a>(&'a self, width: f32) -> El<'a> {
        let listing = !self.slash_items().is_empty();
        let editor = text_editor(&self.composer)
            .id(COMPOSER)
            .placeholder("Send a message")
            .on_action(Msg::Composer)
            .padding(pad(8.0, 10.0))
            .min_height(52.0)
            .max_height(200.0)
            .size(15)
            .font(sans())
            .style(theme::editor_style)
            .key_binding(move |kp| {
                use iced::keyboard::{key::Named, Key};
                if listing && matches!(kp.status, EdStatus::Focused { .. }) && !kp.modifiers.shift() {
                    match kp.key {
                        Key::Named(Named::ArrowUp) => return Some(Binding::Custom(Msg::SlashMove(-1))),
                        Key::Named(Named::ArrowDown) => return Some(Binding::Custom(Msg::SlashMove(1))),
                        Key::Named(Named::Enter) | Key::Named(Named::Tab) => {
                            return Some(Binding::Custom(Msg::SlashPick(None)))
                        }
                        Key::Named(Named::Escape) => return Some(Binding::Custom(Msg::SlashClose)),
                        _ => {}
                    }
                }
                if matches!(kp.key, Key::Named(Named::Enter))
                    && !kp.modifiers.shift()
                    && matches!(kp.status, EdStatus::Focused { .. })
                {
                    Some(Binding::Custom(Msg::Send))
                } else {
                    Binding::from_key_press(kp)
                }
            });
        let circle = |key: &str, ic: &'static str, col: Color, msg: Option<Msg>| {
            self.tap(
                key,
                icon(ic, 17.0, col),
                msg,
                Look {
                    base: alpha(SURFACE3, 0.0),
                    hover: SURFACE3,
                    line: Color::TRANSPARENT,
                    line_hover: Color::TRANSPARENT,
                    radius: 999.0,
                    pad: pad(9.0, 9.0),
                    width: Length::Shrink,
                },
            )
        };
        let p = self.perms();
        let busy = self.working();
        let has_text = !self.composer.text().trim().is_empty() || !self.attachments.is_empty();
        let send = if busy {
            self.tap(
                "stop",
                icon("stop", 16.0, TEXT),
                Some(Msg::Stop),
                Look {
                    base: hex(0x7A2F3C),
                    hover: hex(0x94384A),
                    line: Color::TRANSPARENT,
                    line_hover: Color::TRANSPARENT,
                    radius: 999.0,
                    pad: pad(10.0, 10.0),
                    width: Length::Shrink,
                },
            )
        } else {
            self.tap(
                "send",
                icon("send", 17.0, if has_text { ON_PRIMARY } else { FAINT }),
                if has_text { Some(Msg::Send) } else { None },
                Look {
                    base: if has_text { PRIMARY } else { SURFACE3 },
                    hover: if has_text { hex(0xFFFFFF) } else { SURFACE3 },
                    line: Color::TRANSPARENT,
                    line_hover: Color::TRANSPARENT,
                    radius: 999.0,
                    pad: pad(10.0, 10.0),
                    width: Length::Shrink,
                },
            )
        };
        let tools = self.tap(
            "gate",
            txt("Tools", 13.5, TEXT),
            Some(Msg::OpenTools),
            Look {
                base: alpha(SURFACE3, if self.pop == Some(Pop::Shield) { 0.9 } else { 0.0 }),
                hover: SURFACE3,
                line: Color::TRANSPARENT,
                line_hover: Color::TRANSPARENT,
                radius: 999.0,
                pad: pad(7.0, 10.0),
                width: Length::Shrink,
            },
        );
        let bottom = row![
            circle("attach", "plus", TEXT, Some(Msg::OpenPop(Pop::Attach))),
            circle("at", "at", TEXT, Some(Msg::Suggest("/".into()))),
            tools,
            self.web_toggle(p.web),
            fill(),
            self.composer_extras(),
            self.voice_button(),
            send
        ]
        .spacing(6)
        .align_y(Alignment::Center);
        let mut inside: Column<'_, Msg> = column![];
        if !self.attachments.is_empty() {
            inside = inside.push(container(self.attach_cards(&self.attachments, true)).padding(Padding {
                top: 2.0,
                left: 4.0,
                right: 4.0,
                bottom: 4.0,
            }));
        }
        let card =
            container(inside.push(ctx(Target::Editor(Editor::Composer), editor)).push(gap(0.0, 8.0)).push(bottom))
                .padding(Padding { top: 14.0, left: 14.0, right: 14.0, bottom: 12.0 });
        // flat at rest; with the keyboard it comes up a few pixels and brightens
        let lift = self.anims.get("lift").clamp(0.0, 1.0);
        let fill_col = theme::lerp(theme::pick(hex(0x252529), theme::PANEL_CARD), theme::pick(hex(0x2B2B30), hex(0x222222)), lift);
        let card = card.style(theme::tinted(fill_col, alpha(Color::WHITE, 0.07 + 0.07 * lift), 20.0));
        let beside = self.side_layout(width);
        let docked = self.docked_rewind();
        // one wrapper for whatever sits above the card, so the card keeps its place and its focus
        let mut above: Column<'_, Msg> = column![];
        let under = Padding { bottom: 8.0, ..Padding::ZERO };
        if beside.is_none() {
            if let Some(bar) = docked.and_then(|t| self.rewind_bar(t, false)) {
                above = above.push(container(bar).padding(under));
            }
            if let Some(t) = self.todo_card(230.0) {
                above = above.push(container(t).padding(under));
            }
        }
        if let Some(c) = &self.pending {
            above = above.push(container(self.approval_dock(c)).padding(under));
        }
        let middle = column![above, card].max_width(COMPOSER_W);
        // always the same three places, so the composer keeps its focus when a panel comes or goes
        let (side, composer) = beside.unwrap_or((0.0, (width - 48.0).min(COMPOSER_W)));
        let left: Option<El<'a>> = beside.and(docked).and_then(|t| self.rewind_bar(t, true));
        let right = beside.and_then(|_| self.todo_card(340.0));
        // an empty place is still held when there's room for both, which keeps the composer centred
        let both = beside.is_some() && width - 48.0 - composer >= 2.0 * (side + 10.0);
        let slot = |panel: Option<El<'a>>, pad: Padding| -> El<'a> {
            match panel {
                Some(p) => container(p).width(Length::Fixed(side + 10.0)).padding(pad).into(),
                // a row drops a child of no height, which would shift the composer and lose its focus
                None if both => gap(side + 10.0, 1.0),
                None => space().into(),
            }
        };
        let all = row![
            slot(left, Padding { right: 10.0, ..Padding::ZERO }),
            container(middle).width(Length::Fixed(composer)),
            slot(right, Padding { left: 10.0, ..Padding::ZERO })
        ]
        .align_y(Alignment::End);
        container(all)
            .padding(Padding { top: 10.0 - 5.0 * lift, bottom: 10.0 + 5.0 * lift, left: 24.0, right: 24.0 })
            .center_x(Length::Fill)
            .into()
    }

    /// The globe beside the shield: web search on or off for this chat.
    fn web_toggle(&self, on: bool) -> El<'_> {
        let look = Look {
            base: alpha(SURFACE3, 0.0),
            hover: SURFACE3,
            line: Color::TRANSPARENT,
            line_hover: Color::TRANSPARENT,
            radius: 999.0,
            pad: pad(9.0, 9.0),
            width: Length::Shrink,
        };
        self.tap("web", icon("globe", 16.0, if on { Color::WHITE } else { FAINT }), Some(Msg::TogglePerm("web")), look)
    }

    /// Open the live conversation screen.
    fn voice_button(&self) -> El<'_> {
        let on = self.talk.on;
        let look = Look {
            base: if on { alpha(PRIMARY, 0.18) } else { alpha(SURFACE3, 0.0) },
            hover: SURFACE3,
            line: Color::TRANSPARENT,
            line_hover: Color::TRANSPARENT,
            radius: 999.0,
            pad: pad(9.0, 9.0),
            width: Length::Shrink,
        };
        self.tap("mic", icon("mic", 16.0, if on { PRIMARY } else { MUTED }), Some(Msg::VoiceToggle), look)
    }

    /// Green +added / red -removed line counts.
    /// Lines changed in this chat, including file calls still being written or run.
    pub fn diff_live(&self) -> (u32, u32) {
        self.in_flight.iter().fold(self.diff_tot, |(a, r), d| (a + d.0, r + d.1))
    }
    pub fn diff_chip<'a>(&self, a: u32, r: u32, size: f32) -> El<'a> {
        let mut c = row![].spacing(7).align_y(Alignment::Center);
        if a > 0 {
            c = c.push(bold(format!("+{a}"), size, hex(0x5BD68A)));
        }
        if r > 0 {
            c = c.push(bold(format!("-{r}"), size, hex(0xF0707E)));
        }
        c.into()
    }

    /// Diff counters and the context gauge: each appears only when it has something real to show.
    fn composer_extras(&self) -> El<'_> {
        let mut r = row![].spacing(8).align_y(Alignment::Center);
        let (add, del) = self.diff_live();
        if add > 0 || del > 0 {
            r = r.push(container(self.diff_chip(add, del, 13.0)).padding(pad(0.0, 6.0)));
        }
        if matches!(self.server, Server::On { .. }) {
            r = r.push(self.ctx_chip());
        }
        r.into()
    }

    fn ctx_color(&self, pct: f32) -> Color {
        if pct >= 0.9 {
            hex(0xF0707E)
        } else if pct >= 0.72 {
            AMBER
        } else {
            PRIMARY
        }
    }

    /// Live context gauge in the composer; opens the detailed context panel.
    fn ctx_chip(&self) -> El<'_> {
        let win = self.ctx_window().max(1);
        let used = self.ctx_used();
        let pct = (used as f32 / win as f32).clamp(0.0, 1.0);
        let col = self.ctx_color(pct);
        let track =
            container(container(space()).width(Length::Fixed(34.0 * pct.max(0.03))).height(4).style(move |_| {
                container::Style {
                    background: Some(Background::Color(col)),
                    border: Border { radius: 2.0.into(), ..Default::default() },
                    ..Default::default()
                }
            }))
            .width(34)
            .height(4)
            .style(theme::card_plain(SURFACE3, 2.0));
        let body =
            row![track, txt(format!("{} / {}", fmt_k(used), fmt_k(win)), 12.5, if pct >= 0.72 { col } else { MUTED })]
                .spacing(8)
                .align_y(Alignment::Center);
        self.tap(
            "ctxchip",
            container(body).width(Length::Fixed(118.0)).align_x(Alignment::End),
            Some(Msg::OpenPop(Pop::Context)),
            Look {
                base: alpha(SURFACE3, if self.pop == Some(Pop::Context) { 0.9 } else { 0.0 }),
                hover: alpha(SURFACE3, 0.8),
                line: Color::TRANSPARENT,
                line_hover: Color::TRANSPARENT,
                radius: 999.0,
                pad: pad(7.0, 12.0),
                width: Length::Shrink,
            },
        )
    }

    fn kv<'a>(&self, k: &str, v: String) -> El<'a> {
        row![txt(k.to_string(), 12.5, MUTED), fill(), txt(v, 12.5, TEXT)].spacing(8).align_y(Alignment::Center).into()
    }

    fn context_panel(&self) -> El<'_> {
        let cfg = self.active_cfg();
        let win = self.ctx_window().max(1);
        let used = self.ctx_used();
        let pct = used as f32 / win as f32;
        let col = self.ctx_color(pct.min(1.0));
        let mut stats: Column<'_, Msg> = column![].spacing(8);
        stats = stats.push(
            row![
                bold(format!("{} / {} tokens", fmt_n(used), fmt_n(win)), 14.0, TEXT),
                fill(),
                bold(format!("{:.0}%", pct * 100.0), 13.0, col)
            ]
            .align_y(Alignment::Center),
        );
        let (sys, facts, sum, recent, recalled, total_msgs, nfacts, nsnips, nrecent) = match &self.report {
            Some(r) => (
                r.sys_tok,
                r.facts_tok,
                r.summary_tok,
                r.recent_tok,
                r.retrieved_tok,
                r.total_msgs,
                r.facts.len(),
                r.retrieved,
                r.recent_count,
            ),
            None => (
                0,
                0,
                0,
                self.messages.iter().map(|m| crate::memory::tok(&m.content)).sum(),
                0,
                self.messages.len(),
                0,
                0,
                self.messages.len(),
            ),
        };
        let fresh = used.saturating_sub(sys + facts + sum + recent + recalled);
        let free = win.saturating_sub(used);
        stats = stats.push(self.bar(pct.min(1.0), col, 5.0));
        stats = stats
            .push(self.kv("System + tools", fmt_n(sys)))
            .push(self.kv("Durable facts", format!("{nfacts} · {}", fmt_n(facts))))
            .push(self.kv("Rolling summary", fmt_n(sum)))
            .push(self.kv("Recent turns", format!("{nrecent} msgs · {}", fmt_n(recent))))
            .push(self.kv("Recalled memory", format!("{nsnips} · {}", fmt_n(recalled))))
            .push(self.kv("Added since / streaming", fmt_n(fresh)));
        if let Some((p, c)) = self.cache_last.filter(|(p, _)| *p > 0) {
            let pct = c as f32 / p as f32 * 100.0;
            stats = stats.push(self.kv(
                "Prompt cache",
                format!("{:.0}% hit · {} of {} reused", pct, fmt_n(c as usize), fmt_n(p as usize)),
            ));
            if self.cache_total.0 > 0 && self.cache_total.0 != p as u64 {
                stats = stats.push(self.kv(
                    "Cache this session",
                    format!(
                        "{:.0}% of {} tokens",
                        self.cache_total.1 as f32 / self.cache_total.0 as f32 * 100.0,
                        fmt_n(self.cache_total.0 as usize)
                    ),
                ));
            }
        }
        if let Some(r) = &self.report {
            // how much history the window really holds: the live window before squeezing, plus what the summary stands for
            let eff = r.window_orig_tok + r.summary_tok * 4;
            let held = (r.recent_tok + r.summary_tok).max(1);
            if r.squeeze > 0 || r.summary_tok > 0 {
                stats = stats.push(self.kv("Compaction", format!("{:.1}× effective", eff as f32 / held as f32)));
            }
        }
        stats = stats
            .push(self.kv("Free in window", fmt_n(free)))
            .push(self.kv("Kept free for the reply", fmt_n(cfg.max_tokens as usize)));
        stats = stats.push(txt(
            "Room held back so the answer always fits. Change it with Reply Budget in the model settings.",
            11.5,
            FAINT,
        ));

        // generation
        let gen: String =
            if let Some(l) = &self.live {
                match l.first {
                    Some(f) => {
                        let secs = (l.last.saturating_duration_since(f)).as_secs_f32().max(0.05);
                        format!("{} tok · {:.1} tok/s", l.ntok, l.ntok as f32 / secs)
                    }
                    None => match self.prefill {
                        Some((d, t, c)) if t > 0 => format!(
                            "Reading prompt {:.0}%{}",
                            (d as f32 / t as f32 * 100.0).min(100.0),
                            if c > 0 { format!(" · {} cached", fmt_n(c as usize)) } else { String::new() }
                        ),
                        _ => format!("Preparing context{}", self.dots()),
                    },
                }
            } else if let Some(st) = self.last_stat.as_ref().or_else(|| {
                self.messages.iter().rev().find(|m| m.role == "assistant").and_then(|m| self.stats.get(&m.id))
            }) {
                if st.tok_s > 0.0 {
                    format!("last: {} tok · {:.1} tok/s", st.tokens, st.tok_s)
                } else {
                    "idle".into()
                }
            } else {
                "idle".into()
            };
        let (ok, bad) = self.messages.iter().filter(|m| m.role == "tool").fold((0, 0), |(o, b), m| {
            if m.content.contains("status=\"ok\"") {
                (o + 1, b)
            } else {
                (o, b + 1)
            }
        });
        let tool_status: El<'_> = if let Some(t) = &self.busy_tool {
            txt(format!("Running · {}", short(t, 34)), 12.5, AMBER).into()
        } else if let Some(c) = &self.pending {
            txt(format!("Waiting for approval · {}", c.name), 12.5, AMBER).into()
        } else {
            txt("Idle", 12.5, TEXT).into()
        };
        let act = column![
            self.kv("Generation", gen),
            row![txt("Tool status", 12.5, MUTED), fill(), tool_status].align_y(Alignment::Center),
            self.kv("Tool calls", format!("{ok} ok · {bad} failed")),
            row![
                txt("Changes", 12.5, MUTED),
                fill(),
                if self.diff_live() == (0, 0) {
                    txt("none yet", 12.5, FAINT).into()
                } else {
                    let (a, r) = self.diff_live();
                    self.diff_chip(a, r, 12.5)
                }
            ]
            .align_y(Alignment::Center)
        ]
        .spacing(8);

        // memory + model
        let mem = column![
            self.kv("Messages stored", fmt_n(total_msgs.max(self.messages.len()))),
            self.kv(
                "Summarised up to",
                self.cur_conv()
                    .map(|c| if c.summarized_upto > 0 {
                        format!("message #{}", c.summarized_upto)
                    } else {
                        "nothing yet".into()
                    })
                    .unwrap_or_else(|| "—".into())
            ),
            self.kv(
                "Compaction",
                if self.compaction.is_some() { "queued after this turn".into() } else { "up to date".to_string() }
            ),
            self.kv("Semantic index", crate::neural::status())
        ]
        .spacing(8);
        let model = if let Some(r) = self.remote() {
            let ours = r.ep.id == crate::engine::ENGINE_ID;
            let name = if ours { self.eng_name(&r.model) } else { r.model.clone() };
            let via = if ours { "Nightperch Engine".to_string() } else { r.ep.name.clone() };
            column![self.kv("Name", short(&name, 34)), self.kv("Running on", via), self.kv("Window", fmt_n(win))]
                .spacing(8)
        } else {
            column![
                self.kv(
                    "Model",
                    match &self.server {
                        Server::On { model, .. } => {
                            let (n, q) = crate::hf::pretty(model);
                            if q.is_empty() {
                                n
                            } else {
                                format!("{n} · {q}")
                            }
                        }
                        _ => "not loaded".into(),
                    }
                ),
                self.kv("Window", fmt_n(win)),
                self.kv("KV cache", format!("K {} · V {}", cfg.kv_k, cfg.kv_v)),
                self.kv("Flash attention", cfg.flash_attn.clone()),
                self.kv("GPU layers", if cfg.gpu_layers < 0 { "all".to_string() } else { cfg.gpu_layers.to_string() })
            ]
            .spacing(8)
        };
        let c: Column<'_, Msg> = column![
            section("Context window", stats.into()),
            rule(),
            section("Activity", act.into()),
            rule(),
            section("Memory", mem.into()),
            rule(),
            section("Model", model.into())
        ]
        .spacing(12)
        .width(Length::Fill)
        .padding(pad(8.0, 8.0));
        scrollable(container(c).padding(Padding { right: 8.0, ..Padding::ZERO })).style(theme::scroll_style).into()
    }

    fn inspector(&self) -> El<'_> {
        let mut c: Column<'_, Msg> = column![].spacing(12).width(Length::Fill).padding(pad(8.0, 8.0));
        // tools
        let p = self.perms();
        let has_ws = self.has_folder();
        let mut t: Column<'_, Msg> = column![].spacing(8);
        for (k, label, ic, on, needs_ws) in [
            ("read", "Read files", "file", p.read, true),
            ("write", "Write files", "pencil", p.write, true),
            ("shell", "Run commands", "terminal", p.shell, true),
            ("browser", "Browser control", "pointer", p.browser, false),
            ("computer", "PC control", "monitor", p.computer, false),
            ("mcp", "MCP tools", "plug", p.mcp, false),
        ] {
            let dis = needs_ws && !has_ws;
            t = t.push(
                row![
                    icon(ic, 15.0, if dis { FAINT } else { MUTED }),
                    txt(label, 13.5, if dis { FAINT } else { TEXT }),
                    fill(),
                    if dis {
                        txt("needs a folder", 11.5, FAINT).into()
                    } else {
                        self.switch(k, on, Some(Msg::TogglePerm(k)))
                    }
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            );
        }
        t = t.push(
            row![
                icon("shield", 15.0, MUTED),
                txt("Ask before acting", 13.5, TEXT),
                fill(),
                self.switch("approval", p.approval == Approval::Ask, Some(Msg::ToggleApproval))
            ]
            .spacing(10)
            .align_y(Alignment::Center),
        );
        let scope = match self.cur_ws() {
            Some(w) if w.has_folder() => {
                format!("Applies to every thread in “{}”. File and shell access is confined to its folder.", w.name)
            }
            Some(w) => format!(
                "Applies to every thread in “{}”. Link a folder in its settings for file and shell tools.",
                w.name
            ),
            None => String::new(),
        };
        t = t.push(txt(scope, 12.0, FAINT));
        c = c.push(section("Tools", t.into()));
        // group
        let cur_ws = self.cur_conv().and_then(|c| c.ws_id.clone());
        let mut grp = row![].spacing(6);
        let mut grp_rows = column![].spacing(6);
        let mut n = 0;
        for w in &self.workspaces {
            let act = cur_ws.as_deref() == Some(&w.id);
            grp = grp.push(self.tap(
                &format!("g{}", w.id),
                txt(short(&w.name, 14), 13.0, if act { TEXT } else { MUTED }),
                Some(Msg::MoveConv(Some(w.id.clone()))),
                Look::chip(act).p(pad(5.0, 12.0)),
            ));
            n += 1;
            if n % 3 == 0 {
                grp_rows = grp_rows.push(grp);
                grp = row![].spacing(6);
            }
        }
        grp_rows = grp_rows.push(grp);
        c = c.push(rule()).push(section("Move this chat to", grp_rows.into()));
        if self.cur.is_some() {
            c = c.push(rule()).push(self.btn(
                "delconv",
                Some("trash"),
                "Delete conversation",
                self.cur.clone().map(Msg::DeleteConv),
                Look::danger().w(Length::Fill),
                RED,
            ));
        }
        scrollable(container(c).padding(Padding { right: 8.0, ..Padding::ZERO })).style(theme::scroll_style).into()
    }
}

/// A titled block inside a popover: the popover is the only frame.
fn section<'a>(title: &str, body: El<'a>) -> El<'a> {
    column![txt(title.to_string(), 11.5, FAINT), body].spacing(10).width(Length::Fill).into()
}
fn rule<'a>() -> El<'a> {
    container(space())
        .width(Length::Fill)
        .height(1)
        .style(|_| container::Style {
            background: Some(Background::Color(fa(theme::cur_fade(), alpha(Color::WHITE, 0.06)))),
            ..Default::default()
        })
        .into()
}

pub fn cache_line(prompt: u32, cached: u32) -> String {
    format!(
        "Prompt cache {:.0}% · {} of {} tokens reused",
        cached as f32 / prompt.max(1) as f32 * 100.0,
        fmt_n(cached as usize),
        fmt_n(prompt as usize)
    )
}
fn stat_line(s: &Stat) -> String {
    let mut parts = vec![];
    if s.tok_s > 0.0 {
        parts.push(format!("{:.1} tok/s · {} tokens", s.tok_s, s.tokens));
    }
    if s.prompt > 0 {
        parts.push(cache_line(s.prompt, s.cached));
    }
    parts.join("  ·  ")
}
pub fn short(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n.saturating_sub(1)).collect::<String>().trim_end())
    }
}
pub fn ago(ts: i64) -> String {
    let d = (crate::data::now() - ts).max(0);
    if d < 60 {
        "now".into()
    } else if d < 3600 {
        format!("{}m", d / 60)
    } else if d < 86400 {
        format!("{}h", d / 3600)
    } else {
        format!("{}d", d / 86400)
    }
}

pub fn fmt_secs(s: f32) -> String {
    if s < 1.0 {
        "<1s".into()
    } else if s < 60.0 {
        format!("{:.0}s", s)
    } else {
        format!("{}m {}s", (s / 60.0) as u32, (s % 60.0) as u32)
    }
}

pub fn fmt_k(n: usize) -> String {
    if n >= 10_000 {
        format!("{:.0}k", n as f32 / 1000.0)
    } else if n >= 1000 {
        format!("{:.1}k", n as f32 / 1000.0)
    } else {
        n.to_string()
    }
}
pub fn fmt_n(n: usize) -> String {
    let s = n.to_string();
    let mut o = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            o.push(',');
        }
        o.push(c);
    }
    o
}
