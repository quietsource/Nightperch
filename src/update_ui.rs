//! The "update available" button in the sidebar and the card it opens.
use crate::app::{App, Msg, RtState, Server};
use crate::icons::icon;
use crate::theme::{self, *};
use crate::ui::{bold, pad, txt, Look};
use crate::update::{self, Event, Release, CURRENT};
use iced::widget::{column, container, markdown, mouse_area, row, scrollable, space, stack, Column};
use iced::{task, Alignment, Color, Length, Padding, Task};

type El<'a> = iced::Element<'a, Msg>;

#[derive(Default)]
pub struct Update {
    pub release: Option<Release>,
    pub open: bool,
    notes: Vec<markdown::Item>,
    /// how far the download is, while it runs
    progress: Option<f32>,
    failed: Option<String>,
    job: Option<task::Handle>,
    /// the installed llama.cpp build and a newer one there is
    pub llama: Option<(String, String)>,
    pub llama_open: bool,
}

impl App {
    pub(crate) fn update_found(&mut self, r: Release) {
        self.update.notes = markdown::parse(&r.notes).collect();
        self.update.release = Some(r);
    }

    pub(crate) fn llama_found(&mut self, have: String, newest: String) {
        self.update.llama = Some((have, newest));
        // asked about straight away, unless something else is already being asked
        self.update.llama_open = !self.update.open;
    }

    pub(crate) fn llama_start(&mut self) -> Task<Msg> {
        if matches!(self.rt, RtState::Installing(_)) { return Task::none(); }
        self.update.llama_open = false;
        // the old build's files are removed once the new one works, so nothing may be running from it
        crate::runtime::stop();
        self.server = Server::Off;
        self.start_install()
    }

    pub(crate) fn llama_button(&self) -> Option<El<'_>> {
        let (_, tag) = self.update.llama.as_ref()?;
        let (label, press) = match &self.rt {
            RtState::Installing(_) => (format!("Updating llama.cpp… {:.0}%", self.rt_progress * 100.0), Msg::Noop),
            _ => (format!("llama.cpp update · {tag}"), Msg::LlamaOpen),
        };
        let body = row![icon("download", 14.0, PRIMARY), txt(label, 12.5, TEXT)].spacing(8).align_y(Alignment::Center);
        Some(self.tap("llamaupd", body, Some(press), Look { base: PRIMARY_DIM, hover: lerp(PRIMARY_DIM, PRIMARY, 0.2), line: Color::TRANSPARENT, line_hover: Color::TRANSPARENT, radius: 14.0, pad: pad(10.0, 12.0), width: Length::Fill }))
    }

    pub(crate) fn llama_layer(&self) -> Option<El<'_>> {
        if !self.update.llama_open { return None; }
        let (have, tag) = self.update.llama.as_ref()?;
        let body = column![
            bold("A newer llama.cpp is available", 18.0, TEXT),
            txt(format!("You have {have}; the newest is {tag}. Newer builds run newer models. A loaded llama.cpp model is unloaded while it updates."), 13.5, MUTED),
            txt("Nightperch looks on github.com/ggml-org/llama.cpp once, when it starts.", 12.0, FAINT),
            row![space().width(Length::Fill),
                self.btn("llama-later", None, "Not now", Some(Msg::LlamaClose), Look::tonal().p(pad(9.0, 18.0)), TEXT),
                self.btn("llama-go", Some("download"), "Update", Some(Msg::LlamaStart), Look::primary().p(pad(9.0, 22.0)), ON_PRIMARY)].spacing(10),
        ].spacing(14);
        let card = mouse_area(container(body).width(Length::Fixed(460.0)).padding(24).style(theme::floating(hex(0x1D2127), 22.0))).on_press(Msg::Noop);
        let shade = mouse_area(container(space()).width(Length::Fill).height(Length::Fill).style(|_| container::Style { background: Some(alpha(Color::BLACK, 0.55).into()), ..Default::default() })).on_press(Msg::LlamaClose);
        Some(stack![shade, container(card).center_x(Length::Fill).center_y(Length::Fill)].into())
    }

    pub(crate) fn update_start(&mut self) -> Task<Msg> {
        let Some(r) = self.update.release.clone() else { return Task::none() };
        if self.update.progress.is_some() { return Task::none(); }
        self.update.failed = None;
        self.update.progress = Some(0.0);
        let (t, h) = Task::run(update::download(r), Msg::Updating).abortable();
        self.update.job = Some(h);
        t
    }

    pub(crate) fn update_cancel(&mut self) {
        if let Some(h) = self.update.job.take() { h.abort(); }
        self.update.progress = None;
    }

    pub(crate) fn updating(&mut self, e: Event) -> Task<Msg> {
        // a cancelled download may still have had a word on the way
        if self.update.progress.is_none() { return Task::none(); }
        match e {
            Event::Progress(p) => self.update.progress = Some(p),
            Event::Failed(why) => { self.update.progress = None; self.update.failed = Some(why); self.update.open = true; }
            Event::Ready(file) => {
                let Some(r) = self.update.release.as_ref() else { return Task::none() };
                match update::install(&file, r) {
                    Ok(()) => return self.update(Msg::Quit),
                    Err(why) => { self.update.progress = None; self.update.failed = Some(why); self.update.open = true; }
                }
            }
        }
        Task::none()
    }

    /// Sits above the sidebar's entries while there is something newer.
    pub(crate) fn update_button(&self) -> Option<El<'_>> {
        let r = self.update.release.as_ref()?;
        let label = match self.update.progress { Some(p) => format!("Updating… {:.0}%", p * 100.0), None => format!("Update available · {}", r.version) };
        let body = row![icon("download", 14.0, PRIMARY), txt(label, 12.5, TEXT)].spacing(8).align_y(Alignment::Center);
        Some(self.tap("upd", body, Some(Msg::UpdateOpen), Look { base: PRIMARY_DIM, hover: lerp(PRIMARY_DIM, PRIMARY, 0.2), line: Color::TRANSPARENT, line_hover: Color::TRANSPARENT, radius: 14.0, pad: pad(10.0, 12.0), width: Length::Fill }))
    }

    pub(crate) fn update_layer(&self) -> Option<El<'_>> {
        if !self.update.open { return None; }
        let u = &self.update;
        let r = u.release.as_ref()?;
        let notes = markdown::view(&u.notes, markdown::Settings::with_text_size(13.5, &theme::theme())).map(Msg::Link);
        let mut body: Column<'_, Msg> = column![
            bold(format!("Nightperch {} is available", r.version), 18.0, TEXT),
            txt(format!("You have {CURRENT}. The download is {}.", crate::hf::human(r.size)), 13.0, MUTED),
            container(scrollable(container(notes).padding(Padding { right: 14.0, ..Padding::ZERO })).style(theme::scroll_style)).max_height(300.0),
        ].spacing(14);
        if let Some(why) = &u.failed { body = body.push(txt(why.clone(), 13.0, AMBER)); }
        match u.progress {
            Some(p) => body = body
                .push(txt(format!("Downloading… {:.0}%. Nightperch will close, install and open again.", p * 100.0), 12.5, MUTED))
                .push(self.bar(p, PRIMARY, 6.0))
                .push(row![space().width(Length::Fill), self.btn("upd-stop", None, "Cancel", Some(Msg::UpdateCancel), Look::tonal().p(pad(9.0, 18.0)), TEXT)]),
            None => body = body
                .push(txt(format!("Nightperch looks for a new release on github.com/{} only once, when it starts. The download is checked against the release's SHA-256 before it runs.", update::REPO), 12.0, FAINT))
                .push(row![space().width(Length::Fill),
                    self.btn("upd-later", None, "Not now", Some(Msg::UpdateClose), Look::tonal().p(pad(9.0, 18.0)), TEXT),
                    self.btn("upd-go", Some("download"), "Update", Some(Msg::UpdateStart), Look::primary().p(pad(9.0, 22.0)), ON_PRIMARY)].spacing(10)),
        }
        let card = mouse_area(container(body).width(Length::Fixed(520.0)).padding(24).style(theme::floating(hex(0x1D2127), 22.0))).on_press(Msg::Noop);
        let shade = mouse_area(container(space()).width(Length::Fill).height(Length::Fill).style(|_| container::Style { background: Some(alpha(Color::BLACK, 0.55).into()), ..Default::default() })).on_press(Msg::UpdateClose);
        Some(stack![shade, container(card).center_x(Length::Fill).center_y(Length::Fill)].into())
    }
}
