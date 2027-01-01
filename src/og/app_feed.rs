//! The studios as scrolling chats, their queues, and the gallery grid.
use super::*;
use iced::widget::{column, keyed, row};
use iced::widget::canvas::{self, Canvas, Frame, Geometry};
use iced::widget::{opaque, Space};
use iced::{mouse, ContentFit, Point, Rectangle, Renderer, Size, Theme};

const CARD_W: f32 = 520.0;
const FEED_W: f32 = 820.0;

pub fn job_kind(screen: Screen) -> Option<JobKind> {
    match screen {
        Screen::Images => Some(JobKind::Image),
        Screen::Audio => Some(JobKind::Audio),
        Screen::Video => Some(JobKind::Video),
        Screen::Model3d => Some(JobKind::Model3d),
        _ => None,
    }
}

fn kind_screen(kind: JobKind) -> Screen {
    match kind {
        JobKind::Image => Screen::Images,
        JobKind::Audio => Screen::Audio,
        JobKind::Video => Screen::Video,
        JobKind::Model3d => Screen::Model3d,
    }
}

/// The size a result takes on screen, shared by its animation so it swaps in place.
fn frame_size(kind: &str, width: u32, height: u32) -> (f32, f32) {
    match kind {
        "video" => (CARD_W, CARD_W * media::VIDEO_H as f32 / media::VIDEO_W as f32),
        "audio" => (CARD_W, 220.0),
        "3d" => (CARD_W, 400.0),
        _ => {
            let ratio = height.max(1) as f32 / width.max(1) as f32;
            let h = (CARD_W * ratio).min(520.0);
            (h / ratio, h)
        }
    }
}

fn clock(secs: f32) -> String {
    let s = secs.max(0.0) as u32;
    format!("{}:{:02}", s / 60, s % 60)
}

fn key_of(id: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    id.hash(&mut h);
    h.finish()
}

fn brief(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_string()
    } else {
        format!("{}…", text.chars().take(max).collect::<String>())
    }
}

/// A waveform that fills as it plays; clicking it plays from there.
struct Wave {
    item: GalleryItem,
    peaks: Arc<Vec<f32>>,
    secs: f32,
    played: f32,
}

impl canvas::Program<Msg> for Wave {
    type State = ();

    fn update(&self, _: &mut (), event: &iced::Event, bounds: Rectangle, cursor: mouse::Cursor) -> Option<canvas::Action<Msg>> {
        if let iced::Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) = event {
            let at = cursor.position_in(bounds)?;
            let from = (at.x / bounds.width).clamp(0.0, 1.0) * self.secs;
            return Some(canvas::Action::publish(Msg::AudioSeek(self.item.clone(), from)).and_capture());
        }
        None
    }

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: mouse::Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let n = self.peaks.len().max(1) as f32;
        let step = bounds.width / n;
        for (i, p) in self.peaks.iter().enumerate() {
            let h = (p * bounds.height).max(2.0);
            let lit = (i as f32 + 0.5) / n <= self.played;
            frame.fill_rectangle(
                Point::new(i as f32 * step, (bounds.height - h) * 0.5),
                Size::new((step * 0.65).max(1.0), h),
                if lit { TEAL } else { alpha(MUTED, 0.45) },
            );
        }
        vec![frame.into_geometry()]
    }

    fn mouse_interaction(&self, _: &(), bounds: Rectangle, cursor: mouse::Cursor) -> mouse::Interaction {
        if cursor.is_over(bounds) { mouse::Interaction::Pointer } else { mouse::Interaction::default() }
    }
}

impl App {
    fn of_kind<'a>(&'a self, kind: &'a str) -> impl Iterator<Item = &'a GalleryItem> {
        self.gallery.iter().filter(move |g| g.kind == kind)
    }

    /// Decode whatever the screen is about to show and hasn't got yet.
    pub(super) fn want_media(&mut self) -> Task<Msg> {
        let mut wanted: Vec<(GalleryItem, bool)> = Vec::new();
        if let Some(ViewingState::Media { item }) = &self.viewing {
            wanted.push((item.clone(), item.kind == "video"));
        } else if self.screen == Screen::Gallery {
            wanted.extend(self.gallery.iter().filter(|g| g.kind != "image").map(|g| (g.clone(), false)));
        } else if let Some(kind) = job_kind(self.screen) {
            if kind != JobKind::Image {
                // the newest videos play by themselves
                let shown = self.of_kind(kind.db_key()).take(self.feed_limit).enumerate();
                wanted.extend(shown.map(|(i, g)| (g.clone(), kind == JobKind::Video && i < 2)));
            }
        }
        let mut tasks = Vec::new();
        for (item, play) in wanted {
            let have = match self.media.get(&item.id) {
                None => false,
                Some(Media::Video { complete, .. }) => *complete || !play,
                Some(_) => true,
            };
            if !have && self.loading.insert(item.id.clone()) {
                tasks.push(self.load_media(item, play));
            }
        }
        Task::batch(tasks)
    }

    fn load_media(&self, item: GalleryItem, play: bool) -> Task<Msg> {
        let id = item.id.clone();
        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || media::load(&item, play))
                    .await
                    .unwrap_or_else(|e| Media::Unavailable(e.to_string()))
            },
            move |m| Msg::MediaLoaded(id.clone(), m),
        )
    }

    pub(super) fn play_video(&mut self, id: &str) -> Task<Msg> {
        let Some(item) = self.gallery.iter().find(|g| g.id == id).cloned() else { return Task::none() };
        // whole videos are large in memory, so only a few stay decoded
        let others: Vec<String> = self
            .media
            .iter()
            .filter(|(k, m)| k.as_str() != id && matches!(m, Media::Video { complete: true, .. }))
            .map(|(k, _)| k.clone())
            .collect();
        for k in others.iter().skip(3) {
            self.media.remove(k);
        }
        if self.loading.insert(item.id.clone()) {
            return self.load_media(item, true);
        }
        Task::none()
    }

    pub(super) fn animating(&self) -> bool {
        let moving = self.active_job.is_some() || {
            let now = self.player.now();
            !now.id.is_empty() && !now.done && !now.paused
        };
        let videos = matches!(self.screen, Screen::Video | Screen::Gallery) || matches!(self.viewing, Some(ViewingState::Media { .. }));
        moving || (videos && self.media.values().any(|m| matches!(m, Media::Video { complete: true, .. })))
    }

    fn action<'a>(&self, label: &'a str, msg: Msg) -> Element<'a, Msg> {
        self.chip_btn(label, false, msg)
    }

    /// The result itself: picture, playing video, sound or turnable model.
    fn result_view<'a>(&'a self, item: &'a GalleryItem, w: f32, h: f32) -> Element<'a, Msg> {
        let waiting = |text: String| -> Element<'a, Msg> {
            container(txt(text, 12.5, FAINT))
                .width(Length::Fixed(w))
                .height(Length::Fixed(h))
                .center_x(Length::Fixed(w))
                .center_y(Length::Fixed(h))
                .into()
        };
        if item.kind == "image" {
            return button(image(image::Handle::from_path(&item.file_path)).width(Length::Fixed(w)).height(Length::Fixed(h)))
                .padding(0)
                .style(|_, _| button::Style::default())
                .on_press(Msg::GalleryOpen(item.clone()))
                .into();
        }
        match self.media.get(&item.id) {
            None => waiting("Loading…".into()),
            Some(Media::Unavailable(why)) => waiting(why.clone()),
            Some(Media::Mesh { mesh, .. }) => mesh_view::view_mesh(mesh.clone(), Length::Fixed(w), Length::Fixed(h)),
            Some(Media::Video { frames, complete }) => {
                let n = if *complete { (self.anim_t * media::VIDEO_FPS) as usize % frames.len() } else { 0 };
                let picture = image(frames[n].clone()).width(Length::Fixed(w)).height(Length::Fixed(h));
                if *complete {
                    picture.into()
                } else {
                    let play = container(container(icon("play", 22.0, Color::WHITE)).padding(14).style(card_plain(alpha(Color::BLACK, 0.55), 999.0)))
                        .width(Length::Fixed(w))
                        .height(Length::Fixed(h))
                        .center_x(Length::Fixed(w))
                        .center_y(Length::Fixed(h));
                    button(stack![picture, play])
                        .padding(0)
                        .style(|_, _| button::Style::default())
                        .on_press(Msg::PlayVideo(item.id.clone()))
                        .into()
                }
            }
            Some(Media::Audio { peaks, secs }) => {
                let now = self.player.now();
                let mine = now.id == item.id;
                let playing = mine && !now.done && !now.paused;
                let at = if mine && !now.done { now.secs } else { 0.0 };
                let toggle = button(icon(if playing { "pause" } else { "play" }, 18.0, ON_PRIMARY))
                    .padding(12)
                    .style(|_, _| button::Style {
                        background: Some(Background::Color(PRIMARY)),
                        border: Border { radius: 999.0.into(), ..Default::default() },
                        ..Default::default()
                    })
                    .on_press(Msg::AudioToggle(item.clone()));
                let wave = Canvas::new(Wave { item: item.clone(), peaks: peaks.clone(), secs: *secs, played: at / secs.max(0.01) })
                    .width(Length::Fill)
                    .height(Length::Fixed(120.0));
                let time = match now.error.filter(|_| mine) {
                    Some(e) => txt(e, 11.5, RED),
                    None => txt(format!("{} / {}", clock(at), clock(*secs)), 11.5, MUTED),
                };
                container(row![toggle, column![wave, time].spacing(4).width(Length::Fill)].spacing(14).align_y(Alignment::Center))
                    .padding(Padding::from([0.0, 18.0]))
                    .width(Length::Fixed(w))
                    .height(Length::Fixed(h))
                    .center_y(Length::Fixed(h))
                    .into()
            }
        }
    }

    /// A card with the result and the prompt that made it attached underneath.
    fn result_card<'a>(&'a self, item: &'a GalleryItem) -> Element<'a, Msg> {
        let (w, h) = frame_size(&item.kind, item.width, item.height);
        let mut details = item.model_name.clone();
        if item.kind == "image" {
            details.push_str(&format!(" · {}×{}", item.width, item.height));
        }
        details.push_str(&format!(" · seed {}", item.seed));
        let actions = row![
            self.action("Open", Msg::GalleryOpen(item.clone())),
            self.action("Vary", Msg::GalleryVary(item.clone())),
            self.action("Reuse", Msg::GalleryReuse(item.clone())),
            self.action("Show in folder", Msg::Reveal(item.clone())),
            self.action("Export", Msg::GalleryExport(item.clone())),
            self.action("Delete", Msg::GalleryDelete(item.id.clone())),
        ]
        .spacing(2);
        let prompt = column![txt(item.prompt.clone(), 13.5, TEXT), txt(details, 11.5, FAINT), actions]
            .spacing(6)
            .width(Length::Fixed(w.max(440.0)));
        container(column![self.result_view(item, w, h), prompt].spacing(10).align_x(Alignment::Center))
            .padding(14)
            .style(card_tonal(SURFACE, 18.0))
            .into()
    }

    /// The same card while its result is still being made.
    fn pending_card<'a>(&'a self, job: &'a QueueJob) -> Element<'a, Msg> {
        let (w, h) = frame_size(job.kind.db_key(), job.width, job.height);
        let width = w.max(440.0);
        let top: Element<'a, Msg> = if let Some(error) = &job.failed {
            container(column![icon("x", 20.0, RED), txt(error.clone(), 12.5, RED)].spacing(8).align_x(Alignment::Center))
                .padding(16)
                .width(Length::Fixed(w))
                .center_x(Length::Fixed(w))
                .into()
        } else {
            crate::pixels::GenPlaceholder::view(self.anim_t, job.progress, w, h)
        };
        let mut foot = column![txt(job.prompt.clone(), 13.5, TEXT)].spacing(8).width(Length::Fixed(width));
        if job.failed.is_some() {
            foot = foot.push(self.action("Dismiss", Msg::DismissJob(job.id.clone())));
        } else {
            foot = foot.push(progress_bar(0.0..=1.0, job.progress).girth(4.0)).push(
                row![
                    txt(job.status.clone(), 12.5, MUTED),
                    space().width(10),
                    txt(job.eta_text(), 12.0, FAINT),
                    space().width(Length::Fill),
                    self.action("Cancel", Msg::CancelJob(job.id.clone())),
                ]
                .align_y(Alignment::Center),
            );
        }
        container(column![top, foot].spacing(10).align_x(Alignment::Center))
            .padding(14)
            .style(card_tonal(SURFACE, 18.0))
            .into()
    }

    fn folder_row(&self, kind: JobKind) -> Element<'_, Msg> {
        let dir = self.settings.output_dir(kind.db_key());
        let full = dir.to_string_lossy().to_string();
        let count = full.chars().count();
        let shown = if count > 38 { format!("…{}", full.chars().skip(count - 37).collect::<String>()) } else { full };
        let pick = button(row![icon("folder", 14.0, MUTED), txt(shown, 12.5, TEXT)].spacing(8).align_y(Alignment::Center))
            .padding(Padding::from([8.0, 12.0]))
            .style(|_, status| button::Style {
                background: Some(Background::Color(if matches!(status, button::Status::Hovered) { SURFACE3 } else { SURFACE2 })),
                border: Border { radius: 10.0.into(), ..Default::default() },
                ..Default::default()
            })
            .on_press(Msg::PickOutDir(kind));
        row![pick, self.action("Open folder", Msg::OpenOutDir(kind))].spacing(4).align_y(Alignment::Center).into()
    }

    /// Title, model and folder on top; the conversation; the composer underneath.
    pub(super) fn studio<'a>(
        &'a self,
        kind: JobKind,
        model: Element<'a, Msg>,
        hint: (&'a str, &'a str),
        composer: Element<'a, Msg>,
    ) -> Element<'a, Msg> {
        let top = row![bold(kind_screen(kind).label(), 18.0, TEXT), space().width(6), model, self.folder_row(kind)]
            .spacing(10)
            .align_y(Alignment::Center);

        let key = kind.db_key();
        let total = self.of_kind(key).count();
        let mut items: Vec<&GalleryItem> = self.of_kind(key).take(self.feed_limit).collect();
        items.reverse();
        let mut feed = Column::new().spacing(22).width(Length::Fill).max_width(FEED_W).align_x(Alignment::Center);
        if total > items.len() {
            feed = feed.push(self.action("Show older", Msg::ShowOlder));
        }
        let mut empty = items.is_empty();
        // keyed, so a turned model stays turned when newer cards arrive
        let mut cards = keyed::Column::new().spacing(22).align_items(Alignment::Center);
        for item in items {
            cards = cards.push(key_of(&item.id), self.result_card(item));
        }
        // oldest first; a job takes its place in the chat when its turn comes
        for job in self.queue.iter().rev().filter(|j| j.kind == kind) {
            if job.failed.is_some() || self.active_job.as_deref() == Some(job.id.as_str()) {
                cards = cards.push(key_of(&job.id), self.pending_card(job));
                empty = false;
            }
        }
        feed = feed.push(cards);
        let stage: Element<'a, Msg> = if empty {
            container(column![bold(hint.0, 22.0, TEXT), txt(hint.1, 13.0, FAINT)].spacing(6).align_x(Alignment::Center))
                .width(Length::Fill)
                .height(Length::Fill)
                .center_x(Length::Fill)
                .center_y(Length::Fill)
                .into()
        } else {
            scrollable(container(feed).center_x(Length::Fill).padding(Padding { top: 8.0, bottom: 8.0, left: 4.0, right: 14.0 }))
                .anchor_bottom()
                .style(scroll_style)
                .width(Length::Fill)
                .height(Length::Fill)
                .into()
        };
        column![top, stage, container(composer).width(Length::Fill).center_x(Length::Fill)]
            .spacing(8)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn waiting(&self, kind: JobKind) -> impl Iterator<Item = &QueueJob> {
        self.queue.iter().rev().filter(move |j| j.kind == kind && !j.done && j.failed.is_none())
    }

    /// One sidebar card per studio with work outstanding, like the downloads card.
    pub(super) fn view_queue_indicators(&self) -> Vec<Element<'_, Msg>> {
        [JobKind::Image, JobKind::Audio, JobKind::Video, JobKind::Model3d]
            .into_iter()
            .filter_map(|kind| {
                let mut jobs = self.waiting(kind);
                let first = jobs.next()?;
                let count = 1 + jobs.count();
                let active = self.active_job.as_deref() == Some(first.id.as_str());
                let right = if active {
                    let pct = format!("{:.0}%", first.progress * 100.0);
                    if count > 1 { format!("{pct} (+{})", count - 1) } else { pct }
                } else {
                    format!("{count} queued")
                };
                let body = column![
                    row![
                        icon(kind_screen(kind).icon(), 14.0, if active { PRIMARY } else { MUTED }),
                        txt(brief(&first.prompt, 18), 12.5, TEXT).width(Length::Fill),
                        txt(right, 11.5, MUTED),
                    ]
                    .spacing(8)
                    .align_y(Alignment::Center),
                    progress_bar(0.0..=1.0, first.progress).girth(3.0),
                ]
                .spacing(8);
                let open = self.queue_panel == Some(kind);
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
                        .on_press(Msg::ToggleQueuePanel(kind))
                        .into(),
                )
            })
            .collect()
    }

    pub(super) fn view_queue_panel(&self, kind: JobKind) -> Option<Element<'_, Msg>> {
        let mut rows = Column::new().spacing(14).width(Length::Fill);
        let mut any = false;
        for job in self.waiting(kind) {
            any = true;
            let active = self.active_job.as_deref() == Some(job.id.as_str());
            let status = if active { format!("{} {}", job.status, job.eta_text()) } else { "Queued".into() };
            let top = row![
                txt(brief(&job.prompt, 70), 13.5, TEXT).width(Length::Fill),
                button(icon("x", 13.0, MUTED))
                    .padding(6)
                    .style(|_, _| button::Style::default())
                    .on_press(Msg::CancelJob(job.id.clone())),
            ]
            .align_y(Alignment::Center);
            rows = rows.push(column![top, progress_bar(0.0..=1.0, job.progress).girth(3.0), txt(status, 11.5, FAINT)].spacing(6));
        }
        if !any {
            return None;
        }
        let head = bold(format!("{} queue", kind_screen(kind).label()), 14.0, TEXT);
        let panel = container(column![head, scrollable(rows).style(scroll_style).height(Length::Shrink)].spacing(14))
            .padding(16)
            .width(Length::Fixed(340.0))
            .max_height(420.0)
            .style(|_| container::Style {
                background: Some(Background::Color(hex(0x202024))),
                border: Border { color: alpha(Color::WHITE, 0.07), width: 1.0, radius: 16.0.into() },
                shadow: iced::Shadow { color: Color { a: 0.5, ..Color::BLACK }, offset: iced::Vector::new(0.0, 8.0), blur_radius: 28.0 },
                ..Default::default()
            });
        let placed = container(opaque(panel))
            .align_x(Alignment::Start)
            .align_y(Alignment::End)
            .width(Length::Fill)
            .height(Length::Fill)
            .padding(Padding { left: 10.0, bottom: 18.0, top: 0.0, right: 0.0 });
        let scrim = mouse_area(container(Space::new()).width(Length::Fill).height(Length::Fill)).on_press(Msg::ToggleQueuePanel(kind));
        Some(stack![scrim, placed].width(Length::Fill).height(Length::Fill).into())
    }

    fn tile<'a>(&'a self, item: &'a GalleryItem) -> Element<'a, Msg> {
        const H: f32 = 220.0;
        let fill = |content: Element<'a, Msg>| -> Element<'a, Msg> {
            container(content).width(Length::Fill).height(Length::Fixed(H)).center_x(Length::Fill).center_y(Length::Fixed(H)).clip(true).into()
        };
        let picture = |handle: image::Handle| -> Element<'a, Msg> {
            image(handle).width(Length::Fill).height(Length::Fixed(H)).content_fit(ContentFit::Cover).into()
        };
        let preview = if item.kind == "image" {
            fill(picture(image::Handle::from_path(&item.file_path)))
        } else {
            match self.media.get(&item.id) {
                Some(Media::Video { frames, .. }) => fill(picture(frames[0].clone())),
                Some(Media::Mesh { still, .. }) => fill(image(still.clone()).height(Length::Fixed(H)).into()),
                Some(Media::Audio { peaks, secs }) => fill(
                    container(
                        Canvas::new(Wave { item: item.clone(), peaks: peaks.clone(), secs: *secs, played: 0.0 })
                            .width(Length::Fill)
                            .height(Length::Fixed(70.0)),
                    )
                    .padding(16)
                    .into(),
                ),
                Some(Media::Unavailable(why)) => fill(txt(why.clone(), 11.5, FAINT).into()),
                None => fill(txt("Loading…", 12.0, FAINT).into()),
            }
        };
        let label = row![
            icon(match item.kind.as_str() { "video" => "video", "audio" => "music", "3d" => "box", _ => "image" }, 12.0, FAINT),
            txt(brief(&item.prompt, 26), 12.0, TEXT),
        ]
        .spacing(7)
        .align_y(Alignment::Center);
        let open = button(column![preview, container(label).padding(10)])
            .padding(0)
            .width(Length::Fill)
            .style(|_, status| button::Style {
                background: Some(Background::Color(if matches!(status, button::Status::Hovered) { SURFACE2 } else { SURFACE })),
                border: Border { color: alpha(Color::WHITE, 0.045), width: 1.0, radius: 12.0.into() },
                ..Default::default()
            })
            .on_press(Msg::GalleryOpen(item.clone()));
        container(open).width(Length::Fill).clip(true).into()
    }

    pub(super) fn view_gallery(&self) -> Element<'_, Msg> {
        let mut col = Column::new().spacing(12).width(Length::Fill);
        col = col.push(
            row![bold("Gallery", 22.0, TEXT), space().width(12), txt(format!("{} items", self.gallery.len()), 13.0, FAINT)]
                .align_y(Alignment::Center),
        );
        if self.gallery.is_empty() {
            col = col.push(txt("Everything you generate appears here.", 13.5, MUTED));
        }
        for chunk in self.gallery.chunks(4) {
            let mut r = row![].spacing(12).width(Length::Fill);
            for item in chunk {
                r = r.push(self.tile(item));
            }
            for _ in chunk.len()..4 {
                r = r.push(space().width(Length::Fill));
            }
            col = col.push(r);
        }
        scrollable(container(col).padding(Padding { right: 14.0, ..Padding::ZERO }))
            .style(scroll_style)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    /// One result on its own page, for anything that isn't a still image.
    pub(super) fn view_media_viewer<'a>(&'a self, item: &'a GalleryItem) -> Element<'a, Msg> {
        let top = row![
            self.tonal_btn("← Back", Msg::GalleryClose),
            space().width(Length::Fill),
            self.tonal_btn("Vary seed", Msg::GalleryVary(item.clone())),
            self.tonal_btn("Reuse settings", Msg::GalleryReuse(item.clone())),
            self.tonal_btn("Show in folder", Msg::Reveal(item.clone())),
            self.primary_btn("Export", Msg::GalleryExport(item.clone())),
            self.tonal_btn("Delete", Msg::GalleryDelete(item.id.clone())),
        ]
        .spacing(6);
        let body: Element<'a, Msg> = match self.media.get(&item.id) {
            Some(Media::Mesh { mesh, .. }) => mesh_view::view_mesh(mesh.clone(), Length::Fill, Length::Fill),
            _ => {
                let (w, h) = frame_size(&item.kind, item.width, item.height);
                container(self.result_view(item, w * 1.4, h * 1.4))
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .center_x(Length::Fill)
                    .center_y(Length::Fill)
                    .into()
            }
        };
        let meta = txt(format!("{}  ·  {}  ·  seed {}  ·  {}", item.prompt, item.model_name, item.seed, item.file_path), 12.0, FAINT);
        column![top, body, meta].spacing(10).width(Length::Fill).height(Length::Fill).into()
    }
}
