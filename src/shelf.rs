//! What the studios have made, shown in the chat: the card that animates while something is being
//! made, and then the result itself. The items are the gallery's own, so the two always agree.
use crate::app::*;
use crate::icons::icon;
use crate::og::media::{self, Media, Player};
use crate::og::store::GalleryItem as Item;
use crate::og::viewers::mesh_view;
use crate::theme::{self, *};
use crate::ui::*;
use iced::widget::canvas::{self, Canvas, Frame, Geometry};
use iced::widget::{column, container, image, mouse_area, row, stack};
use iced::{mouse, Alignment, Color, Length, Point, Rectangle, Renderer, Size, Task, Theme};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const CARD_W: f32 = 520.0;

/// Something being made right now.
#[derive(Clone, Debug)]
pub struct Making {
    pub kind: &'static str,
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub started: Instant,
    pub progress: f32,
    pub status: String,
    pub time: String,
}

impl Making {
    pub fn new(tool: &str, args: &serde_json::Value) -> Self {
        let kind = match tool {
            "generate_image" => "image",
            "generate_video" => "video",
            "generate_3d" => "3d",
            _ => "audio",
        };
        let size = |key: &str, other: u32| {
            let v = &args[key];
            v.as_u64().or_else(|| v.as_str()?.trim().parse().ok()).map_or(other, |n| n.clamp(64, 4096) as u32)
        };
        let (w, h) = if kind == "video" { (832, 480) } else { (1024, 1024) };
        Self {
            kind,
            prompt: args["prompt"].as_str().unwrap_or("From your picture").to_string(),
            width: size("width", w),
            height: size("height", h),
            started: Instant::now(),
            progress: 0.0,
            status: "Starting".into(),
            time: String::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Act {
    /// a frame of whatever is moving
    Anim,
    /// ask how far along the generation is
    Poll,
    Loaded(String, Media),
    Play(String),
    AudioToggle(String),
    AudioSeek(String, f32),
    Open(String),
    Reveal(String),
    Export(String),
    Exported(Result<String, String>),
    Delete(String),
    Vary(String),
    Varied(Result<String, String>),
    Reuse(String),
}

#[derive(Default)]
pub struct Shelf {
    pub items: Vec<Item>,
    /// files a chat shows that the gallery no longer lists
    loose: HashMap<String, Item>,
    media: HashMap<String, Media>,
    loading: HashSet<String>,
    player: Option<Player>,
    /// files asked for that are gone, so they are not looked for again and again
    gone: HashSet<String>,
    pub making: Option<Making>,
    /// a "vary seed" run started from a card
    varying: Option<Making>,
    t: f32,
}

fn read_items() -> Option<Vec<Item>> {
    let db = crate::og::data::db_path();
    let c = rusqlite::Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).ok()?;
    let mut q = c
        .prepare("SELECT id,kind,prompt,model_id,model_name,seed,width,height,file_path FROM gallery ORDER BY created_at DESC LIMIT 500")
        .ok()?;
    let rows = q
        .query_map([], |r| {
            Ok(Item {
                id: r.get(0)?,
                kind: r.get(1)?,
                prompt: r.get(2)?,
                model_id: r.get(3)?,
                model_name: r.get(4)?,
                seed: r.get(5)?,
                width: r.get(6)?,
                height: r.get(7)?,
                file_path: r.get(8)?,
                ..Default::default()
            })
        })
        .ok()?
        .filter_map(Result::ok)
        .collect();
    Some(rows)
}

fn kind_of(path: &Path) -> &'static str {
    match path.extension().map(|e| e.to_string_lossy().to_lowercase()).as_deref() {
        Some("mp4" | "webm" | "gif") => "video",
        Some("wav" | "mp3") => "audio",
        Some("obj" | "glb" | "stl") => "3d",
        _ => "image",
    }
}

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

/// A waveform that fills as it plays; clicking it plays from there.
struct Wave {
    id: String,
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
            return Some(canvas::Action::publish(Msg::Shelf(Act::AudioSeek(self.id.clone(), from))).and_capture());
        }
        None
    }

    fn draw(&self, _: &(), renderer: &Renderer, _: &Theme, bounds: Rectangle, _: mouse::Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let step = bounds.width / self.peaks.len().max(1) as f32;
        for (i, p) in self.peaks.iter().enumerate() {
            let h = (p * bounds.height).max(2.0);
            let lit = (i as f32 + 0.5) / self.peaks.len().max(1) as f32 <= self.played;
            frame.fill_rectangle(
                Point::new(i as f32 * step, (bounds.height - h) * 0.5),
                Size::new((step * 0.65).max(1.0), h),
                if lit { TEAL } else { alpha(MUTED, 0.45) },
            );
        }
        vec![frame.into_geometry()]
    }
}

impl Shelf {
    pub fn reload(&mut self) {
        if let Some(items) = read_items() {
            self.items = items;
        }
    }

    fn item(&self, id: &str) -> Option<&Item> {
        self.items.iter().find(|i| i.id == id).or_else(|| self.loose.values().find(|i| i.id == id))
    }

    fn by_path(&self, path: &str) -> Option<&Item> {
        self.items.iter().find(|i| i.file_path == path).or_else(|| self.loose.get(path))
    }

    /// The gallery dropped this one.
    pub fn forget(&mut self, id: &str) {
        if let Some(p) = &self.player {
            if p.now().id == id {
                p.stop();
            }
        }
        self.loose.retain(|_, i| i.id != id);
        self.items.retain(|i| i.id != id);
        self.media.remove(id);
    }

    fn player(&mut self) -> &Player {
        self.player.get_or_insert_with(Player::new)
    }

    /// Decode what is about to be shown and hasn't been yet. `paths` are the results in the chat,
    /// oldest first; the newest video there plays by itself.
    pub fn want(&mut self, paths: &[PathBuf]) -> Task<Msg> {
        let unknown: Vec<String> =
            paths
                .iter()
                .map(|p| p.to_string_lossy().to_string())
                .filter(|p| self.by_path(p).is_none() && !self.gone.contains(p))
                .collect();
        if !unknown.is_empty() {
            self.reload();
            for p in unknown {
                if self.by_path(&p).is_none() && Path::new(&p).is_file() {
                    let item = Item { id: p.clone(), kind: kind_of(Path::new(&p)).into(), file_path: p.clone(), ..Default::default() };
                    self.loose.insert(p, item);
                } else if self.by_path(&p).is_none() {
                    self.gone.insert(p);
                }
            }
        }
        let mut wanted: Vec<(Item, bool)> = Vec::new();
        let newest = paths.iter().rposition(|p| kind_of(p) == "video");
        for (n, p) in paths.iter().enumerate() {
            if let Some(i) = self.by_path(&p.to_string_lossy()).filter(|i| i.kind != "image") {
                wanted.push((i.clone(), Some(n) == newest));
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
                tasks.push(load(item, play));
            }
        }
        Task::batch(tasks)
    }

    /// Whether anything on screen needs redrawing by itself.
    pub fn moving(&self) -> bool {
        self.making.is_some()
            || self.varying.is_some()
            || self.player.as_ref().is_some_and(|p| {
                let now = p.now();
                !now.id.is_empty() && !now.done && !now.paused
            })
            || self.media.values().any(|m| matches!(m, Media::Video { complete: true, .. }))
    }

    pub fn waiting(&self) -> bool {
        self.making.is_some() || self.varying.is_some()
    }
}

fn load(item: Item, play: bool) -> Task<Msg> {
    let id = item.id.clone();
    Task::perform(
        async move { tokio::task::spawn_blocking(move || media::load(&item, play)).await.unwrap_or_else(|e| Media::Unavailable(e.to_string())) },
        move |m| Msg::Shelf(Act::Loaded(id.clone(), m)),
    )
}

impl App {
    pub(crate) fn shelf_act(&mut self, act: Act) -> Task<Msg> {
        match act {
            Act::Anim => self.shelf.t += 0.033,
            Act::Poll => {
                if let Some(m) = self.shelf.making.as_mut().or(self.shelf.varying.as_mut()) {
                    match self.studio.waited_progress() {
                        Some((progress, status, time)) => (m.progress, m.status, m.time) = (progress, status, time),
                        None => m.time = clock(m.started.elapsed().as_secs_f32()),
                    }
                }
            }
            Act::Loaded(id, media) => {
                self.shelf.loading.remove(&id);
                // whole videos are large in memory, so only a few stay decoded
                let others: Vec<String> = self
                    .shelf
                    .media
                    .iter()
                    .filter(|(k, m)| **k != id && matches!(m, Media::Video { complete: true, .. }))
                    .map(|(k, _)| k.clone())
                    .collect();
                for k in others.iter().skip(3) {
                    self.shelf.media.remove(k);
                }
                self.shelf.media.insert(id, media);
            }
            Act::Play(id) => {
                if let Some(item) = self.shelf.item(&id).cloned() {
                    if self.shelf.loading.insert(id) {
                        return load(item, true);
                    }
                }
            }
            Act::AudioToggle(id) => {
                if let Some(item) = self.shelf.item(&id).cloned() {
                    self.shelf.player().toggle(&item);
                }
            }
            Act::AudioSeek(id, from) => {
                if let Some(item) = self.shelf.item(&id).cloned() {
                    self.shelf.player().play(&item, from);
                }
            }
            Act::Open(id) => {
                // a picture opens in the system's viewer, which zooms; the rest in the gallery
                if let Some(i) = self.shelf.item(&id).cloned() {
                    if i.kind == "image" {
                        return Task::done(Msg::Ui(crate::menu::Act::OpenFile(PathBuf::from(&i.file_path))));
                    }
                    return Task::done(Msg::Go(Screen::Gallery))
                        .chain(Task::done(Msg::Og(crate::og::app::Msg::GalleryOpen(i))));
                }
            }
            Act::Reveal(id) => {
                if let Some(i) = self.shelf.item(&id) {
                    return Task::done(Msg::Ui(crate::menu::Act::Reveal(PathBuf::from(&i.file_path))));
                }
            }
            Act::Export(id) => {
                if let Some(i) = self.shelf.item(&id) {
                    let from = PathBuf::from(&i.file_path);
                    let name = from.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    return Task::perform(
                        async move {
                            let Some(to) = rfd::AsyncFileDialog::new().set_file_name(&name).save_file().await else {
                                return Ok(String::new());
                            };
                            std::fs::copy(&from, to.path()).map(|_| to.path().display().to_string()).map_err(|e| e.to_string())
                        },
                        |r| Msg::Shelf(Act::Exported(r)),
                    );
                }
            }
            Act::Exported(r) => match r {
                Ok(path) if path.is_empty() => {}
                Ok(path) => self.toast(format!("Saved to {path}"), false),
                Err(e) => self.toast(format!("Couldn't save it: {e}"), true),
            },
            Act::Delete(id) => return Task::done(Msg::Og(crate::og::app::Msg::GalleryDelete(id))),
            Act::Vary(id) => {
                let Some(i) = self.shelf.item(&id).cloned() else { return Task::none() };
                if self.shelf.waiting() || self.live.is_some() || self.busy_tool.is_some() {
                    self.toast("Something is still being made or written. Try again when it is done.", false);
                    return Task::none();
                }
                let tool = match i.kind.as_str() {
                    "image" => "generate_image",
                    "video" => "generate_video",
                    "3d" => "generate_3d",
                    _ => "generate_sound",
                };
                let args = serde_json::json!({"prompt": i.prompt, "model": i.model_id, "width": i.width, "height": i.height});
                let args = if i.width == 0 { serde_json::json!({"prompt": i.prompt, "model": i.model_id}) } else { args };
                self.shelf.varying = Some(Making::new(tool, &args));
                let engine = self.make_room();
                return Task::perform(
                    async move {
                        if let Some(h) = engine {
                            crate::engine::unload(&h).await;
                        }
                        let first = crate::studio::run(tool, &args).await;
                        // music and sound effects share a kind; the model says which it is
                        match first {
                            Err(e) if tool == "generate_sound" && e.contains("not found") => {
                                crate::studio::run("generate_music", &args).await
                            }
                            other => other,
                        }
                    },
                    |r| Msg::Shelf(Act::Varied(r)),
                );
            }
            Act::Varied(r) => {
                self.shelf.varying = None;
                if let Err(e) = r {
                    self.toast(e, true);
                }
                self.shelf.reload();
            }
            Act::Reuse(id) => {
                if let Some(i) = self.shelf.item(&id) {
                    let words = format!("Make another like this: {}", i.prompt);
                    self.composer = iced::widget::text_editor::Content::with_text(&words);
                    return Task::done(Msg::Go(Screen::Chat));
                }
            }
        }
        Task::none()
    }

    fn shelf_button<'a>(&self, key: String, label: &str, act: Act) -> El<'a> {
        self.btn(&key, None, label, Some(Msg::Shelf(act)), Look::ghost().w(Length::Shrink).p(pad(5.0, 10.0)), MUTED)
    }

    /// The result itself: picture, playing video, sound or turnable model.
    fn result_view<'a>(&'a self, item: &Item, w: f32, h: f32) -> El<'a> {
        let waiting = |text: String| -> El<'a> {
            container(txt(text, 12.5, FAINT)).center_x(Length::Fixed(w)).center_y(Length::Fixed(h)).into()
        };
        if item.kind == "image" {
            return mouse_area(
                image(image::Handle::from_path(&item.file_path)).width(Length::Fixed(w)).height(Length::Fixed(h)).border_radius(12.0),
            )
            .interaction(mouse::Interaction::Pointer)
            .on_press(Msg::Shelf(Act::Open(item.id.clone())))
            .into();
        }
        match self.shelf.media.get(&item.id) {
            None => waiting("Loading…".into()),
            Some(Media::Unavailable(why)) => waiting(why.clone()),
            Some(Media::Mesh { mesh, .. }) => mesh_view::view_mesh(mesh.clone(), Length::Fixed(w), Length::Fixed(h)),
            Some(Media::Video { frames, complete }) => {
                let n = if *complete { (self.shelf.t * media::VIDEO_FPS) as usize % frames.len() } else { 0 };
                let picture = image(frames[n].clone()).width(Length::Fixed(w)).height(Length::Fixed(h));
                if *complete {
                    picture.into()
                } else {
                    let play = container(container(icon("play", 22.0, Color::WHITE)).padding(14).style(theme::card_plain(alpha(Color::BLACK, 0.55), 999.0)))
                        .center_x(Length::Fixed(w))
                        .center_y(Length::Fixed(h));
                    mouse_area(stack![picture, play])
                        .interaction(mouse::Interaction::Pointer)
                        .on_press(Msg::Shelf(Act::Play(item.id.clone())))
                        .into()
                }
            }
            Some(Media::Audio { peaks, secs }) => {
                let now = self.shelf.player.as_ref().map(|p| p.now()).unwrap_or_default();
                let mine = now.id == item.id;
                let playing = mine && !now.done && !now.paused;
                let at = if mine && !now.done { now.secs } else { 0.0 };
                let toggle = self.btn(
                    &format!("au{}", item.id),
                    Some(if playing { "pause" } else { "play" }),
                    "",
                    Some(Msg::Shelf(Act::AudioToggle(item.id.clone()))),
                    Look::primary().p(pad(11.0, 13.0)),
                    ON_PRIMARY,
                );
                let wave = Canvas::new(Wave { id: item.id.clone(), peaks: peaks.clone(), secs: *secs, played: at / secs.max(0.01) })
                    .width(Length::Fill)
                    .height(Length::Fixed(120.0));
                let time = match now.error.filter(|_| mine) {
                    Some(e) => txt(e, 11.5, RED),
                    None => txt(format!("{} / {}", clock(at), clock(*secs)), 11.5, MUTED),
                };
                container(row![toggle, column![wave, time].spacing(4).width(Length::Fill)].spacing(14).align_y(Alignment::Center))
                    .padding(pad(0.0, 18.0))
                    .width(Length::Fixed(w))
                    .center_y(Length::Fixed(h))
                    .into()
            }
        }
    }

    /// A card with the result and the prompt that made it underneath.
    pub(crate) fn result_card<'a>(&'a self, path: &Path) -> El<'a> {
        let Some(item) = self.shelf.by_path(&path.to_string_lossy()) else {
            let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            return txt(format!("{name} is no longer there."), 12.0, FAINT).into();
        };
        let (w, h) = frame_size(&item.kind, item.width, item.height);
        let id = &item.id;
        let button = |label: &str, act: Act| self.shelf_button(format!("card{label}{id}"), label, act);
        let actions = row![
            button("Open", Act::Open(id.clone())),
            button("Vary seed", Act::Vary(id.clone())),
            button("Reuse", Act::Reuse(id.clone())),
            button("Show in folder", Act::Reveal(id.clone())),
            button("Export", Act::Export(id.clone())),
            button("Delete", Act::Delete(id.clone())),
        ]
        .spacing(2);
        let mut foot = column![].spacing(6).width(Length::Fixed(w.max(440.0)));
        if !item.prompt.is_empty() {
            foot = foot.push(words(item.prompt.clone(), 13.5, TEXT));
            foot = foot.push(txt(format!("{} · seed {}", item.model_name, item.seed), 11.5, FAINT));
        }
        container(column![self.result_view(item, w, h), foot.push(actions)].spacing(10).align_x(Alignment::Center))
            .padding(14)
            .style(theme::card_plain(SURFACE, 18.0))
            .into()
    }

    /// The same card while its result is still being made.
    pub(crate) fn making_card<'a>(&'a self, m: &'a Making) -> El<'a> {
        let (w, h) = frame_size(m.kind, m.width, m.height);
        let foot = column![
            words(m.prompt.clone(), 13.5, TEXT),
            self.bar(m.progress, alpha(PRIMARY, 0.8), 4.0),
            row![txt(m.status.clone(), 12.5, MUTED), txt(m.time.clone(), 12.0, FAINT)].spacing(10),
        ]
        .spacing(8)
        .width(Length::Fixed(w.max(440.0)));
        container(column![crate::pixels::GenPlaceholder::view(self.shelf.t, m.progress, w, h), foot].spacing(10).align_x(Alignment::Center))
            .padding(14)
            .style(theme::card_plain(SURFACE, 18.0))
            .into()
    }

}
