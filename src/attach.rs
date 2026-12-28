//! Files, images and folders sent along with a message.
//!
//! An attachment is stored inside the message itself, after the typed text, as a header between two
//! private-use characters followed by what the model reads. Images are copied into Nightperch's data
//! folder, so a later turn repeats them exactly even if the original has moved.
use crate::app::*;
use crate::icons::icon;
use crate::theme::{self, *};
use crate::ui::*;
use base64::Engine as _;
use iced::widget::{column, container, row};
use iced::{Alignment, Length};
use serde_json::{json, Value};
use std::io::Read;
use std::path::{Path, PathBuf};

const D: char = '\u{E000}';
const FILE_CHARS: usize = 40_000;
const IMAGE_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub kind: String,
    pub name: String,
    /// bytes; for a folder, how many files
    pub size: u64,
    pub path: String,
    body: String,
}

impl Item {
    pub fn is_image(&self) -> bool {
        self.kind == "image"
    }
    /// Add to what the model reads about it.
    pub fn add_note(&mut self, note: &str) {
        self.body.push_str(&note.replace(D, ""));
        self.body.push('\n');
    }
}

/// The text a person typed, without what was attached to it.
pub fn typed(content: &str) -> &str {
    content.split(D).next().unwrap_or(content).trim_end()
}

/// Drop an old screenshot from what is sent, saying that there was one.
pub fn stale(content: &str) -> String {
    content.replace(&format!("{D}image|"), &format!("{D}stale|"))
}

/// Puts a picture in a message (a tool's screenshot), for models that can see.
pub fn image_marker(path: &Path) -> String {
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    format!("\n\n{D}image|{size}|{name}|{}{D}", path.display())
}

pub fn encode(items: &[Item]) -> String {
    items.iter().map(|i| format!("\n\n{D}{}|{}|{}|{}{D}{}", i.kind, i.size, i.name, i.path, i.body)).collect()
}

/// The attachments stored in a message.
pub fn parse(content: &str) -> Vec<Item> {
    let parts: Vec<&str> = content.split(D).collect();
    parts
        .get(1..)
        .unwrap_or_default()
        .chunks(2)
        .filter_map(|c| {
            let mut h = c[0].splitn(4, '|');
            let (kind, size, name, path) = (h.next()?, h.next()?.parse().ok()?, h.next()?, h.next()?);
            let body = c
                .get(1)
                .map(|b| {
                    b.split("\n\n<nightperch-command>")
                        .next()
                        .unwrap_or(b)
                        .split(crate::slash::OLD_MARK)
                        .next()
                        .unwrap_or(b)
                        .trim_end()
                })
                .unwrap_or("");
            Some(Item {
                kind: kind.replace("blind", "image"),
                name: name.into(),
                size,
                path: path.into(),
                body: body.into(),
            })
        })
        .collect()
}

/// The same without what the model reads, for drawing the cards.
pub fn heads(content: &str) -> Vec<Item> {
    content
        .split(D)
        .skip(1)
        .step_by(2)
        .filter_map(|h| {
            let mut h = h.splitn(4, '|');
            let (kind, size, name, path) = (h.next()?, h.next()?.parse().ok()?, h.next()?, h.next()?);
            Some(Item {
                kind: kind.replace("blind", "image"),
                name: name.into(),
                size,
                path: path.into(),
                body: String::new(),
            })
        })
        .collect()
}

/// For a model without vision: keep the mention of each image, drop the picture.
pub fn blind(content: &str) -> String {
    content.replace(&format!("{D}image|"), &format!("{D}blind|"))
}

fn mime(path: &str) -> &'static str {
    match Path::new(path).extension().map(|e| e.to_string_lossy().to_lowercase()).as_deref() {
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        _ => "image/bmp",
    }
}

/// A marker is only text, and text can come from a web page or a file. So it may only name a
/// picture Nightperch itself put away.
fn ours(path: &str) -> Option<&Path> {
    let p = Path::new(path);
    let inside = [crate::data::home().join("attachments"), crate::data::shots_dir()].iter().any(|d| p.starts_with(d));
    (inside && !p.components().any(|c| c == std::path::Component::ParentDir)).then_some(p)
}

/// A message's content as an API wants it: plain text, or a list of parts when it carries images.
pub fn wire(content: &str, anthropic: bool) -> Value {
    if !content.contains(D) {
        return json!(content);
    }
    let (mut text, mut images) = (String::new(), vec![]);
    for (n, part) in content.split(D).enumerate() {
        if n % 2 == 0 {
            text.push_str(part);
            continue;
        }
        let mut h = part.splitn(4, '|');
        let (kind, path) = (h.next().unwrap_or(""), h.nth(2).unwrap_or(""));
        match kind {
            "blind" => text.push_str("(You cannot see this image: the loaded model has no vision.)"),
            "stale" => text.push_str("(an earlier screenshot)"),
            "image" => {
                match ours(path).ok_or(()).and_then(|p| std::fs::read(p).map_err(drop)) {
                    Ok(b) => {
                        let data = base64::engine::general_purpose::STANDARD.encode(b);
                        images.push(if anthropic { json!({"type": "image", "source": {"type": "base64", "media_type": mime(path), "data": data}}) }
                        else { json!({"type": "image_url", "image_url": {"url": format!("data:{};base64,{data}", mime(path))}}) });
                    }
                    Err(_) => text.push_str("(This image is no longer available.)"),
                }
            }
            _ => {}
        }
    }
    if images.is_empty() {
        return json!(text);
    }
    let mut all = vec![json!({"type": "text", "text": text})];
    all.extend(images);
    Value::Array(all)
}

/// The vision projector that belongs to a local model: an `mmproj` file beside it, in a folder of its own.
pub fn mmproj_for(model: &str) -> Option<PathBuf> {
    let dir = Path::new(model).parent()?;
    let (mut projector, mut models) = (None, std::collections::HashSet::new());
    for f in std::fs::read_dir(dir).ok()?.flatten() {
        let name = f.file_name().to_string_lossy().to_lowercase();
        if !name.ends_with(".gguf") {
            continue;
        }
        if name.contains("mmproj") {
            projector = Some(f.path());
        }
        // the parts of a split model count once
        else {
            models.insert(name.split("-00").next().unwrap_or(&name).to_string());
        }
    }
    let own_folder = dir.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("__"));
    projector.filter(|_| models.len() == 1 || own_folder)
}

/// Up to `limit` characters of a text file; `None` when it is not text.
fn read_text(path: &Path, limit: usize) -> Option<(String, bool)> {
    let mut buf = vec![];
    std::fs::File::open(path).ok()?.take(limit as u64 * 4 + 4).read_to_end(&mut buf).ok()?;
    if buf.contains(&0) {
        return None;
    }
    let text = match std::str::from_utf8(&buf) {
        Ok(s) => s,
        // only a character cut in half by the read limit is forgiven
        Err(e) if e.error_len().is_none() => std::str::from_utf8(&buf[..e.valid_up_to()]).ok()?,
        Err(_) => return None,
    };
    let cut = text.chars().count() > limit;
    Some((text.chars().take(limit).filter(|c| *c != D).collect(), cut))
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        if out.len() >= 200 {
            return;
        }
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with('.') || ["node_modules", "target", "__pycache__", "dist", "build"].contains(&name.as_str())
        {
            continue;
        }
        match e.file_type() {
            Ok(t) if t.is_dir() && depth < 4 => walk(&e.path(), depth + 1, out),
            Ok(t) if t.is_file() => out.push(e.path()),
            _ => {}
        }
    }
}

pub fn load(path: &Path) -> Result<Item, String> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| path.to_string_lossy().to_string())
        .replace(D, "");
    let meta = std::fs::metadata(path).map_err(|e| format!("Could not attach {name}: {e}"))?;
    let shown = path.to_string_lossy().to_string();
    if meta.is_dir() {
        let mut files = vec![];
        walk(path, 0, &mut files);
        let rel = |p: &Path| p.strip_prefix(path).unwrap_or(p).to_string_lossy().replace('\\', "/");
        let mut body = format!(
            "\nAttached folder `{name}` ({shown}). Its files:\n{}\n",
            files.iter().map(|p| rel(p)).collect::<Vec<_>>().join("\n")
        );
        let mut left = FILE_CHARS;
        for p in &files {
            if left < 200 {
                body.push_str("\n(The remaining files were not included; the folder is too large.)\n");
                break;
            }
            let Some((text, cut)) = read_text(p, left) else { continue };
            let text = text.replace(D, "");
            left -= text.chars().count().min(left);
            body.push_str(&format!("\n`{}`:\n```\n{text}\n```\n{}", rel(p), if cut { "(cut short)\n" } else { "" }));
        }
        return Ok(Item { kind: "folder".into(), name, size: files.len() as u64, path: shown, body });
    }
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    if ["png", "jpg", "jpeg", "gif", "webp", "bmp"].contains(&ext.as_str()) {
        if meta.len() > IMAGE_BYTES {
            return Err(format!("{name} is larger than 8 MB. Make it smaller first."));
        }
        let dir = crate::data::home().join("attachments");
        let copy = dir.join(format!("{}.{ext}", crate::data::new_id()));
        std::fs::create_dir_all(&dir)
            .and_then(|_| std::fs::copy(path, &copy))
            .map_err(|e| format!("Could not attach {name}: {e}"))?;
        let body = format!("\nAttached image: {name}\n");
        return Ok(Item {
            kind: "image".into(),
            name,
            size: meta.len(),
            path: copy.to_string_lossy().to_string(),
            body,
        });
    }
    Ok(match read_text(path, FILE_CHARS) {
        Some((text, cut)) => {
            let text = text.replace(D, "");
            let body = format!(
                "\nAttached file `{name}` ({shown}):\n```\n{text}\n```\n{}",
                if cut { "(Only the beginning is included.)\n" } else { "" }
            );
            Item { kind: "text".into(), name, size: meta.len(), path: shown, body }
        }
        None => {
            let body =
                format!("\nAttached file `{name}` ({shown}) is not a text file, so its contents are not included.\n");
            Item { kind: "binary".into(), name, size: meta.len(), path: shown, body }
        }
    })
}

impl App {
    pub fn sees_images(&self) -> bool {
        match &self.settings.active_remote {
            Some((e, id)) if e == crate::engine::ENGINE_ID => {
                self.eng_recs.iter().any(|r| r.id == *id && r.vision)
                    || self.local_file(id).as_deref().and_then(mmproj_for).is_some()
            }
            Some(_) => true,
            None => self.settings.active_model.as_deref().and_then(mmproj_for).is_some(),
        }
    }

    /// An image as itself, anything else as a plain file tile. `remove` is its position while it
    /// is still waiting in the composer.
    fn attach_card(&self, it: &Item, remove: Option<usize>) -> El<'static> {
        let f = theme::cur_fade();
        let side: f32 = if remove.is_some() { 76.0 } else { 104.0 };
        let art: El<'static> = if it.is_image() {
            let height = if remove.is_some() { side } else { 180.0 };
            container(
                iced::widget::image(iced::widget::image::Handle::from_path(&it.path))
                    .height(Length::Fixed(height))
                    .border_radius(14.0),
            )
            .max_width(320)
            .into()
        } else {
            let (ic, col) = match it.kind.as_str() {
                "folder" => ("folder", PRIMARY),
                "binary" => ("file", AMBER),
                _ => ("file", TEAL),
            };
            let inner = column![
                icon(ic, side * 0.34, col),
                txt(short(&it.name, if remove.is_some() { 11 } else { 15 }), 11.0, MUTED)
            ]
            .spacing(8)
            .align_x(Alignment::Center);
            container(inner)
                .center_x(Length::Fixed(side))
                .center_y(Length::Fixed(side))
                .style(move |_| container::Style {
                    background: Some(iced::Background::Color(fa(f, hex(0x2A2A2F)))),
                    border: iced::Border { radius: 14.0.into(), ..Default::default() },
                    ..Default::default()
                })
                .into()
        };
        let Some(i) = remove else { return art };
        let close = self.tap(
            &format!("att{i}"),
            icon("x", 10.0, TEXT),
            Some(Msg::Unattach(i)),
            Look {
                base: alpha(iced::Color::BLACK, 0.62),
                hover: hex(0x7A2F3C),
                line: iced::Color::TRANSPARENT,
                line_hover: iced::Color::TRANSPARENT,
                radius: 999.0,
                pad: pad(4.0, 4.0),
                width: Length::Shrink,
            },
        );
        iced::widget::stack![art, container(close).align_right(Length::Fill).padding(4)].into()
    }

    /// Cards for what will be sent (removable), or for what was sent with a message.
    pub fn attach_cards(&self, items: &[Item], removable: bool) -> El<'static> {
        let cards: Vec<El<'static>> = items
            .iter()
            .enumerate()
            .map(|(i, it)| {
                crate::menu::ctx(
                    crate::menu::Target::Attachment(it.path.clone(), removable.then_some(i)),
                    self.attach_card(it, removable.then_some(i)),
                )
            })
            .collect();
        let across = if removable { iced::alignment::Horizontal::Left } else { iced::alignment::Horizontal::Right };
        iced::widget::Row::with_children(cards).spacing(8).wrap().vertical_spacing(8).align_x(across).into()
    }

    /// The menu behind the composer's "+" button.
    pub fn attach_menu(&self) -> El<'_> {
        let mut c = column![].spacing(2);
        for (key, ic, label, folder) in
            [("att-files", "file", "Files or images", false), ("att-folder", "folder", "Folder", true)]
        {
            let line = row![icon(ic, 15.0, MUTED), txt(label, 13.5, TEXT)].spacing(10).align_y(Alignment::Center);
            c = c.push(self.tap(
                key,
                line,
                Some(Msg::AttachPick(folder)),
                Look { pad: pad(9.0, 10.0), radius: 12.0, ..Look::chip(false) }.w(Length::Fill),
            ));
        }
        if let Some(w) = self.cur_ws() {
            let line = row![icon("upload", 15.0, MUTED), txt("Add to workspace documents", 13.5, TEXT)]
                .spacing(10)
                .align_y(Alignment::Center);
            c = c.push(self.tap(
                "att-docs",
                line,
                Some(Msg::Docs(crate::docs::Act::Pick(w.id.clone()))),
                Look { pad: pad(9.0, 10.0), radius: 12.0, ..Look::chip(false) }.w(Length::Fill),
            ));
        }
        if self.float_kind() == Some(crate::desk::float::Kind::Assistant) {
            c = c.push(self.capture_menu());
        }
        c.push(container(txt("You can also drag them onto the window.", 11.5, FAINT)).padding(pad(6.0, 10.0))).into()
    }
}
