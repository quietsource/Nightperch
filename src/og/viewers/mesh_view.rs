//! 3D models drawn in place: a small software renderer (depth-buffered, smooth-shaded) shown on
//! a canvas that is dragged to turn the model. Reads OBJ, binary STL and GLB.
use crate::og::theme::SURFACE;
use iced::widget::canvas::{self, Canvas, Frame, Geometry};
use iced::widget::image::Handle;
use iced::{keyboard, mouse, Element, Event, Length, Point, Rectangle, Renderer, Theme};
use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Default)]
pub struct Mesh {
    pub verts: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
    normals: Vec<[f32; 3]>,
    /// Empty when the file carries no vertex colours.
    colors: Vec<[f32; 3]>,
}

const YAW: f32 = 0.55;
const PITCH: f32 = 0.30;

impl Mesh {
    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("Couldn't read the model: {e}"))?;
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        let (verts, faces, colors) = match ext.as_str() {
            "obj" => obj(&String::from_utf8_lossy(&bytes)),
            "stl" => stl(&bytes),
            "glb" => glb(&bytes).ok_or("This GLB file couldn't be read.")?,
            _ => return Err(format!("No preview for .{ext} files.")),
        };
        Self::new(verts, faces, colors)
    }

    fn new(mut verts: Vec<[f32; 3]>, mut faces: Vec<[u32; 3]>, colors: Vec<[f32; 3]>) -> Result<Self, String> {
        faces.retain(|f| f.iter().all(|&i| (i as usize) < verts.len()));
        if verts.is_empty() || faces.is_empty() {
            return Err("No surface found in this model.".into());
        }
        let (mut min, mut max) = ([f32::MAX; 3], [f32::MIN; 3]);
        for v in &verts {
            for k in 0..3 {
                min[k] = min[k].min(v[k]);
                max[k] = max[k].max(v[k]);
            }
        }
        // centred, inside a unit sphere so it never clips while turning
        let center: [f32; 3] = std::array::from_fn(|k| (min[k] + max[k]) * 0.5);
        for v in &mut verts {
            *v = sub(*v, center);
        }
        let radius = verts.iter().map(|v| dot(*v, *v)).fold(0.0f32, f32::max).sqrt().max(1e-6);
        for v in &mut verts {
            *v = v.map(|c| c / radius);
        }
        let mut normals = vec![[0.0f32; 3]; verts.len()];
        for f in &faces {
            let [a, b, c] = f.map(|i| verts[i as usize]);
            let n = cross(sub(b, a), sub(c, a));
            for &i in f {
                let slot = &mut normals[i as usize];
                *slot = std::array::from_fn(|k| slot[k] + n[k]);
            }
        }
        for n in &mut normals {
            let len = dot(*n, *n).sqrt().max(1e-12);
            *n = n.map(|c| c / len);
        }
        let colors = if colors.len() == verts.len() { colors } else { Vec::new() };
        Ok(Self { verts, faces, normals, colors })
    }

    /// RGBA pixels of the model seen from the given angles.
    fn render(&self, w: usize, h: usize, yaw: f32, pitch: f32, zoom: f32) -> Vec<u8> {
        let bg = [SURFACE.r, SURFACE.g, SURFACE.b].map(|c| (c * 255.0).round() as u8);
        let mut pixels = [bg[0], bg[1], bg[2], 255].repeat(w * h);
        let mut depth = vec![f32::MIN; w * h];
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let turn = |v: [f32; 3]| {
            let x = v[0] * cy + v[2] * sy;
            let z = -v[0] * sy + v[2] * cy;
            [x, v[1] * cp - z * sp, v[1] * sp + z * cp]
        };
        let scale = w.min(h) as f32 * 0.42 * zoom;
        let light = [0.35f32, 0.55, 0.76];
        let shaded: Vec<([f32; 3], [f32; 3])> = self
            .verts
            .iter()
            .zip(&self.normals)
            .enumerate()
            .map(|(i, (&v, &n))| {
                let p = turn(v);
                let k = 3.6 / (3.6 - p[2]).max(0.3);
                let at = [w as f32 * 0.5 + p[0] * scale * k, h as f32 * 0.5 - p[1] * scale * k, p[2]];
                // lit from both sides: generated meshes don't always wind consistently
                let l = 0.22 + 0.78 * dot(turn(n), light).abs();
                let base = self.colors.get(i).copied().unwrap_or([0.66, 0.80, 0.78]);
                (at, base.map(|c| (c * l).min(1.0)))
            })
            .collect();
        for f in &self.faces {
            let [(a, ca), (b, cb), (c, cc)] = f.map(|i| shaded[i as usize]);
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if area.abs() < 1e-6 {
                continue;
            }
            let x0 = a[0].min(b[0]).min(c[0]).floor().max(0.0) as usize;
            let y0 = a[1].min(b[1]).min(c[1]).floor().max(0.0) as usize;
            let x1 = (a[0].max(b[0]).max(c[0]).ceil().max(0.0) as usize).min(w.saturating_sub(1));
            let y1 = (a[1].max(b[1]).max(c[1]).ceil().max(0.0) as usize).min(h.saturating_sub(1));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let wa = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) / area;
                    let wb = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) / area;
                    let wc = 1.0 - wa - wb;
                    if wa < -1e-4 || wb < -1e-4 || wc < -1e-4 {
                        continue;
                    }
                    let z = wa * a[2] + wb * b[2] + wc * c[2];
                    let i = y * w + x;
                    if z > depth[i] {
                        depth[i] = z;
                        for k in 0..3 {
                            pixels[i * 4 + k] = ((wa * ca[k] + wb * cb[k] + wc * cc[k]).clamp(0.0, 1.0) * 255.0) as u8;
                        }
                    }
                }
            }
        }
        pixels
    }

    /// A fixed picture for thumbnails.
    pub fn still(&self, size: u32) -> Handle {
        Handle::from_rgba(size, size, self.render(size as usize, size as usize, YAW, PITCH, 1.0))
    }
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

type Raw = (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<[f32; 3]>);

fn obj(text: &str) -> Raw {
    let (mut verts, mut faces, mut colors) = (Vec::new(), Vec::new(), Vec::new());
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        match parts.next() {
            Some("v") => {
                let n: Vec<f32> = parts.filter_map(|s| s.parse().ok()).collect();
                if n.len() >= 3 {
                    verts.push([n[0], n[1], n[2]]);
                }
                if n.len() >= 6 {
                    colors.push([n[3], n[4], n[5]]);
                }
            }
            Some("f") => {
                let idx: Vec<u32> = parts
                    .filter_map(|t| t.split('/').next()?.parse::<i64>().ok())
                    .filter_map(|i| u32::try_from(if i < 0 { verts.len() as i64 + i } else { i - 1 }).ok())
                    .collect();
                for w in 1..idx.len().saturating_sub(1) {
                    faces.push([idx[0], idx[w], idx[w + 1]]);
                }
            }
            _ => {}
        }
    }
    (verts, faces, colors)
}

fn stl(b: &[u8]) -> Raw {
    let (mut verts, mut faces) = (Vec::new(), Vec::new());
    let mut seen = std::collections::HashMap::<[u32; 3], u32>::new();
    for tri in b.get(84..).unwrap_or(&[]).chunks_exact(50) {
        let face: [u32; 3] = std::array::from_fn(|c| {
            let key: [u32; 3] = std::array::from_fn(|k| u32::from_le_bytes(tri[12 + c * 12 + k * 4..][..4].try_into().unwrap()));
            *seen.entry(key).or_insert_with(|| {
                verts.push(key.map(f32::from_bits));
                verts.len() as u32 - 1
            })
        });
        faces.push(face);
    }
    (verts, faces, Vec::new())
}

fn glb(b: &[u8]) -> Option<Raw> {
    if b.get(..4)? != b"glTF" {
        return None;
    }
    let chunk = |at: usize| -> Option<(&[u8], usize)> {
        let len = u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?) as usize;
        Some((b.get(at + 8..at + 8 + len)?, at + 8 + len))
    };
    let (json, next) = chunk(12)?;
    let (bin, _) = chunk(next)?;
    let doc: serde_json::Value = serde_json::from_slice(json).ok()?;
    // every element of an accessor as numbers; normalised integers come out in 0..1
    let read = |index: u64| -> Option<(Vec<f32>, usize)> {
        let a = &doc["accessors"][index as usize];
        let view = &doc["bufferViews"][a["bufferView"].as_u64()? as usize];
        let n = match a["type"].as_str()? {
            "SCALAR" => 1,
            "VEC3" => 3,
            "VEC4" => 4,
            _ => return None,
        };
        let kind = a["componentType"].as_u64()?;
        let size = match kind {
            5121 => 1,
            5123 => 2,
            5125 | 5126 => 4,
            _ => return None,
        };
        let stride = view["byteStride"].as_u64().map_or(n * size, |s| s as usize);
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize + a["byteOffset"].as_u64().unwrap_or(0) as usize;
        let normal = a["normalized"].as_bool().unwrap_or(false);
        let count = a["count"].as_u64()? as usize;
        let mut out = Vec::with_capacity(count.min(bin.len()) * n);
        for i in 0..count {
            for k in 0..n {
                let at = start + i * stride + k * size;
                let s = bin.get(at..at + size)?;
                out.push(match kind {
                    5121 => s[0] as f32 / if normal { 255.0 } else { 1.0 },
                    5123 => u16::from_le_bytes(s.try_into().ok()?) as f32 / if normal { 65535.0 } else { 1.0 },
                    5125 => u32::from_le_bytes(s.try_into().ok()?) as f32,
                    _ => f32::from_le_bytes(s.try_into().ok()?),
                });
            }
        }
        Some((out, n))
    };
    let (mut verts, mut faces, mut colors) = (Vec::new(), Vec::new(), Vec::new());
    for mesh in doc["meshes"].as_array()? {
        for p in mesh["primitives"].as_array()? {
            let base = verts.len() as u32;
            let (pos, _) = read(p["attributes"]["POSITION"].as_u64()?)?;
            verts.extend(pos.chunks_exact(3).map(|c| [c[0], c[1], c[2]]));
            if let Some((c, n)) = p["attributes"]["COLOR_0"].as_u64().and_then(read) {
                colors.extend(c.chunks_exact(n.max(3)).map(|c| [c[0], c[1], c[2]]));
            }
            let count = verts.len() as u32 - base;
            let index: Vec<u32> = match p["indices"].as_u64() {
                Some(i) => read(i)?.0.iter().map(|&v| v as u32).collect(),
                None => (0..count).collect(),
            };
            faces.extend(index.chunks_exact(3).map(|c| [base + c[0], base + c[1], base + c[2]]));
        }
    }
    Some((verts, faces, colors))
}

struct Orbit {
    mesh: Arc<Mesh>,
}

#[derive(Default)]
pub struct View {
    turned: Option<(f32, f32)>,
    zoom: Option<f32>,
    drag: Option<Point>,
    ctrl: bool,
    /// The last picture drawn and what it was drawn from.
    shot: RefCell<Option<((usize, u32, u32, [u32; 3]), Handle)>>,
}

impl<M> canvas::Program<M> for Orbit {
    type State = View;

    fn update(&self, s: &mut View, event: &Event, bounds: Rectangle, cursor: mouse::Cursor) -> Option<canvas::Action<M>> {
        match event {
            Event::Keyboard(keyboard::Event::ModifiersChanged(m)) => {
                s.ctrl = m.command();
                None
            }
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => {
                s.drag = Some(cursor.position_over(bounds)?);
                Some(canvas::Action::capture())
            }
            Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)) => {
                s.drag = None;
                None
            }
            Event::Mouse(mouse::Event::CursorMoved { .. }) => {
                let (from, to) = (s.drag?, cursor.position()?);
                let (yaw, pitch) = s.turned.unwrap_or((YAW, PITCH));
                s.turned = Some((yaw + (to.x - from.x) * 0.012, (pitch + (to.y - from.y) * 0.012).clamp(-1.5, 1.5)));
                s.drag = Some(to);
                Some(canvas::Action::request_redraw().and_capture())
            }
            // the wheel scrolls the page, unless Ctrl asks for zoom
            Event::Mouse(mouse::Event::WheelScrolled { delta }) if s.ctrl && cursor.is_over(bounds) => {
                let y = match delta {
                    mouse::ScrollDelta::Lines { y, .. } => *y,
                    mouse::ScrollDelta::Pixels { y, .. } => *y / 40.0,
                };
                s.zoom = Some((s.zoom.unwrap_or(1.0) * (1.0 + y * 0.1)).clamp(0.4, 3.0));
                Some(canvas::Action::request_redraw().and_capture())
            }
            _ => None,
        }
    }

    fn draw(&self, s: &View, renderer: &Renderer, _theme: &Theme, bounds: Rectangle, _cursor: mouse::Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        // drawn above screen size for smooth edges, but small enough to upload at once
        let k = (700.0 / bounds.width.max(bounds.height)).min(1.5);
        let (w, h) = (((bounds.width * k) as u32).max(1), ((bounds.height * k) as u32).max(1));
        let (yaw, pitch) = s.turned.unwrap_or((YAW, PITCH));
        let zoom = s.zoom.unwrap_or(1.0);
        let key = (Arc::as_ptr(&self.mesh) as usize, w, h, [yaw.to_bits(), pitch.to_bits(), zoom.to_bits()]);
        let mut shot = s.shot.borrow_mut();
        if shot.as_ref().is_none_or(|(k, _)| *k != key) {
            let pixels = self.mesh.render(w as usize, h as usize, yaw, pitch, zoom);
            *shot = Some((key, Handle::from_rgba(w, h, pixels)));
        }
        if let Some((_, handle)) = shot.as_ref() {
            frame.draw_image(Rectangle::with_size(bounds.size()), handle);
        }
        vec![frame.into_geometry()]
    }

    fn mouse_interaction(&self, s: &View, bounds: Rectangle, cursor: mouse::Cursor) -> mouse::Interaction {
        if s.drag.is_some() {
            mouse::Interaction::Grabbing
        } else if cursor.is_over(bounds) {
            mouse::Interaction::Grab
        } else {
            mouse::Interaction::default()
        }
    }
}

/// A model that turns when dragged.
pub fn view_mesh<'a, M: 'a>(mesh: Arc<Mesh>, width: Length, height: Length) -> Element<'a, M> {
    Canvas::new(Orbit { mesh }).width(width).height(height).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_triangle_loads_and_covers_the_middle() {
        let (v, f, c) = obj("v -1 -1 0\nv 1 -1 0\nv 0 1 0\nf 1 2 3\n");
        let px = Mesh::new(v, f, c).unwrap().render(64, 64, 0.0, 0.0, 1.0);
        assert_ne!(&px[(32 * 64 + 32) * 4..][..3], &px[..3], "nothing was drawn");
    }

    #[test]
    fn dragging_turns_the_model() {
        use canvas::Program;
        let (v, f, c) = obj("v -1 -1 0\nv 1 -1 0\nv 0 1 0\nf 1 2 3\n");
        let orbit = Orbit { mesh: Arc::new(Mesh::new(v, f, c).unwrap()) };
        let mut view = View::default();
        let bounds = Rectangle { x: 0.0, y: 0.0, width: 100.0, height: 100.0 };
        let mut send = |event: mouse::Event, x: f32| {
            let _: Option<canvas::Action<()>> =
                orbit.update(&mut view, &Event::Mouse(event), bounds, mouse::Cursor::Available(Point::new(x, 50.0)));
        };
        send(mouse::Event::ButtonPressed(mouse::Button::Left), 20.0);
        send(mouse::Event::CursorMoved { position: Point::new(70.0, 50.0) }, 70.0);
        send(mouse::Event::ButtonReleased(mouse::Button::Left), 70.0);
        send(mouse::Event::CursorMoved { position: Point::new(10.0, 50.0) }, 10.0);
        let (yaw, pitch) = view.turned.expect("the drag did nothing");
        assert!((yaw - (YAW + 0.6)).abs() < 1e-3 && (pitch - PITCH).abs() < 1e-3);
    }
}
