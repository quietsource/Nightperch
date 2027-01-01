//! The placeholder Open Generation shows while it works, drawn the same here: noise that
//! sharpens into a picture.
use crate::theme;
use iced::mouse;
use iced::widget::canvas::{self, Canvas, Frame, Geometry};
use iced::{Color, Element, Length, Point, Rectangle, Renderer, Size, Theme};

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// What stands where a result will appear: noise that sharpens into a picture as the work goes on,
/// the way the models themselves draw.
pub struct GenPlaceholder {
    pub t: f32,
    pub progress: f32,
}

impl GenPlaceholder {
    pub fn view<'a, M: 'a>(t: f32, progress: f32, w: f32, h: f32) -> Element<'a, M> {
        Canvas::new(Self { t, progress }).width(Length::Fixed(w)).height(Length::Fixed(h)).into()
    }
}

/// A repeatable random number in 0..1.
fn noise(x: usize, y: usize, turn: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374_761_393) ^ (y as u32).wrapping_mul(668_265_263) ^ turn.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    ((h ^ (h >> 16)) % 1000) as f32 / 999.0
}

/// The picture the noise settles into: a sun over two hills.
fn scene(u: f32, v: f32, t: f32) -> f32 {
    let sun = ((u - 0.68) * 1.5).hypot(v - 0.32) < 0.17;
    let far = v > 0.62 + 0.16 * (u * 5.5 + t * 0.15).sin();
    let near = v > 0.80 + 0.09 * (u * 9.0 - t * 0.2).cos();
    if sun {
        0.75
    } else if near {
        0.46
    } else if far {
        0.30
    } else {
        0.07
    }
}

/// One pixel of the placeholder, faded by a rounded-square mask so the animation sinks into
/// the backdrop instead of ending at a hard edge.
fn soft_tile(frame: &mut Frame, area: Size, at: Point, side: Size, col: Color) {
    let short = area.width.min(area.height);
    let radius = short * 0.26;
    let (hw, hh) = (area.width * 0.5, area.height * 0.5);
    let qx = (at.x + side.width * 0.5 - hw).abs() - (hw - radius);
    let qy = (at.y + side.height * 0.5 - hh).abs() - (hh - radius);
    let dist = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - radius;
    let fade = smooth(0.0, short * 0.18, -dist);
    if fade > 0.01 {
        let corner = side.width.min(side.height) * 0.22;
        frame.fill(&canvas::Path::rounded_rectangle(at, side, corner.into()), Color { a: col.a * fade, ..col });
    }
}

impl<M> canvas::Program<M> for GenPlaceholder {
    type State = ();

    fn draw(&self, _state: &Self::State, renderer: &Renderer, _theme: &Theme, bounds: Rectangle, _cursor: mouse::Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        // it never quite arrives: the real result is what finishes the picture
        let sharp = self.progress.clamp(0.0, 1.0) * 0.9;
        let across = match sharp {
            p if p < 0.22 => 16.0,
            p if p < 0.45 => 22.0,
            p if p < 0.68 => 28.0,
            _ => 36.0,
        };
        let cell = bounds.width.max(bounds.height) / across;
        let cols = (bounds.width / cell).round().max(1.0) as usize;
        let rows = (bounds.height / cell).round().max(1.0) as usize;
        let (cw, ch, gap) = (bounds.width / cols as f32, bounds.height / rows as f32, 1.4f32);
        let turn = (self.t * 5.0) as u32;
        for y in 0..rows {
            for x in 0..cols {
                let (u, v) = ((x as f32 + 0.5) / cols as f32, (y as f32 + 0.5) / rows as f32);
                let lum = noise(x, y, turn) * 0.42 * (1.0 - sharp) + scene(u, v, self.t) * (0.25 + 0.75 * sharp);
                soft_tile(
                    &mut frame,
                    bounds.size(),
                    Point::new(x as f32 * cw + gap * 0.5, y as f32 * ch + gap * 0.5),
                    Size::new((cw - gap).max(1.0), (ch - gap).max(1.0)),
                    Color { a: lum.clamp(0.02, 0.9), ..theme::hex(0xEDEDF0) },
                );
            }
        }
        vec![frame.into_geometry()]
    }
}
