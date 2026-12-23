//! Nightperch's mark: a bird on a perch against an animated, ordered-dithered pixel moon.
use crate::app::Msg;
use crate::theme;
use iced::widget::canvas::{self, Canvas, Frame, Geometry};
use iced::{mouse, Color, Length, Point, Rectangle, Renderer, Size, Theme};

const N_FULL: usize = 88; // cells per side of the hero art
const BAYER: [[f32; 8]; 8] = {
    // 8x8 Bayer matrix, normalised to (0,1)
    const M: [[u8; 8]; 8] = [
        [0, 32, 8, 40, 2, 34, 10, 42], [48, 16, 56, 24, 50, 18, 58, 26], [12, 44, 4, 36, 14, 46, 6, 38], [60, 28, 52, 20, 62, 30, 54, 22],
        [3, 35, 11, 43, 1, 33, 9, 41], [51, 19, 59, 27, 49, 17, 57, 25], [15, 47, 7, 39, 13, 45, 5, 37], [63, 31, 55, 23, 61, 29, 53, 21],
    ];
    let mut o = [[0f32; 8]; 8];
    let mut y = 0;
    while y < 8 { let mut x = 0; while x < 8 { o[y][x] = (M[y][x] as f32 + 0.5) / 64.0; x += 1; } y += 1; }
    o
};

pub struct Art { pub t: f32, pub cell: f32, pub n: usize }

fn smooth(a: f32, b: f32, x: f32) -> f32 { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }

impl Art {
    pub fn hero(t: f32) -> Art { Art { t, cell: 2.9, n: N_FULL } }
    /// The same mark, scaled down to `px` pixels: the app's loading indicator.
    pub fn mini(t: f32, px: f32) -> Art { let n = if px < 24.0 { 12 } else if px < 40.0 { 16 } else { 20 }; Art { t: t * 1.6, cell: px / n as f32, n } }
    pub fn size(&self) -> f32 { self.n as f32 * self.cell }
    pub fn view<'a>(self) -> iced::Element<'a, Msg> {
        let s = self.size();
        Canvas::new(self).width(Length::Fixed(s)).height(Length::Fixed(s)).into()
    }
    /// Luminance 0..1 of the artwork at normalised coordinates (u, v) in [-1, 1], and the angle used to tint it.
    /// The shapes match `assets/make_icon.py`.
    fn field(&self, u: f32, v: f32) -> (f32, f32) {
        let t = self.t;
        let (mu, mv) = (u / MOON_R, (v - MOON_V) / MOON_R);
        let r = (mu * mu + mv * mv).sqrt();
        let a = mv.atan2(mu);
        // the eye blinks now and then
        if (u - 0.27).hypot(v + 0.16) < 0.045 && (t % 5.3) > 0.16 { return (1.0, a); }
        if bird(u, v) { return (0.0, a); }
        if (v - 0.50).abs() < 0.04 && u.abs() < 0.96 { return (if r < 1.0 { 0.0 } else { 0.62 * smooth(0.96, 0.7, u.abs()) }, a); }
        if r < 1.0 {
            // moonlight drifting slowly across the face, over a faint moving texture
            let z = (1.0 - r * r).max(0.0).sqrt();
            let (lx, ly) = ((t * 0.45).cos() * 0.62, -0.45 + (t * 0.33).sin() * 0.25);
            let light = (mu * lx + mv * ly + z * 0.66).max(0.0);
            let wave = 0.07 * ((r * 11.0 - t * 1.4).sin() + (a * 3.0 + t * 0.8).sin() * (1.0 - r));
            return ((0.58 + 0.38 * light + wave).clamp(0.45, 1.0), a);
        }
        // faint outer halo
        let halo = (1.0 - smooth(1.0, 1.2, r)) * 0.14 * (0.6 + 0.4 * (t * 1.7 + a * 2.0).sin());
        (halo.clamp(0.0, 1.0), a)
    }
}

const MOON_V: f32 = -0.05;
const MOON_R: f32 = 0.84;

fn bird(u: f32, v: f32) -> bool {
    let (s, c) = (-32f32).to_radians().sin_cos();
    let (du, dv) = (u + 0.04, v - 0.15);
    let body = ((du * c + dv * s) / 0.39).powi(2) + ((-du * s + dv * c) / 0.24).powi(2) < 1.0;
    let head = (u - 0.23).hypot(v + 0.13) < 0.18;
    let beak = inside(u, v, &[(0.34, -0.25), (0.66, -0.09), (0.36, -0.02)]);
    let tail = inside(u, v, &[(-0.18, 0.10), (-0.66, 0.70), (-0.50, 0.74), (-0.02, 0.34)]);
    let legs = v > 0.33 && v < 0.50 && ((u > -0.01 && u < 0.06) || (u > 0.13 && u < 0.20));
    body || head || beak || tail || legs
}

fn inside(u: f32, v: f32, p: &[(f32, f32)]) -> bool {
    let mut hit = false;
    for (k, &(x1, y1)) in p.iter().enumerate() {
        let (x2, y2) = p[(k + p.len() - 1) % p.len()];
        if (y1 > v) != (y2 > v) && u < (x2 - x1) * (v - y1) / (y2 - y1) + x1 { hit = !hit; }
    }
    hit
}

impl canvas::Program<Msg> for Art {
    type State = ();
    fn draw(&self, _s: &(), renderer: &Renderer, _t: &Theme, bounds: Rectangle, _c: mouse::Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let c = self.cell;
        let fade = theme::cur_fade();
        let n = self.n;
        for y in 0..n {
            for x in 0..n {
                let u = (x as f32 + 0.5) / n as f32 * 2.0 - 1.0;
                let v = (y as f32 + 0.5) / n as f32 * 2.0 - 1.0;
                let (lum, ang) = self.field(u, v);
                if lum <= 0.02 { continue; }
                if lum > BAYER[y % 8][x % 8] {
                    // colour sweeps from the primary tone to teal and pink around the circle
                    // restrained: cool ice-blue with a faint teal/lavender drift, never a rainbow
                    let k = ((ang / 6.2832 + 0.5 + self.t * 0.03).fract() * std::f32::consts::TAU).sin() * 0.5 + 0.5;
                    let base = theme::lerp(theme::hex(0xC4D0F5), theme::hex(0xB4E3DA), k * 0.55);
                    let col = theme::lerp(base, theme::hex(0xD2C8F5), (1.0 - k) * 0.25);
                    let bright = 0.38 + 0.62 * lum;
                    let col = Color { r: col.r * bright, g: col.g * bright, b: col.b * bright, a: fade };
                    frame.fill_rectangle(Point::new(x as f32 * c, y as f32 * c), Size::new(if n > 40 { c - 0.5 } else { c - 0.2 }, if n > 40 { c - 0.5 } else { c - 0.2 }), col);
                }
            }
        }
        vec![frame.into_geometry()]
    }
}
