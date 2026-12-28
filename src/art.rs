//! Nightperch's mark: a bird on a perch against an animated, ordered-dithered pixel moon.
use crate::app::Msg;
use crate::theme;
use iced::widget::canvas::{self, Canvas, Frame, Geometry};
use iced::{mouse, Color, Length, Point, Rectangle, Renderer, Size, Theme};

const N_FULL: usize = 88; // cells per side of the hero art
const BAYER: [[f32; 8]; 8] = {
    // 8x8 Bayer matrix, normalised to (0,1)
    const M: [[u8; 8]; 8] = [
        [0, 32, 8, 40, 2, 34, 10, 42],
        [48, 16, 56, 24, 50, 18, 58, 26],
        [12, 44, 4, 36, 14, 46, 6, 38],
        [60, 28, 52, 20, 62, 30, 54, 22],
        [3, 35, 11, 43, 1, 33, 9, 41],
        [51, 19, 59, 27, 49, 17, 57, 25],
        [15, 47, 7, 39, 13, 45, 5, 37],
        [63, 31, 55, 23, 61, 29, 53, 21],
    ];
    let mut o = [[0f32; 8]; 8];
    let mut y = 0;
    while y < 8 {
        let mut x = 0;
        while x < 8 {
            o[y][x] = (M[y][x] as f32 + 0.5) / 64.0;
            x += 1;
        }
        y += 1;
    }
    o
};

/// The app's mark, for headers.
pub fn logo() -> iced::widget::image::Handle {
    static L: std::sync::LazyLock<iced::widget::image::Handle> = std::sync::LazyLock::new(|| {
        iced::widget::image::Handle::from_bytes(include_bytes!("../assets/nightperch-256.png").as_slice())
    });
    L.clone()
}

/// How long the boot splash shows, and how much of the end of it is the fade into the app.
pub const SPLASH: f32 = 2.5;
pub const SPLASH_OUT: f32 = 0.45;
/// When the bird blinks, once, before the fade.
const BLINK: std::ops::Range<f32> = 1.5..1.68;

/// Black, the bird's moon coming alive, then a fade through to the app.
pub fn splash<'a>(t: f32) -> iced::Element<'a, Msg> {
    let out = ((SPLASH - t) / SPLASH_OUT).clamp(0.0, 1.0);
    let shown = (t / 0.4).clamp(0.0, 1.0) * out;
    let art = Art { t: t + 0.6, cell: 3.6, n: N_FULL, live: None, splash: Some((shown, BLINK.contains(&t))) };
    // the name comes and goes with the bird
    let name =
        iced::widget::text("Nightperch").size(38).font(crate::ui::semi()).color(Color { a: shown, ..Color::WHITE });
    let mark = iced::widget::column![name, art.view()].spacing(18).align_x(iced::Alignment::Center);
    // the maker's name, quietly, along the bottom edge
    let by = iced::widget::text("by quietsource")
        .size(12.5)
        .font(crate::ui::sans())
        .color(Color { a: shown * 0.38, ..Color::WHITE });
    let page = iced::widget::column![
        iced::widget::container(mark).center_x(Length::Fill).center_y(Length::Fill),
        iced::widget::container(by)
            .center_x(Length::Fill)
            .padding(iced::Padding { bottom: 28.0, ..iced::Padding::ZERO }),
    ];
    let page = iced::widget::container(page).style(move |_| iced::widget::container::Style {
        background: Some(iced::Background::Color(Color { a: out, ..Color::BLACK })),
        ..Default::default()
    });
    // a click skips to the fade
    iced::widget::opaque(iced::widget::mouse_area(page).on_press(Msg::SkipSplash))
}

pub struct Art {
    /// on the boot splash: how opaque it is, and whether the eye is shut
    splash: Option<(f32, bool)>,
    pub t: f32,
    pub cell: f32,
    pub n: usize,
    live: Option<(Mood, f32)>,
}

/// What the bird is doing in a live conversation.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Mood {
    Waking,
    #[default]
    Listening,
    Speaking,
    Thinking,
    Working,
    Waiting,
    Muted,
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Art {
    /// The bird, alive: `level` is how loud the voice being heard (or spoken) is, 0..1.
    pub fn live(t: f32, mood: Mood, level: f32) -> Art {
        Art { splash: None, t, cell: 3.4, n: 96, live: Some((mood, level.clamp(0.0, 1.0))) }
    }
    /// The live bird at the head of the conversation, leaving room for the words under it.
    pub fn stage(t: f32, mood: Mood, level: f32) -> Art {
        Art { cell: 2.2, ..Art::live(t, mood, level) }
    }
    /// The same mark, scaled down to `px` pixels: the app's loading indicator.
    pub fn mini(t: f32, px: f32) -> Art {
        let n = if px < 24.0 {
            12
        } else if px < 40.0 {
            16
        } else {
            20
        };
        Art { splash: None, t: t * 1.6, cell: px / n as f32, n, live: None }
    }
    /// The bird for the card on the desktop: fewer, so each cell stays a crisp pixel.
    pub fn card(t: f32, mood: Mood, level: f32) -> Art {
        Art { splash: None, t, cell: 3.0, n: 46, live: Some((mood, level.clamp(0.0, 1.0))) }
    }
    pub fn size(&self) -> f32 {
        self.n as f32 * self.cell
    }
    pub fn view<'a>(self) -> iced::Element<'a, Msg> {
        let s = self.size();
        Canvas::new(self).width(Length::Fixed(s)).height(Length::Fixed(s)).into()
    }
    /// The lit cells and their colours.
    pub fn cells(&self, fade: f32) -> Vec<(usize, usize, Color)> {
        let n = self.n;
        let mut out = vec![];
        for y in 0..n {
            for x in 0..n {
                let u = (x as f32 + 0.5) / n as f32 * 2.0 - 1.0;
                let v = (y as f32 + 0.5) / n as f32 * 2.0 - 1.0;
                let (lum, ang) = match self.live {
                    Some((mood, level)) => self.live_field(mood, level, x, y),
                    None => self.field(u, v),
                };
                if lum <= 0.02 {
                    continue;
                }
                if lum > BAYER[y % 8][x % 8] {
                    // colour sweeps from the primary tone to teal and pink around the circle
                    // restrained: cool ice-blue with a faint teal/lavender drift, never a rainbow
                    let k = ((ang / std::f32::consts::TAU + 0.5 + self.t * 0.03).fract() * std::f32::consts::TAU).sin()
                        * 0.5
                        + 0.5;
                    let base = theme::lerp(theme::hex(0xC4D0F5), theme::hex(0xB4E3DA), k * 0.55);
                    let col = theme::lerp(base, theme::hex(0xD2C8F5), (1.0 - k) * 0.25);
                    // the live bird takes on the colour of what it is doing
                    let col = match self.live {
                        Some((Mood::Listening, _)) => theme::lerp(col, theme::TEAL, 0.5),
                        Some((Mood::Speaking, _)) => theme::lerp(col, theme::PRIMARY, 0.55),
                        Some((Mood::Thinking | Mood::Waiting | Mood::Waking, _)) => {
                            theme::lerp(col, theme::AMBER, 0.45)
                        }
                        Some((Mood::Muted, _)) => theme::lerp(col, theme::MUTED, 0.8),
                        _ => col,
                    };
                    let bright = 0.38 + 0.62 * lum;
                    let col = Color { r: col.r * bright, g: col.g * bright, b: col.b * bright, a: fade };
                    out.push((x, y, col));
                }
            }
        }
        out
    }
    /// Luminance 0..1 of the artwork at normalised coordinates (u, v) in [-1, 1], and the angle used to tint it.
    /// The shapes match `assets/make_icon.py`.
    fn field(&self, u: f32, v: f32) -> (f32, f32) {
        let t = self.t;
        let (mu, mv) = (u / MOON_R, (v - MOON_V) / MOON_R);
        let r = (mu * mu + mv * mv).sqrt();
        let a = mv.atan2(mu);
        // the eye blinks now and then
        if (u - 0.27).hypot(v + 0.16) < 0.045 && !self.splash.map_or((t % 5.3) <= 0.16, |s| s.1) {
            return (1.0, a);
        }
        if bird(u, v) {
            return (0.0, a);
        }
        if (v - 0.50).abs() < 0.04 && u.abs() < 0.96 {
            return (if r < 1.0 { 0.0 } else { 0.62 * smooth(0.96, 0.7, u.abs()) }, a);
        }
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

// ---------------------------------------------------------------- the live bird
impl Art {
    /// `field` for the live screen: the same scene with room around it, a beak that moves with the
    /// voice, a head that lifts to listen, eyes that close when muted, and rings, comets and stars.
    fn live_field(&self, mood: Mood, level: f32, x: usize, y: usize) -> (f32, f32) {
        let t = self.t;
        let n = self.n as f32;
        // the moon takes the middle; what surrounds it is for sound and motion
        let u = ((x as f32 + 0.5) / n * 2.0 - 1.0) * 1.34;
        let v = ((y as f32 + 0.5) / n * 2.0 - 1.0) * 1.34;
        let breath = (t * 1.5).sin();
        let asleep = matches!(mood, Mood::Muted | Mood::Waking);
        let (hx, hy) = match mood {
            Mood::Listening => (0.012 * level, -0.035 * level + 0.006 * breath),
            Mood::Speaking => (0.0, -0.022 * level + 0.012 * level * (t * 11.0).sin()),
            Mood::Thinking => (0.022 * (t * 1.1).sin(), -0.012),
            Mood::Working => (0.0, 0.028 * (t * 4.0).sin().max(0.0)),
            _ if asleep => (0.0, 0.03 + 0.008 * breath),
            _ => (0.0, 0.007 * breath),
        };
        let open = if mood == Mood::Speaking { (level * 1.5).min(1.0) } else { 0.0 };

        let (mu, mv) = (u / MOON_R, (v - MOON_V) / MOON_R);
        let r = (mu * mu + mv * mv).sqrt();
        let a = mv.atan2(mu);
        let eye = (u - 0.27 - hx, v + 0.16 - hy);
        if !asleep && eye.0.hypot(eye.1) < if self.n < 60 { 0.068 } else { 0.045 } && (t % 4.7) > 0.14 {
            return (1.0, a);
        }
        if asleep && eye.0.abs() < 0.05 && eye.1.abs() < if self.n < 60 { 0.032 } else { 0.012 } {
            return (0.8, a);
        }
        if live_bird(u, v, hx, hy, open, 0.006 * breath) {
            return (0.0, a);
        }
        if (v - 0.50).abs() < 0.04 && u.abs() < 0.96 {
            return (if r < 1.0 { 0.0 } else { 0.62 * smooth(0.96, 0.7, u.abs()) }, a);
        }
        if r < 1.0 {
            let z = (1.0 - r * r).max(0.0).sqrt();
            let (lx, ly) = ((t * 0.45).cos() * 0.62, -0.45 + (t * 0.33).sin() * 0.25);
            let light = (mu * lx + mv * ly + z * 0.66).max(0.0);
            let stir = if mood == Mood::Speaking { 0.07 + 0.22 * level } else { 0.07 };
            let wave = stir * ((r * 11.0 - t * 2.2).sin() + (a * 3.0 + t * 0.8).sin() * (1.0 - r)) * 0.8;
            let dim = if asleep { 0.62 } else { 1.0 };
            return (((0.55 + 0.38 * light + wave + 0.08 * level).clamp(0.40, 1.0)) * dim, a);
        }
        let out = r - 1.0;
        let mut lum = (1.0 - smooth(1.0, 1.2, r)) * (0.12 + 0.3 * level) * (0.6 + 0.4 * (t * 1.7 + a * 2.0).sin());
        match mood {
            // rings leave the moon as it speaks, and arrive as it hears you
            Mood::Speaking | Mood::Listening if level > 0.04 => {
                let way = if mood == Mood::Speaking { -1.0 } else { 1.0 };
                let ring = (r * 17.0 + way * t * 9.0 + (a * 5.0 + t * 2.0).sin() * level).sin();
                if ring > 0.45 {
                    lum =
                        lum.max((ring - 0.45) * 1.8 * (0.35 + level) * (1.0 - smooth(0.05, 0.25 + 0.35 * level, out)));
                }
            }
            // something circling while it thinks or works
            Mood::Thinking | Mood::Working | Mood::Waiting | Mood::Waking if out > 0.07 && out < 0.17 => {
                let arms = if mood == Mood::Working { 2.0 } else { 1.0 };
                let speed = match mood {
                    Mood::Working => 3.6,
                    Mood::Waiting => 0.9,
                    _ => 2.3,
                };
                let behind = ((t * speed - a) * arms).rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU;
                lum = lum.max((1.0 - behind).powi(3) * 0.95);
            }
            _ => {}
        }
        // a few stars further out
        if r > 1.22 {
            // scattered, not patterned: mix the cell's position well before using it
            let mut k = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
            k = (k ^ (k >> 15)).wrapping_mul(0x2C1B_3C6D);
            let h = (k >> 16) as f32 / 65536.0;
            if h < 0.012 {
                lum = lum.max(0.25 + 0.65 * (0.5 + 0.5 * (t * 1.6 + h * 900.0).sin()).powi(3));
            }
        }
        (lum.clamp(0.0, 1.0), a)
    }
}

fn live_bird(u: f32, v: f32, hx: f32, hy: f32, open: f32, breath: f32) -> bool {
    let (s, c) = (-32f32).to_radians().sin_cos();
    let (du, dv) = (u + 0.04, v - 0.15);
    let body = ((du * c + dv * s) / (0.39 + breath)).powi(2) + ((-du * s + dv * c) / (0.24 + breath)).powi(2) < 1.0;
    let (p, q) = (u - hx, v - hy);
    let head = (p - 0.23).hypot(q + 0.13) < 0.18;
    // the beak parts: the upper half lifts a little, the lower half drops
    let upper = inside(p, q, &[(0.34, -0.25), (0.66, -0.09 - 0.05 * open), (0.36, -0.09)]);
    let lower = inside(p, q, &[(0.36, -0.10 + 0.02 * open), (0.62, -0.085 + 0.14 * open), (0.33, -0.02 + 0.05 * open)]);
    let tail = inside(u, v, &[(-0.18, 0.10), (-0.66, 0.70), (-0.50, 0.74), (-0.02, 0.34)]);
    let legs = v > 0.33 && v < 0.50 && ((u > -0.01 && u < 0.06) || (u > 0.13 && u < 0.20));
    body || head || upper || lower || tail || legs
}

/// The mark as a small round badge, smooth at any size: the bird and its perch against the moon,
/// on black. RGBA, not premultiplied.
pub fn badge(n: usize) -> Vec<u8> {
    const S: usize = 6;
    let mut out = Vec::with_capacity(n * n * 4);
    for y in 0..n {
        for x in 0..n {
            let (mut light, mut cover) = (0.0f32, 0.0f32);
            for k in 0..S * S {
                let px = (x as f32 + ((k % S) as f32 + 0.5) / S as f32) / n as f32 * 2.0 - 1.0;
                let py = (y as f32 + ((k / S) as f32 + 0.5) / S as f32) / n as f32 * 2.0 - 1.0;
                let r = px.hypot(py);
                if r > 0.99 {
                    continue;
                }
                cover += 1.0;
                let (u, v) = (px / 0.90, py / 0.90);
                let moon = u.hypot(v - MOON_V) < MOON_R * 0.92;
                let eye = (u - 0.27).hypot(v + 0.16) < 0.045;
                let perch = (v - 0.50).abs() < 0.05 && u.abs() < 0.92;
                light += if r > 0.92 {
                    96.0 // a rim, so it stands off a dark page
                } else if eye {
                    240.0
                } else if bird(u, v) || (perch && moon) {
                    14.0
                } else if perch {
                    150.0
                } else if moon {
                    236.0
                } else {
                    14.0
                };
            }
            let grey = if cover > 0.0 { (light / cover).round() as u8 } else { 0 };
            let alpha = (cover / (S * S) as f32 * 255.0).round() as u8;
            out.extend_from_slice(&[grey, grey, grey, alpha]);
        }
    }
    out
}

/// The badge as a picture for the app's own windows.
pub fn badge_handle() -> iced::widget::image::Handle {
    static BADGE: std::sync::LazyLock<iced::widget::image::Handle> =
        std::sync::LazyLock::new(|| iced::widget::image::Handle::from_rgba(96, 96, badge(96)));
    BADGE.clone()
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
        if (y1 > v) != (y2 > v) && u < (x2 - x1) * (v - y1) / (y2 - y1) + x1 {
            hit = !hit;
        }
    }
    hit
}

impl canvas::Program<Msg> for Art {
    type State = ();
    fn draw(&self, _s: &(), renderer: &Renderer, _t: &Theme, bounds: Rectangle, _c: mouse::Cursor) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let c = self.cell;
        let dot = if self.n > 40 { c - 0.5 } else { c - 0.2 };
        for (x, y, col) in self.cells(self.splash.map_or_else(theme::cur_fade, |s| s.0)) {
            frame.fill_rectangle(Point::new(x as f32 * c, y as f32 * c), Size::new(dot, dot), col);
        }
        vec![frame.into_geometry()]
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_splash_bird_blinks_once() {
        let eye = |shut| {
            let mut a = super::Art { splash: None, t: 1.0, cell: 2.9, n: super::N_FULL, live: None };
            a.splash = Some((1.0, shut));
            a.field(0.27, -0.16).0
        };
        assert_eq!((eye(false), eye(true)), (1.0, 0.0));
        const { assert!(super::BLINK.end < super::SPLASH - super::SPLASH_OUT) };
    }
}
