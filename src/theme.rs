//! Nightperch design language: tonal dark surfaces, generous radii, hairline borders.
use iced::{border, theme::Palette, Background, Border, Color, Shadow, Theme, Vector};
use std::sync::atomic::{AtomicU32, Ordering};

pub const fn hex(v: u32) -> Color { Color { r: ((v >> 16) & 255) as f32 / 255.0, g: ((v >> 8) & 255) as f32 / 255.0, b: (v & 255) as f32 / 255.0, a: 1.0 } }

pub const BG: Color = hex(0x14171C);
pub const SURFACE: Color = hex(0x1A1D22);
pub const SURFACE2: Color = hex(0x1E2229);
pub const SURFACE3: Color = hex(0x272C34);
pub const OUTLINE: Color = hex(0x2B3038);
pub const TEXT: Color = hex(0xE7EAF1);
pub const MUTED: Color = hex(0x8C94A6);
pub const FAINT: Color = hex(0x596074);
pub const PRIMARY: Color = hex(0x9DB0FF);
pub const PRIMARY_DIM: Color = hex(0x26305F);
pub const ON_PRIMARY: Color = hex(0x0E1433);
pub const TEAL: Color = hex(0x7ADBC4);
pub const AMBER: Color = hex(0xFFC27A);
pub const RED: Color = hex(0xFF8097);
pub const SPACE_COLORS: [Color; 8] = [hex(0x9DB0FF), hex(0x7ADBC4), hex(0xFFC27A), hex(0xF59BD0), hex(0xB9A2FF), hex(0x8AD7FF), hex(0xC5E27A), hex(0xFF9F8A)];

pub fn theme() -> Theme {
    // built once: the view asks for it for every message on every frame
    static THEME: std::sync::LazyLock<Theme> = std::sync::LazyLock::new(|| Theme::custom("Nightperch".to_string(), Palette { background: BG, text: TEXT, primary: PRIMARY, success: TEAL, warning: AMBER, danger: RED }));
    THEME.clone()
}

// ---- global fade used for screen transitions --------------------------------
static FADE: AtomicU32 = AtomicU32::new(0x3f800000); // 1.0
pub fn set_fade(v: f32) { FADE.store(v.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed); }
pub fn cur_fade() -> f32 { f32::from_bits(FADE.load(Ordering::Relaxed)) }
pub fn fa(f: f32, c: Color) -> Color { Color { a: c.a * f, ..c } }
pub fn fade(c: Color) -> Color { Color { a: c.a * f32::from_bits(FADE.load(Ordering::Relaxed)), ..c } }

pub fn lerp(a: Color, b: Color, t: f32) -> Color {
    let t = t.clamp(0.0, 1.0);
    Color { r: a.r + (b.r - a.r) * t, g: a.g + (b.g - a.g) * t, b: a.b + (b.b - a.b) * t, a: a.a + (b.a - a.a) * t }
}
pub fn alpha(c: Color, a: f32) -> Color { Color { a, ..c } }

pub fn card(bg: Color, radius: f32) -> impl Fn(&Theme) -> iced::widget::container::Style {
    let f = cur_fade();
    move |_| iced::widget::container::Style {
        background: Some(Background::Color(fa(f, bg))),
        border: Border { color: fa(f, OUTLINE), width: 1.0, radius: border::radius(radius) },
        ..Default::default()
    }
}
pub fn card_plain(bg: Color, radius: f32) -> impl Fn(&Theme) -> iced::widget::container::Style {
    let f = cur_fade();
    move |_| iced::widget::container::Style {
        background: Some(Background::Color(fa(f, bg))),
        border: Border { color: Color::TRANSPARENT, width: 0.0, radius: border::radius(radius) },
        ..Default::default()
    }
}
pub fn floating(bg: Color, radius: f32) -> impl Fn(&Theme) -> iced::widget::container::Style {
    let f = cur_fade();
    move |_| iced::widget::container::Style {
        background: Some(Background::Color(fa(f, bg))),
        border: Border { color: fa(f, alpha(Color::WHITE, 0.07)), width: 1.0, radius: border::radius(radius) },
        shadow: Shadow { color: Color { a: 0.45 * f, ..Color::BLACK }, offset: Vector::new(0.0, 10.0), blur_radius: 32.0 },
        ..Default::default()
    }
}
pub fn tinted(bg: Color, line: Color, radius: f32) -> impl Fn(&Theme) -> iced::widget::container::Style {
    let f = cur_fade();
    move |_| iced::widget::container::Style {
        background: Some(Background::Color(fa(f, bg))),
        border: Border { color: fa(f, line), width: 1.0, radius: border::radius(radius) },
        ..Default::default()
    }
}
pub fn dashed(radius: f32) -> impl Fn(&Theme) -> iced::widget::container::Style {
    let f = cur_fade();
    move |_| iced::widget::container::Style {
        background: Some(Background::Color(fa(f, alpha(SURFACE, 0.55)))),
        border: Border { color: fa(f, alpha(PRIMARY, 0.22)), width: 1.5, radius: border::radius(radius) },
        ..Default::default()
    }
}
pub fn text_in(c: Color) -> impl Fn(&Theme) -> iced::widget::text::Style { let f = cur_fade(); move |_| iced::widget::text::Style { color: Some(fa(f, c)) } }

pub fn input_style(_t: &Theme, status: iced::widget::text_input::Status) -> iced::widget::text_input::Style {
    use iced::widget::text_input::{Status, Style};
    let focused = matches!(status, Status::Focused { .. });
    Style {
        background: Background::Color(fade(SURFACE2)),
        border: Border { color: fade(if focused { PRIMARY } else { OUTLINE }), width: 1.0, radius: border::radius(14.0) },
        icon: MUTED, placeholder: FAINT, value: TEXT, selection: alpha(PRIMARY, 0.35),
    }
}
pub fn editor_style(_t: &Theme, _s: iced::widget::text_editor::Status) -> iced::widget::text_editor::Style {
    iced::widget::text_editor::Style {
        background: Background::Color(Color::TRANSPARENT),
        border: Border { color: Color::TRANSPARENT, width: 0.0, radius: border::radius(0.0) },
        placeholder: FAINT, value: fade(TEXT), selection: alpha(PRIMARY, 0.35),
    }
}
pub fn scroll_style(_t: &Theme, status: iced::widget::scrollable::Status) -> iced::widget::scrollable::Style {
    use iced::widget::scrollable::{Rail, Scroller, Style, AutoScroll};
    let hot = !matches!(status, iced::widget::scrollable::Status::Active { .. });
    let rail = Rail { background: None, border: Border::default(), scroller: Scroller { background: Background::Color(alpha(Color::WHITE, if hot { 0.22 } else { 0.08 })), border: border::rounded(8.0) } };
    Style { container: iced::widget::container::Style::default(), vertical_rail: rail, horizontal_rail: rail, gap: None, auto_scroll: AutoScroll { background: Background::Color(SURFACE3), border: border::rounded(20.0), shadow: Shadow::default(), icon: TEXT } }
}
pub fn slider_style(_t: &Theme, _s: iced::widget::slider::Status) -> iced::widget::slider::Style {
    use iced::widget::slider::{Handle, HandleShape, Rail, Style};
    Style { rail: Rail { backgrounds: (Background::Color(PRIMARY), Background::Color(SURFACE3)), width: 5.0, border: border::rounded(5.0) },
        handle: Handle { shape: HandleShape::Circle { radius: 9.0 }, background: Background::Color(TEXT), border_width: 0.0, border_color: Color::TRANSPARENT } }
}
