//! Open Generation design language (matching Nightperch): tonal dark surfaces, generous radii, hairline borders.
use iced::{border, Background, Border, Color, Shadow, Theme};

pub const fn hex(v: u32) -> Color {
    Color {
        r: ((v >> 16) & 255) as f32 / 255.0,
        g: ((v >> 8) & 255) as f32 / 255.0,
        b: (v & 255) as f32 / 255.0,
        a: 1.0,
    }
}

pub const SURFACE: Color = hex(0x202023);
pub const SURFACE2: Color = hex(0x252529);
pub const SURFACE3: Color = hex(0x303035);
pub const OUTLINE: Color = hex(0x303036);
pub const TEXT: Color = hex(0xEDEDF0);
pub const MUTED: Color = hex(0xABABB3);
pub const FAINT: Color = hex(0x85858F);
pub const PRIMARY: Color = hex(0xE8E8EC);
pub const ON_PRIMARY: Color = hex(0x111114);
pub const TEAL: Color = hex(0x7ADBC4);
pub const RED: Color = hex(0xFF8097);

pub fn alpha(c: Color, a: f32) -> Color {
    Color { a, ..c }
}

pub fn card_plain(bg: Color, radius: f32) -> impl Fn(&Theme) -> iced::widget::container::Style {
    move |_| iced::widget::container::Style {
        background: Some(Background::Color(bg)),
        border: Border { color: Color::TRANSPARENT, width: 0.0, radius: border::radius(radius) },
        ..Default::default()
    }
}

/// Nightperch-style tonal card: soft dark fill with an ultra-subtle 4% white hairline.
pub fn card_tonal(bg: Color, radius: f32) -> impl Fn(&Theme) -> iced::widget::container::Style {
    move |_| iced::widget::container::Style {
        background: Some(Background::Color(bg)),
        border: Border { color: alpha(Color::WHITE, 0.045), width: 1.0, radius: border::radius(radius) },
        ..Default::default()
    }
}

/// Nightperch-style toast: plain dark pill in bottom-right, no border and no shadow.
pub fn toast_style() -> impl Fn(&Theme) -> iced::widget::container::Style {
    move |_| iced::widget::container::Style {
        background: Some(Background::Color(hex(0x26262A))),
        border: Border { color: Color::TRANSPARENT, width: 0.0, radius: border::radius(10.0) },
        ..Default::default()
    }
}

pub fn input_style(_t: &Theme, status: iced::widget::text_input::Status) -> iced::widget::text_input::Style {
    use iced::widget::text_input::{Status, Style};
    let focused = matches!(status, Status::Focused { .. });
    Style {
        background: Background::Color(SURFACE2),
        border: Border {
            color: if focused { alpha(PRIMARY, 0.7) } else { alpha(Color::WHITE, 0.07) },
            width: 1.0,
            radius: border::radius(12.0),
        },
        icon: MUTED,
        placeholder: FAINT,
        value: TEXT,
        selection: alpha(PRIMARY, 0.35),
    }
}

pub fn scroll_style(_t: &Theme, status: iced::widget::scrollable::Status) -> iced::widget::scrollable::Style {
    use iced::widget::scrollable::{AutoScroll, Rail, Scroller, Style};
    let hot = !matches!(status, iced::widget::scrollable::Status::Active { .. });
    let rail = Rail {
        background: None,
        border: Border::default(),
        scroller: Scroller {
            background: Background::Color(alpha(Color::WHITE, if hot { 0.22 } else { 0.08 })),
            border: border::rounded(8.0),
        },
    };
    Style {
        container: iced::widget::container::Style::default(),
        vertical_rail: rail,
        horizontal_rail: rail,
        gap: None,
        auto_scroll: AutoScroll {
            background: Background::Color(SURFACE3),
            border: border::rounded(20.0),
            shadow: Shadow::default(),
            icon: TEXT,
        },
    }
}

pub fn slider_style(_t: &Theme, _s: iced::widget::slider::Status) -> iced::widget::slider::Style {
    use iced::widget::slider::{Handle, HandleShape, Rail, Style};
    Style {
        rail: Rail {
            backgrounds: (Background::Color(PRIMARY), Background::Color(SURFACE3)),
            width: 5.0,
            border: border::rounded(5.0),
        },
        handle: Handle {
            shape: HandleShape::Circle { radius: 8.0 },
            background: Background::Color(TEXT),
            border_width: 0.0,
            border_color: Color::TRANSPARENT,
        },
    }
}

/// Nightperch-style dark tonal dropdown button.
pub fn pick_style(_t: &Theme, status: iced::widget::pick_list::Status) -> iced::widget::pick_list::Style {
    use iced::widget::pick_list::{Status, Style};
    let hot = matches!(status, Status::Hovered | Status::Opened { .. });
    Style {
        text_color: TEXT,
        placeholder_color: FAINT,
        handle_color: MUTED,
        background: Background::Color(if hot { SURFACE3 } else { SURFACE2 }),
        border: Border {
            color: if hot { alpha(Color::WHITE, 0.10) } else { alpha(Color::WHITE, 0.05) },
            width: 1.0,
            radius: border::radius(10.0),
        },
    }
}

/// Nightperch-style dark dropdown popup menu (no harsh outline, soft selection pill).
pub fn pick_menu_style(_t: &Theme) -> iced::overlay::menu::Style {
    iced::overlay::menu::Style {
        background: Background::Color(hex(0x1E1E22)),
        border: Border {
            color: alpha(Color::WHITE, 0.07),
            width: 1.0,
            radius: border::radius(10.0),
        },
        text_color: TEXT,
        selected_text_color: TEXT,
        selected_background: Background::Color(hex(0x34343A)),
        shadow: Shadow { color: Color { a: 0.45, ..Color::BLACK }, offset: iced::Vector::new(0.0, 8.0), blur_radius: 24.0 },
    }
}
