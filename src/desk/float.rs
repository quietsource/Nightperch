//! The small always-on-top window the highlight panel and the desktop assistant live in.
use crate::app::{App, Msg};
use iced::{window, Point, Size, Task};
use std::sync::Mutex;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Highlight,
    Assistant,
}

/// Which window is the floating one, for the event listeners that cannot see the app.
static OPEN: Mutex<Option<window::Id>> = Mutex::new(None);
pub fn is_float(id: window::Id) -> bool {
    *OPEN.lock().unwrap() == Some(id)
}

/// Space kept between the assistant and the screen's edges.
const GAP: f32 = 24.0;

fn settings(kind: Kind, at: Option<(i32, i32)>) -> window::Settings {
    let mut size = match kind {
        Kind::Highlight => Size::new(420.0, 540.0),
        Kind::Assistant => Size::new(600.0, 760.0),
    };
    let position = match at {
        // beside the selection; screen pixels become window units, kept on the screen the point is on
        Some((x, y)) => {
            let k = super::win::scale();
            let a = super::win::work_area(x, y);
            let (w, h) = ((size.width * k) as i32, (size.height * k) as i32);
            let px = (x + (12.0 * k) as i32).min(a.x + a.w - w - 8).max(a.x + 8);
            let py = (y + (12.0 * k) as i32).min(a.y + a.h - h - 8).max(a.y + 8);
            window::Position::Specific(Point::new(px as f32 / k, py as f32 / k))
        }
        // the assistant sits in the top right of the screen being used, clear of the edges
        None if kind == Kind::Assistant => {
            let k = super::win::scale();
            let p = super::win::pointer();
            let a = super::win::work_area(p.0, p.1);
            size.height = size.height.min(a.h as f32 / k - 2.0 * GAP);
            window::Position::Specific(Point::new((a.x + a.w) as f32 / k - size.width - GAP, a.y as f32 / k + GAP))
        }
        None => window::Position::Centered,
    };
    window::Settings {
        size,
        position,
        min_size: Some(Size::new(380.0, 420.0)),
        decorations: false,
        level: window::Level::AlwaysOnTop,
        exit_on_close_request: false,
        platform_specific: window::settings::PlatformSpecific {
            undecorated_shadow: true,
            skip_taskbar: kind == Kind::Highlight,
            corner_preference: window::settings::platform::CornerPreference::Round,
            ..Default::default()
        },
        ..Default::default()
    }
}

impl App {
    pub fn float_kind(&self) -> Option<Kind> {
        self.desk.float.map(|f| f.1)
    }

    /// Open (or bring forward) the floating window as this kind.
    pub fn open_float(&mut self, kind: Kind, at: Option<(i32, i32)>) -> Task<Msg> {
        if let Some((id, k)) = self.desk.float {
            if k == kind && at.is_none() {
                return window::gain_focus(id);
            }
        }
        let close = self.close_float_window();
        let (id, open) = window::open(settings(kind, at));
        self.desk.float = Some((id, kind));
        *OPEN.lock().unwrap() = Some(id);
        let ready = open.then(move |id| {
            // both are made see-through once their window exists
            let handle = window::raw_id::<Msg>(id).map(move |h| {
                Msg::Desk(match kind {
                    Kind::Assistant => super::Act::Assistant(super::assistant::Act::Handle(h)),
                    Kind::Highlight => super::Act::Highlight(super::highlight::Act::Handle(h)),
                })
            });
            let type_here = if kind == Kind::Highlight {
                iced::widget::operation::focus(super::highlight::ASK_BOX)
            } else {
                Task::none()
            };
            Task::batch([window::gain_focus(id), handle, type_here])
        });
        Task::batch([close, ready])
    }

    fn close_float_window(&mut self) -> Task<Msg> {
        *OPEN.lock().unwrap() = None;
        match self.desk.float.take() {
            Some((id, _)) => window::close(id),
            None => Task::none(),
        }
    }

    /// Close whatever is floating, and tidy up after it.
    pub fn close_float(&mut self) -> Task<Msg> {
        match self.float_kind() {
            Some(Kind::Highlight) => self.highlight_closed(),
            Some(Kind::Assistant) => {
                let back = self.assistant_closed();
                return Task::batch([self.close_float_window(), back]);
            }
            None => {}
        }
        self.close_float_window()
    }
}
