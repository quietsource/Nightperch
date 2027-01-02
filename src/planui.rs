//! The implementation plan in the chat: a card to approve it from, and the whole of it to read.
use crate::app::*;
use crate::icons::icon;
use crate::theme::{self, *};
use crate::ui::{bold, fill, pad, txt, El, Look};
use iced::widget::{column, container, markdown, mouse_area, row, scrollable, space, stack};
use iced::{Alignment, Background, Border, Color, Length, Padding};

impl App {
    fn plan_state(&self, msg: i64) -> (&'static str, Color) {
        match self.plans.get(&msg).map(|p| p.status.as_str()) {
            Some(crate::coder::APPROVED) => ("Approved", TEAL),
            _ if self.plan_waits(msg) => ("Waiting for your approval", AMBER),
            _ => ("Replaced by a newer plan", FAINT),
        }
    }

    fn proceed_button(&self, key: String, msg: i64) -> El<'_> {
        self.btn(
            &key,
            Some("check"),
            "Proceed",
            (!self.working()).then_some(Msg::ProceedPlan(msg)),
            Look::primary().p(pad(7.0, 18.0)),
            ON_PRIMARY,
        )
    }

    /// The card that stands in the chat where a plan was proposed.
    pub(crate) fn plan_card(&self, msg: i64) -> Option<El<'_>> {
        let plan = self.plans.get(&msg)?;
        let (state, colour) = self.plan_state(msg);
        let count = match plan.steps.len() {
            0 => String::new(),
            1 => "1 step · ".into(),
            n => format!("{n} steps · "),
        };
        let mut body = column![
            row![
                icon("check", 15.0, PRIMARY),
                txt("Implementation plan", 12.0, MUTED),
                fill(),
                txt(format!("{count}{state}"), 12.0, colour)
            ]
            .spacing(9)
            .align_y(Alignment::Center),
            bold(plan.title.clone(), 16.0, TEXT)
        ]
        .spacing(9);
        if !plan.summary.is_empty() {
            body = body.push(txt(crate::ui::short(&plan.summary, 400), 13.5, MUTED));
        }
        let mut buttons = row![self.btn(
            &format!("planopen{msg}"),
            Some("file"),
            "Review plan",
            Some(Msg::OpenPlan(msg)),
            Look::tonal().p(pad(7.0, 14.0)),
            TEXT,
        )]
        .spacing(9);
        if self.plan_waits(msg) {
            buttons = buttons.push(self.proceed_button(format!("plango{msg}"), msg));
        }
        body = body.push(buttons);
        let card = container(body)
            .padding(pad(14.0, 18.0))
            .max_width(640)
            .style(theme::card_plain(theme::pick(hex(0x202024), theme::PANEL_CARD), 18.0));
        // anywhere on the card opens it; the buttons take their own presses first
        Some(mouse_area(card).on_press(Msg::OpenPlan(msg)).interaction(iced::mouse::Interaction::Pointer).into())
    }

    /// The whole plan, over the chat.
    pub(crate) fn plan_layer(&self) -> Option<El<'_>> {
        let (msg, body) = self.plan_view.as_ref()?;
        let msg = *msg;
        let plan = self.plans.get(&msg)?;
        let a = self.anims.get("sheet").clamp(0.0, 1.0);
        let (state, colour) = self.plan_state(msg);
        let head = row![
            column![bold(plan.title.clone(), 17.0, TEXT), txt(state, 12.0, colour)].spacing(3).width(Length::Fill),
            self.icon_btn("plan-x", "x", Some(Msg::ClosePlan), MUTED)
        ]
        .spacing(10)
        .align_y(Alignment::Center);
        let text = markdown::view(body, markdown::Settings::with_text_size(14.0, theme::theme())).map(Msg::Link);
        let content = scrollable(container(text).padding(Padding { right: 14.0, bottom: 20.0, ..Padding::ZERO }))
            .style(theme::scroll_style)
            .height(Length::Fill);
        let mut sheet = column![head, content].spacing(16);
        if self.plan_waits(msg) {
            sheet = sheet.push(
                row![
                    txt("To change something, close this and say what.", 12.0, FAINT),
                    fill(),
                    self.proceed_button("plan-go".into(), msg)
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            );
        }
        let f = theme::cur_fade();
        let panel = container(sheet)
            .padding(Padding { top: 18.0, left: 24.0, right: 18.0, bottom: 16.0 })
            .max_width(780)
            .height(Length::Fill)
            .style(move |_| container::Style {
                background: Some(Background::Color(fa(f, hex(0x202024)))),
                border: Border { color: fa(f, alpha(Color::WHITE, 0.07)), width: 1.0, radius: 22.0.into() },
                shadow: iced::Shadow {
                    color: Color { a: 0.5 * f * a, ..Color::BLACK },
                    offset: iced::Vector::new(-8.0, 0.0),
                    blur_radius: 36.0,
                },
                ..Default::default()
            });
        let placed = container(mouse_area(panel).on_press(Msg::Noop))
            .align_right(Length::Fill)
            .height(Length::Fill)
            .padding(Padding { top: 52.0, bottom: 10.0, right: 10.0 - (1.0 - a) * 60.0, left: 60.0 });
        let scrim =
            mouse_area(container(space()).width(Length::Fill).height(Length::Fill).style(move |_| container::Style {
                background: Some(Background::Color(alpha(Color::BLACK, 0.34 * a))),
                ..Default::default()
            }))
            .on_press(Msg::ClosePlan);
        Some(stack![scrim, placed].into())
    }
}
