//! Models → Compare: two models, neither of which needs to be on this PC.
use crate::app::*;
use crate::compare::{self, Comparison, Profile, Section};
use crate::hf;
use crate::theme::*;
use crate::ui::*;
use iced::widget::{column, container, row, space, Column};
use iced::{Alignment, Length, Task};

/// The context lengths the slider stops at.
const CONTEXTS: [u64; 12] = [4, 8, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1024];

#[derive(Debug, Default)]
pub struct State {
    /// the Compare page is the one showing under Models
    pub open: bool,
    pub a: String,
    pub b: String,
    pub busy: bool,
    pub error: String,
    /// which of `CONTEXTS` the "on this PC" figures are worked out for
    pub ctx: usize,
    pub result: Option<Box<Comparison>>,
}

#[derive(Debug, Clone)]
pub enum CompareMsg {
    Open,
    A(String),
    B(String),
    Pick(String),
    Context(u8),
    Run,
    Done(Result<Box<Comparison>, String>),
}

impl App {
    pub(crate) fn compare_msg(&mut self, m: CompareMsg) -> Task<Msg> {
        match m {
            CompareMsg::Context(i) => self.cmp.ctx = i as usize,
            CompareMsg::Open => {
                if self.cmp.result.is_none() {
                    self.cmp.ctx = 3;
                }
                self.cmp.open = true;
                self.eng_tab = false;
                self.installed_tab = false;
            }
            CompareMsg::A(v) => self.cmp.a = v,
            CompareMsg::B(v) => self.cmp.b = v,
            // a model from the library goes into the first empty box
            CompareMsg::Pick(v) => {
                if self.cmp.a.trim().is_empty() {
                    self.cmp.a = v;
                } else {
                    self.cmp.b = v;
                }
            }
            CompareMsg::Run => {
                let (a, b) = (self.cmp.a.trim().to_string(), self.cmp.b.trim().to_string());
                if self.cmp.busy || a.is_empty() || b.is_empty() {
                    return Task::none();
                }
                self.cmp.busy = true;
                self.cmp.error.clear();
                return Task::perform(compare::run(a, b), |r| Msg::Compare(CompareMsg::Done(r.map(Box::new))));
            }
            CompareMsg::Done(r) => {
                self.cmp.busy = false;
                match r {
                    Ok(c) => self.cmp.result = Some(c),
                    Err(e) => {
                        self.cmp.result = None;
                        self.cmp.error = e;
                    }
                }
            }
        }
        Task::none()
    }

    pub(crate) fn compare_view(&self) -> El<'_> {
        let s = &self.cmp;
        let field = |ph: &str, v: &str, on: fn(String) -> CompareMsg| {
            self.search_bar(ph, v, move |x| Msg::Compare(on(x)), Msg::Compare(CompareMsg::Run))
        };
        let ready = !s.busy && !s.a.trim().is_empty() && !s.b.trim().is_empty();
        let go = self.btn(
            "cmp-run",
            None,
            if s.busy { "Fetching…" } else { "Compare" },
            ready.then_some(Msg::Compare(CompareMsg::Run)),
            Look::primary().p(pad(11.0, 20.0)),
            ON_PRIMARY,
        );
        let mut page: Column<'_, Msg> = column![row![
            field("First model, e.g. Qwen4-35B-A3B", &s.a, CompareMsg::A),
            field("Second model", &s.b, CompareMsg::B),
            go
        ]
        .spacing(10)
        .align_y(Alignment::Center)]
        .spacing(20);
        if !s.error.is_empty() {
            page = page.push(txt(s.error.clone(), 13.0, AMBER));
        }
        let Some(c) = &s.result else {
            let mut mine = row![].spacing(6);
            for (name, _, _) in self.installed.iter().take(8) {
                let (pretty, _) = hf::pretty(name);
                mine = mine.push(self.tap(
                    &format!("cmp-p{name}"),
                    txt(short(&pretty, 30), 12.5, MUTED),
                    Some(Msg::Compare(CompareMsg::Pick(pretty.clone()))),
                    Look::chip(false).p(pad(6.0, 11.0)),
                ));
            }
            return page
                .push(txt(
                    "Any two models on Hugging Face; nothing is downloaded. Their names are looked up on Hugging Face, \
                     OpenRouter, SWE-bench and Aider.",
                    12.5,
                    FAINT,
                ))
                .push(mine.wrap())
                .into();
        };
        let (a, b) = (&c.a, &c.b);

        let (vram, ram) = self.compare_memory();
        let at = s.ctx.min(CONTEXTS.len() - 1);
        let ctx = CONTEXTS[at] * 1024;
        let (pa, pb) = (compare::on_this_pc(a, ctx, vram, ram), compare::on_this_pc(b, ctx, vram, ram));
        let slider = iced::widget::slider(0..=(CONTEXTS.len() - 1) as u8, at as u8, |i| {
            Msg::Compare(CompareMsg::Context(i))
        })
        .style(crate::theme::slider_style);
        let label = if CONTEXTS[at] >= 1024 { "1M".to_string() } else { format!("{}K", CONTEXTS[at]) };
        let chosen = column![
            row![txt("Context length", 13.0, TEXT), space().width(Length::Fill), bold(label, 13.0, TEXT)],
            slider
        ]
        .spacing(8);
        let memory = |p: &Profile, need: u64| -> El<'static> {
            if need == 0 {
                return txt("—", 13.0, FAINT).into();
            }
            let mut col = column![txt(compare::gb(need), 13.0, TEXT)].spacing(3);
            if p.context > 0 && ctx > p.context {
                let trained = format!("Past the {}K it was trained for.", p.context / 1024);
                col = col.push(txt(trained, 11.5, AMBER));
            }
            col.into()
        };
        let verdict = |(head, why): (&'static str, String)| -> El<'static> {
            column![bold(head, 13.0, TEXT), txt(why, 12.0, MUTED)].spacing(3).into()
        };
        let engine = |p: &Profile, v: (&'static str, String)| -> El<'static> {
            let mut col = column![verdict(v)].spacing(3);
            let rec = self.eng_recs.iter().find(|r| {
                r.repo.rsplit('/').next().is_some_and(|x| x.to_lowercase().starts_with(&p.name().to_lowercase()))
            });
            if let Some((t, at)) = rec.and_then(|r| r.tps.map(|t| (t, r.rec_ctx))) {
                let line = format!("Its own estimate: {t:.0} tokens/s at {}K.", at / 1024);
                col = col.push(txt(line, 12.0, FAINT));
            }
            col.into()
        };
        let have = |p: &Profile| -> El<'static> {
            let name = p.name().to_lowercase();
            let mine = self.installed.iter().any(|(n, _, _)| n.to_lowercase().contains(&name));
            txt(if mine { "Yes" } else { "No" }, 13.0, TEXT).into()
        };
        let pc_title = format!("On this PC: {:.0} GB graphics, {:.0} GB memory", gib(vram), gib(ram));
        page = page.push(crate::ui2::card(
            &pc_title,
            vec![
                crate::ui2::cell(line("", head(a), head(b))),
                crate::ui2::cell(chosen),
                crate::ui2::cell(line("Memory needed", memory(a, pa.need), memory(b, pb.need))),
                crate::ui2::cell(line("llama.cpp", verdict(pa.llama), verdict(pb.llama))),
                crate::ui2::cell(line("Nightperch Engine", engine(a, pa.engine), engine(b, pb.engine))),
                crate::ui2::cell(line("Already on this PC", have(a), have(b))),
                crate::ui2::cell(txt("Memory and placement are estimates from each model's published shape.", 11.5, FAINT)),
            ],
        ));

        let spec = |name: &'static str, x: String, y: String| {
            crate::ui2::cell(line(name, txt(x, 13.0, TEXT).into(), txt(y, 13.0, TEXT).into()))
        };
        let or_dash = |s: String| if s.is_empty() { "—".to_string() } else { s };
        let count = |n: u64| if n == 0 { String::new() } else { format!("{:.1}B", n as f64 / 1e9) };
        let size = |p: &Profile| match (p.q4, p.q4_guessed) {
            (0, _) => "—".to_string(),
            (n, true) => format!("about {}", hf::human(n)),
            (n, false) => hf::human(n),
        };
        let kind = |p: &Profile| if p.moe { "Mixture of experts" } else { "Dense" }.to_string();
        let context = |n: u64| if n == 0 { String::new() } else { format!("{}K", n / 1024) };
        page = page.push(crate::ui2::card(
            "The models",
            vec![
                spec("Parameters", or_dash(count(a.params)), or_dash(count(b.params))),
                spec("Design", kind(a), kind(b)),
                spec("Context", or_dash(context(a.context)), or_dash(context(b.context))),
                spec("4-bit download", size(a), size(b)),
                spec("Licence", or_dash(a.license.clone()), or_dash(b.license.clone())),
                spec("Downloads (30 days)", hf::short_num(a.downloads), hf::short_num(b.downloads)),
                spec("Likes", hf::short_num(a.likes), hf::short_num(b.likes)),
            ],
        ));

        for section in Section::ALL {
            let mut rows: Vec<El<'_>> = vec![];
            for l in c.lines(section) {
                let cell = |mine: Option<&compare::Metric>, other: Option<&compare::Metric>| -> El<'static> {
                    let Some(m) = mine else { return txt("—", 13.0, FAINT).into() };
                    match other {
                        Some(o) if m.value > o.value => bold(m.text.clone(), 13.0, TEAL).into(),
                        _ => txt(m.text.clone(), 13.0, TEXT).into(),
                    }
                };
                rows.push(crate::ui2::cell(line(l.name, cell(l.a, l.b), cell(l.b, l.a))));
            }
            if rows.is_empty() {
                rows.push(crate::ui2::cell(txt("Neither model has been measured here.", 12.5, FAINT)));
            }
            rows.push(crate::ui2::cell(txt(section.source(), 11.5, FAINT)));
            page = page.push(crate::ui2::card(section.title(), rows));
        }

        let (wa, wb, shared) = c.leads();
        let verdict = if shared == 0 {
            "No independent measurement covers both, so there is no overall lead to report.".to_string()
        } else {
            format!(
                "Of {shared} independent measures both have, {} leads on {wa} and {} on {wb}.",
                a.name(),
                b.name()
            )
        };
        page = page.push(txt(verdict, 13.5, TEXT));
        if !c.missing.is_empty() {
            page = page.push(txt(format!("Couldn't reach: {}.", c.missing.join(", ")), 12.0, AMBER));
        }
        page.into()
    }

    /// Graphics and system memory, as the engine reports them when it is there.
    fn compare_memory(&self) -> (u64, u64) {
        match &self.eng_hw {
            Some(h) if h.vram > 0 => (h.vram, h.ram),
            _ => (self.hw.best_vram_mb() << 20, hf::system_ram()),
        }
    }
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

fn head<'a>(p: &Profile) -> El<'a> {
    column![bold(short(p.name(), 34), 17.0, TEXT), txt(short(&p.id, 46), 11.5, FAINT)].spacing(2).into()
}

/// A label and the two models' answers, in columns.
fn line<'a>(label: &str, a: El<'a>, b: El<'a>) -> El<'a> {
    row![
        container(txt(label.to_string(), 12.5, MUTED)).width(Length::FillPortion(3)),
        container(a).width(Length::FillPortion(4)),
        container(b).width(Length::FillPortion(4)),
        space().width(0)
    ]
    .spacing(14)
    .padding(pad(0.0, 4.0))
    .into()
}
