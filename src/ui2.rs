//! Models, Skills, Connect, Memory and Settings.
//! One language for all of them: a calm column, flat rows instead of boxes, and a
//! slide-over panel for anything you edit, so the page itself stays for browsing.
use crate::menu::{ctx, Editor, Field, Target};
use crate::app::*;
use crate::hf;
use crate::icons::icon;
use crate::mcp;
use crate::theme::{self, *};
use crate::ui::*;
use iced::widget::{column, container, mouse_area, row, scrollable, space, stack, text_editor, text_input, Column};
use iced::{Alignment, Background, Border, Color, Length, Padding};

const PAGE_W: f32 = 900.0;

/// The frame every page shares: title, one-line purpose, an action on the right, then the content.
fn page<'a>(title: &str, sub: &str, action: El<'a>, body: El<'a>) -> El<'a> {
    let head = row![column![bold(title.to_string(), 30.0, TEXT), txt(sub.to_string(), 13.5, MUTED)].spacing(6).width(Length::Fill), action].spacing(16).align_y(Alignment::Center);
    let col = container(column![head, body].spacing(26)).max_width(PAGE_W).width(Length::Fill).padding(Padding { top: 34.0, bottom: 60.0, left: 40.0, right: 40.0 });
    scrollable(container(col).center_x(Length::Fill)).style(theme::scroll_style).height(Length::Fill).into()
}
fn hair<'a>() -> El<'a> { let f = theme::cur_fade(); container(space()).width(Length::Fill).height(1).style(move |_| container::Style { background: Some(Background::Color(fa(f, alpha(Color::WHITE, 0.055)))), ..Default::default() }).into() }
/// Rows separated by hairlines: the only list style in the app.
fn list<'a>(rows: Vec<El<'a>>) -> El<'a> {
    let mut c: Column<'a, Msg> = column![].width(Length::Fill);
    for (i, r) in rows.into_iter().enumerate() { if i > 0 { c = c.push(hair()); } c = c.push(r); }
    c.into()
}
fn group_label<'a>(t: &str) -> El<'a> { container(txt(t.to_uppercase(), 10.5, FAINT)).padding(Padding { bottom: 6.0, left: 4.0, ..Padding::ZERO }).into() }
fn group<'a>(title: &str, body: El<'a>) -> El<'a> { column![group_label(title), body].width(Length::Fill).into() }
/// An empty state: a quiet sentence with room around it.
fn empty<'a>(ic: &'static str, line: &str) -> El<'a> {
    container(column![icon(ic, 26.0, FAINT), txt(line.to_string(), 13.5, MUTED)].spacing(12).align_x(Alignment::Center)).padding(pad(56.0, 20.0)).center_x(Length::Fill).into()
}
fn dot<'a>(c: Color) -> El<'a> { let f = theme::cur_fade(); container(space()).width(8).height(8).style(move |_| container::Style { background: Some(Background::Color(fa(f, c))), border: Border { radius: 4.0.into(), ..Default::default() }, ..Default::default() }).into() }
fn glyph<'a>(ic: &'static str, c: Color) -> El<'a> { container(icon(ic, 17.0, c)).width(38).height(38).center_x(38).center_y(38).style(theme::card_plain(alpha(c, 0.09), 12.0)).into() }
fn tag<'a>(t: &str, c: Color) -> El<'a> { container(txt(t.to_string(), 11.0, c)).padding(pad(2.0, 8.0)).style(theme::card_plain(alpha(c, 0.1), 999.0)).into() }
fn field<'a>(label: &str, input: El<'a>) -> El<'a> { column![txt(label.to_string(), 12.0, MUTED), input].spacing(6).into() }
fn tinput<'a>(ph: &str, v: &str, f: impl Fn(String) -> Msg + Send + Sync + 'static) -> El<'a> {
    let f = std::sync::Arc::new(f);
    let g = f.clone();
    menued(v, false, f, text_input(ph, v).on_input(move |s| g(s)).padding(pad(11.0, 14.0)).size(14).font(sans()).style(theme::input_style).into())
}
fn menued<'a>(v: &str, secret: bool, set: std::sync::Arc<dyn Fn(String) -> Msg + Send + Sync>, input: El<'a>) -> El<'a> {
    ctx(Target::Field(Field { value: v.to_string(), secret, set }), input)
}
fn fmt_ctx(n: u64) -> String { if n >= 1_000_000 { format!("{}M", n / 1_000_000) } else if n >= 1000 { format!("{}k", n / 1000) } else { n.to_string() } }

impl App {
    /// Underlined text tabs.
    fn tabs<'a>(&self, key: &str, items: Vec<(String, bool, Msg)>) -> El<'a> {
        let mut r = row![].spacing(4);
        for (i, (label, on, msg)) in items.into_iter().enumerate() {
            let f = theme::cur_fade();
            let line = container(space()).width(18).height(2).style(move |_| container::Style { background: Some(Background::Color(fa(f, if on { PRIMARY } else { Color::TRANSPARENT }))), border: Border { radius: 1.0.into(), ..Default::default() }, ..Default::default() });
            let body = column![bold(label, 13.5, if on { TEXT } else { MUTED }), line].spacing(6).align_x(Alignment::Center);
            r = r.push(self.tap(&format!("{key}{i}"), body, Some(msg), Look { radius: 10.0, pad: pad(7.0, 12.0), ..Look::icon_btn() }));
        }
        r.into()
    }
    /// A list row that opens something when clicked.
    fn line_btn<'a>(&self, key: &str, body: El<'a>, msg: Option<Msg>) -> El<'a> {
        self.tap(key, body, msg, Look { pad: pad(12.0, 10.0), radius: 14.0, ..Look::ghost() })
    }
    fn action<'a>(&self, key: &str, ic: Option<&'static str>, label: &str, msg: Option<Msg>) -> El<'a> { self.btn(key, ic, label, msg, Look::tonal().p(pad(7.0, 15.0)), TEXT) }
    fn main_action<'a>(&self, key: &str, ic: &'static str, label: &str, msg: Option<Msg>) -> El<'a> { self.btn(key, Some(ic), label, msg, Look::primary().p(pad(9.0, 18.0)), ON_PRIMARY) }
    fn search_bar<'a>(&self, ph: &str, v: &str, on: impl Fn(String) -> Msg + Send + Sync + 'static, submit: Msg) -> El<'a> {
        let on = std::sync::Arc::new(on);
        let field = Field { value: v.to_string(), secret: false, set: on.clone() };
        let input = text_input(ph, v).on_input(move |s| on(s)).on_submit(submit).padding(pad(2.0, 0.0)).size(14.5).font(sans()).width(Length::Fill)
            .style(|t: &iced::Theme, s| { let mut st = theme::input_style(t, s); st.background = Background::Color(Color::TRANSPARENT); st.border = Border { color: Color::TRANSPARENT, width: 0.0, radius: 0.0.into() }; st });
        ctx(Target::Field(field), container(row![icon("search", 16.0, FAINT), input].spacing(12).align_y(Alignment::Center)).padding(pad(12.0, 18.0)).width(Length::Fill).style(theme::card_plain(SURFACE2, 999.0)))
    }

    // ------------------------------------------------------------------ slide-over panel
    /// The panel open over the current page, if any.
    pub fn sheet_layer(&self) -> Option<El<'_>> {
        let (title, body, close): (String, El<'_>, Msg) = match self.screen {
            Screen::Models if !self.eng_tab && self.installed_tab && self.cfg_for.is_some() => ("Model settings".into(), self.cfg_panel(), Msg::CfgFor(None)),
            Screen::Models if !self.eng_tab && !self.installed_tab && (self.hf_sel.is_some() || self.hf_opening.is_some()) => ("Download".into(), self.detail_pane(), Msg::HfClose),
            Screen::Skills if self.sk_open => (if self.sk_editing.is_some() { "Edit skill".into() } else { "New skill".into() }, self.skill_form(), Msg::CloseSheet),
            Screen::Connect if self.conn_add == Some(false) => ("Add a tool server".into(), self.mcp_form(), Msg::CloseSheet),
            Screen::Connect if self.conn_add == Some(true) => ("Add an API provider".into(), self.endpoint_form(), Msg::CloseSheet),
            _ => return None,
        };
        let a = self.anims.get("sheet").clamp(0.0, 1.0);
        let head = row![bold(title, 16.0, TEXT), fill(), self.icon_btn("sheet-x", "x", Some(close.clone()), MUTED)].align_y(Alignment::Center);
        let content = scrollable(container(body).padding(Padding { right: 12.0, left: 2.0, bottom: 20.0, top: 0.0 })).style(theme::scroll_style).height(Length::Fill);
        let f = theme::cur_fade();
        let panel = container(column![head, content].spacing(16)).padding(Padding { top: 18.0, left: 22.0, right: 12.0, bottom: 8.0 }).width(Length::Fixed(480.0)).height(Length::Fill)
            .style(move |_| container::Style { background: Some(Background::Color(fa(f, hex(0x171B21)))), border: Border { color: fa(f, alpha(Color::WHITE, 0.07)), width: 1.0, radius: 22.0.into() }, shadow: iced::Shadow { color: Color { a: 0.5 * f * a, ..Color::BLACK }, offset: iced::Vector::new(-8.0, 0.0), blur_radius: 36.0 }, ..Default::default() });
        // a mouse area keeps clicks inside the panel from reaching the scrim
        let placed = container(mouse_area(panel).on_press(Msg::Noop)).align_right(Length::Fill).height(Length::Fill)
            .padding(Padding { top: 52.0, bottom: 10.0, right: 10.0 - (1.0 - a) * 60.0, left: 0.0 });
        let scrim = mouse_area(container(space()).width(Length::Fill).height(Length::Fill).style(move |_| container::Style { background: Some(Background::Color(alpha(Color::BLACK, 0.34 * a))), ..Default::default() })).on_press(close);
        Some(stack![scrim, placed].into())
    }

    // ------------------------------------------------------------------ models
    pub fn models(&self) -> El<'_> {
        let (e_on, d_on, i_on) = (self.eng_tab, !self.eng_tab && !self.installed_tab, !self.eng_tab && self.installed_tab);
        let n = self.installed.len() + self.eng_models.len();
        let mut items = vec![(format!("Library  {n}"), i_on, Msg::ModelsTab(true)), ("Discover".to_string(), d_on, Msg::ModelsTab(false))];
        if crate::engine::installation().is_some() { items.push(("For this PC".to_string(), e_on, Msg::EngTab(true))); }
        let mut body: Column<'_, Msg> = column![self.tabs("mt", items)].spacing(20);
        if !matches!(self.rt, RtState::Ready(_)) { body = body.push(self.runtime_line()); }
        if !self.downloads.is_empty() { body = body.push(group("Downloading", list(self.downloads.iter().map(|d| self.download_row(d)).collect()))); }
        body = body.push(if e_on { self.engine_view() } else if d_on { self.discover() } else { self.library() });
        let action: El<'_> = if i_on { self.folder_chip() } else { space().into() };
        page("Models", "Everything runs on your own hardware.", action, body.into())
    }

    fn library(&self) -> El<'_> {
        if self.installed.is_empty() && self.eng_models.is_empty() {
            return column![empty("cpu", "No models yet."), container(self.main_action("lib-find", "search", "Find a model", Some(Msg::ModelsTab(false)))).center_x(Length::Fill)].into();
        }
        let mut rows: Vec<El<'_>> = vec![];
        for (name, path, size) in &self.installed {
            let pstr = path.to_string_lossy().to_string();
            let active = self.is_selected(&pstr);
            let eng_id = self.eng_local.get(&crate::app::path_key(&pstr));
            let on_perch = self.engine_for(&pstr) == "nightperch";
            let loaded = active && matches!(self.server, Server::On { .. }) && (!on_perch || eng_id == self.eng_loaded.as_ref());
            let loading = active && (matches!(self.server, Server::Starting(_)) || (self.eng_loading.is_some() && eng_id == self.eng_loading.as_ref()));
            let which = self.engine_for(&pstr);
            let can_nightperch = self.eng.is_some() && self.eng_local.contains_key(&pstr.replace('\\', "/").to_lowercase());
            let (pretty, q) = hf::pretty(name);
            let owner = name.split(" · ").next().filter(|_| name.contains(" · ")).unwrap_or("");
            let mut meta: Vec<String> = vec![];
            if !q.is_empty() { meta.push(q); }
            meta.push(hf::human(*size));
            if !owner.is_empty() { meta.push(short(owner, 26)); }
            let mut head = row![bold(short(&pretty, 40), 14.5, TEXT)].spacing(10).align_y(Alignment::Center);
            if loaded { head = head.push(tag("running", TEAL)); } else if loading { head = head.push(tag("loading", AMBER)); }
            let seg = |key: String, label: &str, on: bool, pref: &str| -> El<'_> { self.tap(&key, txt(label.to_string(), 11.5, if on { TEXT } else { FAINT }), Some(Msg::SetEnginePref(pstr.clone(), pref.into())), Look::chip(on).p(pad(3.0, 10.0))) };
            let engine: El<'_> = if can_nightperch { row![seg(format!("eg-l{name}"), "llama.cpp", which == "llama", "llama"), seg(format!("eg-c{name}"), "Nightperch", which == "nightperch", "nightperch")].spacing(2).into() } else { txt("llama.cpp", 11.5, FAINT).into() };
            let act: El<'_> = if loaded { self.action(&format!("u{name}"), None, "Unload", Some(Msg::Unload)) } else if loading { self.spinner(18.0) } else { self.action(&format!("l{name}"), None, "Use", Some(Msg::SelectModel(path.clone()))) };
            rows.push(ctx(Target::Model(path.clone()), container(row![glyph("cpu", if loaded { TEAL } else if active { PRIMARY } else { MUTED }),
                column![head, txt(meta.join("  ·  "), 12.0, MUTED)].spacing(3).width(Length::Fill),
                engine, act,
                self.icon_btn(&format!("cf{name}"), "sliders", Some(Msg::CfgFor(Some(pstr.clone()))), MUTED),
                self.icon_btn(&format!("d{name}"), "trash", Some(Msg::DeleteModel(path.clone())), FAINT)].spacing(12).align_y(Alignment::Center)).padding(pad(14.0, 6.0))));
        }
        for m in &self.eng_models {
            let loaded = self.eng_loaded.as_deref() == Some(m.id.as_str()) && matches!(self.server, Server::On { .. });
            let loading = self.eng_loading.as_deref() == Some(m.id.as_str());
            let mut head = row![bold(short(&m.name, 40), 14.5, TEXT)].spacing(10).align_y(Alignment::Center);
            if loaded { head = head.push(tag("running", TEAL)); } else if loading { head = head.push(tag("loading", AMBER)); }
            let detail = match &m.problem { Some(p) => txt(short(p, 80), 12.0, RED), None => txt(format!("{}  ·  Nightperch Engine", hf::human(m.size)), 12.0, MUTED) };
            let act: El<'_> = if loaded { self.action(&format!("eun{}", m.id), None, "Unload", Some(Msg::Unload)) } else if loading { self.spinner(18.0) } else if m.problem.is_none() { self.action(&format!("el{}", m.id), None, "Use", Some(Msg::SelectEng(m.id.clone()))) } else { space().into() };
            rows.push(ctx(Target::EngModel(m.id.clone()), container(row![glyph("cpu", if loaded { TEAL } else { MUTED }),
                column![head, detail].spacing(3).width(Length::Fill), act,
                self.icon_btn(&format!("es{}", m.id), "sliders", Some(Msg::CfgFor(Some(eng_key(&m.id)))), MUTED),
                self.icon_btn(&format!("ed{}", m.id), "trash", Some(Msg::DeleteEngModel(m.id.clone())), FAINT)].spacing(12).align_y(Alignment::Center)).padding(pad(14.0, 6.0))));
        }
        list(rows)
    }

    fn folder_chip(&self) -> El<'_> {
        let dir = crate::data::models_dir();
        let custom = crate::data::models_dir_is_custom();
        let name = dir.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| dir.display().to_string());
        let mut r = row![self.tap("md-pick", row![icon("folder", 14.0, MUTED), txt(short(&name, 22), 12.5, TEXT)].spacing(8).align_y(Alignment::Center), Some(Msg::PickModelsDir), Look::chip(false).p(pad(7.0, 12.0))),
            self.icon_btn("md-scan", "refresh", Some(Msg::RescanModels), MUTED)].spacing(2).align_y(Alignment::Center);
        if custom { r = r.push(self.icon_btn("md-reset", "x", Some(Msg::ResetModelsDir), FAINT)); }
        r.into()
    }

    /// Runtime state as one line; the full story only when something needs doing.
    fn runtime_line(&self) -> El<'_> {
        let (col, line1, line2): (Color, String, String) = match &self.rt {
            RtState::Ready(i) => (TEAL, format!("llama.cpp {} ({})", i.tag, i.backend.to_uppercase()), "Ready. Models load on demand.".into()),
            RtState::Installing(s) => (AMBER, "Setting up the model runtime".into(), s.clone()),
            RtState::Failed(e) => (RED, "Runtime setup failed".into(), short(e, 140)),
            RtState::Missing => (AMBER, "Runtime not installed".into(), "Nightperch installs llama.cpp into its own data folder.".into()),
        };
        let mut left = column![bold(line1, 13.5, TEXT), txt(line2, 12.0, MUTED)].spacing(3).width(Length::Fill);
        if matches!(self.rt, RtState::Installing(_)) { left = left.push(gap(0.0, 4.0)).push(self.bar(self.anims.get("rt"), PRIMARY, 4.0)); }
        let mut r = row![dot(col), left].spacing(14).align_y(Alignment::Center);
        if matches!(self.rt, RtState::Missing | RtState::Failed(_)) { r = r.push(self.main_action("rt-inst", "download", "Install", Some(Msg::RtInstall))); }
        container(r).padding(pad(4.0, 8.0)).into()
    }

    fn download_row<'a>(&'a self, d: &'a Download) -> El<'a> {
        let frac = self.anims.get(&format!("dl:{}", d.key));
        let pct = if d.total > 0 { d.done as f32 / d.total as f32 * 100.0 } else { 0.0 };
        let status = if let Some(e) = &d.err { txt(short(e, 60), 12.0, RED) } else if d.finished { txt("Done", 12.0, TEAL) } else if d.paused { txt(format!("Paused · {} of {}", hf::human(d.done), hf::human(d.total)), 12.0, AMBER) } else { txt(format!("{} of {} · {:.0}%{}", hf::human(d.done), hf::human(d.total), pct, d.eta()), 12.0, MUTED) };
        let act: El<'a> = if !d.finished && d.err.is_none() {
            let toggle = if d.paused { self.icon_btn(&format!("dlcr{}", d.key), "play", Some(Msg::DlResume(d.key.clone())), MUTED) } else { self.icon_btn(&format!("dlcp{}", d.key), "pause", Some(Msg::DlPause(d.key.clone())), MUTED) };
            row![toggle, self.icon_btn(&format!("dlc{}", d.key), "x", Some(Msg::DlCancel(d.key.clone())), MUTED)].spacing(2).into()
        } else { space().into() };
        container(column![row![bold(format!("{} · {}", short(&d.repo, 40), d.quant), 13.5, TEXT), fill(), status, act].spacing(10).align_y(Alignment::Center), self.bar(if d.finished { 1.0 } else { frac }, if d.err.is_some() { RED } else { PRIMARY }, 3.0)].spacing(8))
            .padding(pad(10.0, 8.0)).into()
    }

    fn discover(&self) -> El<'_> {
        let search = self.search_bar("Search GGUF models on Hugging Face", &self.hf_query, Msg::HfQuery, Msg::HfSearch);
        let dots = self.dots();
        let mut rows: Vec<El<'_>> = vec![];
        for m in &self.hf_results {
            let (author, name) = m.id.split_once('/').unwrap_or(("", &m.id));
            let opening = self.hf_opening.as_deref() == Some(&m.id);
            let right: El<'_> = if opening { self.spinner(16.0) } else { icon("right", 13.0, FAINT) };
            let l = row![column![bold(short(&hf::pretty(name).0, 52), 14.0, TEXT), txt(author.to_string(), 12.0, MUTED)].spacing(2).width(Length::Fill),
                txt(format!("{} downloads", hf::short_num(m.downloads)), 12.0, FAINT), right].spacing(14).align_y(Alignment::Center);
            rows.push(ctx(Target::HfModel(m.id.clone()), self.line_btn(&format!("hf{}", m.id), l.into(), Some(Msg::HfOpen(m.id.clone())))));
        }
        let mut c: Column<'_, Msg> = column![search].spacing(14);
        if let Some(e) = &self.hf_err { c = c.push(txt(format!("Could not reach Hugging Face: {}", short(e, 80)), 12.5, RED)); }
        if self.hf_loading && rows.is_empty() { c = c.push(container(txt(format!("Searching{dots}"), 13.5, MUTED)).padding(pad(30.0, 0.0)).center_x(Length::Fill)); }
        c.push(list(rows)).into()
    }

    /// Quantization picker for the Hugging Face model that was clicked (shown in the slide-over).
    fn detail_pane(&self) -> El<'_> {
        let Some(d) = self.hf_sel.as_ref().filter(|_| self.hf_opening.is_none()) else {
            return container(column![self.spinner(36.0), txt(format!("Reading {}", short(self.hf_opening.as_deref().unwrap_or(""), 44)), 13.0, MUTED)].spacing(14).align_x(Alignment::Center)).padding(pad(60.0, 0.0)).center_x(Length::Fill).into();
        };
        let vram = self.hw.best_vram_mb() * 1048576;
        let rec = hf::recommend(&d.variants, self.ram, vram);
        let (author, name) = d.id.split_once('/').unwrap_or(("", &d.id));
        let mut meta = row![].spacing(6);
        if let Some(p) = d.params { meta = meta.push(tag(&format!("{:.1}B", p as f64 / 1e9), TEXT)); }
        if let Some(c) = d.context_length { meta = meta.push(tag(&format!("{} context", fmt_ctx(c as u64)), MUTED)); }
        if let Some(a) = &d.arch {
            meta = meta.push(tag(a, PRIMARY));
            if crate::engine::installation().is_some() && crate::engine::supports_arch(a) { meta = meta.push(tag("Nightperch Engine", TEAL)); }
        }
        let mut rows: Vec<El<'_>> = vec![];
        for v in &d.variants {
            let sel = self.hf_quant.as_deref() == Some(&v.quant);
            let (fc, ft) = match hf::fit(v, vram, self.ram) { hf::Fit::Gpu => (TEAL, "runs on GPU"), hf::Fit::Partial => (AMBER, "GPU + RAM"), hf::Fit::Cpu => (AMBER, "CPU"), hf::Fit::TooBig => (RED, "too large") };
            let mut head = row![bold(v.quant.clone(), 13.5, TEXT)].spacing(8).align_y(Alignment::Center);
            if rec.as_deref() == Some(&v.quant) { head = head.push(tag("best for this PC", PRIMARY)); }
            let l = row![column![head, txt(v.bits_hint().to_string(), 11.5, FAINT)].spacing(2).width(Length::Fill),
                column![bold(hf::human(v.size), 12.5, TEXT), row![dot(fc), txt(ft, 11.5, MUTED)].spacing(6).align_y(Alignment::Center)].spacing(3).align_x(Alignment::End)].align_y(Alignment::Center);
            rows.push(self.tap(&format!("q{}", v.quant), l, Some(Msg::HfQuant(v.quant.clone())), Look { pad: pad(9.0, 12.0), radius: 12.0, ..Look::chip(sel) }.w(Length::Fill)));
        }
        let size = d.variants.iter().find(|v| Some(&v.quant) == self.hf_quant.as_ref()).map(|v| v.size).unwrap_or(0);
        let busy = self.downloads.iter().any(|x| x.key == format!("{}|{}", d.id, self.hf_quant.clone().unwrap_or_default()) && !x.finished && x.err.is_none());
        let label = match &self.hf_quant { Some(q) if size > 0 => format!("Download {} · {}", q, hf::human(size)), _ => "Download".to_string() };
        let mut quants: Column<'_, Msg> = column![].spacing(2);
        for r in rows { quants = quants.push(r); }
        column![column![bold(name.to_string(), 20.0, TEXT), txt(format!("by {author}"), 12.5, MUTED)].spacing(3), meta,
            self.btn("dl", Some("download"), if busy { "Downloading" } else { &label }, (size > 0 && !busy).then_some(Msg::HfDownload), Look::primary().w(Length::Fill).p(pad(12.0, 20.0)), ON_PRIMARY),
            group("Quantization", quants.into())].spacing(16).into()
    }

    /// Nightperch Engine's catalog, sized for this machine.
    fn engine_view(&self) -> El<'_> {
        use crate::app::EngState;
        use crate::engine::Fit;
        let human = crate::hf::human;
        let hw = self.eng_hw.clone().unwrap_or_default();
        let (col, head, sub): (Color, String, String) = match &self.eng_state {
            EngState::Ready => (TEAL, "Nightperch Engine is running".into(), if hw.gpu.is_empty() { format!("CPU only · {} RAM", human(hw.ram)) } else { format!("{} · {} VRAM · {} RAM", hw.gpu, human(hw.vram), human(hw.ram)) }),
            EngState::Starting => (AMBER, "Starting Nightperch Engine".into(), "Checking your hardware".into()),
            EngState::Failed(e) => (RED, "Nightperch Engine could not start".into(), short(e, 90)),
            EngState::Off => (FAINT, "Nightperch Engine is off".into(), "Not started".into()),
        };
        let mut status = row![dot(col), column![bold(head, 13.5, TEXT), txt(sub, 12.0, MUTED)].spacing(3).width(Length::Fill)].spacing(14).align_y(Alignment::Center);
        if matches!(self.eng_state, EngState::Failed(_) | EngState::Off) { status = status.push(self.action("eng-retry", Some("refresh"), "Retry", Some(Msg::EngStart))); }
        let mut body: Column<'_, Msg> = column![container(status).padding(pad(2.0, 8.0))].spacing(24);
        if let Some(l) = &self.eng_loading { body = body.push(txt(format!("Loading {}{}", crate::hf::pretty(l).0, self.dots()), 12.5, AMBER)); }
        if self.eng_recs.is_empty() {
            if let Some(e) = &self.eng_cat_err { return body.push(txt(e.clone(), 12.5, RED)).into(); }
            let (stage, done, total) = crate::engine::progress();
            let (label, frac, detail) = match (stage, total) {
                (1, t) if t > 0 => ("Assessing models for this PC", done as f32 / t as f32 * 0.7, format!("{done} of {t} checked")),
                (2, t) => ("Sizing context windows", 0.7 + done as f32 / t.max(1) as f32 * 0.3, format!("{done} of {}", t.max(1))),
                _ => ("Assessing models for this PC", 0.03, "warming up".to_string()),
            };
            let pulse = (self.t0.elapsed().as_secs_f32() * 1.6).sin() * 0.008;
            let wait = column![self.spinner(44.0), bold(label, 14.0, TEXT), container(self.bar((frac + pulse).clamp(0.0, 1.0), PRIMARY, 4.0)).max_width(340), txt(format!("{detail}{}", self.dots()), 12.0, MUTED), txt("First run only; the results are kept.", 11.5, FAINT)].spacing(10).align_x(Alignment::Center);
            return body.push(container(wait).padding(pad(40.0, 0.0)).center_x(Length::Fill)).into();
        }
        let action = |r: &crate::engine::Rec| -> El<'_> {
            if let Some(d) = self.downloads.iter().find(|d| d.eng.as_ref().is_some_and(|e| e.rec.id == r.id) && d.err.as_deref() != Some("Cancelled")) {
                if let Some(e) = &d.err { return row![txt(short(e, 34), 11.5, RED), self.action(&format!("ea{}", r.id), None, "Dismiss", Some(Msg::DlCancel(d.key.clone())))].spacing(8).align_y(Alignment::Center).into(); }
                if d.finished { return tag("waiting for the engine", MUTED); }
                let frac = if d.total > 0 { d.done as f32 / d.total as f32 } else { 0.0 };
                let status = if d.paused { format!("Paused · {:.0}%", frac * 100.0) } else { format!("{:.0}%{}", frac * 100.0, d.eta()) };
                let play = if d.paused { self.icon_btn(&format!("er{}", r.id), "play", Some(Msg::DlResume(d.key.clone())), MUTED) } else { self.icon_btn(&format!("ep{}", r.id), "pause", Some(Msg::DlPause(d.key.clone())), MUTED) };
                return row![column![txt(status, 11.5, if d.paused { AMBER } else { MUTED }), container(self.bar(frac, PRIMARY, 3.0)).width(140)].spacing(5), play,
                    self.icon_btn(&format!("ex{}", r.id), "x", Some(Msg::DlCancel(d.key.clone())), MUTED)].spacing(6).align_y(Alignment::Center).into();
            }
            if let Some(d) = self.eng_dls.iter().find(|d| d.model == r.id && !d.finished) {
                if let Some(f) = &d.failed { return row![txt(short(f, 34), 11.5, RED), self.action(&format!("ea{}", r.id), None, "Dismiss", Some(Msg::EngDlAck(d.id.clone())))].spacing(8).align_y(Alignment::Center).into(); }
                let frac = if d.total > 0 { d.done as f32 / d.total as f32 } else { 0.0 };
                let pause: El<'_> = if d.tuning { space().into() } else { self.icon_btn(&format!("ep{}", r.id), "pause", Some(Msg::EngDlPause(d.id.clone())), MUTED) };
                return row![column![txt(if d.total > 0 { format!("{} · {:.0}%", d.stage, frac * 100.0) } else { d.stage.clone() }, 11.5, MUTED), container(self.bar(frac, PRIMARY, 3.0)).width(140)].spacing(5), pause,
                    self.icon_btn(&format!("ex{}", r.id), "x", Some(Msg::EngDlCancel(d.id.clone())), MUTED)].spacing(6).align_y(Alignment::Center).into();
            }
            if let Some(p) = self.eng_paused.iter().find(|p| p.model == r.id) {
                let pct = if p.total > 0 { p.done as f32 / p.total as f32 * 100.0 } else { 0.0 };
                return row![txt(format!("Paused · {pct:.0}%"), 11.5, AMBER), self.action(&format!("er{}", r.id), Some("play"), "Resume", Some(Msg::EngDlResume(r.id.clone()))), self.icon_btn(&format!("erx{}", r.id), "x", Some(Msg::EngDlDiscard(r.id.clone())), MUTED)].spacing(6).align_y(Alignment::Center).into();
            }
            if self.eng_loading.as_deref() == Some(r.id.as_str()) { return self.spinner(18.0); }
            if self.settings.active_remote.as_ref().is_some_and(|(e, m)| e == crate::engine::ENGINE_ID && *m == r.id) { return tag("in use", TEAL); }
            if self.eng_have.contains(&r.id) { return tag("in your library", MUTED); }
            if r.fit == Fit::No { return tag("too large", FAINT); }
            self.action(&format!("ed{}", r.id), Some("download"), &human(r.size), Some(Msg::EngDownload(r.id.clone())))
        };
        let facts = |r: &crate::engine::Rec| -> String {
            let mut v = vec![match r.fit { Fit::Resident => "fits in GPU", Fit::Streamed => "streams from RAM/SSD", Fit::No => "too large" }.to_string()];
            if r.rec_ctx > 0 { v.push(format!("{} context", fmt_ctx(r.rec_ctx as u64))); } else if r.ctx > 0 { v.push(format!("up to {}", fmt_ctx(r.ctx))); }
            if let Some(t) = r.tps { v.push(format!("~{t:.0} tok/s")); }
            for (on, l) in [(r.vision, "vision"), (r.tools, "tools"), (r.reasoning, "reasoning")] { if on { v.push(l.into()); } }
            v.join("  ·  ")
        };
        let entry = |r: &crate::engine::Rec, note: Option<&str>| -> El<'_> {
            let mut head = row![bold(format!("{} {}", r.name, r.variant), 14.0, TEXT)].spacing(10).align_y(Alignment::Center);
            if let Some(n) = note { head = head.push(tag(n, PRIMARY)); }
            let dot_c = match r.fit { Fit::Resident => TEAL, Fit::Streamed => AMBER, Fit::No => FAINT };
            container(row![dot(dot_c), column![head, txt(facts(r), 12.0, MUTED)].spacing(3).width(Length::Fill), action(r)].spacing(14).align_y(Alignment::Center)).padding(pad(13.0, 8.0)).into_catalog(r.id.clone())
        };
        let picks = crate::engine::starter_picks(&self.eng_recs, self.eng_hw.as_ref().map(|h| h.free_disk).unwrap_or(0));
        if !picks.is_empty() { body = body.push(group("Recommended", list(picks.iter().map(|(i, note)| entry(&self.eng_recs[*i], Some(&note[..]))).collect()))); }
        let mut order: Vec<&crate::engine::Rec> = self.eng_recs.iter().filter(|r| self.eng_all || r.fit != Fit::No).collect();
        order.sort_by(|a, b| b.intelligence.cmp(&a.intelligence).then(b.params.cmp(&a.params)));
        let mut all = column![group("All models", list(order.into_iter().map(|r| entry(r, None)).collect()))].spacing(10);
        let hidden = self.eng_recs.iter().filter(|r| r.fit == Fit::No).count();
        if hidden > 0 { all = all.push(self.tap("eng-all", txt(if self.eng_all { "Hide models that won't fit".to_string() } else { format!("Show {hidden} models too large for this PC") }, 12.5, MUTED), Some(Msg::EngAll(!self.eng_all)), Look::chip(false).p(pad(7.0, 12.0)))); }
        body.push(all).into()
    }

    // ------------------------------------------------------------------ skills
    pub fn skills_view(&self) -> El<'_> {
        let action = row![self.action("skimp", Some("download"), "Import", Some(Msg::SkImport)), self.main_action("sknew", "plus", "New skill", Some(Msg::SkNew))].spacing(8);
        let all = self.store.skills();
        let mut body: Column<'_, Msg> = column![].spacing(18);
        if all.is_empty() {
            body = body.push(empty("sparkles", "When something works, say “turn that into a skill” and Nightperch keeps it."));
        } else {
            let entry = |k: &crate::store::Skill| -> El<'_> {
                let scope = if k.scope == "global" { "everywhere".to_string() } else { self.workspaces.iter().find(|w| w.id == k.scope).map(|w| w.name.clone()).unwrap_or("project".into()) };
                let meta = format!("{}  ·  {}  ·  used {} times", if k.source == "ai" { "learned" } else { "written by you" }, scope, k.uses);
                let text = column![bold(k.name.clone(), 14.5, if k.enabled { TEXT } else { MUTED }), txt(short(&k.description, 120), 12.5, MUTED), txt(meta, 11.5, FAINT)].spacing(3);
                let line = row![self.line_btn(&format!("ske{}", k.id), row![glyph("sparkles", if k.enabled { PRIMARY } else { FAINT }), text].spacing(14).align_y(Alignment::Center).into(), Some(Msg::SkEdit(k.id.clone()))),
                    self.switch(&format!("sk{}", k.id), k.enabled, Some(Msg::SkToggle(k.id.clone(), !k.enabled))),
                    self.icon_btn(&format!("skd{}", k.id), "trash", Some(Msg::SkDelete(k.id.clone())), FAINT)].spacing(12).align_y(Alignment::Center).padding(pad(4.0, 0.0));
                ctx(Target::Skill(k.id.clone()), line)
            };
            body = body.push(list(all.iter().map(|k| entry(k)).collect()));
            body = body.push(txt("Skills load on their own when a request matches. Click one to read or change it.", 12.0, FAINT));
        }
        page("Skills", "Know-how Nightperch keeps and reuses.", action.into(), body.into())
    }

    fn skill_form(&self) -> El<'_> {
        let editor = ctx(Target::Editor(Editor::Skill), text_editor(&self.sk_ins).placeholder("Markdown: steps, exact commands, checks, pitfalls…").on_action(Msg::SkIns).height(Length::Fixed(300.0)).padding(12).size(13.5).font(sans())
            .style(|t: &iced::Theme, s: text_editor::Status| { let mut st = theme::editor_style(t, s); st.background = Background::Color(SURFACE2); st.border = Border { color: OUTLINE, width: 1.0, radius: 14.0.into() }; st }));
        let scope = row![self.tap("scg", txt("Everywhere", 12.5, if self.sk_global { TEXT } else { MUTED }), Some(Msg::SkScope).filter(|_| !self.sk_global), Look::chip(self.sk_global).p(pad(5.0, 12.0))),
            self.tap("scw", txt("This project only", 12.5, if !self.sk_global { TEXT } else { MUTED }), Some(Msg::SkScope).filter(|_| self.sk_global), Look::chip(!self.sk_global).p(pad(5.0, 12.0)))].spacing(6);
        column![field("Name", tinput("deploy-staging", &self.sk_name, Msg::SkName)), field("When should it be used?", tinput("One line the model matches requests against", &self.sk_desc, Msg::SkDesc)),
            field("Instructions", editor.into()), field("Where it applies", scope.into()),
            self.btn("sksave", Some("check"), if self.sk_editing.is_some() { "Save changes" } else { "Save skill" }, Some(Msg::SkSave), Look::primary().w(Length::Fill).p(pad(11.0, 18.0)), ON_PRIMARY)].spacing(14).into()
    }

    // ------------------------------------------------------------------ connect
    pub fn connect_view(&self) -> El<'_> {
        let tabs = self.tabs("ct", vec![("Tool servers".into(), !self.conn_tab, Msg::ConnTab(false)), ("API providers".into(), self.conn_tab, Msg::ConnTab(true))]);
        let (action, body) = if self.conn_tab { (self.main_action("ep-new", "plus", "Add provider", Some(Msg::ConnAdd(true))), self.endpoints_view()) } else { (self.main_action("mcp-new", "plus", "Add server", Some(Msg::ConnAdd(false))), self.mcp_view()) };
        page("Connect", "Give the model more tools, or borrow a model from elsewhere.", action, column![tabs, body].spacing(20).into())
    }

    fn mcp_view(&self) -> El<'_> {
        let mut rows: Vec<El<'_>> = vec![];
        for s in self.store.mcp_servers() {
            let on = mcp::connected(&s.id);
            let busy = self.mcp_busy.contains(&s.id);
            let (dc, state) = if on { (TEAL, { let n = mcp::tool_count(&s.name); format!("{n} tool{}", if n == 1 { "" } else { "s" }) }) } else if busy { (AMBER, "connecting".into()) } else { (FAINT, "off".into()) };
            let target = if s.transport == "http" { s.url.clone() } else { format!("{} {}", s.command, s.args) };
            let mut col: Column<'_, Msg> = column![row![bold(s.name.clone(), 14.5, TEXT), row![dot(dc), txt(state, 12.0, MUTED)].spacing(6).align_y(Alignment::Center)].spacing(12).align_y(Alignment::Center),
                txt(short(&target, 76), 11.5, FAINT).font(iced::Font::MONOSPACE)].spacing(4).width(Length::Fill);
            if let Some(e) = mcp::last_error(&s.id) { col = col.push(txt(short(&e, 120), 12.0, RED)); }
            if on { let names: Vec<String> = mcp::tools().into_iter().filter(|t| t.server == s.name).map(|t| t.name).take(8).collect(); col = col.push(txt(short(&names.join("  ·  "), 110), 11.5, MUTED)); }
            rows.push(ctx(Target::Mcp(s.id.clone()), container(row![glyph("plug", if on { TEAL } else { MUTED }), col,
                self.action(&format!("mt{}", s.id), None, if on { "Disconnect" } else { "Connect" }, (!busy).then(|| Msg::McpToggle(s.id.clone()))),
                self.icon_btn(&format!("md{}", s.id), "trash", Some(Msg::McpDelete(s.id.clone())), FAINT)].spacing(12).align_y(Alignment::Center)).padding(pad(14.0, 6.0))));
        }
        let mut c: Column<'_, Msg> = column![].spacing(26);
        c = c.push(if rows.is_empty() { empty("plug", "No tool servers yet. Start from one below, or add your own.") } else { list(rows) });
        let presets = MCP_PRESETS.iter().enumerate().map(|(i, p)| {
            self.line_btn(&format!("mp{i}"), row![glyph("plug", PRIMARY), column![bold(p.0, 13.5, TEXT), txt(format!("{} {}", p.1, short(p.2, 60)), 11.5, FAINT)].spacing(2).width(Length::Fill), icon("plus", 14.0, MUTED)].spacing(14).align_y(Alignment::Center).into(), Some(Msg::McpPreset(i)))
        }).collect();
        c = c.push(group("Quick add", list(presets)));
        c.push(txt("A server's tools ask for your approval before they run, unless a project is set to auto.", 12.0, FAINT)).into()
    }

    fn mcp_form(&self) -> El<'_> {
        let kind = row![self.tap("tr-s", txt("Local program", 12.5, if !self.mcp_http { TEXT } else { MUTED }), Some(Msg::McpTransport(false)), Look::chip(!self.mcp_http).p(pad(5.0, 12.0))), self.tap("tr-h", txt("Remote URL", 12.5, if self.mcp_http { TEXT } else { MUTED }), Some(Msg::McpTransport(true)), Look::chip(self.mcp_http).p(pad(5.0, 12.0)))].spacing(6);
        let mut c: Column<'_, Msg> = column![kind, field("Name", tinput("filesystem", &self.mcp_name, Msg::McpName))].spacing(14);
        if self.mcp_http { c = c.push(field("URL", tinput("https://example.com/mcp", &self.mcp_url, Msg::McpUrl))); }
        else { c = c.push(field("Command", tinput("npx", &self.mcp_cmd, Msg::McpCmd))).push(field("Arguments", tinput("-y @modelcontextprotocol/server-filesystem C:\\path", &self.mcp_args, Msg::McpArgs))).push(field("Environment (KEY=VALUE; KEY2=VALUE2)", tinput("optional", &self.mcp_env, Msg::McpEnv))); }
        c.push(self.btn("mcpadd", Some("plug"), "Add and connect", Some(Msg::McpAdd), Look::primary().w(Length::Fill).p(pad(11.0, 18.0)), ON_PRIMARY)).into()
    }

    fn endpoints_view(&self) -> El<'_> {
        let mut c: Column<'_, Msg> = column![].spacing(26);
        let mut rows: Vec<El<'_>> = vec![];
        for e in &self.settings.endpoints {
            let busy = self.ep_busy.contains(&e.id);
            let mut col: Column<'_, Msg> = column![row![glyph("globe", PRIMARY),
                column![bold(e.name.clone(), 14.5, TEXT), txt(format!("{}  ·  {}", if e.kind == "anthropic" { "Anthropic API" } else { "OpenAI-compatible" }, short(&e.base, 60)), 11.5, FAINT)].spacing(3).width(Length::Fill),
                self.action(&format!("er{}", e.id), Some("refresh"), if busy { "Fetching" } else { "Fetch models" }, (!busy).then(|| Msg::EpRefresh(e.id.clone()))),
                self.icon_btn(&format!("ed{}", e.id), "trash", Some(Msg::EpDelete(e.id.clone())), FAINT)].spacing(12).align_y(Alignment::Center)].spacing(10);
            if let Some(err) = self.ep_err.get(&e.id) { col = col.push(txt(short(err, 160), 12.0, RED)); }
            let mut wrap: Column<'_, Msg> = column![].spacing(4);
            for chunk in e.models.chunks(3) {
                let mut r = row![].spacing(4);
                for m in chunk {
                    let on = self.settings.active_remote.as_ref().is_some_and(|(id, mm)| *id == e.id && mm == m);
                    r = r.push(self.tap(&format!("em{}{m}", e.id), txt(short(m, 30), 12.0, if on { TEXT } else { MUTED }), Some(Msg::UseRemote(e.id.clone(), m.clone())), Look::chip(on).p(pad(4.0, 11.0))));
                }
                wrap = wrap.push(r);
            }
            if !e.models.is_empty() { col = col.push(container(wrap).padding(Padding { left: 50.0, ..Padding::ZERO })); }
            rows.push(ctx(Target::Endpoint(e.id.clone()), container(col).padding(pad(14.0, 6.0))));
        }
        c = c.push(if rows.is_empty() { empty("globe", "No providers yet. Local models never need one.") } else { list(rows) });
        let mut presets: Column<'_, Msg> = column![].spacing(4);
        for (n, chunk) in crate::app::EP_PRESETS.chunks(4).enumerate() {
            let mut r = row![].spacing(4);
            for (i, p) in chunk.iter().enumerate() {
                let ix = n * 4 + i;
                r = r.push(self.tap(&format!("ep{ix}"), row![icon("plus", 12.0, MUTED), txt(p.0, 13.0, TEXT)].spacing(8).align_y(Alignment::Center), Some(Msg::EpPreset(ix)), Look::tonal().p(pad(7.0, 13.0))));
            }
            presets = presets.push(r);
        }
        c = c.push(group("Quick add", presets.into()));
        c.push(txt("Keys stay in Nightperch's data folder and go only to that provider. Chats you send to a provider leave your PC.", 12.0, FAINT)).into()
    }

    fn endpoint_form(&self) -> El<'_> {
        let kind = |key: &str, label: &str, k: &str| self.tap(key, txt(label.to_string(), 12.5, if self.ep_kind == k { TEXT } else { MUTED }), Some(Msg::EpKind(k.into())), Look::chip(self.ep_kind == k).p(pad(5.0, 12.0)));
        let key_in: El<'_> = menued(&self.ep_key, true, std::sync::Arc::new(Msg::EpKey), text_input("sk-…  (empty for local servers)", &self.ep_key).on_input(Msg::EpKey).secure(true).padding(pad(11.0, 14.0)).size(14).font(sans()).style(theme::input_style).into());
        column![row![kind("ek-o", "OpenAI-compatible", "openai"), kind("ek-a", "Anthropic", "anthropic")].spacing(6),
            field("Name", tinput("My provider", &self.ep_name, Msg::EpName)),
            field("Base URL", tinput(if self.ep_kind == "anthropic" { "https://api.anthropic.com" } else { "https://api.openai.com/v1" }, &self.ep_base, Msg::EpBase)),
            field("API key", key_in),
            field("Model ids (optional, comma separated)", tinput("fetched automatically", &self.ep_models, Msg::EpModelsTxt)),
            field("Context window (tokens)", tinput("128000", &self.ep_ctx, Msg::EpCtx)),
            self.btn("epadd", Some("plug"), "Add and fetch models", Some(Msg::EpAdd), Look::primary().w(Length::Fill).p(pad(11.0, 18.0)), ON_PRIMARY)].spacing(14).into()
    }

    // ------------------------------------------------------------------ memory
    pub fn memory_view(&self) -> El<'_> {
        let facts = self.store.all_facts();
        let search = self.search_bar("Search everything you have talked about", &self.mem_query, Msg::MemQuery, Msg::MemSearch);
        let counts = format!("{} messages  ·  {} chat{}  ·  {} fact{}", self.store.message_count(), self.convs.len(), if self.convs.len() == 1 { "" } else { "s" }, facts.len(), if facts.len() == 1 { "" } else { "s" });
        let idx = { let st = crate::neural::status(); if st.is_empty() { "search index starting".to_string() } else { st } };
        let mut body: Column<'_, Msg> = column![column![search, row![txt(counts, 12.0, FAINT), fill(), txt(idx, 12.0, FAINT)].padding(pad(0.0, 8.0))].spacing(10)].spacing(28);
        if !self.mem_query.is_empty() {
            let rows: Vec<El<'_>> = self.mem_results.iter().map(|m| {
                let title = self.convs.iter().find(|c| c.id == m.conv_id).map(|c| c.title.clone()).unwrap_or("(deleted chat)".into());
                let who = if m.role == "user" { "You" } else if m.role == "assistant" { "Nightperch" } else { "Tool" };
                let l = column![row![bold(who, 12.0, if m.role == "user" { PRIMARY } else { TEAL }), txt(short(&title, 46), 12.0, MUTED), fill(), txt(ago(m.created), 11.5, FAINT)].spacing(8), txt(short(&crate::slash::visible(&m.content).replace('\n', " "), 220), 13.5, TEXT)].spacing(5);
                ctx(Target::Found(m.id), self.line_btn(&format!("mr{}", m.id), l.into(), Some(Msg::OpenConv(m.conv_id.clone()))))
            }).collect();
            body = body.push(if rows.is_empty() { txt("Press Enter to search by words and meaning.", 12.5, FAINT).into() } else { group("Found", list(rows)) });
        }
        let add = row![menued(&self.fact_input, false, std::sync::Arc::new(Msg::FactInput), text_input("Teach it something: “I deploy with Docker on Fridays”", &self.fact_input).on_input(Msg::FactInput).on_submit(Msg::AddFact).padding(pad(11.0, 14.0)).size(14).font(sans()).style(theme::input_style).width(Length::Fill).into()), self.icon_btn("factadd", "plus", Some(Msg::AddFact), PRIMARY)].spacing(8).align_y(Alignment::Center);
        let rows: Vec<El<'_>> = facts.iter().take(60).map(|f| {
            let scope = match f.scope.as_str() { "workspace" => self.workspaces.iter().find(|w| w.id == f.scope_id).map(|w| w.name.clone()).unwrap_or("project".into()), "conversation" => "one chat".into(), _ => "everywhere".into() };
            container(row![dot(AMBER), column![txt(f.text.clone(), 13.5, TEXT), txt(scope, 11.0, FAINT)].spacing(3).width(Length::Fill), self.icon_btn(&format!("fd{}", f.id), "trash", Some(Msg::DelFact(f.id)), FAINT)].spacing(14).align_y(Alignment::Center)).padding(pad(10.0, 8.0)).into_fact(f.id)
        }).collect();
        let facts_list: El<'_> = if rows.is_empty() { txt("Nothing yet. Nightperch also notes facts on its own as you chat.", 12.5, FAINT).into() } else { list(rows) };
        body = body.push(group("What Nightperch knows", column![add, facts_list].spacing(12).into()));
        body = body.push(txt("Conversations are never deleted to save space. Each turn gets facts, a rolling summary, the newest messages word for word and older snippets that match.", 12.0, FAINT));
        page("Memory", "What Nightperch remembers, and how to find it.", space().into(), body.into())
    }

    // ------------------------------------------------------------------ settings
    fn setting<'a>(&self, label: &str, hint: &str, control: El<'a>) -> El<'a> {
        let mut l = column![txt(label.to_string(), 14.0, TEXT)].spacing(3).width(Length::Fill);
        if !hint.is_empty() { l = l.push(txt(hint.to_string(), 12.0, FAINT)); }
        container(row![l, control].spacing(20).align_y(Alignment::Center)).padding(pad(14.0, 4.0)).into()
    }

    pub fn settings_view(&self) -> El<'_> {
        let s = &self.settings;
        let tabs = self.tabs("st", ["General", "Generation", "Hardware", "Voice"].iter().enumerate().map(|(i, l)| (l.to_string(), self.set_tab == i as u8, Msg::SetTab(i as u8))).collect());
        let body: El<'_> = match self.set_tab {
            1 => self.cfg_panel(),
            3 => self.voice_settings(),
            2 => {
                let mut backends = row![].spacing(4);
                for (v, l) in [("auto", "Auto"), ("cpu", "CPU"), ("vulkan", "Vulkan"), ("cuda", "CUDA")] { backends = backends.push(self.tap(&format!("be{v}"), txt(l, 12.5, if s.backend == v { TEXT } else { MUTED }), Some(Msg::SetBackend(v.into())), Look::chip(s.backend == v).p(pad(6.0, 13.0)))); }
                column![self.runtime_line(), list(vec![
                    self.setting("Backend", "Changing it reinstalls the runtime.", backends.into()),
                    self.setting("Keep 3 GB of RAM free", "Leaves room for other programs. Large models can run noticeably slower. Applies at the next load.", self.switch("rambuf", s.ram_buffer, Some(Msg::ToggleRamBuffer))),
                ]), group("Detected", self.hardware_card())].spacing(22).into()
            }
            _ => column![list(vec![
                    self.setting("Require complete code", "Placeholders such as “rest of the code here” are rejected and the model is asked again.", self.switch("fullcode", s.full_code, Some(Msg::ToggleFullCode))),
                    self.setting("Keep running in the tray", "Closing the window leaves Nightperch ready in the system tray. Quit from the tray icon.", self.switch("trayclose", s.tray_close, Some(Msg::ToggleTrayClose))),
                    self.setting("Shortcut to call it up", "Works from any app. Press it again to put the window away.", { let mut keys = row![].spacing(4); for (v, l) in crate::tray::HOTKEYS { keys = keys.push(self.tap(&format!("hk{v}"), txt(l, 12.0, if s.hotkey == v { TEXT } else { MUTED }), Some(Msg::SetHotkey(v.into())), Look::chip(s.hotkey == v).p(pad(5.0, 9.0)))); } keys.wrap().into() }),
                    self.setting("Check for updates", "Once, each time Nightperch starts, it asks GitHub for a newer Nightperch release and a newer llama.cpp build. Nothing is installed unless you press Update, and Nightperch downloads are checked against the release's SHA-256.", self.switch("updates", s.check_updates, Some(Msg::ToggleUpdates))),
                    self.setting("Resource monitor", "CPU, memory and GPU use while a reply is being written.", self.switch("monitor", s.monitor, Some(Msg::ToggleMonitor))),
                ]),
                group("Hugging Face", self.hub_settings()),
                group("Persona", column![txt("Instructions the model always sees. Tools, memory and skills are added for you.", 12.0, FAINT), tinput("", &s.system_prompt, Msg::SysPrompt)].spacing(10).into()),
                group("Where your data lives", column![txt(crate::data::home().display().to_string(), 12.0, TEXT).font(iced::Font::MONOSPACE), txt("Models, runtime, chats, skills and the browser profile.", 12.0, FAINT)].spacing(6).into())].spacing(26).into(),
        };
        page("Settings", "Defaults are sensible; change what you like.", space().into(), column![tabs, body].spacing(20).into())
    }
}


impl App {
    fn voice_settings(&self) -> El<'_> {
        let s = &self.settings;
        if !self.talk.installed {
            let action: El<'_> = match &self.talk.installing {
                Some((p, what)) => column![txt(format!("{:.0}% · {what}", p * 100.0), 12.5, MUTED), self.bar(*p, PRIMARY, 6.0)].spacing(6).width(Length::Fixed(260.0)).into(),
                None => self.btn("vinstall", Some("download"), "Install voice", Some(Msg::VoiceInstall), Look::primary(), ON_PRIMARY),
            };
            return column![list(vec![self.setting("Live voice", "Talk with your model out loud: it listens, answers in a natural voice, and you can interrupt. Everything runs on this PC.", action)]),
                txt(format!("Downloads {} once: speech recognition, turn taking and 28 voices.", crate::voice::SIZE), 12.0, FAINT)].spacing(12).into();
        }
        let mut speeds = row![].spacing(4);
        for (v, l) in [(0.85, "Slower"), (1.0, "Normal"), (1.15, "Faster"), (1.3, "Fastest")] {
            let on = (s.voice_speed - v).abs() < 0.01;
            speeds = speeds.push(self.tap(&format!("vs{l}"), txt(l, 12.0, if on { TEXT } else { MUTED }), Some(Msg::VoiceSpeed(v)), Look::chip(on).p(pad(5.0, 10.0))));
        }
        let mut voices: Vec<El<'_>> = vec![];
        for (id, name, about) in crate::voice::VOICES {
            let on = s.voice == id;
            let pick: El<'_> = if on { txt("In use", 12.0, PRIMARY).into() } else { self.btn(&format!("vp{id}"), None, "Use", Some(Msg::VoicePick(id)), Look::tonal().p(pad(5.0, 14.0)), TEXT) };
            let play = self.tap(&format!("vh{id}"), icon("play", 14.0, TEXT), Some(Msg::VoiceSample(id)), Look::tonal().p(pad(7.0, 7.0)));
            voices.push(self.setting(name, about, row![play, pick].spacing(10).align_y(Alignment::Center).into()));
        }
        let name = {
            let held = if s.assistant_name.is_empty() { "Not named" } else { s.assistant_name.as_str() };
            let input = text_input(held, &self.talk.name_typed).on_input(Msg::NameType).on_submit(Msg::NameSave).padding(pad(8.0, 12.0)).size(13.5).font(sans()).style(theme::input_style).width(Length::Fixed(180.0));
            row![input, self.btn("vname", None, "Save", Some(Msg::NameSave), Look::tonal().p(pad(7.0, 14.0)), TEXT)].spacing(8).align_y(Alignment::Center)
        };
        let wake = {
            let on = s.wake_word && !s.assistant_name.is_empty();
            self.btn("vwake", None, if on { "On" } else { "Off" }, (!s.assistant_name.is_empty()).then_some(Msg::ToggleWake), Look::chip(on).p(pad(6.0, 16.0)), if on { TEXT } else { MUTED })
        };
        column![list(vec![
                self.setting("Name", "What your assistant answers to.", name.into()),
                self.setting("Wake word", "Say “Hey” and the name to start talking, also from the tray. The microphone stays open while this is on; the sound never leaves this PC.", wake),
                self.setting("Talk", "Opens the live screen. Also the microphone beside the message box, or Ctrl+Alt+Space from anywhere.", self.btn("vtalk", Some("mic"), if self.talk.on { "End conversation" } else { "Start talking" }, Some(Msg::VoiceToggle), Look::primary(), ON_PRIMARY)),
                self.setting("Microphone", "Automatic skips virtual devices that carry no sound.", self.device_chip(crate::live::Pick::Mic)),
                self.setting("Speakers", "", self.device_chip(crate::live::Pick::Speaker)),
                self.setting("Speaking speed", "Press a voice's play button to hear it.", speeds.into()),
            ]), group("Voice", list(voices).into())].spacing(22).into()
    }
}

trait IntoCatalog<'a> { fn into_catalog(self, id: String) -> El<'a>; }
impl<'a, T: Into<El<'a>>> IntoCatalog<'a> for T { fn into_catalog(self, id: String) -> El<'a> { ctx(Target::CatalogModel(id), self) } }
trait IntoFact<'a> { fn into_fact(self, id: i64) -> El<'a>; }
impl<'a, T: Into<El<'a>>> IntoFact<'a> for T { fn into_fact(self, id: i64) -> El<'a> { ctx(Target::Fact(id), self) } }
