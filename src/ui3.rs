//! Model configuration panel — every load + inference parameter, LM Studio style.
use crate::app::*;
use crate::cfg::{self, ModelCfg, KV_TYPES};
use crate::gguf::{self, GgufInfo};
use crate::hf;
use crate::theme::{self, *};
use crate::ui::*;
use iced::widget::{column, container, row, slider, text_input, Column};
use iced::{Alignment, Color, Length};

impl App {
    fn raw(&self, c: &ModelCfg, k: &str) -> String {
        self.cfg_edit.get(k).cloned().unwrap_or_else(|| c.get(k))
    }

    fn crow<'a>(&self, label: &str, hint: &str, ctl: El<'a>) -> El<'a> {
        let mut l = column![txt(label.to_string(), 13.5, TEXT)].spacing(2);
        if !hint.is_empty() {
            l = l.push(txt(hint.to_string(), 11.5, FAINT));
        }
        row![l.width(Length::Fill), ctl].spacing(12).align_y(Alignment::Center).into()
    }
    fn cnum<'a>(&self, c: &ModelCfg, k: &'static str, w: f32) -> El<'a> {
        text_input("", &self.raw(c, k))
            .on_input(move |s| Msg::Cfg(k, s))
            .padding(pad(7.0, 10.0))
            .size(13)
            .font(sans())
            .style(theme::input_style)
            .width(Length::Fixed(w))
            .into()
    }
    fn csw<'a>(&self, c: &ModelCfg, k: &'static str) -> El<'a> {
        let on = c.get(k) == "true";
        self.switch(&format!("cfg-{k}"), on, Some(Msg::Cfg(k, (!on).to_string())))
    }
    fn cchips<'a>(&self, c: &ModelCfg, k: &'static str, opts: &[&'static str]) -> El<'a> {
        let cur = c.get(k);
        let mut rows: Column<'a, Msg> = column![].spacing(6).align_x(Alignment::End);
        for chunk in opts.chunks(5) {
            let mut r = row![].spacing(6);
            for o in chunk {
                r = r.push(self.tap(
                    &format!("cc{k}{o}"),
                    txt(*o, 12.5, if cur == *o { TEXT } else { MUTED }),
                    Some(Msg::Cfg(k, o.to_string())),
                    Look::chip(cur == *o).p(pad(4.0, 11.0)),
                ));
            }
            rows = rows.push(r);
        }
        rows.into()
    }
    fn cslider<'a>(&self, c: &ModelCfg, k: &'static str, lo: f32, hi: f32, step: f32) -> El<'a> {
        let v: f32 = c.get(k).parse().unwrap_or(lo);
        row![
            slider(lo..=hi, v.clamp(lo, hi), move |x| Msg::Cfg(k, format!("{x}")))
                .step(step)
                .style(theme::slider_style)
                .width(Length::Fill),
            self.cnum(c, k, 78.0)
        ]
        .spacing(12)
        .align_y(Alignment::Center)
        .into()
    }
    fn group<'a>(&self, title: &str, rows: Vec<El<'a>>) -> El<'a> {
        crate::ui2::card(title, rows.into_iter().map(crate::ui2::cell).collect())
    }

    /// What a context length means for this model.
    fn context_note<'a>(&self, want: u32, native: u32) -> El<'a> {
        if native == 0 {
            return gap(0.0, 0.0);
        }
        let trained = if native >= 1024 {
            format!("Trained for {}K.", native / 1024)
        } else {
            format!("Trained for {native} tokens.")
        };
        if want > native {
            txt(format!("{trained} Longer is handled automatically with YaRN — quality can drop the further past it you go."), 11.5, AMBER).into()
        } else {
            txt(format!("{trained} You can go higher; YaRN is applied automatically."), 11.5, FAINT).into()
        }
    }

    /// Longest reply, set the same way as context length.
    fn reply_budget<'a>(&self, c: &ModelCfg, context: u32) -> El<'a> {
        let top = context.clamp(8192, 262_144) as f32;
        column![
            self.crow(
                "Reply Budget",
                "The longest a reply can be, in tokens. This much of the context (up to half) is kept free for it.",
                self.cnum(c, "max_tokens", 96.0)
            ),
            slider(512.0..=top, (c.max_tokens as f32).clamp(512.0, top), |x| Msg::Cfg(
                "max_tokens",
                format!("{}", (x / 512.0).round() as u32 * 512)
            ))
            .step(512.0f32)
            .style(theme::slider_style)
        ]
        .spacing(8)
        .into()
    }

    pub fn cfg_panel(&self) -> El<'_> {
        let target = self.cfg_for.clone();
        let c = self.settings.cfg_for(target.as_deref());
        let model_path = target.clone().or_else(|| self.settings.active_model.clone());
        let info: Option<&GgufInfo> = model_path.as_ref().and_then(|p| self.gguf.get(p)).and_then(|o| o.as_ref());
        let on_perch = target
            .as_deref()
            .is_some_and(|t| !t.starts_with(crate::app::ENG_KEY) && self.engine_for(t) == "nightperch");
        let engine = match target.as_deref() {
            Some(t) if on_perch => Some((
                crate::hf::pretty(
                    &std::path::Path::new(t).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
                )
                .0,
                info.map(|i| i.ctx_train).unwrap_or(0),
            )),
            t => t.and_then(|t| t.strip_prefix(crate::app::ENG_KEY)).map(|id| {
                (self.eng_name(id), self.eng_models.iter().find(|m| m.id == id).map(|m| m.native).unwrap_or(0))
            }),
        };
        let layers = info.map(|i| i.layers).unwrap_or(80).max(1);
        let native_ctx = info.map(|i| i.ctx_train).unwrap_or(0);
        let max_ctx =
            info.map(|i| i.ctx_train).filter(|x| *x > 0).map(|x| x.saturating_mul(4).min(4_194_304)).unwrap_or(131072)
                as f32;

        let name = match &engine {
            Some((n, _)) => Some(n.clone()),
            None => target.as_ref().map(|p| {
                std::path::Path::new(p).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
            }),
        };
        let head = row![
            column![
                bold(name.clone().map(|n| short(&n, 38)).unwrap_or("Default parameters".into()), 17.0, TEXT),
                txt(
                    if name.is_some() {
                        "Overrides for this model only"
                    } else {
                        "Used by every model without its own overrides"
                    },
                    12.5,
                    MUTED
                )
            ]
            .spacing(2)
            .width(Length::Fill),
            self.btn("cfgreset", None, "Reset", Some(Msg::CfgReset), Look::tonal().p(pad(6.0, 14.0)), TEXT),
            gap(0.0, 0.0)
        ]
        .spacing(8)
        .align_y(Alignment::Center);

        let mut col: Column<'_, Msg> = column![head].spacing(14);
        if self.cfg_dirty {
            col = col.push(
                container(
                    row![
                        txt("Load settings changed — reload the model to apply.", 13.0, TEXT).width(Length::Fill),
                        self.btn(
                            "reload",
                            Some("bolt"),
                            "Reload",
                            Some(Msg::ReloadModel),
                            Look::primary().p(pad(6.0, 14.0)),
                            ON_PRIMARY
                        )
                    ]
                    .spacing(10)
                    .align_y(Alignment::Center),
                )
                .padding(pad(10.0, 14.0))
                .style(theme::tinted(alpha(AMBER, 0.08), alpha(AMBER, 0.35), 14.0)),
            );
        }
        // memory estimate
        if let Some(i) = info.filter(|_| !on_perch) {
            let size = self
                .installed
                .iter()
                .find(|(_, p, _)| Some(p.to_string_lossy().to_string()) == model_path)
                .map(|x| x.2)
                .unwrap_or(0);
            let (wg, kv, wc) = gguf::estimate(i, size, &c);
            let vram = self.hw.best_vram_mb() as f64 * 1048576.0;
            let on_gpu = wg + if c.kv_offload { kv } else { 0.0 };
            let over = vram > 0.0 && on_gpu > vram * 0.95;
            let line = format!(
                "{} layers · trained for {} context{}",
                i.layers,
                if i.ctx_train >= 1024 { format!("{}K", i.ctx_train / 1024) } else { format!("{} token", i.ctx_train) },
                if i.experts > 0 { format!(" · {} experts (MoE)", i.experts) } else { String::new() }
            );
            let est = format!(
                "Estimated: {} weights + {} KV cache on GPU{} · {} in system RAM",
                hf::human(wg as u64),
                hf::human(if c.kv_offload { kv as u64 } else { 0 }),
                if vram > 0.0 { format!(" of {}", hf::human(vram as u64)) } else { String::new() },
                hf::human((wc + if c.kv_offload { 0.0 } else { kv }) as u64)
            );
            col = col.push(
                container(column![txt(line, 12.5, MUTED), txt(est, 12.5, if over { RED } else { TEAL })].spacing(4))
                    .padding(pad(10.0, 14.0))
                    .width(Length::Fill)
                    .style(theme::card_plain(SURFACE, 12.0)),
            );
        }
        // Inference settings apply to both runtimes
        let infer = self.group(
            "Inference",
            vec![
                self.crow("Temperature", "", gap(0.0, 0.0)),
                self.cslider(&c, "temp", 0.0, 2.0, 0.05),
                self.crow("Top K Sampling", "0 = off", self.cnum(&c, "top_k", 96.0)),
                self.crow("Top P Sampling", "", gap(0.0, 0.0)),
                self.cslider(&c, "top_p", 0.0, 1.0, 0.01),
                self.crow("Min P Sampling", "", gap(0.0, 0.0)),
                self.cslider(&c, "min_p", 0.0, 1.0, 0.01),
                self.crow("Repeat Penalty", "", gap(0.0, 0.0)),
                self.cslider(&c, "repeat", 0.8, 2.0, 0.01),
                self.crow("Presence Penalty", "", gap(0.0, 0.0)),
                self.cslider(&c, "presence", -2.0, 2.0, 0.05),
                self.crow("Frequency Penalty", "", gap(0.0, 0.0)),
                self.cslider(&c, "frequency", -2.0, 2.0, 0.05),
                column![
                    txt("Stop Strings (comma separated, \\n for newline)", 13.5, TEXT),
                    text_input("e.g. User:, ###", &self.raw(&c, "stop"))
                        .on_input(|s| Msg::Cfg("stop", s))
                        .padding(pad(8.0, 12.0))
                        .size(13)
                        .font(sans())
                        .style(theme::input_style)
                ]
                .spacing(6)
                .into(),
            ],
        );
        if let Some((_, native)) = engine {
            let top = if native > 0 { native.saturating_mul(4).min(4_194_304) } else { 1_048_576 };
            // a length already set for this file under llama.cpp is what the engine uses
            let own = if on_perch && target.as_ref().is_some_and(|t| self.settings.model_cfgs.contains_key(t)) {
                c.ctx_size
            } else {
                0
            };
            let eng_ctx = if c.eng_ctx > 0 { c.eng_ctx } else { own };
            let shown = if eng_ctx == 0 { String::new() } else { eng_ctx.to_string() };
            let typed = self.cfg_edit.get("eng_ctx").cloned().unwrap_or(shown);
            let field: El<'_> = text_input("Auto", &typed)
                .on_input(|v| Msg::Cfg("eng_ctx", v))
                .padding(pad(7.0, 10.0))
                .size(13)
                .font(sans())
                .style(theme::input_style)
                .width(Length::Fixed(96.0))
                .into();
            let load = self.group(
                "Load",
                vec![
                    column![
                        self.crow(
                            "Context Length",
                            "Empty = Nightperch Engine picks what fits. Applies the next time the model loads.",
                            field
                        ),
                        slider(
                            4096.0..=top as f32,
                            if eng_ctx == 0 { native.max(4096) as f32 } else { eng_ctx as f32 }.min(top as f32),
                            |x| Msg::Cfg("eng_ctx", format!("{}", (x / 4096.0).round() as u32 * 4096))
                        )
                        .step(4096.0f32)
                        .style(theme::slider_style),
                        self.context_note(eng_ctx, native)
                    ]
                    .spacing(8)
                    .into(),
                    self.reply_budget(&c, if eng_ctx == 0 { native } else { eng_ctx }),
                ],
            );
            return col.push(load).push(infer).into();
        }
        let gpu_v: f32 = if c.gpu_layers < 0 { layers as f32 } else { (c.gpu_layers as f32).min(layers as f32) };
        let gpu_ctl: El<'_> = row![
            slider(0.0..=layers as f32, gpu_v, move |x| Msg::Cfg(
                "gpu",
                if x >= layers as f32 { "-1".into() } else { format!("{}", x as i32) }
            ))
            .step(1.0_f32)
            .style(theme::slider_style)
            .width(Length::Fill),
            container(bold(
                if c.gpu_layers < 0 || c.gpu_layers as u32 >= layers {
                    format!("Max ({layers})")
                } else {
                    c.gpu_layers.to_string()
                },
                12.5,
                TEXT
            ))
            .width(Length::Fixed(78.0))
        ]
        .spacing(12)
        .align_y(Alignment::Center)
        .into();
        let tmpl: El<'_> = if c.template_file.is_empty() {
            txt("Model default (Jinja)", 12.5, MUTED).into()
        } else {
            txt(
                short(
                    std::path::Path::new(&c.template_file)
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_default()
                        .as_str(),
                    22,
                ),
                12.5,
                TEXT,
            )
            .into()
        };
        let tmpl_ctl: El<'_> = row![
            tmpl,
            self.btn("tpl", None, "Choose…", Some(Msg::CfgTemplate), Look::tonal().p(pad(5.0, 12.0)), TEXT),
            self.btn(
                "tplx",
                None,
                "Clear",
                (!c.template_file.is_empty()).then(|| Msg::Cfg("template", String::new())),
                Look::tonal().p(pad(5.0, 12.0)),
                TEXT
            )
        ]
        .spacing(8)
        .align_y(Alignment::Center)
        .into();
        let vq_note = if cfg::is_quant(&c.kv_v) && c.flash_attn == "off" {
            "Quantized V cache needs Flash Attention — it will be switched on"
        } else {
            "Quantizing the V cache requires Flash Attention"
        };
        let load = self.group(
            "Load",
            vec![
                column![
                    self.crow(
                        "Context Length",
                        "Tokens the model can see. Nightperch fits memory into it exactly.",
                        self.cnum(&c, "ctx", 96.0)
                    ),
                    slider(512.0..=max_ctx.max(1024.0), (c.ctx_size as f32).clamp(512.0, max_ctx.max(1024.0)), |x| {
                        Msg::Cfg("ctx", format!("{}", (x / 256.0).round() as u32 * 256))
                    })
                    .step(256.0_f32)
                    .style(theme::slider_style),
                    self.context_note(c.ctx_size, native_ctx)
                ]
                .spacing(8)
                .into(),
                self.reply_budget(&c, c.ctx_size),
                column![self.crow("GPU Offload", "Layers run on the GPU. Max = everything.", gpu_ctl.map_none()),]
                    .into(),
                self.crow("CPU Thread Pool Size", "0 = automatic", self.cnum(&c, "threads", 96.0)),
                self.crow("Batch threads", "0 = same as thread pool", self.cnum(&c, "threads_batch", 96.0)),
                self.crow("Evaluation Batch Size", "Prompt tokens processed per step", self.cnum(&c, "batch", 96.0)),
                self.crow("Micro-batch Size", "Physical batch (ubatch)", self.cnum(&c, "ubatch", 96.0)),
                self.crow(
                    "Flash Attention",
                    "Faster, lighter attention. Auto lets llama.cpp decide.",
                    self.cchips(&c, "flash", &["auto", "on", "off"]),
                ),
                self.crow(
                    "K Cache Quantization Type",
                    "Smaller KV cache, slight quality cost",
                    self.cchips(&c, "kv_k", &KV_TYPES),
                ),
                self.crow("V Cache Quantization Type", vq_note, self.cchips(&c, "kv_v", &KV_TYPES)),
                self.crow("Offload KV Cache to GPU Memory", "", self.csw(&c, "kv_offload")),
                self.crow("Keep Model in Memory", "Lock weights in RAM (mlock)", self.csw(&c, "mlock")),
                self.crow("Try mmap()", "Memory-map the model file for fast loads", self.csw(&c, "mmap")),
                self.crow("RoPE Frequency Base", "0 = model default", self.cnum(&c, "rope_base", 96.0)),
                self.crow("RoPE Frequency Scale", "0 = model default", self.cnum(&c, "rope_scale", 96.0)),
                self.crow(
                    "GPU Split Mode",
                    "How layers spread across multiple GPUs",
                    self.cchips(&c, "split", &["layer", "row", "none"]),
                ),
                self.crow("Main GPU", "Index of the primary GPU", self.cnum(&c, "main_gpu", 96.0)),
                self.crow(
                    "Force MoE Experts onto CPU",
                    if info.map(|i| i.experts > 0).unwrap_or(false) {
                        "Number of layers whose experts stay in RAM"
                    } else {
                        "Only for Mixture-of-Experts models"
                    },
                    self.cnum(&c, "n_cpu_moe", 96.0),
                ),
                self.crow("Seed", "-1 = random each time", self.cnum(&c, "seed", 96.0)),
                self.crow(
                    "Thinking Budget",
                    "Tokens for reasoning. -1 unlimited · 0 off",
                    self.cnum(&c, "think_budget", 96.0),
                ),
                self.crow("Prompt Template", "Override the chat template", tmpl_ctl),
            ],
        );
        col.push(load).push(infer).into()
    }

    pub fn hardware_card(&self) -> El<'_> {
        let hw = &self.hw;
        let mut c: Column<'_, Msg> = column![].spacing(8);
        if hw.gpus.is_empty() {
            c = c.push(txt("Detecting graphics hardware…", 13.0, MUTED));
        }
        for g in &hw.gpus {
            c = c.push(
                row![
                    bold(short(&g.name, 34), 13.5, TEXT),
                    fill(),
                    txt(
                        if g.vram_mb > 0 {
                            format!("{} GB", (g.vram_mb as f64 / 1024.0).round())
                        } else {
                            "shared".into()
                        },
                        12.5,
                        MUTED
                    ),
                    txt(g.vendor.to_uppercase(), 11.5, FAINT)
                ]
                .spacing(10)
                .align_y(Alignment::Center),
            );
        }
        if let Some(v) = hw.cuda {
            c = c.push(txt(format!("NVIDIA driver {} · supports CUDA {v}", hw.driver), 12.0, FAINT));
        }
        if let RtState::Ready(i) = &self.rt {
            c = c.push(txt(format!("Runtime backend: {}", i.backend.to_uppercase()), 12.5, TEAL));
            if !i.devices.is_empty() {
                c = c.push(txt(short(&i.devices, 120), 11.5, FAINT));
            }
            let best = crate::runtime::plan("auto", hw).into_iter().next().unwrap_or("cpu".into());
            if best != i.backend && self.settings.backend == "auto" {
                c = c.push(self.btn(
                    "upg",
                    Some("bolt"),
                    &format!("Switch to {} acceleration", best.to_uppercase()),
                    Some(Msg::SetBackend("auto".into())),
                    Look::primary().p(pad(7.0, 14.0)),
                    ON_PRIMARY,
                ));
            }
        }
        c.into()
    }
}

trait MapNone<'a> {
    fn map_none(self) -> El<'a>;
}
impl<'a> MapNone<'a> for El<'a> {
    fn map_none(self) -> El<'a> {
        self
    }
}
#[allow(dead_code)]
fn _unused(_: Color) {}
