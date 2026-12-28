//! Per-model configuration, mirroring LM Studio's load + inference parameters (llama.cpp flags).
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub const KV_TYPES: [&str; 9] = ["f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl"];
/// Keys that need a model reload to take effect.
pub const LOAD_KEYS: [&str; 20] = [
    "ctx",
    "gpu",
    "threads",
    "threads_batch",
    "batch",
    "ubatch",
    "flash",
    "kv_k",
    "kv_v",
    "kv_offload",
    "mmap",
    "mlock",
    "rope_base",
    "rope_scale",
    "main_gpu",
    "split",
    "n_cpu_moe",
    "template",
    "think_budget",
    "seed",
];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ModelCfg {
    // ---- load ----
    pub ctx_size: u32,
    /// Nightperch Engine context length; 0 = let the engine choose.
    pub eng_ctx: u32,
    pub gpu_layers: i32, // -1 = offload everything
    pub threads: u32,    // 0 = auto
    pub threads_batch: u32,
    pub batch: u32,
    pub ubatch: u32,
    pub flash_attn: String, // auto | on | off
    pub kv_k: String,
    pub kv_v: String,
    pub kv_offload: bool,
    pub mmap: bool,
    pub mlock: bool,
    pub rope_base: f32, // 0 = model default
    pub rope_scale: f32,
    pub main_gpu: i32,
    pub split_mode: String, // layer | row | none
    pub n_cpu_moe: u32,
    pub seed: i64, // -1 = random
    pub template_file: String,
    pub think_budget: i32, // -1 = unlimited, 0 = off
    // ---- inference ----
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub presence: f32,
    pub frequency: f32,
    pub max_tokens: u32,
    pub stop: String, // comma separated
}

impl Default for ModelCfg {
    fn default() -> Self {
        ModelCfg {
            ctx_size: 8192,
            eng_ctx: 0,
            gpu_layers: -1,
            threads: 0,
            threads_batch: 0,
            batch: 2048,
            ubatch: 512,
            flash_attn: "auto".into(),
            kv_k: "f16".into(),
            kv_v: "f16".into(),
            kv_offload: true,
            mmap: true,
            mlock: false,
            rope_base: 0.0,
            rope_scale: 0.0,
            main_gpu: 0,
            split_mode: "layer".into(),
            n_cpu_moe: 0,
            seed: -1,
            template_file: String::new(),
            think_budget: -1,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repeat_penalty: 1.05,
            presence: 0.0,
            frequency: 0.0,
            max_tokens: 8192,
            stop: String::new(),
        }
    }
}

pub fn kv_bytes_per_elem(t: &str) -> f32 {
    match t {
        "f32" => 4.0,
        "f16" | "bf16" => 2.0,
        "q8_0" => 1.0625,
        "q5_1" => 0.75,
        "q5_0" => 0.6875,
        "q4_1" => 0.625,
        "q4_0" | "iq4_nl" => 0.5625,
        _ => 2.0,
    }
}
pub fn is_quant(t: &str) -> bool {
    !matches!(t, "f32" | "f16" | "bf16")
}

impl ModelCfg {
    pub fn get(&self, k: &str) -> String {
        match k {
            "ctx" => self.ctx_size.to_string(),
            "eng_ctx" => self.eng_ctx.to_string(),
            "gpu" => self.gpu_layers.to_string(),
            "threads" => self.threads.to_string(),
            "threads_batch" => self.threads_batch.to_string(),
            "batch" => self.batch.to_string(),
            "ubatch" => self.ubatch.to_string(),
            "flash" => self.flash_attn.clone(),
            "kv_k" => self.kv_k.clone(),
            "kv_v" => self.kv_v.clone(),
            "kv_offload" => self.kv_offload.to_string(),
            "mmap" => self.mmap.to_string(),
            "mlock" => self.mlock.to_string(),
            "rope_base" => fmt_f(self.rope_base),
            "rope_scale" => fmt_f(self.rope_scale),
            "main_gpu" => self.main_gpu.to_string(),
            "split" => self.split_mode.clone(),
            "n_cpu_moe" => self.n_cpu_moe.to_string(),
            "seed" => self.seed.to_string(),
            "template" => self.template_file.clone(),
            "think_budget" => self.think_budget.to_string(),
            "temp" => fmt_f(self.temperature),
            "top_k" => self.top_k.to_string(),
            "top_p" => fmt_f(self.top_p),
            "min_p" => fmt_f(self.min_p),
            "repeat" => fmt_f(self.repeat_penalty),
            "presence" => fmt_f(self.presence),
            "frequency" => fmt_f(self.frequency),
            "max_tokens" => self.max_tokens.to_string(),
            "stop" => self.stop.clone(),
            _ => String::new(),
        }
    }
    pub fn set(&mut self, k: &str, v: &str) {
        let v = v.trim();
        let f = || v.parse::<f32>().ok();
        let u = || v.parse::<u32>().ok();
        let i = || v.parse::<i32>().ok();
        match k {
            "ctx" => {
                if let Some(x) = u() {
                    self.ctx_size = x.clamp(256, 4_194_304)
                }
            }
            "eng_ctx" => {
                if v.is_empty() {
                    self.eng_ctx = 0
                } else if let Some(x) = u() {
                    self.eng_ctx = x.min(4_194_304)
                }
            }
            "gpu" => {
                if let Some(x) = i() {
                    self.gpu_layers = x
                }
            }
            "threads" => {
                if let Some(x) = u() {
                    self.threads = x
                }
            }
            "threads_batch" => {
                if let Some(x) = u() {
                    self.threads_batch = x
                }
            }
            "batch" => {
                if let Some(x) = u() {
                    self.batch = x.max(1)
                }
            }
            "ubatch" => {
                if let Some(x) = u() {
                    self.ubatch = x.max(1)
                }
            }
            "flash" => self.flash_attn = v.into(),
            "kv_k" => self.kv_k = v.into(),
            "kv_v" => self.kv_v = v.into(),
            "kv_offload" => self.kv_offload = v == "true",
            "mmap" => self.mmap = v == "true",
            "mlock" => self.mlock = v == "true",
            "rope_base" => {
                if let Some(x) = f() {
                    self.rope_base = x.max(0.0)
                }
            }
            "rope_scale" => {
                if let Some(x) = f() {
                    self.rope_scale = x.max(0.0)
                }
            }
            "main_gpu" => {
                if let Some(x) = i() {
                    self.main_gpu = x.max(0)
                }
            }
            "split" => self.split_mode = v.into(),
            "n_cpu_moe" => {
                if let Some(x) = u() {
                    self.n_cpu_moe = x
                }
            }
            "seed" => {
                if let Ok(x) = v.parse::<i64>() {
                    self.seed = x
                }
            }
            "template" => self.template_file = v.into(),
            "think_budget" => {
                if let Some(x) = i() {
                    self.think_budget = x
                }
            }
            "temp" => {
                if let Some(x) = f() {
                    self.temperature = x.clamp(0.0, 5.0)
                }
            }
            "top_k" => {
                if let Some(x) = u() {
                    self.top_k = x
                }
            }
            "top_p" => {
                if let Some(x) = f() {
                    self.top_p = x.clamp(0.0, 1.0)
                }
            }
            "min_p" => {
                if let Some(x) = f() {
                    self.min_p = x.clamp(0.0, 1.0)
                }
            }
            "repeat" => {
                if let Some(x) = f() {
                    self.repeat_penalty = x.clamp(0.0, 3.0)
                }
            }
            "presence" => {
                if let Some(x) = f() {
                    self.presence = x.clamp(-2.0, 2.0)
                }
            }
            "frequency" => {
                if let Some(x) = f() {
                    self.frequency = x.clamp(-2.0, 2.0)
                }
            }
            "max_tokens" => {
                if let Some(x) = u() {
                    self.max_tokens = x.max(16)
                }
            }
            "stop" => self.stop = v.into(),
            _ => {}
        }
    }

    /// llama-server command line for this configuration.
    pub fn server_args(&self, model: &str, port: u16) -> Vec<String> {
        let mut a: Vec<String> = vec![
            "-m".into(),
            model.into(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            port.to_string(),
            "-c".into(),
            self.ctx_size.to_string(),
            "-ngl".into(),
            if self.gpu_layers < 0 { "999".into() } else { self.gpu_layers.to_string() },
            "-np".into(),
            "1".into(),
            "--jinja".into(),
            "-b".into(),
            self.batch.to_string(),
            "-ub".into(),
            self.ubatch.min(self.batch).to_string(),
        ];
        let mut push = |k: &str, v: String| {
            a.push(k.into());
            a.push(v);
        };
        push("--cache-reuse", "256".to_string()); // reuse cached KV chunks even when the middle of a prompt changed
        if self.threads > 0 {
            push("-t", self.threads.to_string());
        }
        if self.threads_batch > 0 {
            push("-tb", self.threads_batch.to_string());
        }
        // a quantized V cache needs flash attention
        let flash = if is_quant(&self.kv_v) && self.flash_attn == "off" { "on" } else { self.flash_attn.as_str() };
        push("-fa", flash.to_string());
        push("-ctk", self.kv_k.clone());
        push("-ctv", self.kv_v.clone());
        if self.rope_base > 0.0 {
            push("--rope-freq-base", self.rope_base.to_string());
        }
        // more context than the model was trained for: stretch its position embedding (YaRN)
        let extend =
            crate::gguf::read(std::path::Path::new(model)).filter(|i| i.ctx_train > 0 && self.ctx_size > i.ctx_train);
        if let Some(i) = &extend {
            let trained = if i.orig_ctx > 0 { i.orig_ctx } else { i.ctx_train };
            push("--override-kv", format!("{}.context_length=int:{}", i.arch, self.ctx_size));
            push("--rope-scaling", "yarn".to_string());
            push("--rope-scale", format!("{}", self.ctx_size as f64 / trained as f64));
            push("--yarn-orig-ctx", trained.to_string());
        } else if self.rope_scale > 0.0 {
            push("--rope-freq-scale", self.rope_scale.to_string());
        }
        if self.main_gpu != 0 {
            push("-mg", self.main_gpu.to_string());
        }
        if self.split_mode != "layer" {
            push("-sm", self.split_mode.clone());
        }
        if self.n_cpu_moe > 0 {
            push("--n-cpu-moe", self.n_cpu_moe.to_string());
        }
        if self.seed >= 0 {
            push("-s", self.seed.to_string());
        }
        if !self.template_file.is_empty() {
            push("--chat-template-file", self.template_file.clone());
        }
        if self.think_budget != -1 {
            push("--reasoning-budget", self.think_budget.to_string());
        }
        if !self.kv_offload {
            a.push("--no-kv-offload".into());
        }
        if !self.mmap {
            a.push("--no-mmap".into());
        }
        if self.mlock {
            a.push("--mlock".into());
        }
        a
    }

    /// Sampling parameters merged into each chat request.
    pub fn sampling(&self) -> Value {
        let mut v = json!({"temperature": self.temperature, "top_k": self.top_k, "top_p": self.top_p, "min_p": self.min_p, "repeat_penalty": self.repeat_penalty,
            "presence_penalty": self.presence, "frequency_penalty": self.frequency, "max_tokens": self.max_tokens});
        if self.seed >= 0 {
            v["seed"] = json!(self.seed);
        }
        let stops: Vec<String> =
            self.stop.split(',').map(|s| s.trim().replace("\\n", "\n")).filter(|s| !s.is_empty()).collect();
        if !stops.is_empty() {
            v["stop"] = json!(stops);
        }
        v
    }
}

fn fmt_f(x: f32) -> String {
    let s = format!("{:.3}", x);
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}
