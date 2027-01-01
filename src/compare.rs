//! Two models side by side, from public sources and without downloading either: what they are
//! (Hugging Face), how they measure (Artificial Analysis and Design Arena, as OpenRouter publishes
//! them), how they do on real coding work (SWE-bench, Aider) and what their makers claim.
//! Only model names are sent anywhere; the Hugging Face token goes to Hugging Face alone.
use serde_json::Value;

const HF: &str = "https://huggingface.co/api/models";
const OPENROUTER: &str = "https://openrouter.ai/api/v1/models";
const SWE: &str = "https://raw.githubusercontent.com/swe-bench/swe-bench.github.io/master/data/leaderboards.json";
const AIDER: &str =
    "https://raw.githubusercontent.com/Aider-AI/aider/main/aider/website/_data/polyglot_leaderboard.yml";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    Independent,
    Coding,
    Claimed,
}

impl Section {
    pub const ALL: [Section; 3] = [Section::Coding, Section::Independent, Section::Claimed];
    pub fn title(self) -> &'static str {
        match self {
            Section::Coding => "Real-world coding",
            Section::Independent => "Independent benchmarks",
            Section::Claimed => "Reported by the makers (not verified)",
        }
    }
    pub fn source(self) -> &'static str {
        match self {
            Section::Coding => "SWE-bench, Aider polyglot, and Design Arena's human votes (via OpenRouter)",
            Section::Independent => "Artificial Analysis indices, via OpenRouter",
            Section::Claimed => "Scores published on the Hugging Face model card",
        }
    }
}

/// A score. Higher is better for every one shown.
#[derive(Clone, Debug)]
pub struct Metric {
    pub section: Section,
    pub name: String,
    pub value: f64,
    pub text: String,
}

#[derive(Clone, Debug, Default)]
pub struct Profile {
    pub id: String,
    pub params: u64,
    /// mixture of experts: only part of it works on each token
    pub moe: bool,
    pub context: u64,
    pub license: String,
    pub downloads: u64,
    pub likes: u64,
    /// size of a 4-bit build, and of the vision add-on that goes with it
    pub q4: u64,
    /// `q4` was worked out from the parameter count because no 4-bit file was found
    pub q4_guessed: bool,
    pub projector: u64,
    /// the GGUF architecture name, which says whether Nightperch Engine runs it
    pub arch: String,
    /// bytes of context memory per token, and for layers that only look back so far, the window they keep
    pub kv_full: u64,
    pub kv_windowed: u64,
    pub window: u64,
    pub metrics: Vec<Metric>,
}

impl Profile {
    pub fn name(&self) -> &str {
        self.id.rsplit('/').next().unwrap_or(&self.id)
    }
}

#[derive(Clone, Debug)]
pub struct Comparison {
    pub a: Profile,
    pub b: Profile,
    /// sources that could not be reached
    pub missing: Vec<&'static str>,
}

/// One line of the comparison: a measure, and what each model has for it.
pub struct Line<'a> {
    pub name: &'a str,
    pub a: Option<&'a Metric>,
    pub b: Option<&'a Metric>,
}

impl Comparison {
    /// The measures in a section, those both models have first.
    pub fn lines(&self, section: Section) -> Vec<Line<'_>> {
        let of = |p: &'_ Profile| p.metrics.iter().filter(|m| m.section == section).map(|m| m.name.clone()).collect();
        let mut names: Vec<String> = of(&self.a);
        let more: Vec<String> = of(&self.b);
        names.extend(more);
        let find = |p: &'_ Profile, n: &str| p.metrics.iter().position(|m| m.section == section && m.name == n);
        let mut seen = std::collections::HashSet::new();
        let mut out: Vec<Line<'_>> = vec![];
        for n in names {
            if !seen.insert(n.clone()) {
                continue;
            }
            let a = find(&self.a, &n).map(|i| &self.a.metrics[i]);
            let b = find(&self.b, &n).map(|i| &self.b.metrics[i]);
            if let Some(name) = a.or(b).map(|m| m.name.as_str()) {
                out.push(Line { name, a, b });
            }
        }
        out.sort_by_key(|l| !(l.a.is_some() && l.b.is_some()));
        out
    }

    /// Over the independently measured lines both have: how many each model leads.
    pub fn leads(&self) -> (usize, usize, usize) {
        let (mut a, mut b, mut shared) = (0, 0, 0);
        for s in [Section::Coding, Section::Independent] {
            for l in self.lines(s) {
                if let (Some(x), Some(y)) = (l.a, l.b) {
                    shared += 1;
                    a += (x.value > y.value) as usize;
                    b += (y.value > x.value) as usize;
                }
            }
        }
        (a, b, shared)
    }
}

/// A model's name with everything that varies between sites taken out.
fn key(name: &str) -> String {
    let last = name.trim().trim_end_matches('/').rsplit('/').next().unwrap_or("");
    let mut s: String = last.to_lowercase();
    for tail in [":free", ":batch", ":tee", "-gguf", "-instruct", "-preview", "-it"] {
        s = s.strip_suffix(tail).unwrap_or(&s).to_string();
    }
    s.chars().filter(|c| c.is_alphanumeric()).collect()
}

fn encode(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

async fn text(client: &reqwest::Client, url: &str) -> Result<String, String> {
    let mut req = client.get(url);
    if url.starts_with("https://huggingface.co/") {
        req = crate::hftoken::authorize(req);
    }
    let res = req.send().await.map_err(|_| "couldn't connect".to_string())?;
    if !res.status().is_success() {
        return Err(format!("answered {}", res.status().as_u16()));
    }
    res.text().await.map_err(|e| e.to_string())
}

async fn json(client: &reqwest::Client, url: &str) -> Result<Value, String> {
    serde_json::from_str(&text(client, url).await?).map_err(|e| e.to_string())
}

fn base_model(entry: &Value) -> Option<String> {
    entry["tags"].as_array()?.iter().filter_map(Value::as_str).find_map(|t| {
        let rest = t.strip_prefix("base_model:")?;
        (!rest.contains(':')).then(|| rest.to_string())
    })
}

/// The repository of the model itself, from what the user typed.
fn pick(query: &str, found: &[Value]) -> Option<String> {
    let want = key(query);
    let ids = || found.iter().filter_map(|m| m["id"].as_str().map(|id| (id, m)));
    // the original: named as asked, and not made from another model
    ids()
        .find(|(id, m)| key(id) == want && base_model(m).is_none() && !id.to_lowercase().ends_with("-gguf"))
        // else whatever the copies of it say they were made from
        .map(|(id, _)| id.to_string())
        .or_else(|| ids().filter_map(|(_, m)| base_model(m)).find(|b| key(b) == want))
        .or_else(|| ids().find(|(_, m)| base_model(m).is_none()).map(|(id, _)| id.to_string()))
        .or_else(|| found.first().and_then(|m| base_model(m).or_else(|| m["id"].as_str().map(str::to_string))))
}

async fn resolve(client: &reqwest::Client, query: &str) -> Result<String, String> {
    let q = query.trim();
    if q.split('/').count() == 2 && !q.contains(' ') && !q.to_lowercase().ends_with("-gguf") {
        return Ok(q.to_string());
    }
    let name = q.rsplit('/').next().unwrap_or(q).replace(' ', "-");
    let found = json(client, &format!("{HF}?search={}&sort=downloads&limit=40", encode(&name)))
        .await
        .map_err(|e| format!("Hugging Face {e}"))?;
    pick(&name, found.as_array().map(Vec::as_slice).unwrap_or_default())
        .ok_or_else(|| format!("No model called \"{q}\" on Hugging Face."))
}

/// The makers' own figures from the model card.
fn claimed(card: &Value) -> Vec<Metric> {
    let mut out: Vec<Metric> = vec![];
    for e in card["evalResults"].as_array().into_iter().flatten() {
        let d = &e["data"];
        let (Some(set), Some(value)) = (d["dataset"]["id"].as_str(), d["value"].as_f64()) else { continue };
        let name = set.rsplit('/').next().unwrap_or(set).replace('_', " ");
        if out.iter().all(|m| m.name != name) {
            out.push(Metric { section: Section::Claimed, name, value, text: format!("{value}") });
        }
    }
    out
}

/// A 4-bit build's size (and its vision add-on's) from a repository's file list.
fn four_bit(files: &[Value]) -> Option<(u64, u64)> {
    let gguf: Vec<(String, u64)> = files
        .iter()
        .filter_map(|f| Some((f["path"].as_str()?.to_lowercase(), f["size"].as_u64()?)))
        .filter(|(p, _)| p.ends_with(".gguf"))
        .collect();
    let projector = gguf.iter().filter(|(p, _)| p.contains("mmproj")).map(|(_, s)| *s).min().unwrap_or(0);
    // one build per file name, its parts added together; helpers that ride along aren't the model
    let mut builds: std::collections::HashMap<&str, u64> = Default::default();
    for (p, size) in &gguf {
        if ["mmproj", "draft", "imatrix", "dflash", "eagle", "assistant", "mtp"].iter().any(|x| p.contains(x)) {
            continue;
        }
        let stem = p.trim_end_matches(".gguf");
        let stem = stem.rfind("-of-").and_then(|at| stem[..at].rfind('-')).map_or(stem, |at| &stem[..at]);
        *builds.entry(stem).or_default() += size;
    }
    for q in ["q4_k_m", "q4_k_s", "q4_0", "iq4", "q4"] {
        // the largest of that kind: anything much smaller beside it is not the whole model
        if let Some(size) = builds.iter().filter(|(name, _)| name.contains(q)).map(|(_, s)| *s).max() {
            return Some((size, projector));
        }
    }
    None
}

async fn sizes(client: &reqwest::Client, name: &str) -> Option<(u64, u64, u64, String)> {
    let found = json(client, &format!("{HF}?search={}&filter=gguf&sort=downloads&limit=12", encode(name))).await.ok()?;
    let want = key(name);
    let repos: Vec<&str> = found
        .as_array()?
        .iter()
        .filter_map(|m| m["id"].as_str())
        .filter(|id| {
            let l = id.to_lowercase();
            key(id) == want && !l.contains("uncensored") && !l.contains("abliterat")
        })
        .take(3)
        .collect();
    for repo in repos {
        let Ok(tree) = json(client, &format!("{HF}/{repo}/tree/main?recursive=true")).await else { continue };
        if let Some((q4, projector)) = four_bit(tree.as_array().map(Vec::as_slice).unwrap_or_default()) {
            let head = json(client, &format!("{HF}/{repo}?expand[]=gguf")).await.unwrap_or_default();
            let context = head["gguf"]["context_length"].as_u64().unwrap_or(0);
            let arch = head["gguf"]["architecture"].as_str().unwrap_or("").to_string();
            return Some((q4, projector, context, arch));
        }
    }
    None
}

async fn profile(client: &reqwest::Client, query: &str) -> Result<Profile, String> {
    let id = resolve(client, query).await?;
    let fields = "expand[]=evalResults&expand[]=safetensors&expand[]=cardData&expand[]=config&expand[]=downloads&expand[]=likes";
    let card = json(client, &format!("{HF}/{id}?{fields}")).await.map_err(|e| format!("Hugging Face {e} for {id}."))?;
    let mut p = Profile {
        params: card["safetensors"]["total"].as_u64().unwrap_or(0),
        license: card["cardData"]["license"].as_str().unwrap_or("").to_string(),
        downloads: card["downloads"].as_u64().unwrap_or(0),
        likes: card["likes"].as_u64().unwrap_or(0),
        metrics: claimed(&card),
        id,
        ..Default::default()
    };
    let name = p.name().to_string();
    // the model's own config says how many experts it has, when it has any
    let full = text(client, &format!("https://huggingface.co/{}/raw/main/config.json", p.id)).await.unwrap_or_default();
    let config = format!("{} {}", card["config"], full).to_lowercase();
    p.moe = config.contains("moe") || config.contains("expert") || name.to_lowercase().split('-').any(is_active_count);
    context_cost(&mut p, &serde_json::from_str(&full).unwrap_or_default());
    if let Some((q4, projector, context, arch)) = sizes(client, &name).await {
        (p.q4, p.projector, p.context, p.arch) = (q4, projector, context, arch);
    } else if p.params > 0 {
        (p.q4, p.q4_guessed) = ((p.params as f64 * 0.58) as u64, true);
    }
    Ok(p)
}

/// What each token of context costs, from the shape in the model's config (16-bit keys and values).
fn context_cost(p: &mut Profile, config: &Value) {
    let c = if config["text_config"].is_object() { &config["text_config"] } else { config };
    let n = |k: &str| c[k].as_u64().unwrap_or(0);
    let heads = n("num_attention_heads");
    let head_dim = Some(n("head_dim")).filter(|d| *d > 0).unwrap_or_else(|| n("hidden_size") / heads.max(1));
    let kv_heads = Some(n("num_key_value_heads")).filter(|h| *h > 0).unwrap_or(heads);
    let layer = 2 * kv_heads * head_dim * 2;
    let layers = n("num_hidden_layers");
    let windowed = c["layer_types"]
        .as_array()
        .map_or(0, |t| t.iter().filter(|x| x.as_str() == Some("sliding_attention")).count() as u64)
        .min(layers);
    p.window = n("sliding_window");
    let windowed = if p.window > 0 { windowed } else { 0 };
    (p.kv_full, p.kv_windowed) = ((layers - windowed) * layer, windowed * layer);
}

/// "A3B", "A47B": the share of a mixture of experts that is active, as names write it.
fn is_active_count(part: &str) -> bool {
    part.strip_prefix('a').and_then(|s| s.strip_suffix('b')).is_some_and(|n| n.parse::<f32>().is_ok())
}

fn from_openrouter(p: &mut Profile, listed: &Value) {
    let want = key(&p.id);
    let entry = listed["data"].as_array().into_iter().flatten().find(|m| {
        m["hugging_face_id"].as_str().is_some_and(|h| h.eq_ignore_ascii_case(&p.id))
            || m["id"].as_str().is_some_and(|i| key(i) == want)
    });
    let Some(m) = entry else { return };
    if p.context == 0 {
        p.context = m["context_length"].as_u64().unwrap_or(0);
    }
    let aa = &m["benchmarks"]["artificial_analysis"];
    for (field, name) in [
        ("intelligence_index", "Intelligence index"),
        ("coding_index", "Coding index"),
        ("agentic_index", "Agent index"),
        ("coding_agent_index", "Coding agent index"),
    ] {
        if let Some(v) = aa[field].as_f64() {
            p.metrics.push(Metric {
                section: Section::Independent,
                name: name.into(),
                value: v,
                text: format!("{v}"),
            });
        }
    }
    for a in m["benchmarks"]["design_arena"].as_array().into_iter().flatten() {
        let Some(elo) = a["elo"].as_f64() else { continue };
        let what = match a["category"].as_str().unwrap_or("") {
            "codecategories" => "code, all categories",
            "website" => "building websites",
            "fullstack" => "full-stack apps",
            "gamedev" => "game development",
            "mobileapps" => "mobile apps",
            "dataviz" => "data charts",
            "uicomponent" => "UI components",
            _ => continue,
        };
        let agent = if a["arena"] == "agents" { " (as an agent)" } else { "" };
        let wins = a["win_rate"].as_f64().map(|w| format!(", wins {w}%")).unwrap_or_default();
        p.metrics.push(Metric {
            section: Section::Coding,
            name: format!("Design Arena: {what}{agent}"),
            value: elo,
            text: format!("{elo:.0} Elo{wins}"),
        });
    }
}

/// The best run on each SWE-bench board that used this model.
fn from_swe(p: &mut Profile, boards: &Value) {
    let want = key(&p.id);
    for board in boards["leaderboards"].as_array().into_iter().flatten() {
        let best = board["results"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|r| {
                r["tags"].as_array().into_iter().flatten().filter_map(Value::as_str).any(|t| {
                    t.strip_prefix("Model:").is_some_and(|m| key(m) == want)
                })
            })
            .filter_map(|r| Some((r["resolved"].as_f64()?, r["agent"].as_str().or(r["name"].as_str())?)))
            .max_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((value, agent)) = best {
            p.metrics.push(Metric {
                section: Section::Coding,
                name: format!("SWE-bench {}: real GitHub issues fixed", board["name"].as_str().unwrap_or("")),
                value,
                text: format!("{value:.1}% ({agent})"),
            });
        }
    }
}

/// Aider's list is flat YAML: a `- ` starts each run, and `model:` and `pass_rate_2:` are in it.
fn from_aider(p: &mut Profile, yaml: &str) {
    let want = key(&p.id);
    let mut best: Option<f64> = None;
    for run in yaml.split("\n- ") {
        let field = |k: &str| {
            run.lines().find_map(|l| l.trim().strip_prefix(k).map(|v| v.trim().trim_matches(['"', '\''])))
        };
        if field("model:").is_some_and(|m| key(m) == want) {
            if let Some(rate) = field("pass_rate_2:").and_then(|v| v.parse::<f64>().ok()) {
                best = Some(best.map_or(rate, |b| b.max(rate)));
            }
        }
    }
    if let Some(value) = best {
        p.metrics.push(Metric {
            section: Section::Coding,
            name: "Aider polyglot: coding exercises passed".into(),
            value,
            text: format!("{value:.1}%"),
        });
    }
}

pub async fn run(a: String, b: String) -> Result<Comparison, String> {
    let client = reqwest::Client::builder()
        .user_agent("Nightperch")
        .timeout(std::time::Duration::from_secs(40))
        .build()
        .map_err(|e| e.to_string())?;
    let (a, b, listed, swe, aider) = futures::join!(
        profile(&client, &a),
        profile(&client, &b),
        json(&client, OPENROUTER),
        json(&client, SWE),
        text(&client, AIDER),
    );
    let (mut a, mut b) = (a?, b?);
    let mut missing = vec![];
    for p in [&mut a, &mut b] {
        if let Ok(v) = &listed {
            from_openrouter(p, v);
        }
        if let Ok(v) = &swe {
            from_swe(p, v);
        }
        if let Ok(v) = &aider {
            from_aider(p, v);
        }
    }
    for (failed, name) in [(listed.is_err(), "OpenRouter"), (swe.is_err(), "SWE-bench"), (aider.is_err(), "Aider")] {
        if failed {
            missing.push(name);
        }
    }
    Ok(Comparison { a, b, missing })
}

/// How each engine would run a model on this PC with `ctx` tokens of context.
#[derive(Debug, PartialEq)]
pub struct OnPc {
    /// memory for the weights, the context and room to work in; 0 = size unknown
    pub need: u64,
    pub llama: (&'static str, String),
    pub engine: (&'static str, String),
}

pub fn gb(b: u64) -> String {
    format!("{:.1} GB", b as f64 / (1u64 << 30) as f64)
}

pub fn on_this_pc(p: &Profile, ctx: u64, vram: u64, ram: u64) -> OnPc {
    let unknown = || ("Unknown", "Its size isn't published.".to_string());
    if p.q4 == 0 {
        return OnPc { need: 0, llama: unknown(), engine: unknown() };
    }
    let kv = p.kv_full * ctx + p.kv_windowed * ctx.min(p.window);
    let need = p.q4 + p.projector + kv + (3 << 29);
    let fits = vram > 0 && need <= vram;
    // leave the system a share of its own memory
    let holds = need <= vram + ram.saturating_sub(8 << 30);
    let share = (vram as f64 / need as f64 * 100.0).min(100.0).round();
    let on_card = || ("All on the graphics card", format!("{} of {}. Full speed.", gb(need), gb(vram)));
    let too_big = || ("Too big", format!("Needs {}; the card and memory together can't hold it.", gb(need)));

    let llama = if fits {
        on_card()
    } else if holds {
        let pace = if share >= 85.0 { "Somewhat slower." } else { "Much slower." };
        ("Split between card and memory", format!("About {share}% on the card, the rest on the processor. {pace}"))
    } else {
        too_big()
    };

    let engine = if !p.arch.is_empty() && !crate::engine::supports_arch(&p.arch) {
        ("Not supported", format!("It doesn't run the {} design.", p.arch))
    } else if fits {
        on_card()
    } else if !p.moe {
        let short = format!("It is dense, and needs all of it on the card: {} short.", gb(need.saturating_sub(vram)));
        ("Won't load", short)
    } else if holds {
        ("Streams its experts", format!("About {share}% fits on the card; experts come from memory as needed."))
    } else {
        ("Streams from memory and disk", "Experts that don't fit in memory come from the drive. Slow.".into())
    };
    OnPc { need, llama, engine }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn names_match_across_sites_without_mixing_versions() {
        assert_eq!(key("https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct"), key("qwen3-coder-30b-a3b"));
        assert_ne!(key("meta/muse-glimmer-30b"), key("meta-models/Muse-Glimmer-1.5-30B"));
    }

    #[test]
    fn a_typed_name_leads_to_the_original_repository() {
        let found = [
            json!({"id": "someone/Big-30B-GGUF", "tags": ["base_model:maker/Big-30B", "base_model:quantized:maker/Big-30B"]}),
            json!({"id": "maker/Big-30B", "tags": []}),
        ];
        assert_eq!(pick("big 30b".replace(' ', "-").as_str(), &found).unwrap(), "maker/Big-30B");
        assert_eq!(pick("Big-30B", &found[..1]).unwrap(), "maker/Big-30B");
    }

    #[test]
    fn the_four_bit_build_is_summed_across_its_parts() {
        let files = [
            json!({"path": "m-Q4_K_M-00001-of-00002.gguf", "size": 10}),
            json!({"path": "m-Q4_K_M-00002-of-00002.gguf", "size": 5}),
            json!({"path": "m-Q8_0.gguf", "size": 99}),
            json!({"path": "mmproj-F16.gguf", "size": 3}),
            json!({"path": "m-dflash-Q4_K_M.gguf", "size": 2}),
            json!({"path": "other/m-v2-Q4_K_M.gguf", "size": 14}),
        ];
        assert_eq!(four_bit(&files), Some((15, 3)));
    }

    #[test]
    fn leads_are_counted_only_where_both_were_measured() {
        let m = |n: &str, v: f64| Metric { section: Section::Coding, name: n.into(), value: v, text: v.to_string() };
        let c = Comparison {
            a: Profile { metrics: vec![m("x", 2.0), m("only a", 9.0)], ..Default::default() },
            b: Profile { metrics: vec![m("x", 1.0)], ..Default::default() },
            missing: vec![],
        };
        assert_eq!(c.leads(), (1, 0, 1));
        assert_eq!(c.lines(Section::Coding).len(), 2);
    }

    #[test]
    fn each_engine_says_what_it_would_do() {
        let p = |gb: u64, moe| Profile { q4: gb << 30, moe, kv_full: 100_000, ..Default::default() };
        let at = |m: &Profile, ctx| on_this_pc(m, ctx, 16 << 30, 64 << 30);
        assert_eq!(at(&p(10, false), 8192).llama.0, "All on the graphics card");
        // a longer context pushes the same model off the card
        assert_eq!(at(&p(10, false), 131_072).llama.0, "Split between card and memory");
        assert_eq!(at(&p(10, false), 131_072).engine.0, "Won't load");
        assert_eq!(at(&p(48, true), 8192).engine.0, "Streams its experts");
        assert_eq!(at(&p(90, false), 8192).llama.0, "Too big");
    }

    #[test]
    fn windowed_layers_stop_costing_past_their_window() {
        let mut p = Profile::default();
        let shape = json!({"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 8,
            "sliding_window": 16, "layer_types": ["sliding_attention", "full_attention"]});
        context_cost(&mut p, &shape);
        assert_eq!((p.kv_full, p.kv_windowed, p.window), (32, 32, 16));
    }
}
