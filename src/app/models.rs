//! Which model is in use and the runtimes that serve it.
use super::*;

impl App {
    /// The name of the model in use, as shown to people.
    pub fn model_name(&self) -> String {
        match &self.server {
            Server::On { model, .. } if self.settings.active_remote.is_none() => crate::hf::pretty(model).0,
            Server::On { model, .. } => model.clone(),
            _ => String::new(),
        }
    }

    pub fn model_loading(&self) -> bool {
        self.eng_loading.is_some() || matches!(self.server, Server::Starting(_))
    }

    pub fn port(&self) -> Option<u16> {
        if let Server::On { port, .. } = self.server {
            if port != 0 {
                Some(port)
            } else {
                None
            }
        } else {
            None
        }
    }

    /// The remote endpoint + model currently selected as the engine, if any.
    pub fn remote(&self) -> Option<llm::Remote> {
        let (eid, model) = self.settings.active_remote.clone()?;
        let ep = if eid == crate::engine::ENGINE_ID {
            let h = self.eng.as_ref()?;
            let ctx = if self.eng_loaded.as_deref() == Some(model.as_str()) && self.loaded_ctx > 0 {
                self.loaded_ctx
            } else {
                self.eng_ctx(&model).unwrap_or(32_768)
            };
            crate::engine::chat_endpoint(h, ctx)
        } else {
            self.settings.endpoints.iter().find(|e| e.id == eid)?.clone()
        };
        let effort = if ep.id == crate::engine::ENGINE_ID {
            self.engine_effort(&model)
        } else {
            self.settings.reasoning.clone()
        };
        Some(llm::Remote { ep, model, effort })
    }

    /// (reasoning levels without "none", whether it can be switched off) for an engine model.
    pub(super) fn engine_levels(&self, id: &str) -> (Vec<String>, bool) {
        let all = self.eng_models.iter().find(|m| m.id == id).map(|m| m.efforts.clone()).unwrap_or_default();
        let off = all.iter().any(|e| e == "none");
        (all.into_iter().filter(|e| e != "none").collect(), off)
    }

    /// The saved reasoning setting in the selected engine model's own level names.
    pub(super) fn engine_effort(&self, id: &str) -> String {
        let (levels, off) = self.engine_levels(id);
        let pick = match self.settings.reasoning.as_str() {
            // thinking out loud takes too long to hold a conversation
            _ if self.talk.on && off => return "off".into(),
            "off" if off => return "off".into(),
            l if levels.iter().any(|x| x == l) => return l.into(),
            "xhigh" => levels.last(),
            "low" => levels.first(),
            "medium" => levels.get(levels.len() / 2),
            "high" => levels.last(),
            _ => None,
        };
        pick.cloned().unwrap_or_else(|| "auto".into())
    }

    /// The reasoning choices (setting key, label) the selected model really supports; empty hides the control.
    pub fn reasoning_choices(&self) -> Vec<(&'static str, &'static str)> {
        const ALL: [(&str, &str); 5] =
            [("auto", "Auto"), ("off", "Off"), ("low", "Low"), ("medium", "Medium"), ("high", "High")];
        const UP_TO_XHIGH: [(&str, &str); 5] =
            [("auto", "Auto"), ("low", "Low"), ("medium", "Medium"), ("high", "High"), ("xhigh", "Extra high")];
        match &self.settings.active_remote {
            Some((e, id)) if e == crate::engine::ENGINE_ID => {
                if self.local_file(id).is_some_and(|f| llm::has_xhigh(&f)) {
                    return UP_TO_XHIGH.to_vec();
                }
                let (levels, off) = self.engine_levels(id);
                if levels.is_empty() {
                    return vec![];
                }
                if levels.iter().any(|l| l == "xhigh") {
                    return UP_TO_XHIGH.to_vec();
                }
                let mut v = vec![("auto", "Auto")];
                if off {
                    v.push(("off", "Off"));
                }
                match levels.len() {
                    1 => v.push(("high", "On")),
                    2 => v.extend([("low", "Low"), ("high", "High")]),
                    _ => v.extend(&ALL[2..]),
                }
                v
            }
            Some(_) => ALL.to_vec(),
            None => {
                if self.settings.active_model.as_deref().is_some_and(llm::has_xhigh) {
                    UP_TO_XHIGH.to_vec()
                } else if self
                    .settings
                    .active_model
                    .as_deref()
                    .is_some_and(|m| llm::supports_reasoning(m, &self.settings.think_seen))
                {
                    ALL.to_vec()
                } else {
                    vec![]
                }
            }
        }
    }

    /// Which of `reasoning_choices` the saved setting lands on for this model.
    pub fn reasoning_selected(&self, choices: &[(&'static str, &'static str)]) -> &'static str {
        let want = self.settings.reasoning.as_str();
        if let Some((k, _)) = choices.iter().find(|(k, _)| *k == want) {
            return k;
        }
        if matches!(want, "low" | "medium" | "high" | "xhigh") && choices.iter().any(|(k, _)| *k == "high") {
            return "high";
        }
        "auto"
    }

    /// Whichever engine will answer: a remote API model, else the local server when loaded.
    pub fn engine(&self) -> Option<llm::Engine> {
        if let Some(r) = self.remote() {
            Some(llm::Engine::Remote(r))
        } else {
            self.port().map(llm::Engine::Local)
        }
    }

    /// Context window of the loaded model (what the server really allocated), else the configured size.
    pub fn ctx_window(&self) -> usize {
        if self.loaded_ctx > 0 {
            return self.loaded_ctx as usize;
        }
        // the llama.cpp length means nothing to an engine model
        match self.selected_eng() {
            Some(id) => self.eng_want(id).unwrap_or(32_768) as usize,
            None => self.active_cfg().ctx_size as usize,
        }
    }

    /// Real-time context occupancy: the last assembled prompt + everything added since + tokens streaming now.
    pub fn ctx_used(&self) -> usize {
        let base = match &self.report {
            Some(r) => r.used(),
            None => 900,
        };
        let since: usize = self.messages.iter().filter(|m| m.id > self.ctx_mark).map(|m| memory::tok(&m.content)).sum();
        let live = self.live.as_ref().map(|l| l.ntok as usize).unwrap_or(0);
        base + since + live
    }

    /// The GGUF file on this PC behind an engine model id, if that model is one of the user's own files.
    pub fn local_file(&self, id: &str) -> Option<String> {
        let files = || self.installed.iter().map(|(_, p, _)| p.to_string_lossy().to_string());
        files()
            .find(|p| self.eng_local.get(&path_key(p)).is_some_and(|x| x == id))
            .or_else(|| files().find(|p| in_hf_cache(p, id)))
    }

    /// Settings key of an engine model. A local file keeps the key it has under llama.cpp, so switching engines keeps its settings.
    pub fn eng_cfg_key(&self, id: &str) -> String {
        self.local_file(id).unwrap_or_else(|| eng_key(id))
    }

    /// Settings saved under a local model's engine id (from when it showed as a second model) move onto its file.
    pub(super) fn merge_model_cfgs(&mut self) {
        let saved = self.settings.model_cfgs.keys().filter_map(|k| k.strip_prefix(crate::app::ENG_KEY));
        let ids: Vec<String> = self.eng_local.values().cloned().chain(saved.map(str::to_string)).collect();
        let mut changed = false;
        for id in ids {
            let Some(path) = self.local_file(&id) else { continue };
            let Some(old) = self.settings.model_cfgs.remove(&eng_key(&id)) else { continue };
            changed = true;
            match self.settings.model_cfgs.get_mut(&path) {
                Some(c) => {
                    if old.eng_ctx > 0 {
                        c.eng_ctx = old.eng_ctx;
                    }
                }
                None => {
                    self.settings.model_cfgs.insert(path, old);
                }
            }
        }
        if changed {
            self.save_settings();
        }
    }

    /// Whether this local file is the selected model, on either engine.
    pub fn is_selected(&self, path: &str) -> bool {
        match self.selected_eng() {
            Some(id) => self.eng_local.get(&path_key(path)).is_some_and(|x| x == id),
            None => self.settings.active_remote.is_none() && self.settings.active_model.as_deref() == Some(path),
        }
    }

    pub fn eng_name(&self, id: &str) -> String {
        if let Some((name, _, _)) = self
            .installed
            .iter()
            .find(|(_, p, _)| self.eng_local.get(&path_key(&p.to_string_lossy())).is_some_and(|x| x == id))
        {
            return crate::hf::pretty(name).0;
        }
        self.eng_models
            .iter()
            .find(|m| m.id == id)
            .map(|m| m.name.clone())
            .or_else(|| {
                self.eng_recs
                    .iter()
                    .find(|r| r.id == id)
                    .map(|r| format!("{} {}", r.name, r.variant).trim().to_string())
            })
            .unwrap_or_else(|| crate::hf::pretty(id).0)
    }

    pub(super) fn eng_ctx(&self, id: &str) -> Option<u32> {
        // the user's own setting; without one the model loads at its full length
        let key = self.eng_cfg_key(id);
        let mine = self.settings.cfg_for(Some(&key)).eng_ctx;
        Some(mine).filter(|c| *c >= 2048)
    }

    /// The length an engine model is to be loaded with: the chosen one, else all it was trained for.
    pub(super) fn eng_want(&self, id: &str) -> Option<u32> {
        let native = self.eng_models.iter().find(|m| m.id == id).map(|m| m.native);
        self.eng_ctx(id).or(native.filter(|c| *c >= 2048))
    }

    /// The engine model the composer has selected, if the engine is the runtime in use.
    pub fn selected_eng(&self) -> Option<&str> {
        self.settings.active_remote.as_ref().filter(|(e, _)| e == crate::engine::ENGINE_ID).map(|(_, m)| m.as_str())
    }

    /// The settings key of whichever local model is selected.
    pub fn cfg_key(&self) -> Option<String> {
        self.selected_eng().map(|id| self.eng_cfg_key(id)).or_else(|| self.settings.active_model.clone())
    }

    /// Which engine runs a local GGUF: the saved choice, else the Nightperch Engine when it can serve the file, else llama.cpp.
    pub fn engine_for(&self, path: &str) -> &'static str {
        let key = path_key(path);
        let can = self.eng_installed && self.eng_local.contains_key(&key);
        match self.settings.engine_pref.get(path).map(|s| s.as_str()) {
            Some("llama") => "llama",
            Some("nightperch") if can => "nightperch",
            _ => {
                if can {
                    "nightperch"
                } else {
                    "llama"
                }
            }
        }
    }

    pub(super) fn engine_task() -> Task<Msg> {
        Task::perform(
            async {
                let h =
                    tokio::task::spawn_blocking(crate::engine::start_blocking).await.map_err(|e| e.to_string())??;
                let _ = crate::engine::ensure_root(&h).await;
                let hw = crate::engine::hardware(&h).await.unwrap_or_default();
                Ok((h, hw))
            },
            Msg::EngStarted,
        )
    }

    /// Start the engine unless it is already up or on its way.
    pub(super) fn start_engine(&mut self) -> Task<Msg> {
        if self.eng.is_some() || self.eng_state == EngState::Starting {
            return Task::none();
        }
        self.eng_state = EngState::Starting;
        self.eng_idle_since = Instant::now();
        Self::engine_task()
    }

    /// An engine with no model, no download and nobody looking is only holding memory.
    pub(super) fn stop_idle_engine(&mut self) {
        if self.eng.is_none() {
            return;
        }
        let busy = self.api_server.is_some()
            || self.eng_loaded.is_some()
            || self.eng_loading.is_some()
            || self.screen == Screen::Models
            || self.eng_tab
            || self.working()
            || self.eng_dls.iter().any(|d| !d.finished && d.failed.is_none())
            || self.downloads.iter().any(|d| d.eng.is_some() && d.err.is_none());
        if busy {
            self.eng_idle_since = Instant::now();
            return;
        }
        if self.eng_idle_since.elapsed() < Duration::from_secs(120) {
            return;
        }
        self.eng = None;
        self.eng_state = EngState::Off;
        self.eng_polling = false;
        self.eng_cataloging = false;
        self.eng_warm = 0;
        // stopping waits for the process, which the window must not
        std::thread::spawn(crate::engine::stop);
    }

    pub(super) fn engine_catalog_task(&mut self) -> Task<Msg> {
        if self.eng_cataloging {
            return Task::none();
        }
        let Some(h) = self.eng.clone() else { return Task::none() };
        self.eng_cataloging = true;
        Task::perform(async move { crate::engine::catalog(&h).await }, Msg::EngCatalog)
    }

    pub(crate) fn start_install(&mut self) -> Task<Msg> {
        self.rt = RtState::Installing("Preparing".into());
        self.rt_progress = 0.0;
        self.rt_seen = true;
        let (t, h) = Task::run(runtime::install(self.settings.backend.clone()), Msg::Rt).abortable();
        self.rt_handle = Some(h);
        t
    }

    pub(super) fn start_server(&mut self, model: PathBuf) -> Task<Msg> {
        let RtState::Ready(info) = &self.rt else {
            self.toast("The model runtime is still being set up.", true);
            return Task::none();
        };
        let name = model.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        self.server = Server::Starting(name);
        let exe = info.exe.clone();
        let path: String = model.to_string_lossy().into();
        let cfg = self.settings.cfg_for(Some(&path));
        self.cfg_dirty = false;
        Task::perform(runtime::start(exe, path, cfg), Msg::ServerStarted)
    }

    pub(crate) fn load_selected_model(&mut self) -> Task<Msg> {
        match self.settings.active_remote.clone() {
            Some((e, m)) if e == crate::engine::ENGINE_ID => self.update(Msg::SelectEng(m)),
            _ => match self.settings.active_model.clone().map(PathBuf::from).filter(|p| p.is_file()) {
                Some(p) => self.update(Msg::SelectModel(p)),
                None => {
                    self.toast("Choose a model in Nightperch first.", true);
                    Task::none()
                }
            },
        }
    }

    pub fn active_cfg(&self) -> ModelCfg {
        self.settings.cfg_for(self.cfg_key().as_deref())
    }

    pub fn ensure_gguf(&mut self, path: &str) {
        if !path.starts_with(ENG_KEY) && !self.gguf.contains_key(path) {
            self.gguf.insert(path.to_string(), None);
            self.gguf_want.push(path.to_string());
        }
    }
}

/// Whether `path` is the Hugging Face cache's copy of the engine model `hf:owner/repo/file`.
fn in_hf_cache(path: &str, id: &str) -> bool {
    let mut parts = id.strip_prefix("hf:").unwrap_or("").splitn(3, '/');
    let (Some(owner), Some(repo), Some(file)) = (parts.next(), parts.next(), parts.next()) else { return false };
    let path = path.replace('\\', "/");
    path.contains(&format!("/models--{owner}--{repo}/snapshots/")) && path.ends_with(&format!("/{file}"))
}

#[cfg(test)]
mod cache_tests {
    #[test]
    fn a_cached_file_is_the_same_model_as_its_repository_id() {
        let path = r"C:\cache\hub\models--org--Big-GGUF\snapshots\abc\Q4\big.gguf";
        assert!(super::in_hf_cache(path, "hf:org/Big-GGUF/Q4/big.gguf"));
        assert!(!super::in_hf_cache(path, "hf:org/Big-GGUF/Q8/big.gguf"));
        assert!(!super::in_hf_cache(path, "local:big:123"));
    }
}
