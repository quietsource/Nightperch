//! The model browser and its downloads.
use super::*;

impl App {
    pub(super) fn downloads_msg(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            // ---------------- hugging face
            Msg::HfQuery(q) => self.hf_query = q,
            Msg::HfSearch => {
                self.hf_loading = true;
                self.hf_err = None;
                return Task::perform(hf::search(self.hf_query.clone()), Msg::HfResults);
            }
            Msg::HfResults(r) => {
                self.hf_loading = false;
                match r {
                    Ok(v) => {
                        self.hf_results = v;
                        self.hf_err = None;
                    }
                    Err(e) => self.hf_err = Some(e),
                }
            }
            Msg::HfOpen(id) => {
                self.anims.snap("sheet", 0.0, 1.0);
                self.hf_opening = Some(id.clone());
                return Task::perform(hf::detail(id), Msg::HfDetail);
            }
            Msg::HfClose => {
                self.anims.set("sheet", 0.0);
                self.hf_sel = None;
                self.hf_opening = None;
            }
            Msg::HfDetail(r) => {
                self.hf_opening = None;
                match r {
                    Ok(d) => {
                        self.hf_quant = hf::recommend(&d.variants, self.ram, self.hw.best_vram_mb() * 1048576);
                        self.hf_sel = Some(d);
                    }
                    Err(e) => {
                        self.hf_err = Some(e);
                        self.anims.set("sheet", 0.0);
                    }
                }
            }
            Msg::HfQuant(q) => self.hf_quant = Some(q),
            Msg::HfDownload => {
                let (Some(d), Some(q)) = (&self.hf_sel, &self.hf_quant) else { return Task::none() };
                let Some(v) = d.variants.iter().find(|v| &v.quant == q).cloned() else { return Task::none() };
                let key = format!("{}|{}", d.id, q);
                if self.downloads.iter().any(|x| x.key == key && !x.finished && x.err.is_none()) {
                    return Task::none();
                }
                self.downloads.retain(|x| x.key != key);
                let cancel = Arc::new(AtomicBool::new(false));
                let k2 = key.clone();
                let (t, h) = Task::run(hf::download(d.id.clone(), v.files.clone(), cancel.clone()), move |e| {
                    Msg::Dl(k2.clone(), e)
                })
                .abortable();
                let (repo, quant) = (d.id.clone(), q.clone());
                self.downloads.push(Download {
                    key,
                    repo: repo.clone(),
                    quant: quant.clone(),
                    done: 0,
                    total: v.size,
                    cancel,
                    handle: Some(h),
                    finished: false,
                    err: None,
                    paused: false,
                    files: v.files.clone(),
                    eng: None,
                    speed: 0.0,
                    t_mark: Instant::now(),
                    d_mark: 0,
                });
                self.save_downloads();
                self.toast(format!("Downloading {repo} {quant}"), false);
                return t;
            }
            Msg::Projectors(found) => {
                let Ok(found) = found else { return Task::none() }; // offline: ask again next time
                self.store.kv_set("mmproj_backfill", "1");
                let mut tasks = vec![];
                let bytes: u64 = found.iter().map(|f| f.2).sum();
                for (repo, file, size) in found {
                    let key = format!("{repo}#vision");
                    if self.downloads.iter().any(|d| d.key == key) {
                        continue;
                    }
                    let files = vec![(file, size)];
                    let (t, h, cancel) = Self::run_hf(&key, &repo, files.clone());
                    self.downloads.push(Download {
                        key,
                        repo,
                        quant: "vision".into(),
                        done: 0,
                        total: size,
                        cancel,
                        handle: Some(h),
                        finished: false,
                        err: None,
                        paused: false,
                        files,
                        eng: None,
                        speed: 0.0,
                        t_mark: Instant::now(),
                        d_mark: 0,
                    });
                    tasks.push(t);
                }
                if !tasks.is_empty() {
                    self.save_downloads();
                    self.toast(
                        format!(
                            "Adding vision to {} of your models ({}), so they can see images and your screen.",
                            tasks.len(),
                            hf::human(bytes)
                        ),
                        false,
                    );
                }
                return Task::batch(tasks);
            }
            Msg::Dl(key, ev) => {
                let mut done_path: Option<PathBuf> = None;
                if let Some(d) = self.downloads.iter_mut().find(|d| d.key == key) {
                    match ev {
                        DlEvent::Progress { done, total } => {
                            let now = Instant::now();
                            let dt = now.duration_since(d.t_mark).as_secs_f32();
                            if dt >= 0.6 {
                                let inst = done.saturating_sub(d.d_mark) as f32 / dt;
                                d.speed = if d.speed <= 0.0 { inst } else { d.speed * 0.6 + inst * 0.4 };
                                d.t_mark = now;
                                d.d_mark = done;
                            }
                            d.done = done;
                            if total > 0 {
                                d.total = total;
                            }
                        }
                        DlEvent::Done(p) => {
                            d.finished = true;
                            d.done = d.total;
                            done_path = Some(p);
                        }
                        DlEvent::Error(e) => d.err = Some(e),
                    }
                }
                if self.downloads.iter().any(|d| d.key == key && (d.finished || d.err.is_some())) {
                    self.save_downloads();
                }
                if let Some(p) = done_path {
                    if self.downloads.iter().any(|d| d.key == key && d.eng.is_some()) {
                        return self.handoff_task(&key);
                    }
                    if p.to_string_lossy().to_lowercase().contains("mmproj") {
                        // a model already loaded without its eyes starts again with them next time
                        let here = self
                            .settings
                            .active_model
                            .as_deref()
                            .is_some_and(|m| std::path::Path::new(m).parent() == p.parent());
                        if here && !self.working() && matches!(self.server, Server::On { .. }) {
                            runtime::stop();
                            self.server = Server::Off;
                            self.loaded_ctx = 0;
                        }
                        self.want_scan = true;
                        self.toast("Vision added.", false);
                        return Task::none();
                    }
                    if self.settings.active_model.is_none() {
                        self.settings.active_model = Some(p.to_string_lossy().into());
                        self.save_settings();
                    }
                    self.want_scan = true;
                    self.toast("Download complete — ready to load.", false);
                }
            }
            Msg::DlCancel(key) => {
                if let Some(d) = self.downloads.iter_mut().find(|d| d.key == key) {
                    d.cancel.store(true, Ordering::Relaxed);
                    if let Some(h) = d.handle.take() {
                        h.abort();
                    }
                    d.err = Some("Cancelled".into());
                    d.paused = false;
                    d.speed = 0.0;
                    match &d.eng {
                        Some(e) => hf::engine_discard(&e.files),
                        None => hf::discard(&d.repo, &d.files),
                    }
                }
                self.save_downloads();
            }
            Msg::ToggleDlPanel => {
                self.dl_panel = !self.dl_panel;
                self.anims.snap("dlpop", 0.0, 1.0);
            }
            Msg::DlPause(key) => {
                if let Some(d) = self.downloads.iter_mut().find(|d| d.key == key && !d.finished && d.err.is_none()) {
                    d.cancel.store(true, Ordering::Relaxed);
                    if let Some(h) = d.handle.take() {
                        h.abort();
                    }
                    d.paused = true;
                    d.speed = 0.0;
                }
                self.save_downloads();
            }
            Msg::DlResume(key) => {
                if let Some(d) = self.downloads.iter_mut().find(|d| d.key == key && d.paused) {
                    let cancel = Arc::new(AtomicBool::new(false));
                    let k2 = key.clone();
                    let (t, h) = match &d.eng {
                        Some(e) => Task::run(hf::engine_download(e.files.clone(), cancel.clone()), move |e| {
                            Msg::Dl(k2.clone(), e)
                        })
                        .abortable(),
                        None => Task::run(hf::download(d.repo.clone(), d.files.clone(), cancel.clone()), move |e| {
                            Msg::Dl(k2.clone(), e)
                        })
                        .abortable(),
                    };
                    d.cancel = cancel;
                    d.handle = Some(h);
                    d.paused = false;
                    d.t_mark = Instant::now();
                    d.d_mark = d.done;
                    d.speed = 0.0;
                    self.save_downloads();
                    return t;
                }
            }
            Msg::ClearDlHistory => {
                self.downloads.retain(|d| d.err.is_none() && (!d.finished || d.eng.is_some()));
                self.save_downloads();
                let done: Vec<_> = self.eng_dls.iter().filter(|d| d.finished || d.failed.is_some()).cloned().collect();
                self.eng_dls.retain(|d| !d.finished && d.failed.is_none());
                self.eng_dismissed.extend(done.iter().map(|d| (d.id.clone(), d.model.clone())));
                if self.eng_dismissed.len() > 100 {
                    let n = self.eng_dismissed.len() - 100;
                    self.eng_dismissed.drain(..n);
                }
                self.store.kv_set("eng_dismissed", &serde_json::to_string(&self.eng_dismissed).unwrap_or_default());
                if let Some(h) = self.eng.clone() {
                    let failed: Vec<String> =
                        done.iter().filter(|d| d.failed.is_some()).map(|d| d.id.clone()).collect();
                    if !failed.is_empty() {
                        if !self.has_dl_history() {
                            self.dl_panel = false;
                        }
                        self.save_downloads();
                        return Task::perform(
                            async move {
                                for id in failed {
                                    crate::engine::acknowledge(&h, &id).await?;
                                }
                                Ok(())
                            },
                            Msg::EngNoop,
                        );
                    }
                }
                self.save_downloads();
                if !matches!(self.rt, RtState::Installing(_)) {
                    self.rt_seen = false;
                }
                if !self.has_dl_history() {
                    self.dl_panel = false;
                }
            }
            Msg::DeleteModel(p) => {
                if self.settings.active_model.as_deref() == Some(p.to_string_lossy().as_ref()) {
                    runtime::stop();
                    self.server = Server::Off;
                    self.settings.active_model = None;
                    self.save_settings();
                }
                let name = p.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
                let prefix = name.split("-00001-of-").next().unwrap_or(&name).to_string();
                if let Some(dir) = p.parent() {
                    if let Ok(rd) = std::fs::read_dir(dir) {
                        for e in rd.filter_map(|e| e.ok()) {
                            if e.file_name().to_string_lossy().starts_with(&prefix) {
                                let _ = std::fs::remove_file(e.path());
                            }
                        }
                    }
                    let _ = std::fs::remove_dir(dir);
                }
                self.want_scan = true;
            }
            // `update` sends only the messages above
            _ => {}
        }
        Task::none()
    }
}
