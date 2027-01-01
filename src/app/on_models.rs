//! Runtimes, the engine and the selected model.
use super::*;

impl App {
    pub(super) fn models_msg(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            // a newer llama.cpp is fetched quietly; the one in use carries on until the new one is ready
            Msg::LlamaFound(found) => {
                if found.is_some() && !matches!(self.rt, RtState::Installing(_)) {
                    return Task::run(runtime::install(self.settings.backend.clone()), Msg::RtQuiet);
                }
            }
            Msg::RtQuiet(ev) => {
                if let RtEvent::Done(i) = ev {
                    self.rt = RtState::Ready(i);
                }
            }
            // ---------------- runtime
            Msg::RtInstall => return self.start_install(),
            Msg::Rt(ev) => match ev {
                RtEvent::Stage(s) => self.rt = RtState::Installing(s),
                RtEvent::Progress(p) => self.rt_progress = p,
                RtEvent::Done(i) => {
                    self.rt = RtState::Ready(i);
                    self.rt_progress = 1.0;
                    self.toast("Model runtime installed.", false);
                }
                // a failed update leaves the build that was there in use
                RtEvent::Error(e) => match runtime::installed() {
                    Some(i) => {
                        self.rt = RtState::Ready(i);
                        self.toast(format!("llama.cpp was not reinstalled: {e}"), true);
                    }
                    None => self.rt = RtState::Failed(e),
                },
            },
            Msg::ServerStarted(r) => match r {
                Ok(port) => {
                    let name = self
                        .settings
                        .active_model
                        .as_ref()
                        .map(|p| {
                            PathBuf::from(p).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default()
                        })
                        .unwrap_or_default();
                    self.server = Server::On { port, model: name };
                    self.loaded_ctx = self.active_cfg().ctx_size;
                    let probe = Task::perform(llm::n_ctx(port), |n| Msg::CtxKnown(n.unwrap_or(0)));
                    if std::mem::take(&mut self.resume_after_start) {
                        return Task::batch([probe, self.generate()]);
                    }
                    return probe;
                }
                Err(e) => {
                    self.server = Server::Failed;
                    self.resume_after_start = false;
                    self.toast(e.lines().next().unwrap_or("server failed").to_string(), true);
                }
            },
            Msg::SelectModel(p) => {
                self.talk.picker = None;
                let key = p.to_string_lossy().to_string();
                if self.engine_for(&key) == "nightperch" {
                    if let Some(id) = self.eng_local.get(&key.replace('\\', "/").to_lowercase()).cloned() {
                        return self.update(Msg::SelectEng(id));
                    }
                }
                self.pop = None;
                if self.settings.active_remote.is_none()
                    && self.settings.active_model.as_deref() == Some(key.as_str())
                    && matches!(self.server, Server::On { .. })
                {
                    return Task::none();
                }
                runtime::stop();
                self.server = Server::Off;
                self.loaded_ctx = 0;
                self.ensure_gguf(&key);
                self.settings.active_remote = None;
                self.settings.active_model = Some(key);
                self.save_settings();
            }
            Msg::SelectEng(id) => {
                self.talk.picker = None;
                self.pop = None;
                runtime::stop();
                self.loaded_ctx = 0;
                self.server = if self.eng_loaded.as_deref() == Some(id.as_str()) {
                    Server::On { port: 0, model: self.eng_name(&id) }
                } else {
                    Server::Off
                };
                self.settings.active_remote = Some((crate::engine::ENGINE_ID.into(), id));
                self.settings.active_model = None;
                self.save_settings();
            }
            Msg::DeleteEngModel(id) => {
                let Some(h) = self.eng.clone() else {
                    self.toast("The engine is still starting.", true);
                    return Task::none();
                };
                if self.settings.active_remote.as_ref().map(|(_, m)| *m == id).unwrap_or(false) {
                    self.settings.active_remote = None;
                    self.server = Server::Off;
                    self.eng_loaded = None;
                    self.save_settings();
                }
                self.eng_warm = 6;
                return Task::perform(async move { crate::engine::remove_model(&h, &id).await }, Msg::EngNoop);
            }
            Msg::Unload => {
                runtime::stop();
                if let Some(p) = self.selected_eng().and_then(|id| self.local_file(id)) {
                    self.settings.active_model = Some(p);
                }
                self.settings.active_remote = None;
                self.save_settings();
                self.server = Server::Off;
                self.loaded_ctx = 0;
                self.eng_loaded = None;
            }
            Msg::CtxKnown(n) => {
                if n > 0 {
                    self.loaded_ctx = n;
                }
            }
            Msg::SetEnginePref(path, pref) => {
                let selected = self.is_selected(&path);
                self.settings.engine_pref.insert(path.clone(), pref);
                self.save_settings();
                // the model already in use moves to the engine just chosen
                if selected {
                    runtime::stop();
                    self.server = Server::Off;
                    self.loaded_ctx = 0;
                    self.eng_loaded = None;
                    self.settings.active_remote = None;
                    self.settings.active_model = None;
                    return self.update(Msg::SelectModel(PathBuf::from(path)));
                }
            }
            Msg::EngAll(b) => self.eng_all = b,
            Msg::EngTab(b) => {
                self.cmp.open = false;
                self.eng_tab = b;
                if b {
                    self.screen = Screen::Models;
                    return self.engine_poll_task();
                }
            }
            Msg::EngStart => {
                self.eng_state = EngState::Off;
                return self.start_engine();
            }
            Msg::EngIdle => self.stop_idle_engine(),
            Msg::EngStarted(r) => match r {
                Ok((h, hw)) => {
                    self.eng_warm = 20;
                    self.eng = Some(h);
                    self.eng_hw = Some(hw);
                    self.eng_state = EngState::Ready;
                    let mut tasks = vec![self.engine_token_task(), self.engine_catalog_task(), self.engine_poll_task()];
                    tasks.extend(
                        self.downloads
                            .iter()
                            .filter(|d| d.finished && d.eng.is_some())
                            .map(|d| self.handoff_task(&d.key)),
                    );
                    // a message was waiting for the engine to come up
                    if self.eng_loading.is_some() && self.eng_loaded.is_none() {
                        if std::mem::take(&mut self.resume_after_start) && self.selected_eng().is_some() {
                            tasks.push(self.start_generation());
                        } else {
                            self.eng_loading = None;
                        }
                    }
                    return Task::batch(tasks);
                }
                Err(e) => {
                    if std::mem::take(&mut self.resume_after_start) && self.eng_loading.take().is_some() {
                        self.toast(format!("The engine would not start: {e}"), true);
                    }
                    self.eng_state = EngState::Failed(e);
                }
            },
            Msg::EngCatalog(r) => {
                self.eng_cataloging = false;
                match r {
                    Ok(v) => {
                        self.eng_recs = v;
                        self.eng_cat_err = None;
                        // first launch with nothing to run: open the engine's recommendations once
                        if self.store.kv_get("engine_onboarded").is_none() {
                            self.store.kv_set("engine_onboarded", "1");
                            self.toast("Here is what runs best on your PC. Pick one to get started.", false);
                        }
                    }
                    Err(e) => {
                        self.eng_cat_err = Some(e);
                    }
                }
            }
            Msg::EngPoll => {
                self.eng_warm = self.eng_warm.saturating_sub(1);
                if self.eng_recs.is_empty() {
                    return Task::batch([self.engine_catalog_task(), self.engine_poll_task()]);
                }
                return self.engine_poll_task();
            }
            Msg::EngPolled(r) => {
                if let Ok((d, have, locals, mine)) = r {
                    if let Some(mine) = mine {
                        if mine != self.eng_models {
                            let fresh: Vec<String> = mine
                                .iter()
                                .filter(|m| m.problem.is_none() && !self.eng_models.iter().any(|o| o.id == m.id))
                                .map(|m| m.name.clone())
                                .collect();
                            for n in fresh {
                                self.toast(format!("{n} is ready on this PC."), false);
                            }
                            self.eng_models = mine;
                            self.store
                                .kv_set("eng_models", &serde_json::to_string(&self.eng_models).unwrap_or_default());
                        }
                    }
                    let d: Vec<_> = d
                        .into_iter()
                        .filter(|x| {
                            !((x.finished || x.failed.is_some())
                                && self.eng_dismissed.iter().any(|(i, m)| *i == x.id && *m == x.model))
                        })
                        .collect();
                    let locals: std::collections::HashMap<String, String> = locals.into_iter().collect();
                    if !locals.is_empty() && locals != self.eng_local.clone().into_iter().collect() {
                        self.store.kv_set("eng_local", &serde_json::to_string(&locals).unwrap_or_default());
                    }
                    if !locals.is_empty() {
                        self.eng_local = locals.into_iter().collect();
                        self.merge_model_cfgs();
                    }
                    let downloading = if d.iter().any(|x| !x.finished && x.failed.is_none()) { "1" } else { "0" };
                    if self.store.kv_get("eng_downloading").as_deref() != Some(downloading) {
                        self.store.kv_set("eng_downloading", downloading);
                    }
                    let done_now = d.iter().any(|x| x.finished)
                        && !self.eng_dls.iter().all(|x| {
                            x.finished == d.iter().find(|y| y.id == x.id).map(|y| y.finished).unwrap_or(x.finished)
                        });
                    // a newer attempt for a paused model means it is running again; the paused attempt itself is hidden
                    let before = self.eng_paused.len();
                    self.eng_paused.retain(|p| {
                        !d.iter().any(|x| x.model == p.model && x.id != p.id && !x.finished && x.failed.is_none())
                            && !have.contains(&p.model)
                    });
                    if before != self.eng_paused.len() {
                        self.save_downloads();
                    }
                    let d: Vec<_> = d
                        .into_iter()
                        .filter(|x| !self.eng_paused.iter().any(|p| p.id == x.id && p.model == x.model))
                        .collect();
                    self.eng_have =
                        have.into_iter().chain(d.iter().filter(|x| x.finished).map(|x| x.model.clone())).collect();
                    self.eng_dls = d;
                    if done_now {
                        self.eng_warm = 10;
                        self.want_scan = true;
                    }
                    // the engine picks unfinished downloads of its own back up after a restart: carry those on here
                    let theirs = self
                        .eng_dls
                        .iter()
                        .find(|d| {
                            d.stage == "Downloading"
                                && d.failed.is_none()
                                && !self.eng_taken.contains(&d.model)
                                && self.eng_recs.iter().any(|r| r.id == d.model)
                        })
                        .cloned();
                    if let (Some(d), Some(h)) = (theirs, self.eng.clone()) {
                        self.eng_taken.insert(d.model.clone());
                        let name = self.eng_name(&d.model);
                        self.eng_paused.retain(|p| p.model != d.model);
                        self.eng_paused.push(PausedDl {
                            id: d.id.clone(),
                            model: d.model.clone(),
                            name,
                            done: d.done,
                            total: d.total,
                        });
                        self.eng_dls.retain(|x| x.id != d.id);
                        self.save_downloads();
                        return Task::perform(
                            async move {
                                let r = crate::engine::pause_download(&h, &d.id).await;
                                if r.is_ok() {
                                    tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                                }
                                (d, r)
                            },
                            |(d, r)| Msg::EngTakeover(d.id, d.model, r),
                        );
                    }
                }
            }
            Msg::EngDownload(id) => {
                let Some(rec) = self.eng_recs.iter().find(|r| r.id == id).cloned() else { return Task::none() };
                let key = format!("eng|{id}");
                if self.downloads.iter().any(|d| d.key == key && d.err.is_none()) {
                    return Task::none();
                }
                self.toast("Starting download…", false);
                let mut want = vec![(rec.repo.clone(), rec.rev.clone(), rec.path.clone())];
                if let Some(p) = &rec.projector {
                    want.push((rec.repo.clone(), rec.rev.clone(), p.clone()));
                }
                if let Some(d) = &rec.drafter {
                    want.push(d.clone());
                }
                return Task::perform(hf::engine_files(want), move |r| Msg::EngFiles(Box::new(rec.clone()), r));
            }
            Msg::EngFiles(rec, r) => {
                let files = match r {
                    Ok(f) => f,
                    Err(e) => {
                        self.toast(short_err(&e), true);
                        return Task::none();
                    }
                };
                let key = format!("eng|{}", rec.id);
                if self.downloads.iter().any(|d| d.key == key && d.err.is_none()) {
                    return Task::none();
                }
                // the engine must not be writing these files while we are
                let busy = self
                    .eng_dls
                    .iter()
                    .any(|d| d.model == rec.id && !d.finished && d.failed.is_none() && d.stage != "Paused");
                if busy {
                    return Task::none();
                }
                hf::engine_adopt(&files);
                let mut tasks = vec![];
                if let (Some(i), Some(h)) = (self.eng_paused.iter().position(|p| p.model == rec.id), self.eng.clone()) {
                    let p = self.eng_paused.remove(i);
                    tasks.push(Task::perform(
                        async move { crate::engine::cancel_download(&h, &p.id).await },
                        Msg::EngNoop,
                    ));
                }
                let total = files.iter().map(|f| f.size).sum();
                let done = hf::engine_on_disk(&files);
                let (t, h, cancel) = Self::run_engine(&key, files.clone());
                tasks.push(t);
                self.downloads.retain(|d| d.key != key);
                self.downloads.push(Download {
                    key,
                    repo: rec.repo.clone(),
                    quant: rec.variant.clone(),
                    done,
                    total,
                    cancel,
                    handle: Some(h),
                    finished: false,
                    err: None,
                    paused: false,
                    files: vec![],
                    eng: Some(Box::new(EngDl { rec: *rec, files })),
                    speed: 0.0,
                    t_mark: Instant::now(),
                    d_mark: done,
                });
                self.save_downloads();
                return Task::batch(tasks);
            }
            Msg::EngTakeover(id, model, r) => {
                if r.is_ok() {
                    return self.update(Msg::EngDownload(model));
                }
                // it carries on in the engine, as it was
                self.eng_paused.retain(|p| p.id != id);
                self.save_downloads();
            }
            Msg::EngHandoff(key, r) => {
                match r {
                    Ok(()) => self.downloads.retain(|d| d.key != key),
                    Err(e) => {
                        let e = short_err(&e);
                        if let Some(d) = self.downloads.iter_mut().find(|d| d.key == key) {
                            d.err = Some(e.clone());
                        }
                        self.toast(e, true);
                    }
                }
                self.save_downloads();
                self.eng_warm = 10;
                return self.engine_poll_task();
            }
            Msg::EngDlCancel(id) => {
                let Some(h) = self.eng.clone() else { return Task::none() };
                return Task::perform(async move { crate::engine::cancel_download(&h, &id).await }, Msg::EngNoop);
            }
            Msg::EngDlPause(id) => {
                let (Some(h), Some(d)) = (self.eng.clone(), self.eng_dls.iter().find(|d| d.id == id).cloned()) else {
                    return Task::none();
                };
                let name = self
                    .eng_recs
                    .iter()
                    .find(|r| r.id == d.model)
                    .map(|r| format!("{} {}", r.name, r.variant))
                    .unwrap_or_else(|| "Model".into());
                self.eng_paused.retain(|p| p.model != d.model);
                self.eng_paused.push(PausedDl { id: id.clone(), model: d.model, name, done: d.done, total: d.total });
                self.eng_dls.retain(|x| x.id != id);
                self.save_downloads();
                return Task::perform(
                    async move { crate::engine::pause_download(&h, &id).await.map_err(|e| (id, e)) },
                    |r| match r {
                        Ok(()) => Msg::EngPoll,
                        Err((id, e)) => Msg::EngDlPauseFailed(id, e),
                    },
                );
            }
            Msg::EngDlPauseFailed(id, e) => {
                self.eng_paused.retain(|p| p.id != id);
                self.save_downloads();
                self.toast(short_err(&e), true);
                return self.engine_poll_task();
            }
            Msg::EngDlResume(model) => {
                if self.eng_recs.iter().any(|r| r.id == model) {
                    return self.update(Msg::EngDownload(model));
                }
                let Some(h) = self.eng.clone() else {
                    self.toast("The engine is still starting.", true);
                    return Task::none();
                };
                let Some(i) = self.eng_paused.iter().position(|p| p.model == model) else { return Task::none() };
                let p = self.eng_paused.remove(i);
                self.save_downloads();
                self.eng_warm = 8;
                return Task::perform(
                    async move {
                        let r = crate::engine::start_download(&h, &p.model).await;
                        (p, r)
                    },
                    |(p, r)| Msg::EngDlResumed(p, r),
                );
            }
            Msg::EngDlResumed(p, r) => {
                if let Err(e) = r {
                    self.eng_paused.push(p);
                    self.save_downloads();
                    self.toast(short_err(&e), true);
                }
                return self.engine_poll_task();
            }
            Msg::EngDlDiscard(model) => {
                let Some(h) = self.eng.clone() else {
                    self.toast("The engine is still starting.", true);
                    return Task::none();
                };
                self.eng_paused.retain(|p| p.model != model);
                self.save_downloads();
                return Task::perform(async move { crate::engine::discard_paused(&h, &model).await }, Msg::EngNoop);
            }
            Msg::EngDlAck(id) => {
                let Some(h) = self.eng.clone() else { return Task::none() };
                return Task::perform(async move { crate::engine::acknowledge(&h, &id).await }, Msg::EngNoop);
            }
            Msg::EngNoop(r) => {
                if let Err(e) = r {
                    self.toast(short_err(&e), true);
                }
            }
            Msg::EngUse(id) => {
                let Some(h) = self.eng.clone() else { return Task::none() };
                self.pop = None;
                self.eng_loading = Some(id.clone());
                let ctx = self.eng_ctx(&id);
                return Task::perform(
                    {
                        let id = id.clone();
                        async move {
                            crate::engine::load(&h, &id, ctx).await?;
                            Ok(crate::engine::served_context(&h, &id).await)
                        }
                    },
                    move |r| Msg::EngLoaded(id.clone(), r),
                );
            }
            Msg::EngLoaded(id, r) => {
                self.eng_loading = None;
                match r {
                    Ok(served) => {
                        runtime::stop();
                        let rec = self.eng_recs.iter().find(|x| x.id == id).cloned();
                        let name = self.eng_name(&id);
                        self.settings.active_remote = Some((crate::engine::ENGINE_ID.into(), id.clone()));
                        self.settings.active_model = None;
                        self.save_settings();
                        self.eng_loaded = Some(id);
                        self.loaded_ctx = if served >= 2048 {
                            served
                        } else {
                            rec.map(|r| r.rec_ctx).filter(|c| *c >= 2048).unwrap_or(32_768)
                        };
                        self.server = Server::On { port: 0, model: name.clone() };
                        let short = self.eng_want(self.eng_loaded.as_deref().unwrap_or("")).filter(|w| *w > self.loaded_ctx);
                        match short {
                            Some(_) => self.toast(
                                format!("{name} is ready with {}K context, the most that fits on this PC.", self.loaded_ctx / 1024),
                                false,
                            ),
                            None => self.toast(format!("{name} is ready."), false),
                        }
                        if std::mem::take(&mut self.resume_after_start) {
                            return self.generate();
                        }
                    }
                    Err(e) => {
                        self.resume_after_start = false;
                        self.toast(short_err(&e), true);
                    }
                }
            }
            Msg::RtCancel => {
                if let Some(h) = self.rt_handle.take() {
                    h.abort();
                }
                self.rt = RtState::Failed("Cancelled".into());
                self.rt_progress = 0.0;
            }
            Msg::RtRetry => return self.start_install(),
            Msg::ReloadModel => {
                if let Some(p) = self.settings.active_model.clone().map(PathBuf::from) {
                    self.resume_after_start = false;
                    return self.start_server(p);
                }
            }
            Msg::Hardware(h) => self.hw = h,
            Msg::SetBackend(b) => {
                self.settings.backend = b;
                self.save_settings();
                return self.start_install();
            }
            // `update` sends only the messages above
            _ => {}
        }
        Task::none()
    }
}
