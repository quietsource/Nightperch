//! Model downloads, ours and the engine's.
use super::*;

impl App {
    pub fn has_dl_history(&self) -> bool {
        !self.downloads.is_empty()
            || !self.eng_dls.is_empty()
            || !self.eng_paused.is_empty()
            || self.rt_seen
            || matches!(self.rt, RtState::Installing(_))
    }

    pub fn dl_summary_pub(&self) -> (String, f32, f32, bool, bool) {
        self.dl_summary()
    }

    pub(super) fn run_hf(
        key: &str,
        repo: &str,
        files: Vec<(String, u64)>,
    ) -> (Task<Msg>, task::Handle, Arc<AtomicBool>) {
        let cancel = Arc::new(AtomicBool::new(false));
        let k = key.to_string();
        let (t, h) = Task::run(hf::download(repo.to_string(), files, cancel.clone()), move |e| Msg::Dl(k.clone(), e))
            .abortable();
        (t, h, cancel)
    }

    pub(super) fn run_engine(key: &str, files: Vec<hf::EngFile>) -> (Task<Msg>, task::Handle, Arc<AtomicBool>) {
        let cancel = Arc::new(AtomicBool::new(false));
        let k = key.to_string();
        let (t, h) = Task::run(hf::engine_download(files, cancel.clone()), move |e| Msg::Dl(k.clone(), e)).abortable();
        (t, h, cancel)
    }

    /// Give the engine a model whose files have arrived: it checks them and takes it into its library.
    pub(super) fn handoff_task(&self, key: &str) -> Task<Msg> {
        let (Some(h), Some(e)) = (
            self.eng.clone(),
            self.downloads.iter().find(|d| d.key == key && d.finished && d.err.is_none()).and_then(|d| d.eng.clone()),
        ) else {
            return Task::none();
        };
        let k = key.to_string();
        Task::perform(async move { crate::engine::download_model(&h, &e.rec).await }, move |r| {
            Msg::EngHandoff(k.clone(), r)
        })
    }

    pub(super) fn save_downloads(&self) {
        // an engine model stays listed until the engine has it, however far it got
        let open: Vec<SavedDl> = self
            .downloads
            .iter()
            .filter(|d| (!d.finished || d.eng.is_some()) && d.err.as_deref() != Some("Cancelled"))
            .map(|d| SavedDl {
                repo: d.repo.clone(),
                quant: d.quant.clone(),
                files: d.files.clone(),
                total: d.total,
                paused: d.paused,
                eng: d.eng.clone(),
            })
            .collect();
        self.store.kv_set("hf_downloads", &serde_json::to_string(&open).unwrap_or_default());
        self.store.kv_set("eng_paused", &serde_json::to_string(&self.eng_paused).unwrap_or_default());
    }

    /// Reload the download list from the last run; anything that was not paused starts again where it left off.
    pub(super) fn restore_downloads(&mut self) -> Vec<Task<Msg>> {
        self.eng_models =
            self.store.kv_get("eng_models").and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default();
        self.eng_local = self.store.kv_get("eng_local").and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default();
        self.eng_dismissed =
            self.store.kv_get("eng_dismissed").and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default();
        self.eng_paused =
            self.store.kv_get("eng_paused").and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default();
        let saved: Vec<SavedDl> =
            self.store.kv_get("hf_downloads").and_then(|v| serde_json::from_str(&v).ok()).unwrap_or_default();
        let mut tasks = vec![];
        for s in saved {
            let key = match &s.eng {
                Some(e) => format!("eng|{}", e.rec.id),
                None => format!("{}|{}", s.repo, s.quant),
            };
            let done = match &s.eng {
                Some(e) => hf::engine_on_disk(&e.files),
                None => hf::on_disk(&s.repo, &s.files),
            };
            let (handle, cancel) = if s.paused {
                (None, Arc::new(AtomicBool::new(false)))
            } else {
                let (t, h, c) = match &s.eng {
                    Some(e) => Self::run_engine(&key, e.files.clone()),
                    None => Self::run_hf(&key, &s.repo, s.files.clone()),
                };
                tasks.push(t);
                (Some(h), c)
            };
            self.downloads.push(Download {
                key,
                repo: s.repo,
                quant: s.quant,
                done,
                total: s.total,
                cancel,
                handle,
                finished: false,
                err: None,
                paused: s.paused,
                files: s.files,
                eng: s.eng,
                speed: 0.0,
                t_mark: Instant::now(),
                d_mark: done,
            });
        }
        tasks
    }

    pub(super) fn engine_poll_task(&self) -> Task<Msg> {
        let Some(h) = self.eng.clone() else { return Task::none() };
        Task::perform(
            async move {
                let d = crate::engine::downloads(&h).await?;
                let s = crate::engine::servable(&h).await.unwrap_or_default();
                let l = crate::engine::local_models(&h).await.unwrap_or_default();
                let m = crate::engine::added_models(&h).await.ok();
                Ok((d, s, l, m))
            },
            Msg::EngPolled,
        )
    }
}
