//! Memory, facts and skills.
use super::*;

impl App {
    pub(super) fn library_msg(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            // ---------------- memory
            Msg::MemPage(search) => self.mem_search = search,
            Msg::MemQuery(q) => self.mem_query = q,
            Msg::MemSearch => {
                let scope: Vec<String> = self.convs.iter().map(|c| c.id.clone()).collect();
                self.mem_results = memory::hybrid(&self.store, &self.mem_query, &scope, 12)
                    .into_iter()
                    .filter_map(|id| self.store.message_by_id(id))
                    .collect();
            }
            Msg::FactInput(s) => self.fact_input = s,
            Msg::AddFact => {
                let t = self.fact_input.trim().to_string();
                if t.len() > 2 {
                    self.store.add_fact("global", "", &t);
                    self.fact_input.clear();
                }
            }
            Msg::DelFact(id) => self.store.delete_fact(id),
            Msg::Compacted(cid, upto, s) => {
                self.store.set_summary(&cid, &s, upto);
                self.rec_after(&cid, "Summarised older messages", &s);
                self.refresh();
            }
            // ---------------- skills
            Msg::SkName(s) => self.sk_name = s,
            Msg::SkDesc(s) => self.sk_desc = s,
            Msg::SkIns(a) => self.sk_ins.perform(a),
            Msg::SkScope => self.sk_global = !self.sk_global,
            Msg::SkNew => {
                self.sk_open = true;
                self.anims.snap("sheet", 0.0, 1.0);
                self.sk_name.clear();
                self.sk_desc.clear();
                self.sk_ins = text_editor::Content::new();
                self.sk_editing = None;
                self.sk_global = true;
            }
            Msg::SkSave => {
                let name = skills::normalize_name(&self.sk_name);
                let ins = self.sk_ins.text();
                if name.is_empty() || self.sk_desc.trim().len() < 4 || ins.trim().len() < 10 {
                    self.toast("A skill needs a name, a one-line description and instructions.", true);
                    return Task::none();
                }
                let scope = if self.sk_global {
                    "global".to_string()
                } else {
                    self.cur_ws().map(|w| w.id.clone()).unwrap_or_else(|| "global".into())
                };
                self.store.upsert_skill(&name, self.sk_desc.trim(), ins.trim(), &scope, "user");
                self.toast(format!("Skill “{name}” saved."), false);
                let t = self.update(Msg::SkNew);
                self.sk_open = false;
                return t;
            }
            Msg::SkEdit(id) => {
                self.sk_open = true;
                self.anims.snap("sheet", 0.0, 1.0);
                if let Some(k) = self.store.skills().into_iter().find(|k| k.id == id) {
                    self.sk_name = k.name;
                    self.sk_desc = k.description;
                    self.sk_ins = text_editor::Content::with_text(&k.instructions);
                    self.sk_global = k.scope == "global";
                    self.sk_editing = Some(k.id);
                }
            }
            Msg::SkDelete(id) => self.store.delete_skill(&id),
            Msg::SkToggle(id, on) => self.store.set_skill_enabled(&id, on),
            Msg::SkImport => {
                return Task::perform(
                    async {
                        let f = rfd::AsyncFileDialog::new()
                            .add_filter("Skill (Markdown)", &["md", "txt"])
                            .pick_file()
                            .await?;
                        let t = tokio::fs::read_to_string(f.path()).await.ok()?;
                        let stem = f.path().file_stem()?.to_string_lossy().to_string();
                        Some((stem, t))
                    },
                    Msg::SkImported,
                )
            }
            Msg::SkImported(Some((stem, text))) => {
                self.sk_open = true;
                self.anims.snap("sheet", 0.0, 1.0);
                let (n, d, b) = skills::parse_markdown(&text, &stem);
                self.sk_name = n;
                self.sk_desc = d;
                self.sk_ins = text_editor::Content::with_text(&b);
                self.sk_editing = None;
            }
            Msg::SkImported(None) => {}
            Msg::SkillFallback(r) => match r {
                Ok(s) => {
                    let p: Vec<&str> = s.split('\u{1}').collect();
                    if p.len() == 3 {
                        skills::save_ai(&self.store, None, p[0], p[1], p[2]);
                        if let Some(c) = self.cur.clone() {
                            self.rec_after(&c, "Saved a skill from this work", &format!("{}\n{}\n\n{}", p[0], p[1], p[2]));
                        }
                        self.push_msg("assistant", &format!("I saved that as the skill **{}** — _{}_. I'll use it automatically when a task matches.", p[0], p[1]));
                        self.toast("Skill saved to your library.", false);
                    }
                }
                Err(e) => self.toast(format!("Could not save a skill: {e}"), true),
            },
            // `update` sends only the messages above
            _ => {}
        }
        Task::none()
    }
}
