//! Chatting with your documents. Each workspace keeps its own files: their text is pulled out,
//! cut into passages and indexed by words (BM25) and by meaning, and the passages closest to a
//! question travel with it, numbered, so the answer can cite them.
use crate::app::{App, Msg, Screen};
use crate::icons::icon;
use crate::memory;
use crate::store::{Store, Workspace};
use crate::theme::{self, *};
use crate::ui::*;
use crate::ui2::{card, cell};
use iced::widget::{column, container, row, Column};
use iced::{Alignment, Color, Length, Task};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Characters in a passage, and how many it shares with the one before.
pub use crate::extract::{extract, split, EXTENSIONS};
const TOP_K: usize = 6;

#[derive(Clone, Debug)]
pub struct Doc {
    pub id: String,
    pub name: String,
    pub path: String,
    pub size: u64,
    pub pinned: bool,
    pub passages: u64,
}

/// A passage given to the model, as cited under its answer.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Source {
    pub n: u32,
    pub doc: String,
    pub path: String,
    pub page: u32,
    pub text: String,
}

#[derive(Clone, Debug)]
pub enum Act {
    Pick(String),
    Picked(String, Vec<PathBuf>),
    Added(Vec<Result<String, String>>),
    Remove(String),
    Pin(String, bool),
    Show(i64, u32),
}

// ---------------------------------------------------------------- the library

impl Store {
    pub fn documents(&self, ws: &str) -> Vec<Doc> {
        let c = self.db();
        let Ok(mut st) = c.prepare("SELECT d.id,d.name,d.path,d.size,d.chars,d.pinned,(SELECT COUNT(*) FROM chunks k WHERE k.doc_id=d.id) FROM documents d WHERE d.ws_id=?1 ORDER BY d.added, d.name") else { return vec![] };
        st.query_map(params![ws], |r| {
            Ok(Doc {
                id: r.get(0)?,
                name: r.get(1)?,
                path: r.get(2)?,
                size: r.get::<_, i64>(3)? as u64,
                pinned: r.get(5)?,
                passages: r.get::<_, i64>(6)? as u64,
            })
        })
        .map(|it| it.filter_map(|x| x.ok()).collect())
        .unwrap_or_default()
    }

    /// Put a file's text into a workspace, replacing an earlier copy of the same file.
    pub fn add_document(&self, ws: &str, path: &Path) -> Result<String, String> {
        let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let pages = extract(path).map_err(|e| format!("{name}: {e}"))?;
        let shown = path.to_string_lossy().to_string();
        let old: Vec<String> = self.documents(ws).into_iter().filter(|d| d.path == shown).map(|d| d.id).collect();
        for id in old {
            self.remove_document(&id);
        }
        let id = crate::data::new_id();
        let chars: usize = pages.iter().map(|p| p.1.chars().count()).sum();
        let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        let passages: Vec<(u32, String)> =
            pages.iter().flat_map(|(p, t)| split(t).into_iter().map(move |s| (*p, s))).collect();
        {
            let mut c = self.db();
            let tx = c.transaction().map_err(|e| e.to_string())?;
            tx.execute(
                "INSERT INTO documents(id,ws_id,name,path,size,chars,added,pinned) VALUES(?1,?2,?3,?4,?5,?6,?7,0)",
                params![id, ws, name, shown, size as i64, chars as i64, crate::data::now()],
            )
            .map_err(|e| e.to_string())?;
            for (page, text) in passages {
                let emb = memory::to_blob(&memory::embed(&format!("{name}\n{text}")));
                tx.execute(
                    "INSERT INTO chunks(doc_id,ws_id,page,text,emb) VALUES(?1,?2,?3,?4,?5)",
                    params![id, ws, page, text, emb],
                )
                .map_err(|e| e.to_string())?;
                let row = tx.last_insert_rowid();
                tx.execute("INSERT INTO chunk_fts(rowid,text) VALUES(?1,?2)", params![row, format!("{name}\n{text}")])
                    .map_err(|e| e.to_string())?;
            }
            tx.commit().map_err(|e| e.to_string())?;
        }
        crate::neural::wake();
        Ok(name)
    }

    pub fn remove_document(&self, id: &str) {
        let c = self.db();
        let _ = c.execute("DELETE FROM chunk_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id=?1)", params![id]);
        let _ = c.execute("DELETE FROM chunks WHERE doc_id=?1", params![id]);
        let _ = c.execute("DELETE FROM documents WHERE id=?1", params![id]);
    }
    pub fn pin_document(&self, id: &str, on: bool) {
        let _ = self.db().execute("UPDATE documents SET pinned=?2 WHERE id=?1", params![id, on]);
    }

    pub fn missing_passages(&self, limit: usize) -> Vec<(i64, String)> {
        let c = self.db();
        let Ok(mut st) = c.prepare("SELECT id,text FROM chunks WHERE nemb IS NULL LIMIT ?1") else { return vec![] };
        st.query_map(params![limit as i64], |r| Ok((r.get(0)?, r.get(1)?)))
            .map(|it| it.filter_map(|x| x.ok()).collect())
            .unwrap_or_default()
    }
    pub fn set_passage_nemb(&self, id: i64, v: &[f32]) {
        let _ = self.db().execute("UPDATE chunks SET nemb=?2 WHERE id=?1", params![id, memory::to_blob(v)]);
    }

    /// Passage ids of a workspace, closest to the question first.
    fn rank(&self, ws: &str, query: &str, meaning: Option<&[f32]>, threshold: u8) -> Vec<i64> {
        let mut score: HashMap<i64, f32> = HashMap::new();
        let words = memory::fts_query(query);
        let c = self.db();
        if !words.is_empty() {
            if let Ok(mut st) = c.prepare("SELECT k.id FROM chunk_fts JOIN chunks k ON k.id=chunk_fts.rowid WHERE chunk_fts MATCH ?1 AND k.ws_id=?2 ORDER BY bm25(chunk_fts) LIMIT 60") {
                let ids: Vec<i64> = st.query_map(params![words, ws], |r| r.get(0)).map(|it| it.filter_map(|x| x.ok()).collect()).unwrap_or_default();
                for (rank, id) in ids.into_iter().enumerate() { *score.entry(id).or_default() += 1.0 / (60.0 + rank as f32); }
            }
        }
        // how close counts as close, per threshold setting, for each kind of vector
        let (floor_hash, floor_neural) = match threshold {
            0 => (0.06, 0.30),
            1 => (0.12, 0.45),
            2 => (0.18, 0.55),
            _ => (0.28, 0.65),
        };
        let q = memory::embed(query);
        let (mut by_words, mut by_meaning): (Vec<(i64, f32)>, Vec<(i64, f32)>) = (vec![], vec![]);
        if let Ok(mut st) = c.prepare("SELECT id,emb,nemb FROM chunks WHERE ws_id=?1") {
            let rows = st.query_map(params![ws], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?, r.get::<_, Option<Vec<u8>>>(2)?))
            });
            if let Ok(rows) = rows {
                for (id, emb, nemb) in rows.flatten() {
                    let s = memory::cosine(&q, &memory::from_blob(&emb));
                    if s >= floor_hash {
                        by_words.push((id, s));
                    }
                    if let (Some(qn), Some(n)) = (meaning, nemb) {
                        let s = memory::cosine(qn, &memory::from_blob(&n));
                        if s >= floor_neural {
                            by_meaning.push((id, s));
                        }
                    }
                }
            }
        }
        // with a threshold set, a shared word alone is not enough
        if threshold > 0 {
            let near: std::collections::HashSet<i64> = by_words.iter().chain(&by_meaning).map(|x| x.0).collect();
            score.retain(|id, _| near.contains(id));
        }
        for (list, weight) in [(&mut by_words, 1.0), (&mut by_meaning, 2.0)] {
            list.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (rank, (id, _)) in list.iter().take(60).enumerate() {
                *score.entry(*id).or_default() += weight / (60.0 + rank as f32);
            }
        }
        let mut ranked: Vec<(i64, f32)> = score.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked.into_iter().map(|x| x.0).collect()
    }

    fn passage(&self, id: i64) -> Option<Source> {
        self.db()
            .query_row(
                "SELECT d.name,d.path,k.page,k.text FROM chunks k JOIN documents d ON d.id=k.doc_id WHERE k.id=?1",
                params![id],
                |r| Ok(Source { n: 0, doc: r.get(0)?, path: r.get(1)?, page: r.get(2)?, text: r.get(3)? }),
            )
            .ok()
    }

    /// What a question brings with it from the workspace's documents: the text for the model, and
    /// the numbered sources in it. `budget` is in tokens. Pinned documents come whole.
    pub fn retrieve(
        &self,
        ws: &Workspace,
        question: &str,
        meaning: Option<&[f32]>,
        budget: usize,
    ) -> (String, Vec<Source>) {
        let docs = self.documents(&ws.id);
        if docs.is_empty() {
            return (String::new(), vec![]);
        }
        let want = if ws.settings.top_k == 0 { TOP_K } else { ws.settings.top_k };
        let mut picked: Vec<Source> = vec![];
        let mut used = 0;
        let mut seen = std::collections::HashSet::new();
        for d in docs.iter().filter(|d| d.pinned) {
            let ids: Vec<i64> = {
                let c = self.db();
                c.prepare("SELECT id FROM chunks WHERE doc_id=?1 ORDER BY id")
                    .and_then(|mut st| {
                        st.query_map(params![d.id], |r| r.get(0)).map(|it| it.filter_map(|x| x.ok()).collect())
                    })
                    .unwrap_or_default()
            };
            for id in ids {
                let Some(s) = self.passage(id) else { continue };
                if used + memory::tok(&s.text) > budget {
                    break;
                }
                used += memory::tok(&s.text);
                seen.insert(id);
                picked.push(s);
            }
        }
        let mut found = 0;
        for id in self.rank(&ws.id, question, meaning, ws.settings.threshold) {
            if found >= want {
                break;
            }
            if seen.contains(&id) {
                continue;
            }
            let Some(s) = self.passage(id) else { continue };
            if used + memory::tok(&s.text) > budget {
                continue;
            }
            used += memory::tok(&s.text);
            found += 1;
            picked.push(s);
        }
        for (i, s) in picked.iter_mut().enumerate() {
            s.n = i as u32 + 1;
        }
        (block(&picked, ws.settings.query_only), picked)
    }
}

/// The passages as the model reads them.
fn block(sources: &[Source], query_only: bool) -> String {
    if sources.is_empty() {
        return if query_only {
            "\n\n[Documents]\nNothing in this workspace's documents matches the question. Say that the documents do not cover it, and do not answer from your own knowledge.".into()
        } else {
            String::new()
        };
    }
    let mut s = String::from("\n\n[Documents]\nPassages from the user's documents, numbered. Cite the ones you rely on as [1], [2] right after the statement they support. ");
    s.push_str(if query_only {
        "Answer only from these passages; if they do not hold the answer, say so.\n"
    } else {
        "If they do not cover the question, say so before answering from your own knowledge.\n"
    });
    for x in sources {
        let page = if x.page > 0 { format!(", page {}", x.page) } else { String::new() };
        s.push_str(&format!("\n[{}] {}{page}\n\"\"\"\n{}\n\"\"\"\n", x.n, x.doc, x.text));
    }
    s
}

/// The source numbers an answer refers to: [2], [1, 3].
pub fn cited(answer: &str) -> std::collections::HashSet<u32> {
    static RE: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]").unwrap());
    RE.captures_iter(answer)
        .flat_map(|c| c[1].split(',').filter_map(|n| n.trim().parse().ok()).collect::<Vec<u32>>())
        .collect()
}

// ---------------------------------------------------------------- in the app

impl App {
    pub fn docs_act(&mut self, a: Act) -> Task<Msg> {
        match a {
            Act::Pick(ws) => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("Add documents to the workspace")
                            .add_filter("Documents", &EXTENSIONS)
                            .add_filter("All files", &["*"])
                            .pick_files()
                            .await
                            .map(|v| v.into_iter().map(|f| f.path().to_path_buf()).collect::<Vec<_>>())
                            .unwrap_or_default()
                    },
                    move |p| Msg::Docs(Act::Picked(ws.clone(), p)),
                )
            }
            Act::Picked(ws, paths) => return self.add_documents(ws, paths),
            Act::Added(results) => {
                self.docs_busy = self.docs_busy.saturating_sub(1);
                let ok = results.iter().filter(|r| r.is_ok()).count();
                if let Some(Err(e)) = results.iter().find(|r| r.is_err()) {
                    self.toast(e.clone(), true);
                } else if ok > 0 {
                    self.toast(format!("{ok} document{} added.", if ok == 1 { "" } else { "s" }), false);
                }
            }
            Act::Remove(id) => self.store.remove_document(&id),
            Act::Pin(id, on) => self.store.pin_document(&id, on),
            Act::Show(msg, n) => {
                if !self.src_open.remove(&(msg, n)) {
                    self.src_open.insert((msg, n));
                }
            }
        }
        Task::none()
    }

    pub fn add_documents(&mut self, ws: String, paths: Vec<PathBuf>) -> Task<Msg> {
        if paths.is_empty() {
            return Task::none();
        }
        // show where they go
        self.ws = ws.clone();
        self.ws_tab = 2;
        self.go(Screen::Workspace);
        self.docs_busy += 1;
        let store = self.store.clone();
        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || {
                    let mut files = vec![];
                    for p in paths {
                        if p.is_dir() {
                            files.extend(
                                walkdir::WalkDir::new(&p)
                                    .max_depth(6)
                                    .into_iter()
                                    .filter_entry(|e| {
                                        let n = e.file_name().to_string_lossy();
                                        e.depth() == 0
                                            || !(n.starts_with('.')
                                                || ["node_modules", "target", "__pycache__"].contains(&n.as_ref()))
                                    })
                                    .flatten()
                                    .filter(|e| {
                                        e.file_type().is_file()
                                            && e.path().extension().is_some_and(|x| {
                                                EXTENSIONS.contains(&x.to_string_lossy().to_lowercase().as_str())
                                            })
                                    })
                                    .take(500)
                                    .map(|e| e.into_path()),
                            );
                        } else {
                            files.push(p);
                        }
                    }
                    files.iter().map(|p| store.add_document(&ws, p)).collect::<Vec<_>>()
                })
                .await
                .unwrap_or_default()
            },
            |r| Msg::Docs(Act::Added(r)),
        )
    }

    pub fn add_button<'a>(&'a self, w: &'a Workspace) -> El<'a> {
        self.btn(
            "doc-add",
            Some("upload"),
            "Add documents",
            Some(Msg::Docs(Act::Pick(w.id.clone()))),
            Look::primary().p(pad(9.0, 18.0)),
            ON_PRIMARY,
        )
    }

    pub fn documents_view<'a>(&'a self, w: &'a Workspace) -> El<'a> {
        let docs = self.store.documents(&w.id);
        let status = if self.docs_busy > 0 {
            format!("Reading documents{}", self.dots())
        } else {
            let index = crate::neural::status();
            format!(
                "{} document{} · {}",
                docs.len(),
                if docs.len() == 1 { "" } else { "s" },
                if index.is_empty() { "meaning index starting".to_string() } else { index }
            )
        };
        let mut list: Vec<El<'a>> = vec![];
        for d in &docs {
            let info = column![
                txt(short(&d.name, 60), 14.0, TEXT),
                txt(
                    format!(
                        "{} · {} passages{}",
                        crate::hf::human(d.size),
                        d.passages,
                        if d.pinned { " · pinned: sent whole with every message" } else { "" }
                    ),
                    11.5,
                    FAINT
                )
            ]
            .spacing(3)
            .width(Length::Fill);
            let pin = self.tap(
                &format!("dp{}", d.id),
                icon("pin", 15.0, if d.pinned { TEAL } else { FAINT }),
                Some(Msg::Docs(Act::Pin(d.id.clone(), !d.pinned))),
                Look::icon_btn(),
            );
            let del = self.icon_btn(&format!("dx{}", d.id), "trash", Some(Msg::Docs(Act::Remove(d.id.clone()))), FAINT);
            list.push(cell(row![icon("file", 18.0, MUTED), info, pin, del].spacing(12).align_y(Alignment::Center)));
        }
        if docs.is_empty() {
            list.push(cell(txt("Add PDFs, Word, PowerPoint or Excel files, text, Markdown, HTML or code. You can also drop files or a folder onto this page. Their text stays on this PC.", 13.0, MUTED)));
        }
        let s = &w.settings;
        let mut counts = iced::widget::row![].spacing(4);
        for k in [3usize, 6, 10, 16] {
            let on = if s.top_k == 0 { k == TOP_K } else { s.top_k == k };
            counts = counts.push(self.tap(
                &format!("dk{k}"),
                txt(k.to_string(), 12.5, if on { TEXT } else { MUTED }),
                Some(Msg::Side(crate::side::Act::TopK(k))),
                Look::chip(on).p(pad(6.0, 12.0)),
            ));
        }
        let mut levels = iced::widget::row![].spacing(4);
        for (i, l) in ["Any", "Low", "Medium", "High"].into_iter().enumerate() {
            let on = s.threshold == i as u8;
            levels = levels.push(self.tap(
                &format!("dt{i}"),
                txt(l, 12.5, if on { TEXT } else { MUTED }),
                Some(Msg::Side(crate::side::Act::Threshold(i as u8))),
                Look::chip(on).p(pad(6.0, 12.0)),
            ));
        }
        column![
            card("Documents", list),
            txt(status, 12.0, FAINT),
            card(
                "Retrieval",
                vec![
                    self.setting(
                        "Passages per question",
                        "More gives the model more to work from and takes more of its context.",
                        counts.into()
                    ),
                    self.setting(
                        "Similarity needed",
                        "How close a passage must be to the question to be used.",
                        levels.into()
                    ),
                ]
            ),
        ]
        .spacing(18)
        .into()
    }

    /// Under an answer: the passages it was given, those it cites first.
    pub fn source_row(&self, msg: i64) -> Option<El<'_>> {
        let (sources, cited) = self.sources.get(&msg)?;
        if sources.is_empty() {
            return None;
        }
        let any = sources.iter().any(|s| cited.contains(&s.n));
        let mut chips: Vec<El<'_>> = vec![];
        let mut open: Column<'_, Msg> = column![].spacing(6);
        for s in sources.iter().filter(|s| !any || cited.contains(&s.n)) {
            let on = self.src_open.contains(&(msg, s.n));
            let page = if s.page > 0 { format!(" · p. {}", s.page) } else { String::new() };
            let body =
                row![txt(format!("[{}]", s.n), 12.0, TEAL), txt(format!("{}{page}", short(&s.doc, 34)), 12.0, TEXT)]
                    .spacing(6)
                    .align_y(Alignment::Center);
            chips.push(self.tap(
                &format!("src{msg}-{}", s.n),
                body,
                Some(Msg::Docs(Act::Show(msg, s.n))),
                Look {
                    base: alpha(SURFACE3, if on { 0.9 } else { 0.5 }),
                    hover: SURFACE3,
                    line: Color::TRANSPARENT,
                    line_hover: Color::TRANSPARENT,
                    radius: 999.0,
                    pad: pad(5.0, 11.0),
                    width: Length::Shrink,
                },
            ));
            if on {
                let head = row![
                    bold(format!("[{}] {}{page}", s.n, s.doc), 12.5, TEXT).width(Length::Fill),
                    self.act_link(
                        format!("srco{msg}-{}", s.n),
                        "Show file",
                        Msg::Ui(crate::menu::Act::Reveal(PathBuf::from(&s.path)))
                    )
                ]
                .align_y(Alignment::Center);
                open = open.push(
                    container(column![head, txt(s.text.clone(), 12.5, MUTED)].spacing(8))
                        .padding(pad(10.0, 14.0))
                        .width(Length::Fill)
                        .style(theme::card_plain(SURFACE2, 12.0)),
                );
            }
        }
        let head = txt(if any { "Sources" } else { "Passages used" }, 11.5, FAINT);
        Some(
            column![head, iced::widget::Row::with_children(chips).spacing(6).wrap().vertical_spacing(6), open]
                .spacing(6)
                .into(),
        )
    }
    fn act_link<'a>(&self, key: String, label: &str, msg: Msg) -> El<'a> {
        self.tap(
            &key,
            txt(label.to_string(), 12.0, MUTED),
            Some(msg),
            Look { pad: pad(4.0, 9.0), radius: 8.0, width: Length::Shrink, ..Look::ghost() },
        )
    }

    /// Read the sources stored for each answer of the open thread.
    pub fn load_sources(&mut self) {
        self.sources.clear();
        let mut current: Vec<Source> = vec![];
        for m in &self.messages {
            match m.role.as_str() {
                "user" => {
                    current = self
                        .store
                        .kv_get(&format!("src:{}", m.id))
                        .and_then(|j| serde_json::from_str(&j).ok())
                        .unwrap_or_default()
                }
                "assistant" if !current.is_empty() => {
                    self.sources.insert(m.id, (current.clone(), cited(&m.content)));
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extract::{strip_tags, CHUNK};

    fn temp(name: &str, body: &[u8]) -> PathBuf {
        let p = std::env::temp_dir().join(format!("np-doc-{}-{name}", crate::data::new_id()));
        std::fs::write(&p, body).unwrap();
        p
    }

    #[test]
    fn passages_overlap_and_lose_nothing() {
        let text: String = (0..400).map(|i| format!("Sentence number {i} says something. ")).collect();
        let parts = split(&text);
        assert!(parts.len() > 5 && parts.iter().all(|p| p.chars().count() <= CHUNK));
        for i in 0..400 {
            assert!(parts.iter().any(|p| p.contains(&format!("number {i} says"))), "{i} is missing");
        }
    }

    #[test]
    fn markup_becomes_text() {
        assert_eq!(
            strip_tags("<w:p><w:r><w:t>Fish &amp; chips</w:t></w:r></w:p><w:p><w:t>&#x41;</w:t></w:p>"),
            "Fish & chips\nA\n"
        );
        assert_eq!(strip_tags("<style>p{}</style><p>Hi</p><script>x<y</script>"), "Hi\n");
        assert_eq!(cited("As shown [2] and [1, 3]; not [x]."), [1, 2, 3].into_iter().collect());
    }

    #[test]
    fn a_question_finds_its_passage_and_removal_forgets_it() {
        let db = std::env::temp_dir().join(format!("np-docs-{}.db", crate::data::new_id()));
        let s = Store::open_at(&db).unwrap();
        let w = s.add_workspace("Notes", "", 0);
        let a = temp("boat.txt", b"The sailing boat Marigold is moored at pier seven and needs a new rudder.");
        let b = temp("cake.md", b"Grandmother's lemon cake uses three eggs and a tin of condensed milk.");
        s.add_document(&w.id, &a).unwrap();
        s.add_document(&w.id, &b).unwrap();
        s.add_document(&w.id, &b).unwrap();
        assert_eq!(s.documents(&w.id).len(), 2, "adding a file again replaces it");
        let (text, sources) = s.retrieve(&w, "How many eggs go in the lemon cake?", None, 4000);
        assert!(sources[0].doc.ends_with("cake.md") && sources[0].n == 1 && text.contains("[1]"));
        for d in s.documents(&w.id) {
            s.remove_document(&d.id);
        }
        assert_eq!(s.retrieve(&w, "eggs", None, 4000).1.len(), 0);
        drop(s);
        for p in [a, b] {
            let _ = std::fs::remove_file(p);
        }
        for end in ["", "-wal", "-shm"] {
            let _ = std::fs::remove_file(format!("{}{end}", db.display()));
        }
    }
}
