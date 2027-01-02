//! SQLite persistence. Nothing the user says is ever deleted by the engine:
//! messages are an append-only log, indexed for full-text + vector recall.
use crate::{data, memory};
use anyhow::Result;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum Approval {
    #[default]
    Ask,
    Auto,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Perms {
    pub read: bool,
    pub write: bool,
    pub shell: bool,
    pub browser: bool,
    pub computer: bool,
    #[serde(default)]
    pub mcp: bool,
    /// Web search and page reading, apart from driving a browser.
    #[serde(default)]
    pub web: bool,
    pub approval: Approval,
}
impl Perms {
    pub fn workspace_default() -> Self {
        Perms {
            read: true,
            write: true,
            shell: true,
            browser: false,
            computer: false,
            mcp: true,
            web: true,
            approval: Approval::Ask,
        }
    }
    pub fn free_default() -> Self {
        Perms {
            read: false,
            write: false,
            shell: false,
            browser: false,
            computer: false,
            mcp: false,
            web: true,
            approval: Approval::Ask,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub cfg: crate::cfg::ModelCfg,
    pub model_cfgs: std::collections::HashMap<String, crate::cfg::ModelCfg>,
    pub system_prompt: String,
    pub active_model: Option<String>,
    pub backend: String,
    pub free_perms: Perms,
    pub auto_runtime: bool,
    /// Nightperch Engine: always leave 3 GB of system RAM free.
    pub ram_buffer: bool,
    pub full_code: bool,
    /// a large coding job waits for its plan to be approved
    pub plan_first: bool,
    /// rewrite prompts with the small prompt model
    pub enhance: bool,
    /// ...on sending, rather than when the button is pressed
    pub enhance_auto: bool,
    /// offer the skills other coding agents keep on this PC
    pub outside_skills: bool,
    /// offer the chat the tools that make pictures, video, 3D models and sound
    #[serde(alias = "open_generation")]
    pub studio_tools: bool,
    pub monitor: bool,
    /// closing the window leaves the app running in the tray
    pub tray_close: bool,
    /// start at sign-in: see `autostart`
    pub autostart: u8,
    /// system-wide shortcut that calls the app up (see `tray::HOTKEYS`)
    pub hotkey: String,
    /// reasoning effort for models that think: auto | off | low | medium | high
    pub reasoning: String,
    /// models that have been observed emitting reasoning
    pub think_seen: Vec<String>,
    /// saved OpenAI/Anthropic-compatible API endpoints
    pub endpoints: Vec<crate::llm::Endpoint>,
    /// (endpoint id, model id) when a remote model is the active engine
    pub active_remote: Option<(String, String)>,
    /// per local model file: which engine runs it (`nightperch` or `llama`); unset = automatic
    pub engine_pref: std::collections::HashMap<String, String>,
    /// live conversation: which voice, and how fast it talks
    pub voice: u8,
    pub voice_speed: f32,
    /// microphone and speakers by name; empty chooses by itself
    pub mic: String,
    pub speaker: String,
    /// the first-run offer of live voice has been answered
    pub voice_setup: bool,
    /// in a live conversation: PC and browser control are on, and whether each step asks first
    pub live_control: bool,
    pub live_ask: bool,
    /// live conversations are written but not read aloud
    pub voice_off: bool,
    /// what the assistant answers to: "Hey <name>" (empty until chosen)
    pub assistant_name: String,
    pub name_asked: bool,
    /// listen for the name while no conversation is open
    pub wake_word: bool,
    /// ask GitHub at start whether there is a newer release
    pub check_updates: bool,
    /// the OpenAI-compatible server for other programs
    pub api: crate::apiserver::Config,
    /// what the greeting calls the user (empty: no name)
    pub user_name: String,
    /// dictation, highlight, autocomplete and the desktop assistant
    pub desk: crate::desk::Desk,
}
impl Default for Settings {
    fn default() -> Self {
        Settings {
            cfg: Default::default(), model_cfgs: Default::default(),
            system_prompt: "You are Nightperch, a precise, warm and capable local AI assistant. Be direct, think carefully, and prefer concrete answers over filler.".into(),
            tray_close: true, autostart: 0, hotkey: "ctrl+alt+n".into(), active_model: None, backend: "auto".into(), free_perms: Perms::free_default(), auto_runtime: true, ram_buffer: false, full_code: true, plan_first: true, enhance: false, enhance_auto: false, outside_skills: false, studio_tools: true, monitor: true, reasoning: "auto".into(), think_seen: vec![], endpoints: vec![], active_remote: None, engine_pref: Default::default(), voice: 3, voice_speed: 1.0, mic: String::new(), speaker: String::new(), voice_setup: false, live_control: true, live_ask: false, voice_off: false, assistant_name: String::new(), name_asked: false, wake_word: true, check_updates: true, api: Default::default(), user_name: String::new(), desk: Default::default(),
        }
    }
}
impl Settings {
    /// Effective configuration for a model: its own overrides, else the defaults.
    pub fn cfg_for(&self, model: Option<&str>) -> crate::cfg::ModelCfg {
        model.and_then(|m| self.model_cfgs.get(m)).cloned().unwrap_or_else(|| self.cfg.clone())
    }
}

/// The workspace every install has: chats that belong nowhere else live here. It cannot be removed.
pub const HOME_WS: &str = "default";
/// Where the desktop assistant keeps its threads.
pub const ASSISTANT_WS: &str = "assistant";

/// What a workspace changes about its own threads.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct WsSettings {
    /// added to the global persona; empty adds nothing
    pub prompt: String,
    /// answer only from the workspace's documents
    pub query_only: bool,
    /// temperature for replies here; none keeps the model's own
    pub temperature: Option<f32>,
    /// document passages given to the model per message (0 = the usual number)
    pub top_k: usize,
    /// how close a passage has to be: 0 any, 1 low, 2 medium, 3 high
    pub threshold: u8,
    /// the model this workspace opens with: a local file path, or `endpoint-id|model`
    pub model: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Workspace {
    pub id: String,
    pub name: String,
    /// the folder its file and shell tools work in; empty for none
    pub root: String,
    pub color: usize,
    pub perms: Perms,
    pub settings: WsSettings,
}
impl Workspace {
    pub fn has_folder(&self) -> bool {
        !self.root.is_empty()
    }
    pub fn built_in(&self) -> bool {
        self.id == HOME_WS || self.id == ASSISTANT_WS
    }
}
#[derive(Clone, Debug)]
pub struct Conversation {
    pub id: String,
    pub ws_id: Option<String>,
    pub title: String,
    pub updated: i64,
    pub summary: String,
    pub summarized_upto: i64,
    pub pinned: bool,
}
#[derive(Clone, Debug)]
pub struct Msg {
    pub id: i64,
    pub conv_id: String,
    pub role: String, // user | assistant | tool
    pub content: String,
    pub created: i64,
}
#[derive(Clone, Debug)]
pub struct Fact {
    pub id: i64,
    pub scope: String, // global | workspace | conversation
    pub scope_id: String,
    pub text: String,
}

#[derive(Clone, Debug)]
pub struct Skill {
    pub id: String,
    pub name: String,
    pub description: String,
    pub instructions: String,
    pub scope: String,
    pub source: String,
    pub uses: i64,
    pub enabled: bool,
}
#[derive(Clone, Debug)]
pub struct McpServer {
    pub id: String,
    pub name: String,
    pub transport: String,
    pub command: String,
    pub args: String,
    pub env: String,
    pub url: String,
    pub enabled: bool,
}

#[derive(Clone)]
pub struct Store {
    conn: Arc<Mutex<Connection>>,
}

impl Store {
    pub fn open() -> Result<Self> {
        Self::open_at(&data::db_path())
    }
    pub fn open_at(path: &std::path::Path) -> Result<Self> {
        let conn = Connection::open(path)?;
        // a second window writing at the same moment should wait, not lose the write
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;
             CREATE TABLE IF NOT EXISTS workspaces(id TEXT PRIMARY KEY, name TEXT, root TEXT, color INTEGER, perms TEXT, created INTEGER);
             CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY, ws_id TEXT, title TEXT, created INTEGER, updated INTEGER,
                 summary TEXT DEFAULT '', summarized_upto INTEGER DEFAULT 0);
             CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, conv_id TEXT, role TEXT, content TEXT, created INTEGER, emb BLOB);
             CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conv_id, id);
             CREATE VIRTUAL TABLE IF NOT EXISTS msg_fts USING fts5(content, tokenize='porter unicode61');
             CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT, scope_id TEXT, text TEXT, created INTEGER, emb BLOB);
             CREATE TABLE IF NOT EXISTS skills(id TEXT PRIMARY KEY, name TEXT UNIQUE, description TEXT, instructions TEXT, scope TEXT, source TEXT, uses INTEGER DEFAULT 0, created INTEGER, enabled INTEGER DEFAULT 1, emb BLOB);
             CREATE TABLE IF NOT EXISTS mcp_servers(id TEXT PRIMARY KEY, name TEXT, transport TEXT, command TEXT, args TEXT, env TEXT, url TEXT, enabled INTEGER DEFAULT 1);
             CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
             CREATE TABLE IF NOT EXISTS trace(msg_id INTEGER PRIMARY KEY, conv_id TEXT, data TEXT);
             CREATE TABLE IF NOT EXISTS trace_text(conv_id TEXT, k TEXT, text TEXT, PRIMARY KEY(conv_id, k));
             CREATE TABLE IF NOT EXISTS nemb(id INTEGER PRIMARY KEY, v BLOB);
             CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY, ws_id TEXT, name TEXT, path TEXT, size INTEGER, chars INTEGER, added INTEGER, pinned INTEGER DEFAULT 0);
             CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT, ws_id TEXT, page INTEGER, text TEXT, emb BLOB, nemb BLOB);
             CREATE INDEX IF NOT EXISTS idx_chunk_ws ON chunks(ws_id);
             CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(text, tokenize='porter unicode61');
             CREATE TABLE IF NOT EXISTS dictations(id INTEGER PRIMARY KEY AUTOINCREMENT, at INTEGER, mode TEXT, app TEXT, raw TEXT, text TEXT, model TEXT, shot TEXT);
             CREATE TABLE IF NOT EXISTS highlights(id INTEGER PRIMARY KEY AUTOINCREMENT, at INTEGER, app TEXT, action TEXT, selected TEXT, result TEXT);",
        )?;
        // added after the first release; fails harmlessly once the column exists
        let _ = conn.execute("ALTER TABLE conversations ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0", []);
        // saved values that carry the app's old name, Cypher
        let _ = conn.execute("ALTER TABLE workspaces ADD COLUMN settings TEXT NOT NULL DEFAULT '{}'", []);
        let _ = conn.execute("ALTER TABLE workspaces ADD COLUMN pos INTEGER NOT NULL DEFAULT 0", []);
        // conversations without a workspace (free chats of earlier versions) move into the home one
        let free: Option<String> =
            conn.query_row("SELECT v FROM kv WHERE k='settings'", [], |r| r.get(0)).optional()?;
        let free = free
            .and_then(|v| serde_json::from_str::<Settings>(&v).ok())
            .map(|s| s.free_perms)
            .unwrap_or_else(Perms::free_default);
        for (id, name, pos) in [(HOME_WS, "My Workspace", -2i64), (ASSISTANT_WS, "Assistant Chats", 1_000_000)] {
            conn.execute("INSERT OR IGNORE INTO workspaces(id,name,root,color,perms,created,settings,pos) VALUES(?1,?2,'',0,?3,0,'{}',?4)", params![id, name, serde_json::to_string(&free).unwrap_or_default(), pos])?;
        }
        conn.execute(
            "UPDATE conversations SET ws_id=?1 WHERE ws_id IS NULL OR ws_id NOT IN (SELECT id FROM workspaces)",
            params![HOME_WS],
        )?;
        conn.execute("UPDATE kv SET v = replace(replace(replace(replace(v, '\"cypher-engine\"', '\"nightperch-engine\"'), '\"cypher:', '\"nightperch:'), ':\"cypher\"', ':\"nightperch\"'), 'You are Cypher,', 'You are Nightperch,') WHERE k = 'settings' AND (v LIKE '%cypher%')", [])?;
        Ok(Store { conn: Arc::new(Mutex::new(conn)) })
    }

    // ---- settings -------------------------------------------------------
    pub fn settings(&self) -> Settings {
        let c = self.conn.lock().unwrap();
        let Some(raw) =
            c.query_row("SELECT v FROM kv WHERE k='settings'", [], |r| r.get::<_, String>(0)).optional().ok().flatten()
        else {
            return Settings::default();
        };
        serde_json::from_str(&raw).unwrap_or_else(|_| {
            // never let unreadable settings (and their saved endpoints) be silently overwritten
            let _ = c.execute("INSERT OR REPLACE INTO kv(k,v) VALUES('settings.broken',?1)", params![raw]);
            Settings::default()
        })
    }
    pub fn save_settings(&self, s: &Settings) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT OR REPLACE INTO kv(k,v) VALUES('settings',?1)",
            params![serde_json::to_string(s).unwrap()],
        );
    }

    // ---- workspaces -----------------------------------------------------
    pub fn workspaces(&self) -> Vec<Workspace> {
        let c = self.conn.lock().unwrap();
        let mut st =
            c.prepare("SELECT id,name,root,color,perms,settings FROM workspaces ORDER BY pos, created").unwrap();
        st.query_map([], |r| {
            let perms: String = r.get(4)?;
            let settings: String = r.get(5)?;
            Ok(Workspace {
                settings: serde_json::from_str(&settings).unwrap_or_default(),
                id: r.get(0)?,
                name: r.get(1)?,
                root: r.get(2)?,
                color: r.get::<_, i64>(3)? as usize,
                perms: serde_json::from_str(&perms).unwrap_or_else(|_| Perms::workspace_default()),
            })
        })
        .unwrap()
        .filter_map(|x| x.ok())
        .collect()
    }
    pub fn add_workspace(&self, name: &str, root: &str, color: usize) -> Workspace {
        let perms = if root.is_empty() { Perms::free_default() } else { Perms::workspace_default() };
        let w = Workspace {
            id: data::new_id(),
            name: name.into(),
            root: root.into(),
            color,
            perms,
            settings: Default::default(),
        };
        let c = self.conn.lock().unwrap();
        // new workspaces go to the end, above the assistant's
        let _ = c.execute("INSERT INTO workspaces(id,name,root,color,perms,created,settings,pos) VALUES(?1,?2,?3,?4,?5,?6,'{}',(SELECT COALESCE(MAX(pos),0)+1 FROM workspaces WHERE id != ?7))",
            params![w.id, w.name, w.root, w.color as i64, serde_json::to_string(&w.perms).unwrap(), data::now(), ASSISTANT_WS]);
        w
    }
    pub fn save_workspace_perms(&self, id: &str, p: &Perms) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute("UPDATE workspaces SET perms=?2 WHERE id=?1", params![id, serde_json::to_string(p).unwrap()]);
    }
    pub fn rename_workspace(&self, id: &str, name: &str) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute("UPDATE workspaces SET name=?2 WHERE id=?1", params![id, name]);
    }
    pub fn save_workspace_settings(&self, id: &str, s: &WsSettings) {
        let c = self.conn.lock().unwrap();
        let _ =
            c.execute("UPDATE workspaces SET settings=?2 WHERE id=?1", params![id, serde_json::to_string(s).unwrap()]);
    }
    pub fn set_workspace_folder(&self, id: &str, root: &str) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute("UPDATE workspaces SET root=?2 WHERE id=?1", params![id, root]);
    }
    /// The sidebar's order, as the ids from top to bottom.
    pub fn order_workspaces(&self, ids: &[String]) {
        let c = self.conn.lock().unwrap();
        for (n, id) in ids.iter().enumerate() {
            let _ = c.execute("UPDATE workspaces SET pos=?2 WHERE id=?1", params![id, n as i64]);
        }
    }
    /// Removing a workspace never destroys chats: they move to the home workspace.
    pub fn remove_workspace(&self, id: &str) {
        if id == HOME_WS || id == ASSISTANT_WS {
            return;
        }
        let c = self.conn.lock().unwrap();
        let _ = c.execute("UPDATE conversations SET ws_id=?2 WHERE ws_id=?1", params![id, HOME_WS]);
        let _ = c.execute("DELETE FROM workspaces WHERE id=?1", params![id]);
        let _ = c.execute("DELETE FROM facts WHERE scope='workspace' AND scope_id=?1", params![id]);
        let _ = c.execute("DELETE FROM chunk_fts WHERE rowid IN (SELECT id FROM chunks WHERE ws_id=?1)", params![id]);
        let _ = c.execute("DELETE FROM chunks WHERE ws_id=?1", params![id]);
        let _ = c.execute("DELETE FROM documents WHERE ws_id=?1", params![id]);
    }

    // ---- conversations --------------------------------------------------
    pub fn conversations(&self) -> Vec<Conversation> {
        let c = self.conn.lock().unwrap();
        let mut st = c
            .prepare(
                "SELECT id,ws_id,title,updated,summary,summarized_upto,pinned FROM conversations ORDER BY updated DESC",
            )
            .unwrap();
        st.query_map([], |r| {
            Ok(Conversation {
                id: r.get(0)?,
                ws_id: r.get(1)?,
                title: r.get(2)?,
                updated: r.get(3)?,
                summary: r.get(4)?,
                summarized_upto: r.get(5)?,
                pinned: r.get(6)?,
            })
        })
        .unwrap()
        .filter_map(|x| x.ok())
        .collect()
    }
    pub fn new_conversation(&self, ws_id: Option<&str>) -> Conversation {
        let cv = Conversation {
            id: data::new_id(),
            ws_id: Some(ws_id.unwrap_or(HOME_WS).into()),
            title: "New Thread".into(),
            updated: data::now(),
            summary: String::new(),
            summarized_upto: 0,
            pinned: false,
        };
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT INTO conversations(id,ws_id,title,created,updated) VALUES(?1,?2,?3,?4,?4)",
            params![cv.id, cv.ws_id, cv.title, cv.updated],
        );
        cv
    }
    pub fn pin_conversation(&self, id: &str, on: bool) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute("UPDATE conversations SET pinned=?2 WHERE id=?1", params![id, on]);
    }
    pub fn rename_conversation(&self, id: &str, title: &str) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute("UPDATE conversations SET title=?2 WHERE id=?1", params![id, title]);
    }
    pub fn move_conversation(&self, id: &str, ws_id: Option<&str>) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute("UPDATE conversations SET ws_id=?2 WHERE id=?1", params![id, ws_id.unwrap_or(HOME_WS)]);
    }
    pub fn delete_conversation(&self, id: &str) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute("DELETE FROM msg_fts WHERE rowid IN (SELECT id FROM messages WHERE conv_id=?1)", params![id]);
        let _ = c.execute("DELETE FROM nemb WHERE id IN (SELECT id FROM messages WHERE conv_id=?1)", params![id]);
        let _ = c.execute("DELETE FROM kv WHERE k IN (SELECT 'stat:'||id FROM messages WHERE conv_id=?1) OR k IN (SELECT 'rc:'||id FROM messages WHERE conv_id=?1) OR k IN (SELECT 'doc:'||id FROM messages WHERE conv_id=?1) OR k IN (SELECT 'src:'||id FROM messages WHERE conv_id=?1) OR k IN (SELECT 'diff:'||id FROM messages WHERE conv_id=?1) OR k IN ('ep:'||?1, 'todos:'||?1, 'plan:'||?1, 'lastdiff:'||?1)", params![id]);
        let _ = c.execute("DELETE FROM messages WHERE conv_id=?1", params![id]);
        let _ = c.execute("DELETE FROM trace WHERE conv_id=?1", params![id]);
        let _ = c.execute("DELETE FROM trace_text WHERE conv_id=?1", params![id]);
        let _ = c.execute("DELETE FROM facts WHERE scope='conversation' AND scope_id=?1", params![id]);
        let _ = c.execute("DELETE FROM conversations WHERE id=?1", params![id]);
    }
    pub fn set_summary(&self, id: &str, summary: &str, upto: i64) {
        let c = self.conn.lock().unwrap();
        let _ = c
            .execute("UPDATE conversations SET summary=?2, summarized_upto=?3 WHERE id=?1", params![id, summary, upto]);
    }

    // ---- messages -------------------------------------------------------
    pub fn messages(&self, conv: &str) -> Vec<Msg> {
        let c = self.conn.lock().unwrap();
        let mut st =
            c.prepare("SELECT id,conv_id,role,content,created FROM messages WHERE conv_id=?1 ORDER BY id").unwrap();
        st.query_map(params![conv], |r| {
            Ok(Msg { id: r.get(0)?, conv_id: r.get(1)?, role: r.get(2)?, content: r.get(3)?, created: r.get(4)? })
        })
        .unwrap()
        .filter_map(|x| x.ok())
        .collect()
    }
    /// A new chat holding this one's messages up to and including `upto`, to try another way from there.
    pub fn branch_conversation(&self, conv: &str, upto: i64) -> Option<Conversation> {
        let from = self.conversations().into_iter().find(|c| c.id == conv)?;
        let new = self.new_conversation(from.ws_id.as_deref());
        self.rename_conversation(&new.id, &format!("{} (branch)", from.title));
        for m in self.messages(conv).into_iter().filter(|m| m.id <= upto) {
            let copy = self.add_message(&new.id, &m.role, &m.content);
            for kind in ["diff", "stat", "rc", "doc", "src", "typed"] {
                if let Some(v) = self.kv_get(&format!("{kind}:{}", m.id)) {
                    self.kv_set(&format!("{kind}:{}", copy.id), &v);
                }
            }
        }
        if let Some(list) = self.kv_get(&format!("todos:{conv}")) {
            self.kv_set(&format!("todos:{}", new.id), &list);
        }
        Some(new)
    }

    pub fn set_message(&self, id: i64, content: &str) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute("UPDATE messages SET content=?2 WHERE id=?1", params![id, content]);
        let _ = c.execute("DELETE FROM msg_fts WHERE rowid=?1", params![id]);
        let _ = c.execute("INSERT INTO msg_fts(rowid,content) VALUES(?1,?2)", params![id, content]);
    }

    pub fn add_message(&self, conv: &str, role: &str, content: &str) -> Msg {
        let now = data::now();
        let emb = memory::to_blob(&memory::embed(content));
        let c = self.conn.lock().unwrap();
        let _ = c.execute(
            "INSERT INTO messages(conv_id,role,content,created,emb) VALUES(?1,?2,?3,?4,?5)",
            params![conv, role, content, now, emb],
        );
        let id = c.last_insert_rowid();
        let _ = c.execute("INSERT INTO msg_fts(rowid,content) VALUES(?1,?2)", params![id, content]);
        let _ = c.execute("UPDATE conversations SET updated=?2 WHERE id=?1", params![conv, now]);
        drop(c);
        crate::neural::wake();
        Msg { id, conv_id: conv.into(), role: role.into(), content: content.into(), created: now }
    }
    /// Remove a message and everything after it in the conversation (rewind / regenerate).
    pub fn delete_from(&self, conv: &str, id: i64) {
        let c = self.conn.lock().unwrap();
        let ids: Vec<i64> = c
            .prepare("SELECT id FROM messages WHERE conv_id=?1 AND id>=?2")
            .and_then(|mut st| {
                st.query_map(params![conv, id], |r| r.get(0)).map(|it| it.filter_map(|x| x.ok()).collect())
            })
            .unwrap_or_default();
        for i in &ids {
            let _ = c.execute("DELETE FROM msg_fts WHERE rowid=?1", params![i]);
            let _ = c.execute("DELETE FROM nemb WHERE id=?1", params![i]);
            let _ = c.execute("DELETE FROM kv WHERE k=?1", params![format!("stat:{i}")]);
            let _ = c.execute("DELETE FROM kv WHERE k=?1", params![format!("typed:{i}")]);
        }
        let _ = c.execute("DELETE FROM messages WHERE conv_id=?1 AND id>=?2", params![conv, id]);
        // flight records of the removed messages go too, with any text only they used
        let _ = c.execute("DELETE FROM trace WHERE conv_id=?1 AND abs(msg_id)>=?2", params![conv, id]);
        let _ = c.execute(
            "DELETE FROM trace_text WHERE conv_id=?1 AND NOT EXISTS (SELECT 1 FROM trace t WHERE t.conv_id=?1 AND instr(t.data, '\"' || trace_text.k || '\"') > 0)",
            params![conv],
        );
        // the rolling summary may mention deleted turns: drop it, it is rebuilt from the log
        let _ = c.execute(
            "UPDATE conversations SET summary='', summarized_upto=0 WHERE id=?1 AND summarized_upto>=?2",
            params![conv, id],
        );
    }
    /// The flight record of a message (of a request that got no reply: minus its id).
    pub fn trace(&self, msg: i64) -> Option<String> {
        self.conn.lock().unwrap().query_row("SELECT data FROM trace WHERE msg_id=?1", params![msg], |r| r.get(0)).ok()
    }
    pub fn set_trace(&self, msg: i64, conv: &str, data: &str) {
        let _ = self.conn.lock().unwrap().execute(
            "INSERT OR REPLACE INTO trace(msg_id,conv_id,data) VALUES(?1,?2,?3)",
            params![msg, conv, data],
        );
    }
    /// The newest reply of a chat that has a record.
    pub fn last_trace(&self, conv: &str) -> Option<(i64, String)> {
        let c = self.conn.lock().unwrap();
        c.query_row(
            "SELECT t.msg_id, t.data FROM trace t JOIN messages m ON m.id=t.msg_id WHERE t.conv_id=?1 AND m.role='assistant' ORDER BY t.msg_id DESC LIMIT 1",
            params![conv],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .ok()
    }
    pub fn trace_text(&self, conv: &str, k: &str) -> Option<String> {
        let c = self.conn.lock().unwrap();
        c.query_row("SELECT text FROM trace_text WHERE conv_id=?1 AND k=?2", params![conv, k], |r| r.get(0)).ok()
    }
    pub fn keep_trace_text(&self, conv: &str, k: &str, text: &str) {
        let _ = self.conn.lock().unwrap().execute(
            "INSERT OR IGNORE INTO trace_text(conv_id,k,text) VALUES(?1,?2,?3)",
            params![conv, k, text],
        );
    }

    pub fn kv_get(&self, k: &str) -> Option<String> {
        self.conn
            .lock()
            .unwrap()
            .query_row("SELECT v FROM kv WHERE k=?1", params![k], |r| r.get(0))
            .optional()
            .ok()
            .flatten()
    }
    pub fn kv_set(&self, k: &str, v: &str) {
        let _ = self.conn.lock().unwrap().execute("INSERT OR REPLACE INTO kv(k,v) VALUES(?1,?2)", params![k, v]);
    }
    pub fn message_count(&self) -> i64 {
        let c = self.conn.lock().unwrap();
        c.query_row("SELECT COUNT(*) FROM messages", [], |r| r.get(0)).unwrap_or(0)
    }

    /// BM25 candidates over a set of conversations (ids already scoped by caller).
    pub fn fts_search(&self, query: &str, conv_ids: &[String], before_id: i64, limit: usize) -> Vec<(i64, f64)> {
        let q = memory::fts_query(query);
        if q.is_empty() || conv_ids.is_empty() {
            return vec![];
        }
        let c = self.conn.lock().unwrap();
        let ph = (0..conv_ids.len()).map(|i| format!("?{}", i + 3)).collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT m.id, bm25(msg_fts) FROM msg_fts JOIN messages m ON m.id=msg_fts.rowid
             WHERE msg_fts MATCH ?1 AND m.conv_id IN ({ph}) AND m.id < ?2 ORDER BY bm25(msg_fts) LIMIT {limit}"
        );
        let mut st = match c.prepare(&sql) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let mut args: Vec<Box<dyn rusqlite::ToSql>> = vec![Box::new(q), Box::new(before_id)];
        for id in conv_ids {
            args.push(Box::new(id.clone()));
        }
        let refs: Vec<&dyn rusqlite::ToSql> = args.iter().map(|b| b.as_ref()).collect();
        st.query_map(refs.as_slice(), |r| Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?)))
            .map(|it| it.filter_map(|x| x.ok()).collect())
            .unwrap_or_default()
    }
    /// All (id, embedding) pairs in scope older than `before_id`, for cosine ranking.
    pub fn embeddings(&self, conv_ids: &[String], before_id: i64) -> Vec<(i64, Vec<f32>)> {
        if conv_ids.is_empty() {
            return vec![];
        }
        let c = self.conn.lock().unwrap();
        let ph = conv_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT id, emb FROM messages WHERE id < ?1 AND role != 'tool' AND emb IS NOT NULL AND conv_id IN ({ph})"
        );
        let mut st = match c.prepare(&sql) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let mut args: Vec<Box<dyn rusqlite::ToSql>> = vec![Box::new(before_id)];
        for id in conv_ids {
            args.push(Box::new(id.clone()));
        }
        let refs: Vec<&dyn rusqlite::ToSql> = args.iter().map(|b| b.as_ref()).collect();
        st.query_map(refs.as_slice(), |r| Ok((r.get::<_, i64>(0)?, memory::from_blob(&r.get::<_, Vec<u8>>(1)?))))
            .map(|it| it.filter_map(|x| x.ok()).collect())
            .unwrap_or_default()
    }
    // ---- semantic (neural) vectors --------------------------------------
    pub fn missing_nemb(&self, limit: usize) -> Vec<(i64, String)> {
        let c = self.conn.lock().unwrap();
        let mut st = match c.prepare("SELECT m.id, m.content FROM messages m LEFT JOIN nemb n ON n.id=m.id WHERE n.id IS NULL AND m.role != 'tool' ORDER BY m.id DESC LIMIT ?1") { Ok(s) => s, Err(_) => return vec![] };
        st.query_map(params![limit as i64], |r| Ok((r.get(0)?, r.get(1)?)))
            .map(|it| it.filter_map(|x| x.ok()).collect())
            .unwrap_or_default()
    }
    pub fn set_nemb(&self, id: i64, v: &[f32]) {
        let _ = self
            .conn
            .lock()
            .unwrap()
            .execute("INSERT OR REPLACE INTO nemb(id,v) VALUES(?1,?2)", params![id, memory::to_blob(v)]);
    }
    pub fn nemb_counts(&self) -> (i64, i64) {
        let c = self.conn.lock().unwrap();
        let done = c.query_row("SELECT COUNT(*) FROM nemb", [], |r| r.get(0)).unwrap_or(0);
        let total = c.query_row("SELECT COUNT(*) FROM messages WHERE role != 'tool'", [], |r| r.get(0)).unwrap_or(0);
        (done, total)
    }
    pub fn nvecs(&self, conv_ids: &[String]) -> Vec<(i64, Vec<f32>)> {
        if conv_ids.is_empty() {
            return vec![];
        }
        let c = self.conn.lock().unwrap();
        let ph = conv_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!("SELECT n.id, n.v FROM nemb n JOIN messages m ON m.id=n.id WHERE m.conv_id IN ({ph})");
        let mut st = match c.prepare(&sql) {
            Ok(s) => s,
            Err(_) => return vec![],
        };
        let refs: Vec<&dyn rusqlite::ToSql> = conv_ids.iter().map(|x| x as &dyn rusqlite::ToSql).collect();
        st.query_map(refs.as_slice(), |r| Ok((r.get::<_, i64>(0)?, memory::from_blob(&r.get::<_, Vec<u8>>(1)?))))
            .map(|it| it.filter_map(|x| x.ok()).collect())
            .unwrap_or_default()
    }
    pub fn message_by_id(&self, id: i64) -> Option<Msg> {
        let c = self.conn.lock().unwrap();
        c.query_row("SELECT id,conv_id,role,content,created FROM messages WHERE id=?1", params![id], |r| {
            Ok(Msg { id: r.get(0)?, conv_id: r.get(1)?, role: r.get(2)?, content: r.get(3)?, created: r.get(4)? })
        })
        .optional()
        .ok()
        .flatten()
    }

    // ---- documents ------------------------------------------------------
    pub(crate) fn db(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.conn.lock().unwrap()
    }

    // ---- facts ----------------------------------------------------------
    pub fn add_fact(&self, scope: &str, scope_id: &str, text: &str) -> bool {
        let c = self.conn.lock().unwrap();
        let dup: Option<i64> = c
            .query_row(
                "SELECT id FROM facts WHERE scope=?1 AND scope_id=?2 AND lower(text)=lower(?3)",
                params![scope, scope_id, text],
                |r| r.get(0),
            )
            .optional()
            .ok()
            .flatten();
        if dup.is_some() {
            return false;
        }
        let emb = memory::to_blob(&memory::embed(text));
        c.execute(
            "INSERT INTO facts(scope,scope_id,text,created,emb) VALUES(?1,?2,?3,?4,?5)",
            params![scope, scope_id, text, data::now(), emb],
        )
        .is_ok()
    }
    pub fn delete_fact(&self, id: i64) {
        let c = self.conn.lock().unwrap();
        let _ = c.execute("DELETE FROM facts WHERE id=?1", params![id]);
    }
    pub fn facts_for(&self, ws: Option<&str>, conv: &str) -> Vec<Fact> {
        let c = self.conn.lock().unwrap();
        let mut st = c.prepare("SELECT id,scope,scope_id,text FROM facts
            WHERE scope='global' OR (scope='workspace' AND scope_id=?1) OR (scope='conversation' AND scope_id=?2) ORDER BY id").unwrap();
        st.query_map(params![ws.unwrap_or(""), conv], |r| {
            Ok(Fact { id: r.get(0)?, scope: r.get(1)?, scope_id: r.get(2)?, text: r.get(3)? })
        })
        .unwrap()
        .filter_map(|x| x.ok())
        .collect()
    }
    pub fn all_facts(&self) -> Vec<Fact> {
        let c = self.conn.lock().unwrap();
        let mut st = c.prepare("SELECT id,scope,scope_id,text FROM facts ORDER BY id DESC").unwrap();
        st.query_map([], |r| Ok(Fact { id: r.get(0)?, scope: r.get(1)?, scope_id: r.get(2)?, text: r.get(3)? }))
            .unwrap()
            .filter_map(|x| x.ok())
            .collect()
    }

    // ---- skills ---------------------------------------------------------
    pub fn skills(&self) -> Vec<Skill> {
        let c = self.conn.lock().unwrap();
        let mut st = c
            .prepare("SELECT id,name,description,instructions,scope,source,uses,enabled FROM skills ORDER BY name")
            .unwrap();
        st.query_map([], |r| {
            Ok(Skill {
                id: r.get(0)?,
                name: r.get(1)?,
                description: r.get(2)?,
                instructions: r.get(3)?,
                scope: r.get(4)?,
                source: r.get(5)?,
                uses: r.get(6)?,
                enabled: r.get::<_, i64>(7)? != 0,
            })
        })
        .unwrap()
        .filter_map(|x| x.ok())
        .collect()
    }
    /// Insert or update by (case-insensitive) name. Returns true when it replaced an existing skill.
    pub fn upsert_skill(&self, name: &str, description: &str, instructions: &str, scope: &str, source: &str) -> bool {
        let emb = memory::to_blob(&memory::embed(&format!("{name} {description} {instructions}")));
        let c = self.conn.lock().unwrap();
        let ex: Option<String> = c
            .query_row("SELECT id FROM skills WHERE lower(name)=lower(?1)", params![name], |r| r.get(0))
            .optional()
            .ok()
            .flatten();
        match ex {
            Some(id) => {
                let _ = c.execute(
                    "UPDATE skills SET description=?2, instructions=?3, scope=?4, emb=?5 WHERE id=?1",
                    params![id, description, instructions, scope, emb],
                );
                true
            }
            None => {
                let _ = c.execute("INSERT INTO skills(id,name,description,instructions,scope,source,created,emb) VALUES(?1,?2,?3,?4,?5,?6,?7,?8)", params![data::new_id(), name, description, instructions, scope, source, data::now(), emb]);
                false
            }
        }
    }
    pub fn delete_skill(&self, id: &str) {
        let _ = self.conn.lock().unwrap().execute("DELETE FROM skills WHERE id=?1", params![id]);
    }
    pub fn set_skill_enabled(&self, id: &str, on: bool) {
        let _ = self.conn.lock().unwrap().execute("UPDATE skills SET enabled=?2 WHERE id=?1", params![id, on as i64]);
    }
    pub fn bump_skill(&self, name: &str) {
        let _ = self
            .conn
            .lock()
            .unwrap()
            .execute("UPDATE skills SET uses=uses+1 WHERE lower(name)=lower(?1)", params![name]);
    }
    // ---- MCP servers ----------------------------------------------------
    pub fn mcp_servers(&self) -> Vec<McpServer> {
        let c = self.conn.lock().unwrap();
        let mut st =
            c.prepare("SELECT id,name,transport,command,args,env,url,enabled FROM mcp_servers ORDER BY name").unwrap();
        st.query_map([], |r| {
            Ok(McpServer {
                id: r.get(0)?,
                name: r.get(1)?,
                transport: r.get(2)?,
                command: r.get(3)?,
                args: crate::secret::open(&r.get::<_, String>(4)?),
                env: crate::secret::open(&r.get::<_, String>(5)?),
                url: crate::secret::open(&r.get::<_, String>(6)?),
                enabled: r.get::<_, i64>(7)? != 0,
            })
        })
        .unwrap()
        .filter_map(|x| x.ok())
        .collect()
    }
    pub fn save_mcp(&self, s: &McpServer) {
        let _ = self.conn.lock().unwrap().execute(
            "INSERT OR REPLACE INTO mcp_servers VALUES(?1,?2,?3,?4,?5,?6,?7,?8)",
            params![
                s.id,
                s.name,
                s.transport,
                s.command,
                crate::secret::seal(&s.args),
                crate::secret::seal(&s.env),
                crate::secret::seal(&s.url),
                s.enabled as i64
            ],
        );
    }
    /// Encrypt what an earlier version stored in the clear, and drop the old copies from the file.
    pub fn seal_secrets(&self) {
        let plain = {
            let c = self.conn.lock().unwrap();
            let count = |sql: &str| c.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap_or(0);
            let servers = count(
                "SELECT count(*) FROM mcp_servers WHERE (args<>'' AND args NOT LIKE 'enc:%') \
                 OR (env<>'' AND env NOT LIKE 'enc:%') OR (url<>'' AND url NOT LIKE 'enc:%')",
            );
            // a "key" that is neither empty nor encrypted
            let settings = c
                .query_row("SELECT v FROM kv WHERE k='settings'", [], |r| r.get::<_, String>(0))
                .ok()
                .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
                .is_some_and(|v| {
                    let endpoints = v["endpoints"].as_array().into_iter().flatten().map(|e| &e["key"]);
                    endpoints
                        .chain([&v["api"]["key"]])
                        .any(|k| k.as_str().is_some_and(|k| !crate::secret::is_sealed(k)))
                });
            (servers > 0, settings)
        };
        if plain.0 {
            self.mcp_servers().iter().for_each(|s| self.save_mcp(s));
        }
        if plain.1 {
            self.save_settings(&self.settings());
        }
        if plain.0 || plain.1 {
            let _ = self.conn.lock().unwrap().execute_batch("VACUUM; PRAGMA wal_checkpoint(TRUNCATE);");
        }
    }

    pub fn delete_mcp(&self, id: &str) {
        let _ = self.conn.lock().unwrap().execute("DELETE FROM mcp_servers WHERE id=?1", params![id]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_chats_move_into_the_home_workspace_and_stay_on_removal() {
        let db = std::env::temp_dir().join(format!("np-store-{}.db", data::new_id()));
        let s = Store::open_at(&db).unwrap();
        let ids: Vec<String> = s.workspaces().into_iter().map(|w| w.id).collect();
        assert_eq!(ids, [HOME_WS, ASSISTANT_WS]);
        let w = s.add_workspace("Research", "", 1);
        assert!(!w.has_folder() && !w.perms.shell, "a workspace without a folder gets no file or shell tools");
        let c = s.new_conversation(Some(&w.id));
        assert_eq!(s.workspaces()[1].name, "Research");
        s.remove_workspace(&w.id);
        s.remove_workspace(HOME_WS);
        assert_eq!(s.workspaces().len(), 2);
        assert_eq!(s.conversations().iter().find(|x| x.id == c.id).unwrap().ws_id.as_deref(), Some(HOME_WS));
        drop(s);
        for end in ["", "-wal", "-shm"] {
            let _ = std::fs::remove_file(format!("{}{end}", db.display()));
        }
    }

    #[test]
    fn secrets_saved_in_the_clear_are_encrypted() {
        let db = std::env::temp_dir().join(format!("np-seal-{}.db", data::new_id()));
        let store = Store::open_at(&db).unwrap();
        {
            let c = store.conn.lock().unwrap();
            c.execute("INSERT INTO mcp_servers VALUES('1','s','stdio','x','','TOKEN=plain-env-secret','',1)", [])
                .unwrap();
            let old = r#"{"endpoints":[{"id":"e","key":"plain-api-secret"}]}"#;
            c.execute("INSERT OR REPLACE INTO kv(k,v) VALUES('settings',?1)", params![old]).unwrap();
        }
        store.seal_secrets();
        assert_eq!(store.mcp_servers()[0].env, "TOKEN=plain-env-secret");
        assert_eq!(store.settings().endpoints[0].key, "plain-api-secret");
        let on_disk = std::fs::read(&db).unwrap();
        for secret in ["plain-env-secret", "plain-api-secret"] {
            assert!(!on_disk.windows(secret.len()).any(|w| w == secret.as_bytes()), "{secret} is still in the file");
        }
        drop(store);
        let _ = std::fs::remove_file(&db);
    }
}
