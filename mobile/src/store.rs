//! Everything the app remembers, in one SQLite file.
use crate::data::{new_id, now};
use crate::llm::Endpoint;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum Approvals {
    /// just do it
    #[default]
    Never,
    /// ask before what reaches other people or other apps
    Risky,
    /// ask before anything that changes or sends something
    Always,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub endpoints: Vec<Endpoint>,
    /// "" for the model on this phone, else the id of an endpoint
    pub provider: String,
    pub remote_model: String,
    /// file name under models/
    pub local_model: String,
    pub window: u32,
    /// let the model on this phone reason at length before it answers
    pub reasoning: bool,
    pub threads: u32,
    /// how much is asked before the assistant acts
    pub approvals: Approvals,
    pub web: bool,
    pub device: bool,
    pub screen_control: bool,
    /// give the assistant a picture of the screen when it is called
    pub see_screen: bool,
    /// the assistant starts listening as soon as it opens
    pub auto_listen: bool,
    pub speak_replies: bool,
    pub user_name: String,
    pub instructions: String,
    /// where Nightperch on the PC answers, as "host:port": the home network first, then Tailscale
    pub pc_addresses: Vec<String>,
    #[serde(with = "crate::secret::field")]
    pub pc_key: String,
    /// the list of chats beside the page on a wide screen was put away
    pub side_hidden: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            endpoints: vec![],
            provider: String::new(),
            remote_model: String::new(),
            local_model: String::new(),
            window: 8192,
            reasoning: true,
            threads: 0,
            approvals: Approvals::Never,
            web: true,
            device: true,
            screen_control: false,
            see_screen: true,
            auto_listen: false,
            speak_replies: false,
            user_name: String::new(),
            instructions: String::new(),
            pc_addresses: vec![],
            pc_key: String::new(),
            side_hidden: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Conv {
    pub id: String,
    pub title: String,
    pub updated: i64,
}

#[derive(Clone, Debug)]
pub struct Msg {
    pub role: String,
    pub content: String,
    /// tokens a second, for a reply whose server said
    pub speed: Option<f64>,
}

pub struct Store(Mutex<Connection>);

impl Store {
    pub fn open(path: &std::path::Path) -> rusqlite::Result<Store> {
        let c = Connection::open(path)?;
        c.busy_timeout(std::time::Duration::from_secs(5))?;
        c.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
             CREATE TABLE IF NOT EXISTS items(kind TEXT, id TEXT PRIMARY KEY, ws TEXT, name TEXT, text TEXT, extra TEXT, created INTEGER);
             CREATE TABLE IF NOT EXISTS convs(id TEXT PRIMARY KEY, ws TEXT, title TEXT, updated INTEGER);
             CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, conv TEXT, role TEXT, content TEXT, created INTEGER);
             CREATE INDEX IF NOT EXISTS messages_conv ON messages(conv, id);",
        )?;
        // added after the first version: fails harmlessly where it is already there
        let _ = c.execute("ALTER TABLE messages ADD COLUMN speed REAL", []);
        Ok(Store(Mutex::new(c)))
    }

    fn db(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn settings(&self) -> Settings {
        self.db()
            .query_row("SELECT v FROM kv WHERE k='settings'", [], |r| r.get::<_, String>(0))
            .optional()
            .ok()
            .flatten()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save_settings(&self, s: &Settings) {
        let text = serde_json::to_string(s).unwrap_or_default();
        let _ = self.db().execute("INSERT OR REPLACE INTO kv VALUES('settings',?1)", params![text]);
    }

    pub fn new_conv(&self) -> String {
        let id = new_id();
        let _ = self.db().execute("INSERT INTO convs VALUES(?1,'main','New chat',?2)", params![id, now()]);
        id
    }

    pub fn convs(&self, search: &str) -> Vec<Conv> {
        let c = self.db();
        let like = format!("%{search}%");
        let Ok(mut st) = c.prepare(
            "SELECT id,title,updated FROM convs WHERE title LIKE ?1 OR EXISTS
             (SELECT 1 FROM messages WHERE conv=convs.id AND content LIKE ?1) ORDER BY updated DESC LIMIT 200",
        ) else {
            return vec![];
        };
        st.query_map(params![like], |r| Ok(Conv { id: r.get(0)?, title: r.get(1)?, updated: r.get(2)? }))
            .map(|rows| rows.filter_map(Result::ok).collect())
            .unwrap_or_default()
    }

    pub fn delete_conv(&self, id: &str) {
        let c = self.db();
        let _ = c.execute("DELETE FROM messages WHERE conv=?1", params![id]);
        let _ = c.execute("DELETE FROM convs WHERE id=?1", params![id]);
    }

    pub fn add(&self, conv: &str, role: &str, content: &str) {
        let c = self.db();
        let _ = c.execute(
            "INSERT INTO messages(conv,role,content,created) VALUES(?1,?2,?3,?4)",
            params![conv, role, content, now()],
        );
        let _ = c.execute("UPDATE convs SET updated=?2 WHERE id=?1", params![conv, now()]);
        if role == "user" {
            let title: String = crate::attach::blind(content).split_whitespace().collect::<Vec<_>>().join(" ");
            let title: String = title.chars().take(48).collect();
            let _ = c.execute("UPDATE convs SET title=?2 WHERE id=?1 AND title='New chat'", params![conv, title]);
        }
    }

    /// Note how fast the newest reply was written.
    pub fn set_speed(&self, conv: &str, speed: f64) {
        let _ = self.db().execute(
            "UPDATE messages SET speed=?2 WHERE id=(SELECT max(id) FROM messages WHERE conv=?1 AND role='assistant')",
            params![conv, speed],
        );
    }

    pub fn messages(&self, conv: &str) -> Vec<Msg> {
        let c = self.db();
        let Ok(mut st) = c.prepare("SELECT role,content,speed FROM messages WHERE conv=?1 ORDER BY id") else {
            return vec![];
        };
        st.query_map(params![conv], |r| Ok(Msg { role: r.get(0)?, content: r.get(1)?, speed: r.get(2)? }))
            .map(|rows| rows.filter_map(Result::ok).collect())
            .unwrap_or_default()
    }

    /// Drop the last reply (and what led to it after the last thing the person said), to try again.
    pub fn rewind_to_user(&self, conv: &str) {
        let _ = self.db().execute(
            "DELETE FROM messages WHERE conv=?1 AND id >
             (SELECT max(id) FROM messages WHERE conv=?1 AND role='user')",
            params![conv],
        );
    }

    // ---- what it remembers about the person ----

    pub fn remember(&self, fact: &str) {
        let _ = self.db().execute(
            "INSERT INTO items VALUES('memory',?1,'','',?2,'',?3)",
            params![new_id(), fact, now()],
        );
    }

    /// Each fact with its id, newest first.
    pub fn memories(&self) -> Vec<(String, String)> {
        let c = self.db();
        let Ok(mut st) = c.prepare("SELECT id,text FROM items WHERE kind='memory' ORDER BY created DESC") else {
            return vec![];
        };
        st.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .map(|rows| rows.filter_map(Result::ok).collect())
            .unwrap_or_default()
    }

    pub fn forget(&self, id: &str) {
        let _ = self.db().execute("DELETE FROM items WHERE kind='memory' AND id=?1", params![id]);
    }
}
