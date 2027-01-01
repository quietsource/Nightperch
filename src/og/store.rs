//! SQLite persistence: settings, user-installed models, and generation gallery.
//! Hugging Face tokens are NEVER stored here.
use crate::og::data;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Seconds to wait after the queue empties before unloading GPU engine processes (0 = immediate).
    pub idle_unload_secs: u64,
    /// Headroom reserved for OS/compositor when estimating GPU fit (MB).
    pub vram_reserve_mb: u64,
    /// Loopback-only local API (off by default).
    pub api_enabled: bool,
    pub api_port: u16,
    #[serde(with = "crate::og::secret::field")]
    pub api_key: String,
    /// Last selected model IDs per studio (never pre-seeded).
    pub last_image_model: String,
    pub last_speech_model: String,
    pub last_music_model: String,
    pub last_sfx_model: String,
    pub last_video_model: String,
    pub last_3d_model: String,
    /// Where each studio saves its results; empty means the default under Documents.
    pub out_image: String,
    pub out_audio: String,
    pub out_video: String,
    pub out_3d: String,
}

impl Settings {
    pub fn output_dir(&self, kind: &str) -> PathBuf {
        let (chosen, name) = match kind {
            "image" => (&self.out_image, "Images"),
            "audio" => (&self.out_audio, "Audio"),
            "video" => (&self.out_video, "Video"),
            _ => (&self.out_3d, "3d"),
        };
        let dir = if chosen.is_empty() { data::default_output_dir(name) } else { PathBuf::from(chosen) };
        // a drive that has gone away must not lose the result
        if std::fs::create_dir_all(&dir).is_ok() { dir } else { data::gallery_dir(kind) }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            idle_unload_secs: 30,
            vram_reserve_mb: 1536,
            api_enabled: false,
            api_port: 11510,
            api_key: String::new(),
            last_image_model: String::new(),
            last_speech_model: String::new(),
            last_music_model: String::new(),
            last_sfx_model: String::new(),
            last_video_model: String::new(),
            last_3d_model: String::new(),
            out_image: String::new(),
            out_audio: String::new(),
            out_video: String::new(),
            out_3d: String::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InstalledModel {
    pub id: String,
    pub name: String,
    pub kind: String,
    /// Execution engine: "sd_cpp", "diffusers", "acestep_cpp", "sherpa_onnx", "audio_py", "mesh_py".
    #[serde(default = "default_engine")]
    pub engine: String,
    pub repo_id: String,
    pub file_path: String,
    pub vae_path: String,
    pub t5xxl_path: String,
    pub clip_l_path: String,
    #[serde(default)]
    pub llm_path: String,
    pub size_bytes: u64,
    /// Passive repo metadata (never blocks use).
    pub license: String,
    pub added_at: i64,
}

fn default_engine() -> String {
    "sd_cpp".into()
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GalleryItem {
    pub id: String,
    pub kind: String,
    pub prompt: String,
    pub negative_prompt: String,
    pub model_id: String,
    pub model_name: String,
    pub seed: i64,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f32,
    pub file_path: String,
    pub extra_json: String,
    pub created_at: i64,
}

pub struct Store {
    conn: Connection,
}

impl Store {
    pub fn open() -> Result<Self, String> {
        Self::open_at(data::db_path())
    }

    pub fn open_at(path: PathBuf) -> Result<Self, String> {
        if let Some(p) = path.parent() {
            let _ = std::fs::create_dir_all(p);
        }
        let conn = Connection::open(path).map_err(|e| e.to_string())?;
        let _ = conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;");
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                engine TEXT NOT NULL DEFAULT 'sd_cpp',
                repo_id TEXT NOT NULL,
                file_path TEXT NOT NULL,
                vae_path TEXT NOT NULL DEFAULT '',
                t5xxl_path TEXT NOT NULL DEFAULT '',
                clip_l_path TEXT NOT NULL DEFAULT '',
                llm_path TEXT NOT NULL DEFAULT '',
                size_bytes INTEGER NOT NULL DEFAULT 0,
                license TEXT NOT NULL DEFAULT '',
                added_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gallery (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                prompt TEXT NOT NULL,
                negative_prompt TEXT NOT NULL DEFAULT '',
                model_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                seed INTEGER NOT NULL,
                width INTEGER NOT NULL DEFAULT 0,
                height INTEGER NOT NULL DEFAULT 0,
                steps INTEGER NOT NULL DEFAULT 0,
                cfg REAL NOT NULL DEFAULT 0,
                file_path TEXT NOT NULL,
                extra_json TEXT NOT NULL DEFAULT '{}',
                created_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_gallery_created ON gallery(created_at DESC);",
        )
        .map_err(|e| e.to_string())?;
        let _ = conn.execute("ALTER TABLE models ADD COLUMN engine TEXT NOT NULL DEFAULT 'sd_cpp'", []);
        let _ = conn.execute("ALTER TABLE models ADD COLUMN llm_path TEXT NOT NULL DEFAULT ''", []);
        Ok(Self { conn })
    }

    pub fn load_settings(&self) -> Settings {
        let res: Result<String, _> =
            self.conn.query_row("SELECT value FROM settings WHERE key='app'", [], |r| r.get(0));
        res.ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
    }

    pub fn save_settings(&self, s: &Settings) {
        if let Ok(json) = serde_json::to_string(s) {
            let _ = self.conn.execute(
                "INSERT INTO settings(key,value) VALUES('app',?1) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                params![json],
            );
        }
    }

    pub fn list_models(&self, kind: Option<&str>) -> Vec<InstalledModel> {
        let (sql, has_kind) = match kind {
            Some(_) => (
                "SELECT id,name,kind,engine,repo_id,file_path,vae_path,t5xxl_path,clip_l_path,llm_path,size_bytes,license,added_at FROM models WHERE kind=?1 ORDER BY added_at DESC",
                true,
            ),
            None => (
                "SELECT id,name,kind,engine,repo_id,file_path,vae_path,t5xxl_path,clip_l_path,llm_path,size_bytes,license,added_at FROM models ORDER BY added_at DESC",
                false,
            ),
        };
        let Ok(mut stmt) = self.conn.prepare(sql) else { return vec![] };
        let map_row = |r: &rusqlite::Row| {
            Ok(InstalledModel {
                id: r.get(0)?,
                name: r.get(1)?,
                kind: r.get(2)?,
                engine: r.get(3)?,
                repo_id: r.get(4)?,
                file_path: r.get(5)?,
                vae_path: r.get(6)?,
                t5xxl_path: r.get(7)?,
                clip_l_path: r.get(8)?,
                llm_path: r.get(9)?,
                size_bytes: r.get::<_, i64>(10)? as u64,
                license: r.get(11)?,
                added_at: r.get(12)?,
            })
        };
        let rows = if has_kind {
            stmt.query_map(params![kind.unwrap()], map_row)
        } else {
            stmt.query_map([], map_row)
        };
        rows.ok().map(|it| it.filter_map(Result::ok).collect()).unwrap_or_default()
    }

    pub fn add_model(&self, m: &InstalledModel) {
        let _ = self.conn.execute(
            "INSERT OR REPLACE INTO models(id,name,kind,engine,repo_id,file_path,vae_path,t5xxl_path,clip_l_path,llm_path,size_bytes,license,added_at)
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)",
            params![
                m.id,
                m.name,
                m.kind,
                m.engine,
                m.repo_id,
                m.file_path,
                m.vae_path,
                m.t5xxl_path,
                m.clip_l_path,
                m.llm_path,
                m.size_bytes as i64,
                m.license,
                m.added_at
            ],
        );
    }

    pub fn update_model_companions(&self, id: &str, vae: &str, t5: &str, clip: &str, llm: &str) {
        let _ = self.conn.execute(
            "UPDATE models SET vae_path=?2, t5xxl_path=?3, clip_l_path=?4, llm_path=?5 WHERE id=?1",
            params![id, vae, t5, clip, llm],
        );
    }

    pub fn delete_model(&self, id: &str) {
        let _ = self.conn.execute("DELETE FROM models WHERE id=?1", params![id]);
    }

    pub fn add_gallery_item(&self, g: &GalleryItem) {
        let _ = self.conn.execute(
            "INSERT OR REPLACE INTO gallery(id,kind,prompt,negative_prompt,model_id,model_name,seed,width,height,steps,cfg,file_path,extra_json,created_at)
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
            params![
                g.id,
                g.kind,
                g.prompt,
                g.negative_prompt,
                g.model_id,
                g.model_name,
                g.seed,
                g.width,
                g.height,
                g.steps,
                g.cfg,
                g.file_path,
                g.extra_json,
                g.created_at
            ],
        );
    }

    pub fn list_gallery(&self, kind: Option<&str>) -> Vec<GalleryItem> {
        let (sql, has_kind) = match kind {
            Some(_) => (
                "SELECT id,kind,prompt,negative_prompt,model_id,model_name,seed,width,height,steps,cfg,file_path,extra_json,created_at FROM gallery WHERE kind=?1 ORDER BY created_at DESC LIMIT 500",
                true,
            ),
            None => (
                "SELECT id,kind,prompt,negative_prompt,model_id,model_name,seed,width,height,steps,cfg,file_path,extra_json,created_at FROM gallery ORDER BY created_at DESC LIMIT 500",
                false,
            ),
        };
        let Ok(mut stmt) = self.conn.prepare(sql) else { return vec![] };
        let map_row = |r: &rusqlite::Row| {
            Ok(GalleryItem {
                id: r.get(0)?,
                kind: r.get(1)?,
                prompt: r.get(2)?,
                negative_prompt: r.get(3)?,
                model_id: r.get(4)?,
                model_name: r.get(5)?,
                seed: r.get(6)?,
                width: r.get(7)?,
                height: r.get(8)?,
                steps: r.get(9)?,
                cfg: r.get(10)?,
                file_path: r.get(11)?,
                extra_json: r.get(12)?,
                created_at: r.get(13)?,
            })
        };
        let rows = if has_kind {
            stmt.query_map(params![kind.unwrap()], map_row)
        } else {
            stmt.query_map([], map_row)
        };
        rows.ok().map(|it| it.filter_map(Result::ok).collect()).unwrap_or_default()
    }

    pub fn delete_gallery_item(&self, id: &str) {
        let _ = self.conn.execute("DELETE FROM gallery WHERE id=?1", params![id]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_round_trips_settings_models_and_gallery() {
        let p = std::env::temp_dir().join(format!("og-store-{}.db", data::new_id()));
        let s = Store::open_at(p.clone()).unwrap();
        let mut cfg = s.load_settings();
        assert_eq!(cfg.idle_unload_secs, 30);
        assert_eq!(cfg.api_port, 11510);
        assert!(!cfg.api_enabled);
        cfg.api_key = "og-secret-test".into();
        s.save_settings(&cfg);
        assert_eq!(s.load_settings().api_key, "og-secret-test");

        let m = InstalledModel {
            id: "m1".into(),
            name: "test.gguf".into(),
            kind: "image".into(),
            engine: "sd_cpp".into(),
            repo_id: "user/repo".into(),
            file_path: "C:/models/test.gguf".into(),
            vae_path: String::new(),
            t5xxl_path: String::new(),
            clip_l_path: String::new(),
            llm_path: String::new(),
            size_bytes: 1234,
            license: "apache-2.0".into(),
            added_at: 1,
        };
        s.add_model(&m);
        assert_eq!(s.list_models(Some("image")).len(), 1);

        let g = GalleryItem {
            id: "g1".into(),
            kind: "image".into(),
            prompt: "a lighthouse at night".into(),
            negative_prompt: String::new(),
            model_id: "m1".into(),
            model_name: "test.gguf".into(),
            seed: 42,
            width: 1024,
            height: 1024,
            steps: 8,
            cfg: 1.0,
            file_path: "C:/gallery/g1.png".into(),
            extra_json: "{}".into(),
            created_at: 1,
        };
        s.add_gallery_item(&g);
        assert_eq!(s.list_gallery(Some("image"))[0].seed, 42);
        drop(s);
        let _ = std::fs::remove_file(p);
    }
}
