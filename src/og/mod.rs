//! Open Generation, built in: the studios, their engines and the models they run. It keeps its
//! data where the standalone app did, so models, results and settings carry straight over.
pub mod apiserver;
pub mod app;
mod catalog;
pub mod data;
mod engines;
mod fetch;
mod ffmpeg;
pub mod hardware;
mod hf;
mod hftoken;
mod icons;
pub mod media;
mod models;
mod progress;
mod secret;
pub mod store;
mod theme;
mod update;
pub mod viewers;

/// Engines left running by a run that died. A standalone Open Generation that is still open owns
/// its engines, so then they are left alone.
pub fn sweep_strays() {
    let mut sys = sysinfo::System::new();
    sys.refresh_processes(sysinfo::ProcessesToUpdate::All, true);
    let standalone = sys.processes().values().any(|p| {
        p.name().to_string_lossy().trim_end_matches(".exe").eq_ignore_ascii_case("opengeneration")
    });
    if standalone {
        return;
    }
    let ours = data::runtime_dir().to_string_lossy().replace('\\', "/").to_lowercase() + "/";
    sys.refresh_processes_specifics(
        sysinfo::ProcessesToUpdate::All,
        true,
        sysinfo::ProcessRefreshKind::new().with_exe(sysinfo::UpdateKind::Always),
    );
    for (pid, p) in sys.processes() {
        let exe = p.exe().map(|e| e.to_string_lossy().replace('\\', "/").to_lowercase());
        if pid.as_u32() != std::process::id() && exe.is_some_and(|e| e.starts_with(&ours)) {
            p.kill();
        }
    }
}

/// Whether any model is installed, without creating anything for someone who never used a studio.
pub fn has_models() -> bool {
    data::home().join("db").join("opengeneration.db").is_file()
        && store::Store::open().is_ok_and(|s| !s.list_models(None).is_empty())
}
