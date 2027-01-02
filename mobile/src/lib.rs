//! Nightperch for Android. The parts that are the same as on the desktop are the desktop's own
//! files, compiled in; what is here is the phone's interface, its tools and the way to Android.

#[path = "../../src/calls.rs"]
#[allow(dead_code)]
mod calls;
#[path = "../../src/fetch.rs"]
#[allow(dead_code)]
mod fetch;
#[path = "../../src/icons.rs"]
#[allow(dead_code)]
mod icons;
#[path = "../../src/llm.rs"]
#[allow(dead_code)]
mod llm;
#[path = "../../src/secret.rs"]
#[allow(dead_code)]
mod secret;
#[path = "../../src/theme.rs"]
#[allow(dead_code)]
mod theme;

mod agent;
mod app;
mod bridge;
mod catalog;
mod core;
mod local;
mod pc;
mod store;
mod tools;

// what the shared files expect to find beside them
mod attach;
mod data;
mod download;
mod engine {
    /// The provider id of the desktop's built-in engine.
    pub const ENGINE_ID: &str = "engine";
}
mod gguf {
    pub fn chat_template(_: &std::path::Path) -> Option<String> {
        None
    }
}
mod runtime {
    /// The key the on-device server is started with; new each run.
    pub fn api_key() -> &'static str {
        static KEY: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| uuid::Uuid::new_v4().simple().to_string());
        &KEY
    }
}

/// Where a failure is written down, to be shown the next time the app opens.
pub(crate) fn crash_file() -> std::path::PathBuf {
    data::home().join("crash.txt")
}

#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(app: iced_android::AndroidApp) {
    use std::sync::atomic::{AtomicBool, Ordering};
    // The interface can be started only once in a process, and the assistant's services keep
    // the process alive after the interface is gone. A second start would fail every time the
    // app is opened, so the process is ended instead and the next start is a fresh one.
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::SeqCst) {
        end();
    }
    let interface = std::thread::current().id();
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |what| {
        let thread = if std::thread::current().id() == interface { "interface" } else { "background" };
        let report = format!(
            "Nightperch {} ({thread} thread)\n{what}\n\n{}",
            env!("CARGO_PKG_VERSION"),
            std::backtrace::Backtrace::force_capture()
        );
        let _ = std::fs::write(crash_file(), report);
        before(what);
    }));
    iced_android::init(app);
    match std::panic::catch_unwind(app::run) {
        Ok(Err(e)) => {
            let _ = std::fs::write(crash_file(), format!("the interface stopped: {e}"));
        }
        Ok(Ok(())) => {}
        Err(_) => log::error!("the interface failed"),
    }
    end();
}

/// Leave at once: a process without its interface would only sit there unusable.
#[cfg(target_os = "android")]
fn end() -> ! {
    extern "C" {
        fn _exit(status: i32) -> !;
    }
    local::stop();
    unsafe { _exit(0) }
}
