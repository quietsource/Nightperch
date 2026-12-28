//! Nightperch for Android. The parts that are the same as on the desktop are the desktop's own
//! files, compiled in; what is here is the phone's interface, its tools and the way to Android.

#[path = "../../src/calls.rs"]
#[allow(dead_code)]
mod calls;
#[path = "../../src/extract.rs"]
#[allow(dead_code)]
mod extract;
#[path = "../../src/fetch.rs"]
#[allow(dead_code)]
mod fetch;
#[path = "../../src/hftoken.rs"]
#[allow(dead_code)]
mod hftoken;
#[path = "../../src/icons.rs"]
#[allow(dead_code)]
mod icons;
#[path = "../../src/llm.rs"]
#[allow(dead_code)]
mod llm;
#[path = "../../src/schedule.rs"]
#[allow(dead_code)]
mod schedule;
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

#[cfg(target_os = "android")]
#[no_mangle]
fn android_main(app: iced_android::AndroidApp) {
    iced_android::init(app);
    if let Err(e) = app::run() {
        log::error!("the interface stopped: {e}");
    }
}
