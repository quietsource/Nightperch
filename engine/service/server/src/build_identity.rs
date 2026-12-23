//! The service executable's build identity: target, toolchain and engine build.

use perchcore_engine::worker::protocol::EngineBuild;
use perchcore_service_contracts::bootstrap_protocol::{API_VERSION, IcnBinaryIdentity};

pub const TARGET: &str = env!("SERVICE_BUILD_TARGET");
pub const PROFILE: &str = env!("SERVICE_BUILD_PROFILE");
pub const RUSTC_VERSION: &str = env!("SERVICE_RUSTC_VERSION");

pub fn identity() -> IcnBinaryIdentity {
    IcnBinaryIdentity {
        version: env!("CARGO_PKG_VERSION").to_owned(),
        api_version: API_VERSION,
        native_build: native_build(),
        capabilities: [
            "hardware",
            "model_catalog",
            "model_installed",
            "model_assessment",
            "model_downloads",
            "model_residency",
            "chat_streaming",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect(),
        target: TARGET.to_owned(),
        profile: PROFILE.to_owned(),
        rustc: RUSTC_VERSION.to_owned(),
    }
}

/// The engine build identity: engine version plus the digest of the engine sources, which
/// includes the native kernel bundle.
pub fn native_build() -> String {
    EngineBuild::current().0
}
