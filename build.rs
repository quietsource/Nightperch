fn main() {
    println!("cargo:rerun-if-changed=assets/nightperch.rc");
    println!("cargo:rerun-if-changed=assets/nightperch.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").map(|o| o == "windows").unwrap_or(false) {
        let _ = embed_resource::compile("assets/nightperch.rc", embed_resource::NONE);
    }
}
