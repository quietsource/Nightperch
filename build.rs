fn main() {
    println!("cargo:rerun-if-changed=assets/nightperch.rc");
    println!("cargo:rerun-if-changed=assets/nightperch.ico");
    println!("cargo:rerun-if-changed=assets/nightperch-tray.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").map(|o| o == "windows").unwrap_or(false) {
        // the file details carry the package's own version, and the icons are found from where the copy lands
        let var = |k: &str| std::env::var(k).unwrap_or_default();
        let version = var("CARGO_PKG_VERSION");
        let assets = format!("{}/assets", var("CARGO_MANIFEST_DIR").replace('\\', "/"));
        let rc = std::fs::read_to_string("assets/nightperch.rc")
            .expect("assets/nightperch.rc")
            .replace("@VERSION@", &version)
            .replace("@COMMAS@", &version.replace('.', ","))
            .replace("\"nightperch", &format!("\"{assets}/nightperch"));
        let out = format!("{}/nightperch.rc", var("OUT_DIR"));
        std::fs::write(&out, rc).expect("writing the resource script");
        embed_resource::compile(out, embed_resource::NONE);
    }
}
