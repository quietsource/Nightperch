//! Image export helper (PNG / JPEG / WebP).
use std::path::Path;

pub fn export_image(src: &Path, dst: &Path) -> Result<(), String> {
    let img = image::open(src).map_err(|e| format!("Failed to open image: {e}"))?;
    let ext = dst.extension().and_then(|s| s.to_str()).unwrap_or("png").to_lowercase();
    let format = match ext.as_str() {
        "jpg" | "jpeg" => image::ImageFormat::Jpeg,
        "webp" => image::ImageFormat::WebP,
        _ => image::ImageFormat::Png,
    };
    img.save_with_format(dst, format).map_err(|e| format!("Failed to export image: {e}"))
}
