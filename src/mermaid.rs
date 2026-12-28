//! Mermaid diagrams, drawn inside Nightperch by `merman` (a Rust port of Mermaid): no browser, no
//! JavaScript, the same on every operating system. Drawings are kept on disk by the hash of their
//! source.
use crate::data;
use merman::svg::export::{NativeFontContext, NativeFontOptions, RasterOptions};
use merman::{MermaidConfig, OperationControl, Renderer};
use serde_json::json;
use std::path::PathBuf;
use std::sync::LazyLock;

/// Changes to the theme or the renderer make old drawings stale.
const STYLE: &str = "merman-0.13-night-1";
const MAX_SOURCE: usize = 60_000;
/// The longest side a picture may have, so that any GPU can hold it.
const MAX_SIDE: f32 = 4096.0;
const PAPER: &str = "#15181d";

#[derive(Clone, Debug)]
pub struct Drawing {
    pub png: PathBuf,
    pub svg: PathBuf,
    pub width: u32,
    pub height: u32,
}

pub fn key(source: &str) -> String {
    let h = ring::digest::digest(&ring::digest::SHA256, format!("{STYLE}\n{}", source.trim()).as_bytes());
    h.as_ref()[..12].iter().map(|b| format!("{b:02x}")).collect()
}

fn folder() -> PathBuf {
    let p = data::home().join("diagrams");
    let _ = std::fs::create_dir_all(&p);
    p
}

fn cached(k: &str) -> Option<Drawing> {
    let (png, svg, size) =
        (folder().join(format!("{k}.png")), folder().join(format!("{k}.svg")), folder().join(format!("{k}.size")));
    let text = std::fs::read_to_string(size).ok()?;
    let (w, h) = text.split_once('x')?;
    (png.exists() && svg.exists()).then_some(Drawing {
        png,
        svg,
        width: w.parse().ok()?,
        height: h.trim().parse().ok()?,
    })
}

/// The fonts of this computer, found once.
static FONTS: LazyLock<Option<NativeFontContext>> =
    LazyLock::new(|| NativeFontOptions::default().with_system_fonts(true).load(&OperationControl::new()).ok());

fn theme() -> MermaidConfig {
    MermaidConfig::from_value(json!({
        "theme": "base", "securityLevel": "strict", "fontFamily": "Segoe UI, Helvetica, Arial, sans-serif",
        "themeVariables": {
            "darkMode": true, "background": PAPER, "primaryColor": "#262b36", "primaryTextColor": "#e7eaf1", "primaryBorderColor": "#7f92d9",
            "secondaryColor": "#1f3634", "secondaryBorderColor": "#4fb3a3", "secondaryTextColor": "#e7eaf1", "tertiaryColor": "#2c2a22", "tertiaryBorderColor": "#c9a86a", "tertiaryTextColor": "#e7eaf1",
            "lineColor": "#8e97ab", "textColor": "#dfe3ec", "mainBkg": "#262b36", "nodeBorder": "#7f92d9", "clusterBkg": "#1b1f27", "clusterBorder": "#3a4150", "titleColor": "#e7eaf1",
            "edgeLabelBackground": "#1b1f27", "actorBkg": "#262b36", "actorBorder": "#7f92d9", "actorTextColor": "#e7eaf1", "noteBkgColor": "#3a3524", "noteTextColor": "#f1ead6", "noteBorderColor": "#c9a86a",
            "pie1": "#7f92d9", "pie2": "#4fb3a3", "pie3": "#c9a86a", "pie4": "#d0737f", "pie5": "#9a7fd1", "pie6": "#5f9ecb", "pie7": "#8fb573", "pie8": "#c98a5e",
            "pieTitleTextColor": "#e7eaf1", "pieSectionTextColor": "#10131a", "pieLegendTextColor": "#dfe3ec"
        }
    }))
}

fn renderer() -> Result<Renderer, String> {
    let mut b = Renderer::builder().with_site_config(theme());
    if let Some(fonts) = FONTS.as_ref() {
        b = b.with_native_font_context(fonts.clone()).map_err(|e| e.to_string())?;
    }
    b.build().map_err(|e| e.to_string())
}

/// Width and height from a PNG's header.
fn png_size(b: &[u8]) -> Option<(u32, u32)> {
    Some((u32::from_be_bytes(b.get(16..20)?.try_into().ok()?), u32::from_be_bytes(b.get(20..24)?.try_into().ok()?)))
}

fn draw(source: &str) -> Result<(u32, u32, String, Vec<u8>), String> {
    let r = renderer()?;
    let svg = r.render_svg(source).map_err(|e| e.to_string())?.svg().to_string();
    let paint = |scale: f32| -> Result<Vec<u8>, String> {
        let request = merman::PngRequest {
            svg: r.default_svg_request(),
            options: RasterOptions::default().with_scale(scale).with_matte(PAPER),
        };
        Ok(r.render_png_with(source, request, OperationControl::new()).map_err(|e| e.to_string())?.into_bytes())
    };
    // sharp on high-density screens
    let mut scale = 2.0;
    let mut png = paint(scale)?;
    let (w, h) = png_size(&png).ok_or("the diagram came out empty")?;
    if w.max(h) as f32 > MAX_SIDE {
        scale *= MAX_SIDE / w.max(h) as f32;
        png = paint(scale)?;
    }
    let (w, h) = png_size(&png).ok_or("the diagram came out empty")?;
    if w == 0 || h == 0 {
        return Err("the diagram came out empty".into());
    }
    Ok(((w as f32 / scale).round() as u32, (h as f32 / scale).round() as u32, svg, png))
}

/// Draw `source`, or say what is wrong with it. Takes a moment; keep it off the UI thread.
pub fn render_blocking(source: &str) -> Result<Drawing, String> {
    let source = source.trim();
    if source.is_empty() {
        return Err("the diagram is empty".into());
    }
    if source.len() > MAX_SOURCE {
        return Err("the diagram is too large to draw".into());
    }
    let k = key(source);
    if let Some(d) = cached(&k) {
        return Ok(d);
    }
    // a fault inside the renderer is a failed drawing, not a crash
    let (w, h, svg, png) = std::panic::catch_unwind(|| draw(source))
        .map_err(|_| "the renderer could not handle this diagram".to_string())??;
    let dir = folder();
    std::fs::write(dir.join(format!("{k}.png")), png).map_err(|e| e.to_string())?;
    std::fs::write(dir.join(format!("{k}.svg")), svg).map_err(|e| e.to_string())?;
    std::fs::write(dir.join(format!("{k}.size")), format!("{w}x{h}")).map_err(|e| e.to_string())?;
    cached(&k).ok_or_else(|| "the diagram could not be saved".into())
}

pub async fn render(source: String) -> Result<Drawing, String> {
    tokio::task::spawn_blocking(move || render_blocking(&source)).await.map_err(|e| e.to_string())?
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every family of diagram draws, and a broken one says why.
    #[test]
    fn draws_diagrams() {
        let ok = [
            "flowchart LR\n A[Start] -->|go| B{Choose}\n B --> C((End))",
            "sequenceDiagram\n Alice->>Bob: Hi\n Bob-->>Alice: Hello",
            "classDiagram\n class Animal{+String name\n +eat()}\n Animal <|-- Dog",
            "stateDiagram-v2\n [*] --> Idle\n Idle --> Busy",
            "erDiagram\n USER ||--o{ ORDER : places",
            "gantt\n title Plan\n dateFormat YYYY-MM-DD\n section A\n Task :a1, 2026-01-01, 3d",
            "pie title Pets\n \"Dogs\" : 6\n \"Cats\" : 4",
            "mindmap\n root((Perch))\n  Voice\n  Tools",
            "timeline\n title T\n 2025 : a\n 2026 : b",
            "gitGraph\n commit\n branch x\n commit",
            "journey\n title J\n section S\n  Do: 5: Me",
            "quadrantChart\n x-axis Low --> High\n y-axis Low --> High\n A: [0.3, 0.6]",
            "xychart-beta\n x-axis [a, b]\n y-axis 0 --> 10\n bar [3, 7]",
            "sankey-beta\nA,B,10\nB,C,4",
            "block-beta\n columns 2\n a b",
            "kanban\n Todo\n  t1[Write docs]",
            "C4Context\n title System\n Person(u, \"User\")\n System(s, \"App\")\n Rel(u, s, \"uses\")",
        ];
        let mut failed = vec![];
        for source in ok {
            match render_blocking(source) {
                Ok(d) => assert!(
                    d.width > 30 && d.height > 20 && std::fs::metadata(&d.png).unwrap().len() > 500,
                    "{source}: {}x{}",
                    d.width,
                    d.height
                ),
                Err(e) => failed.push(format!("{source}: {e}")),
            }
        }
        assert!(failed.is_empty(), "{failed:#?}");
        let bad = render_blocking("flowchart LR\n A[unclosed --> B");
        assert!(bad.is_err(), "{bad:?}");
    }
}
