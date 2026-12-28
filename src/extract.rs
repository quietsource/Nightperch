//! The text of a document, and the passages it is cut into. Shared with the phone app.
use std::io::Read;
use std::path::Path;

pub(crate) const CHUNK: usize = 1400;
const OVERLAP: usize = 200;
/// Files larger than this are refused.
const MAX_BYTES: u64 = 80 * 1024 * 1024;
/// Text kept from one file.
const MAX_CHARS: usize = 3_000_000;

pub const EXTENSIONS: [&str; 34] = [
    "pdf", "docx", "pptx", "xlsx", "odt", "epub", "txt", "md", "markdown", "rst", "csv", "tsv", "json", "jsonl",
    "yaml", "yml", "toml", "xml", "html", "htm", "log", "ini", "rs", "py", "js", "ts", "tsx", "go", "java", "c", "cpp",
    "h", "cs", "sql",
];

// ---------------------------------------------------------------- reading files

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let Some(end) = rest.find(';').filter(|e| *e <= 9) else {
            out.push('&');
            rest = &rest[1..];
            continue;
        };
        let name = &rest[1..end];
        let c = match name {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            _ => name
                .strip_prefix("#x")
                .and_then(|h| u32::from_str_radix(h, 16).ok())
                .or_else(|| name.strip_prefix('#').and_then(|d| d.parse().ok()))
                .and_then(char::from_u32),
        };
        match c {
            Some(c) => out.push(c),
            None => out.push_str(&rest[..=end]),
        }
        rest = &rest[end + 1..];
    }
    out.push_str(rest);
    out
}

/// The words of an XML or HTML document: paragraphs and rows become lines, cells tabs.
pub(crate) fn strip_tags(xml: &str) -> String {
    let mut out = String::new();
    let mut rest = xml;
    let mut skip: Option<&str> = None;
    while let Some(i) = rest.find('<') {
        if skip.is_none() {
            out.push_str(&rest[..i]);
        }
        rest = &rest[i + 1..];
        let Some(end) = rest.find('>') else {
            rest = "";
            break;
        };
        let tag = &rest[..end];
        rest = &rest[end + 1..];
        let closing = tag.starts_with('/');
        let name = tag
            .trim_start_matches('/')
            .split(|c: char| c.is_whitespace() || c == '/')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        let local = name.rsplit(':').next().unwrap_or("");
        if let Some(s) = skip {
            if closing && local == s {
                skip = None;
            }
            continue;
        }
        if !closing && !tag.ends_with('/') && (local == "script" || local == "style") {
            skip = Some(if local == "script" { "script" } else { "style" });
            continue;
        }
        match local {
            "p" | "br" | "div" | "tr" | "li" | "row" | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "h"
                if closing || local == "br" =>
            {
                out.push('\n')
            }
            "tab" | "td" | "th" | "c" | "table-cell" if closing || local == "tab" => out.push('\t'),
            _ => {}
        }
    }
    if skip.is_none() {
        out.push_str(rest);
    }
    unescape(&out)
}

type Zip = zip::ZipArchive<std::fs::File>;
fn entry(z: &mut Zip, name: &str) -> Option<String> {
    let mut s = String::new();
    z.by_name(name).ok()?.take(MAX_CHARS as u64 * 8).read_to_string(&mut s).ok()?;
    Some(s)
}
/// Names in an archive that start and end so, in the order of the number inside them.
fn numbered(z: &Zip, start: &str, end: &str) -> Vec<String> {
    let mut v: Vec<(u32, String)> = z
        .file_names()
        .filter(|n| n.starts_with(start) && n.ends_with(end))
        .take(2000)
        .map(|n| (n[start.len()..n.len() - end.len()].parse().unwrap_or(0), n.to_string()))
        .collect();
    v.sort();
    v.into_iter().map(|x| x.1).collect()
}

/// A spreadsheet: every sheet as rows of tab-separated values.
fn xlsx(z: &mut Zip) -> Vec<(u32, String)> {
    let shared: Vec<String> = entry(z, "xl/sharedStrings.xml")
        .map(|x| x.split("</si>").map(|s| strip_tags(s).trim().to_string()).collect())
        .unwrap_or_default();
    let cell = regex::Regex::new(r#"(?s)<c\b([^>]*?)(?:/>|>(.*?)</c>)"#).unwrap();
    let value = regex::Regex::new(r"(?s)<v>(.*?)</v>|<t[^>]*>(.*?)</t>").unwrap();
    numbered(z, "xl/worksheets/sheet", ".xml")
        .iter()
        .enumerate()
        .filter_map(|(i, n)| {
            let x = entry(z, n)?;
            let rows: Vec<String> = x
                .split("</row>")
                .filter_map(|r| {
                    let cells: Vec<String> = cell
                        .captures_iter(r)
                        .filter_map(|c| {
                            let v = value.captures(c.get(2)?.as_str())?;
                            let raw = v.get(1).or_else(|| v.get(2))?.as_str();
                            Some(if c[1].contains("t=\"s\"") {
                                raw.parse::<usize>().ok().and_then(|k| shared.get(k).cloned()).unwrap_or_default()
                            } else {
                                unescape(raw)
                            })
                        })
                        .collect();
                    (!cells.is_empty()).then(|| cells.join("\t"))
                })
                .collect();
            (!rows.is_empty()).then(|| (i as u32 + 1, rows.join("\n")))
        })
        .collect()
}

/// The text of a file, by page where the format has pages (0 where it does not).
pub fn extract(path: &Path) -> Result<Vec<(u32, String)>, String> {
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let size = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if size > MAX_BYTES {
        return Err("it is larger than 80 MB".into());
    }
    let zipped = || -> Result<Zip, String> {
        zip::ZipArchive::new(std::fs::File::open(path).map_err(|e| e.to_string())?)
            .map_err(|e| format!("it could not be opened: {e}"))
    };
    let pages: Vec<(u32, String)> = match ext.as_str() {
        "pdf" => {
            let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
            // a damaged file must not take the app down with it
            let pages = std::panic::catch_unwind(|| pdf_extract::extract_text_from_mem_by_pages(&bytes))
                .map_err(|_| "the PDF could not be read".to_string())?
                .map_err(|e| format!("the PDF could not be read: {e}"))?;
            if pages.iter().all(|p| p.trim().is_empty()) {
                return Err("this PDF holds only pictures of pages, with no text to read".into());
            }
            pages.into_iter().enumerate().map(|(i, t)| (i as u32 + 1, t)).collect()
        }
        "docx" => {
            let mut z = zipped()?;
            vec![(0, strip_tags(&entry(&mut z, "word/document.xml").ok_or("it is not a Word document")?))]
        }
        "odt" => {
            let mut z = zipped()?;
            vec![(0, strip_tags(&entry(&mut z, "content.xml").ok_or("it is not an OpenDocument file")?))]
        }
        "pptx" => {
            let mut z = zipped()?;
            let names = numbered(&z, "ppt/slides/slide", ".xml");
            names
                .iter()
                .enumerate()
                .filter_map(|(i, n)| entry(&mut z, n).map(|x| (i as u32 + 1, strip_tags(&x))))
                .collect()
        }
        "xlsx" => xlsx(&mut zipped()?),
        "epub" => {
            let mut z = zipped()?;
            let mut names: Vec<String> = z
                .file_names()
                .filter(|n| n.ends_with(".xhtml") || n.ends_with(".html") || n.ends_with(".htm"))
                .map(String::from)
                .collect();
            names.sort();
            vec![(
                0,
                names.iter().filter_map(|n| entry(&mut z, n)).map(|x| strip_tags(&x)).collect::<Vec<_>>().join("\n"),
            )]
        }
        _ => {
            let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
            let text = if bytes.starts_with(&[0xFF, 0xFE]) {
                String::from_utf16_lossy(
                    &bytes[2..].as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>(),
                )
            } else if bytes.contains(&0) {
                return Err("it is not a text file".into());
            } else {
                String::from_utf8_lossy(&bytes).into_owned()
            };
            vec![(0, if ext == "html" || ext == "htm" { strip_tags(&text) } else { text })]
        }
    };
    let mut left = MAX_CHARS;
    let pages: Vec<(u32, String)> = pages
        .into_iter()
        .filter_map(|(p, t)| {
            let t: String = t.chars().filter(|c| *c != '\u{E000}').take(left).collect();
            left -= t.chars().count().min(left);
            (!t.trim().is_empty()).then_some((p, t))
        })
        .collect();
    if pages.is_empty() {
        return Err("there is no text in it".into());
    }
    Ok(pages)
}

/// Cut text into passages of about `CHUNK` characters, at paragraph or sentence ends where one is near.
pub fn split(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = vec![];
    let mut at = 0;
    while at < chars.len() {
        let mut end = (at + CHUNK).min(chars.len());
        if end < chars.len() {
            let floor = at + CHUNK * 3 / 5;
            let after = |pred: &dyn Fn(usize) -> bool| (floor..end).rev().find(|&i| pred(i)).map(|i| i + 1);
            end = after(&|i| chars[i] == '\n' && chars[i - 1] == '\n')
                .or_else(|| after(&|i| chars[i] == '\n'))
                .or_else(|| after(&|i| chars[i].is_whitespace() && matches!(chars[i - 1], '.' | '!' | '?')))
                .or_else(|| after(&|i| chars[i].is_whitespace()))
                .unwrap_or(end);
        }
        let piece: String = chars[at..end].iter().collect();
        if !piece.trim().is_empty() {
            out.push(piece.trim().to_string());
        }
        if end >= chars.len() {
            break;
        }
        // start the next one a little back, on a word
        let back = end.saturating_sub(OVERLAP).max(at + 1);
        at = (back..end).find(|&i| chars[i].is_whitespace()).map(|i| i + 1).unwrap_or(end);
    }
    out
}
