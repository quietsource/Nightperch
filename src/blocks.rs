//! A reply cut into ordinary markdown and the fenced blocks Nightperch draws itself.

#[derive(Debug, PartialEq)]
pub enum Block {
    Text(String),
    /// `closed` is false while the block is still being written.
    Diagram {
        source: String,
        closed: bool,
    },
    Ui {
        source: String,
        closed: bool,
    },
}

fn fence(line: &str) -> Option<(char, usize, &str)> {
    let t = line.trim_start();
    if line.len() - t.len() > 3 {
        return None;
    }
    let c = t.chars().next().filter(|c| *c == '`' || *c == '~')?;
    let n = t.chars().take_while(|x| *x == c).count();
    (n >= 3).then(|| (c, n, t[n..].trim()))
}

pub fn split(text: &str) -> Vec<Block> {
    let mut out = vec![];
    if !text.contains("```") && !text.contains("~~~") {
        if !text.trim().is_empty() {
            out.push(Block::Text(text.to_string()));
        }
        return out;
    }
    let mut plain = String::new();
    let mut lines = text.split_inclusive('\n').peekable();
    while let Some(line) = lines.next() {
        let Some((c, n, info)) = fence(line) else {
            plain.push_str(line);
            continue;
        };
        let mut body = String::new();
        let mut end = None;
        for l in lines.by_ref() {
            match fence(l) {
                Some((c2, n2, rest)) if c2 == c && n2 >= n && rest.is_empty() => {
                    end = Some(l);
                    break;
                }
                _ => body.push_str(l),
            }
        }
        let mut closed = end.is_some();
        let lang = info.split_whitespace().next().unwrap_or("").to_lowercase();
        // small models often label A2UI as plain json
        let ui = lang == "a2ui"
            || (lang == "json"
                && ["\"createSurface\"", "\"updateComponents\"", "\"updateDataModel\""]
                    .iter()
                    .any(|k| body.contains(k)));
        // models often leave the fence open after a block that is otherwise whole
        if ui && !closed {
            let mut values = serde_json::Deserializer::from_str(&body).into_iter::<serde_json::Value>().peekable();
            closed = values.peek().is_some() && values.all(|v| v.is_ok());
        }
        let made = match lang.as_str() {
            "mermaid" | "mmd" => Some(Block::Diagram { source: body.trim_end().to_string(), closed }),
            _ if ui => Some(Block::Ui { source: body.trim_end().to_string(), closed }),
            _ => None,
        };
        match made {
            Some(b) => {
                if !plain.trim().is_empty() {
                    out.push(Block::Text(std::mem::take(&mut plain)));
                }
                plain.clear();
                out.push(b);
            }
            None => {
                plain.push_str(line);
                plain.push_str(&body);
                if let Some(l) = end {
                    plain.push_str(l);
                }
            }
        }
    }
    if !plain.trim().is_empty() {
        out.push(Block::Text(plain));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_whole_block_left_open_counts_as_closed() {
        let open = |t: &str| matches!(split(t).last(), Some(Block::Ui { closed: false, .. }));
        assert!(!open("```a2ui\n{\"createSurface\":{}} \n"));
        assert!(open("```a2ui\n{\"createSurface\":{"));
    }

    #[test]
    fn splits_only_what_is_drawn() {
        let t = "Here:\n```mermaid\nflowchart LR\n A-->B\n```\nand code\n````md\n```mermaid\nx\n```\n````\n```json\n{\"createSurface\":{}}\n```\n```a2ui\n{\"half";
        let b = split(t);
        assert!(matches!(&b[1], Block::Diagram { source, closed: true } if source == "flowchart LR\n A-->B"));
        assert!(matches!(&b[2], Block::Text(t) if t.contains("````md") && t.contains("```mermaid")));
        assert!(matches!(&b[3], Block::Ui { closed: true, .. }));
        assert!(matches!(&b[4], Block::Ui { closed: false, .. }));
        assert_eq!(b.len(), 5);
    }
}
