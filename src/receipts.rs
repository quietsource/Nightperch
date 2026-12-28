//! Receipts: after a reply that used tools, the hard details in it (addresses, file names, figures,
//! identifiers) are looked up in what the model actually read. Anything that appears nowhere is
//! listed, since that is where small models make things up. No model is asked; it is plain matching.
use regex::Regex;
use std::collections::HashSet;
use std::sync::LazyLock;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    pub traced: usize,
    pub missing: Vec<String>,
}

static FENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?s)```.*?(```|$)").unwrap());
static URL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"https?://[^\s<>"'`)\]]+"#).unwrap());
static CODE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"`([^`\n]{3,80})`").unwrap());
static FILE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b[\w./\\-]*\w\.(rs|py|js|ts|tsx|jsx|json|toml|yaml|yml|md|txt|csv|html|css|sql|log|pdf|exe|dll|ps1|sh|bat|ini|cfg|iss|go|java|c|cpp|h|cs)\b").unwrap()
});
static NUMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\d[\d,]*(?:\.\d+)*").unwrap());

fn norm(s: &str) -> String {
    s.to_lowercase().replace('\\', "/")
}
fn tidy_number(n: &str) -> String {
    n.replace(',', "").trim_end_matches('.').to_string()
}
fn numbers(s: &str) -> impl Iterator<Item = String> + '_ {
    NUMBER.find_iter(s).map(|m| tidy_number(m.as_str()))
}

/// A figure worth checking: not a list marker or a small count.
fn telling(n: &str) -> bool {
    n.contains('.') || n.len() >= 3
}

/// Whether `n` is in what was read, exactly or as a rounding of a longer figure there.
fn figure_known(n: &str, have: &HashSet<String>) -> bool {
    if have.contains(n) {
        return true;
    }
    let Ok(v) = n.parse::<f64>() else { return false };
    let places = n.split_once('.').map(|(_, f)| f.len()).unwrap_or(0);
    have.iter().any(|h| {
        h.parse::<f64>().is_ok_and(|x| h.len() > n.len() && format!("{x:.places$}") == format!("{v:.places$}"))
    })
}

pub fn check(reply: &str, sources: &str) -> Report {
    let text = FENCE.replace_all(reply, " ");
    let have_text = norm(sources);
    let have_numbers: HashSet<String> = numbers(sources).collect();
    let mut seen = HashSet::new();
    let mut report = Report::default();
    let mut add = |shown: &str, found: bool, seen: &mut HashSet<String>| {
        if !seen.insert(norm(shown)) {
            return;
        }
        if found {
            report.traced += 1;
        } else if report.missing.len() < 12 {
            report.missing.push(shown.to_string());
        }
    };
    // what is matched whole is taken out, so its pieces are not judged again
    let mut rest = text.to_string();
    for re in [&*URL, &*CODE, &*FILE] {
        let hits: Vec<(String, String)> = re
            .captures_iter(&rest)
            .map(|c| (c[0].to_string(), if std::ptr::eq(re, &*CODE) { c[1].to_string() } else { c[0].to_string() }))
            .collect();
        for (whole, inner) in hits {
            let claim = inner.trim().trim_end_matches(['.', ',', ':', ';', '/']);
            // prose in backticks is not an identifier
            if claim.len() >= 3 && claim.split_whitespace().count() <= 4 {
                let found = have_text.contains(&norm(claim))
                    || (std::ptr::eq(re, &*FILE)
                        && claim.rsplit(['/', '\\']).next().is_some_and(|f| have_text.contains(&norm(f))));
                add(claim, found, &mut seen);
            }
            rest = rest.replace(&whole, " ");
        }
    }
    for m in NUMBER.find_iter(&rest) {
        let n = tidy_number(m.as_str());
        if !telling(&n) {
            continue;
        }
        let percent = rest[m.end()..].starts_with('%');
        add(
            &if percent { format!("{}%", m.as_str()) } else { m.as_str().trim_end_matches([',', '.']).to_string() },
            figure_known(&n, &have_numbers),
            &mut seen,
        );
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traces_what_was_read_and_names_what_was_not() {
        let read = "read src/app.rs: 1,624 lines, pi = 3.14159. See https://example.com/docs/a and fn take_headers. took 250 ms";
        let r = check("`take_headers` in app.rs (1624 lines) is about 3.14, per https://example.com/docs/a. It runs in 900 ms from `lib.rs`.\n1. ok\n```\n777\n```", read);
        assert_eq!(r.missing, vec!["lib.rs".to_string(), "900".to_string()]);
        assert_eq!(r.traced, 5);
    }
}
