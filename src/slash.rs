//! "/name do this": call a saved skill or a tool server by name instead of hoping the model finds it.
use crate::app::*;
use crate::icons::icon;
use crate::theme::{self, *};
use crate::ui::*;
use iced::widget::{column, container, row, scrollable, text_editor, Column};
use iced::{Alignment, Color, Length};

/// What Nightperch appends for the model; never shown to the person who typed the command.
const MARK: &str = "\n\n<nightperch-command>";
/// The same mark in chats saved before the rename.
pub const OLD_MARK: &str = "\n\n<cypher-command>";

/// A stored user message as its author wrote it.
pub fn visible(content: &str) -> &str {
    crate::attach::typed(content.split(MARK).next().unwrap_or(content).split(OLD_MARK).next().unwrap_or(content))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Skill,
    Server,
    Action,
    File,
}

#[derive(Clone, Debug)]
pub struct Item {
    pub kind: Kind,
    pub name: String,
    pub desc: String,
}

const ACTIONS: [(&str, &str); 8] = [
    ("flight", "Draw what the agent did in this chat"),
    ("schedule", "Run requests later or on repeat (Night Shift)"),
    ("new", "Start a new chat"),
    ("models", "Open Models"),
    ("skills", "Open Skills"),
    ("connect", "Open Connect"),
    ("memory", "Open Memory"),
    ("settings", "Open Settings"),
];

/// The command word while it is still being typed: "/" first, nothing but the name after it.
fn typing(text: &str) -> Option<String> {
    let rest = text.strip_suffix('\n').unwrap_or(text).strip_prefix('/')?;
    (!rest.contains(char::is_whitespace)).then(|| rest.to_lowercase())
}

/// The file name being typed after an "@" at the end of the box.
fn mentioning(text: &str) -> Option<String> {
    let last = text.strip_suffix('\n').unwrap_or(text).split([' ', '\n']).next_back()?;
    last.strip_prefix('@').map(str::to_lowercase)
}

/// A server's name as it appears inside its tool names.
fn slug(s: &str) -> String {
    s.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect()
}

impl App {
    /// What the panel lists right now; empty means it is closed.
    pub fn slash_items(&self) -> Vec<Item> {
        if self.slash_closed {
            return vec![];
        }
        let text = self.composer.text();
        if let Some(q) = mentioning(&text) {
            return self.file_items(&q);
        }
        let Some(q) = typing(&text) else { return vec![] };
        let ws = self.cur_ws().map(|w| w.id.clone());
        let mut all: Vec<Item> = crate::tools::visible_skills(&self.store, ws.as_deref())
            .into_iter()
            .map(|k| Item { kind: Kind::Skill, name: k.name, desc: k.description })
            .collect();
        let mut servers: Vec<String> = crate::mcp::tools().into_iter().map(|t| t.server).collect();
        servers.sort();
        servers.dedup();
        for s in servers {
            if all.iter().any(|i| i.name.eq_ignore_ascii_case(&s)) {
                continue;
            }
            let n = crate::mcp::tool_count(&s);
            all.push(Item {
                kind: Kind::Server,
                name: s,
                desc: format!("Use this server's {n} tool{}", if n == 1 { "" } else { "s" }),
            });
        }
        all.extend(ACTIONS.iter().map(|(n, d)| Item { kind: Kind::Action, name: n.to_string(), desc: d.to_string() }));
        all.retain(|i| i.name.to_lowercase().contains(&q));
        // names that start with what was typed come first
        all.sort_by_key(|i| !i.name.to_lowercase().starts_with(&q));
        all
    }

    /// The project's files that match what has been typed after "@".
    fn file_items(&self, q: &str) -> Vec<Item> {
        let Some(root) = self.cur_ws().filter(|w| w.has_folder()).map(|w| std::path::PathBuf::from(&w.root)) else {
            return vec![];
        };
        let mut all: Vec<String> = crate::codetools::files(&root).into_iter().filter(|p| p.to_lowercase().contains(q)).collect();
        // a match in the file's own name comes before one in the folders above it
        all.sort_by_key(|p| (!p.rsplit('/').next().unwrap_or(p).to_lowercase().starts_with(q), p.len()));
        all.into_iter().take(30).map(|name| Item { kind: Kind::File, name, desc: String::new() }).collect()
    }

    /// What the model is told about the files named with "@".
    fn mention_note(&self, text: &str) -> Option<String> {
        let root = self.cur_ws().filter(|w| w.has_folder()).map(|w| std::path::PathBuf::from(&w.root))?;
        let named: Vec<&str> = text
            .split_whitespace()
            .filter_map(|w| w.strip_prefix('@'))
            .map(|w| w.trim_end_matches([',', '.', ':', ';', '?', ')']))
            .filter(|p| !p.is_empty() && !p.contains("..") && root.join(p).is_file())
            .take(10)
            .collect();
        (!named.is_empty()).then(|| {
            format!("{MARK}\nThe user pointed at these project files; read them before answering: {}\n</nightperch-command>", named.join(", "))
        })
    }

    /// The hidden instructions for a message that opens with a known command.
    /// `Err` means the command cannot run yet and the message should stay in the box.
    pub fn slash_note(&self, text: &str) -> Result<Option<String>, String> {
        let Some(name) = text.strip_prefix('/').and_then(|r| r.split_whitespace().next()) else {
            return Ok(self.mention_note(text));
        };
        let ws = self.cur_ws().map(|w| w.id.clone());
        let skill = crate::tools::visible_skills(&self.store, ws.as_deref())
            .into_iter()
            .find(|k| k.name.eq_ignore_ascii_case(name));
        let server = crate::mcp::tools().into_iter().map(|t| t.server).find(|s| s.eq_ignore_ascii_case(name));
        let needs_mcp = server.is_some() || skill.as_ref().is_some_and(|k| k.instructions.contains("mcp__"));
        if needs_mcp && !self.perms().mcp {
            return Err(format!("/{name} needs tool servers. Turn on “MCP tools” in the shield menu."));
        }
        let body = if let Some(k) = skill {
            self.store.bump_skill(&k.name);
            format!("The user called the skill “{}” by name. Follow it for this request; there is no need to search for or load it.\n\n{}", k.name, k.instructions)
        } else if let Some(s) = server {
            format!("The user asked for the “{s}” tool server. Do this request with its tools, whose names start with mcp__{}__.", slug(&s))
        } else {
            return Ok(None);
        };
        Ok(Some(format!("{MARK}\n{body}\n</nightperch-command>")))
    }

    /// Choose a row: actions run at once, skills and servers are completed into the box.
    pub fn slash_pick(&mut self, at: Option<usize>) -> Option<Msg> {
        let items = self.slash_items();
        let item = items.get(at.unwrap_or(self.slash_sel).min(items.len().checked_sub(1)?))?.clone();
        self.slash_sel = 0;
        if item.kind == Kind::Action {
            self.composer = text_editor::Content::new();
            return Some(match item.name.as_str() {
                "flight" => Msg::Feat(crate::feat::Act::Flight),
                "schedule" => Msg::Feat(crate::feat::Act::Jobs(true)),
                "new" => Msg::NewBlank,
                "models" => Msg::Go(Screen::Models),
                "skills" => Msg::ConnTab(0),
                "connect" => Msg::ConnTab(1),
                "memory" => Msg::Go(Screen::Memory),
                _ => Msg::Go(Screen::Settings),
            });
        }
        let next = if item.kind == Kind::File {
            let typed = self.composer.text();
            let typed = typed.strip_suffix('\n').unwrap_or(&typed);
            let at = typed.rfind('@').unwrap_or(typed.len());
            format!("{}@{} ", &typed[..at], item.name)
        } else {
            format!("/{} ", item.name)
        };
        self.composer = text_editor::Content::with_text(&next);
        self.composer.perform(text_editor::Action::Move(text_editor::Motion::DocumentEnd));
        None
    }

    pub fn slash_panel(&self, items: Vec<Item>) -> El<'_> {
        let sel = self.slash_sel.min(items.len().saturating_sub(1));
        let mut list: Column<'_, Msg> = column![].spacing(2);
        // keep the highlighted row in view without a scroll widget to drive
        let first = sel.saturating_sub(5);
        let mut last_kind = None;
        for (i, it) in items.iter().enumerate().skip(first) {
            if last_kind != Some(it.kind) {
                last_kind = Some(it.kind);
                let title = match it.kind {
                    Kind::Skill => "SKILLS",
                    Kind::Server => "TOOL SERVERS",
                    Kind::Action => "GO TO",
                    Kind::File => "FILES",
                };
                list = list.push(container(txt(title, 10.0, FAINT)).padding(pad(5.0, 10.0)));
            }
            let (ic, col): (&'static str, Color) = match it.kind {
                Kind::Skill => ("sparkles", PRIMARY),
                Kind::Server => ("plug", TEAL),
                Kind::Action => ("right", MUTED),
                Kind::File => ("file", MUTED),
            };
            let line = row![
                icon(ic, 14.0, col),
                bold(format!("{}{}", if it.kind == Kind::File { "@" } else { "/" }, it.name), 13.5, TEXT),
                txt(short(&it.desc.replace('\n', " "), 80), 12.0, MUTED)
            ]
            .spacing(10)
            .align_y(Alignment::Center);
            list = list.push(self.tap(
                &format!("sl{}{:?}", it.name, it.kind),
                line,
                Some(Msg::SlashPick(Some(i))),
                Look { pad: pad(7.0, 10.0), radius: 11.0, ..Look::chip(i == sel) }.w(Length::Fill),
            ));
        }
        let hint = txt("↑↓ choose  ·  Enter or Tab to insert  ·  Esc to close", 11.0, FAINT);
        container(
            column![
                scrollable(list).style(theme::scroll_style).height(Length::Shrink),
                container(hint).padding(pad(2.0, 10.0))
            ]
            .spacing(6),
        )
        .padding(8)
        .width(Length::Fill)
        .max_height(300)
        .style(theme::floating(hex(0x222226), 18.0))
        .into()
    }
}
