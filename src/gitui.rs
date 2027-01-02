//! The workspace's repository: what has changed and what was committed. Looking only; changes
//! are made by asking a model, which goes through the usual permissions.
use crate::app::{App, Msg};
use crate::git::{self, Commit, Info};
use crate::icons::icon;
use crate::theme::{self, *};
use crate::ui::*;
use crate::ui2::{card, cell};
use iced::widget::{column, container, row, text, Column};
use iced::{Alignment, Font, Length, Task};
use std::path::PathBuf;

#[derive(Default)]
pub struct State {
    /// the folder `info` describes
    pub root: String,
    pub info: Option<Info>,
    pub commits: Vec<Commit>,
    pub limit: usize,
    /// something may have changed since it was read
    pub stale: bool,
    pub reading: bool,
    /// the commit hash or changed path that is opened, and its changes
    pub open: Option<(String, String)>,
}

#[derive(Clone, Debug)]
pub enum Act {
    Read(String, Option<Info>, Vec<Commit>),
    Show,
    Refresh,
    More,
    Open(String),
    OpenFile(String, bool),
    Diff(String, String),
}

const PAGE: usize = 30;

impl App {
    fn repo_folder(&self) -> String {
        self.cur_ws().filter(|w| w.has_folder()).map(|w| w.root.clone()).unwrap_or_default()
    }

    /// Read the repository again when the workspace changed or something may have changed in it.
    pub fn git_watch(&mut self) -> Task<Msg> {
        let root = self.repo_folder();
        let moved = root != self.git.root;
        if moved {
            self.git = State { root: root.clone(), limit: PAGE, stale: true, ..Default::default() };
            git::set_repo(false);
        }
        if !self.git.stale || self.git.reading {
            return Task::none();
        }
        self.git.stale = false;
        if root.is_empty() {
            return Task::none();
        }
        self.git.reading = true;
        let limit = self.git.limit;
        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || {
                    let dir = PathBuf::from(&root);
                    let info = git::info(&dir);
                    let commits = if info.is_some() { git::log(&dir, limit + 1) } else { vec![] };
                    (root, info, commits)
                })
                .await
                .unwrap_or_default()
            },
            |(r, i, c)| Msg::Git(Act::Read(r, i, c)),
        )
    }

    pub fn git_act(&mut self, a: Act) -> Task<Msg> {
        match a {
            Act::Read(root, info, commits) => {
                self.git.reading = false;
                if root != self.git.root {
                    self.git.stale = true;
                    return Task::none();
                }
                git::set_repo(info.is_some());
                self.git.info = info;
                self.git.commits = commits;
            }
            Act::Show => {
                let ws = self.cur_ws().map(|w| w.id.clone()).unwrap_or_default();
                let t = self.update(Msg::Side(crate::side::Act::Settings(ws)));
                self.ws_tab = 4;
                self.git.stale = true;
                return t;
            }
            Act::Refresh => self.git.stale = true,
            Act::More => {
                self.git.limit += PAGE;
                self.git.stale = true;
            }
            Act::Open(hash) => {
                if self.git.open.as_ref().is_some_and(|o| o.0 == hash) {
                    self.git.open = None;
                    return Task::none();
                }
                let dir = PathBuf::from(&self.git.root);
                return Task::perform(
                    async move {
                        tokio::task::spawn_blocking(move || {
                            let d = git::commit_diff(&dir, &hash);
                            (hash, d)
                        })
                        .await
                        .unwrap_or_default()
                    },
                    |(k, d)| Msg::Git(Act::Diff(k, d)),
                );
            }
            Act::OpenFile(path, untracked) => {
                let key = format!("file:{path}");
                if self.git.open.as_ref().is_some_and(|o| o.0 == key) {
                    self.git.open = None;
                    return Task::none();
                }
                let dir = PathBuf::from(&self.git.root);
                return Task::perform(
                    async move {
                        tokio::task::spawn_blocking(move || {
                            let d = git::file_diff(&dir, &path, untracked);
                            (key, d)
                        })
                        .await
                        .unwrap_or_default()
                    },
                    |(k, d)| Msg::Git(Act::Diff(k, d)),
                );
            }
            Act::Diff(key, diff) => self.git.open = Some((key, diff)),
        }
        Task::none()
    }

    /// The branch, and how many files are waiting, for the top of the chat.
    pub fn git_chip(&self) -> Option<El<'_>> {
        let i = self.git.info.as_ref().filter(|i| i.blocked.is_none())?;
        let mut r = row![icon("route", 13.0, MUTED), txt(short(&i.branch, 28), 12.5, TEXT)]
            .spacing(6)
            .align_y(Alignment::Center);
        if !i.changed.is_empty() {
            r = r.push(txt(format!("{} changed", i.changed.len()), 12.0, AMBER));
        }
        if i.ahead > 0 {
            r = r.push(txt(format!("↑{}", i.ahead), 12.0, TEAL));
        }
        if i.behind > 0 {
            r = r.push(txt(format!("↓{}", i.behind), 12.0, AMBER));
        }
        Some(self.tap(
            "git-chip",
            r,
            Some(Msg::Git(Act::Show)),
            Look { pad: pad(5.0, 10.0), radius: 999.0, width: Length::Shrink, ..Look::ghost() },
        ))
    }

    pub(crate) fn diff_block<'a>(&self, diff: &str) -> El<'a> {
        const LINES: usize = 500;
        let mut c: Column<'a, Msg> = column![].spacing(1);
        for line in diff.lines().take(LINES) {
            let color = if line.starts_with("+++") || line.starts_with("---") || line.starts_with("diff ") {
                MUTED
            } else if line.starts_with('+') {
                TEAL
            } else if line.starts_with('-') {
                RED
            } else if line.starts_with("@@") {
                PRIMARY
            } else {
                FAINT
            };
            c = c.push(
                text(line.chars().take(400).collect::<String>())
                    .size(11.5)
                    .font(Font::MONOSPACE)
                    .color(theme::fade(color)),
            );
        }
        if diff.lines().count() > LINES {
            c = c.push(txt("Only the first 500 lines are shown.", 11.5, AMBER));
        }
        container(c)
            .padding(pad(10.0, 12.0))
            .width(Length::Fill)
            .clip(true)
            .style(theme::card_plain(hex(0x141417), 10.0))
            .into()
    }

    fn git_line<'a>(&self, key: String, body: El<'a>, msg: Msg) -> El<'a> {
        self.tap(&key, body, Some(msg), Look { pad: pad(9.0, 6.0), radius: 8.0, ..Look::ghost() }.w(Length::Fill))
    }

    pub fn git_view(&self) -> El<'_> {
        let note = |s: &str| card("", vec![cell(txt(s.to_string(), 13.0, MUTED))]);
        if !git::available() {
            return note("Git is not installed on this PC. Install it from git-scm.com, then restart Nightperch.");
        }
        if self.git.root.is_empty() {
            return note("Link a folder to this workspace (General tab) to see its history.");
        }
        if let Some(why) = self.git.info.as_ref().and_then(|i| i.blocked.as_deref()) {
            return note(why);
        }
        let Some(i) = &self.git.info else {
            return note(if self.git.reading {
                "Reading the repository…"
            } else {
                "This folder is not a git repository. Ask a model in this workspace to initialise one."
            });
        };
        let open = |key: &str| self.git.open.as_ref().filter(|o| o.0 == key).map(|o| o.1.as_str());

        let mut sync = if i.upstream.is_empty() {
            "Not tracking a remote branch".to_string()
        } else {
            format!("Tracking {}", i.upstream)
        };
        if i.ahead > 0 {
            sync.push_str(&format!(" · {} to push", i.ahead));
        }
        if i.behind > 0 {
            sync.push_str(&format!(" · {} to pull", i.behind));
        }
        let head = row![
            icon("route", 18.0, TEXT),
            column![bold(i.branch.clone(), 16.0, TEXT), txt(sync, 12.0, FAINT)].spacing(3).width(Length::Fill),
            self.btn(
                "git-refresh",
                Some("refresh"),
                "Refresh",
                Some(Msg::Git(Act::Refresh)),
                Look::tonal().p(pad(6.0, 12.0)),
                TEXT
            )
        ]
        .spacing(12)
        .align_y(Alignment::Center);

        let mut changes: Vec<El<'_>> = vec![];
        if i.changed.is_empty() {
            changes.push(cell(txt("Nothing to commit.", 13.0, MUTED)));
        }
        for (n, (status, path)) in i.changed.iter().take(60).enumerate() {
            let s = status.trim();
            let col = if s.contains('?') || s.contains('A') {
                TEAL
            } else if s.contains('D') || s.contains('U') {
                RED
            } else {
                AMBER
            };
            let label = if s == "??" { "new" } else { s };
            let body = row![
                container(txt(label.to_string(), 11.5, col)).width(Length::Fixed(34.0)),
                txt(short(path, 90), 13.0, TEXT)
            ]
            .spacing(8)
            .align_y(Alignment::Center);
            let mut c =
                column![self.git_line(format!("gf{n}"), body.into(), Msg::Git(Act::OpenFile(path.clone(), s == "??")))]
                    .spacing(6);
            if let Some(d) = open(&format!("file:{path}")) {
                c = c.push(self.diff_block(d)).push(gap(0.0, 6.0));
            }
            changes.push(c.into());
        }
        if i.changed.len() > 60 {
            changes.push(cell(txt(format!("{} more files", i.changed.len() - 60), 12.0, FAINT)));
        }

        let mut history: Vec<El<'_>> = vec![];
        if self.git.commits.is_empty() {
            history.push(cell(txt("No commits yet.", 13.0, MUTED)));
        }
        for c in self.git.commits.iter().take(self.git.limit) {
            let mut title = row![txt(short(&c.subject, 76), 13.5, TEXT)].spacing(8).align_y(Alignment::Center);
            for r in c.refs.split(", ").filter(|r| !r.is_empty()).take(3) {
                title = title.push(
                    container(txt(short(r.trim_start_matches("HEAD -> "), 26), 10.5, PRIMARY))
                        .padding(pad(1.0, 7.0))
                        .style(theme::card_plain(alpha(PRIMARY, 0.1), 999.0)),
                );
            }
            let body = row![
                column![title, txt(format!("{} · {}", c.author, c.when), 11.5, FAINT)].spacing(3).width(Length::Fill),
                text(c.short.clone()).size(12).font(Font::MONOSPACE).color(theme::fade(MUTED))
            ]
            .spacing(10)
            .align_y(Alignment::Center);
            let mut col =
                column![self.git_line(format!("gc{}", c.hash), body.into(), Msg::Git(Act::Open(c.hash.clone())))]
                    .spacing(6);
            if let Some(d) = open(&c.hash) {
                col = col.push(self.diff_block(d)).push(gap(0.0, 6.0));
            }
            history.push(col.into());
        }
        if self.git.commits.len() > self.git.limit {
            history.push(cell(self.btn(
                "git-more",
                None,
                "Show older commits",
                Some(Msg::Git(Act::More)),
                Look::tonal().p(pad(6.0, 14.0)),
                TEXT,
            )));
        }
        column![card("", vec![cell(head)]), card("Changes", changes), card("History", history)].spacing(22).into()
    }
}
