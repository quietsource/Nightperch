//! Making a workspace: an empty one, one over a folder you have, or one cloned from a repository.
use crate::app::{App, Msg};
use crate::git;
use crate::theme::{self, *};
use crate::ui::*;
use iced::widget::{column, container, mouse_area, row, scrollable, space, stack, text_input, Column};
use iced::{Alignment, Color, Length, Task};
use std::path::PathBuf;

/// A token on its way to the Git host. Never printed, never saved.
#[derive(Clone, Default)]
pub struct Secret(pub String);
impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(…)")
    }
}

#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum Kind {
    #[default]
    Empty,
    Folder,
    Clone,
}

#[derive(Default)]
pub struct Form {
    pub kind: Kind,
    pub name: String,
    pub folder: Option<PathBuf>,
    pub url: String,
    pub user: String,
    pub token: Secret,
    /// where a clone is put (its own folder is made inside)
    pub parent: PathBuf,
    /// (owner/name, address, private)
    pub repos: Vec<(String, String, bool)>,
    pub busy: Option<&'static str>,
    pub error: String,
    pub turn: u32,
}

#[derive(Clone, Debug)]
pub enum Act {
    Open,
    Close,
    Kind(Kind),
    Name(String),
    Url(String),
    User(String),
    Token(Secret),
    PickFolder,
    Folder(Option<PathBuf>),
    PickParent,
    Parent(Option<PathBuf>),
    List,
    Listed(u32, Result<Vec<(String, String, bool)>, String>),
    Choose(String),
    Create,
    Cloned(u32, String, Result<PathBuf, String>),
    Ignore,
}

/// The folder a repository is cloned into, from its address.
pub fn repo_name(url: &str) -> String {
    let n =
        url.trim().trim_end_matches(['/', '\\']).trim_end_matches(".git").rsplit(['/', '\\', ':']).next().unwrap_or("");
    n.chars().filter(|c| !"<>\"|?*".contains(*c)).collect::<String>().trim_matches(['.', ' ']).to_string()
}

/// "owner/repo" is taken to mean GitHub; a name and token pasted inside an address are taken out,
/// so that they are never written into the repository's settings.
pub fn tidy_url(url: &str) -> (String, Option<(String, String)>) {
    let mut u = url.trim().to_string();
    if !u.contains(':') && u.split('/').count() == 2 && !u.starts_with(['.', '/', '\\']) {
        u = format!("https://github.com/{u}");
    }
    if let Some((scheme, rest)) = u.split_once("://").filter(|(s, _)| matches!(*s, "https" | "http")) {
        let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
        if let Some((info, host)) = authority.rsplit_once('@') {
            let auth = match info.split_once(':') {
                Some((a, b)) => (a.to_string(), b.to_string()),
                None => (String::new(), info.to_string()),
            };
            return (format!("{scheme}://{host}/{path}"), Some(auth));
        }
    }
    (u, None)
}

/// The signed-in person's repositories. The token goes to api.github.com and nowhere else.
async fn repositories(token: String) -> Result<Vec<(String, String, bool)>, String> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())?;
    let mut all = vec![];
    for page in 1..=3 {
        let r = client
            .get(format!("https://api.github.com/user/repos?per_page=100&sort=pushed&page={page}"))
            .header("User-Agent", "Nightperch")
            .header("Accept", "application/vnd.github+json")
            .bearer_auth(&token)
            .send()
            .await
            .map_err(|e| e.without_url().to_string())?;
        if r.status().as_u16() == 401 {
            return Err("GitHub did not accept that token.".into());
        }
        if !r.status().is_success() {
            return Err(format!("GitHub answered {}.", r.status()));
        }
        let list: serde_json::Value = r.json().await.map_err(|e| e.without_url().to_string())?;
        let Some(list) = list.as_array() else { break };
        all.extend(list.iter().filter_map(|x| {
            Some((
                x["full_name"].as_str()?.to_string(),
                x["clone_url"].as_str()?.to_string(),
                x["private"].as_bool().unwrap_or(false),
            ))
        }));
        if list.len() < 100 {
            break;
        }
    }
    Ok(all)
}

impl App {
    fn create_workspace(&mut self, name: &str, root: &str) -> Task<Msg> {
        let w = self.store.add_workspace(name, root, self.workspaces.len() % 8);
        self.new_ws = None;
        self.refresh();
        self.ws_search.clear();
        self.open_workspace(&w.id)
    }

    pub fn new_ws_act(&mut self, a: Act) -> Task<Msg> {
        let msg = |a: Act| Msg::NewWs(a);
        if let Act::Open = a {
            let turn = self.new_ws.as_ref().map(|f| f.turn).unwrap_or(0) + 1;
            self.pop = None;
            self.menu = None;
            let parent = dirs::home_dir().unwrap_or_default().join("Nightperch");
            self.new_ws = Some(Form { parent, turn, ..Default::default() });
            return Task::none();
        }
        // a clone that finishes after the form was closed still becomes its workspace
        if let Act::Cloned(turn, name, r) = a {
            let showing = self.new_ws.as_ref().is_some_and(|f| f.turn == turn);
            return match r {
                Ok(dir) => {
                    self.toast(format!("Cloned into {}", dir.display()), false);
                    if self.working() {
                        self.store.add_workspace(&name, &dir.to_string_lossy(), self.workspaces.len() % 8);
                        self.refresh();
                        if showing {
                            self.new_ws = None;
                        }
                        Task::none()
                    } else {
                        self.create_workspace(&name, &dir.to_string_lossy())
                    }
                }
                Err(e) => {
                    match self.new_ws.as_mut().filter(|_| showing) {
                        Some(f) => {
                            f.busy = None;
                            f.error = e;
                        }
                        None => self.toast(short(&e, 160), true),
                    }
                    Task::none()
                }
            };
        }
        let Some(f) = self.new_ws.as_mut() else { return Task::none() };
        match a {
            Act::Open | Act::Cloned(..) | Act::Ignore => {}
            Act::Close => self.new_ws = None,
            Act::Kind(k) => {
                f.kind = k;
                f.error.clear();
            }
            Act::Name(s) => f.name = s,
            Act::Url(s) => f.url = s,
            Act::User(s) => f.user = s,
            Act::Token(s) => f.token = s,
            Act::PickFolder => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("Choose the folder this workspace works in")
                            .pick_folder()
                            .await
                            .map(|f| f.path().to_path_buf())
                    },
                    move |p| msg(Act::Folder(p)),
                )
            }
            Act::Folder(p) => {
                if let Some(p) = p {
                    if f.name.trim().is_empty() {
                        f.name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    }
                    f.folder = Some(p);
                }
            }
            Act::PickParent => {
                return Task::perform(
                    async {
                        rfd::AsyncFileDialog::new()
                            .set_title("Where should the repository be cloned?")
                            .pick_folder()
                            .await
                            .map(|f| f.path().to_path_buf())
                    },
                    move |p| msg(Act::Parent(p)),
                )
            }
            Act::Parent(p) => {
                if let Some(p) = p {
                    f.parent = p;
                }
            }
            Act::List => {
                let token = f.token.0.trim().to_string();
                if token.is_empty() {
                    f.error = "Enter an access token first, then your repositories can be listed.".into();
                    return Task::none();
                }
                f.busy = Some("Asking GitHub for your repositories…");
                f.error.clear();
                let turn = f.turn;
                return Task::perform(repositories(token), move |r| msg(Act::Listed(turn, r)));
            }
            Act::Listed(turn, r) => {
                if turn == f.turn {
                    f.busy = None;
                    match r {
                        Ok(v) if v.is_empty() => f.error = "That token can't see any repositories.".into(),
                        Ok(v) => f.repos = v,
                        Err(e) => f.error = e,
                    }
                }
            }
            Act::Choose(url) => {
                f.url = url;
                f.repos.clear();
            }
            Act::Create => {
                if f.busy.is_some() {
                    return Task::none();
                }
                f.error.clear();
                let name = f.name.trim().to_string();
                match f.kind {
                    Kind::Empty => {
                        if name.is_empty() {
                            f.error = "Give the workspace a name.".into();
                            return Task::none();
                        }
                        return self.create_workspace(&name, "");
                    }
                    Kind::Folder => {
                        let Some(dir) = f.folder.clone() else {
                            f.error = "Choose a folder.".into();
                            return Task::none();
                        };
                        let name = if name.is_empty() {
                            dir.file_name()
                                .map(|n| n.to_string_lossy().to_string())
                                .unwrap_or_else(|| "Workspace".into())
                        } else {
                            name
                        };
                        return self.create_workspace(&name, &dir.to_string_lossy());
                    }
                    Kind::Clone => {
                        if !git::available() {
                            f.error = "Git is not installed on this PC. Install it from git-scm.com, then restart Nightperch.".into();
                            return Task::none();
                        }
                        let (url, inside) = tidy_url(&f.url);
                        let folder = repo_name(&url);
                        if url.is_empty() || folder.is_empty() {
                            f.error = "Enter the repository's address.".into();
                            return Task::none();
                        }
                        let typed = (!f.token.0.trim().is_empty())
                            .then(|| (f.user.trim().to_string(), f.token.0.trim().to_string()));
                        let auth = typed.or(inside);
                        let dest = f.parent.join(&folder);
                        let name = if name.is_empty() { folder } else { name };
                        f.busy = Some("Cloning… large repositories take a while. You can close this; it carries on.");
                        // the form lets go of the token as soon as git has it
                        f.token = Secret::default();
                        f.url = url.clone();
                        let turn = f.turn;
                        return Task::perform(
                            async move {
                                tokio::task::spawn_blocking(move || {
                                    git::clone_into(&url, &dest, auth.as_ref().map(|(u, t)| (u.as_str(), t.as_str())))
                                        .map(|_| dest)
                                })
                                .await
                                .map_err(|e| e.to_string())
                                .and_then(|r| r)
                            },
                            move |r| msg(Act::Cloned(turn, name.clone(), r)),
                        );
                    }
                }
            }
        }
        Task::none()
    }

    pub fn new_ws_layer(&self) -> Option<El<'_>> {
        let f = self.new_ws.as_ref()?;
        let act = |a: Act| Msg::NewWs(a);
        let field = |ph: &str, v: &str, f: fn(String) -> Act| {
            text_input(ph, v)
                .on_input(move |s| Msg::NewWs(f(s)))
                .on_submit(Msg::NewWs(Act::Create))
                .padding(pad(10.0, 13.0))
                .size(13.5)
                .font(sans())
                .style(theme::input_style)
        };
        let label = |t: &str| txt(t.to_string(), 12.0, MUTED);
        let mut kinds = row![].spacing(6);
        for (i, (k, l)) in
            [(Kind::Empty, "Empty"), (Kind::Folder, "From a folder"), (Kind::Clone, "Clone a repository")]
                .into_iter()
                .enumerate()
        {
            kinds = kinds.push(self.tap(
                &format!("nwk{i}"),
                txt(l, 12.5, if f.kind == k { TEXT } else { MUTED }),
                Some(act(Act::Kind(k))),
                Look::chip(f.kind == k).p(pad(7.0, 13.0)),
            ));
        }
        let mut body: Column<'_, Msg> = column![bold("New workspace", 17.0, TEXT), kinds].spacing(14);
        let pick = |key: &str, shown: String, msg: Msg| {
            row![
                txt(shown, 12.5, TEXT).width(Length::Fill),
                self.btn(key, Some("folder"), "Choose…", Some(msg), Look::tonal().p(pad(6.0, 12.0)), TEXT)
            ]
            .spacing(10)
            .align_y(Alignment::Center)
        };
        match f.kind {
            Kind::Empty => {
                body = body
                    .push(txt("Its own threads, documents and settings, with no folder.", 12.5, FAINT))
                    .push(field("Name", &f.name, Act::Name))
            }
            Kind::Folder => {
                let shown =
                    f.folder.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "No folder chosen".into());
                body = body
                    .push(txt("Models can read, write and run commands in this folder, and nowhere else.", 12.5, FAINT))
                    .push(pick("nw-folder", shown, act(Act::PickFolder)))
                    .push(field("Name (the folder's, if left empty)", &f.name, Act::Name));
            }
            Kind::Clone => {
                body = body.push(
                    column![
                        label("Repository"),
                        field("https://github.com/owner/repo  or  owner/repo", &f.url, Act::Url)
                    ]
                    .spacing(5),
                );
                let token = text_input("Personal access token (only for private repositories)", &f.token.0)
                    .secure(true)
                    .on_input(|s| Msg::NewWs(Act::Token(Secret(s))))
                    .padding(pad(10.0, 13.0))
                    .size(13.5)
                    .font(sans())
                    .style(theme::input_style);
                body = body.push(column![label("Sign in (optional)"), field("Username (not needed with a GitHub token)", &f.user, Act::User), token,
                    txt("Sent only to the repository's host, never saved and never shown to a model. Pushing later needs your own Git sign-in.", 11.5, FAINT)].spacing(5));
                body = body.push(self.btn(
                    "nw-list",
                    Some("search"),
                    "List my GitHub repositories",
                    Some(act(Act::List)),
                    Look::tonal().p(pad(6.0, 12.0)),
                    TEXT,
                ));
                if !f.repos.is_empty() {
                    let mut list: Column<'_, Msg> = column![].spacing(2);
                    let typed = f.url.trim().to_lowercase();
                    for (i, (name, url, private)) in f
                        .repos
                        .iter()
                        .filter(|r| {
                            typed.is_empty() || r.0.to_lowercase().contains(&typed) || r.1.to_lowercase() == typed
                        })
                        .take(100)
                        .enumerate()
                    {
                        let line = row![
                            txt(name.clone(), 13.0, TEXT).width(Length::Fill),
                            txt(if *private { "private" } else { "public" }, 11.0, FAINT)
                        ]
                        .spacing(8);
                        list = list.push(self.tap(
                            &format!("nwr{i}"),
                            line,
                            Some(act(Act::Choose(url.clone()))),
                            Look { pad: pad(7.0, 10.0), radius: 8.0, ..Look::ghost() }.w(Length::Fill),
                        ));
                    }
                    body = body.push(container(scrollable(list).style(theme::scroll_style)).max_height(150));
                }
                let folder = repo_name(&tidy_url(&f.url).0);
                let shown =
                    f.parent.join(if folder.is_empty() { "<repository>".into() } else { folder }).display().to_string();
                body =
                    body.push(column![label("Clone into"), pick("nw-parent", shown, act(Act::PickParent))].spacing(5));
                body = body.push(field("Workspace name (the repository's, if left empty)", &f.name, Act::Name));
            }
        }
        if let Some(b) = f.busy {
            body = body.push(
                row![self.spinner(16.0), txt(b, 12.5, MUTED).width(Length::Fill)]
                    .spacing(10)
                    .align_y(Alignment::Center),
            );
        }
        if !f.error.is_empty() {
            body = body.push(txt(short(&f.error, 400), 12.5, RED));
        }
        let ok = if f.kind == Kind::Clone { "Clone and create" } else { "Create" };
        body = body.push(
            row![
                space().width(Length::Fill),
                self.btn("nw-no", None, "Cancel", Some(act(Act::Close)), Look::tonal().p(pad(8.0, 16.0)), TEXT),
                self.btn(
                    "nw-ok",
                    None,
                    ok,
                    f.busy.is_none().then(|| act(Act::Create)),
                    Look::primary().p(pad(8.0, 18.0)),
                    ON_PRIMARY
                )
            ]
            .spacing(8),
        );
        let card = mouse_area(
            container(scrollable(body).style(theme::scroll_style))
                .width(Length::Fixed(520.0))
                .max_height(660)
                .padding(22)
                .style(theme::floating(hex(0x222226), 20.0)),
        )
        .on_press(act(Act::Ignore));
        let shade = mouse_area(container(space()).width(Length::Fill).height(Length::Fill).style(|_| {
            container::Style { background: Some(iced::Color { a: 0.55, ..Color::BLACK }.into()), ..Default::default() }
        }))
        .on_press(act(Act::Close));
        Some(stack![shade, container(card).center_x(Length::Fill).center_y(Length::Fill)].into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn addresses_are_tidied_and_named() {
        assert_eq!(tidy_url(" owner/repo "), ("https://github.com/owner/repo".to_string(), None));
        assert_eq!(
            tidy_url("https://me:tok@host.example/a/b.git"),
            ("https://host.example/a/b.git".to_string(), Some(("me".into(), "tok".into())))
        );
        assert_eq!(tidy_url("git@github.com:a/b.git").0, "git@github.com:a/b.git");
        assert_eq!(repo_name("https://github.com/a/My-Repo.git/"), "My-Repo");
        assert_eq!(repo_name("https://github.com/a/.."), "");
        assert_eq!(format!("{:?}", Secret("hunter2".into())), "Secret(…)");
    }
}
