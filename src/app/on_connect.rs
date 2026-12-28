//! Online endpoints and MCP servers.
use super::*;

impl App {
    pub(super) fn connect_msg(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            Msg::ConnAdd(api) => {
                self.conn_add = Some(api);
                self.anims.snap("sheet", 0.0, 1.0);
            }
            Msg::ConnTab(page) => {
                self.conn_tab = page;
                self.go(Screen::Connect);
            }
            Msg::OpenEndpoints => {
                self.pop = None;
                self.conn_tab = 2;
                self.go(Screen::Connect);
            }
            Msg::EpKind(k) => self.ep_kind = k,
            Msg::EpName(v) => self.ep_name = v,
            Msg::EpBase(v) => self.ep_base = v,
            Msg::EpKey(v) => self.ep_key = v,
            Msg::EpModelsTxt(v) => self.ep_models = v,
            Msg::EpCtx(v) => self.ep_ctx = v.chars().filter(|c| c.is_ascii_digit()).collect(),
            Msg::EpPreset(i) => {
                self.conn_add = Some(true);
                self.anims.snap("sheet", 0.0, 1.0);
                let p = EP_PRESETS[i];
                self.ep_name = p.0.into();
                self.ep_kind = p.1.into();
                self.ep_base = p.2.into();
            }
            Msg::EpAdd => {
                if self.ep_base.trim().is_empty() {
                    self.toast("Enter the endpoint's base URL.", true);
                    return Task::none();
                }
                let name = if self.ep_name.trim().is_empty() {
                    self.ep_base
                        .trim()
                        .trim_start_matches("https://")
                        .trim_start_matches("http://")
                        .split('/')
                        .next()
                        .unwrap_or("endpoint")
                        .to_string()
                } else {
                    self.ep_name.trim().to_string()
                };
                let models: Vec<String> = self
                    .ep_models
                    .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                self.conn_add = None;
                let ep = llm::Endpoint {
                    id: crate::data::new_id(),
                    name,
                    kind: self.ep_kind.clone(),
                    base: self.ep_base.trim().into(),
                    key: self.ep_key.trim().into(),
                    models,
                    ctx: self.ep_ctx.parse().ok().filter(|n| *n >= 1024).unwrap_or(128_000),
                };
                let id = ep.id.clone();
                self.settings.endpoints.push(ep.clone());
                self.save_settings();
                self.ep_name.clear();
                self.ep_base.clear();
                self.ep_key.clear();
                self.ep_models.clear();
                self.ep_busy.insert(id.clone());
                return Task::perform(llm::list_models(ep), move |r| Msg::EpModels(id.clone(), r));
            }
            Msg::EpRefresh(id) => {
                let Some(ep) = self.settings.endpoints.iter().find(|e| e.id == id).cloned() else {
                    return Task::none();
                };
                self.ep_busy.insert(id.clone());
                self.ep_err.remove(&id);
                return Task::perform(llm::list_models(ep), move |r| Msg::EpModels(id.clone(), r));
            }
            Msg::EpModels(id, r) => {
                self.ep_busy.remove(&id);
                match r {
                    Ok(ms) => {
                        if let Some(e) = self.settings.endpoints.iter_mut().find(|e| e.id == id) {
                            for m in ms {
                                if !e.models.contains(&m) {
                                    e.models.push(m);
                                }
                            }
                            e.models.sort();
                        }
                        self.ep_err.remove(&id);
                        self.save_settings();
                    }
                    Err(e) => {
                        self.ep_err.insert(id, e);
                    }
                }
            }
            Msg::EpDelete(id) => {
                self.settings.endpoints.retain(|e| e.id != id);
                if self.settings.active_remote.as_ref().map(|(e, _)| *e == id).unwrap_or(false) {
                    self.settings.active_remote = None;
                    self.server = Server::Off;
                    self.loaded_ctx = 0;
                }
                self.save_settings();
            }
            Msg::UseRemote(id, model) => {
                self.talk.picker = None;
                let Some(ep) = self.settings.endpoints.iter().find(|e| e.id == id).cloned() else {
                    return Task::none();
                };
                self.pop = None;
                runtime::stop();
                self.settings.active_remote = Some((id, model.clone()));
                self.settings.active_model = None;
                self.save_settings();
                self.server = Server::On { port: 0, model: model.clone() };
                self.loaded_ctx = ep.ctx.max(1024);
                self.toast(format!("Using {model} via {}", ep.name), false);
            }
            // ---------------- mcp
            Msg::McpName(s) => self.mcp_name = s,
            Msg::McpCmd(s) => self.mcp_cmd = s,
            Msg::McpArgs(s) => self.mcp_args = s,
            Msg::McpEnv(s) => self.mcp_env = s,
            Msg::McpUrl(s) => self.mcp_url = s,
            Msg::McpTransport(h) => self.mcp_http = h,
            Msg::McpPreset(i) => {
                self.conn_add = Some(false);
                self.anims.snap("sheet", 0.0, 1.0);
                let p = MCP_PRESETS[i];
                self.mcp_name = p.0.to_lowercase().replace(' ', "-");
                self.mcp_cmd = p.1.into();
                self.mcp_args = p.2.into();
                self.mcp_http = false;
                self.mcp_env = if p.0 == "Blender" { "DISABLE_TELEMETRY=true".into() } else { String::new() };
            }
            Msg::McpAdd => {
                if self.mcp_name.trim().is_empty()
                    || (self.mcp_http && self.mcp_url.trim().is_empty())
                    || (!self.mcp_http && self.mcp_cmd.trim().is_empty())
                {
                    self.toast("Give the server a name and a command (or URL).", true);
                    return Task::none();
                }
                self.conn_add = None;
                let s = McpServer {
                    id: crate::data::new_id(),
                    name: self.mcp_name.trim().to_string(),
                    transport: if self.mcp_http { "http".into() } else { "stdio".into() },
                    command: self.mcp_cmd.trim().into(),
                    args: self.mcp_args.trim().into(),
                    env: self.mcp_env.replace(';', "\n"),
                    url: self.mcp_url.trim().into(),
                    enabled: true,
                };
                self.store.save_mcp(&s);
                self.mcp_name.clear();
                self.mcp_cmd.clear();
                self.mcp_args.clear();
                self.mcp_env.clear();
                self.mcp_url.clear();
                self.mcp_busy.insert(s.id.clone());
                let id = s.id.clone();
                return Task::perform(mcp::connect(s), move |r| Msg::McpDone(id.clone(), r));
            }
            Msg::McpToggle(id) => {
                if let Some(mut s) = self.store.mcp_servers().into_iter().find(|s| s.id == id) {
                    if mcp::connected(&id) {
                        mcp::disconnect(&id);
                        s.enabled = false;
                        self.store.save_mcp(&s);
                    } else {
                        s.enabled = true;
                        self.store.save_mcp(&s);
                        self.mcp_busy.insert(id.clone());
                        let i2 = id.clone();
                        return Task::perform(mcp::connect(s), move |r| Msg::McpDone(i2.clone(), r));
                    }
                }
            }
            Msg::McpDelete(id) => {
                mcp::disconnect(&id);
                self.store.delete_mcp(&id);
            }
            Msg::McpDone(id, r) => {
                self.mcp_busy.remove(&id);
                match r {
                    Ok(n) => {
                        self.toast(format!("Connected — {n} tool{} available.", if n == 1 { "" } else { "s" }), false)
                    }
                    Err(e) => self.toast(format!("MCP: {}", e.lines().next().unwrap_or("failed")), true),
                }
            }
            // `update` sends only the messages above
            _ => {}
        }
        Task::none()
    }
}
