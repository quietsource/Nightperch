//! The API server for other programs: turning it on and off, and its settings.
use super::*;

impl App {
    pub(super) fn api_msg(&mut self, msg: Msg) -> Task<Msg> {
        match msg {
            Msg::ApiToggle => self.settings.api.enabled = !self.settings.api.enabled,
            Msg::ApiNetwork => self.settings.api.network = !self.settings.api.network,
            Msg::ApiNewKey => self.settings.api.key = crate::apiserver::new_key(),
            Msg::ApiPortTyped(s) => {
                self.api_port = s.chars().filter(char::is_ascii_digit).take(5).collect();
                return Task::none();
            }
            Msg::ApiPortSave => match self.api_port.parse::<u16>() {
                Ok(port) if port >= 1024 => self.settings.api.port = port,
                _ => {
                    self.api_port = self.settings.api.port.to_string();
                    self.toast("Choose a port from 1024 to 65535.", true);
                    return Task::none();
                }
            },
            // `update` sends only the messages above
            _ => return Task::none(),
        }
        if self.settings.api.key.is_empty() {
            self.settings.api.key = crate::apiserver::new_key();
        }
        self.save_settings();
        self.sync_api_server()
    }

    /// Bring the server in line with its settings, and the engine up behind it.
    pub(super) fn sync_api_server(&mut self) -> Task<Msg> {
        // the old one first, to free its port
        self.api_server = None;
        self.api_error = None;
        if !self.settings.api.enabled || !self.eng_installed {
            return Task::none();
        }
        match crate::apiserver::start(&self.settings.api) {
            Ok(server) => {
                self.api_server = Some(server);
                self.start_engine()
            }
            Err(why) => {
                self.api_error = Some(why);
                Task::none()
            }
        }
    }
}
