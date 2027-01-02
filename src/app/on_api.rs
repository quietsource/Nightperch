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
            Msg::ApiPairing(found) => {
                self.pairing = Some(found);
                self.show_pairing_code();
                return Task::none();
            }
            Msg::ApiShowCode => {
                self.pairing_shown = !self.pairing_shown;
                self.show_pairing_code();
                return if self.pairing_shown { find_addresses() } else { Task::none() };
            }
            // `update` sends only the messages above
            _ => return Task::none(),
        }
        if self.settings.api.key.is_empty() {
            self.settings.api.key = crate::apiserver::new_key();
        }
        self.save_settings();
        let task = self.sync_api_server();
        self.show_pairing_code();
        task
    }

    /// Draw the code a phone scans, from the addresses and key as they are now.
    fn show_pairing_code(&mut self) {
        let api = &self.settings.api;
        self.pairing_code = self
            .pairing
            .as_ref()
            .filter(|_| self.pairing_shown && api.enabled && api.network)
            .and_then(|found| crate::pairing::link(found, api.port, &api.key))
            .and_then(|link| iced::widget::qr_code::Data::new(link).ok());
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
                let start = self.start_engine();
                if self.settings.api.network {
                    Task::batch([start, find_addresses()])
                } else {
                    start
                }
            }
            Err(why) => {
                self.api_error = Some(why);
                Task::none()
            }
        }
    }
}

fn find_addresses() -> Task<Msg> {
    Task::perform(
        async { tokio::task::spawn_blocking(crate::pairing::addresses).await.unwrap_or_default() },
        Msg::ApiPairing,
    )
}
