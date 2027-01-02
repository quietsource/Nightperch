//! What a phone needs to reach this PC's API server: the addresses it answers at, on the home
//! network and over Tailscale, and a link carrying them that can be scanned as a code.
use std::net::{IpAddr, UdpSocket};
use std::process::Command;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Addresses {
    pub lan: Option<IpAddr>,
    /// this PC on the tailnet, when Tailscale is connected
    pub tailscale: Option<IpAddr>,
    /// its name there, which stays the same
    pub name: Option<String>,
}

/// Looks the addresses up. It runs `tailscale`, so not on the window's thread.
pub fn addresses() -> Addresses {
    let mut found = Addresses { lan: lan(), ..Default::default() };
    if let Some((ip, name)) = tailscale() {
        (found.tailscale, found.name) = (ip, name);
    }
    found
}

/// The address the network sees. Connecting a UDP socket sends nothing; it only picks a route.
fn lan() -> Option<IpAddr> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:9").ok()?;
    let ip = socket.local_addr().ok()?.ip();
    (!ip.is_unspecified() && !ip.is_loopback()).then_some(ip)
}

fn tailscale() -> Option<(Option<IpAddr>, Option<String>)> {
    let installed = [
        "tailscale",
        r"C:\Program Files\Tailscale\tailscale.exe",
        "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
    ];
    installed.iter().find_map(|program| {
        let mut command = Command::new(program);
        command.args(["status", "--json"]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            command.creation_flags(CREATE_NO_WINDOW);
        }
        let out = command.output().ok().filter(|o| o.status.success())?;
        read(&out.stdout)
    })
}

fn read(status: &[u8]) -> Option<(Option<IpAddr>, Option<String>)> {
    let v: serde_json::Value = serde_json::from_slice(status).ok()?;
    if v["BackendState"] != "Running" {
        return None;
    }
    let ip = v["Self"]["TailscaleIPs"]
        .as_array()?
        .iter()
        .filter_map(|a| a.as_str()?.parse::<IpAddr>().ok())
        .find(IpAddr::is_ipv4);
    let name = v["Self"]["DNSName"].as_str().map(|n| n.trim_end_matches('.').to_string()).filter(|n| !n.is_empty());
    (ip.is_some() || name.is_some()).then_some((ip, name))
}

/// `nightperch://pair?key=...&at=host:port`, the home address first.
pub fn link(found: &Addresses, port: u16, key: &str) -> Option<String> {
    let at: String = [found.lan.map(|a| a.to_string()), found.tailscale.map(|a| a.to_string()), found.name.clone()]
        .into_iter()
        .flatten()
        .map(|host| format!("&at={host}:{port}"))
        .collect();
    (!at.is_empty()).then(|| format!("nightperch://pair?key={key}{at}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_tailscale_and_writes_the_link() {
        let status = br#"{"BackendState":"Running","Self":{"TailscaleIPs":["100.64.0.7","fd7a::7"],"DNSName":"desk.tail1.ts.net."}}"#;
        let (tailscale, name) = read(status).unwrap();
        assert!(read(br#"{"BackendState":"Stopped"}"#).is_none());
        let found = Addresses { lan: "192.168.1.5".parse().ok(), tailscale, name };
        assert_eq!(
            link(&found, 11500, "np-1").unwrap(),
            "nightperch://pair?key=np-1&at=192.168.1.5:11500&at=100.64.0.7:11500&at=desk.tail1.ts.net:11500"
        );
        assert!(link(&Addresses::default(), 11500, "np-1").is_none());
    }
}
