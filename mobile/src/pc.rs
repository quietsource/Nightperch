//! Nightperch on the person's PC answering for the phone. The PC's API server is reached at
//! whichever of its addresses answers: on the home network, or over Tailscale from anywhere.
use crate::llm;
use crate::store::Settings;
use std::time::Duration;

/// The provider id that means "my PC".
pub const ID: &str = "pc";
/// A model name the PC's server takes to mean whatever is chosen there.
pub const THEIR_CHOICE: &str = "nightperch";

/// A pairing link as the desktop shows it:
/// `nightperch://pair?key=...&at=192.168.1.20:11500&at=100.64.0.2:11500`
pub fn parse_link(link: &str) -> Option<(Vec<String>, String)> {
    let url = reqwest::Url::parse(link.trim()).ok()?;
    if url.scheme() != "nightperch" || url.host_str() != Some("pair") {
        return None;
    }
    let mut addresses = vec![];
    let mut key = String::new();
    for (name, value) in url.query_pairs() {
        match &*name {
            "key" => key = value.into_owned(),
            "at" if valid(&value) => addresses.push(value.into_owned()),
            _ => {}
        }
    }
    (!addresses.is_empty() && !key.is_empty()).then_some((addresses, key))
}

/// A host and a port and nothing else.
fn valid(address: &str) -> bool {
    address.rsplit_once(':').is_some_and(|(host, port)| {
        !host.is_empty()
            && host.chars().all(|c| c.is_ascii_alphanumeric() || ".-[]:".contains(c))
            && port.parse::<u16>().is_ok_and(|p| p > 0)
    })
}

/// Ask every address at once; the first to answer is used, with the models it offers.
pub async fn find(addresses: Vec<String>, key: String) -> Result<(String, Vec<String>), String> {
    if addresses.is_empty() {
        return Err("No PC is connected. Add it under Models.".into());
    }
    let asks = addresses.into_iter().map(|address| {
        let key = key.clone();
        Box::pin(async move {
            let base = format!("http://{address}/v1");
            let answer = llm::http()
                .get(format!("{base}/models"))
                .bearer_auth(&key)
                .timeout(Duration::from_secs(8))
                .send()
                .await
                .map_err(|_| "Your PC did not answer. Is it on, with the API server on? Away from home, Tailscale has to be on too.".to_string())?;
            match answer.status().as_u16() {
                200 => {}
                401 => return Err("Your PC refused the key. Pair with it again.".to_string()),
                503 => return Err("Nightperch on your PC is still starting.".to_string()),
                other => return Err(format!("Your PC answered HTTP {other}.")),
            }
            let listed: serde_json::Value = answer.json().await.map_err(|e| e.to_string())?;
            let models = listed["data"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|m| m["id"].as_str().map(String::from))
                .collect();
            Ok::<_, String>((base, models))
        })
    });
    futures::future::select_ok(asks).await.map(|(found, _)| found)
}

pub async fn engine(s: &Settings) -> Result<llm::Engine, String> {
    let (base, _) = find(s.pc_addresses.clone(), s.pc_key.clone()).await?;
    let model = if s.remote_model.is_empty() { THEIR_CHOICE.into() } else { s.remote_model.clone() };
    let ep = llm::Endpoint {
        id: ID.into(),
        name: "My PC".into(),
        kind: "openai".into(),
        base,
        key: s.pc_key.clone(),
        ..Default::default()
    };
    Ok(llm::Engine::Remote(llm::Remote { ep, model, effort: String::new() }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_pairing_link() {
        let (at, key) = parse_link("nightperch://pair?key=np-abc&at=192.168.1.20:11500&at=pc.tail1.ts.net:11500&at=bad/x:1").unwrap();
        assert_eq!(key, "np-abc");
        assert_eq!(at, ["192.168.1.20:11500", "pc.tail1.ts.net:11500"]);
        assert!(parse_link("https://pair?key=a&at=h:1").is_none());
        assert!(parse_link("nightperch://pair?at=h:1").is_none());
    }
}
