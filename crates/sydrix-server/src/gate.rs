//! Who may use the server. It has no passwords: it relies on being reached by programs of this Mac
//! only. A web page is none of them, though its browser runs here, and it has two ways in:
//!
//! - It asks 127.0.0.1 directly. The browser then says which page it is in `Origin`, and where it
//!   leaves that out, that the request comes from another site in `Sec-Fetch-Site`.
//! - Its own name is made to point to 127.0.0.1 (DNS rebinding), so that the browser takes the
//!   server for a part of the page's site. But then that name is in `Host`.
//!
//! Programs other than browsers send neither `Origin` nor `Sec-Fetch-Site`, and as `Host` the
//! address that they were given.

use std::net::IpAddr;

use axum::http::uri::Authority;
use axum::http::{HeaderMap, HeaderName, Uri, header};

const SEC_FETCH_SITE: HeaderName = HeaderName::from_static("sec-fetch-site");

#[derive(Debug, Clone, Default)]
pub struct Gate {
    /// Names of this server besides those that always mean this machine.
    names: Vec<String>,
    /// Other machines can reach it.
    open: bool,
}

/// The host in `text` (`host`, `host:port` or `[v6]:port`) as names are compared.
fn host_of(text: &str) -> Option<String> {
    let authority: Authority = text.parse().ok()?;
    let host = authority.host().trim_start_matches('[');
    let host = host.trim_end_matches([']', '.']);
    (!host.is_empty()).then(|| host.to_ascii_lowercase())
}

fn is_this_machine(host: &str) -> bool {
    match host.parse::<IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(_) => host == "localhost" || host.ends_with(".localhost"),
    }
}

impl Gate {
    /// For a server that listens on `address` and is also called `names`, by a proxy for example.
    pub fn new(address: &str, names: &[String]) -> Self {
        let names = names.iter().map(String::as_str).chain([address]);
        Self {
            names: names.filter_map(host_of).collect(),
            open: host_of(address).is_none_or(|host| !is_this_machine(&host)),
        }
    }

    /// Why the server does not answer a request with these headers; `None` if it does.
    pub fn refusal(&self, headers: &HeaderMap) -> Option<String> {
        let host = match headers.get(header::HOST) {
            // Every browser sends one.
            None => None,
            Some(value) => match value.to_str().ok().and_then(host_of) {
                Some(host) if self.is_ours(&host) => Some(host),
                _ => return Some(refused("host", value.as_bytes())),
            },
        };
        if let Some(origin) = headers.get(header::ORIGIN) {
            let ours = (origin.to_str().ok()).is_some_and(|o| self.may_ask(o, host.as_deref()));
            return (!ours).then(|| refused("origin", origin.as_bytes()));
        }
        let site = headers.get(SEC_FETCH_SITE)?;
        (site == "cross-site").then(|| "requests from other web sites are refused".into())
    }

    /// Whether `host` can only mean this server. An address can: a page that was loaded from it was
    /// loaded from here. In a network where everybody can reach the server, so can a name that only
    /// that network gives out.
    fn is_ours(&self, host: &str) -> bool {
        host.parse::<IpAddr>().is_ok()
            || is_this_machine(host)
            || self.names.iter().any(|name| name == host)
            || (self.open && host.ends_with(".local"))
    }

    /// Whether a page of `origin` may use the server that it calls `host`: one of this machine, or
    /// of the server's own host. Programs that are built like browsers have schemes of their own
    /// (`tauri://localhost`), which no web page can claim. `null` is a page that hides its origin.
    fn may_ask(&self, origin: &str, host: Option<&str>) -> bool {
        let Ok(uri) = origin.parse::<Uri>() else {
            return false;
        };
        let Some(scheme) = uri.scheme_str() else {
            return false;
        };
        if !matches!(scheme, "http" | "https") {
            return true;
        }
        let page = uri.authority().and_then(|a| host_of(a.as_str()));
        page.is_some_and(|page| {
            is_this_machine(&page) || Some(page.as_str()) == host || self.names.contains(&page)
        })
    }
}

fn refused(what: &str, value: &[u8]) -> String {
    let value = String::from_utf8_lossy(value);
    format!(
        "requests with the {what} {value} are refused, because a web page could send them; if this \
         is a name of your own for this server, start it with --allow-host"
    )
}

#[cfg(test)]
mod tests {
    use axum::http::HeaderValue;

    use super::*;

    fn passes(gate: &Gate, headers: &[(&'static str, &str)]) -> bool {
        let map = headers.iter().filter_map(|(name, value)| {
            let value = HeaderValue::from_str(value).ok()?;
            Some((HeaderName::from_static(name), value))
        });
        gate.refusal(&map.collect()).is_none()
    }

    #[test]
    fn programs_of_this_machine_pass() {
        let gate = Gate::new("127.0.0.1", &[]);
        assert!(passes(&gate, &[]));
        for host in [
            "127.0.0.1:8765",
            "localhost:8765",
            "LOCALHOST",
            "localhost.",
            "[::1]:8765",
            "app.localhost:8765",
        ] {
            assert!(passes(&gate, &[("host", host)]), "{host}");
        }
    }

    #[test]
    fn a_name_that_somebody_else_can_point_here_does_not_pass() {
        let gate = Gate::new("127.0.0.1", &[]);
        for host in [
            "evil.example",
            "evil.example:8765",
            "localhost.evil.example",
            "127.0.0.1.evil.example",
            "mac.local",
            "",
            "a b",
        ] {
            assert!(!passes(&gate, &[("host", host)]), "{host}");
        }
    }

    #[test]
    fn pages_of_other_sites_do_not_pass() {
        let gate = Gate::new("127.0.0.1", &[]);
        let from = |origin| passes(&gate, &[("host", "127.0.0.1:8765"), ("origin", origin)]);
        for origin in [
            "https://evil.example",
            "http://localhost.evil.example",
            "http://192.0.2.7",
            "null",
            "",
        ] {
            assert!(!from(origin), "{origin}");
        }
        for origin in [
            "http://localhost:3000",
            "http://127.0.0.1:8765",
            "http://[::1]:3000",
            "tauri://localhost",
            "vscode-webview://0a1b2c",
        ] {
            assert!(from(origin), "{origin}");
        }
    }

    #[test]
    fn a_request_without_origin_can_still_be_from_another_site() {
        let gate = Gate::new("127.0.0.1", &[]);
        assert!(!passes(&gate, &[("sec-fetch-site", "cross-site")]));
        for site in ["none", "same-origin", "same-site"] {
            assert!(passes(&gate, &[("sec-fetch-site", site)]), "{site}");
        }
        // The origin says more.
        let page = ("origin", "http://localhost:3000");
        assert!(passes(&gate, &[page, ("sec-fetch-site", "cross-site")]));
    }

    #[test]
    fn names_of_the_server_pass_as_host_and_as_origin() {
        let gate = Gate::new("127.0.0.1", &["llm.example.com".into()]);
        let origin = ("origin", "https://llm.example.com");
        assert!(passes(&gate, &[("host", "llm.example.com"), origin]));
        assert!(!passes(&gate, &[("host", "other.example.com")]));
        assert!(passes(
            &Gate::new("mac.lan", &[]),
            &[("host", "mac.lan:80")]
        ));
    }

    #[test]
    fn in_a_network_the_names_of_that_network_pass() {
        let gate = Gate::new("0.0.0.0", &[]);
        assert!(passes(&gate, &[("host", "my-mac.local:8765")]));
        assert!(passes(&gate, &[("host", "192.168.1.5:8765")]));
        let own = ("origin", "http://192.168.1.5:3000");
        assert!(passes(&gate, &[("host", "192.168.1.5:8765"), own]));
        assert!(!passes(&gate, &[("host", "evil.example")]));
        assert!(!passes(&gate, &[("host", "127.0.0.1"), own]));
    }
}
