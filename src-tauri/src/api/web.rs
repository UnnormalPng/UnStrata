use super::*;

/// The Exa endpoint the native search calls directly. One HTTPS request from this process, no
/// loopback hop, no interpreter.
pub(crate) const EXA_API_URL: &str = "https://api.exa.ai/search";
pub(crate) const WEB_SEARCH_TIMEOUT_SECS: u64 = 10;
pub(crate) const WEB_SEARCH_CONNECT_TIMEOUT_SECS: u64 = 3;
pub(crate) const WEB_SEARCH_MAX_RESULTS: usize = 10;
pub(crate) const WEB_SEARCH_DEFAULT_RESULTS: usize = 5;
pub(crate) const WEB_SEARCH_SNIPPET_CHARS: usize = 600;
// Native page reader: one GET through the pooled client, a hard body cap, a hard text cap.
pub(crate) const WEB_READ_TIMEOUT_SECS: u64 = 10;
pub(crate) const WEB_READ_CONNECT_TIMEOUT_SECS: u64 = 3;
pub(crate) const WEB_READ_BODY_CAP: usize = 2 * 1024 * 1024;
pub(crate) const WEB_READ_TEXT_CAP: usize = 256 * 1024;
/// An optional key file: `Release\data\web_search.json` holding {"apiKey": "..."}. It is read if it
/// exists and never created here; a key in the request body or in EXA_API_KEY wins over it.
pub(crate) const WEB_SEARCH_CONFIG_FILE: &str = "web_search.json";
/// The bounded page-read cache: entries live under the data dir, never beside the exe, one file per
/// digest of the normalized URL, the reader mode and the focus query.
pub(crate) const WEB_CACHE_DIR: &str = "web_cache";
pub(crate) const WEB_CACHE_TTL_SECS: u64 = 1200;
pub(crate) const WEB_CACHE_MAX_ENTRIES: usize = 64;
pub(crate) const WEB_CACHE_MAX_TOTAL_BYTES: u64 = 32 * 1024 * 1024;
pub(crate) const WEB_CACHE_SCHEMA: u32 = 1;
pub(crate) fn wants_web_search(body: &Value) -> bool {
    match body["engine"].as_str() {
        Some("web") | Some("exa") => return true,
        Some(_) => return false,
        None => {}
    }
    if body["q"].as_str().unwrap_or("").trim() != "" || body["pattern"].as_str().unwrap_or("").trim() != "" {
        return false;
    }
    body["query"].as_str().unwrap_or("").trim() != ""
}

/// The pooled client for public search providers. The budget lives on the client, not on the call:
/// 3 s to open the connection, 10 s for the whole exchange. Redirects are revalidated and DNS is
/// guarded; an operator-configured proxy remains a separate trust boundary.
pub(crate) fn exa_client() -> Option<&'static reqwest::Client> {
    static CLIENT: std::sync::OnceLock<Option<reqwest::Client>> = std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(WEB_SEARCH_TIMEOUT_SECS))
                .connect_timeout(std::time::Duration::from_secs(WEB_SEARCH_CONNECT_TIMEOUT_SECS))
                .redirect(guarded_redirect_policy(DomainGate { allow: Vec::new(), deny: Vec::new() }))
                .dns_resolver(std::sync::Arc::new(SsrfGuardResolver))
                .build()
                .ok()
        })
        .as_ref()
}

/// Where the Exa key comes from: the request body first (the UI sends a key typed in Settings ->
/// Tools), then EXA_API_KEY in the environment, then `Release\data\web_search.json`. A key is never
/// written to disk by this route and never logged.
pub(crate) fn exa_api_key(state: &AppState, parsed: &Value) -> Option<String> {
    let from_body = parsed["apiKey"]
        .as_str()
        .or_else(|| parsed["api_key"].as_str())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(String::from);
    if from_body.is_some() {
        return from_body;
    }
    let from_env = std::env::var("EXA_API_KEY").ok().map(|value| value.trim().to_string());
    if from_env.as_deref().filter(|text| !text.is_empty()).is_some() {
        return from_env;
    }
    std::fs::read(state.data_dir.join(WEB_SEARCH_CONFIG_FILE))
        .ok()
        .and_then(|raw| {
            // A file an external editor saved with a UTF-8 BOM still reads its key: the strip is
            // the same one every other config reader in this release carries.
            let body: &[u8] = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&raw);
            serde_json::from_slice::<Value>(body).ok()
        })
        .and_then(|config| {
            config["apiKey"]
                .as_str()
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(String::from)
        })
}

/// One Exa result cut down to what the model reads: title, URL and a bounded snippet.
pub(crate) fn web_snippet(item: &Value) -> String {
    let raw = item["contents"]["text"]
        .as_str()
        .or_else(|| item["text"].as_str())
        .or_else(|| item["highlights"]["text"][0].as_str())
        .or_else(|| item["highlights"][0]["text"].as_str())
        .unwrap_or("");
    let text = raw.trim();
    if text.chars().count() > WEB_SEARCH_SNIPPET_CHARS {
        text.chars().take(WEB_SEARCH_SNIPPET_CHARS).collect::<String>()
    } else {
        text.to_string()
    }
}

/// Exa answers `{"requestId", "results": [{title, url, text, highlights, publishedDate, score}]}`.
/// UnStrata's own shape is `{"ok", "engine", "results": [{title, url, snippet}]}`, which is what the
/// composer and the tool layer already read, so the answer is normalized rather than passed through.
pub(crate) fn normalize_exa_results(answered: &Value) -> Vec<Value> {
    let Some(list) = answered["results"].as_array() else {
        return Vec::new();
    };
    list
        .iter()
        .map(|item| {
            serde_json::json!({
                "title": item["title"].as_str().unwrap_or("").trim(),
                "url": item["url"].as_str().unwrap_or(""),
                "snippet": web_snippet(item),
                "text": web_snippet(item),
                "publishedDate": item["publishedDate"].as_str().unwrap_or(""),
                "score": item["score"].as_f64().unwrap_or(0.0)
            })
        })
        .collect()
}

/// Exa as one cascade step: the body, the two key headers and the one attempt live here so the
/// cascade can walk past a missing key or a refused endpoint to the next protocol.
async fn search_via_exa(query: &str, num_results: usize, key: String) -> Result<Vec<Value>, String> {
    let payload = serde_json::json!({
        "query": query,
        "numResults": num_results,
        "useAutoprompt": true,
        "contents": { "text": true }
    });
    let Some(client) = exa_client() else {
        return Err(String::from("the hardened Exa client could not be built"));
    };
    let sent = client
        .post(EXA_API_URL)
        .header(reqwest::header::AUTHORIZATION, format!("Bearer {key}"))
        .header("x-api-key", key.as_str())
        .json(&payload)
        .send()
        .await;
    let response = match sent {
        Ok(response) => response,
        Err(err) => {
            let timed_out = err.is_timeout();
            return Err(if timed_out {
                format!("Exa did not answer within {WEB_SEARCH_TIMEOUT_SECS} s")
            } else {
                format!("Exa could not be reached: {err}")
            });
        }
    };
    let code = response.status().as_u16();
    let raw = crate::net_guards::bounded_io::read_response_capped(response, 4 * 1024 * 1024)
        .await
        .map_err(|err| format!("Exa answered {code} and its body could not be read: {err:?}"))?;
    let text = String::from_utf8(raw)
        .map_err(|err| format!("Exa answered {code} and its body was not UTF-8: {err}"))?;
    if code != 200 {
        let detail: String = text.chars().take(300).collect();
        return Err(format!("Exa answered {code}: {}", detail.trim()));
    }
    let answered: Value = serde_json::from_str(&text).map_err(|_| String::from("Exa answered 200 with no JSON body"))?;
    Ok(normalize_exa_results(&answered))
}

/// POST /api/web/search {"query", "num_results" | "numResults", "apiKey"}. This process calls
/// api.exa.ai itself through the shared reqwest pool: 3 s to connect, 10 s for the whole exchange.
/// A timeout is answered 504, an unreachable endpoint 502, an upstream error 502 with the status
/// Exa returned, and a missing key 400 with the reason the person can act on. One attempt, no retry.
pub(crate) async fn native_web_search(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            return (
                serde_json::json!({
                    "status": "error", "ok": false, "results": [],
                    "reason": format!("body is not json: {e}")
                }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let Some(query) = parsed["query"].as_str().map(str::trim).filter(|text| !text.is_empty()) else {
        return (
            serde_json::json!({
                "status": "error", "ok": false, "results": [],
                "reason": "query is required"
            }),
            StatusCode::BAD_REQUEST,
        );
    };
    // Stage 2: the cascade. A named provider walks first, then the configured ones, then the
    // keyless DuckDuckGo as the last resort, so a search works out of the box and a refused or
    // keyless protocol is stepped past with its reason on the record instead of ending the call.
    let config = web_config(state);
    // The count the person stored in Settings wins over the built-in default; a request may still
    // name its own count, clamped into the same 1..=10 band the providers answer in.
    let num_results = parsed["numResults"]
        .as_u64()
        .or_else(|| parsed["num_results"].as_u64())
        .map(|n| (n as usize).clamp(1, WEB_SEARCH_MAX_RESULTS))
        .unwrap_or_else(|| config_result_count(&config));
    let gate = DomainGate::from_config(&config);
    let mut order = search_protocol_order(&config);
    if let Some(name) = parsed["provider"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
        let named = name.to_ascii_lowercase();
        let mut list = vec![named];
        for item in &order {
            if !list.iter().any(|held| *held == *item) {
                list.push(item.clone());
            }
        }
        order = list;
    }
    let mut tried: Vec<Value> = Vec::new();
    for provider in order.iter() {
        let outcome = match provider.as_str() {
            "searxng" => search_via_searxng(state, query, num_results).await,
            "brave" => search_via_brave(state, query, num_results).await,
            "tavily" => search_via_tavily(state, query, num_results).await,
            "exa" => {
                let key = parsed["apiKey"]
                    .as_str()
                    .or_else(|| parsed["api_key"].as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .or_else(|| std::env::var("EXA_API_KEY").ok().map(|value| value.trim().to_string()).filter(|s| !s.is_empty()))
                    .or_else(|| config["apiKey"].as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from));
                match key {
                    Some(key) => search_via_exa(query, num_results, key).await,
                    None => Err(String::from("no Exa API key configured")),
                }
            }
            _ => search_via_ddg(query, num_results).await,
        };
        match outcome {
            Ok(results) => {
                // The domain rules are applied to the rows the provider answered with, so a denied
                // host never reaches the model even when the provider itself does not filter.
                let kept: Vec<Value> = results
                    .into_iter()
                    .filter(|item| {
                        let host = host_of_url(item["url"].as_str().unwrap_or("")).unwrap_or_default();
                        !gate.blocks(&host)
                    })
                    .collect();
                return (
                    serde_json::json!({
                        "status": "ok",
                        "ok": true,
                        "engine": "web",
                        "provider": provider,
                        "query": query,
                        "count": kept.len(),
                        "results": kept,
                        "tried": tried,
                        "writtenBy": "native host, no sidecar"
                    }),
                    StatusCode::OK,
                );
            }
            Err(reason) => {
                tried.push(serde_json::json!({ "provider": provider, "reason": reason }));
            }
        }
    }
    let reason = String::from("no search protocol answered: the keyless DuckDuckGo was the last resort and it came back empty or rate-limited");
    (
        serde_json::json!({
            "status": "error",
            "ok": false,
            "engine": "web",
            "provider": "web",
            "query": query,
            "results": [],
            "tried": tried,
            "reason": reason.clone(),
            "note": reason,
            "writtenBy": "native host, no sidecar"
        }),
        StatusCode::BAD_GATEWAY,
    )
}

/// The host a page reader must never touch. Loopback, private IPv4, link-local (the cloud metadata
/// address lives there), unique-local IPv6 and the names that resolve to them. A host that is not an
/// IP literal is allowed only when it is not one of the reserved names.
pub(crate) fn ssrf_blocked_host(host: &str) -> bool {
    let lowered = host.to_ascii_lowercase();
    if lowered == "localhost"
        || lowered == "0.0.0.0"
        || lowered == "::"
        || lowered == "::1"
        || lowered.ends_with(".local")
        || lowered.ends_with(".localhost")
        || lowered == "metadata.google.internal"
    {
        return true;
    }
    let Ok(ip) = lowered.parse::<std::net::IpAddr>() else {
        return false;
    };
    match ip {
        std::net::IpAddr::V4(v4) => {
            let octets = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_multicast()
                || octets[0] == 10
                || (octets[0] == 172 && (octets[1] & 0xf0) == 16)
                || (octets[0] == 192 && octets[1] == 168)
                || (octets[0] == 169 && octets[1] == 254)
        }
        std::net::IpAddr::V6(v6) => {
            // AUDIT3-006: an IPv4 address wearing IPv6 dress is the same socket. `::ffff:127.0.0.1`
            // and the older `::127.0.0.1` both reach loopback, while `Ipv6Addr::is_loopback` answers
            // only for `::1` - so a page reader could be pointed at this machine's own port, or at a
            // cloud metadata address, by spelling the address in the other family. The mapped half is
            // handed back to the IPv4 rules above instead of being judged as a v6 address.
            let segments = v6.segments();
            if segments[0] == 0
                && segments[1] == 0
                && segments[2] == 0
                && segments[3] == 0
                && segments[4] == 0
                && (segments[5] == 0xffff || segments[5] == 0)
            {
                let folded = std::net::Ipv4Addr::new(
                    ((segments[6] >> 8) & 0xff) as u8,
                    (segments[6] & 0xff) as u8,
                    ((segments[7] >> 8) & 0xff) as u8,
                    (segments[7] & 0xff) as u8,
                );
                return ssrf_blocked_host(&folded.to_string());
            }
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                // fc00::/7 is the unique-local range; fe80::/10 is link-local.
                || (segments[0] & 0xfe00) == 0xfc00
                || (segments[0] & 0xffc0) == 0xfe80
        }
    }
}

/// The redirect budget both readers share: the page reader's own and the spider's are the same number,
/// stated once so a hop limit cannot drift apart between the two doors.
pub(crate) const WEB_MAX_REDIRECT_HOPS: usize = 3;

/// AUDIT3-007: the redirect rule for every outbound page fetch. The stock hop-counting policy counts
/// hops and follows whatever they name, so a public site answering `Location:
/// http://169.254.169.254/` had its hop walked by this process before the address was ever looked at:
/// the socket to the internal address was opened, its status line and headers were read, and only then
/// was the body refused. A side-effecting internal GET therefore ran. This policy decides at the hop
/// instead of after it: a target this host must never touch is refused before the socket, a scheme
/// that is not http or https is refused, and an https page may not hand the chain down to plain http.
///
/// UNIFIED SPRINT Task 1: every hop is now re-validated through `read_page_target` itself, so the
/// full rule - scheme, credentials, normalized host, private-address block - applies to redirects
/// too. This matters because `dns::Resolve` never sees IP literals: a hop to `http://2130706433/`
/// or `http://127.1/` skips resolution entirely and would otherwise reach the socket with only the
/// old host-string check between it and the internal address.
pub(crate) fn guarded_redirect_policy(gate: DomainGate) -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() > WEB_MAX_REDIRECT_HOPS {
            return attempt.error(format!("more than {WEB_MAX_REDIRECT_HOPS} redirects"));
        }
        if let Err(reason) = read_page_target(attempt.url().as_str()) {
            return attempt.error(reason);
        }
        let host = attempt.url().host_str().unwrap_or("").trim_start_matches('[').trim_end_matches(']').to_string();
        if host.is_empty() || gate.blocks(&host) {
            return attempt.error(format!("{host} is outside the configured domain rules"));
        }
        let scheme = attempt.url().scheme();
        let came_from_https = attempt.previous().iter().any(|hop| hop.scheme() == "https");
        if scheme == "http" && came_from_https {
            return attempt.error("an https page may not hand this fetch down to plain http");
        }
        attempt.follow()
    })
}

/// UNIFIED SPRINT Task 1 (BUG-001 hardening): a resolver that refuses to hand back an internal
/// address. The URL-level checks in `read_page_target` judge the name as written; this judges what
/// the name RESOLVES to, so a public domain whose DNS record points at 127.0.0.1, 10.x,
/// 169.254.169.254 or any other private, loopback, link-local, unspecified or multicast address
/// dies before the socket opens. Resolution goes through `tokio::net::lookup_host`, which handles
/// IP literals and names alike, so an attacker-chosen record cannot sneak past either door.
pub(crate) struct SsrfGuardResolver;

impl reqwest::dns::Resolve for SsrfGuardResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(async move {
            let host = name.as_str().to_string();
            let addrs: Vec<std::net::SocketAddr> = match tokio::net::lookup_host((host.as_str(), 0u16)).await {
                Ok(iter) => iter.collect(),
                Err(e) => {
                    return Err(Box::new(e) as Box<dyn std::error::Error + Send + Sync>);
                }
            };
            if addrs.is_empty() {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::AddrNotAvailable,
                    format!("{host} resolved to no address"),
                )) as Box<dyn std::error::Error + Send + Sync>);
            }
            for addr in &addrs {
                let ip = addr.ip();
                if ip.is_multicast() || ssrf_blocked_host(&ip.to_string()) {
                    return Err(Box::new(std::io::Error::new(
                        std::io::ErrorKind::AddrNotAvailable,
                        format!("{host} resolves to {addr}, which is private, loopback, link-local, unspecified or multicast"),
                    )) as Box<dyn std::error::Error + Send + Sync>);
                }
            }
            Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

/// The scheme and host of a URL a reader may fetch. Only http and https, never credentials in the
/// authority, never an empty host.
///
/// UNIFIED SPRINT Task 1 (BUG-001): the URL is now parsed by `reqwest::Url` - the WHATWG parser -
/// instead of by hand. The hand-written splitter saw `http://2130706433/`, `http://127.1/`,
/// `http://0x7f.0.0.1/` and `http://0177.0.0.1/` as harmless public-looking hosts, because each of
/// those is one spelling of 127.0.0.1 once an IPv4 parser has its way with it. The url crate
/// normalizes every shorthand to its dotted-quad or IPv6 form before `host_str()` is ever called,
/// so `ssrf_blocked_host` below judges the address the kernel would actually dial. Username and
/// password are rejected explicitly, and the brackets around an IPv6 literal are already gone by
/// the time `host_str()` answers.
pub(crate) fn read_page_target(raw: &str) -> Result<(String, String), String> {
    let url = reqwest::Url::parse(raw.trim()).map_err(|e| format!("the URL could not be parsed: {e}"))?;
    let scheme = url.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(String::from("only http:// and https:// URLs are readable"));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(String::from("credentials in the URL are refused"));
    }
    let host = url.host_str().ok_or_else(|| String::from("the URL has no host"))?;
    // `Url::host_str` keeps the brackets on an IPv6 literal ("[::1]"); the block list below judges
    // bare addresses, so the brackets come off here. Without this step "[::1]" would parse as a
    // name, miss every rule, and walk straight into loopback.
    let host = host.trim_start_matches('[').trim_end_matches(']').to_string();
    if host.is_empty() {
        return Err(String::from("the URL has no host"));
    }
    if ssrf_blocked_host(host.as_str()) {
        return Err(format!("{host} is a private or loopback address and is never fetched"));
    }
    Ok((scheme.to_string(), host))
}

/// Does the lowered character sequence carry `needle` at `at`? The markers are matched against
/// characters rather than a slice of the lowered string: on a page with text in another script,
/// byte offsets and character offsets part ways, and slicing a string mid-character is a panic.
pub(crate) fn starts_with_at(low: &[char], at: usize, needle: &str) -> bool {
    let mut n = 0usize;
    for ch in needle.chars() {
        if at + n >= low.len() || low[at + n] != ch {
            return false;
        }
        n += 1;
    }
    true
}

/// The first position at or after `from` where the lowered characters carry `needle`.
pub(crate) fn find_at(low: &[char], from: usize, needle: &str) -> Option<usize> {
    let span = needle.chars().count();
    if span == 0 || from >= low.len() {
        return None;
    }
    for at in from..low.len() {
        if at + span > low.len() {
            break;
        }
        if starts_with_at(low, at, needle) {
            return Some(at);
        }
    }
    None
}

/// Cut text to `max` characters, the unit both the ceiling and the answer's `chars` field are named
/// in: cutting by bytes would keep three times too much of a page written in another script.
pub(crate) fn cap_text_chars(text: &str, max: usize) -> (String, bool) {
    if text.chars().count() <= max {
        return (text.to_string(), false);
    }
    (text.chars().take(max).collect::<String>(), true)
}

/// Classify a fetched page so the reader never hands back a silent empty answer. A page that is
/// blocked, behind a bot check (the Cloudflare-style challenge), or a JavaScript-only shell returns no
/// readable text; if that came back as an "ok" with an empty `text`, the agent would work on nothing
/// and never know why. The caller needs to see that it got nothing and why, so it can retry another
/// way. Returns `(blocked_or_js_shell, reason)`; the reason is empty when the page is a normal read.
pub(crate) fn classify_page_outcome(code: u16, body_bytes: usize, body_text: &str, text: &str) -> (bool, String) {
    // The markers are matched against the raw body text, not the extracted text: a bot-check page is
    // usually one big script block, so after stripping there is nothing left but the marker itself.
    // BUG-007: every Cloudflare marker is a specific, unambiguous shape. A bare "cf-" is not one -
    // a DNS write-up, a code sample or a CSS class name carries it in ordinary prose, and the old
    // bare marker refused readable pages that way.
    let looks_like_bot_check = body_text.contains("Cloudflare")
        || body_text.contains("Just a moment")
        || body_text.contains("cf-browser-verification")
        || body_text.contains("__cf_chl_")
        || body_text.contains("cf-chl")
        || body_text.contains("Access Denied")
        || body_text.contains("Error 1020");
    // A bot check or an explicit refusal is a failure even when the transport returned a body.
    let is_blocked_status = code == 403 || code == 401 || code == 503;
    // A 200 page whose extracted text is empty but whose raw body is substantial is a JavaScript
    // shell (or an empty readability page): the HTML is there, but there is nothing to read.
    let is_js_shell = code == 200 && text.is_empty() && body_bytes > 512;
    let blocked_or_js_shell = looks_like_bot_check || is_blocked_status || is_js_shell;
    let reason = if looks_like_bot_check {
        String::from("the page is behind a bot check (Cloudflare) and returned no readable content")
    } else if is_blocked_status {
        format!("the page refused the fetch with HTTP {code}")
    } else if is_js_shell {
        String::from("the page returned no readable text (JavaScript shell or empty body)")
    } else {
        String::new()
    };
    (blocked_or_js_shell, reason)
}

/// HTML to readable text. Script, style, noscript blocks and comments are dropped with their
/// contents, every other tag is removed, the common entities are decoded and whitespace collapses.
pub(crate) fn html_to_text(source: &str) -> String {
    let chars: Vec<char> = source.chars().collect();
    // The markers are matched case-insensitively against a lowered copy of the same character
    // sequence, so an index into one is always an index into the other.
    let low: Vec<char> = source.to_ascii_lowercase().chars().collect();
    let mut out = String::with_capacity(source.len());
    let mut index = 0usize;
    while index < chars.len() {
        if chars[index] == '<' {
            if starts_with_at(low.as_slice(), index, "<!--") {
                let close = find_at(low.as_slice(), index, "-->").unwrap_or(chars.len());
                index = close + 3;
                continue;
            }
            if starts_with_at(low.as_slice(), index, "<script")
                || starts_with_at(low.as_slice(), index, "<style")
                || starts_with_at(low.as_slice(), index, "<noscript")
            {
                let tag = if starts_with_at(low.as_slice(), index, "<noscript") { "noscript" } else if starts_with_at(low.as_slice(), index, "<style") { "style" } else { "script" };
                let marker = format!("</{tag}>");
                let close = find_at(low.as_slice(), index, &marker).unwrap_or(chars.len());
                index = close + marker.chars().count();
                continue;
            }
            // Any other tag: skip to the closing bracket, keep nothing but a space separator.
            let close = chars[index..]
                .iter()
                .position(|c| *c == '>')
                .map(|p| index + p + 1)
                .unwrap_or(chars.len());
            index = close;
            out.push(' ');
            continue;
        }
        out.push(chars[index]);
        index += 1;
    }
    let decoded = out
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ");
    let mut lines: Vec<String> = Vec::new();
    for line in decoded.lines() {
        let collapsed: String = line
            .split_whitespace()
            .collect::<Vec<&str>>()
            .join(" ")
            .trim()
            .to_string();
        if !collapsed.is_empty() {
            lines.push(collapsed);
        }
    }
    lines.join("\n")
}

/// The outcome of draining one page body under the hard cap.
#[derive(Debug)]
pub(crate) enum CappedBody {
    /// The whole body, inside the cap.
    Read(Vec<u8>),
    /// The stream grew past the cap: the read stopped at the cap and the rest was dropped.
    OverCap,
    /// The transport died mid-body; the reason names it.
    Failed(String),
}

/// Drain a response body under the hard cap, in stream: every chunk is appended only while the
/// total stays inside the cap, and the first chunk past it ends the read. BUG-006: a chunked or
/// lying server can no longer buffer an unbounded body into memory - nothing past the cap is ever
/// held, whatever the declared length says or fails to say.
pub(crate) async fn read_body_capped(response: &mut reqwest::Response) -> CappedBody {
    let mut body: Vec<u8> = Vec::new();
    loop {
        match response.chunk().await {
            Ok(Some(piece)) => {
                if piece.len() > WEB_READ_BODY_CAP.saturating_sub(body.len()) {
                    return CappedBody::OverCap;
                }
                body.extend_from_slice(&piece);
            }
            Ok(None) => return CappedBody::Read(body),
            Err(err) => return CappedBody::Failed(format!("the page body could not be read: {err}")),
        }
    }
}

/// `POST /api/web/read_page`. The body names one URL; the page is fetched in this process through
/// the pooled client, capped at 2 MiB, stripped to text and capped at 256 KiB. Private addresses are
/// refused before any socket is opened, and a redirect that lands on a private address is refused
/// too, so a public page cannot hop into the local network.
pub(crate) async fn web_read_page(data_dir: &Path, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            let reason = format!("body is not json: {e}");
            return (
                serde_json::json!({ "status": "error", "ok": false, "reason": reason, "note": reason }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let Some(url) = parsed["url"].as_str().map(str::trim).filter(|text| !text.is_empty()) else {
        let reason = "url is required".to_string();
        return (
            serde_json::json!({ "status": "error", "ok": false, "reason": reason, "note": reason }),
            StatusCode::BAD_REQUEST,
        );
    };
    // The focus query and the token budget travel with the cache key: the pruned text they produce
    // is the text the cache stores, so a different focus is a different entry.
    let focus = parsed["focus_query"].as_str().map(str::trim).filter(|t| !t.is_empty()).unwrap_or("");
    let free_tokens = if focus.len() > 0usize { parsed["free_context_tokens"].as_u64().unwrap_or(0u64) } else { 0u64 };
    let config = web_config_at(data_dir);
    let gate = DomainGate::from_config(&config);
    let reader_mode = reader_mode_of(&config);
    let bypass_cache = parsed["bypassCache"].as_bool().unwrap_or(false);
    let target = match read_page_target(url) {
        Ok(target) => target,
        Err(reason) => {
            return (
                serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    if gate.blocks(&target.1) {
        let reason = format!("{} is outside the configured domain rules and is never fetched", target.1);
        return (
            serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason }),
            StatusCode::BAD_REQUEST,
        );
    }
    // The bounded cache: a fresh entry for the same page, the same reader mode and the same focus
    // answers without a socket, unless the request bypasses the cache or the rules now deny the host.
    let cache_dir = data_dir.join(WEB_CACHE_DIR);
    let cache_key = cache_key_hex(url, &reader_mode, focus);
    if !bypass_cache {
        if let Some(cached) = cache_read(&cache_dir, &cache_key, WEB_CACHE_TTL_SECS, crate::api::now_ms()) {
            if cached_payload_allowed(&cached, &gate) {
                let mut answer = cached;
                answer["cached"] = serde_json::json!(true);
                return (answer, StatusCode::OK);
            }
        }
    }
    // UNIFIED SPRINT Task 1: the resolver guard runs after the URL guard, so a public name whose
    // DNS record points inside the network dies here instead of at the socket.
    let reader = match reqwest::Client::builder()
        .timeout(Duration::from_secs(WEB_READ_TIMEOUT_SECS))
        .connect_timeout(Duration::from_secs(WEB_READ_CONNECT_TIMEOUT_SECS))
        .redirect(guarded_redirect_policy(gate.clone()))
        .dns_resolver(std::sync::Arc::new(SsrfGuardResolver))
        .user_agent("UnStrata/2.3 page reader")
        .build()
    {
        Ok(reader) => reader,
        Err(err) => {
            let reason = format!("the hardened page reader could not be built: {err}");
            return (
                serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason }),
                StatusCode::BAD_GATEWAY,
            );
        }
    };
    let sent = reader.get(url).send().await;
    let mut response = match sent {
        Ok(response) => response,
        Err(err) => {
            let timed_out = err.is_timeout();
            let reason = if timed_out {
                format!("the page did not answer within {WEB_READ_TIMEOUT_SECS} s")
            } else {
                format!("the page could not be reached: {err}")
            };
            let status = if timed_out {
                StatusCode::from_u16(504).unwrap_or(StatusCode::BAD_GATEWAY)
            } else {
                StatusCode::BAD_GATEWAY
            };
            return (
                serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason }),
                status,
            );
        }
    };
    // A redirect that landed on a private address is refused before a single byte is read, and a
    // redirect that landed outside the domain rules is refused at the same door.
    if let Some(final_host) = response.url().host_str() {
        if ssrf_blocked_host(final_host) {
            let reason = format!("{final_host} is a private or loopback address and is never fetched");
            return (
                serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason }),
                StatusCode::BAD_REQUEST,
            );
        }
        let final_host = final_host.trim_start_matches('[').trim_end_matches(']').to_ascii_lowercase();
        if gate.blocks(&final_host) {
            let reason = format!("{final_host} is outside the configured domain rules and is never fetched");
            return (
                serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason }),
                StatusCode::BAD_REQUEST,
            );
        }
    }
    let code = response.status().as_u16();
    // The final URL is read BEFORE the body is consumed: the body reader takes the response by reference.
    let final_url = response.url().as_str().to_string();
    let declared = response
        .headers()
        .get(reqwest::header::CONTENT_LENGTH)
        .and_then(|h| h.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok());
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|h| h.to_str().ok())
        .map(String::from);
    if declared.map(|n| n > WEB_READ_BODY_CAP).unwrap_or(false) {
        let reason = format!("the page is larger than the {WEB_READ_BODY_CAP} byte body cap");
        return (
            serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason }),
            StatusCode::from_u16(413).unwrap_or(StatusCode::BAD_GATEWAY),
        );
    }
    // BUG-006: the hard cap holds IN STREAM. The declared-length refusal above is the fast answer
    // for an honest server; this reader is the one a chunked or lying server cannot talk past -
    // every chunk is appended only while the total stays inside the cap, and the first chunk past
    // it ends the read with the refusal. Memory never holds more than the cap plus one chunk.
    let bytes = match read_body_capped(&mut response).await {
        CappedBody::Read(bytes) => bytes,
        CappedBody::OverCap => {
            let reason = format!(
                "the page body exceeded the {WEB_READ_BODY_CAP} byte cap while it streamed; the read was cut at the cap"
            );
            return (
                serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason }),
                StatusCode::from_u16(413).unwrap_or(StatusCode::PAYLOAD_TOO_LARGE),
            );
        }
        CappedBody::Failed(reason) => {
            return (
                serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason }),
                StatusCode::BAD_GATEWAY,
            );
        }
    };
    let capped = bytes.len();
    // Stage 2: decode under the charset the page declares - transport header first, meta tag as
    // the fallback - so a Cyrillic page served as Windows-1251 never arrives as replacement ink.
    // UTF-8 keeps its lossy path; an unknown charset keeps it too rather than guessing a script.
    let declared_charset = charset_of(content_type.as_deref(), &bytes[..capped.min(4096)]);
    let body_text = decode_charset(&bytes[..capped], declared_charset.as_deref());
    // An optional `focus_query` switches the page from flat text to the Phase 6A pruning pass: link farms
    // are dropped, sections are ranked with BM25 against that query while keeping document order, and the
    // result is fitted to an explicit token budget (`free_context_tokens`) instead of only a character cap.
    // The focus query and the budget were read at the top of this function, where the cache key needs them.
    let pruned_page = if focus.len() > 0usize {
        crate::web::pruning::prune_page(&body_text, false, &focus, free_tokens as usize)
    } else {
        crate::web::pruning::PrunedPage {
            text: html_to_text(body_text.as_str()),
            removed: Vec::new(),
            scores: Vec::new(),
            truncated: false,
            fence_closed: false,
        }
    };
    let stripped = pruned_page.text;
    // The ceiling is described as a text cap and the answer reports `chars`, so both the decision to
    // cut and the count handed back are made in characters: measuring the cut in bytes would refuse
    // (or keep) three times too much for a page written in another script.
    let (text, truncated) = cap_text_chars(&stripped, WEB_READ_TEXT_CAP);
    // A blocked, bot-checked or JavaScript-shell page is reported as a failure with a reason, never as
    // an "ok" with empty text: the agent must be able to see that it got nothing and why.
    let (blocked_or_js_shell, reason) = classify_page_outcome(code, bytes.len(), body_text.as_str(), &text);
    // Stage 2: the opt-in Markdown Reader fallback. A script shell or a bot check reads as nothing
    // native; when the person switched Jina Reader on in Settings -> Tools/Web, the already-
    // validated target is handed to https://r.jina.ai/ and its Markdown is read back under the same
    // caps. The target passed the SSRF guard before any socket opened, so the reader never sees a
    // private hop, and the fallback is off by default: a privacy choice, never a silent one.
    let mut reader_protocol = String::from("native");
    let mut jina_note = String::new();
    let mut text_out = text.clone();
    let mut truncated_out = truncated;
    if (blocked_or_js_shell || text.is_empty()) && reader_mode == "jina" {
        match fetch_jina(url).await {
            Ok((jina_text, jina_code)) if jina_code == 200 && !jina_text.trim().is_empty() => {
                let (clamped, cut) = cap_text_chars(&jina_text, WEB_READ_TEXT_CAP);
                reader_protocol = String::from("jina-reader");
                text_out = clamped;
                truncated_out = cut;
            }
            Ok((_, jina_code)) => jina_note = format!("the Markdown Reader answered HTTP {jina_code}"),
            Err(fetch_reason) => jina_note = fetch_reason,
        }
    }
    // The pruning report travels with the text so a caller can see what was dropped and how each section
    // scored, instead of getting a shorter page with no explanation for it.
    let score_rows: Vec<Value> = pruned_page.scores.iter().map(|row| serde_json::json!({ "heading": row.0.clone(), "score": row.1 })).collect::<Vec<Value>>();
    let is_error = if reader_protocol == "jina-reader" { false } else { code != 200 || blocked_or_js_shell };
    let answer = serde_json::json!({
        "status": if is_error { "error" } else { "ok" },
        "ok": !is_error,
        "url": String::from(url),
        "finalUrl": final_url,
        "scheme": target.0,
        "host": target.1,
        "status_code": code,
        "bytes": capped,
        "chars": text_out.chars().count(),
        "truncated": truncated_out,
        "text": text_out,
        "reader": reader_protocol,
        "jinaNote": jina_note,
        "charset": declared_charset.clone().unwrap_or_else(|| String::from("utf-8")),
        "focusQuery": focus.to_string(),
        "removedBlocks": pruned_page.removed,
        "sectionScores": score_rows,
        "fenceClosed": pruned_page.fence_closed,
        "pruneTruncated": pruned_page.truncated,
        "writtenBy": "native host, no sidecar",
        "blocked_or_js_shell": blocked_or_js_shell,
        "reason": reason,
    });
    // Only a real read earns a place in the cache: an error, a bot check or an empty JavaScript
    // shell is refused a spot, and a bypassed request neither reads nor writes an entry.
    if !bypass_cache && !is_error && !blocked_or_js_shell && !text_out.trim().is_empty() {
        let _ = cache_write(&cache_dir, &cache_key, &answer);
    }
    let status = if reader_protocol == "jina-reader" {
        StatusCode::OK
    } else if code == 200 && blocked_or_js_shell {
        // The transport said 200 but the page is a JavaScript shell: report it as unavailable so no
        // caller that keys on the HTTP status mistakes it for a successful read.
        StatusCode::SERVICE_UNAVAILABLE
    } else if code == 200 {
        StatusCode::OK
    } else {
        StatusCode::BAD_GATEWAY
    };
    (answer, status)
}

/// The opt-in Markdown Reader: one GET to `https://r.jina.ai/TARGET_URL` through the pooled
/// client. The target is only ever handed here after `read_page_target` has refused every private
/// and loopback shape, so the external reader never becomes a hop into the local network.
async fn fetch_jina(target: &str) -> Result<(String, u16), String> {
    let url = format!("{JINA_READER_PREFIX}{target}");
    // This fallback is a separate trust boundary. Do not inherit the pooled client's redirect or
    // proxy behavior: a reader response must not turn into an unguarded socket to another host.
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(WEB_SEARCH_TIMEOUT_SECS))
        .connect_timeout(Duration::from_secs(WEB_SEARCH_CONNECT_TIMEOUT_SECS))
        .redirect(reqwest::redirect::Policy::none())
        .dns_resolver(std::sync::Arc::new(SsrfGuardResolver))
        .no_proxy()
        .user_agent(WEB_SEARCH_USER_AGENT)
        .build()
    {
        Ok(client) => client,
        Err(err) => return Err(format!("the hardened Markdown Reader client could not be built: {err}")),
    };
    let sent = client
        .get(&url)
        .header(reqwest::header::USER_AGENT, WEB_SEARCH_USER_AGENT)
        .send()
        .await;
    let response = match sent {
        Ok(response) => response,
        Err(err) => return Err(format!("the Markdown Reader could not be reached: {err}")),
    };
    let code = response.status().as_u16();
    let raw = crate::net_guards::bounded_io::read_response_capped(response, 4 * 1024 * 1024)
        .await
        .map_err(|e| format!("the Markdown Reader body could not be read: {e:?}"))?;
    let text = String::from_utf8(raw)
        .map_err(|e| format!("the Markdown Reader body was not UTF-8: {e}"))?;
    Ok((text, code))
}

// ---------- Stage 2: multi-protocol search, charset-aware reader, link door ----------

/// The keyless search endpoints. DuckDuckGo answers HTML and Lite without any key, which is what
/// makes web search work out of the box; the two are tried in that order because the HTML page
/// carries the snippet markup the Lite page flattens.
pub(crate) const DDG_HTML_URL: &str = "https://html.duckduckgo.com/html/";
pub(crate) const DDG_LITE_URL: &str = "https://lite.duckduckgo.com/lite/";
pub(crate) const BRAVE_API_URL: &str = "https://api.search.brave.com/res/v1/web/search";
/// The Tavily search door (UI Overhaul 2): POST https://api.tavily.com/search with an
/// `Authorization: Bearer` header and `search_depth: "basic"`, the shape the provider's own docs
/// name. It rides the same bundled HTTP client as every other protocol - zero new crates.
pub(crate) const TAVILY_API_URL: &str = "https://api.tavily.com/search";
/// The Jina Reader prefix, used only when the person switched it on in Settings -> Tools/Web:
/// https://r.jina.ai/TARGET_URL answers an empty or script-only page as readable Markdown.
pub(crate) const JINA_READER_PREFIX: &str = "https://r.jina.ai/";
pub(crate) const WEB_SEARCH_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) UnStrata/2.3";

/// The web settings file: `data_dir/web_search.json`. Keys: `apiKey` (Exa), `braveApiKey`,
/// `tavilyApiKey`, `provider` ("auto" | "ddg" | "searxng" | "brave" | "exa" | "tavily"),
/// `searxngUrl`, `searxngEnabled`, `jinaReader`, `proxy`. A missing file reads as an empty object:
/// every key is optional. Keys are never echoed back by any view - the screen reads a boolean only.
pub(crate) fn web_config(state: &AppState) -> Value {
    web_config_at(&state.data_dir)
}

/// The same read by bare data dir: the research provider holds the resolved folder and no whole
/// state, and the settings file lives under the data dir either way.
pub(crate) fn web_config_at(data_dir: &Path) -> Value {
    std::fs::read(data_dir.join(WEB_SEARCH_CONFIG_FILE))
        .ok()
        .and_then(|raw| {
            // The BOM strip every other settings reader in this release carries, so a
            // web_search.json saved by an external editor still reads its switches.
            let body: &[u8] = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&raw);
            serde_json::from_slice::<Value>(body).ok()
        })
        .unwrap_or_else(|| serde_json::json!({}))
}

pub(crate) fn is_cloud_metadata_host(host: &str) -> bool {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    let lower = bare.trim_end_matches('.').to_ascii_lowercase();
    if lower == "metadata.google.internal" || lower == "metadata.goog" {
        return true;
    }
    let Ok(ip) = lower.parse::<std::net::IpAddr>() else {
        return false;
    };
    match ip {
        std::net::IpAddr::V4(v4) => v4.is_link_local(),
        std::net::IpAddr::V6(v6) => {
            let seg = v6.segments();
            let is_link_local = (seg[0] & 0xffc0) == 0xfe80;
            let mapped_link_local = seg[0] == 0
                && seg[1] == 0
                && seg[2] == 0
                && seg[3] == 0
                && seg[4] == 0
                && (seg[5] == 0 || seg[5] == 0xffff)
                && std::net::Ipv4Addr::new(
                    (seg[6] >> 8) as u8,
                    seg[6] as u8,
                    (seg[7] >> 8) as u8,
                    seg[7] as u8,
                )
                .is_link_local();
            is_link_local || mapped_link_local
        }
    }
}

/// Merge one patch into the settings file and answer the stored shape with the keys masked. Only
/// the keys below are writable, a word is checked against its own vocabulary and a URL against the
/// parser, so a junk write is refused rather than stored and replayed on the next search.
pub(crate) fn web_config_write(state: &AppState, patch: &Value) -> (Value, StatusCode) {
    const WRITABLE: [&str; 12] = ["provider", "searxngUrl", "searxngEnabled", "jinaReader", "proxy", "apiKey", "braveApiKey", "tavilyApiKey", "resultCount", "domainAllow", "domainDeny", "readerMode"];
    let mut current = web_config(state);
    let Some(obj) = current.as_object_mut() else { return (serde_json::json!({ "ok": false, "reason": "the settings file is not an object" }), StatusCode::BAD_REQUEST) };
    for key in WRITABLE {
        let Some(value) = patch.get(key) else { continue };
        if value.is_null() {
            obj.remove(key);
            continue;
        }
        match key {
            "provider" => {
                let word = value.as_str().unwrap_or("").trim().to_ascii_lowercase();
                if !["auto", "ddg", "searxng", "brave", "exa", "tavily"].contains(&word.as_str()) {
                    return (serde_json::json!({ "ok": false, "reason": format!("provider {word:?} is not one of auto, ddg, searxng, brave, exa, tavily") }), StatusCode::BAD_REQUEST);
                }
                obj.insert(key.to_string(), serde_json::json!(word));
            }
            "searxngEnabled" | "jinaReader" => {
                if !value.is_boolean() {
                    return (serde_json::json!({ "ok": false, "reason": format!("{key} must be a switch, not {}", value) }), StatusCode::BAD_REQUEST);
                }
                obj.insert(key.to_string(), value.clone());
            }
            "searxngUrl" | "proxy" => {
                let url = value.as_str().unwrap_or("").trim();
                if url.is_empty() {
                    obj.remove(key);
                    continue;
                }
                let Ok(parsed) = reqwest::Url::parse(url) else {
                    return (serde_json::json!({ "ok": false, "reason": format!("{key} must be an http:// or https:// address") }), StatusCode::BAD_REQUEST);
                };
                if !["http", "https"].contains(&parsed.scheme()) {
                    return (serde_json::json!({ "ok": false, "reason": format!("{key} must be an http:// or https:// address") }), StatusCode::BAD_REQUEST);
                }
                if key == "searxngUrl" && (!parsed.username().is_empty() || parsed.password().is_some()) {
                    return (serde_json::json!({ "ok": false, "reason": format!("{key} must not include credentials") }), StatusCode::BAD_REQUEST);
                }
                if key == "searxngUrl" && !searxng_base_shape_ok(&parsed) {
                    return (serde_json::json!({ "ok": false, "reason": format!("{key} must not include a query or fragment") }), StatusCode::BAD_REQUEST);
                }
                if key == "searxngUrl" && is_cloud_metadata_host(parsed.host_str().unwrap_or("")) {
                    return (serde_json::json!({ "ok": false, "reason": format!("{key} must not point at a cloud metadata address") }), StatusCode::BAD_REQUEST);
                }
                obj.insert(key.to_string(), serde_json::json!(url));
            }
            "resultCount" => {
                let Some(count) = value.as_u64() else {
                    return (serde_json::json!({ "ok": false, "reason": format!("{key} must be a whole number of results") }), StatusCode::BAD_REQUEST);
                };
                obj.insert(key.to_string(), serde_json::json!(count.clamp(1, WEB_SEARCH_MAX_RESULTS as u64)));
            }
            "domainAllow" | "domainDeny" => {
                let list = match parse_domain_list(value) {
                    Ok(list) => list,
                    Err(reason) => return (serde_json::json!({ "ok": false, "reason": reason }), StatusCode::BAD_REQUEST),
                };
                obj.insert(key.to_string(), serde_json::json!(list));
            }
            "readerMode" => {
                let word = value.as_str().unwrap_or("").trim().to_ascii_lowercase();
                if word != "direct" && word != "jina" {
                    return (serde_json::json!({ "ok": false, "reason": format!("readerMode must be direct or jina, not {word:?}") }), StatusCode::BAD_REQUEST);
                }
                obj.insert(key.to_string(), serde_json::json!(word));
                // The legacy switch mirrors the mode, so a reader that still asks for jinaReader sees the truth.
                obj.insert(String::from("jinaReader"), serde_json::json!(word == "jina"));
            }
            _ => {
                if !value.is_string() {
                    return (serde_json::json!({ "ok": false, "reason": format!("{key} must be a string") }), StatusCode::BAD_REQUEST);
                }
                let text = value.as_str().unwrap_or("").trim();
                if text.is_empty() {
                    // An empty key field keeps what is stored: the screen never holds the stored bytes,
                    // so an empty write means "leave the key alone", never "erase it".
                    continue;
                }
                obj.insert(key.to_string(), serde_json::json!(text));
            }
        }
    }
    // The settings file lands atomically: a temp file beside it, then the rename. A crash mid-write
    // can no longer leave a half-written web_search.json behind for the next search to trip on.
    if crate::compat::atomic_write_file(&state.data_dir.join(WEB_SEARCH_CONFIG_FILE), &current.to_string()).is_err() {
        return (serde_json::json!({ "ok": false, "reason": "the settings file could not be written" }), StatusCode::BAD_REQUEST);
    }
    (web_settings_view(state), StatusCode::OK)
}

/// The shape Settings -> Tools/Web reads: every switch and endpoint as a fact, both keys as a
/// boolean only. A key is never echoed back, so the screen can show that one is stored without
/// holding it.
fn redact_url_userinfo(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let Ok(mut parsed) = reqwest::Url::parse(raw) else {
        return if raw.contains('@') { String::from("<redacted>") } else { raw.to_string() };
    };
    if !parsed.username().is_empty() || parsed.password().is_some() {
        if parsed.set_username("").is_err() || parsed.set_password(None).is_err() {
            return String::from("<redacted>");
        }
        return parsed.to_string();
    }
    raw.to_string()
}

pub(crate) fn web_settings_view(state: &AppState) -> Value {
    let config = web_config(state);
    let provider = config["provider"].as_str().unwrap_or("auto").to_string();
    let exa_key = exa_api_key(state, &serde_json::json!({}));
    let brave_key = config["braveApiKey"].as_str().map(str::trim).filter(|s| !s.is_empty()).is_some();
    let tavily_key = config["tavilyApiKey"].as_str().map(str::trim).filter(|s| !s.is_empty()).is_some();
    let reader_mode = reader_mode_of(&config);
    serde_json::json!({
        "ok": true,
        "provider": provider,
        "searxngUrl": redact_url_userinfo(config["searxngUrl"].as_str().unwrap_or("")),
        "searxngEnabled": config["searxngEnabled"].as_bool().unwrap_or(false),
        "readerMode": reader_mode,
        "jinaReader": reader_mode == "jina",
        "resultCount": config["resultCount"].as_u64().unwrap_or(WEB_SEARCH_DEFAULT_RESULTS as u64),
        "domainAllow": config["domainAllow"].clone(),
        "domainDeny": config["domainDeny"].clone(),
        "proxy": redact_url_userinfo(config["proxy"].as_str().unwrap_or("")),
        "hasExaKey": exa_key.is_some(),
        "hasBraveKey": brave_key,
        "hasTavilyKey": tavily_key,
        "searchProtocols": search_protocol_order(&config),
        "writtenBy": "native host, no sidecar",
    })
}

/// The protocol order a search walks: the configured provider first when one is named, then the
/// keyless DuckDuckGo as the last resort, so a search never ends on "no key configured".
/// Stage 4: the order is the contract - DuckDuckGo's HTML scrape is the distant fallback and never
/// walks ahead of a protocol the person configured.
pub(crate) fn search_protocol_order(config: &Value) -> Vec<String> {
    let named = config["provider"].as_str().unwrap_or("auto").trim().to_ascii_lowercase();
    let mut order: Vec<String> = Vec::new();
    let push = |item: &str, order: &mut Vec<String>| {
        if !order.iter().any(|held| held == item) {
            order.push(item.to_string());
        }
    };
    match named.as_str() {
        "ddg" | "searxng" | "brave" | "exa" | "tavily" => push(&named, &mut order),
        _ => {}
    }
    if config["searxngEnabled"].as_bool().unwrap_or(false) && !config["searxngUrl"].as_str().unwrap_or("").trim().is_empty() {
        push("searxng", &mut order);
    }
    if config["braveApiKey"].as_str().map(str::trim).filter(|s| !s.is_empty()).is_some() {
        push("brave", &mut order);
    }
    if config["tavilyApiKey"].as_str().map(str::trim).filter(|s| !s.is_empty()).is_some() {
        push("tavily", &mut order);
    }
    if exa_key_present(config) {
        push("exa", &mut order);
    }
    push("ddg", &mut order);
    order
}

fn exa_key_present(config: &Value) -> bool {
    config["apiKey"].as_str().map(str::trim).filter(|s| !s.is_empty()).is_some()
}

// ---------- domain rules: one normalized list per side, matched on dot boundaries ----------

/// One stored domain rule: lowercase, no scheme, no port, no path, no fragment, no surrounding
/// dots. A wildcard, a space or a character outside the host alphabet is refused, never silently
/// dropped, so a hand that meant `*.example.com` hears why nothing happened.
pub(crate) fn normalize_domain_entry(raw: &str) -> Option<String> {
    let mut text = raw.trim().to_ascii_lowercase();
    if let Some(rest) = text.strip_prefix("https://") {
        text = rest.to_string();
    } else if let Some(rest) = text.strip_prefix("http://") {
        text = rest.to_string();
    }
    for cut in ['/', '?', '#'] {
        if let Some(at) = text.find(cut) {
            text = text[..at].to_string();
        }
    }
    if text.starts_with('[') {
        // An IPv6 literal keeps its brackets off; a port behind the closing bracket is refused with
        // the entry, because the tail is read before the text is shortened.
        let close = text.find(']')?;
        let tail_has_colon = text[close + 1..].contains(':');
        text = text[1..close].to_string();
        if tail_has_colon {
            return None;
        }
    } else if let Some(colon) = text.find(':') {
        text = text[..colon].to_string();
    }
    text = text.trim_matches('.').to_string();
    if text.is_empty() {
        return None;
    }
    if !text.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '.' || ch == '-') {
        return None;
    }
    Some(text)
}

/// The stored list as host names: every entry normalized, duplicates folded away, one junk word
/// refusing the whole write the way the provider vocabulary does.
pub(crate) fn parse_domain_list(value: &Value) -> Result<Vec<String>, String> {
    let Some(list) = value.as_array() else {
        return Err(String::from("a domain list must be an array of host names"));
    };
    let mut out: Vec<String> = Vec::new();
    for item in list {
        let Some(word) = item.as_str() else {
            return Err(String::from("a domain list holds host names, not other values"));
        };
        let Some(entry) = normalize_domain_entry(word) else {
            return Err(format!("{word:?} is not a plain host name: a scheme, a path, a port, a wildcard or stray characters are refused"));
        };
        if !out.contains(&entry) {
            out.push(entry);
        }
    }
    Ok(out)
}

/// Exact host, or a dot boundary: `sub.example.com` matches the `example.com` entry because a dot
/// separates them, and `evil-example.com` never does because a dash is not a dot.
pub(crate) fn domain_matches(host: &str, entry: &str) -> bool {
    if host == entry {
        return true;
    }
    let suffix = format!(".{entry}");
    host.ends_with(suffix.as_str())
}

/// The allow and deny lists as one door. A host is refused when the deny list names it, or when the
/// allow list is not empty and does not name it. An empty gate refuses nothing.
#[derive(Clone)]
pub(crate) struct DomainGate {
    pub allow: Vec<String>,
    pub deny: Vec<String>,
}

impl DomainGate {
    /// The gate the stored config describes. A hand-edited file with junk entries falls back to the
    /// entries that normalize, so a typo never bricks the host; the write path refuses junk instead.
    pub(crate) fn from_config(config: &Value) -> Self {
        let read = |key: &str| -> Vec<String> {
            config[key]
                .as_array()
                .map(|list| {
                    list.iter()
                        .filter_map(|item| item.as_str().and_then(normalize_domain_entry))
                        .collect::<Vec<String>>()
                })
                .unwrap_or_default()
        };
        DomainGate { allow: read("domainAllow"), deny: read("domainDeny") }
    }

    pub(crate) fn blocks(&self, host: &str) -> bool {
        let host = host.trim().to_ascii_lowercase();
        if host.is_empty() {
            return false;
        }
        if self.deny.iter().any(|entry| domain_matches(&host, entry)) {
            return true;
        }
        if !self.allow.is_empty() && !self.allow.iter().any(|entry| domain_matches(&host, entry)) {
            return true;
        }
        false
    }
}

/// The host a URL points at, lowercased and without the brackets an IPv6 literal carries, or None
/// when the URL does not parse at all.
fn host_of_url(raw: &str) -> Option<String> {
    let url = reqwest::Url::parse(raw.trim()).ok()?;
    let host = url.host_str()?.to_ascii_lowercase();
    Some(host.trim_start_matches('[').trim_end_matches(']').to_string())
}

/// The count the stored config asks for, clamped into the same band the providers answer in.
pub(crate) fn config_result_count(config: &Value) -> usize {
    config["resultCount"]
        .as_u64()
        .map(|n| (n as usize).clamp(1, WEB_SEARCH_MAX_RESULTS))
        .unwrap_or(WEB_SEARCH_DEFAULT_RESULTS)
}

/// The reader mode the config names: the `readerMode` word when one is stored, else the legacy
/// `jinaReader` switch reads as `jina`, else the reader stays native.
pub(crate) fn reader_mode_of(config: &Value) -> String {
    let named = config["readerMode"].as_str().map(str::trim).unwrap_or("");
    if named == "direct" || named == "jina" {
        return named.to_string();
    }
    if config["jinaReader"].as_bool().unwrap_or(false) {
        return String::from("jina");
    }
    String::from("direct")
}

// ---------- the bounded page-read cache ----------

/// One spelling per cached page: the scheme and the host fold to lowercase, the fragment is a
/// viewer's position and never names a different page, and the path keeps its case because a path
/// is case sensitive.
fn normalize_cache_url(raw: &str) -> String {
    let trimmed = raw.trim();
    let lowered = trimmed.to_ascii_lowercase();
    let Some(sep) = lowered.find("://") else {
        return lowered;
    };
    let scheme = &lowered[..sep];
    let rest = &lowered[sep + 3..];
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let host = &rest[..authority_end];
    // ASCII folding never changes a byte offset, so the original text slices at the same place.
    let mut tail = &trimmed[scheme.len() + 3 + authority_end..];
    if let Some(hash) = tail.find('#') {
        tail = &tail[..hash];
    }
    format!("{scheme}://{host}{tail}")
}

/// The cache name: SHA-256 over the normalized URL, the reader mode and the focus query, the same
/// streaming digest the updater and the checkpoints already use.
pub(crate) fn cache_key_hex(raw_url: &str, reader_mode: &str, focus: &str) -> String {
    let material = format!("{}|{}|{}", normalize_cache_url(raw_url), reader_mode, focus);
    let mut hasher = crate::engine::moe_plan::Sha256Stream::new();
    hasher.update(material.as_bytes());
    hasher.finish_hex()
}

/// A fresh entry reads back as its payload, or None when the file is missing, the schema moved, or
/// the entry aged past the time to live. A zero second TTL never hits, which is what the tests use.
pub(crate) fn cache_read(dir: &Path, key: &str, ttl_secs: u64, now_ms: u64) -> Option<Value> {
    let path = dir.join(format!("{key}.json"));
    let raw = std::fs::read(&path).ok()?;
    let envelope: Value = serde_json::from_slice(&raw).ok()?;
    if envelope["v"].as_u64().unwrap_or(0) != WEB_CACHE_SCHEMA as u64 {
        return None;
    }
    let created = envelope["created"].as_u64()?;
    let age_ms = now_ms.saturating_sub(created);
    if age_ms >= ttl_secs.saturating_mul(1000) {
        return None;
    }
    Some(envelope["payload"].clone())
}

/// One entry, written atomically: a temp file beside the target, then the rename that lands it.
/// The whole folder is then pruned back inside the entry and byte caps, oldest first.
pub(crate) fn cache_write(dir: &Path, key: &str, payload: &Value) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let envelope = serde_json::json!({
        "v": WEB_CACHE_SCHEMA,
        "created": crate::api::now_ms(),
        "payload": payload,
    });
    let text = envelope.to_string();
    let final_path = dir.join(format!("{key}.json"));
    crate::compat::atomic_write_bytes(&final_path, text.as_bytes())
        .map_err(|why| std::io::Error::new(std::io::ErrorKind::Other, why))?;
    cache_prune(dir);
    Ok(())
}

/// The caps held: past the entry count or the total bytes, the oldest entries go until both hold.
/// Modification time orders the folder, so no index file is kept and a crashed write leaves no trace.
pub(crate) fn cache_prune(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut rows: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = Vec::new();
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        // RISK-003: sweep the orphaned temp files. A crash between the temp write and the rename
        // in cache_write leaves a ".tmp-key.part" behind, and the entry count below never sees it
        // (entries are the ".json" files the rename lands). They can never become entries, so
        // every one of them goes here; a concurrent writer for the same key simply re-creates its
        // temp, and a rename it loses is already tolerated by the caller.
        if let Some(name) = path.file_name().and_then(|name| name.to_str()) {
            if name.starts_with(".tmp-") && name.ends_with(".part") {
                let _ = std::fs::remove_file(&path);
                continue;
            }
        }
        let is_entry = path
            .file_name()
            .and_then(|name| name.to_str())
            .map(|name| name.ends_with(".json"))
            .unwrap_or(false);
        if !is_entry {
            continue;
        }
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        let Ok(modified) = meta.modified() else {
            continue;
        };
        total += meta.len();
        rows.push((modified, meta.len(), path));
    }
    let mut kept = rows.len();
    let mut kept_bytes = total;
    let mut cut_from = 0usize;
    while (kept > WEB_CACHE_MAX_ENTRIES || kept_bytes > WEB_CACHE_MAX_TOTAL_BYTES) && cut_from < rows.len() {
        kept_bytes = kept_bytes.saturating_sub(rows[cut_from].1);
        kept -= 1;
        cut_from += 1;
    }
    for row in rows.iter().take(cut_from) {
        let _ = std::fs::remove_file(&row.2);
    }
}

/// A cached entry is only served when the rules still allow both the host it was read from and the
/// host the redirect landed on, so a deny added after the entry was stored still refuses it.
pub(crate) fn cached_payload_allowed(payload: &Value, gate: &DomainGate) -> bool {
    let host = payload["host"].as_str().unwrap_or("").to_ascii_lowercase();
    if gate.blocks(&host) {
        return false;
    }
    let final_host = host_of_url(payload["finalUrl"].as_str().unwrap_or("")).unwrap_or_default();
    !gate.blocks(&final_host)
}

/// Percent-decode one URL component by hand: no crate, and the escape is exactly three bytes.
fn percent_decode(text: &str) -> String {
    let bytes: Vec<u8> = text.as_bytes().iter().copied().collect();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

/// DuckDuckGo wraps every result in a redirect: `//duckduckgo.com/l/?uddg=<percent-encoded
/// target>&rut=...`. The target behind `uddg=` is the clean URL the model should cite; anything
/// else DDG sends (its own assets, its error page) is not a result and is dropped.
pub(crate) fn ddg_unwrap(href: &str) -> Option<String> {
    let trimmed = href.trim();
    if let Some(pos) = trimmed.find("uddg=") {
        let tail = &trimmed[pos + 5..];
        let encoded: String = tail.chars().take_while(|c| *c != '&').collect();
        let decoded = percent_decode(&encoded);
        if decoded.starts_with("http://") || decoded.starts_with("https://") {
            return Some(decoded);
        }
        return None;
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Some(trimmed.to_string());
    }
    if trimmed.starts_with("//") {
        return Some(format!("https:{trimmed}"));
    }
    None
}

/// One HTML attribute value starting at `from`, quoted with `quote`: the text up to the next same
/// quote character, or nothing when the attribute is unterminated.
fn attr_at(text: &str, from: usize, quote: char) -> Option<(String, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let mut i = from;
    while i < chars.len() && chars[i] != quote {
        i += 1;
    }
    if i >= chars.len() {
        return None;
    }
    i += 1;
    let start = i;
    while i < chars.len() && chars[i] != quote {
        i += 1;
    }
    if i >= chars.len() {
        return None;
    }
    Some((chars[start..i].iter().collect::<String>(), i + 1))
}

/// Parse DuckDuckGo's HTML and Lite pages into `{title, url, snippet}` rows. The HTML page marks
/// every result with `result__a` and carries the snippet in `result__snippet`; the Lite page is
/// flatter, so a page without the markers falls back to its external anchors. Titles and snippets
/// pass through the page stripper: a result's text is HTML like any other page's.
pub(crate) fn ddg_parse(html: &str, max: usize) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let mut from = 0usize;
    while out.len() < max {
        let Some(marker) = html[from..].find("result__a").map(|p| from + p) else { break };
        let href_at = match html[marker..].find("href=\"") {
            Some(p) => marker + p + 5,
            None => {
                from = marker + 8;
                continue;
            }
        };
        let Some((href, after_href)) = attr_at(html, href_at, '"') else { break };
        from = after_href;
        // The slice that carries the title starts inside the anchor's opening tag; the readable
        // text begins after the bracket that closes the tag, never with the bracket itself.
        from = html[from..].find('>').map(|p| from + p + 1).unwrap_or(from);
        let Some(url) = ddg_unwrap(&href) else { continue };
        if seen.iter().any(|held| *held == url) {
            continue;
        }
        let title_end = html[from..].find("</a>").map(|p| from + p).unwrap_or(html.len());
        let title = html_to_text(&html[from..title_end]);
        let mut snippet = String::new();
        if let Some(snip_marker) = html[title_end..].find("result__snippet") {
            let snip_at = title_end + snip_marker;
            // The snippet's own markup starts inside its class attribute; the readable text begins
            // after that anchor's closing bracket, never with the attribute itself.
            let snip_text = match html[snip_at..].find('>') {
                Some(p) => snip_at + p + 1,
                None => snip_at,
            };
            let snip_end = html[snip_at..].find("</a>").map(|p| snip_at + p).unwrap_or(html.len());
            snippet = html_to_text(&html[snip_text..snip_end]);
            from = snip_end;
        }
        seen.push(url.clone());
        out.push(serde_json::json!({
            "title": title.trim(),
            "url": url,
            "snippet": snippet.trim(),
            "text": snippet.trim(),
        }));
    }
    if out.is_empty() {
        // The Lite page and any stripped-down markup: every external anchor with real text is a
        // candidate result, capped, in document order.
        let mut cursor = 0usize;
        while out.len() < max.min(8) {
            let Some(anchor) = html[cursor..].find("<a ").map(|p| cursor + p) else { break };
            let href_at = match html[anchor..].find("href=\"") {
                Some(p) => anchor + p + 5,
                None => {
                    cursor = anchor + 3;
                    continue;
                }
            };
            let Some((href, after_href)) = attr_at(html, href_at, '"') else { break };
            cursor = after_href;
            let Some(url) = ddg_unwrap(&href) else { continue };
            if seen.iter().any(|held| *held == url) {
                continue;
            }
            let title_end = html[cursor..].find("</a>").map(|p| cursor + p).unwrap_or(html.len());
            let title = html_to_text(&html[anchor..title_end]);
            if title.trim().chars().count() < 4 {
                continue;
            }
            seen.push(url.clone());
            out.push(serde_json::json!({ "title": title.trim(), "url": url, "snippet": "", "text": "" }));
        }
    }
    out.truncate(max);
    out
}

/// One search provider, isolated so the cascade can walk them: each answers `Ok(rows)` or an
/// `Err(reason)` the cascade carries into its tried list.
async fn search_via_ddg(query: &str, num: usize) -> Result<Vec<Value>, String> {
    let Some(client) = exa_client() else {
        return Err(String::from("the hardened search client could not be built"));
    };
    let mut last_reason = String::from("DuckDuckGo answered but no result could be parsed from it");
    for (name, base) in [("html", DDG_HTML_URL), ("lite", DDG_LITE_URL)] {
        let sent = client
            .get(format!("{base}?q={}", percent_encode(query)))
            .header(reqwest::header::USER_AGENT, WEB_SEARCH_USER_AGENT)
            .send()
            .await;
        let response = match sent {
            Ok(response) => response,
            Err(err) => {
                last_reason = format!("DuckDuckGo ({name}) could not be reached: {err}");
                continue;
            }
        };
        let code = response.status().as_u16();
        let text = match crate::net_guards::bounded_io::read_response_capped(response, 4 * 1024 * 1024).await {
            Ok(raw) => String::from_utf8_lossy(&raw).into_owned(),
            Err(crate::net_guards::bounded_io::ReadCapError::TooLarge(limit)) => {
                last_reason = format!("DuckDuckGo ({name}) answer exceeded {limit} bytes");
                continue;
            }
            Err(_) => String::new(),
        };
        if code == 403 || code == 429 || text.contains("captcha") || text.contains("anomaly") {
            // A rate limit on one endpoint is not a rate limit on the other: the Lite page is the
            // second door, and walking past a blocked one is the whole point of the pair.
            last_reason = format!("DuckDuckGo ({name}) rate-limited this host (HTTP {code})");
            continue;
        }
        if code != 200 {
            last_reason = format!("DuckDuckGo ({name}) answered HTTP {code}");
            continue;
        }
        let rows = ddg_parse(&text, num);
        if !rows.is_empty() {
            return Ok(rows);
        }
        last_reason = format!("DuckDuckGo ({name}) answered but no result could be parsed from it");
    }
    Err(last_reason)
}

fn percent_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(byte as char),
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

fn searxng_base_shape_ok(url: &reqwest::Url) -> bool {
    url.query().is_none() && url.fragment().is_none()
}

fn searxng_origin_allowed(origin: &reqwest::Url, target: &reqwest::Url) -> bool {
    target.scheme() == origin.scheme()
        && target.host_str() == origin.host_str()
        && target.port_or_known_default() == origin.port_or_known_default()
        && super::modular_tools::loopback_url(target.as_str())
}

fn searxng_redirect_policy(origin: &reqwest::Url) -> reqwest::redirect::Policy {
    let origin = origin.clone();
    reqwest::redirect::Policy::custom(move |attempt| {
        if attempt.previous().len() > WEB_MAX_REDIRECT_HOPS {
            return attempt.error("too many SearXNG redirects");
        }
        if !searxng_origin_allowed(&origin, attempt.url()) {
            return attempt.error("a SearXNG redirect must stay on the configured loopback origin");
        }
        attempt.follow()
    })
}

async fn search_via_searxng(state: &AppState, query: &str, num: usize) -> Result<Vec<Value>, String> {
    let config = web_config(state);
    let base = config["searxngUrl"].as_str().unwrap_or("").trim().to_string();
    if base.is_empty() {
        return Err(String::from("SearXNG is not configured"));
    }
    let parsed = reqwest::Url::parse(&base).map_err(|e| format!("the SearXNG address could not be parsed: {e}"))?;
    if parsed.scheme() != "http" && parsed.scheme() != "https" {
        return Err(String::from("the SearXNG address must be http:// or https://"));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(String::from("credentials in the SearXNG address are refused"));
    }
    if !searxng_base_shape_ok(&parsed) {
        return Err(String::from("the SearXNG address must not include a query or fragment"));
    }
    let local = super::modular_tools::loopback_url(&base);
    if !local {
        if let Err(reason) = read_page_target(&base) {
            return Err(format!("the SearXNG address was refused: {reason}"));
        }
    }
    // The one place a local address is allowed to answer: the person's own SearXNG, enabled by
    // them in Settings. Public addresses use the guarded search client; loopback uses a resolver
    // and a same-origin redirect policy so a redirect cannot become a new network boundary.
    let url = format!("{}/search?q={}&format=json&limit={}", base.trim_end_matches('/'), percent_encode(query), num);
    let client = if local {
        match reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(WEB_SEARCH_TIMEOUT_SECS))
            .connect_timeout(std::time::Duration::from_secs(WEB_SEARCH_CONNECT_TIMEOUT_SECS))
            .redirect(searxng_redirect_policy(&parsed))
            .dns_resolver(std::sync::Arc::new(super::modular_tools::LoopbackResolver))
            .no_proxy()
            .build()
        {
            Ok(client) => client,
            Err(err) => return Err(format!("the loopback SearXNG client could not be built: {err}")),
        }
    } else {
        match exa_client() {
            Some(client) => client.clone(),
            None => return Err(String::from("the hardened SearXNG client could not be built")),
        }
    };
    let sent = client.get(&url).header(reqwest::header::USER_AGENT, WEB_SEARCH_USER_AGENT).send().await;
    let response = match sent {
        Ok(response) => response,
        Err(err) => return Err(format!("SearXNG could not be reached: {err}")),
    };
    let code = response.status().as_u16();
    if code != 200 {
        return Err(format!("SearXNG answered HTTP {code}"));
    }
    let raw = crate::net_guards::bounded_io::read_response_capped(response, 4 * 1024 * 1024)
        .await
        .map_err(|e| format!("SearXNG body could not be read: {e:?}"))?;
    let answered: Value = serde_json::from_slice(&raw).map_err(|e| format!("SearXNG answered no JSON: {e}"))?;
    let list = answered["results"].as_array().cloned().unwrap_or_default();
    Ok(list
        .into_iter()
        .take(num)
        .map(|item| serde_json::json!({
            "title": item["title"].as_str().unwrap_or("").trim(),
            "url": item["url"].as_str().unwrap_or(""),
            "snippet": item["content"].as_str().unwrap_or("").trim(),
            "text": item["content"].as_str().unwrap_or("").trim(),
        }))
        .collect())
}

async fn search_via_brave(state: &AppState, query: &str, num: usize) -> Result<Vec<Value>, String> {
    let config = web_config(state);
    let key = config["braveApiKey"].as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from)
        .ok_or_else(|| String::from("no Brave Search API key configured"))?;
    let Some(client) = exa_client() else {
        return Err(String::from("the hardened Brave client could not be built"));
    };
    let sent = client
        .get(format!("{BRAVE_API_URL}?q={}&count={}", percent_encode(query), num))
        .header("X-Subscription-Token", key)
        .header(reqwest::header::USER_AGENT, WEB_SEARCH_USER_AGENT)
        .send()
        .await;
    let response = match sent {
        Ok(response) => response,
        Err(err) => return Err(format!("Brave could not be reached: {err}")),
    };
    let code = response.status().as_u16();
    if code != 200 {
        return Err(format!("Brave answered HTTP {code}"));
    }
    let raw = crate::net_guards::bounded_io::read_response_capped(response, 4 * 1024 * 1024)
        .await
        .map_err(|e| format!("Brave body could not be read: {e:?}"))?;
    let answered: Value = serde_json::from_slice(&raw).map_err(|e| format!("Brave answered no JSON: {e}"))?;
    let list = answered["web"]["results"].as_array().cloned().unwrap_or_default();
    Ok(list
        .into_iter()
        .take(num)
        .map(|item| serde_json::json!({
            "title": item["title"].as_str().unwrap_or("").trim(),
            "url": item["url"].as_str().unwrap_or(""),
            "snippet": item["description"].as_str().unwrap_or("").trim(),
            "text": item["description"].as_str().unwrap_or("").trim(),
        }))
        .collect())
}

/// The Tavily protocol (UI Overhaul 2): POST the provider's own search door with an
/// `Authorization: Bearer` header, `search_depth: "basic"` and the requested result count. The key
/// rides the header only - never the body, never a log line - and the same bundled client walks it.
async fn search_via_tavily(state: &AppState, query: &str, num: usize) -> Result<Vec<Value>, String> {
    let config = web_config(state);
    let key = config["tavilyApiKey"].as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from)
        .ok_or_else(|| String::from("no Tavily API key configured"))?;
    let Some(client) = exa_client() else {
        return Err(String::from("the hardened Tavily client could not be built"));
    };
    let sent = client
        .post(TAVILY_API_URL)
        .header("Authorization", format!("Bearer {key}"))
        .header(reqwest::header::USER_AGENT, WEB_SEARCH_USER_AGENT)
        .json(&serde_json::json!({
            "query": query,
            "search_depth": "basic",
            "max_results": num,
        }))
        .send()
        .await;
    let response = match sent {
        Ok(response) => response,
        Err(err) => return Err(format!("Tavily could not be reached: {err}")),
    };
    let code = response.status().as_u16();
    if code != 200 {
        return Err(format!("Tavily answered HTTP {code}"));
    }
    let raw = crate::net_guards::bounded_io::read_response_capped(response, 4 * 1024 * 1024)
        .await
        .map_err(|e| format!("Tavily body could not be read: {e:?}"))?;
    let answered: Value = serde_json::from_slice(&raw).map_err(|e| format!("Tavily answered no JSON: {e}"))?;
    let list = answered["results"].as_array().cloned().unwrap_or_default();
    Ok(list
        .into_iter()
        .take(num)
        .map(|item| serde_json::json!({
            "title": item["title"].as_str().unwrap_or("").trim(),
            "url": item["url"].as_str().unwrap_or(""),
            "snippet": item["content"].as_str().unwrap_or("").trim(),
            "text": item["content"].as_str().unwrap_or("").trim(),
        }))
        .collect())
}

// ---------- Stage 2: charset decoding for the page reader ----------

/// The Windows-1251 table as a compile-time constant: the Cyrillic core the CP1251 page tables
/// carry (0xC0..0xDF upper, 0xE0..0xFF lower) plus the four specials every Russian page leans on,
/// over a Latin-1 identity fallback so an undecoded byte never aborts a read.
const fn cp1251_table() -> [u16; 256] {
    let mut table = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        table[i] = i as u16;
        i += 1;
    }
    i = 0xC0;
    while i <= 0xDF {
        table[i] = 0x0410 + (i - 0xC0) as u16;
        i += 1;
    }
    i = 0xE0;
    while i <= 0xFF {
        table[i] = 0x0430 + (i - 0xE0) as u16;
        i += 1;
    }
    table[0xA8] = 0x0401;
    table[0xB8] = 0x0451;
    table[0xB7] = 0x2022;
    table[0xA4] = 0x00A4;
    table
}
const CP1251: [u16; 256] = cp1251_table();

/// The charset a page declares: first the transport header, then the meta tag in the first bytes
/// of the body, because a server that serves UTF-8 bytes under a Latin-1 header still has the meta
/// tag to fall back on. `None` means the reader keeps its UTF-8 lossy path.
pub(crate) fn charset_of(content_type: Option<&str>, head: &[u8]) -> Option<String> {
    let head_text = String::from_utf8_lossy(&head[..head.len().min(4096)]).to_ascii_lowercase();
    let from_header = content_type.and_then(|value| {
        let pos = value.to_ascii_lowercase().find("charset=")?;
        let tail: String = value[pos + 8..].chars().take_while(|c| !matches!(c, ';' | ' ' | '\r' | '\n' | '"')).collect();
        if tail.is_empty() { None } else { Some(tail) }
    });
    let from_meta = {
        let pos = head_text.find("charset=")?;
        let tail: String = head_text[pos + 8..].chars().take_while(|c| !matches!(c, ';' | '"' | '>' | ' ' | '\r' | '\n')).collect();
        if tail.is_empty() { None } else { Some(tail) }
    };
    from_header.or(from_meta).map(|name| name.trim_matches('"').to_string())
}

/// Decode a page body under the charset it declares: UTF-8 stays lossy, Windows-1251 walks the
/// static table, ISO-8859-1 is the identity it already stands on, and anything else keeps the
/// lossy path rather than guessing a second script.
pub(crate) fn decode_charset(bytes: &[u8], charset: Option<&str>) -> String {
    let name = charset.unwrap_or("").to_ascii_lowercase();
    match name.as_str() {
        "" | "utf-8" | "utf8" => String::from_utf8_lossy(bytes).to_string(),
        "windows-1251" | "cp1251" | "1251" | "windows-1251-2002" => bytes
            .iter()
            .map(|byte| char::from_u32(CP1251[*byte as usize] as u32).unwrap_or('\u{FFFD}'))
            .collect(),
        "iso-8859-1" | "latin1" | "latin-1" | "iso8859-1" | "iso-8859-15" => bytes
            .iter()
            .map(|byte| char::from(*byte))
            .collect(),
        _ => String::from_utf8_lossy(bytes).to_string(),
    }
}

// ---------- Stage 2: the link door and the usage ledger ----------

/// `POST /api/web/open_link {url}`. A person clicking a link in a chat or in a search result must
/// never navigate this window away from the app and never hand a foreign scheme to the shell: the
/// URL is parsed, only http and https survive, and the target is handed to the Windows default
/// browser through the shell. The background XHR fence stays exactly as it was; this is the one
/// door a deliberate click walks through.
pub(crate) async fn open_link(body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            return (
                serde_json::json!({ "ok": false, "status": "error", "reason": format!("body is not json: {e}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let raw = parsed["url"].as_str().map(str::trim).filter(|text| !text.is_empty()).unwrap_or("");
    let url = match reqwest::Url::parse(raw) {
        Ok(url) => url,
        Err(e) => {
            return (
                serde_json::json!({ "ok": false, "status": "error", "url": String::from(raw), "reason": format!("the link could not be parsed: {e}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    if url.scheme() != "http" && url.scheme() != "https" {
        return (
            serde_json::json!({
                "ok": false,
                "status": "error",
                "url": String::from(raw),
                "reason": format!("only http:// and https:// links open, the link names {}", url.scheme())
            }),
            StatusCode::BAD_REQUEST,
        );
    }
    let target = url.as_str().to_string();
    match crate::win::shell_open_url(&target) {
        Ok(()) => (
            serde_json::json!({ "ok": true, "status": "opened", "url": target, "writtenBy": "native host, no sidecar" }),
            StatusCode::OK,
        ),
        Err(reason) => (
            serde_json::json!({ "ok": false, "status": "error", "url": target, "reason": reason }),
            StatusCode::BAD_GATEWAY,
        ),
    }
}

/// The period a `GET /api/usage` filter covers, in epoch milliseconds: the named periods count
/// back from now, and a custom pair reads `from` and `to` as YYYY-MM-DD days.
fn period_window(period: &str, from_day: Option<&str>, to_day: Option<&str>) -> (u64, u64) {
    let now = now_ms();
    let day_ms: u64 = 86_400_000;
    match period {
        "day" => (now.saturating_sub(day_ms), now),
        "week" => (now.saturating_sub(7 * day_ms), now),
        "month" => (now.saturating_sub(30 * day_ms), now),
        "year" => (now.saturating_sub(365 * day_ms), now),
        "custom" => {
            let from = from_day
                .and_then(parse_day)
                .filter(|days| *days >= 0)
                .map(|days| (days as u64).saturating_mul(86_400_000))
                .unwrap_or(0);
            let to = to_day
                .and_then(parse_day)
                .filter(|days| *days >= 0)
                .map(|days| (days as u64).saturating_mul(86_400_000) + day_ms)
                .unwrap_or(now);
            (from.min(to), from.max(to))
        }
        _ => (0, u64::MAX),
    }
}

/// One YYYY-MM-DD day as the number of days since the epoch, by the civil-calendar formula the
/// std-only clocks use: no crate, no timezone, the day the person typed.
fn parse_day(text: &str) -> Option<i64> {
    let mut parts = text.split('-');
    let year: i64 = parts.next()?.parse().ok()?;
    let month: i64 = parts.next()?.parse().ok()?;
    let day: i64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() || month < 1 || month > 12 || day < 1 || day > 31 {
        return None;
    }
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + doe - 719_468)
}

/// `GET /api/usage?period=&model=&from=&to=`: the ledger read back as one row per model plus the
/// totals. An empty or missing file answers zero rows and a zero total, never an error: the New
/// Chat table renders an empty ledger as a quiet zero.
pub(crate) fn usage_report(state: &AppState, query: &str) -> Value {
    let mut period = String::from("all");
    let mut model_filter = String::new();
    let mut from_day = String::new();
    let mut to_day = String::new();
    for pair in query.split('&') {
        let Some((key, value)) = pair.split_once('=') else { continue };
        let decoded = percent_decode(value);
        match key {
            "period" => period = decoded,
            "model" => model_filter = decoded,
            "from" => from_day = decoded,
            "to" => to_day = decoded,
            _ => {}
        }
    }
    let (from_ms, to_ms) = period_window(&period, Some(from_day.as_str()).filter(|s| !s.is_empty()), Some(to_day.as_str()).filter(|s| !s.is_empty()));
    let raw = std::fs::read_to_string(state.data_dir.join("usage.jsonl")).unwrap_or_default();
    let mut rows: Vec<Value> = Vec::new();
    let mut totals = (0u64, 0u64, 0u64, 0u64, 0u64);
    for line in raw.lines() {
        let Ok(record) = serde_json::from_str::<Value>(line) else { continue };
        let at = record["atMs"].as_u64().unwrap_or(0);
        if at < from_ms || at > to_ms {
            continue;
        }
        let model = record["model"].as_str().unwrap_or("local").to_string();
        if !model_filter.is_empty() && model != model_filter {
            continue;
        }
        let fresh = record["freshInputTokens"].as_u64().unwrap_or(0);
        let cached = record["kvCachedTokens"].as_u64().unwrap_or(0);
        let generated = record["generatedTokens"].as_u64().unwrap_or(0);
        let total = record["totalTokens"].as_u64().unwrap_or(fresh + cached + generated);
        totals = (totals.0 + 1, totals.1 + fresh, totals.2 + cached, totals.3 + generated, totals.4 + total);
        if let Some(row) = rows.iter_mut().find(|row| row["model"].as_str() == Some(model.as_str())) {
            row["requests"] = serde_json::json!(row["requests"].as_u64().unwrap_or(0) + 1);
            row["freshInputTokens"] = serde_json::json!(row["freshInputTokens"].as_u64().unwrap_or(0) + fresh);
            row["kvCachedTokens"] = serde_json::json!(row["kvCachedTokens"].as_u64().unwrap_or(0) + cached);
            row["generatedTokens"] = serde_json::json!(row["generatedTokens"].as_u64().unwrap_or(0) + generated);
            row["totalTokens"] = serde_json::json!(row["totalTokens"].as_u64().unwrap_or(0) + total);
        } else {
            rows.push(serde_json::json!({
                "model": model,
                "requests": 1u64,
                "freshInputTokens": fresh,
                "kvCachedTokens": cached,
                "generatedTokens": generated,
                "totalTokens": total,
            }));
        }
    }
    rows.sort_by(|a, b| b["totalTokens"].as_u64().unwrap_or(0).cmp(&a["totalTokens"].as_u64().unwrap_or(0)));
    /* Wave 4: the live KV hit telemetry - the share of the prompt this window's turns did NOT
       prefill, over every record the period holds. The denominator is the prompt the turns
       actually asked for (fresh + cached); a period with no prompt at all answers null rather
       than a flattering zero-percent lie. */
    let prompt_asked = totals.1 + totals.2;
    let kv_hit_percent = if prompt_asked > 0 {
        serde_json::json!(round1_pct(totals.2 as f64 * 100.0 / prompt_asked as f64))
    } else {
        serde_json::Value::Null
    };
    serde_json::json!({
        "ok": true,
        "period": period,
        "models": rows,
        "totals": {
            "requests": totals.0,
            "freshInputTokens": totals.1,
            "kvCachedTokens": totals.2,
            "generatedTokens": totals.3,
            "totalTokens": totals.4,
            "kvHitPercent": kv_hit_percent,
        },
        "writtenBy": "native host, no sidecar",
    })
}

/// One decimal place, the shape a percentage readout prints.
fn round1_pct(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// BUG-007 regression: a bare "cf-" in ordinary prose is no longer a bot-check marker; only
    /// the specific Cloudflare challenge shapes are refused.
    #[test]
    fn a_page_that_merely_mentions_cf_is_read_and_a_challenge_page_is_refused() {
        let normal = "<html><body><p>DNS cf-records and the cf-widget asset ship here.</p></body></html>";
        let (blocked, reason) = classify_page_outcome(
            200,
            normal.len(),
            normal,
            "DNS cf-records and the cf-widget asset ship here.",
        );
        assert!(!blocked, "an ordinary page that mentions cf- is read: {reason}");
        let challenge = "<html><head><script>var s = 'cf-browser-verification'; window.__cf_chl_opt = {};</script></head><body>Just a moment...</body></html>";
        let (blocked, reason) = classify_page_outcome(200, challenge.len(), challenge, "");
        assert!(blocked, "a real challenge page is refused");
        assert!(reason.contains("bot check"), "{reason}");
    }

    /// RISK-003 regression: orphaned .tmp-*.part files are swept by the prune, and a fresh entry
    /// inside the caps is left alone.
    #[test]
    fn the_prune_sweeps_orphaned_temp_files_and_keeps_fresh_entries() {
        let dir = std::env::temp_dir().join(format!("unstrata-web-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("cache dir");
        std::fs::write(dir.join(".tmp-aaaa.part"), b"orphan").expect("orphan one");
        std::fs::write(dir.join(".tmp-bbbb.part"), b"orphan two").expect("orphan two");
        std::fs::write(dir.join("entry.json"), b"{}").expect("entry");
        cache_prune(&dir);
        assert!(!dir.join(".tmp-aaaa.part").exists(), "orphan one is swept");
        assert!(!dir.join(".tmp-bbbb.part").exists(), "orphan two is swept");
        assert!(dir.join("entry.json").exists(), "a fresh entry inside the caps is kept");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// BUG-006 regression: the cap holds in stream. A local loopback server streams a 3 MiB
    /// chunked body; the reader cuts at the cap instead of buffering it whole. A 1 KiB body reads
    /// clean. The SSRF guard belongs to the page-read door, not to this helper - the client here
    /// is a plain pooled client, and the port is an OS-picked ephemeral one, never 8080.
    #[tokio::test]
    async fn the_streaming_cap_cuts_an_oversized_chunked_body() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("a loopback probe binds");
        let addr = listener.local_addr().expect("the probe carries an address");
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                // Read the request headers to the blank line so the server sees a well-formed ask.
                let mut req: Vec<u8> = Vec::new();
                let mut byte = [0u8; 1];
                while !req.ends_with(b"\r\n\r\n") {
                    match stream.read(&mut byte) {
                        Ok(0) => break,
                        Ok(_) => req.push(byte[0]),
                        Err(_) => break,
                    }
                }
                let big = req.starts_with(b"GET /big");
                let mut out: Vec<u8> = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".to_vec();
                let total: usize = if big { 3 * 1024 * 1024 } else { 1024 };
                let chunk = vec![b'x'; 64 * 1024];
                let mut sent = 0usize;
                while sent < total {
                    let n = chunk.len().min(total - sent);
                    out.extend_from_slice(format!("{:X}\r\n", n).as_bytes());
                    out.extend_from_slice(&chunk[..n]);
                    out.extend_from_slice(b"\r\n");
                    sent += n;
                }
                out.extend_from_slice(b"0\r\n\r\n");
                let _ = stream.write_all(&out);
                let _ = stream.flush();
            }
        });
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .expect("the client builds");
        let mut big_response = client
            .get(format!("http://{addr}/big"))
            .send()
            .await
            .expect("the server answers");
        match read_body_capped(&mut big_response).await {
            CappedBody::OverCap => {}
            other => panic!("a 3 MiB chunked body must be cut at the cap: {other:?}"),
        }
        let mut small_response = client
            .get(format!("http://{addr}/small"))
            .send()
            .await
            .expect("the server answers");
        match read_body_capped(&mut small_response).await {
            CappedBody::Read(bytes) => assert_eq!(bytes.len(), 1024, "a small body reads whole"),
            other => panic!("a 1 KiB body reads clean: {other:?}"),
        }
    }

    #[test]
    fn searxng_base_rejects_query_and_fragment_shapes() {
        assert!(searxng_base_shape_ok(&reqwest::Url::parse("http://127.0.0.1:8080/base").expect("base")));
        assert!(!searxng_base_shape_ok(&reqwest::Url::parse("http://127.0.0.1:8080/base?x=1").expect("query")));
        assert!(!searxng_base_shape_ok(&reqwest::Url::parse("http://127.0.0.1:8080/base#fragment").expect("fragment")));
    }

    #[test]
    fn loopback_searxng_redirects_stay_on_one_origin() {
        let origin = reqwest::Url::parse("http://127.0.0.1:8080/base").expect("origin");
        let same = reqwest::Url::parse("http://127.0.0.1:8080/search?q=x").expect("same origin");
        let other_port = reqwest::Url::parse("http://127.0.0.1:8081/search").expect("other port");
        let other_host = reqwest::Url::parse("http://localhost:8080/search").expect("other host");
        let private = reqwest::Url::parse("http://169.254.169.254/").expect("private target");
        assert!(searxng_origin_allowed(&origin, &same));
        assert!(!searxng_origin_allowed(&origin, &other_port));
        assert!(!searxng_origin_allowed(&origin, &other_host));
        assert!(!searxng_origin_allowed(&origin, &private));
    }

    #[test]
    fn multicast_address_literals_are_refused_before_any_socket() {
        for host in ["224.0.0.1", "ff02::1"] {
            assert!(ssrf_blocked_host(host), "multicast {host} is not a public page target");
        }
        assert!(read_page_target("http://224.0.0.1/").is_err());
        assert!(read_page_target("http://[ff02::1]/").is_err());
        assert!(!ssrf_blocked_host("8.8.8.8"), "an ordinary public address remains allowed");
    }

    /// The BOM strip on the settings read: a web_search.json saved with a UTF-8 BOM still answers
    /// its switches, where the raw serde reader answered an empty object.
    #[test]
    fn a_bom_prefixed_settings_file_still_reads() {
        let dir = std::env::temp_dir().join(format!("unstrata-web-bom-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("data dir");
        let mut bytes = vec![0xEF, 0xBB, 0xBF];
        bytes.extend_from_slice(r#"{"provider":"ddg","resultCount":7}"#.as_bytes());
        std::fs::write(dir.join(WEB_SEARCH_CONFIG_FILE), bytes).expect("bom settings");
        let read = web_config_at(&dir);
        assert_eq!(read["provider"], serde_json::json!("ddg"), "the BOM no longer blanks the read");
        assert_eq!(read["resultCount"], serde_json::json!(7), "every key survives the strip");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

