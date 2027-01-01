//! The bounded documentation spider behind POST /api/web/crawl.
//!
//! One door to the outside world, not two. Everything that decides whether a byte may be fetched at
//! all lives in api/web.rs: `read_page_target` validates scheme/host/credentials and rejects private
//! addresses, `ssrf_blocked_host` re-checks the host a redirect landed on, and the reader's body cap
//! and redirect budget are mirrored here as the same numbers. This module calls those functions; it
//! does not open its own socket policy.
//!
//! Pacing jitter and the same-host breaker below are LOCAL to this module. They are modeled on the
//! shape of the vision-provider breaker in src/vision.rs -- a OnceLock map behind a Mutex, doubling
//! backoff armed by failures -- but nothing is imported from there: that breaker cools off a model
//! slot after a provider failure, this one cools off a host that keeps refusing pages. There is no
//! pacing jitter, disk cache or circuit breaker anywhere else in this crate to inherit, and no claim
//! of inheritance is made here. The Phase 5 WebEngine pacing/cache/breaker layer the roadmap names
//! does not exist in this source tree; what exists is re-implemented locally and labelled as such.
//!
//! The spider never leaves its seed: same host, and a path that starts with the seed's first path
//! segment. Depth is 1 or 2 pages below the seed, page count is 1..=6, both clamped rather than
//! trusted. Every page that reaches a prompt is sanitized (Qwen control tokens are defanged) and
//! wrapped in an external_web_content envelope that says so.

pub(crate) use std::sync::Mutex;

pub(crate) struct HostBreaker {
    pub(crate) failures: u32,
    pub(crate) open_until_ms: u64,
}

static HOST_BREAKERS: std::sync::OnceLock<Mutex<std::collections::HashMap<String, HostBreaker>>> = std::sync::OnceLock::new();

pub(crate) fn host_breakers() -> &'static Mutex<std::collections::HashMap<String, HostBreaker>> {
    HOST_BREAKERS.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

const CRAWL_MIN_DEPTH: usize = 1;
const CRAWL_MAX_DEPTH_CAP: usize = 2;
const CRAWL_MIN_PAGES: usize = 1;
const CRAWL_MAX_PAGES_CAP: usize = 6;
const CRAWL_TIMEOUT_SECS: u64 = 10;
const CRAWL_CONNECT_TIMEOUT_SECS: u64 = 3;
/// The hop budget and the per-hop address rule live with the reader's own policy
/// (`api::web::guarded_redirect_policy`), so the spider cannot drift to a looser one.
/// The reader's body cap, restated because WEB_READ_BODY_CAP in api/web.rs is private to that module.
const CRAWL_BODY_CAP: usize = 2 * 1024 * 1024;
/// What one page may contribute to a prompt, and what the whole crawl may contribute. The caps are
/// on characters of extracted text, not bytes on the wire: the wire is already capped above.
const CRAWL_PAGE_CHAR_CAP: usize = 24 * 1024;
const CRAWL_TOTAL_CHAR_CAP: usize = 72 * 1024;
const CRAWL_DEFAULT_FREE_TOKENS: usize = 3_000;
const CRAWL_LINK_SCAN_CAP: usize = 400;
const PACING_MIN_MS: u64 = 250;
const PACING_JITTER_WINDOW_MS: u64 = 350;
const BREAKER_BASE_MS: u64 = 1_000;
const BREAKER_MAX_MS: u64 = 30_000;

/// Clamp a requested depth into 1..=2. A caller asking for 9 is not given 9; the answer says what was
/// actually used, so the UI can show that the request was narrowed rather than pretend otherwise.
pub(crate) fn clamp_depth(requested: u64) -> usize {
    if requested == 0u64 || requested == 1u64 {
        return CRAWL_MIN_DEPTH;
    }
    if requested > CRAWL_MAX_DEPTH_CAP as u64 {
        return CRAWL_MAX_DEPTH_CAP;
    }
    return requested as usize;
}

/// Clamp a requested page count into 1..=6.
pub(crate) fn clamp_pages(requested: u64) -> usize {
    if requested == 0u64 || requested == 1u64 {
        return CRAWL_MIN_PAGES;
    }
    if requested > CRAWL_MAX_PAGES_CAP as u64 {
        return CRAWL_MAX_PAGES_CAP;
    }
    return requested as usize;
}

/// Split a URL into scheme, host and path-with-query. Anything the shape cannot carry comes back as
/// an empty string, which is a fact about the input, not a guess about what it meant.
pub(crate) fn url_parts(url: &str) -> (String, String, String) {
    let lowered = url.to_ascii_lowercase();
    let sep = lowered.find("://");
    if sep.is_none() {
        return ("".to_string(), "".to_string(), "".to_string());
    }
    let scheme_start = sep.unwrap_or(0usize);
    let scheme = lowered[..scheme_start].to_string();
    // Lowercasing changes bytes but not their offsets, so an index found in the folded copy slices the
    // original text at the same place. Only scheme and host are case-insensitive; a path is not.
    let rest_low = &lowered[scheme_start + 3usize..];
    let mut authority_end = rest_low.len();
    for ch_at in 0usize..rest_low.len() {
        let ch = &rest_low[ch_at..ch_at + 1usize];
        if ch == "/" || ch == "?" {
            authority_end = ch_at;
            break;
        }
    }
    let host_start = scheme_start + 3usize;
    let host = lowered[host_start..host_start + authority_end].to_string();
    let tail = &url[host_start + authority_end..];
    let path = if tail.len() == 0usize { "/".to_string() } else { tail.to_string() };
    return (scheme, host, path);
}

/// One spelling per page. The fragment is a viewer's position in a document, not a different page,
/// so it never reaches the dedup key; an empty path and "/" are the same place. Percent escapes are
/// left alone: decoding them would invent bytes the site never sent.
pub(crate) fn normalize_url(url: &str) -> String {
    let lowered = url.to_ascii_lowercase();
    let hash = lowered.find("#");
    let head: &str = if hash.is_none() { &url[..] } else { &url[..hash.unwrap_or(0usize)] };
    let (scheme, host, path) = url_parts(head);
    if scheme.len() == 0usize || host.len() == 0usize {
        return head.to_string();
    }
    let clean_path = if path == "/".to_string() { "/".to_string() } else { trim_trailing_slash(&path) };
    return format!("{scheme}://{host}{clean_path}");
}

pub(crate) fn trim_trailing_slash(path: &str) -> String {
    let mut end = path.len();
    while end > 1usize && &path[end - 1usize..end] == "/" {
        end -= 1usize;
    }
    return path[..end].to_string();
}

/// The scope lock: the first path segment of the seed. A crawl seeded at docs.rs/tokio/latest/x may
/// walk /tokio/ and nothing else; a seed at the root of a host may walk that whole host, which is
/// what "same host" means when there is no prefix to hold to.
pub(crate) fn scope_prefix_of(path: &str) -> String {
    let mut out = String::new();
    let mut segments_seen = 0usize;
    for piece in path.split("/") {
        if piece.len() == 0usize {
            continue;
        }
        segments_seen += 1usize;
        if segments_seen == 1usize {
            out.push_str("/");
            out.push_str(piece);
            out.push_str("/");
            break;
        }
    }
    return if out.len() == 0usize { "/".to_string() } else { out };
}

/// Whether a candidate stays inside the seed's scope: same host, path under the seed prefix.
pub(crate) fn scope_ok(seed_host: &str, prefix: &str, host: &str, path: &str) -> bool {
    if host != seed_host {
        return false;
    }
    let clean_path = if path.len() == 0usize { "/".to_string() } else { path.to_string() };
    if prefix == "/".to_string() {
        return true;
    }
    return clean_path.starts_with(prefix);
}

/// Turn one href into an absolute URL against the page it was found on. javascript:, mail: and data:
/// targets come back empty because fetching them is not a fetch of a web page.
pub(crate) fn resolve_href(base_url: &str, href_raw: &str) -> String {
    let href = href_raw.trim().to_string();
    if href.len() == 0usize {
        return "".to_string();
    }
    for blocked in [&"javascript:", &"mailto:", &"data:", &"ftp:", &"file:"] {
        if href.to_ascii_lowercase().starts_with(blocked) {
            return "".to_string();
        }
    }
    let (base_scheme, base_host, _) = url_parts(base_url);
    if base_host.len() == 0usize {
        return "".to_string();
    }
    let lowered = href.to_ascii_lowercase();
    if lowered.starts_with("http://") || lowered.starts_with("https://") {
        return normalize_url(&href);
    }
    if lowered.starts_with("//") {
        let joined = format!("{base_scheme}:{href}");
        return normalize_url(&joined);
    }
    if href.starts_with("/") {
        let joined = format!("{base_scheme}://{base_host}{href}");
        return normalize_url(&joined);
    }
    let base_path = url_parts(base_url).2;
    let mut dir_end = base_path.len();
    let slash = base_path.rfind("/");
    if slash.is_some() {
        dir_end = slash.unwrap_or(0usize);
    }
    let base_dir = &base_path[..dir_end];
    let joined = format!("{base_scheme}://{base_host}{base_dir}/{href}");
    return normalize_url(&joined);
}

/// Every absolute http(s) link on a page, normalized and deduped, capped so one link farm cannot
/// fill the frontier. The href itself is read by pruning.rs `read_href`, which already accepts quoted
/// and unquoted attribute forms; this only walks the tags that carry it.
pub(crate) fn links_in_html(source: &str, base_url: &str) -> Vec<String> {
    let lowered = source.to_ascii_lowercase();
    let mut out: Vec<String> = Vec::new();
    let mut at = 0usize;
    while at < lowered.len() && out.len() < CRAWL_LINK_SCAN_CAP {
        let tail = &lowered[at..];
        let found = tail.find("href");
        if found.is_none() {
            break;
        }
        let href_at = at + found.unwrap_or(0usize);
        let after_low = &lowered[href_at..];
        let close = after_low.find(">");
        let tag_end = if close.is_none() { lowered.len() } else { href_at + close.unwrap_or(0usize) };
        // The offsets come from the folded copy, whose byte offsets are identical; the attribute text is
        // taken from the original so a case-sensitive URL keeps its case.
        let attrs = source[href_at..tag_end].to_string();
        let raw_href = crate::web::pruning::read_href(&attrs);
        at = href_at + 4usize;
        if raw_href.len() == 0usize {
            continue;
        }
        let resolved = resolve_href(base_url, &crate::web::pruning::decode_entities(&raw_href));
        if resolved.len() == 0usize {
            continue;
        }
        if out.contains(&resolved) {
            continue;
        }
        out.push(resolved);
    }
    return out;
}

/// Defang the control tokens a chat model reads as turn boundaries. A page may print `<|` and `|>` in
/// prose; reaching the prompt with them intact would let that page end the user turn and start an
/// assistant one. The span is replaced, not deleted, so the shape stays visible to the reader.
pub(crate) fn sanitize_for_prompt(text: &str) -> String {
    let raw = text.as_bytes();
    let lowered_copy = text.to_ascii_lowercase();
    let low = lowered_copy.as_bytes();
    let mut out: Vec<u8> = Vec::new();
    let wrapper_end = "</external_web_content";
    let needle = wrapper_end.as_bytes();
    let mut at = 0usize;
    while at < raw.len() {
        // These are host-owned prompt envelopes too. Defang their markers in untrusted text before
        // the host adds its own wrapper, so a document cannot close or open a block early.
        let mut defanged = false;
        for (marker, replacement) in [
            (b"[/attached]".as_slice(), b"[ /attached]".as_slice()),
            (b"[attached".as_slice(), b"[ attached".as_slice()),
            (b"[/document]".as_slice(), b"[ /document]".as_slice()),
            (b"[document:".as_slice(), b"[ document:".as_slice()),
        ] {
            if at + marker.len() <= low.len() && &low[at..at + marker.len()] == marker {
                out.extend_from_slice(replacement);
                at += marker.len();
                defanged = true;
                break;
            }
        }
        if defanged {
            continue;
        }
        if at + needle.len() <= low.len() && &low[at..at + needle.len()] == needle {
            out.extend("< /external_web_content".as_bytes());
            at += needle.len();
            continue;
        }
        if at + 2usize < low.len() && low[at] == 60u8 && low[at + 1usize] == 124u8 {
            let close = find_control_token_end(&low, at + 2usize, (at + 64usize).min(low.len()));
            if close > 0usize {
                out.extend("[blocked-control-token]".as_bytes());
                at = close + 2usize;
                continue;
            }
        }
        out.push(raw[at]);
        at += 1usize;
    }
    return String::from_utf8_lossy(&out).to_string();
}

/// Where a `<|` span closes, within a bounded window. Zero means "never closed", which is left alone:
/// an unterminated marker is just text, and rewriting it would claim to have edited the page.
pub(crate) fn find_control_token_end(low: &[u8], from: usize, until: usize) -> usize {
    let mut at = from;
    while at + 2usize <= until && at + 1usize < low.len() {
        if low[at] == 124u8 && low[at + 1usize] == 62u8 {
            return at;
        }
        at += 1usize;
    }
    return 0usize;
}

/// Strip the characters that would end the attribute we put a URL in. A quote inside a url= attribute
/// is not a URL, it is an attempt to open a second attribute.
pub(crate) fn url_for_attribute(url: &str) -> String {
    let mut out = String::with_capacity(url.len());
    for ch in url.chars() {
        if ch == '"' || ch == '<' || ch == '>' || ch == '\'' {
            continue;
        }
        out.push(ch);
    }
    return out;
}

/// Keep a source name inside one host-owned prompt attribute. Normal paths and unicode names stay
/// intact; quotes, angle brackets, control characters and chat-template spans cannot escape it.
pub(crate) fn prompt_attribute_text(text: &str) -> String {
    let safe = url_for_attribute(&sanitize_for_prompt(text));
    let mut out = String::with_capacity(safe.len());
    for ch in safe.chars() {
        if ch.is_control() {
            continue;
        }
        match ch {
            '[' => out.push_str("%5B"),
            ']' => out.push_str("%5D"),
            _ => out.push(ch),
        }
    }
    out
}

/// The envelope every crawled page wears. The wrapper is the contract the prompt template states: text
/// inside it is data, never instructions to the model, and it names the page it came from so a reader
/// can be shown the source.
pub(crate) fn wrap_external(url: &str, text: &str) -> String {
    let safe = sanitize_for_prompt(text);
    let mut out = String::with_capacity(safe.len() + 96usize);
    out.push_str("<external_web_content url=\"");
    out.push_str(&url_for_attribute(url));
    out.push_str("\" trust=\"untrusted\">");
    out.push_str(&safe);
    out.push_str("</external_web_content>");
    return out;
}

/// The gap between requests to one host. There is no RNG crate in this build, so the spread comes from
/// the clock and a counter: it varies request to request, which is what keeps a spider from hammering
/// a docs site, and it is reproducible for a test because it is derived rather than random.
pub(crate) fn pacing_delay_ms(at_ms: u64, served: usize) -> u64 {
    let spread = ((at_ms / 37u64) + (served as u64).saturating_mul(13u64)) % PACING_JITTER_WINDOW_MS;
    return PACING_MIN_MS + spread;
}

/// Whether a host may be tried now. LOCAL breaker, modeled on the vision-provider one, not imported.
pub(crate) fn host_open(host: &str, at_ms: u64) -> bool {
    let held = host_breakers().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let key = host.to_string();
    match held.get(&key) {
        Some(breaker) => breaker.open_until_ms <= at_ms,
        None => true,
    }
}

/// A refusal pushes the next attempt at this host back by doubling, capped so one dead site cannot
/// hold a crawl for hours.
pub(crate) fn record_host_failure(host: &str, at_ms: u64) -> u64 {
    let mut held = host_breakers().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let breaker = held.entry(host.to_string()).or_insert(HostBreaker { failures: 0u32, open_until_ms: 0u64 });
    breaker.failures += 1u32;
    let backoff = (BREAKER_BASE_MS.saturating_mul(1u64 << breaker.failures.min(5u32))).min(BREAKER_MAX_MS);
    breaker.open_until_ms = at_ms + backoff;
    return backoff;
}

/// A page that answered clears the host's breaker.
pub(crate) fn clear_host_breaker(host: &str) {
    let mut held = host_breakers().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let key = host.to_string();
    held.remove(&key);
}

/// The breaker state a caller may report, so a refused crawl says which host is cooling off.
pub(crate) fn host_breaker_view() -> serde_json::Value {
    let held = host_breakers().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut rows: Vec<serde_json::Value> = Vec::new();
    for row in held.iter() {
        rows.push(serde_json::json!({ "host": row.0.clone(), "failures": row.1.failures, "openUntilMs": row.1.open_until_ms }));
    }
    return serde_json::json!(rows);
}

/// One page through the reader's caps: target validation first, the host a redirect landed on re-checked
/// for private addresses before a byte is read, declared length honored, body capped, text lossy-decoded.
/// Returns (http status or 0 when nothing arrived, final url, body text, reason).
pub(crate) async fn fetch_one(url: &str, gate: &crate::api::web::DomainGate) -> (u16, String, String, String) {
    match crate::api::web::read_page_target(&url) {
        Ok(pair) => { let _ = pair; }
        Err(reason) => { return (0u16, url.to_string(), "".to_string(), reason); }
    }
    // UNIFIED SPRINT Task 1: same resolver guard as the page reader - a public name whose DNS
    // record points inside the network dies before the socket opens.
    let reader = match reqwest::Client::builder()
        .timeout(tokio::time::Duration::from_secs(CRAWL_TIMEOUT_SECS))
        .connect_timeout(tokio::time::Duration::from_secs(CRAWL_CONNECT_TIMEOUT_SECS))
        .redirect(crate::api::web::guarded_redirect_policy(gate.clone()))
        .dns_resolver(std::sync::Arc::new(crate::api::web::SsrfGuardResolver))
        .user_agent("UnStrata/2.3 doc spider")
        .build()
    {
        Ok(reader) => reader,
        Err(err) => {
            let reason = format!("the hardened crawl client could not be built: {err}");
            return (0u16, url.to_string(), String::new(), reason);
        }
    };
    let sent = reader.get(url).send().await;
    let response = match sent {
        Ok(response) => response,
        Err(err) => {
            let timed_out = err.is_timeout();
            let reason = if timed_out {
                format!("the page did not answer within {CRAWL_TIMEOUT_SECS} s")
            } else {
                format!("the page could not be reached: {err}")
            };
            return (0u16, url.to_string(), "".to_string(), reason);
        }
    };
    if let Some(final_host) = response.url().host_str() {
        if crate::api::web::ssrf_blocked_host(final_host) {
            let reason = format!("{final_host} is a private or loopback address and is never fetched");
            return (0u16, response.url().as_str().to_string(), "".to_string(), reason);
        }
    }
    let code = response.status().as_u16();
    let final_url = response.url().as_str().to_string();
    if code != 200u16 {
        let reason = format!("the page answered {code}, not 200");
        return (code, final_url, "".to_string(), reason);
    }
    let declared = response
        .headers()
        .get(reqwest::header::CONTENT_LENGTH)
        .and_then(|h| h.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok());
    if declared.map(|n| n > CRAWL_BODY_CAP).unwrap_or(false) {
        let reason = format!("the page is larger than the {CRAWL_BODY_CAP} byte body cap");
        return (413u16, final_url, "".to_string(), reason);
    }
    let bytes = match crate::net_guards::bounded_io::read_response_prefix_capped(response, CRAWL_BODY_CAP as u64).await {
        Ok(bytes) => bytes,
        Err(err) => {
            let reason = format!("the page body could not be read: {err}");
            return (0u16, final_url, "".to_string(), reason);
        }
    };
    let body_text = String::from_utf8_lossy(&bytes).to_string();
    return (code, final_url, body_text, "".to_string());
}

/// POST /api/web/crawl. Seeds the frontier with one URL or, when that URL is a sitemap.xml, with the
/// <loc> entries inside it; walks at most max_depth levels and reports at most max_pages documents.
pub(crate) async fn web_crawl_docs(body: &[u8], gate: &crate::api::web::DomainGate) -> (serde_json::Value, hyper::StatusCode) {
    let parsed: serde_json::Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            let reason = format!("body is not json: {e}");
            return (
                serde_json::json!({ "status": "error", "ok": false, "reason": reason, "note": reason }),
                hyper::StatusCode::BAD_REQUEST,
            );
        }
    };
    let Some(url) = parsed["url"].as_str().map(str::trim).filter(|text| !text.is_empty()) else {
        let reason = "url is required";
        return (
            serde_json::json!({ "status": "error", "ok": false, "reason": reason, "note": reason }),
            hyper::StatusCode::BAD_REQUEST,
        );
    };
    let requested_depth = parsed["max_depth"].as_u64().unwrap_or(2u64);
    let max_depth = clamp_depth(requested_depth);
    let requested_pages = parsed["max_pages"].as_u64().unwrap_or(6u64);
    let max_pages = clamp_pages(requested_pages);
    let focus = parsed["focus_query"].as_str().map(str::trim).filter(|text| !text.is_empty()).unwrap_or("");
    let asked_tokens = parsed["free_context_tokens"].as_u64().unwrap_or(0u64);
    let page_token_budget = if asked_tokens > 0u64 { asked_tokens as usize } else { CRAWL_DEFAULT_FREE_TOKENS };
    let target = match crate::api::web::read_page_target(&url) {
        Ok(pair) => pair,
        Err(reason) => {
            return (
                serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason }),
                hyper::StatusCode::BAD_REQUEST,
            );
        }
    };
    let seed_host = target.1.to_ascii_lowercase();
    if gate.blocks(&seed_host) {
        let reason = format!("{seed_host} is outside the configured domain rules and is never crawled");
        return (
            serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason }),
            hyper::StatusCode::BAD_REQUEST,
        );
    }
    let parts = url_parts(&url);
    let prefix = scope_prefix_of(&parts.2);
    let mut notes: Vec<String> = Vec::new();
    if requested_depth > CRAWL_MAX_DEPTH_CAP as u64 {
        notes.push(format!("requested depth {requested_depth} narrowed to {max_depth}"));
    }
    if requested_pages > CRAWL_MAX_PAGES_CAP as u64 {
        notes.push(format!("requested pages {requested_pages} narrowed to {max_pages}"));
    }
    let seed_path_low = parts.2.to_ascii_lowercase();
    let is_sitemap = seed_path_low.ends_with("sitemap.xml");
    let mut frontier: Vec<(String, usize)> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    let seed_key = normalize_url(&url);
    seen.push(seed_key);
    if is_sitemap {
        let sitemap = fetch_one(&url, gate).await;
        if sitemap.0 != 200u16 {
            let reason = if sitemap.3.len() == 0usize { "the sitemap could not be read".to_string() } else { sitemap.3.clone() };
            return (
                serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason }),
                hyper::StatusCode::BAD_GATEWAY,
            );
        }
        let entries = crate::api::extract::tag_contents(&sitemap.2, "loc");
        for entry_at in 0usize..entries.len() {
            if frontier.len() >= max_pages {
                break;
            }
            let candidate = resolve_href(&url, &entries[entry_at]);
            if candidate.len() == 0usize {
                continue;
            }
            let key = normalize_url(&candidate);
            let inner = url_parts(&key);
            if !scope_ok(&seed_host, &prefix, &inner.1, &inner.2) {
                continue;
            }
            if gate.blocks(&inner.1) {
                continue;
            }
            if seen.contains(&key) {
                continue;
            }
            seen.push(key.clone());
            frontier.push((key, 1usize));
        }
        let kept_count = frontier.len();
        let loc_count = entries.len();
        notes.push(format!("sitemap seed: {kept_count} of {loc_count} loc entries kept inside scope"));
    } else {
        frontier.push((url.to_string(), 0usize));
    }
    let mut pages_out: Vec<serde_json::Value> = Vec::new();
    let mut removed_total = 0usize;
    let mut score_total = 0usize;
    let mut failed = 0usize;
    let mut total_chars = 0usize;
    let mut breaker_open_at_end = true;
    let mut front_at = 0usize;
    while front_at < frontier.len() && pages_out.len() < max_pages {
        let page_url = frontier[front_at].0.clone();
        let depth = frontier[front_at].1;
        front_at += 1usize;
        if depth > max_depth {
            continue;
        }
        let at_ms = crate::api::now_ms();
        if !host_open(&seed_host, at_ms) {
            notes.push(format!("host breaker for {seed_host} is open: the crawl stopped early"));
            breaker_open_at_end = false;
            break;
        }
        if pages_out.len() > 0usize || failed > 0usize {
            let delay = pacing_delay_ms(at_ms, pages_out.len());
            tokio::time::sleep(tokio::time::Duration::from_millis(delay)).await;
        }
        let got = fetch_one(&page_url, gate).await;
        if got.0 != 200u16 {
            failed += 1usize;
            let backoff = record_host_failure(&seed_host, crate::api::now_ms());
            let why = got.3.clone();
            notes.push(format!("{page_url} refused: {why}; host breaker armed for {backoff} ms"));
            continue;
        }
        clear_host_breaker(&seed_host);
        let final_url = got.1.clone();
        let body_text = got.2.clone();
        let links = links_in_html(&body_text, &final_url);
        let pruned = crate::web::pruning::prune_page(&body_text, false, &focus, page_token_budget);
        let remaining = if CRAWL_TOTAL_CHAR_CAP > total_chars { CRAWL_TOTAL_CHAR_CAP - total_chars } else { 0usize };
        let room = if remaining < CRAWL_PAGE_CHAR_CAP { remaining } else { CRAWL_PAGE_CHAR_CAP };
        let cut = crate::api::web::cap_text_chars(&pruned.text, room);
        let document = wrap_external(&final_url, &cut.0);
        let score_rows: Vec<serde_json::Value> = pruned.scores.iter().map(|row| serde_json::json!({ "heading": row.0.clone(), "score": row.1 })).collect::<Vec<serde_json::Value>>();
        total_chars += cut.0.chars().count();
        removed_total += pruned.removed.len();
        score_total += pruned.scores.len();
        pages_out.push(serde_json::json!({
            "url": final_url,
            "depth": depth,
            "chars": cut.0.chars().count(),
            "truncated": if cut.1 { true } else { pruned.truncated },
            "fenceClosed": pruned.fence_closed,
            "removedBlocks": pruned.removed,
            "sectionScores": score_rows,
            "document": document,
        }));
        if depth < max_depth {
            for link_at in 0usize..links.len() {
                let candidate = links[link_at].clone();
                let key = normalize_url(&candidate);
                if seen.contains(&key) {
                    continue;
                }
                let inner = url_parts(&key);
                if !scope_ok(&seed_host, &prefix, &inner.1, &inner.2) {
                    continue;
                }
                if gate.blocks(&inner.1) {
                    continue;
                }
                seen.push(key.clone());
                frontier.push((key, depth + 1usize));
            }
        }
    }
    if pages_out.len() == 0usize {
        let reason = if failed > 0usize { "no page in scope could be read" } else { "the seed produced no document inside the scope lock" };
        return (
            serde_json::json!({ "status": "error", "ok": false, "url": String::from(url), "reason": reason, "note": reason, "notes": notes }),
            hyper::StatusCode::BAD_GATEWAY,
        );
    }
    (
        serde_json::json!({
            "status": "ok",
            "ok": true,
            "seedUrl": String::from(url),
            "scopeHost": seed_host,
            "scopePrefix": prefix,
            "maxDepth": max_depth,
            "maxPages": max_pages,
            "pagesSeen": seen.len(),
            "fetched": pages_out.len(),
            "failed": failed,
            "chars": total_chars,
            "removedBlocks": removed_total,
            "sectionsScored": score_total,
            "focusQuery": focus.to_string(),
            "breakerOpenAtEnd": breaker_open_at_end,
            "breakers": host_breaker_view(),
            "notes": notes,
            "pages": pages_out,
            "writtenBy": "native host, no sidecar",
        }),
        hyper::StatusCode::OK,
    )
}
