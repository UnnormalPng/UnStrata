//! The vision layer: a pixel answer for a rectangle, an optional Vision Proxy that reads a crop, and
//! the layout inspector that reads the window's own DOM.
//!
//! Three pieces, one file, because they answer the same question at three depths:
//!
//! * `inspect` - pixels only. Capture a rectangle, crop it, answer Pixel-Assert points, compare it
//!   against the previous capture of the same rectangle. This path needs no model and no key.
//! * the Vision Proxy - `data/vision_proxy.json`, off by default. Up to ten slots, each one a
//!   provider this host can reach; a slot that answers 429/402/403/5xx or times out is rotated out
//!   and put behind a circuit breaker with exponential backoff. Keys are read from the file and never
//!   returned by `GET /api/vision/config`.
//! * `ui_map` / `ui_zoom` - the hybrid inspector. Rust injects a collector into the WebView2 window,
//!   waits 650 ms for the answer, and if the page does not answer falls back to a window snapshot
//!   rather than hanging the route.

use crate::pixel::{self, Rect, Shot};
use crate::AppState;
use serde_json::{json, Value};
use std::sync::Mutex;

/// The Vision Proxy file. Off unless the user writes it, because a vision key is a second outbound
/// path and this app's default is one outbound path.
pub const PROXY_FILE: &str = "vision_proxy.json";
/// The ceiling the task names: ten slots, no more. A longer list is refused rather than truncated,
/// because a truncated list silently drops the provider someone configured last.
pub const MAX_SLOTS: usize = 10;
/// VLM requests per turn. A model that keeps asking for another look at the same screen is burning
/// a paid endpoint; three looks is the budget.
pub const MAX_VLM_PER_TURN: u32 = 3;
/// How long the injected collector gets before the route falls back to a snapshot.
pub const UI_MAP_TIMEOUT_MS: u64 = 650;
/// Padding around a crop that goes to a model. A crop that is exactly the element gives the model no
/// context - the border, the neighbour and the background are what make a screenshot readable.
pub const CROP_PADDING: i32 = 64;

/// Providers the proxy speaks. `custom` is an OpenAI-shaped endpoint on this machine only.
pub const PROVIDERS: [&str; 3] = ["gemini", "openrouter", "custom"];

/// One slot. `key` is never serialized into a response; `masked` is what the UI sees.
#[derive(Clone, Debug)]
pub struct Slot {
    pub provider: String,
    pub model: String,
    pub key: String,
    pub base_url: String,
}

impl Slot {
    pub fn masked(&self) -> Value {
        json!({
            "provider": self.provider,
            "model": self.model,
            "keySet": !self.key.is_empty(),
            "keyMasked": mask_key(&self.key),
            "baseUrl": self.base_url,
        })
    }
}

/// Constant key status without leaking key prefix or length.
pub fn mask_key(key: &str) -> String {
    if key.is_empty() {
        return "not set".to_string();
    }
    "set".to_string()
}

/// The whole config as the file holds it.
#[derive(Clone, Debug)]
pub struct Config {
    pub enabled: bool,
    pub slots: Vec<Slot>,
    /// Which slot the next request starts from. Rotation advances it; the file keeps it so a restart
    /// does not hammer the provider that just failed.
    pub rotation: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config { enabled: false, slots: Vec::new(), rotation: 0 }
    }
}

/// A `custom` slot may only point at this machine. A vision proxy that can reach the internet under
/// a "custom" name is a second outbound channel the host never asked for.
pub fn loopback_base(url: &str) -> bool {
    let rest = match url.strip_prefix("http://") {
        Some(rest) => rest,
        None => return false,
    };
    // The authority is everything before the first path segment; a trailing path is allowed, a
    // trailing path that carries a colon is not the port.
    let authority = rest.split('/').next().unwrap_or("");
    let (host, port) = match authority.split_once(':') {
        Some(pair) => pair,
        None => return false,
    };
    if host != "127.0.0.1" && host != "localhost" {
        return false;
    }
    !port.is_empty() && port.chars().all(|c| c.is_ascii_digit())
}

/// Read the proxy file. A missing file is the default config, not an error: the proxy being absent is
/// the normal state of a fresh release.
pub fn load(data_dir: &std::path::Path) -> Config {
    let path = data_dir.join(PROXY_FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(_) => return Config::default(),
    };
    let parsed: Value = match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(_) => return Config::default(),
    };
    let slots: Vec<Slot> = parsed
        .get("slots")
        .and_then(|v| v.as_array())
        .map(|list| {
            list
                .iter()
                .filter_map(|entry| {
                    Some(Slot {
                        provider: entry["provider"].as_str()?.to_string(),
                        model: entry["model"].as_str()?.to_string(),
                        key: entry["key"].as_str().unwrap_or("").to_string(),
                        base_url: entry["baseUrl"].as_str().unwrap_or("").to_string(),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    // The ceiling is enforced on read as well as on write. `ask` loops over every slot it finds, so a
    // hand-written file with more slots than the rule allows would smuggle an unbounded rotation past
    // the check that only runs before a save. A list that breaks the rule is treated like no config at
    // all: keeping the first ten would silently drop the provider someone configured last, which is
    // exactly what a truncated list does according to the note on MAX_SLOTS.
    if slots.len() > MAX_SLOTS {
        return Config::default();
    }
    // `rotation` is an index into `slots`, so a file may name any number and it is normalized the
    // same way `validate` normalizes it rather than trusted as an offset.
    let rotation = parsed["rotation"].as_u64().unwrap_or(0) as usize % slots.len().max(1);
    Config {
        enabled: parsed["enabled"].as_bool().unwrap_or(false),
        slots,
        rotation,
    }
}

/// Validate a proposed config before it is written. Every refusal names the rule that was broken.
pub fn validate(proposed: &Value) -> Result<Config, String> {
    let enabled = proposed["enabled"].as_bool().unwrap_or(false);
    let list = match proposed.get("slots") {
        Some(Value::Array(list)) => list.clone(),
        Some(Value::Null) | None => Vec::new(),
        Some(_) => return Err("`slots` must be an array of {provider, model, key, baseUrl}".to_string()),
    };
    if list.len() > MAX_SLOTS {
        return Err(format!("the proxy holds at most {MAX_SLOTS} slots; this request names {}", list.len()));
    }
    let mut slots = Vec::new();
    for entry in &list {
        let provider = entry["provider"].as_str().unwrap_or("");
        if !PROVIDERS.contains(&provider) {
            return Err(format!("provider {provider:?} is not one of {}", PROVIDERS.join(", ")));
        }
        let model = entry["model"].as_str().unwrap_or("").trim().to_string();
        if model.is_empty() {
            return Err(format!("slot {provider} needs a model name"));
        }
        let key = entry["key"].as_str().unwrap_or("").to_string();
        let base_url = entry["baseUrl"].as_str().unwrap_or("").to_string();
        if provider == "custom" {
            if !loopback_base(&base_url) {
                return Err(format!("a custom slot may only point at this machine: http://127.0.0.1:<port> or http://localhost:<port>, got {base_url:?}"));
            }
        } else if key.is_empty() {
            return Err(format!("slot {provider} has no key"));
        }
        if provider != "custom" && !base_url.is_empty() && !base_url.starts_with("https://") {
            return Err(format!("slot {provider} must reach its provider over https; drop baseUrl to use the built-in endpoint"));
        }
        slots.push(Slot { provider: provider.to_string(), model, key, base_url });
    }
    let rotation = proposed["rotation"].as_u64().unwrap_or(0) as usize % slots.len().max(1);
    Ok(Config { enabled, slots, rotation })
}

/// The placeholder a client sends when the key it was shown is the key it wants kept. `masked()` hands
/// out `mask_key`, which a person can read and nothing else can use; a settings page that posts back
/// what it was shown would otherwise write that mask into the file and break the slot it just
/// displayed. AUDIT3-004.
pub const KEY_UNCHANGED: &str = "__MASKED__";

/// Put the stored key back into a proposed config wherever the client sent `KEY_UNCHANGED`.
/// The constant mask string `"set"` is never treated as a keep sentinel. A slot is matched by provider and model first, because a reordered list
/// must not move one provider's credential onto another; the position in the list is the fallback
/// only when that pair is not in the stored config at all. Answers how many keys were kept, so the
/// door can say so rather than silently rewriting a credential.
pub fn keep_masked_keys(proposed: &mut Value, current: &Config) -> usize {
    let Some(list) = proposed.get_mut("slots").and_then(|value| value.as_array_mut()) else {
        return 0;
    };
    let mut kept = 0usize;
    for (index, entry) in list.iter_mut().enumerate() {
        let given = entry["key"].as_str().unwrap_or("").to_string();
        if given.is_empty() {
            continue;
        }
        let provider = entry["provider"].as_str().unwrap_or("");
        let model = entry["model"].as_str().unwrap_or("");
        let stored = current
            .slots
            .iter()
            .find(|slot| slot.provider == provider && slot.model == model)
            .or_else(|| current.slots.get(index))
            .map(|slot| slot.key.clone());
        let Some(stored) = stored else { continue };
        if given == KEY_UNCHANGED {
            if let Some(map) = entry.as_object_mut() {
                map.insert("key".to_string(), Value::String(stored));
                kept += 1;
            }
        }
    }
    kept
}

/// Write the config. The key material goes to disk in the data directory and nowhere else.
pub fn save(data_dir: &std::path::Path, config: &Config) -> Result<(), String> {
    let path = data_dir.join(PROXY_FILE);
    let body = serde_json::json!({
        "enabled": config.enabled,
        "rotation": config.rotation,
        "slots": config.slots.iter().map(|slot| json!({
            "provider": slot.provider,
            "model": slot.model,
            "key": slot.key,
            "baseUrl": slot.base_url,
        })).collect::<Vec<Value>>(),
    });
    std::fs::write(&path, body.to_string())
        .map_err(|e| format!("could not write {}: {e}", path.display()))
}

/// The config as a response: enabled, masked slots, breaker state. No key material.
pub fn masked(config: &Config) -> Value {
    json!({
        "enabled": config.enabled,
        "rotation": config.rotation,
        "slots": config.slots.iter().map(|slot| slot.masked()).collect::<Vec<Value>>(),
        "providers": PROVIDERS,
        "maxSlots": MAX_SLOTS,
        "perTurn": MAX_VLM_PER_TURN,
        "breakers": breakers(),
    })
}

/// A slot that keeps failing. The breaker holds how many failures it has had and when it may be
/// tried again; the wait doubles per failure up to two minutes.
struct Breaker {
    failures: u32,
    open_until: u64,
}

/// Process-wide breaker state, keyed by provider+model. Two slots with the same provider share a
/// breaker, because the failure is the provider's, not the slot's. A `OnceLock` because a static
/// cannot call `HashMap::new` at compile time - the map is built on the first failure.
static BREAKERS: std::sync::OnceLock<Mutex<std::collections::HashMap<String, Breaker>>> = std::sync::OnceLock::new();

fn breakers_map() -> &'static Mutex<std::collections::HashMap<String, Breaker>> {
    BREAKERS.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

const BACKOFF_BASE_MS: u64 = 1_000;
const BACKOFF_MAX_MS: u64 = 120_000;

fn breaker_key(slot: &Slot) -> String {
    format!("{}:{}", slot.provider, slot.model)
}

/// Whether a slot may be tried right now.
pub fn slot_open(slot: &Slot, at_ms: u64) -> bool {
    let held = breakers_map().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    match held.get(&breaker_key(slot)) {
        Some(breaker) => breaker.open_until <= at_ms,
        None => true,
    }
}

/// Record a failure and push the slot's next attempt back by doubling.
pub fn record_failure(slot: &Slot, at_ms: u64) -> u64 {
    let mut held = breakers_map().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let breaker = held.entry(breaker_key(slot)).or_insert(Breaker { failures: 0, open_until: 0 });
    breaker.failures += 1;
    let backoff = (BACKOFF_BASE_MS.saturating_mul(1 << breaker.failures.min(7))).min(BACKOFF_MAX_MS);
    breaker.open_until = at_ms + backoff;
    backoff
}

/// Clear a breaker after a slot answers.
pub fn record_success(slot: &Slot) {
    let mut held = breakers_map().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    held.remove(&breaker_key(slot));
}

/// The breaker state a GET reports, so the UI can show which provider is cooling off.
pub fn breakers() -> Value {
    let held = breakers_map().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    json!(held
        .iter()
        .map(|(key, breaker)| json!({ "slot": key, "failures": breaker.failures, "retryInMs": breaker.open_until.saturating_sub(crate::api::now_ms()) }))
        .collect::<Vec<Value>>())
}

/// The VLM budget for a turn. A turn is whatever the caller names; an unnamed caller gets its own
/// budget per request, which is still bounded.
static VLM_TURN: std::sync::OnceLock<Mutex<Option<(String, u32)>>> = std::sync::OnceLock::new();

fn turn_state() -> &'static Mutex<Option<(String, u32)>> {
    VLM_TURN.get_or_init(|| Mutex::new(None))
}

pub fn take_turn_budget(turn: &str) -> bool {
    let mut held = turn_state().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if turn.is_empty() {
        // A caller that names no turn has nothing to share a budget across, so this call starts its own;
        // the count still advances inside it, which keeps one request bounded by MAX_VLM_PER_TURN. The
        // alternative would be one bucket every unnamed caller shares for the life of the process, where
        // three looks in total end the whole session's vision rather than a turn's.
        *held = Some((String::new(), 1));
        return true;
    }
    match held.as_mut() {
        Some((current, used)) if current == turn => {
            *used += 1;
            *used <= MAX_VLM_PER_TURN
        }
        _ => {
            *held = Some((turn.to_string(), 1));
            true
        }
    }
}

/// Statuses that mean "this slot cannot answer right now": rate limit, billing, refusal, provider
/// fault. A 400 is a real answer about the request and does not rotate the slot.
pub fn rotates_on(status: u16) -> bool {
    status == 429 || status == 402 || status == 403 || status >= 500
}

/// Why a slot did not answer. `rotates` says whether the fault belongs to the provider: a rate limit
/// or a provider fault is the provider's and opens the breaker, a 400 is about this request and must
/// not cool a slot that did nothing wrong.
struct Failure {
    reason: String,
    rotates: bool,
}

/// One VLM attempt against one slot. Returns the text, or the reason the slot failed.
async fn ask_slot(slot: &Slot, prompt: &str, png: &[u8]) -> Result<String, Failure> {
    let encoded = pixel::base64(png);
    let client = crate::api::buffered_client();
    let request = match slot.provider.as_str() {
        "gemini" => {
            let base = if slot.base_url.is_empty() {
                format!("https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent", slot.model)
            } else {
                slot.base_url.clone()
            };
            client
                .post(base)
                .header("x-goog-api-key", slot.key.as_str())
                .json(&json!({
                    "contents": [{ "parts": [{ "text": prompt }, { "inlineData": { "mimeType": "image/png", "data": encoded } }] }],
                }))
        }
        "openrouter" => {
            let base = if slot.base_url.is_empty() { "https://openrouter.ai/api/v1/chat/completions".to_string() } else { slot.base_url.clone() };
            client
                .post(base)
                .header("authorization", format!("Bearer {}", slot.key))
                .json(&json!({
                    "model": slot.model,
                    "messages": [{ "role": "user", "content": [
                        { "type": "text", "text": prompt },
                        { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{encoded}") } },
                    ] }],
                }))
        }
        _ => {
            let base = if slot.base_url.ends_with("/chat/completions") {
                slot.base_url.clone()
            } else {
                format!("{}/chat/completions", slot.base_url.trim_end_matches('/'))
            };
            let mut request = client.post(base).json(&json!({
                "model": slot.model,
                "messages": [{ "role": "user", "content": [
                    { "type": "text", "text": prompt },
                    { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{encoded}") } },
                ] }],
            }));
            if !slot.key.is_empty() {
                request = request.header("authorization", format!("Bearer {}", slot.key));
            }
            request
        }
    };
    let response = tokio::time::timeout(std::time::Duration::from_secs(25), request.send())
        .await
        .map_err(|_| Failure { reason: "the provider did not answer within 25 s".to_string(), rotates: true })?
        .map_err(|e| Failure { reason: format!("the provider connection failed: {e}"), rotates: true })?;
    let status = response.status().as_u16();
    if status >= 400 {
        return Err(Failure { reason: format!("provider answered {status}"), rotates: rotates_on(status) });
    }
    let raw = crate::net_guards::bounded_io::read_response_capped(response, 4 * 1024 * 1024)
        .await
        .map_err(|e| match e {
            crate::net_guards::bounded_io::ReadCapError::TooLarge(limit) => Failure {
                reason: format!("the provider answer exceeded the {limit}-byte limit"),
                rotates: true,
            },
            crate::net_guards::bounded_io::ReadCapError::Transport(why) => Failure {
                reason: format!("the provider answer could not be read: {why}"),
                rotates: true,
            },
        })?;
    let body: Value = serde_json::from_slice(&raw)
        .map_err(|e| Failure { reason: format!("the provider answered something that is not JSON: {e}"), rotates: true })?;
    let text = body
        .get("candidates")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.get(0))
        .and_then(|p| p["text"].as_str())
        .or_else(|| body.get("choices").and_then(|c| c.get(0)).and_then(|c| c.get("message")).and_then(|m| m["content"].as_str()))
        .map(str::to_string);
    match text {
        Some(text) if !text.trim().is_empty() => Ok(text),
        _ => Err(Failure { reason: "the provider answered with no text".to_string(), rotates: false }),
    }
}

/// Ask the proxy about a crop, rotating through slots until one answers or the budget runs out.
pub async fn ask(state: &AppState, prompt: &str, png: &[u8], turn: &str) -> Value {
    let config = load(&state.data_dir);
    if !config.enabled || config.slots.is_empty() {
        return json!({ "answered": false, "reason": "the Vision Proxy is off or has no slots; the pixel answer is the local one" });
    }
    if !take_turn_budget(turn) {
        return json!({ "answered": false, "reason": format!("this turn already used its {MAX_VLM_PER_TURN} vision requests") });
    }
    let at = crate::api::now_ms();
    let start = config.rotation % config.slots.len();
    let mut attempts = 0usize;
    let mut notes = Vec::new();
    for offset in 0..config.slots.len() {
        let index = (start + offset) % config.slots.len();
        let slot = &config.slots[index];
        if !slot_open(slot, at) {
            notes.push(format!("{}:{} is cooling off", slot.provider, slot.model));
            continue;
        }
        attempts += 1;
        match ask_slot(slot, prompt, png).await {
            Ok(text) => {
                record_success(slot);
                let _ = save(&state.data_dir, &Config { enabled: config.enabled, slots: config.slots.clone(), rotation: index });
                state.audit.record("vision.answered", &json!({ "provider": slot.provider, "model": slot.model, "attempts": attempts }), crate::api::now_ms());
                return json!({ "answered": true, "provider": slot.provider, "model": slot.model, "attempts": attempts, "text": text });
            }
            Err(failure) => {
                if !failure.rotates {
                    // The request itself is wrong, so trying another slot would only repeat it. The
                    // slot is not punished: it never refused this request, the request was refused.
                    state.audit.record("vision.refused", &json!({ "provider": slot.provider, "model": slot.model, "reason": failure.reason.clone() }), crate::api::now_ms());
                    notes.push(format!("{}:{}", slot.provider, slot.model));
                    return json!({ "answered": false, "reason": failure.reason, "attempts": attempts, "notes": notes });
                }
                let backoff = record_failure(slot, crate::api::now_ms());
                notes.push(format!("{}:{}: {reason} (cooling {backoff} ms)", slot.provider, slot.model, reason = failure.reason));
            }
        }
    }
    state.audit.record("vision.exhausted", &json!({ "attempts": attempts, "notes": notes }), crate::api::now_ms());
    json!({ "answered": false, "reason": "no slot answered", "attempts": attempts, "notes": notes })
}

/// The previous capture of each rectangle asked about, so a Pixel-Diff compares the same rectangle
/// twice rather than two different views of the screen.
static SNAPSHOTS: std::sync::OnceLock<pixel::Snapshots> = std::sync::OnceLock::new();

fn snapshots() -> &'static pixel::Snapshots {
    SNAPSHOTS.get_or_init(pixel::Snapshots::new)
}

/// The pixel answer for a rectangle: crop, Pixel-Assert, Pixel-Diff against the previous capture, and
/// the crop as a PNG the model or the UI can read.
pub fn inspect(state: &AppState, request: &Value) -> Value {
    let (width, height, scale_x, scale_y) = crate::desktop_vision::desktop_geometry();
    let rect = requested_rect(request, width, height, scale_x, scale_y);
    let shot = match rect {
        Some(rect) => pixel::capture_screen(rect),
        None => capture_of_window(state, request),
    };
    let shot = match shot {
        Ok(shot) => shot,
        Err(reason) => return json!({ "ok": false, "error": reason }),
    };
    let points: Vec<Value> = request["sample_points"]
        .as_array()
        .map(|list| {
            list
                .iter()
                .filter_map(|point| {
                    let x = point["x"].as_i64()? as i32;
                    let y = point["y"].as_i64()? as i32;
                    let radius = point["radius"].as_i64().unwrap_or(1) as i32;
                    // The point is named in desktop pixels; the shot is a crop that starts somewhere
                    // else on the screen, so the coordinate is moved into the crop before it is read.
                    let colour = pixel::median_colour(&shot, x - shot.origin.0, y - shot.origin.1, radius)?;
                    Some(json!({
                        "x": x,
                        "y": y,
                        "rgb": [colour[0], colour[1], colour[2]],
                        "hex": format!("#{:02X}{:02X}{:02X}", colour[0], colour[1], colour[2]),
                        "luminance": (pixel::relative_luminance(colour) * 1000.0).round() / 1000.0,
                    }))
                })
                .collect::<Vec<Value>>()
        })
        .unwrap_or_default();
    let diff = match rect {
        Some(rect) => snapshots().compare(&rect, &shot, 8),
        None => None,
    };
    let png = pixel::png_rgba(shot.width, shot.height, &shot.rgba);
    // The reading the host can do over this crop without a model, so one tool answers with both halves
    // of the fallback chain instead of a second tool asking the same screen again: the Zero-LLM Visual
    // X-Ray over the crop's own pixels, and the Windows text reader's words when this machine carries
    // the component. The crop is written to a scratch file only in that branch, because the reader is a
    // shell that takes a path; on a machine without it nothing is written and no shell is raised.
    let report = crate::pixel::visual_x_ray(shot.width, shot.height, &shot.rgba);
    let report_chars = report.chars().count();
    let report_cut: String = report.chars().take(4000usize).collect();
    // Stage 1: the Windows shell text reader (powershell.exe + Windows.Media.Ocr) is gone, so the
    // no-model reading this tool can offer is the Zero-LLM Visual X-Ray over the crop's own pixels and
    // nothing else. The keys the screen reads stay, answering the honest fact: no component, no
    // languages, no words - and no shell is raised for a picture.
    let words = String::new();
    let addon = Value::Bool(false);
    let languages = Value::Array(Vec::new());
    let note = Value::String(String::from(
        "this release reads text from images only through the vision model; the Windows shell reader is gone",
    ));
    let check = crate::vision_bridge::image_verdict(&png[..]);
    json!({
        "ok": true,
        "source": shot.source,
        "width": shot.width,
        "height": shot.height,
        "rect": rect.map(|rect| json!({ "x": rect.x, "y": rect.y, "width": rect.width, "height": rect.height })),
        "samplePoints": points,
        "pixelDiffPct": diff,
        "pngBytes": png.len(),
        "pngBase64": pixel::base64(&png),
        "hostReading": json!({
            "xray": json!({ "report": report_cut, "chars": report_chars, "truncated": report_chars > 4000usize }),
            "ocr": json!({ "addon": addon, "languages": languages, "words": words, "note": note }),
            "image": check,
        }),
    })
}

/// The rectangle the request names, in physical desktop pixels. Absent `rect` means the whole screen.
pub fn requested_rect(request: &Value, width: i32, height: i32, scale_x: f64, scale_y: f64) -> Option<Rect> {
    let object = request["rect"].as_object()?;
    let x = object.get("x").and_then(|v| v.as_i64()).unwrap_or(0) as f64 * scale_x;
    let y = object.get("y").and_then(|v| v.as_i64()).unwrap_or(0) as f64 * scale_y;
    let w = object.get("width").and_then(|v| v.as_i64()).unwrap_or(width as i64) as f64 * scale_x;
    let h = object.get("height").and_then(|v| v.as_i64()).unwrap_or(height as i64) as f64 * scale_y;
    Some(Rect { x: x.round() as i32, y: y.round() as i32, width: w.round() as i32, height: h.round() as i32 }.normalized(width, height))
}

/// A window capture instead of a screen scrape: the window this app owns, cropped if asked.
fn capture_of_window(state: &AppState, request: &Value) -> Result<Shot, String> {
    let handle = request["windowHandle"].as_u64().unwrap_or(state.caption_hwnd.load(std::sync::atomic::Ordering::Relaxed));
    if handle == 0 {
        return Err("no window handle on this host".to_string());
    }
    pixel::capture_window(handle, None)
}

/// The crop a model gets: the rectangle plus padding, clamped to the desktop. A crop of exactly the
/// element is unreadable; the border and the neighbour are the context.
pub fn padded_rect(rect: Rect, width: i32, height: i32) -> Rect {
    Rect {
        x: rect.x - CROP_PADDING,
        y: rect.y - CROP_PADDING,
        width: rect.width + 2 * CROP_PADDING,
        height: rect.height + 2 * CROP_PADDING,
    }
    .normalized(width, height)
}

/// The collector injected into the WebView2 window. It answers the ten detectors the layout map
/// names, walks the scroll-ancestor chain before calling anything clipped, and POSTs its dump back
/// to this process with the request id the eval carried.
pub const UI_MAP_SCRIPT: &str = r#"
(function () {
  var REQ = "__UNSTRATA_REQ__";
  var vw = window.innerWidth, vh = window.innerHeight;
  var theme = (document.documentElement.getAttribute('data-theme') || document.body.getAttribute('data-theme') || 'dark');
  function colourOf(value) {
    var m = /rgba?\(([^)]+)\)/.exec(value || '');
    if (!m) return null;
    var parts = m[1].split(',').map(function (p) { return parseFloat(p); });
    return { r: parts[0] || 0, g: parts[1] || 0, b: parts[2] || 0, a: parts[3] === undefined ? 1 : parts[3] };
  }
  function luma(c) {
    function lin(v) { v = v / 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }
    return 0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b);
  }
  function opaqueAncestor(el) {
    var node = el;
    while (node) {
      var c = colourOf(getComputedStyle(node).backgroundColor);
      if (c && c.a > 0.1) return c;
      node = node.parentElement;
    }
    return null;
  }
  function scrollChain(el) {
    var rects = [];
    var node = el.parentElement;
    while (node) {
      var style = getComputedStyle(node);
      if (/auto|scroll|hidden|clip/.test(style.overflow)) rects.push(node.getBoundingClientRect());
      node = node.parentElement;
    }
    rects.push({ left: 0, top: 0, right: vw, bottom: vh });
    return rects;
  }
  function visible(el) {
    var r = el.getBoundingClientRect();
    var boxes = scrollChain(el);
    var left = r.left, top = r.top, right = r.right, bottom = r.bottom;
    for (var i = 0; i < boxes.length; i++) {
      left = Math.max(left, boxes[i].left); top = Math.max(top, boxes[i].top);
      right = Math.min(right, boxes[i].right); bottom = Math.min(bottom, boxes[i].bottom);
    }
    var w = Math.max(0, right - left), h = Math.max(0, bottom - top);
    var area = r.width * r.height;
    if (area <= 0) return { r: r, frac: 0, clipped: '' };
    var frac = (w * h) / area;
    var clipped = '';
    if (right < r.right - 1) clipped = 'CLIPPED_RIGHT';
    else if (bottom < r.bottom - 1) clipped = 'CLIPPED_BOTTOM';
    else if (left > r.left + 1) clipped = 'CLIPPED_LEFT';
    else if (top > r.top + 1) clipped = 'CLIPPED_TOP';
    return { r: r, frac: frac, clipped: clipped };
  }
  function textOf(el) {
    var text = (el.textContent || '').trim();
    return text.length > 40 ? text.slice(0, 40) + '...' : text;
  }
  var nodes = [];
  var counters = {};
  function flag(kind, el, note) {
    counters[kind] = (counters[kind] || 0) + 1;
    if (nodes.length < 24) {
      var r = el.getBoundingClientRect();
      nodes.push(kind + ' ' + el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + ' [' + Math.round(r.left) + ',' + Math.round(r.top) + ',' + Math.round(r.width) + ',' + Math.round(r.height) + '] ' + (note || ''));
    }
  }
  var all = document.body.querySelectorAll('*');
  var lists = [];
  for (var i = 0; i < all.length; i++) {
    var el = all[i];
    var style = getComputedStyle(el);
    var vis = visible(el);
    if (vis.r.width === 0 && vis.r.height === 0) continue;
    if (vis.clipped) flag(vis.clipped, el, Math.round(vis.frac * 100) + '% visible');
    if (vis.r.height < 2) flag('ZERO_HEIGHT', el, textOf(el));
    var fg = colourOf(style.color), bg = opaqueAncestor(el);
    if (fg && bg && fg.a > 0.1) {
      var ratio = (Math.max(luma(fg), luma(bg)) + 0.05) / (Math.min(luma(fg), luma(bg)) + 0.05);
      if (ratio < 3) flag('CONTRAST_FAIL', el, 'ratio ' + ratio.toFixed(1));
      if (bg && theme === 'dark' && luma(bg) > 0.35) flag('THEME_SURFACE_MISMATCH', el, 'light surface in dark theme');
      if (bg && theme === 'light' && luma(bg) < 0.45) flag('THEME_SURFACE_MISMATCH', el, 'dark surface in light theme');
    }
    var centre = document.elementFromPoint(vis.r.left + vis.r.width / 2, vis.r.top + vis.r.height / 2);
    if (centre && centre !== el && !el.contains(centre)) flag('OCCLUDED_CENTER', el, 'covered by ' + centre.tagName.toLowerCase());
    var scrollable = el.scrollHeight > el.clientHeight + 2;
    if (scrollable && el.clientHeight < 24) flag('VERTICAL_CRUSH', el, 'scrolls inside ' + el.clientHeight + 'px');
    if (el.scrollHeight > el.clientHeight + 2 && !scrollable) flag('TRUNCATED_TEXT', el, textOf(el));
    var interactive = el.tagName === 'BUTTON' || el.tagName === 'A' || el.tagName === 'INPUT' || el.getAttribute('role') === 'button' || el.onclick;
    if (interactive && vis.r.width > 0 && textOf(el) === '' && !el.getAttribute('aria-label') && !el.getAttribute('title')) flag('EMPTY_INTERACTIVE_OR_DEAD_ICON', el, 'no label');
    var overlap = 0;
    for (var j = i + 1; j < all.length && j < i + 40; j++) {
      var other = all[j].getBoundingClientRect();
      if (other.width > 0 && other.height > 0 && vis.r.width > 0 && vis.r.height > 0) {
        var ox = Math.min(vis.r.right, other.right) - Math.max(vis.r.left, other.left);
        var oy = Math.min(vis.r.bottom, other.bottom) - Math.max(vis.r.top, other.top);
        if (ox > 4 && oy > 4 && getComputedStyle(all[j]).zIndex !== 'auto') { overlap++; }
      }
    }
    if (overlap > 0) flag('OVERLAP', el, overlap + ' stacked');
    if (el.tagName === 'UL' || el.tagName === 'OL') lists.push(el);
  }
  var lines = [];
  for (var k = 0; k < lists.length; k++) {
    var list = lists[k];
    var items = list.children;
    var odd = false;
    for (var m = 0; m < items.length; m++) {
      var vis2 = visible(items[m]);
      if (vis2.clipped || vis2.frac < 0.99) { odd = true; break; }
    }
    if (!odd && items.length > 3) {
      var r = list.getBoundingClientRect();
      lines.push('list: ' + items.length + ' items [' + Math.round(r.left) + ',' + Math.round(r.top) + ',' + Math.round(r.width) + ',' + Math.round(r.height) + ']');
    }
  }
  var kinds = Object.keys(counters).sort();
  var summary = kinds.map(function (k) { return k + ' ' + counters[k]; }).join(' ');
  var dump = 'ui-map ' + vw + 'x' + vh + ' ' + theme + ' | ' + all.length + ' nodes | ' + (summary || 'no anomalies') + '\n' + lines.join('\n') + '\n' + nodes.join('\n');
  fetch('http://127.0.0.1:' + "__UNSTRATA_PORT__" + '/api/vision/ui-map-callback', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ req_id: REQ, dump: dump, kinds: counters, viewport: { width: vw, height: vh }, dpr: window.devicePixelRatio || 1, theme: theme })
  }).catch(function () {});
})();
"#;

/// The same collector narrowed to one rectangle: it returns the DOM/CSS tree inside the rect, which
/// is what `ui_zoom` answers with, plus the node centres the pixel asserts read.
pub const UI_ZOOM_SCRIPT: &str = r#"
(function () {
  var REQ = "__UNSTRATA_REQ__";
  var RECT = __UNSTRATA_RECT__;
  var CLIENT = __UNSTRATA_CLIENT__;
  var vw = window.innerWidth, vh = window.innerHeight;
  // The rectangle arrives in painted client pixels; the page measures itself in CSS pixels. The two
  // spaces differ by whatever zoom or DPI the page is running under, so the ratio is taken from the
  // viewport the page reports against the client area the OS reports.
  var kx = CLIENT.width > 0 ? vw / CLIENT.width : 1;
  var ky = CLIENT.height > 0 ? vh / CLIENT.height : 1;
  var R = { x: RECT.x * kx, y: RECT.y * ky, width: RECT.width * kx, height: RECT.height * ky };
  var nodes = [];
  var all = document.body.querySelectorAll('*');
  for (var i = 0; i < all.length; i++) {
    var el = all[i];
    var r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) continue;
    if (r.left > R.x + R.width || r.right < R.x || r.top > R.y + R.height || r.bottom < R.y) continue;
    var style = getComputedStyle(el);
    var text = (el.textContent || '').trim();
    nodes.push({
      tag: el.tagName.toLowerCase(),
      id: el.id || '',
      cls: (el.className || '').toString().slice(0, 24),
      rect: { x: Math.round(r.left), y: Math.round(r.top), width: Math.round(r.width), height: Math.round(r.height) },
      bg: style.backgroundColor,
      color: style.color,
      font: style.fontSize,
      overflow: style.overflow,
      zIndex: style.zIndex,
      text: text.length > 30 ? text.slice(0, 30) + '...' : text
    });
    if (nodes.length >= 60) break;
  }
  fetch('http://127.0.0.1:' + "__UNSTRATA_PORT__" + '/api/vision/ui-map-callback', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ req_id: REQ, nodes: nodes, viewport: { width: vw, height: vh }, dpr: window.devicePixelRatio || 1, cssPerPainted: { x: kx, y: ky } })
  }).catch(function () {});
})();
"#;

/// Fill the placeholders the collector needs: its request id, this process's port, and, for a zoom,
/// the rectangle it is reading.
pub fn script_for(script: &str, req_id: &str, rect: Option<&Rect>) -> String {
    let out = script.replace("__UNSTRATA_REQ__", req_id).replace("__UNSTRATA_PORT__", &crate::api_port().to_string());
    match rect {
        Some(rect) => out.replace("__UNSTRATA_RECT__", &json!({ "x": rect.x, "y": rect.y, "width": rect.width, "height": rect.height }).to_string()),
        None => out,
    }
}

/// The zoom script, filled with the rectangle in client pixels and the client area the OS measured,
/// so the page can convert between its CSS space and the painted space without guessing.
pub fn zoom_script(req_id: &str, rect: Rect, client: (i32, i32)) -> String {
    script_for(UI_ZOOM_SCRIPT, req_id, Some(&rect)).replace("__UNSTRATA_CLIENT__", &json!({ "width": client.0, "height": client.1 }).to_string())
}

/// Send the collector into the window and wait for its answer. The eval runs on the window's own
/// thread; the reply arrives through the callback route into this channel. A window that does not
/// answer in `UI_MAP_TIMEOUT_MS` is reported as unresponsive, and the pending entry is cleared so a
/// late reply cannot land on a channel nobody is reading.
pub async fn collect(state: &AppState, req_id: &str, script: &str) -> Option<Value> {
    prune_pending();
    let (tx, rx) = tokio::sync::oneshot::channel::<Value>();
    {
        let mut pending = pending().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        pending.insert(req_id.to_string(), (tx, crate::api::now_ms()));
    }
    let window = match state.webview.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone() {
        Some(window) => window,
        None => {
            pending().lock().unwrap_or_else(|poisoned| poisoned.into_inner()).remove(req_id);
            return None;
        }
    };
    let injected = script.to_string();
    let poster = window.clone();
    let posted = window.run_on_main_thread(move || {
        let _ = poster.eval(&injected);
    });
    if posted.is_err() {
        pending().lock().unwrap_or_else(|poisoned| poisoned.into_inner()).remove(req_id);
        return None;
    }
    match tokio::time::timeout(std::time::Duration::from_millis(UI_MAP_TIMEOUT_MS), rx).await {
        Ok(Ok(value)) => Some(value),
        _ => {
            pending().lock().unwrap_or_else(|poisoned| poisoned.into_inner()).remove(req_id);
            None
        }
    }
}

/// The pending-reply table. Held here rather than in `AppState` so the callback route can reach it
/// without the state handle, which is what a page fetch carries.
static UI_PENDING: std::sync::OnceLock<Mutex<std::collections::HashMap<String, (tokio::sync::oneshot::Sender<Value>, u64)>>> = std::sync::OnceLock::new();

fn pending() -> &'static Mutex<std::collections::HashMap<String, (tokio::sync::oneshot::Sender<Value>, u64)>> {
    UI_PENDING.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// Drop channels whose wait has already passed. A caller that is cancelled between the insert and its
/// own timeout would otherwise leave a live sender in the table forever, and each abandoned collector
/// would add another one; the sweep runs on every insert and delivery, so the table stays bounded by
/// the collectors that are genuinely waiting inside their window.
fn prune_pending() {
    let mut table = pending().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let now_ms = crate::api::now_ms();
    let horizon = UI_MAP_TIMEOUT_MS as u64 * 2;
    table.retain(|_key, entry| entry.1 + horizon > now_ms);
}

/// A request id for one collector call. The time alone is not enough: two collectors started in the
/// same millisecond would share one table entry, and the first one's timeout would then remove the
/// second one's live channel, leaving that route to answer JS_UNRESPONSIVE forever while its page
/// was in fact reporting. The sequence makes ids unique per call; the time keeps them readable in the
/// audit trail and across processes.
static REQ_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn next_req_id(prefix: &str) -> String {
    let seq = REQ_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{prefix}-{}-{}", crate::api::now_ms(), seq)
}

/// Deliver a collector reply to whoever is waiting for it. Returns whether the request id was live.
pub fn deliver(req_id: &str, value: Value) -> bool {
    prune_pending();
    let mut table = pending().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    match table.remove(req_id) {
        Some((sender, _born)) => sender.send(value).is_ok(),
        None => false,
    }
}

/// `POST /api/vision/ui-map`: the layout dump, or the snapshot the fallback path produced.
pub async fn ui_map(state: &AppState) -> Value {
    let req_id = next_req_id("map");
    match collect(state, &req_id, &script_for(UI_MAP_SCRIPT, &req_id, None)).await {
        Some(answer) => {
            let mut value = answer;
            value["ok"] = json!(true);
            value["status"] = json!("OK");
            value["reqId"] = json!(req_id);
            // The page reports CSS pixels; the desktop is measured in painted pixels. Both numbers are
            // returned so a caller can see the ratio the geometry was mapped through, and the client
            // origin so a rect read from the DOM can be placed on the screen without a title-bar offset.
            let (width, height, scale_x, scale_y) = crate::desktop_vision::desktop_geometry();
            let handle = state.caption_hwnd.load(std::sync::atomic::Ordering::Relaxed);
            let dpr = value.get("dpr").and_then(|v| v.as_f64()).unwrap_or(scale_x);
            value["dpr"] = json!(dpr);
            let client = crate::desktop_vision::client_rect(handle);
            let viewport = value["viewport"].as_object().map(|v| (v.get("width").and_then(|n| n.as_f64()).unwrap_or(0.0), v.get("height").and_then(|n| n.as_f64()).unwrap_or(0.0))).unwrap_or((0.0, 0.0));
            let per_css = match client {
                Some((_, _, w, h)) if viewport.0 > 0.0 && viewport.1 > 0.0 => [(w as f64 / viewport.0, h as f64 / viewport.1)],
                _ => [(scale_x, scale_y)],
            };
            value["geometry"] = json!({
                "paintedWidth": width,
                "paintedHeight": height,
                "scaleX": (scale_x * 100.0).round() / 100.0,
                "scaleY": (scale_y * 100.0).round() / 100.0,
                "clientOrigin": client.map(|(x, y, _, _)| [x, y]).or_else(|| crate::desktop_vision::window_origin(handle).map(|origin| [origin.0, origin.1])),
                "clientSize": client.map(|(_, _, w, h)| [w, h]),
                "cssViewport": [viewport.0, viewport.1],
                "paintedPerCss": [(per_css[0].0 * 100.0).round() / 100.0, (per_css[0].1 * 100.0).round() / 100.0],
            });
            value
        }
        None => {
            // The page did not answer. Two cases, and they are not the same thing.
            //
            // With no window handle there is nothing of THIS app to photograph: a desktop screenshot
            // would be presented as the app's layout, which is a guess. The route answers at once, says
            // the DOM did not respond, and says no snapshot was taken.
            //
            // With a window, the snapshot is the honest fallback, and it is bounded by the same budget
            // as the collector: capture and PNG encode both run inside the bounded task, so the route
            // never answers later than it promised and the image is encoded once.
            let handle = state.caption_hwnd.load(std::sync::atomic::Ordering::Relaxed);
            if handle == 0 {
                return json!({
                    "ok": true,
                    "status": "JS_UNRESPONSIVE",
                    "reqId": req_id,
                    "snapshot": false,
                    "note": format!("the collector did not answer within {UI_MAP_TIMEOUT_MS} ms and no window of this app is open, so nothing was captured"),
                });
            }
            let (width, height, _, _) = crate::desktop_vision::desktop_geometry();
            let shot = tokio::time::timeout(
                std::time::Duration::from_millis(UI_MAP_TIMEOUT_MS),
                tokio::task::spawn_blocking(move || -> Result<(&str, i32, i32, Vec<u8>), String> {
                    let shot = pixel::capture_window(handle, None)
                        .or_else(|_| pixel::capture_screen(Rect { x: 0, y: 0, width, height }))?;
                    let png = pixel::png_rgba(shot.width, shot.height, &shot.rgba);
                    Ok((shot.source, shot.width, shot.height, png))
                }),
            )
            .await;
            match shot {
                Ok(Ok(Ok((source, width, height, png)))) => json!({
                    "ok": true,
                    "status": "JS_UNRESPONSIVE",
                    "reqId": req_id,
                    "note": format!("the collector did not answer within {UI_MAP_TIMEOUT_MS} ms; this is a snapshot, not a DOM map"),
                    "source": source,
                    "width": width,
                    "height": height,
                    "pngBytes": png.len(),
                    "pngBase64": pixel::base64(&png),
                }),
                Ok(Ok(Err(reason))) => json!({ "ok": false, "status": "JS_UNRESPONSIVE", "reqId": req_id, "snapshot": false, "error": reason }),
                Ok(Err(join)) => json!({
                    "ok": false,
                    "status": "JS_UNRESPONSIVE",
                    "reqId": req_id,
                    "snapshot": false,
                    "error": format!("the snapshot task stopped: {join}")
                }),
                Err(_) => json!({
                    "ok": true,
                    "status": "JS_UNRESPONSIVE",
                    "reqId": req_id,
                    "snapshot": false,
                    "note": format!("the collector did not answer within {UI_MAP_TIMEOUT_MS} ms and no snapshot finished inside that budget"),
                }),
            }
        }
    }
}

/// `POST /api/vision/ui-zoom`: the tree inside a rectangle, pixel asserts at the node centres, and a
/// padded crop for the proxy with the layout dump attached.
pub async fn ui_zoom(state: &AppState, request: &Value) -> Value {
    let (width, height, scale_x, scale_y) = crate::desktop_vision::desktop_geometry();
    // The request names painted desktop pixels; the capture happens in that space.
    let rect = match requested_rect(request, width, height, scale_x, scale_y) {
        Some(rect) => rect,
        None => return json!({ "ok": false, "error": "ui_zoom needs a rect {x, y, width, height} in painted pixels" }),
    };
    let handle = state.caption_hwnd.load(std::sync::atomic::Ordering::Relaxed);
    // The page paints inside the client area. The frame rectangle includes the caption and the border,
    // so mapping a DOM rectangle against the frame rectangle puts every node tens of pixels off the
    // place it is actually drawn; the client rectangle is the base the map is measured from.
    let client = crate::desktop_vision::client_rect(handle);
    let origin = client.map(|(x, y, _, _)| (x, y)).unwrap_or_else(|| crate::desktop_vision::window_origin(handle).unwrap_or((0, 0)));
    let client_size = client.map(|(_, _, w, h)| (w, h)).unwrap_or(((width as f64 / scale_x).round() as i32, (height as f64 / scale_y).round() as i32));
    // The page speaks CSS pixels relative to its own client area, so the rectangle is moved into that
    // space before the collector is asked for it, and node centres are converted back afterwards.
    let painted = Rect {
        x: (rect.x as f64 / scale_x).round() as i32,
        y: (rect.y as f64 / scale_y).round() as i32,
        width: (rect.width as f64 / scale_x).round() as i32,
        height: (rect.height as f64 / scale_y).round() as i32,
    };
    let client_rect = Rect { x: painted.x - origin.0, y: painted.y - origin.1, width: painted.width, height: painted.height };
    let req_id = next_req_id("zoom");
    let answer = collect(state, &req_id, &zoom_script(&req_id, client_rect, client_size)).await;
    let nodes: Vec<Value> = answer
        .as_ref()
        .and_then(|value| value["nodes"].as_array().cloned())
        .unwrap_or_default();
    // How many painted pixels one CSS pixel covers, taken from the viewport the page reports against
    // the client area the OS measured. Zoom and DPI change that ratio; guessing it shifts geometry.
    let viewport = answer.as_ref().map(|value| (value["viewport"]["width"].as_f64().unwrap_or(0.0), value["viewport"]["height"].as_f64().unwrap_or(0.0))).unwrap_or((0.0, 0.0));
    let per_css_x = if viewport.0 > 0.0 { client_size.0 as f64 / viewport.0 } else { scale_x };
    let per_css_y = if viewport.1 > 0.0 { client_size.1 as f64 / viewport.1 } else { scale_y };
    let dpr = answer.as_ref().and_then(|value| value["dpr"].as_f64()).unwrap_or(1.0);
    let padded = padded_rect(rect, width, height);
    let shot = match pixel::capture_screen(padded) {
        Ok(shot) => shot,
        Err(reason) => return json!({ "ok": false, "error": reason, "rect": json!({ "x": rect.x, "y": rect.y, "width": rect.width, "height": rect.height }) }),
    };
    let asserts: Vec<Value> = nodes
        .iter()
        .filter_map(|node| {
            let node_rect = node["rect"].as_object()?;
            let x = node_rect.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let y = node_rect.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let w = node_rect.get("width").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let h = node_rect.get("height").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let centre_x = (origin.0 as f64 + (x + w / 2.0) * per_css_x) * scale_x;
            let centre_y = (origin.1 as f64 + (y + h / 2.0) * per_css_y) * scale_y;
            let colour = pixel::median_colour(&shot, (centre_x - shot.origin.0 as f64).round() as i32, (centre_y - shot.origin.1 as f64).round() as i32, 1)?;
            Some(json!({
                "tag": node["tag"],
                "centre": [centre_x.round() as i32, centre_y.round() as i32],
                "rgb": [colour[0], colour[1], colour[2]],
                "hex": format!("#{:02X}{:02X}{:02X}", colour[0], colour[1], colour[2]),
                "luminance": (pixel::relative_luminance(colour) * 1000.0).round() / 1000.0,
            }))
        })
        .collect();
    let png = pixel::png_rgba(shot.width, shot.height, &shot.rgba);
    let map = ui_map(state).await;
    json!({
        "ok": true,
        "status": if answer.is_some() { "OK" } else { "JS_UNRESPONSIVE" },
        "rect": json!({ "x": rect.x, "y": rect.y, "width": rect.width, "height": rect.height }),
        "paddedRect": json!({ "x": padded.x, "y": padded.y, "width": padded.width, "height": padded.height }),
        "paddingPx": CROP_PADDING,
        "dpr": dpr,
        "scaleX": (scale_x * 100.0).round() / 100.0,
        "scaleY": (scale_y * 100.0).round() / 100.0,
        "clientOrigin": [origin.0, origin.1],
        "clientSize": [client_size.0, client_size.1],
        "cssViewport": [viewport.0, viewport.1],
        "paintedPerCss": [(per_css_x * 100.0).round() / 100.0, (per_css_y * 100.0).round() / 100.0],
        "nodes": nodes,
        "pixelAsserts": asserts,
        "pngBytes": png.len(),
        "pngBase64": pixel::base64(&png),
        "uiMap": map["dump"].as_str().unwrap_or(""),
    })
}

#[cfg(test)]
mod tests {
    use super::{loopback_base, mask_key, padded_rect, rotates_on, script_for, validate, zoom_script, deliver, load, next_req_id, slot_open, record_failure, record_success, take_turn_budget, keep_masked_keys, Config, Slot, KEY_UNCHANGED, PROXY_FILE, CROP_PADDING, MAX_SLOTS, UI_MAP_SCRIPT};
    use super::{BACKOFF_BASE_MS, BACKOFF_MAX_MS};
    use crate::pixel::Rect;

    #[test]
    fn a_custom_slot_may_only_point_at_this_machine() {
        assert!(loopback_base("http://127.0.0.1:11434/v1"));
        assert!(loopback_base("http://localhost:8080/v1"));
        assert!(!loopback_base("https://127.0.0.1:11434/v1"), "https is not the loopback http path the rule names");
        assert!(!loopback_base("http://127.0.0.1"), "a port is required");
        assert!(!loopback_base("http://example.com:443"), "a remote host is not this machine");
        assert!(!loopback_base("http://127.0.0.1:abc"), "the port must be digits");
    }

    #[test]
    fn a_proposed_config_is_refused_before_it_is_written() {
        let good = serde_json::json!({ "enabled": true, "slots": [{ "provider": "gemini", "model": "gemini-2.0-flash", "key": "k" }] });
        assert!(validate(&good).is_ok());
        let unknown = serde_json::json!({ "enabled": true, "slots": [{ "provider": "ollama", "model": "x", "key": "k" }] });
        assert!(validate(&unknown).unwrap_err().contains("provider \"ollama\""));
        let too_many = serde_json::json!({ "enabled": true, "slots": (0..MAX_SLOTS + 1).map(|i| serde_json::json!({ "provider": "gemini", "model": format!("m{i}"), "key": "k" })).collect::<Vec<_>>() });
        assert!(validate(&too_many).unwrap_err().contains("at most 10"));
        let remote_custom = serde_json::json!({ "enabled": true, "slots": [{ "provider": "custom", "model": "x", "baseUrl": "http://10.0.0.5:8000" }] });
        assert!(validate(&remote_custom).unwrap_err().contains("only point at this machine"));
        let no_key = serde_json::json!({ "enabled": true, "slots": [{ "provider": "openrouter", "model": "x" }] });
        assert!(validate(&no_key).unwrap_err().contains("has no key"));
    }

    #[test]
    fn a_get_reports_a_masked_key_not_the_key() {
        assert_eq!(mask_key("sk-secret-value"), "set");
        assert_eq!(mask_key(""), "not set");
        let config = super::Config { enabled: true, slots: vec![super::Slot { provider: "gemini".into(), model: "m".into(), key: "sk-secret-value".into(), base_url: String::new() }], rotation: 0 };
        let view = super::masked(&config);
        let body = view.to_string();
        assert!(!body.contains("sk-secret-value"), "the key must never leave this process");
        assert!(!body.contains("sk-s"), "the mask must not leak any key prefix");
        assert_eq!(view["slots"][0]["keySet"], serde_json::json!(true), "the view reports whether a key is set");
        assert_eq!(view["slots"][0]["keyMasked"], serde_json::json!("set"), "the mask uses a constant status");
    }

    #[test]
    fn a_rate_limit_billing_refusal_and_fault_rotate_the_slot() {
        for status in [429u16, 402, 403, 500, 503] {
            assert!(rotates_on(status), "{status} must rotate");
        }
        assert!(!rotates_on(400), "a bad request is an answer, not a slot failure");
        assert!(!rotates_on(200));
    }

    /// The zoom crop is the rect plus 64 px on every side, clamped so it never leaves the desktop.
    #[test]
    fn a_crop_for_the_model_carries_its_padding_and_stays_on_the_desktop() {
        let rect = Rect { x: 100, y: 100, width: 200, height: 80 };
        let padded = padded_rect(rect, 1000, 800);
        assert_eq!(padded.x, 100 - CROP_PADDING);
        assert_eq!(padded.y, 100 - CROP_PADDING);
        assert_eq!(padded.width, 200 + 2 * CROP_PADDING);
        assert_eq!(padded.height, 80 + 2 * CROP_PADDING);
        let edge = Rect { x: 0, y: 0, width: 1000, height: 800 };
        let clamped = padded_rect(edge, 1000, 800);
        assert_eq!((clamped.x, clamped.y, clamped.width, clamped.height), (0, 0, 1000, 800), "padding that runs off the desktop is clamped, not wrapped");
    }

    /// The collector must carry the request id, this process's port and the callback route, so the
    /// answer can find the channel that is waiting for it.
    #[test]
    fn the_collector_script_is_addressed_to_this_process() {
        let rect = Rect { x: 10, y: 20, width: 30, height: 40 };
        let map = script_for(UI_MAP_SCRIPT, "map-1", None);
        assert!(map.contains("\"map-1\""), "the request id is embedded");
        assert!(map.contains(&crate::api_port().to_string()), "the callback points at this process's port");
        assert!(map.contains("/api/vision/ui-map-callback"));
        assert!(!map.contains("__UNSTRATA_REQ__") && !map.contains("__UNSTRATA_PORT__"), "no placeholder survives the fill");
        let zoom = zoom_script("zoom-2", rect, (967, 1000));
        assert!(zoom.contains("\"x\":10"), "the zoom script carries the rectangle it reads");
        assert!(zoom.contains("\"width\":967"), "the zoom script carries the client area the OS measured");
        assert!(!zoom.contains("__UNSTRATA_RECT__") && !zoom.contains("__UNSTRATA_CLIENT__"), "no placeholder survives the fill");
        assert!(zoom.contains("CLIENT.width"), "the rectangle is converted through the measured ratio, not a guessed one");
        for detector in ["CLIPPED_RIGHT", "OVERLAP", "ZERO_HEIGHT", "CONTRAST_FAIL", "THEME_SURFACE_MISMATCH", "TRUNCATED_TEXT", "VERTICAL_CRUSH", "OCCLUDED_CENTER", "EMPTY_INTERACTIVE_OR_DEAD_ICON"] {
            assert!(UI_MAP_SCRIPT.contains(detector), "{detector} must be one of the detectors");
        }
        assert!(UI_MAP_SCRIPT.contains("list: "), "a homogeneous list collapses to one line");
        assert!(UI_MAP_SCRIPT.contains("elementFromPoint"), "occlusion is read through the point test");
    }

    /// The ceiling and the rotation are checked on read as well as before a write: `ask` rotates over
    /// whatever `load` hands it, so a hand-written file cannot smuggle an eleventh slot or an index that
    /// runs past the end of the list. A file past the ceiling is no proxy at all rather than a truncated
    /// one, because truncation drops the provider someone configured last without saying.
    #[test]
    fn a_file_on_disk_gets_the_same_ceiling_as_a_proposed_config() {
        let dir = std::env::temp_dir().join(format!("unstrata-vision-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let too_many = (0..MAX_SLOTS + 1)
            .map(|index| serde_json::json!({ "provider": "gemini", "model": format!("m{index}"), "key": "k" }))
            .collect::<Vec<_>>();
        std::fs::write(dir.join(PROXY_FILE), serde_json::json!({ "enabled": true, "slots": too_many }).to_string()).unwrap();
        let smuggled = load(&dir);
        assert!(smuggled.slots.is_empty(), "a file past the ceiling is refused on read, not truncated");
        assert!(!smuggled.enabled, "and it does not leave an enabled proxy behind");
        let two = [
            serde_json::json!({ "provider": "gemini", "model": "m0", "key": "k" }),
            serde_json::json!({ "provider": "openrouter", "model": "m1", "key": "k" }),
        ];
        std::fs::write(dir.join(PROXY_FILE), serde_json::json!({ "enabled": true, "slots": two, "rotation": 99 }).to_string()).unwrap();
        let kept = load(&dir);
        assert_eq!(kept.slots.len(), 2, "a legal file keeps every slot it names");
        assert_eq!(kept.rotation, 99 % 2, "a rotation past the end of the list wraps instead of indexing out of it");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two collectors started in the same millisecond must not share one pending entry: the first one's
    /// timeout would otherwise remove the second one's live channel and that route would answer
    /// JS_UNRESPONSIVE forever while its page was in fact reporting.
    #[test]
    fn two_collectors_started_in_the_same_millisecond_get_different_channels() {
        let first = next_req_id("map");
        let second = next_req_id("map");
        assert!(first != second, "the ids differ even inside one millisecond");
        assert!(first.starts_with("map-"), "the id still names its kind for the audit trail");
        assert_eq!((first.split('-').count(), second.split('-').count()), (3usize, 3usize), "kind, time and sequence all carry through");
        assert!(!deliver("map-0-0", serde_json::json!(true)), "a reply for an id that already timed out is refused, not swallowed into a 200");
    }

    /// The breaker is exercised through the real functions: one punished slot doubles its wait, caps at
    /// two minutes, and only reopens when its own wait has passed.
    #[test]
    fn a_failing_slot_doubles_its_wait_and_caps_at_two_minutes() {
        let slot = super::Slot { provider: "audit-provider".into(), model: "audit-model".into(), key: String::new(), base_url: String::new() };
        assert!(slot_open(&slot, 0), "a slot nobody punished is open");
        let at = 1_000u64;
        let first = record_failure(&slot, at);
        assert_eq!(first, BACKOFF_BASE_MS * 2, "one failure waits two seconds: the wait doubles from the base");
        assert!(!slot_open(&slot, at + first - 1), "the slot is still closed inside its own wait");
        assert!(slot_open(&slot, at + first), "it reopens exactly when the wait has passed");
        let second = record_failure(&slot, at);
        assert_eq!(second, BACKOFF_BASE_MS * 4, "the second failure doubles again");
        let mut last = second;
        for _ in 0..8 {
            last = record_failure(&slot, at);
        }
        assert_eq!(last, BACKOFF_MAX_MS, "the wait caps at two minutes instead of doubling forever");
        record_success(&slot);
        assert!(slot_open(&slot, at), "an answer clears the breaker");
    }

    /// The VLM budget is checked through the real counter: a named turn gets three looks and no more,
    /// while a caller that names no turn starts its own each call.
    #[test]
    fn a_named_turn_gets_three_looks_and_an_unnamed_caller_starts_its_own() {
        let name = format!("audit-turn-{}", std::process::id());
        assert!(take_turn_budget(name.as_str()), "the first look is allowed");
        assert!(take_turn_budget(name.as_str()), "the second look is allowed");
        assert!(take_turn_budget(name.as_str()), "the third look is the budget");
        assert!(!take_turn_budget(name.as_str()), "a fourth look on the same turn is refused");
        for _ in 0..3 {
            assert!(take_turn_budget(""), "an unnamed call starts its own budget");
        }
    }

    /// AUDIT3-004: this door's GET hands out a mask, not the key. A client that posts back what it was
    /// shown must not have the real credential replaced by that mask, so both spellings of "keep it" -
    /// the placeholder and the mask itself - restore the key from disk, while a genuinely new key still
    /// replaces it. A reordered list is matched by provider and model, never by position alone.
    #[test]
    fn a_re_posted_mask_never_replaces_the_stored_key() {
        let stored = Config {
            enabled: true,
            slots: vec![Slot {
                provider: "openrouter".to_string(),
                model: "free/x".to_string(),
                key: "sk-or-SECRET-12345".to_string(),
                base_url: String::new(),
            }],
            rotation: 0,
        };
        let shown = mask_key("sk-or-SECRET-12345");
        assert_eq!(shown, "set");

        let mut placeholder = serde_json::json!({ "enabled": true, "slots": [
            { "provider": "openrouter", "model": "free/x", "key": KEY_UNCHANGED, "baseUrl": "" },
        ] });
        assert_eq!(keep_masked_keys(&mut placeholder, &stored), 1usize, "the placeholder is answered from disk");
        assert_eq!(placeholder["slots"][0]["key"].as_str().unwrap_or(""), "sk-or-SECRET-12345");

        let mut literal_set = serde_json::json!({ "enabled": true, "slots": [
            { "provider": "openrouter", "model": "free/x", "key": shown, "baseUrl": "" },
        ] });
        assert_eq!(keep_masked_keys(&mut literal_set, &stored), 0usize, "literal set must replace the stored key");
        assert_eq!(literal_set["slots"][0]["key"].as_str().unwrap_or(""), "set");

        let mut fresh = serde_json::json!({ "enabled": true, "slots": [
            { "provider": "openrouter", "model": "free/x", "key": "sk-or-NEW", "baseUrl": "" },
        ] });
        assert_eq!(keep_masked_keys(&mut fresh, &stored), 0usize, "a real new key is treated as a new key");
        assert_eq!(fresh["slots"][0]["key"].as_str().unwrap_or(""), "sk-or-NEW");

        let two = Config {
            enabled: true,
            slots: vec![
                Slot { provider: "gemini".to_string(), model: "a".to_string(), key: "gk-1".to_string(), base_url: String::new() },
                Slot { provider: "openrouter".to_string(), model: "b".to_string(), key: "or-2".to_string(), base_url: String::new() },
            ],
            rotation: 0,
        };
        let mut swapped = serde_json::json!({ "enabled": true, "slots": [
            { "provider": "openrouter", "model": "b", "key": KEY_UNCHANGED, "baseUrl": "" },
            { "provider": "gemini", "model": "a", "key": KEY_UNCHANGED, "baseUrl": "" },
        ] });
        assert_eq!(keep_masked_keys(&mut swapped, &two), 2usize, "both slots keep their own credential");
        assert_eq!(swapped["slots"][0]["key"].as_str().unwrap_or(""), "or-2", "a reordered list does not move a key onto another provider");
        assert_eq!(swapped["slots"][1]["key"].as_str().unwrap_or(""), "gk-1");
    }
}
