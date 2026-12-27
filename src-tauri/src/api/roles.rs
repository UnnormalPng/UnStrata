//! The managed role pipeline. Three roles run over the one loaded worker, each with its own isolated
//! context and its own reasoning budget: a planner that lays out the work, a coder that writes it, and a
//! critic that reads the result and says what is wrong. None of them sees the chat transcript - a role is
//! given the task it is asked about and nothing else, so a critic cannot be talked into continuing the
//! conversation, and a planner cannot quote words the person never asked it about.
//!
//! The worker answers in words, so a role that must hand over a structure gets a shape it has to fill:
//! the reply is parsed, checked against the shape, and asked for again once with the shape named. A role
//! that cannot be satisfied is refused with the role named, never answered with a fabricated object.

use super::prompt::our_engine_up;
use super::{engine_base, json, shared_clients, AppState, BoxBody, Bytes, Response, StatusCode};
use crate::engine;
use serde_json::Value;
use std::sync::Arc;

/// The three roles, in the order the pipeline runs them.
pub const ROLES: [&str; 3] = ["planner", "coder", "critic"];

/// A role's own budget. The numbers are the ones this window paints: temperature and top-k inside the
/// bands the run shutter allows, `max_new` inside the output ceiling the worker takes.
pub struct Profile {
    pub system: &'static str,
    pub temperature: f64,
    pub top_k: u64,
    pub top_p: f64,
    pub max_new: u64,
    pub thinking: &'static str,
}

pub fn profile_of(role: &str) -> Option<Profile> {
    match role {
        // A plan is a list of steps, not a story: low temperature, a wide top-k so the wording stays
        // stable, and a short budget because a plan that fills the screen is not a plan.
        "planner" => Some(Profile {
            system: "You lay out work. Answer as a short ordered list of steps, each one a single action \
                    that can be checked. Do not write code, do not restate the request.",
            temperature: 0.2,
            top_k: 32,
            top_p: 0.9,
            max_new: 900,
            thinking: "high",
        }),
        // A coder needs room for a whole file and a little latitude in naming things.
        "coder" => Some(Profile {
            system: "You write code. Answer with the code only, in one block, no commentary around it. \
                    Prefer the smallest implementation that does the task.",
            temperature: 0.5,
            top_k: 20,
            top_p: 0.95,
            max_new: 4096,
            thinking: "max",
        }),
        // A critic is read-only: it judges what it is shown and names the defect, with no latitude.
        "critic" => Some(Profile {
            system: "You review what you are shown. Name the defect and the fix, in plain words, and say \
                    nothing else. If what you are shown is correct, say it is correct.",
            temperature: 0.1,
            top_k: 16,
            top_p: 0.8,
            max_new: 700,
            thinking: "low",
        }),
        _ => None,
    }
}

/// The table the UI paints: the budgets, not the prompts, so a person can see what each role spends.
pub fn profiles() -> Value {
    Value::Array(
        ROLES
            .iter()
            .filter_map(|name| profile_of(name).map(|p| (*name, p)))
            .map(|(name, p)| {
                serde_json::json!({
                    "role": name,
                    "temperature": p.temperature,
                    "topK": p.top_k,
                    "topP": p.top_p,
                    "maxNew": p.max_new,
                    "thinking": p.thinking,
                })
            })
            .collect(),
    )
}

/// The message list a role runs on: its own system line and the task, nothing else. The transcript is
/// never carried, so an isolated context really is isolated.
pub fn role_messages(role: &str, task: &str) -> Vec<Value> {
    let profile = match profile_of(role) {
        Some(p) => p,
        None => return Vec::new(),
    };
    vec![
        serde_json::json!({ "role": "system", "content": profile.system }),
        serde_json::json!({ "role": "user", "content": task }),
    ]
}

/// The shape a role must answer in: required names and the kind each one has to be.
pub fn shape_ok(value: &Value, schema: &Value) -> bool {
    let Some(map) = value.as_object() else { return false };
    let Some(schema) = schema.as_object() else { return false };
    let required = schema.get("required").and_then(Value::as_array);
    if let Some(names) = required {
        if !names.iter().all(|n| map.contains_key(n.as_str().unwrap_or(""))) {
            return false;
        }
    }
    let kinds = schema.get("kinds").and_then(Value::as_object);
    let Some(kinds) = kinds else { return true };
    map.iter().all(|(name, held)| match kinds.get(name).and_then(Value::as_str) {
        Some("string") => held.is_string(),
        Some("number") => held.is_number(),
        Some("boolean") => held.is_boolean(),
        Some("array") => held.is_array(),
        Some("object") => held.is_object(),
        _ => true,
    })
}

/// The first JSON object in an answer. A worker wraps a structure in prose more often than it hands it
/// over bare, so the object is found rather than assumed.
pub fn extract_json(text: &str) -> Option<Value> {
    let start = text.find('{')?;
    // The scan restarts at the byte the brace was found at. Skipping characters by that same number would
    // land inside the object when the prose before it is written in another script, where bytes and
    // characters part ways - and an answer scanned from the wrong place can close a brace it never opened.
    let rest = &text[start..];
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, ch) in rest.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return serde_json::from_str(&rest[..=offset]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

/// The second ask, when the first answer did not fill the shape. It names the shape instead of repeating
/// the task, so the worker has one thing to fix.
pub fn repair_note(schema: &Value) -> String {
    format!(
        "That answer did not fill the shape. Answer again with only a JSON object matching this shape: {}",
        serde_json::to_string(schema).unwrap_or_else(|_| "{}".to_string())
    )
}

/// One role answer over the loaded worker. The sampling comes from the role, never from the run shutter:
/// a critic must not inherit the temperature a person set for the chat. A shape that was not filled after
/// the second ask is an error naming the role and the attempts, never an invented object.
pub struct Answer {
    pub text: String,
    pub json: Option<Value>,
    pub attempts: usize,
}

pub async fn complete(role: &str, task: &str, schema: Option<&Value>) -> Result<Answer, String> {
    let Some(profile) = profile_of(role) else {
        return Err(format!("this app runs three roles: {ROLES:?}; \"{role}\" is not one of them"));
    };
    if task.trim().is_empty() {
        return Err(format!("the role \"{role}\" was asked with no task"));
    }

    let mut messages = role_messages(role, task);
    let buffered = &shared_clients().1;
    let mut attempts = 0usize;
    let mut last_text = String::new();
    let mut answer: Option<Value> = None;

    while attempts < 2 {
        attempts += 1;
        let mut request = serde_json::json!({
            "model": "unstrata-role",
            "messages": messages,
            "temperature": profile.temperature,
            "top_k": profile.top_k,
            "top_p": profile.top_p,
            "max_tokens": profile.max_new,
            "thinking": profile.thinking,
            "stream": false,
        });
        // Stage 2A: a role ask can be pointed at an external OpenAI-compatible endpoint, and a
        // foreign server does not speak `top_k` or `thinking`. The allow-list sanitizes there;
        // the local worker keeps the full surface. Stage 3B: the profile card's switch gates the
        // pass, and a stored model override rewrites the name the provider sees.
        if crate::api::external_mode() {
            crate::api::strict_openai::sanitize_external(&mut request);
            crate::api::external_model_patch(&mut request);
        }
        let sent = engine::with_engine_auth(
            buffered
                .post(format!("{}/chat/completions", engine_base()))
                .header("content-type", "application/json"),
        )
        .body(Bytes::from(request.to_string()))
        .send()
        .await;
        let text = match sent {
            Ok(resp) if resp.status().is_success() => {
                // A body this side cannot read is a failure of its own, not an answer that said nothing:
                // papering it over with an empty string spends the second ask on a worker that may have
                // answered perfectly well.
                match crate::net_guards::bounded_io::read_response_capped(resp, 64 * 1024 * 1024).await {
                    Ok(body) => {
                        let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                        parsed
                            .get("choices")
                            .and_then(|c| c.get(0))
                            .and_then(|c| c.get("message"))
                            .and_then(|m| m.get("content"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string()
                    }
                    Err(crate::net_guards::bounded_io::ReadCapError::TooLarge(limit)) => {
                        return Err(format!("the answer of the role \"{role}\" exceeded the {limit}-byte limit"));
                    }
                    Err(crate::net_guards::bounded_io::ReadCapError::Transport(why)) => {
                        return Err(format!("the answer of the role \"{role}\" could not be read: {why}"));
                    }
                }
            }
            Ok(resp) => {
                return Err(format!("the worker refused the role \"{role}\": status {}", resp.status()));
            }
            Err(why) => {
                return Err(format!("the role \"{role}\" could not reach the loaded worker: {why}"));
            }
        };
        last_text = text;
        match schema {
            Some(shape) => {
                let Some(found) = extract_json(&last_text) else {
                    messages.push(serde_json::json!({ "role": "assistant", "content": last_text.clone() }));
                    messages.push(serde_json::json!({ "role": "user", "content": repair_note(shape) }));
                    continue;
                };
                if !shape_ok(&found, shape) {
                    messages.push(serde_json::json!({ "role": "assistant", "content": last_text.clone() }));
                    messages.push(serde_json::json!({ "role": "user", "content": repair_note(shape) }));
                    continue;
                }
                answer = Some(found);
                break;
            }
            None => break,
        }
    }

    if schema.is_some() && answer.is_none() {
        return Err(format!("the role \"{role}\" did not fill the shape after {attempts} asks"));
    }
    Ok(Answer { text: last_text, json: answer, attempts })
}

/// `POST /api/roles/ask`. The worker must be up for this app's own backend; an external endpoint is
/// already the caller's address. A stopped worker is refused with the worker named, never answered.
pub async fn ask(state: &Arc<AppState>, body: Bytes) -> Response<BoxBody> {
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let role = parsed.get("role").and_then(Value::as_str).unwrap_or("");
    let task = parsed.get("task").and_then(Value::as_str).unwrap_or("");
    let schema = parsed.get("schema").filter(|v| v.is_object());

    // The ask is checked before the worker is asked about: a role outside the three or an empty task is a
    // caller's mistake, and naming it is more useful than reporting that the worker is down.
    if profile_of(role).is_none() {
        return json(
            serde_json::json!({ "error": format!("this app runs three roles: {ROLES:?}; \"{role}\" is not one of them") }),
            StatusCode::BAD_REQUEST,
        );
    }
    if task.trim().is_empty() {
        return json(
            serde_json::json!({ "error": format!("the role \"{role}\" was asked with no task") }),
            StatusCode::BAD_REQUEST,
        );
    }

    if engine::backend_of(&state.exe_dir, &state.data_dir).0 != "external" && !our_engine_up(state) {
        return json(
            serde_json::json!({ "error": format!("the role \"{role}\" needs the loaded worker, and it is not up") }),
            StatusCode::BAD_REQUEST,
        );
    }

    match complete(role, task, schema).await {
        Ok(answer) => json(
            serde_json::json!({
                "role": role,
                "text": answer.text,
                "json": answer.json,
                "attempts": answer.attempts,
                "budget": profile_of(role).map(|p| serde_json::json!({ "temperature": p.temperature, "topK": p.top_k, "maxNew": p.max_new, "thinking": p.thinking })).unwrap_or(Value::Null),
            }),
            StatusCode::OK,
        ),
        Err(why) => json(serde_json::json!({ "error": why }), StatusCode::BAD_REQUEST),
    }
}
