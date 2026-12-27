//! Stage 2A: StrictOpenAi payload sanitization for EXTERNAL OpenAI-compatible endpoints.
//!
//! This app builds chat bodies for its own managed llama.cpp worker, which understands the full
//! llama.cpp extension surface (`min_p`, `repeat_penalty`, `cache_prompt`, `chat_template_kwargs`,
//! slot controls, sampler chains, root grammars, ...). A foreign OpenAI-compatible server - Ollama,
//! LM Studio, api.openai.com, or somebody else's llama-serve - does not: strict providers reject
//! unknown keys with a 400, and lenient ones silently ignore them, which is worse because the
//! person believes a knob took effect.
//!
//! The rule is one allow-list. A body bound for an external endpoint keeps ONLY the standard
//! OpenAI chat-completion fields below, plus two conditional pairs:
//!   - `tool_choice` and `parallel_tool_calls` ride only when `tools` is present and non-empty;
//!   - `reasoning_effort` rides only when it is explicitly set and not null.
//! Everything else - every llama.cpp-only extension and every host-only envelope key - is taken
//! off for an external endpoint. Embedded managed llama-server requests keep the local parameter
//! surface except for the two request-level reasoning overrides owned by the launch CLI.

use crate::api::Bytes;
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};

/// Stage 3B: the StrictOpenAi switch on the external profile card. It defaults to on - a foreign
/// endpoint gets the allow-listed body unless the person turns the switch off for a provider that
/// wants the full llama.cpp surface anyway. The local managed engine never passes through here,
/// so the switch cannot touch it either way.
static STRICT_ENABLED: AtomicBool = AtomicBool::new(true);

pub(crate) fn set_enabled(on: bool) {
    STRICT_ENABLED.store(on, Ordering::Relaxed);
}

pub(crate) fn enabled() -> bool {
    STRICT_ENABLED.load(Ordering::Relaxed)
}

/// The standard OpenAI chat-completion fields an external endpoint is allowed to receive.
pub(crate) const OPENAI_FIELDS: &[&str] = &[
    "model",
    "messages",
    "stream",
    "stream_options",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "seed",
    "stop",
    "tools",
    "response_format",
];

/// The llama.cpp-only keys this list documents as stripped. They are removed by the allow-list
/// above even without being named here; the list exists so the unit tests can prove every one of
/// them is gone and so a future reader sees exactly which extensions are this app's own. Test-only
/// on purpose: production code strips by allow-list and never needs the deny-list.
#[cfg(test)]
pub(crate) const LLAMA_ONLY_KEYS: &[&str] = &[
    "min_p",
    "top_k",
    "repeat_penalty",
    "repeat_last_n",
    "cache_prompt",
    "reasoning_budget",
    "reasoning_format",
    "chat_template_kwargs",
    "slot_id",
    "n_predict",
    "mirostat",
    "mirostat_tau",
    "mirostat_eta",
    "tfs_z",
    "typical_p",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
    "xtc_probability",
    "xtc_threshold",
    "samplers",
    "grammar",
    "json_schema",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum AdapterProfile {
    Generic,
    OpenAiReasoning,
    Anthropic,
}

fn adapter_profile(model: &str, endpoint: &str) -> AdapterProfile {
    let model = model.trim().to_ascii_lowercase();
    let endpoint = endpoint.to_ascii_lowercase();
    if endpoint.contains("anthropic") || model.starts_with("claude") {
        AdapterProfile::Anthropic
    } else if ["o1", "o3", "o4", "gpt-5"].iter().any(|prefix| model.starts_with(prefix)) {
        AdapterProfile::OpenAiReasoning
    } else {
        AdapterProfile::Generic
    }
}

fn apply_adapter_profile(obj: &mut serde_json::Map<String, Value>, profile: AdapterProfile) {
    // Refusal suppression is this pack's vocabulary, never a foreign provider's capability.
    obj.remove("logit_bias");
    match profile {
        AdapterProfile::Generic => {}
        AdapterProfile::OpenAiReasoning => {
            for key in ["temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty"] {
                obj.remove(key);
            }
            if let Some(max_tokens) = obj.remove("max_tokens") {
                if !max_tokens.is_null() && !obj.contains_key("max_completion_tokens") {
                    obj.insert(String::from("max_completion_tokens"), max_tokens);
                }
            }
        }
        AdapterProfile::Anthropic => {
            for key in ["top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty"] {
                obj.remove(key);
            }
            let thinking = obj.get("reasoning_effort").and_then(Value::as_str)
                .is_some_and(|effort| effort != "none" && !effort.is_empty())
                || obj.contains_key("reasoning_format")
                || obj.contains_key("chat_template_kwargs");
            if thinking {
                obj.remove("temperature");
                obj.remove("top_p");
            } else if obj.contains_key("temperature") && obj.contains_key("top_p") {
                // Anthropic accepts these as alternatives, not as a simultaneous pair.
                obj.remove("top_p");
            }
        }
    }
}

/// Sanitize one parsed chat payload in place: keep the standard OpenAI fields, keep the
/// conditional keys only under their conditions, drop everything else. A payload that is not a
/// JSON object is left exactly as it is - an unparseable or exotic body is not this pass's to
/// guess at, and the request either works or fails at the provider with its own error.
pub(crate) fn sanitize(payload: &mut Value) {
    let Some(obj) = payload.as_object_mut() else {
        return;
    };
    let profile = adapter_profile(
        obj.get("model").and_then(Value::as_str).unwrap_or(""),
        &crate::api::engine_base(),
    );
    apply_adapter_profile(obj, profile);
    // The tool keys ride only when a non-empty tool list is actually present: a `tool_choice`
    // without `tools` is a contradiction, and strict providers reject it.
    let tools_live = obj
        .get("tools")
        .and_then(|tools| tools.as_array())
        .map(|list| !list.is_empty())
        .unwrap_or(false);
    obj.retain(|key, value| match key.as_str() {
        "tool_choice" | "parallel_tool_calls" => tools_live,
        "reasoning_effort" => !value.is_null(),
        _ => OPENAI_FIELDS.contains(&key.as_str()),
    });
}

/// The embedded launch owns reasoning extraction through its CLI (`--reasoning-format deepseek`).
/// Remove request-level reasoning_format, preserve safe template kwargs, and let an explicit root
/// reasoning_effort win over enable_thinking so the UI ladder cannot be overridden accidentally.
fn strip_embedded_reasoning_overrides(payload: &mut Value) -> bool {
    let Some(obj) = payload.as_object_mut() else {
        return false;
    };
    let mut changed = false;
    if obj.remove("reasoning_format").is_some() {
        changed = true;
    }
    let host_reasoning = obj.contains_key("reasoning_effort");
    let mut remove_kwargs = false;
    if let Some(kwargs) = obj.get_mut("chat_template_kwargs").and_then(Value::as_object_mut) {
        for key in ["reasoning_format", "reasoning_effort"] {
            if kwargs.remove(key).is_some() {
                changed = true;
                remove_kwargs = true;
            }
        }
        if host_reasoning && kwargs.remove("enable_thinking").is_some() {
            changed = true;
            remove_kwargs = true;
        }
        if remove_kwargs && kwargs.is_empty() {
            obj.remove("chat_template_kwargs");
            changed = true;
        }
    } else if obj.contains_key("chat_template_kwargs") {
        // A non-object kwargs value is not a legitimate template control; fail closed.
        obj.remove("chat_template_kwargs");
        changed = true;
    }
    changed
}

/// Sanitize a wire body on its way to an external endpoint. While the backend is embedded - this
/// app's own managed llama-server - request-level reasoning_format is removed and conflicting
/// reasoning kwargs are reconciled; safe template controls and the rest of the local parameter
/// surface remain intact.
pub(crate) fn sanitize_body(body: Bytes) -> Bytes {
    if !crate::api::external_mode() {
        let Ok(mut value) = serde_json::from_slice::<Value>(&body) else {
            return body;
        };
        if !strip_embedded_reasoning_overrides(&mut value) {
            return body;
        }
        return Bytes::from(value.to_string());
    }
    let Ok(mut value) = serde_json::from_slice::<Value>(&body) else {
        return body;
    };
    // Stage 3B: the external profile's model id, when one is stored, is the name the provider
    // sees. `model` is a standard OpenAI field, so the rewrite rides under the allow-list.
    if let Some(model) = crate::engine::external_model_override() {
        value["model"] = Value::String(model);
    }
    if enabled() {
        sanitize(&mut value);
    }
    Bytes::from(value.to_string())
}

/// The switch-aware entry for the doors that sanitize a parsed request in place (roles, research).
/// `sanitize` itself stays unconditional so the allow-list tests above stay deterministic.
pub(crate) fn sanitize_external(payload: &mut Value) {
    if !enabled() {
        return;
    }
    sanitize(payload);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A payload carrying every llama.cpp-only key at once, plus the host envelope keys this app
    /// adds on its own way, plus the full standard OpenAI field set.
    fn kitchen_sink() -> Value {
        json!({
            "model": "some-model",
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": true,
            "stream_options": { "include_usage": true },
            "temperature": 0.4,
            "top_p": 0.9,
            "max_tokens": 512,
            "max_completion_tokens": 1024,
            "presence_penalty": 0.1,
            "frequency_penalty": 0.2,
            "logit_bias": { "1234": -100.0 },
            "seed": 7,
            "stop": ["END"],
            "tools": [{ "type": "function", "function": { "name": "read_file" } }],
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "response_format": { "type": "json_object" },
            "reasoning_effort": "low",
            "min_p": 0.05,
            "top_k": 40,
            "repeat_penalty": 1.1,
            "repeat_last_n": 64,
            "cache_prompt": true,
            "reasoning_budget": 2048,
            "reasoning_format": "deepseek",
            "chat_template_kwargs": { "enable_thinking": true },
            "slot_id": 3,
            "n_predict": 4096,
            "mirostat": 2,
            "mirostat_tau": 5.0,
            "mirostat_eta": 0.1,
            "tfs_z": 1.0,
            "typical_p": 0.9,
            "dry_multiplier": 0.8,
            "dry_base": 1.75,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": 0,
            "xtc_probability": 0.1,
            "xtc_threshold": 0.2,
            "samplers": ["top_k", "top_p"],
            "grammar": "root ::= \"x\"",
            "json_schema": { "type": "object" },
            "strict_english": true,
            "bypass_mode": "off",
            "memoriesEnabled": false,
            "structuredOutputs": false,
            "reasoning": true,
            "thinkingBudget": 2048,
            "ephemeral": "a status line"
        })
    }

    #[test]
    fn every_llama_only_key_is_stripped() {
        let mut payload = kitchen_sink();
        sanitize(&mut payload);
        let obj = payload.as_object().expect("still an object");
        for key in LLAMA_ONLY_KEYS {
            assert!(obj.get(*key).is_none(), "the llama.cpp-only key {key} must not reach an external endpoint");
        }
    }

    #[test]
    fn every_host_envelope_key_is_stripped() {
        let mut payload = kitchen_sink();
        sanitize(&mut payload);
        let obj = payload.as_object().expect("still an object");
        for key in ["strict_english", "bypass_mode", "memoriesEnabled", "structuredOutputs", "reasoning", "thinkingBudget", "ephemeral"] {
            assert!(obj.get(key).is_none(), "the host-only key {key} must not reach an external endpoint");
        }
    }

    #[test]
    fn standard_openai_fields_survive_untouched() {
        let mut payload = kitchen_sink();
        sanitize(&mut payload);
        assert_eq!(payload["model"], "some-model");
        assert_eq!(payload["messages"], json!([{ "role": "user", "content": "hi" }]));
        assert_eq!(payload["stream"], true);
        assert_eq!(payload["stream_options"], json!({ "include_usage": true }));
        assert_eq!(payload["temperature"], 0.4);
        assert_eq!(payload["top_p"], 0.9);
        assert_eq!(payload["max_tokens"], 512);
        assert_eq!(payload["max_completion_tokens"], 1024);
        assert_eq!(payload["presence_penalty"], 0.1);
        assert_eq!(payload["frequency_penalty"], 0.2);
        assert!(payload.get("logit_bias").is_none(), "local refusal bias never reaches an external endpoint");
        assert_eq!(payload["seed"], 7);
        assert_eq!(payload["stop"], json!(["END"]));
        assert_eq!(payload["response_format"], json!({ "type": "json_object" }));
        let obj = payload.as_object().expect("still an object");
        assert_eq!(obj.len(), 17, "standard fields plus conditional tool keys and reasoning_effort, without local logit_bias");
    }

    #[test]
    fn tool_keys_ride_only_with_a_non_empty_tools_list() {
        let mut with_tools = kitchen_sink();
        sanitize(&mut with_tools);
        assert_eq!(with_tools["tool_choice"], "auto", "a live tool list keeps tool_choice");
        assert_eq!(with_tools["parallel_tool_calls"], false, "a live tool list keeps parallel_tool_calls");

        let mut empty_tools = kitchen_sink();
        empty_tools["tools"] = json!([]);
        sanitize(&mut empty_tools);
        assert!(empty_tools.get("tool_choice").is_none(), "an empty tool list drops tool_choice");
        assert!(empty_tools.get("parallel_tool_calls").is_none(), "an empty tool list drops parallel_tool_calls");
        assert!(empty_tools.get("tools").is_some(), "the empty tools array itself is still a standard field");

        let mut no_tools = kitchen_sink();
        no_tools.as_object_mut().expect("object").remove("tools");
        sanitize(&mut no_tools);
        assert!(no_tools.get("tool_choice").is_none(), "no tools at all drops tool_choice");
        assert!(no_tools.get("parallel_tool_calls").is_none(), "no tools at all drops parallel_tool_calls");
    }

    #[test]
    fn reasoning_effort_rides_only_when_explicitly_set() {
        let mut set = kitchen_sink();
        sanitize(&mut set);
        assert_eq!(set["reasoning_effort"], "low", "an explicit reasoning_effort is preserved");

        let mut null = kitchen_sink();
        null["reasoning_effort"] = Value::Null;
        sanitize(&mut null);
        assert!(null.get("reasoning_effort").is_none(), "a null reasoning_effort is dropped");

        let mut absent = kitchen_sink();
        absent.as_object_mut().expect("object").remove("reasoning_effort");
        sanitize(&mut absent);
        assert!(absent.get("reasoning_effort").is_none(), "an absent reasoning_effort stays absent");
    }

    #[test]
    fn reasoning_models_strip_sampling_and_map_only_explicit_max_tokens() {
        let mut payload = kitchen_sink();
        payload["model"] = json!("gpt-5-mini");
        payload.as_object_mut().expect("object").remove("max_completion_tokens");
        sanitize(&mut payload);
        let obj = payload.as_object().expect("object");
        for key in ["temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty", "logit_bias", "reasoning_format"] {
            assert!(obj.get(key).is_none(), "reasoning model received unsupported {key}");
        }
        assert_eq!(obj["max_completion_tokens"], 512, "explicit max_tokens maps once");
        assert!(obj.get("max_tokens").is_none());

        let mut omitted = kitchen_sink();
        omitted["model"] = json!("o3-mini");
        omitted.as_object_mut().expect("object").remove("max_tokens");
        omitted.as_object_mut().expect("object").remove("max_completion_tokens");
        sanitize(&mut omitted);
        assert!(omitted.get("max_tokens").is_none());
        assert!(omitted.get("max_completion_tokens").is_none(), "no budget is invented when omitted");

        let mut zero = kitchen_sink();
        zero["model"] = json!("o4-mini");
        zero["max_tokens"] = json!(0);
        zero.as_object_mut().expect("object").remove("max_completion_tokens");
        sanitize(&mut zero);
        assert_eq!(zero["max_completion_tokens"], 0, "explicit zero is preserved");
    }

    #[test]
    fn anthropic_profile_avoids_sampling_conflicts_without_inventing_reasoning_format() {
        let mut thinking = kitchen_sink();
        thinking["model"] = json!("claude-3-5-sonnet");
        sanitize(&mut thinking);
        assert!(thinking.get("temperature").is_none());
        assert!(thinking.get("top_p").is_none());
        assert!(thinking.get("top_k").is_none());
        assert!(thinking.get("min_p").is_none());
        assert!(thinking.get("logit_bias").is_none());
        assert_eq!(thinking["max_tokens"], 512, "Anthropic keeps its own max_tokens spelling");
        assert!(thinking.get("reasoning_format").is_none(), "reasoning_format is stripped, never injected");

        let mut plain = kitchen_sink();
        plain["model"] = json!("claude-3-5-sonnet");
        for key in ["reasoning_effort", "reasoning_format", "chat_template_kwargs"] {
            plain.as_object_mut().expect("object").remove(key);
        }
        sanitize(&mut plain);
        assert_eq!(plain["temperature"], 0.4, "a non-thinking Anthropic request keeps temperature");
        assert!(plain.get("top_p").is_none(), "temperature and top_p are not sent together");
        assert!(plain.get("reasoning_format").is_none());
    }

    #[test]
    fn a_payload_that_is_not_an_object_passes_through() {
        let mut payload = json!([1, 2, 3]);
        sanitize(&mut payload);
        assert_eq!(payload, json!([1, 2, 3]), "a non-object payload is never rewritten");
        let mut scalar = json!("plain");
        sanitize(&mut scalar);
        assert_eq!(scalar, json!("plain"));
    }

    #[test]
    fn sanitize_is_idempotent() {
        let mut payload = kitchen_sink();
        sanitize(&mut payload);
        let once = payload.clone();
        sanitize(&mut payload);
        assert_eq!(payload, once, "a second pass changes nothing");
    }

    #[test]
    fn embedded_reasoning_overrides_are_removed_without_touching_think_frames() {
        let mut payload = kitchen_sink();
        payload["messages"] = json!([{ "role": "user", "content": "<think>keep this frame</think>" }]);
        let original_messages = payload["messages"].clone();
        assert!(strip_embedded_reasoning_overrides(&mut payload));
        assert!(payload.get("reasoning_format").is_none());
        assert!(payload.get("chat_template_kwargs").is_none());
        assert_eq!(payload["messages"], original_messages, "inline <think> content is not rewritten");
        assert_eq!(payload["reasoning_effort"], "low", "the UI reasoning ladder survives");
        assert_eq!(payload["min_p"], 0.05, "other embedded llama.cpp keys survive");
        assert!(!strip_embedded_reasoning_overrides(&mut payload), "the coordination pass is idempotent");
    }

    #[test]
    fn embedded_toggle_kwargs_survive_unless_host_effort_conflicts() {
        let mut toggle_only = json!({
            "messages": [{ "role": "user", "content": "hello" }],
            "reasoning_format": "none",
            "chat_template_kwargs": { "enable_thinking": true, "add_generation_prompt": true }
        });
        assert!(strip_embedded_reasoning_overrides(&mut toggle_only));
        assert!(toggle_only.get("reasoning_format").is_none());
        assert_eq!(toggle_only["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(toggle_only["chat_template_kwargs"]["add_generation_prompt"], true);

        let mut host_off = json!({
            "reasoning_effort": "none",
            "chat_template_kwargs": { "enable_thinking": true, "add_generation_prompt": true }
        });
        assert!(strip_embedded_reasoning_overrides(&mut host_off));
        assert!(host_off["chat_template_kwargs"].get("enable_thinking").is_none());
        assert_eq!(host_off["chat_template_kwargs"]["add_generation_prompt"], true);
        assert_eq!(host_off["reasoning_effort"], "none");
    }

    /// Stage 3B: the profile card's switch. Off means the body rides whole to a provider that
    /// asked for it; on (the default, and the state after the switch goes back) means the
    /// allow-list runs again. The flag is process-wide, so this test restores it before it ends.
    #[test]
    fn the_strict_switch_gates_the_allow_list_and_restores_cleanly() {
        set_enabled(false);
        let mut payload = kitchen_sink();
        sanitize_external(&mut payload);
        assert!(payload.get("min_p").is_some(), "with the switch off nothing is stripped");
        set_enabled(true);
        sanitize_external(&mut payload);
        assert!(payload.get("min_p").is_none(), "with the switch back on the allow-list runs again");
        assert!(enabled(), "the switch ends where it started");
    }
}