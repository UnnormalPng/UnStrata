//! Stage 1: turn the query into a small DAG of subtasks. The planner asks the one loaded worker for a
//! plan in a fixed JSON shape (3-7 subtasks, each with sources and an explicit verification
//! criterion). A malformed or out-of-range answer never kills the job: it falls back to a
//! deterministic three-node plan built only from source kinds that need no external input.

use super::{engine_call, SourceSpec, Subtask};
use serde_json::Value;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// The planner's hard bounds: a plan with fewer than three nodes is too shallow, one with more than
/// seven is too wide for the sequential budget.
pub const MIN_SUBTASKS: usize = 3;
pub const MAX_SUBTASKS: usize = 7;

/// The system prompt the planner sends. It names every source kind the native provider can read so
/// the model only proposes kinds that exist, and it forbids image parts (text research only).
const PLANNER_SYSTEM: &str = "You are the planner for a sequential deep-research engine. Given a user \
query, propose a small DAG of subtasks to answer it. Each subtask must name the sources it will read \
and an explicit verification criterion (a check that tells you when the subtask is done). Use only \
the source kinds listed below. Respond with a single JSON object and nothing else.";

/// The available source kinds, as the planner sees them.
const SOURCE_KINDS: &str = "\
- web: read a public page by URL (use only when you already know a concrete URL)\
- doc: read a local document file by path\
- vault: search the user's vault notes by query\
- ast: find references to a symbol name in this workspace's code\
- search: search the workspace code and transcripts by query";

/// Plan the job: ask the engine for a DAG, validate it, and fall back if the answer is unusable.
pub async fn plan(
    query: &str,
    base_url: &str,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<Vec<Subtask>, String> {
    let prompt = serde_json::json!({
        "model": "local",
        "messages": [
            { "role": "system", "content": PLANNER_SYSTEM },
            {
                "role": "system",
                "content": format!("Available source kinds:\n{SOURCE_KINDS}")
            },
            {
                "role": "user",
                "content": format!(
                    "Query: {query}\n\nReturn a JSON object: {{ \"subtasks\": [ ... ] }}. Each subtask is \
                     {{ \"id\": string, \"title\": string, \"prompt\": string, \"sources\": [ \
                     {{\"kind\": \"web\"|\"doc\"|\"vault\"|\"ast\"|\"search\", ...}}, ... ], \"verify\": string }}. \
                     Use 3 to 7 subtasks. Every source must include the fields for its kind: web needs \
                     url, doc needs path, vault needs query, ast needs name, search needs query."
                )
            }
        ],
        "temperature": 0.2,
        "top_k": 5,
        "top_p": 0.9,
        "max_tokens": 1024,
        "thinking": false,
        "stream": false
    });

    let content = engine_call(base_url, &prompt, cancel).await?;
    match parse_plan(&content) {
        Some(subtasks) => Ok(subtasks),
        None => Ok(fallback_plan(query)),
    }
}

/// Parse and validate a planner answer into subtasks. Returns `None` when the answer is not a usable
/// plan (wrong shape, out of range, or missing required fields).
pub fn parse_plan(content: &str) -> Option<Vec<Subtask>> {
    let parsed = super::extract_answer_json(content)?;
    let subtasks = parsed.get("subtasks").and_then(Value::as_array)?;
    if subtasks.len() < MIN_SUBTASKS || subtasks.len() > MAX_SUBTASKS {
        return None;
    }
    let mut out: Vec<Subtask> = Vec::new();
    for (i, node) in subtasks.iter().enumerate() {
        let id = match node.get("id").and_then(Value::as_str) {
            Some(v) => v.to_string(),
            None => format!("s{}", i + 1),
        };
        let title = node.get("title").and_then(Value::as_str).unwrap_or(&id);
        let prompt = node.get("prompt").and_then(Value::as_str).unwrap_or("");
        let verify = node.get("verify").and_then(Value::as_str).unwrap_or("");
        if prompt.trim().is_empty() || verify.trim().is_empty() {
            return None;
        }
        let sources = node.get("sources").and_then(Value::as_array).cloned().unwrap_or_default();
        let specs: Vec<SourceSpec> = sources
            .iter()
            .map(source_spec_from_value)
            .collect::<Option<Vec<_>>>()?;
        if specs.is_empty() {
            return None;
        }
        out.push(Subtask {
            id: id.to_string(),
            title: title.to_string(),
            prompt: prompt.to_string(),
            sources: specs,
            verify: verify.to_string(),
            status: "pending".to_string(),
            claims: Vec::new(),
        });
    }
    Some(out)
}

/// Turn one source object from the planner into a `SourceSpec`. Returns `None` for unknown kinds or
/// missing required fields so the planner never proposes a source it cannot fetch.
pub fn source_spec_from_value(node: &Value) -> Option<SourceSpec> {
    let kind = node.get("kind").and_then(Value::as_str)?;
    match kind {
        "web" => Some(SourceSpec::Web {
            url: node.get("url").and_then(Value::as_str)?.to_string(),
        }),
        "doc" => Some(SourceSpec::Doc {
            path: node.get("path").and_then(Value::as_str)?.to_string(),
        }),
        "vault" => Some(SourceSpec::Vault {
            query: node.get("query").and_then(Value::as_str)?.to_string(),
        }),
        "ast" => Some(SourceSpec::Ast {
            name: node.get("name").and_then(Value::as_str)?.to_string(),
        }),
        "search" => Some(SourceSpec::Search {
            query: node.get("query").and_then(Value::as_str)?.to_string(),
        }),
        _ => None,
    }
}

/// The deterministic fallback plan. It uses only source kinds that need no external input (the user's
/// query is enough), so it always produces a runnable DAG even when the engine answers garbage.
pub fn fallback_plan(query: &str) -> Vec<Subtask> {
    vec![
        Subtask {
            id: "s1".to_string(),
            title: "Search the workspace code and transcripts".to_string(),
            prompt: format!(
                "Find every place in this workspace that mentions or implements: {query}. Summarize what you find."
            ),
            sources: vec![SourceSpec::Search {
                query: query.to_string(),
            }],
            verify: format!(
                "At least one code or transcript hit names {query}, or the answer says none exists."
            ),
            status: "pending".to_string(),
            claims: Vec::new(),
        },
        Subtask {
            id: "s2".to_string(),
            title: "Search the vault notes".to_string(),
            prompt: format!("Find every vault note that mentions: {query}. Quote the relevant lines."),
            sources: vec![SourceSpec::Vault {
                query: query.to_string(),
            }],
            verify: format!(
                "At least one vault note mentions {query}, or the answer says the vault is silent on it."
            ),
            status: "pending".to_string(),
            claims: Vec::new(),
        },
        Subtask {
            id: "s3".to_string(),
            title: "Find references to the symbol".to_string(),
            prompt: format!(
                "Treat '{query}' as a symbol name and list its references, definitions and usages in this workspace."
            ),
            sources: vec![SourceSpec::Ast {
                name: query.to_string(),
            }],
            verify: format!(
                "References for {query} are listed, or the answer says no such symbol exists."
            ),
            status: "pending".to_string(),
            claims: Vec::new(),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_plan_accepts_a_valid_dag() {
        let content = r#"{
          "subtasks": [
            {"id":"s1","title":"a","prompt":"read the page","verify":"quote found","sources":[{"kind":"web","url":"https://x"}]},
            {"id":"s2","title":"b","prompt":"search the vault","verify":"hit or silent","sources":[{"kind":"vault","query":"q"}]},
            {"id":"s3","title":"c","prompt":"find refs","verify":"refs listed","sources":[{"kind":"ast","name":"foo"}]}
          ]
        }"#;
        let plan = parse_plan(content).expect("a valid plan parses");
        assert_eq!(plan.len(), 3);
        assert_eq!(plan[0].sources[0], SourceSpec::Web { url: "https://x".into() });
        assert_eq!(plan[2].verify, "refs listed");
    }

    #[test]
    fn parse_plan_rejects_out_of_range_and_missing_fields() {
        // Only two subtasks: below the minimum.
        let short = r#"{"subtasks":[{"id":"s1","title":"a","prompt":"p","verify":"v","sources":[{"kind":"vault","query":"q"}]}]}"#;
        assert!(parse_plan(short).is_none());
        // Eight subtasks: above the maximum.
        let mut long = String::from(r#"{"subtasks":["#);
        for i in 0..8 {
            long.push_str(&format!(
                "{{\"id\":\"s{}\",\"title\":\"t\",\"prompt\":\"p\",\"verify\":\"v\",\"sources\":[{{\"kind\":\"vault\",\"query\":\"q\"}}]}}",
                i + 1
            ));
            if i < 7 {
                long.push(',');
            }
        }
        long.push_str("]}\n");
        assert!(parse_plan(&long).is_none());
        // A subtask with no prompt: rejected.
        let bad = r#"{"subtasks":[{"id":"s1","title":"a","prompt":"","verify":"v","sources":[{"kind":"vault","query":"q"}]},
            {"id":"s2","title":"b","prompt":"p","verify":"v","sources":[{"kind":"vault","query":"q"}]},
            {"id":"s3","title":"c","prompt":"p","verify":"v","sources":[{"kind":"vault","query":"q"}]}]}"#;
        assert!(parse_plan(bad).is_none());
    }

    #[test]
    fn source_spec_from_value_rejects_unknown_kinds() {
        assert_eq!(source_spec_from_value(&Value::from("nope")), None);
        assert!(source_spec_from_value(&serde_json::json!({"kind": "web"})).is_none(), "web needs a url");
        assert!(source_spec_from_value(&serde_json::json!({"kind": "web", "url": "https://x"})).is_some());
    }

    #[test]
    fn parse_plan_rejects_a_partially_invalid_source_list() {
        let content = r#"{
          "subtasks": [
            {"id":"s1","title":"a","prompt":"read","verify":"quote found","sources":[{"kind":"web","url":"https://x"},{"kind":"web"}]},
            {"id":"s2","title":"b","prompt":"search","verify":"hit","sources":[{"kind":"vault","query":"q"}]},
            {"id":"s3","title":"c","prompt":"refs","verify":"refs listed","sources":[{"kind":"ast","name":"foo"}]}
          ]
        }"#;
        assert!(parse_plan(content).is_none(), "a malformed source must not silently disappear from a plan");
    }

    #[test]
    fn fallback_plan_is_always_three_runnable_nodes() {
        let plan = fallback_plan("some query");
        assert_eq!(plan.len(), 3);
        assert!(plan.iter().all(|s| !s.prompt.is_empty() && !s.verify.is_empty() && !s.sources.is_empty()));
    }
}
