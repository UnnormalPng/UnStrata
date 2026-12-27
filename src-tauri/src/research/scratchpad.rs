//! Stage 2: run one subtask in an isolated micro-context. The worker sees only a bounded excerpt of
//! each source (never the full raw HTML/PDF text), and every subtask gets a fresh messages array so
//! no context leaks across nodes. The engine answer is parsed into structured claims, which are
//! returned to the orchestrator; the full source text stays in the job for Stage-3 verification and
//! is never re-sent to the worker.

use super::{Claim, Job, ResearchEngine};
use crate::api::AppState;
use serde_json::Value;

/// The maximum characters of one source's text that reach the worker. The full text is retained in
/// the job for verification but never enters the micro-context.
pub const WORKER_EXCERPT_CHAR_CAP: usize = 4000;
/// The maximum total characters of source text across all of a subtask's sources. This keeps one
/// node inside the isolated window budget.
pub const WORKER_TOTAL_CHAR_CAP: usize = 16000;

/// A marker the mock inference server looks for to answer with worker claims (and so the test can
/// prove the worker payload is text-only and bounded).
pub const WORKER_MARKER: &str = "RESEARCH_WORKER_EXTRACT";

/// Run one subtask: fetch its sources (deterministic ids), build the bounded worker prompt, ask the
/// engine, and return the extracted claims. The full source text is appended to the job so Stage 3
/// can verify against it; only the excerpt is sent to the worker.
pub(crate) async fn run_subtask(
    state: &AppState,
    engine: &ResearchEngine,
    job_id: &str,
    job: &mut Job,
    subtask_index: usize,
) -> Result<Vec<Claim>, String> {
    // A cancel that lands mid-node is honored before the engine call so no work is wasted after it;
    // the orchestrator sees the error, keeps the node pending (never skipped) and settles the job as
    // cancelled, so a subsequent resume re-runs this node. Cancellation is keyed by both ids, so the
    // session id comes along with the job id.
    let cancel = super::cancel_flag(state, &job.session_id, job_id);
    if super::cancelled(state, &job.session_id, job_id) {
        return Err("cancelled".to_string());
    }

    // Fetch this subtask's sources. Deterministic ids: the next id is always one past what is
    // already retained, so a resume keeps the same numbering. The specs are cloned first so the
    // push below never borrows the job while the subtask is borrowed from it.
    let fresh_start = job.sources.len();
    let specs = job.subtasks[subtask_index].sources.clone();
    for spec in &specs {
        if let Some(source) = engine.provider().fetch(spec).await {
            let id = format!("src-{}", job.sources.len() + 1);
            let mut source = source;
            source.id = id;
            job.sources.push(source);
        }
    }

    // Build the bounded worker prompt. Each source contributes at most the excerpt cap, and the total
    // is capped so one node stays inside the isolated window. The subtask is borrowed only after this
    // loop so the job's sources stay readable while it is not.
    // Newly fetched sources lead the prompt: on a resume the fresh batch must never be squeezed out
    // of the character cap by older sources that already have claims from an earlier pass.
    let mut source_blocks: Vec<String> = Vec::new();
    let mut total_chars = 0usize;
    let ordered: Vec<&super::Source> = (fresh_start..job.sources.len())
        .chain(0..fresh_start)
        .map(|i| &job.sources[i])
        .collect();
    for source in ordered {
        if total_chars >= WORKER_TOTAL_CHAR_CAP {
            break;
        }
        let excerpt = take_chars(&source.text, WORKER_EXCERPT_CHAR_CAP);
        let block = format!(
            "[{}] kind={} title={}\n{}\n",
            source.id, source.kind, source.title, excerpt
        );
        total_chars += block.chars().count();
        source_blocks.push(block);
    }

    let subtask = &mut job.subtasks[subtask_index];

    let prompt = serde_json::json!({
        "model": "local",
        "messages": [
            {
                "role": "system",
                "content": format!(
                    "You are a research extraction worker. {WORKER_MARKER}\n\
                     Read the sources and extract the facts needed to complete the task. Every quote \
                     must be copied verbatim from the source text; never invent or paraphrase one. If a \
                     source does not support a claim, do not emit it."
                )
            },
            {
                "role": "user",
                "content": format!(
                    "Task: {}\nVerification criterion: {}\n\nSources:\n{}",
                    subtask.prompt, subtask.verify, source_blocks.join("")
                )
            }
        ],
        "temperature": 0.1,
        "top_k": 5,
        "top_p": 0.9,
        "max_tokens": 1024,
        "thinking": false,
        "stream": false
    });

    let content = super::engine_call(engine.base_url(), &prompt, cancel).await?;
    parse_claims(&content)
}

/// Take at most `n` characters from the start of `text`.
fn take_chars(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

/// Parse a worker answer into claims. Only well-formed claims (claim, quote and source_id present) are
/// kept; confidence defaults to 0.5 when absent or out of range, and contradictions default to empty.
pub(crate) fn parse_claims(content: &str) -> Result<Vec<Claim>, String> {
    let parsed: Value = super::extract_answer_json(content)
        .ok_or_else(|| "the worker answer has no json object".to_string())?;
    let arr = parsed
        .get("claims")
        .and_then(Value::as_array)
        .cloned()
        .or_else(|| parsed.as_array().cloned())
        .ok_or_else(|| "the worker answer has no claims array".to_string())?;

    let mut out: Vec<Claim> = Vec::new();
    for node in &arr {
        let claim = match node.get("claim").and_then(Value::as_str) {
            Some(c) if !c.trim().is_empty() => c.to_string(),
            _ => continue,
        };
        let quote = match node.get("quote").and_then(Value::as_str) {
            Some(q) => q.to_string(),
            None => continue,
        };
        let source_id = match node.get("source_id").and_then(Value::as_str) {
            Some(s) => s.to_string(),
            None => continue,
        };
        let confidence = match node.get("confidence").and_then(Value::as_f64) {
            Some(c) if (0.0..=1.0).contains(&c) => c,
            _ => 0.5,
        };
        let contradictions = node
            .get("contradictions")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect::<Vec<String>>()
            })
            .unwrap_or_default();
        out.push(Claim {
            claim,
            quote,
            source_id,
            confidence,
            contradictions,
            verified: false,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_claims_keeps_only_well_formed_rows() {
        let content = r#"[
            {"claim":"a fact","quote":"verbatim span","source_id":"src-1","confidence":0.95,"contradictions":[]},
            {"claim":"no quote","source_id":"src-2","confidence":0.9},
            {"claim":"bad confidence","quote":"q","source_id":"src-3","confidence":3.5}
        ]"#;
        let claims = parse_claims(content).expect("parses");
        assert_eq!(claims.len(), 2, "the row without a quote is dropped");
        assert_eq!(claims[0].confidence, 0.95);
        assert_eq!(claims[1].confidence, 0.5, "an out-of-range confidence defaults to 0.5");
    }

    #[test]
    fn parse_claims_rejects_non_json() {
        assert!(parse_claims("not json at all").is_err());
    }

    #[test]
    fn take_chars_caps_at_the_budget() {
        let long = "abc".repeat(1000);
        assert_eq!(take_chars(&long, 5).len(), 5);
        assert_eq!(take_chars("short", 50).len(), 5);
    }
}
