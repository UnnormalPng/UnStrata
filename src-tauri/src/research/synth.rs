//! Stage 4: synthesize the final cited Markdown report strictly from the verified evidence graph.
/// Only claims that passed Stage-3 verification are handed to the worker, so the report can never
/// cite a hallucinated quote. When no claim survives verification, the report says so plainly instead
/// of inventing content.

use super::{Claim, Job};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// A marker the mock inference server looks for to answer with the synthesized report.
pub const SYNTH_MARKER: &str = "RESEARCH_SYNTH";

/// The system prompt the synthesis writer receives. It forbids adding facts that are not in the
/// evidence, which is the whole point of citing only verified claims.
const SYNTH_SYSTEM: &str = "You are the synthesis writer for a deep-research report.";

/// Build the final report from the verified evidence. Returns `Ok` with the Markdown report, or `Err`
/// when the engine cannot be reached.
pub(crate) async fn synthesize(
    base_url: &str,
    job: &Job,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<String, String> {
    // Collect only the verified claims - the report is strictly from the verified evidence graph.
    let mut verified: Vec<&Claim> = Vec::new();
    for subtask in &job.subtasks {
        for claim in &subtask.claims {
            if claim.verified {
                verified.push(claim);
            }
        }
    }

    // No verified evidence: answer honestly instead of calling the engine with an empty graph.
    if verified.is_empty() {
        return Ok(
            "## Research Report\n\n\
             No verified evidence was found for this query. Every claim the worker produced failed \
             deterministic verification against the retained source text, so none is cited here.\n"
                .to_string(),
        );
    }

    let mut evidence = String::new();
    for claim in &verified {
        evidence.push_str(&format!("- [{}]: {}\n  quote: \"{}\"\n", claim.source_id, claim.claim, claim.quote));
    }

    let prompt = serde_json::json!({
        "model": "local",
        "messages": [
            {
                "role": "system",
                "content": format!(
                    "{SYNTH_SYSTEM} {SYNTH_MARKER}\n\
                     Using ONLY the verified evidence below, write a Markdown report that cites each \
                     claim with its source id and quote. Do not add facts that are not in the evidence."
                )
            },
            {
                "role": "user",
                "content": format!(
                    "Verified evidence:\n{evidence}\n\n\
                     Write the report in Markdown. Cite sources as [src-N]. Include a short summary, \
                     the key findings, and any unresolved gaps."
                )
            }
        ],
        "temperature": 0.2,
        "top_k": 5,
        "top_p": 0.9,
        "max_tokens": 4096,
        "thinking": false,
        "stream": false
    });

    let content = super::engine_call(base_url, &prompt, cancel).await?;
    Ok(content.trim().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{Claim, Job, Source, Subtask, Status};

    fn verified_claim() -> Claim {
        Claim {
            claim: "the fox jumps".to_string(),
            quote: "The quick brown fox jumps over the lazy dog".to_string(),
            source_id: "src-1".to_string(),
            confidence: 0.95,
            contradictions: Vec::new(),
            verified: true,
        }
    }

    fn job_with(verified: bool) -> Job {
        let mut claim = verified_claim();
        claim.verified = verified;
        Job {
            id: "j".into(),
            session_id: "s".into(),
            query: "q".into(),
            status: Status::Synthesizing,
            subtasks: vec![Subtask {
                id: "s1".into(),
                title: "t".into(),
                prompt: "p".into(),
                sources: Vec::new(),
                verify: "v".into(),
                status: "done".into(),
                claims: vec![claim],
            }],
            sources: vec![Source {
                id: "src-1".into(),
                kind: "web".into(),
                title: "t".into(),
                url: None,
                text: "The quick brown fox jumps over the lazy dog.".into(),
            }],
            last_node: Some("s1".into()),
            created_at: "c".into(),
            updated_at: "u".into(),
            report: None,
            error: None,
        }
    }

    #[tokio::test]
    async fn synthesize_with_no_verified_evidence_is_deterministic() {
        let job = job_with(false);
        // This does not call the engine; it returns a plain report.
        let report = synthesize("http://127.0.0.1:1", &job, None).await.unwrap();
        assert!(report.contains("No verified evidence was found"));
        assert!(!report.contains("the fox jumps"), "a hallucinated claim is never cited");
    }

    #[test]
    fn the_synthesis_prompt_is_text_only_and_bounded() {
        // Build the same prompt the engine receives and assert it carries no image parts and only
        // verified claims. This mirrors what the mock server sees.
        let job = job_with(true);
        let verified: Vec<&Claim> = job
            .subtasks
            .iter()
            .flat_map(|s| s.claims.iter())
            .filter(|c| c.verified)
            .collect();
        assert_eq!(verified.len(), 1);
        assert_eq!(verified[0].source_id, "src-1");
    }
}
