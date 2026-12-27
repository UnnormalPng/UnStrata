//! Stage 3: deterministic evidence verification before synthesis. Every claim's quote is checked as a
/// whitespace/case-normalized substring of the retained source text; unverified (hallucinated) quotes
/// are flagged. A bounded Reflexion pass then adds at most one or two targeted follow-up nodes when
/// verified gaps or contradictions remain, and never lets the job exceed the total subtask cap.

use super::{cancelled, Job, SourceSpec, Subtask};
use crate::api::AppState;

/// The maximum number of Reflexion rounds per job. Each round adds at most two follow-up nodes, so the
/// loop is bounded even when the worker keeps hallucinating.
pub const MAX_RELEXION_ROUNDS: usize = 2;
/// The hard cap on total subtasks per job (initial plus reflexion follow-ups).
pub const MAX_TOTAL_SUBTASKS: usize = 10;

/// Normalize text for comparison: lowercase and collapse every run of whitespace to a single space.
pub fn normalize(text: &str) -> String {
    text.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether `quote` appears in `source_text` after whitespace/case normalization.
pub fn quote_in_source(quote: &str, source_text: &str) -> bool {
    let needle = normalize(quote);
    if needle.is_empty() {
        return false;
    }
    normalize(source_text).contains(&needle)
}

/// Set `verified` on every claim by checking its quote against the retained source text. A claim that
/// references a source we do not have is unverified by definition.
pub(crate) fn verify_claims(job: &mut Job) {
    for subtask in &mut job.subtasks {
        for claim in &mut subtask.claims {
            let Some(source) = job.sources.iter().find(|s| s.id == claim.source_id) else {
                claim.verified = false;
                continue;
            };
            claim.verified = quote_in_source(&claim.quote, &source.text);
        }
    }
}

/// Build up to two follow-up subtasks that target the current gaps (unverified claims and
/// contradictions). Each re-examines the source the problematic claim leaned on. Returns an empty vec
/// when there is nothing to close.
fn build_followups(job: &mut Job) -> Vec<Subtask> {
    // Collect the distinct gaps, in order of appearance.
    let mut gaps: Vec<(String, String, String)> = Vec::new(); // (claim, source_id, reason)
    for subtask in &job.subtasks {
        for claim in &subtask.claims {
            if !claim.verified {
                gaps.push((claim.claim.clone(), claim.source_id.clone(), "unverified quote".to_string()));
            }
            for contradiction in &claim.contradictions {
                gaps.push((claim.claim.clone(), claim.source_id.clone(), format!("contradiction: {contradiction}")));
            }
        }
    }
    // Cap at two follow-ups per round; ids continue the sequence so they never collide.
    let base = job.subtasks.len();
    let mut out = Vec::new();
    for (i, (claim, source_id, reason)) in gaps.iter().take(2).enumerate() {
        out.push(Subtask {
            id: format!("s{}", base + i + 1),
            title: "Follow-up: resolve a verification gap".to_string(),
            prompt: format!(
                "Re-examine source [{source_id}] for the claim: \"{claim}\". The previous extraction was \
                 {reason}. Either provide a corrected verbatim quote that supports the claim, or state \
                 clearly that the source does not support it.",
            ),
            sources: vec![SourceSpec::Refetch {
                source_id: source_id.clone(),
            }],
            verify: format!(
                "The claim \"{claim}\" is either supported by a verified quote from [{source_id}] or \
                 explicitly declared unsupported.",
            ),
            status: "pending".to_string(),
            claims: Vec::new(),
        });
    }
    out
}

/// Stage 3: verify all claims, then run bounded Reflexion rounds until there are no closeable gaps or
/// the caps are reached. Persists after each change so a cancel can resume mid-reflexion.
pub(crate) async fn verify_and_reflexion(
    state: &AppState,
    engine: &super::ResearchEngine,
    job_id: &str,
    job: &mut Job,
) {
    let mut rounds = 0;
    loop {
        verify_claims(job);

        let has_gaps = job.subtasks.iter().any(|s| s.claims.iter().any(|c| !c.verified));
        let has_contradictions = job
            .subtasks
            .iter()
            .any(|s| s.claims.iter().any(|c| !c.contradictions.is_empty()));

        if (has_gaps || has_contradictions) && rounds < MAX_RELEXION_ROUNDS && job.subtasks.len() < MAX_TOTAL_SUBTASKS {
            let followups = build_followups(job);
            if followups.is_empty() {
                break;
            }
            job.subtasks.extend(followups);
            let _ = super::save_job(state, job);
            // Run the new pending subtasks sequentially.
            for i in 0..job.subtasks.len() {
                if cancelled(state, &job.session_id, job_id) {
                    return;
                }
                if job.subtasks[i].status != "pending" {
                    continue;
                }
                job.subtasks[i].status = "running".to_string();
                let _ = super::save_job(state, job);
                match super::scratchpad::run_subtask(state, engine, job_id, job, i).await {
                    Ok(claims) => {
                        job.subtasks[i].claims = claims;
                        job.subtasks[i].status = "done".to_string();
                        let last_id = job.subtasks[i].id.clone();
                        job.last_node = Some(last_id);
                    }
                    Err(_) => {
                        job.subtasks[i].status = "skipped".to_string();
                        job.subtasks[i].claims = Vec::new();
                    }
                }
                let _ = super::save_job(state, job);
            }
            rounds += 1;
            continue;
        }

        break;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{Claim, Source};

    fn source(id: &str, text: &str) -> Source {
        Source {
            id: id.to_string(),
            kind: "web".to_string(),
            title: "t".to_string(),
            url: None,
            text: text.to_string(),
        }
    }

    fn claim(quote: &str, source_id: &str) -> Claim {
        Claim {
            claim: "a claim".to_string(),
            quote: quote.to_string(),
            source_id: source_id.to_string(),
            confidence: 0.9,
            contradictions: Vec::new(),
            verified: false,
        }
    }

    #[test]
    fn normalize_folds_case_and_whitespace() {
        assert_eq!(normalize("  The   Quick Fox "), "the quick fox");
    }

    #[test]
    fn quote_in_source_matches_normalized_substring() {
        assert!(quote_in_source("the quick fox", "The Quick Fox Jumps"));
        assert!(quote_in_source("a b c", "a   b\tc"));
        assert!(!quote_in_source("not present", "something else"));
        assert!(!quote_in_source("", "anything"));
    }

    #[test]
    fn verify_claims_flags_hallucinations() {
        let mut job = Job {
            id: "j".into(),
            session_id: "s".into(),
            query: "q".into(),
            status: super::super::Status::Running,
            subtasks: vec![Subtask {
                id: "s1".into(),
                title: "t".into(),
                prompt: "p".into(),
                sources: Vec::new(),
                verify: "v".into(),
                status: "done".into(),
                claims: vec![claim("this is in the source", "src-1"), claim("not in any source", "src-1")],
            }],
            sources: vec![source("src-1", "this is in the source, and more")],
            last_node: None,
            created_at: "c".into(),
            updated_at: "u".into(),
            report: None,
            error: None,
        };
        verify_claims(&mut job);
        assert!(job.subtasks[0].claims[0].verified, "the real quote verifies");
        assert!(!job.subtasks[0].claims[1].verified, "the hallucinated quote is flagged");
    }

    #[test]
    fn build_followups_caps_at_two_and_targets_gaps() {
        let mut job = Job {
            id: "j".into(),
            session_id: "s".into(),
            query: "q".into(),
            status: super::super::Status::Running,
            subtasks: vec![Subtask {
                id: "s1".into(),
                title: "t".into(),
                prompt: "p".into(),
                sources: Vec::new(),
                verify: "v".into(),
                status: "done".into(),
                claims: vec![
                    claim("bad one", "src-1"),
                    claim("bad two", "src-2"),
                    claim("bad three", "src-3"),
                ],
            }],
            sources: Vec::new(),
            last_node: None,
            created_at: "c".into(),
            updated_at: "u".into(),
            report: None,
            error: None,
        };
        // Mark all unverified so they count as gaps.
        for c in &mut job.subtasks[0].claims {
            c.verified = false;
        }
        let followups = build_followups(&mut job);
        assert_eq!(followups.len(), 2, "at most two follow-ups per round");
        assert_eq!(followups[0].id, "s2", "ids continue the sequence");
        assert_eq!(followups[0].sources[0], SourceSpec::Refetch { source_id: "src-1".into() });
    }
}
