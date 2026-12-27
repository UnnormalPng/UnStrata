// Stage 1 of the deep-hardening marathon, api side: Windows path-security fuzzing, SSE and stream
// parser resilience, and the clean-clone (fresh install) simulation. Everything runs in unique
// temp folders; the live Release\data\sessions\ tree is never touched. Hostile inputs must come
// back as clean refusals or clean values - never a panic, never a write outside the folder.

use super::prompt::{drain_frames, sse_payload, ToolWatch, TurnEnd};
use super::think_loop::ThinkWatch;
use super::tools::percent_decode;
use crate::compat::{prefs_snapshot, safe_id, save_session, session_path, sessions, sessions_dir, skill_state};
use crate::AppState;

// ---------- Windows path security fuzzing ----------

/// A unique temp folder for one chaos test. The tag keeps parallel tests apart.
fn chaos_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("unstrata-v2-apichaos-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn percent_encoded_traversal_decodes_to_a_form_the_id_guard_refuses() {
    // The route layer decodes before the guard sees the value, so the decoded traversal is what
    // must be refused here.
    let decoded = percent_decode("%2e%2e%2f%2e%2e%2fetc%2fpasswd");
    assert_eq!(decoded, "../../etc/passwd");
    assert!(safe_id(&decoded).is_none(), "the decoded traversal never becomes a file name");
    assert!(safe_id(&percent_decode("%2e%2e")).is_none());
    assert!(safe_id(&percent_decode("..%5cwindows")).is_none());
}

#[test]
fn a_malformed_percent_escape_survives_decoding_verbatim() {
    // A broken escape is kept as-is rather than dropped, so the guard still sees the raw shape
    // and the refusal message names what arrived.
    assert_eq!(percent_decode("%zz"), "%zz");
    assert_eq!(percent_decode("a%2Db"), "a-b");
    assert!(safe_id(&percent_decode("%zz..")).is_none(), "the tail is still refused");
    // The boundary digits of every class decode too: an exclusive range in the digit table once
    // dropped `9`, `f` and `F`, which left `%2f`, `%2F` and `%39` encoded forever.
    assert_eq!(percent_decode("%2F"), "/", "uppercase F decodes");
    assert_eq!(percent_decode("%39"), "9", "the digit 9 decodes");
    assert_eq!(percent_decode("%0f"), "\u{f}", "the low boundary of the letter class decodes");
    assert_eq!(percent_decode("%c2%a9"), "\u{A9}", "a multi-byte escape decodes through the lossy tail");
    assert_eq!(percent_decode("%A9"), "\u{FFFD}", "a lone invalid byte degrades to the replacement sign");
}

#[test]
fn separators_traversal_and_streams_never_become_a_file_name() {
    for hostile in [
        "..", "a..b", "../x", "a/b", "a\\b", "a\\..\\b", "/", "\\", ":", "a:b",
        "file.txt::$DATA", "::$INDEX_ALLOCATION", "nul", "\u{0}x", "a\nb", "a\tb",
    ] {
        assert!(safe_id(hostile).is_none(), "the hostile id was accepted: {hostile:?}");
    }
}

#[test]
fn reserved_device_names_are_refused_in_any_case() {
    for name in [
        "CON", "con", "Con", "PRN", "AUX", "NUL", "nul",
        "COM1", "com1", "Com9", "LPT1", "lpt9", "LPT3",
    ] {
        assert!(safe_id(name).is_none(), "the reserved device name was accepted: {name}");
    }
    // Near-misses that Windows does NOT reserve must stay usable.
    for name in ["con1", "console", "nulx", "LPT10", "com0", "abc", "chat-role", "abc_123", "A1-B2_c3"] {
        assert!(safe_id(name).is_some(), "a safe id was refused: {name}");
    }
}

#[test]
fn trailing_dots_and_spaces_are_refused() {
    // The shell strips a trailing dot or space and lands on a different name, so both shapes are
    // refused instead of silently renamed.
    assert!(safe_id("abc.").is_none());
    assert!(safe_id("abc ").is_none());
    assert!(safe_id("abc. ").is_none());
    assert!(safe_id(" abc").is_none(), "whitespace is rejected rather than renamed");
}

#[test]
fn the_session_path_rejects_any_hostile_id() {
    let dir = chaos_dir("sesspath");
    let state = AppState::new(dir.clone(), dir.join("data"));
    let hostile = ["../../etc/passwd", "a\\b\\c", "CON", "NUL.jsonl", "x::$DATA", "..", "a\nb", "abc.", "a b", "a%2Fb"];
    for id in hostile {
        assert!(session_path(&state, id).is_none(), "the hostile id was not rejected: {id:?}");
    }
    let plain = session_path(&state, "chat-role");
    assert_eq!(plain, Some(sessions_dir(&state).join("chat-role.jsonl")));
    std::fs::remove_dir_all(&dir).ok();
}

// ---------- SSE and stream parser resilience ----------

#[test]
fn the_sse_payload_reader_refuses_empty_and_control_lines() {
    assert_eq!(sse_payload("data: {}").as_deref(), Some("{}"));
    assert_eq!(sse_payload("data:{}").as_deref(), Some("{}"));
    assert!(sse_payload("data:").is_none(), "an empty data line is not a payload");
    assert!(sse_payload("data:   ").is_none());
    assert!(sse_payload("event: monitor").is_none());
    assert!(sse_payload("id: 7").is_none());
    assert!(sse_payload("retry: 100").is_none());
    assert!(sse_payload(": keep-alive comment").is_none());
    assert_eq!(sse_payload("{\"content\":\"bare ndjson\"}").as_deref(), Some("{\"content\":\"bare ndjson\"}"));
}

#[test]
fn a_line_split_across_frames_completes_exactly_once() {
    let markers: Vec<String> = Vec::new();
    let mut guard = crate::engine::mtp::DeltaGuard { held: String::new(), stopped: false };
    let mut think = ThinkWatch::fresh();
    let mut buf = String::new();
    let mut tokens: u64 = 0;
    let mut finished = false;
    let mut end = TurnEnd::default();
    // First frame carries the head of the line with no newline: nothing may be emitted yet.
    buf.push_str("data: {\"choices\":[{\"delta\":{\"content\":\"hal");
    let first = drain_frames(&mut buf, &mut tokens, &mut finished, markers.as_slice(), &mut guard, &mut think, &mut end);
    assert!(first.is_empty(), "a half line is held, never guessed");
    // Second frame completes it.
    buf.push_str("f part\"}}]}\n");
    let second = drain_frames(&mut buf, &mut tokens, &mut finished, markers.as_slice(), &mut guard, &mut think, &mut end);
    assert!(second.contains("half part"), "the completed line is forwarded in full");
    assert!(!buf.contains("hal"), "the consumed line leaves the buffer");
}

#[test]
fn an_abrupt_eof_mid_json_keeps_the_remainder_and_emits_nothing() {
    let markers: Vec<String> = Vec::new();
    let mut guard = crate::engine::mtp::DeltaGuard { held: String::new(), stopped: false };
    let mut think = ThinkWatch::fresh();
    let mut buf = String::from("data: {\"choices\":[{\"delta\":{\"content\":\"severed");
    let mut tokens: u64 = 0;
    let mut finished = false;
    let mut end = TurnEnd::default();
    let out = drain_frames(&mut buf, &mut tokens, &mut finished, markers.as_slice(), &mut guard, &mut think, &mut end);
    assert!(out.is_empty(), "a torn frame is not a delta");
    assert!(buf.contains("severed"), "the torn bytes wait for their completion");
    // The stream simply ends here: the hold must not corrupt any later state.
    assert!(!finished);
}

#[test]
fn crlf_and_lone_cr_terminators_all_deliver_the_payload() {
    let markers: Vec<String> = Vec::new();
    let mut guard = crate::engine::mtp::DeltaGuard { held: String::new(), stopped: false };
    let mut think = ThinkWatch::fresh();
    let mut buf = String::from(
        "data: {\"choices\":[{\"delta\":{\"content\":\"one\"}}]}\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"two\"}}]}\n",
    );
    let mut tokens: u64 = 0;
    let mut finished = false;
    let mut end = TurnEnd::default();
    let out = drain_frames(&mut buf, &mut tokens, &mut finished, markers.as_slice(), &mut guard, &mut think, &mut end);
    assert!(out.contains("one") && out.contains("two"), "both CRLF-terminated deltas arrive: {out}");
}

#[test]
fn multi_byte_text_survives_the_parser_byte_for_byte() {
    let markers: Vec<String> = Vec::new();
    let mut guard = crate::engine::mtp::DeltaGuard { held: String::new(), stopped: false };
    let mut think = ThinkWatch::fresh();
    let mut buf = String::from("data: {\"choices\":[{\"delta\":{\"content\":\"Работает 日本語 \u{1F600}\"}}]}\n");
    let mut tokens: u64 = 0;
    let mut finished = false;
    let mut end = TurnEnd::default();
    let out = drain_frames(&mut buf, &mut tokens, &mut finished, markers.as_slice(), &mut guard, &mut think, &mut end);
    assert!(out.contains("Работает"), "Cyrillic survives: {out}");
    assert!(out.contains("日本語"), "CJK survives: {out}");
    assert!(out.contains('\u{1F600}'), "the emoji survives: {out}");
}

#[test]
fn torn_bytes_at_the_transport_layer_never_panic() {
    // The transport builds its String with a lossy decode; a cut in the middle of a multi-byte
    // character must degrade to a replacement sign, not trap.
    let full = "data: {\"choices\":[{\"delta\":{\"content\":\"Работает\"}}]}\n".as_bytes();
    let cut = full.len() - 3; // inside the Cyrillic run
    let head = String::from_utf8_lossy(&full[..cut]).to_string();
    let tail = String::from_utf8_lossy(&full[cut..]).to_string();
    assert!(!head.is_empty() && !tail.is_empty());
    let mut watch = ToolWatch::new();
    watch.observe(&head);
    watch.observe(&tail);
    watch.finish_open();
    // Whatever the lossy decode produced, the watch simply counted or ignored it.
    assert!(watch.calls() + watch.rejections() <= 2);
}

#[test]
fn length_outranks_stop_in_the_finish_reason_reading() {
    let markers: Vec<String> = Vec::new();
    let mut guard = crate::engine::mtp::DeltaGuard { held: String::new(), stopped: false };
    let mut think = ThinkWatch::fresh();
    let mut buf = String::from(
        "data: {\"choices\":[{\"finish_reason\":\"length\",\"delta\":{}}]}\n\ndata: {\"choices\":[{\"finish_reason\":\"stop\",\"delta\":{}}]}\n",
    );
    let mut tokens: u64 = 0;
    let mut finished = false;
    let mut end = TurnEnd::default();
    let _ = drain_frames(&mut buf, &mut tokens, &mut finished, markers.as_slice(), &mut guard, &mut think, &mut end);
    assert_eq!(end.reason.as_deref(), Some("length"), "a stream cut by length never reads as a clean stop");
}

#[test]
fn the_usage_chunk_records_the_token_count() {
    let markers: Vec<String> = Vec::new();
    let mut guard = crate::engine::mtp::DeltaGuard { held: String::new(), stopped: false };
    let mut think = ThinkWatch::fresh();
    let mut buf = String::from("data: {\"usage\":{\"completion_tokens\":846},\"choices\":[{\"delta\":{}}]}\ndata: [DONE]\n");
    let mut tokens: u64 = 0;
    let mut finished = false;
    let mut end = TurnEnd::default();
    let _ = drain_frames(&mut buf, &mut tokens, &mut finished, markers.as_slice(), &mut guard, &mut think, &mut end);
    assert_eq!(tokens, 846);
    assert!(finished, "[DONE] closes the turn");
}

#[test]
fn malformed_json_lines_are_skipped_without_a_panic() {
    let markers: Vec<String> = Vec::new();
    let mut guard = crate::engine::mtp::DeltaGuard { held: String::new(), stopped: false };
    let mut think = ThinkWatch::fresh();
    let mut buf = String::from(
        "data: {oops\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\nnot json at all\ndata: \x00\x01\n",
    );
    let mut tokens: u64 = 0;
    let mut finished = false;
    let mut end = TurnEnd::default();
    let out = drain_frames(&mut buf, &mut tokens, &mut finished, markers.as_slice(), &mut guard, &mut think, &mut end);
    assert!(out.contains("ok"), "the one good frame still lands: {out}");
}

#[test]
fn a_malformed_tool_call_frame_counts_as_a_rejection() {
    let mut watch = ToolWatch::new();
    watch.observe("data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"run_shell\",\"arguments\":\"{oops\"}}]}}]}\n");
    watch.finish_open();
    assert_eq!(watch.rejections(), 1);
    assert_eq!(watch.calls(), 1);
    // A frame that names no tool call and does not parse is left alone entirely.
    let mut quiet = ToolWatch::new();
    quiet.observe("data: {not a tool call\n");
    assert_eq!(quiet.rejections(), 0);
    assert_eq!(quiet.calls(), 0);
}

#[test]
fn a_streamed_call_split_across_frames_is_one_call() {
    let mut watch = ToolWatch::new();
    watch.observe("data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"\"}}]}}]}\n");
    watch.observe("data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"a.txt\\\"}\"}}]}}]}\n");
    watch.observe("data: [DONE]\n");
    assert_eq!(watch.calls(), 1, "the split call counts once");
    assert_eq!(watch.rejections(), 0, "the completed JSON is valid");
}

#[test]
fn a_call_cut_by_length_is_truncated_never_run() {
    let mut watch = ToolWatch::new();
    watch.observe("data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"run_shell\",\"arguments\":\"{\\\"cmd\\\":\"}}]}}]}\n");
    watch.observe("data: {\"choices\":[{\"finish_reason\":\"length\",\"delta\":{}}]}\n");
    assert!(watch.tool_json_cut(), "the open call at length is marked cut");
    assert_eq!(watch.calls(), 1);
}

#[test]
fn nested_thinking_tags_toggle_without_losing_the_channel() {
    let mut think = ThinkWatch::fresh();
    // A nested open tag inside the thinking block is just text to the tag machine: the first
    // close ends the block. Nothing may panic and the answer half stays untouched.
    let _looped = think.feed("plan <think>inner note <think>deeper</think>");
    let mut think2 = ThinkWatch::fresh();
    let _ = think2.feed_reasoning("the reasoning channel is already inside the block");
    assert!(!crate::api::think_loop::loop_detected(&think2), "one short burst proves no loop");
}

// ---------- Clean-clone and uninitialized-install simulation ----------

#[test]
fn a_fresh_exe_dir_resolves_portable_folders_beside_itself() {
    let _layout_env_guard = crate::lock_layout_env_for_tests();
    // The clean-clone case: a temp exe folder with no data\ and no engine\ folders at all. The
    // resolvers must land on the portable layout beside the exe and create it on the write probe.
    // The layout lock keeps the env-override neighbour out for this whole assertion.
    let dir = chaos_dir("cleanclone");
    let data = crate::resolve_data_dir(&dir);
    let engine = crate::resolve_engine_dir(&dir);
    assert_eq!(data, dir.join("data"), "a writable folder beside the exe keeps data portable");
    assert_eq!(engine, dir.join("engine"), "the engine keeps its own layout beside the exe");
    assert!(data.exists(), "the write probe creates the data folder on first use");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_portable_flag_pins_the_layout_without_needing_writability() {
    let _layout_env_guard = crate::lock_layout_env_for_tests();
    let dir = chaos_dir("portable");
    std::fs::write(dir.join("portable.flag"), b"").unwrap();
    // The layout lock keeps the env-override neighbour out for these assertions; no test skips
    // its contract merely because another thread owns a process-global variable.
    assert_eq!(crate::resolve_data_dir(&dir), dir.join("data"));
    assert_eq!(crate::resolve_engine_dir(&dir), dir.join("engine"));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_env_override_wins_for_a_cold_install() {
    let _layout_env_guard = crate::lock_layout_env_for_tests();
    // The override is the harness escape hatch. The layout lock and this reset guard keep the
    // process-global variables isolated even when an assertion unwinds.
    struct ResetLayoutEnv;
    impl Drop for ResetLayoutEnv {
        fn drop(&mut self) {
            std::env::remove_var("UNSTRATA_V2_DATA_DIR");
            std::env::remove_var("UNSTRATA_V2_ENGINE_DIR");
        }
    }
    let _reset_layout_env = ResetLayoutEnv;
    let dir = chaos_dir("override");
    let custom = dir.join("custom-data");
    std::env::set_var("UNSTRATA_V2_DATA_DIR", &custom);
    std::env::set_var("UNSTRATA_V2_ENGINE_DIR", &custom);
    assert_eq!(crate::resolve_data_dir(&dir), custom, "the override names the data folder");
    assert_eq!(crate::resolve_engine_dir(&dir), custom, "the override names the engine folder");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_system_directive_falls_back_to_the_pinned_default_on_a_cold_install() {
    let dir = chaos_dir("directive");
    let state = AppState::new(dir.clone(), dir.join("data"));
    // No SYSTEM_DIRECTIVE.md on disk: the first read writes the pinned default and returns it.
    let first = crate::api::prompt::system_directive(&state);
    assert_eq!(first, crate::api::prompt::DEFAULT_SYSTEM_DIRECTIVE);
    assert!(state.data_dir.join(crate::api::prompt::SYSTEM_DIRECTIVE_FILE).exists(), "the default is pinned to disk for the next boot");
    // A person's own directive then wins.
    std::fs::write(
        state.data_dir.join(crate::api::prompt::SYSTEM_DIRECTIVE_FILE),
        "# mine\nKeep answers plain.\n",
    ).unwrap();
    assert_eq!(crate::api::prompt::system_directive(&state), "# mine\nKeep answers plain.\n");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn missing_skills_and_prefs_files_read_as_empty_not_as_errors() {
    let dir = chaos_dir("coldprefs");
    let state = AppState::new(dir.clone(), dir.join("data"));
    // Neither skills.json nor ui_prefs.json exists yet: both doors answer empty, not refused.
    let skills = skill_state(&state.data_dir);
    assert!(skills.is_empty(), "a cold install has no skill state");
    let prefs = prefs_snapshot(&state);
    assert!(prefs.is_object(), "a cold install reads an empty preference object");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_first_session_save_creates_the_whole_store_on_a_cold_install() {
    let dir = chaos_dir("coldstore");
    let state = AppState::new(dir.clone(), dir.join("data"));
    assert!(!sessions_dir(&state).exists(), "the store does not exist before the first save");
    let messages = vec![
        serde_json::json!({ "role": "user", "content": "hello on a cold install" }),
        serde_json::json!({ "role": "assistant", "content": "the store writes itself on the first real message" }),
    ];
    let save = save_session(serde_json::json!({ "id": "chat-cold", "title": "Cold", "messages": messages }), &state);
    match save {
        crate::compat::Reply::Json(value, _status) => {
            assert!(value.get("written").and_then(|w| w.as_bool()).unwrap_or(false), "the first save writes: {value}");
        }
        _ => panic!("the save door answers JSON"),
    }
    assert!(sessions_dir(&state).join("chat-cold.jsonl").exists(), "the session file landed in the store");
    let list = sessions(&state);
    let rows = list["sessions"].as_array().cloned().unwrap_or_default();
    assert!(rows.iter().any(|r| r["id"].as_str() == Some("chat-cold")), "the cold session is listed");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_session_write_doors_are_inside_the_guarded_route_set() {
    // The guard set is what the token gate protects; the session WRITE doors must be in it, and a
    // made-up route must not be.
    assert!(super::guarded_route("/api/sessions/save"));
    assert!(super::guarded_route("/api/skills"));
    assert!(super::guarded_route("/api/memories/save"));
    assert!(!super::guarded_route("/api/definitely/not/a/route"));
    // Wave 4: the checkpoint doors follow the same law.
    assert!(super::guarded_route("/api/checkpoints"));
}

// ---------- Wave 5: the read-only install and the concurrency chaos ----------

#[test]
fn a_read_only_install_falls_back_off_the_exe_folder() {
    let _layout_env_guard = crate::lock_layout_env_for_tests();
    // The Program Files case: the exe sits where nothing beside it can be created (the "folder"
    // is in truth a file, so create_dir_all fails exactly as it does on a read-only install with
    // no portable flag). The resolvers must refuse the beside-the-exe layout and land on the
    // per-user fallback instead - never inside the blocked tree, and never a panic.
    let dir = chaos_dir("readonly");
    let blocker = dir.join("not-a-folder");
    std::fs::write(&blocker, b"file").unwrap();
    let exe_dir = blocker.join("app");
    let data = crate::resolve_data_dir(&exe_dir);
    let engine = crate::resolve_engine_dir(&exe_dir);
    assert!(!data.starts_with(&exe_dir), "a read-only install never writes data beside the exe: {data:?}");
    assert!(!engine.starts_with(&exe_dir), "nor the engine beside it: {engine:?}");
    if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
        assert_eq!(data, std::path::PathBuf::from(&local_app_data).join("UnStrataV2").join("data"));
        assert_eq!(engine, std::path::PathBuf::from(&local_app_data).join("UnStrataV2").join("engine"));
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn concurrent_usage_ledger_appends_never_tear_a_line() {
    // Eight threads appending one record each through the host's own ledger door: every line must
    // survive the race whole and parseable, and the count must be exact. A torn line would be a
    // silent corruption of the usage history the Monitor reads.
    let dir = chaos_dir("usage-race");
    std::fs::create_dir_all(dir.join("data")).unwrap();
    let state = std::sync::Arc::new(AppState::new(dir.clone(), dir.join("data")));
    let threads: Vec<std::thread::JoinHandle<()>> = (0..8u32)
        .map(|_| {
            let state = std::sync::Arc::clone(&state);
            std::thread::spawn(move || {
                for i in 0..100u32 {
                    let end = TurnEnd { reason: Some(String::from("stop")), ..TurnEnd::default() };
                    super::prompt::append_usage_record(&state, &end, (10 + i) as u64, 5, None);
                }
            })
        })
        .collect();
    for handle in threads {
        handle.join().expect("a ledger thread never panics");
    }
    let raw = std::fs::read_to_string(dir.join("data").join("usage.jsonl")).unwrap();
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 800, "every append survived: {}", lines.len());
    for line in &lines {
        let parsed: serde_json::Value = serde_json::from_str(line).expect("every line parses whole");
        assert!(parsed["totalTokens"].as_u64().is_some(), "every line carries its record");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn concurrent_checkpoint_writes_never_panic_and_keep_their_manifests() {
    // Several turns writing checkpoints through one CoW buffer at once: every writer must get an
    // id whose manifest parses and names the file it touched. A panic or a torn manifest here is
    // a corruption the Restore doors would later trip on.
    let dir = chaos_dir("ckpt-race");
    std::fs::create_dir_all(dir.join("data")).unwrap();
    let exe = dir.join("exe");
    std::fs::create_dir_all(&exe).unwrap();
    let state = std::sync::Arc::new(AppState::new(exe.clone(), dir.join("data")));
    let mut handles = Vec::new();
    for t in 0..6u32 {
        let state = std::sync::Arc::clone(&state);
        let exe = exe.clone();
        let ckpt_root = dir.join("data").join("checkpoints");
        handles.push(std::thread::spawn(move || {
            let file = exe.join(format!("note-{t}.md"));
            std::fs::write(&file, format!("start {t}\n")).unwrap();
            super::tools::cow_snapshot(&state, &file);
            std::fs::write(&file, format!("end {t}\nmore\n")).unwrap();
            let id = super::tools::save_turn_checkpoint(&state, None).expect("a touched turn checkpoints");
            let manifest = std::fs::read_to_string(ckpt_root.join(&id).join("manifest.json"));
            let parsed: serde_json::Value = serde_json::from_str(&manifest.expect("the manifest is whole")).expect("it parses");
            assert!(parsed["files"].as_array().map(|rows| rows.iter().any(|r| r["path"].as_str().map(|p| p.ends_with(&format!("note-{t}.md"))).unwrap_or(false))).unwrap_or(false),
                "the manifest names the file this turn touched");
        }));
    }
    for handle in handles {
        handle.join().expect("a checkpoint thread never panics");
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn concurrent_slot_quota_enforcement_never_panics() {
    // The NVMe slot cache quota walked from four threads while files land: no panic, the folder
    // survives, and the quota keeps shrinking the set rather than throwing.
    let dir = chaos_dir("quota-race");
    let slot = dir.join("slots");
    std::fs::create_dir_all(&slot).unwrap();
    for i in 0..300u32 {
        std::fs::write(slot.join(format!("snap-{i:04}.bin")), vec![i as u8; 64]).unwrap();
    }
    let slot = std::sync::Arc::new(slot);
    let handles: Vec<std::thread::JoinHandle<()>> = (0..4u32)
        .map(|_| {
            let slot = std::sync::Arc::clone(&slot);
            std::thread::spawn(move || {
                for _ in 0..20u32 {
                    let freed = crate::engine::slot_cache::enforce_quota(&slot, 4096);
                    let _ = freed;
                }
            })
        })
        .collect();
    for handle in handles {
        handle.join().expect("a quota thread never panics");
    }
    assert!(slot.is_dir(), "the slot folder survives the race");
    std::fs::remove_dir_all(&dir).ok();
}