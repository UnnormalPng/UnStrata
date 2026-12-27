//! Stage 9.5b: the full production pipeline against the external mock engine. The real planner
//! builds the argv from the real help fixture, the real Win32 CreateProcessW + Job Object spawn
//! raises the process, real TCP answers `/health`, a real SSE stream carries the chunks, and
//! closing the job handle ends the whole tree - every link of the raise path, proven against a
//! binary that streams realistic OpenAI chunks instead of loading weights.
//!
//! The mock is the `mock_llama_server` example target: it is never built by `cargo build` and
//! never copied into Release\. The tests build it once from `CARGO_MANIFEST_DIR` before resolving
//! the debug example executable, preventing stale argv handling. `engineMode: "mock"` stays
//! strictly for the isolated percent-temp UI regression gates; nothing here touches it.
//!
//! Robustness note: a brand-new unsigned exe can be held a moment on its very first launch, and
//! an ephemeral port can be stolen between the probe and the bind. One attempt therefore retries
//! once with a fresh port, and the health poll names a dead child fast instead of waiting out the
//! deadline. The mock's stdout and stderr land in a log file, so every failure sentence carries
//! the mock's own words - a double failure is a real pipeline fault and ships with both logs.

use super::{llama_server_argv, CREATE_NO_WINDOW};
use crate::win;
use http_body_util::BodyExt;
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, TcpListener, TcpStream};
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// The golden help fixture: the real binary's own page, captured with ANSI stripped. The planner
/// reads its contracts from here, exactly as it reads them from the live binary at raise time.
const FIXTURE_HELP: &str = include_str!("../../tests/fixtures/llama_help.txt");

/// The mock engine binary, built once on first use and never shipped. Building it here prevents a
/// stale example executable from silently running with an older argv vocabulary.
fn mock_exe() -> PathBuf {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
        let output = std::process::Command::new(cargo)
            .args(["build", "--offline", "--example", "mock_llama_server"])
            .current_dir(manifest)
            .output()
            .expect("the mock engine build starts");
        assert!(
            output.status.success(),
            "the mock engine build failed: {}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let path = manifest.join("target/debug/examples/mock_llama_server.exe");
        assert!(path.is_file(), "the mock engine binary is missing at {}", path.display());
        path
    })
    .clone()
}

/// A loopback port nothing holds right now: probe-bind 0, read the OS answer, let it go.
fn free_port() -> u16 {
    let probe = TcpListener::bind("127.0.0.1:0").expect("a loopback probe binds");
    let port = probe.local_addr().expect("the probe carries an address").port();
    drop(probe);
    port
}

fn localhost(port: u16) -> SocketAddr {
    SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port))
}

/// One full attempt: a fresh port, the real planner's argv, the real job-bound spawn, and a
/// `/health` poll that names a dead child fast. The mock's own log rides every failure sentence.
fn raise_once(exe: &Path, dir: &Path, model: &Path, key_path: &Path, attempt: u32) -> Result<(u32, win::Job, u16), String> {
    let port = free_port();
    // The REAL planner, fed the REAL page: the same call the raise makes, scan-free.
    let plan = llama_server_argv(
        model,
        port,
        FIXTURE_HELP,
        None,
        0,
        4096,
        4,
        None,
        None,
        0,
        4 * 1024 * 1024 * 1024,
        16.0,
        10.0,
        0,
    );
    let mut args = plan.args.clone();
    // The raise tail the real path adds: the per-launch API key file.
    args.push("--api-key-file".to_string());
    args.push(key_path.display().to_string());
    // The mock's stdout and stderr land in a log file: a failure carries the mock's own words
    // instead of silence. The child inherits the handle, so the file stays open for the attempt.
    let log_path = dir.join(format!("mock_log_{attempt}.txt"));
    let log_file = std::fs::File::create(&log_path).map_err(|e| format!("the mock log file: {e}"))?;
    let log_handle = log_file.as_raw_handle() as usize as u64;
    // The real spawn: the job-bound CreateProcessW through the handle-list path, no window.
    let mut job = win::Job::create_engine().map_err(|e| format!("the engine job: {e}"))?;
    let pid = win::spawn_with_handle_list(exe, &args, Some(dir), &[], &[], None, log_handle, log_handle, CREATE_NO_WINDOW, Some(&job))
        .map_err(|e| {
            job.close();
            format!("the spawn: {e}")
        })?;
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if let Ok(mut stream) = TcpStream::connect_timeout(&localhost(port), Duration::from_secs(1)) {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let _ = stream.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            let _ = stream.flush();
            // Read to the end of the exchange: a single read can return only the first segment -
            // the headers - while the body, the part that proves the answer, rides the next one.
            // The mock closes the connection after responding, so EOF ends the read.
            let mut body = String::new();
            let _ = stream.read_to_string(&mut body);
            if body.contains("200 OK") && body.contains("\"ok\"") {
                assert!(
                    body.contains("mock_llama_server"),
                    "the health body comes from the mock, not from a stranger on the port: {body}"
                );
                return Ok((pid, job, port));
            }
        }
        if !win::process_alive(pid) {
            job.close();
            return Err(format!(
                "the mock exited before serving /health on port {port} - its log said: {}",
                std::fs::read_to_string(&log_path).unwrap_or_else(|_| String::from("(the log could not be read)"))
            ));
        }
        if Instant::now() >= deadline {
            job.close();
            return Err(format!(
                "the mock never answered /health on port {port} (pid {pid}) - its log said: {}",
                std::fs::read_to_string(&log_path).unwrap_or_else(|_| String::from("(the log could not be read)"))
            ));
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}

#[test]
fn the_full_raise_pipeline_runs_against_the_mock_engine() {
    let exe = mock_exe();
    let dir = std::env::temp_dir().join(format!("unstrata-mock-pipeline-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the temp folder creates");
    let model = dir.join("dummy.gguf");
    std::fs::write(&model, b"GGUF").expect("the dummy weights write");
    let key_path = dir.join("api_key.txt");
    std::fs::write(&key_path, b"test-key").expect("the key file writes");
    // One retry with a fresh port absorbs a first-launch hold or a stolen ephemeral port; a
    // double failure is a real pipeline fault and carries both logs.
    let (pid, mut job, port) = match raise_once(&exe, &dir, &model, &key_path, 1) {
        Ok(v) => v,
        Err(first) => match raise_once(&exe, &dir, &model, &key_path, 2) {
            Ok(v) => v,
            Err(second) => panic!("the pipeline never came up - first attempt: {first}; retry: {second}"),
        },
    };
    // The job membership is real from the first instruction.
    assert_eq!(win::child_in_job(pid), Some(true), "the mock is a job member from its first instruction");
    // SSE streams realistic chunks over a second real connection.
    let mut stream = TcpStream::connect(localhost(port)).expect("the chat connection");
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let body = "{\"model\":\"mock-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    write!(
        stream,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
    .expect("the chat request writes");
    let _ = stream.flush();
    let mut sse = String::new();
    stream.read_to_string(&mut sse).expect("the SSE stream reads to its end");
    assert!(
        sse.contains("200 OK") && sse.contains("text/event-stream"),
        "the reply is an SSE stream: {}",
        sse.chars().take(120).collect::<String>()
    );
    assert!(sse.contains("reasoning_content"), "a reasoning chunk rides the stream");
    assert!(sse.contains("tool_calls"), "a tool-call chunk rides the stream");
    assert!(sse.contains("\"timings\""), "the timings chunk rides the stream");
    assert!(sse.contains("data: [DONE]"), "the stream ends with the sentinel");
    // Clean teardown: closing the job handle ends the whole tree, kill-on-close and all.
    job.close();
    let deadline = Instant::now() + Duration::from_secs(15);
    while win::process_alive(pid) {
        assert!(Instant::now() < deadline, "the job close never ended the mock (pid {pid})");
        std::thread::sleep(Duration::from_millis(100));
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn the_mock_refuses_what_the_real_server_refuses() {
    // The same three doors the real binary slams: a share outside the page's 0 to 1 contract, a
    // flag the vocabulary never heard of, and a -m file that is not on disk. Each exits 1 with a
    // stderr sentence naming the fault.
    let exe = mock_exe();
    let cases: Vec<(Vec<String>, &str)> = vec![
        (vec!["--moe-cache-cpu-share".to_string(), "50".to_string()], "0 to 1"),
        (vec!["--not-a-real-flag".to_string()], "unknown flag"),
        (vec!["-m".to_string(), "C:/no/such/model.gguf".to_string()], "not found"),
    ];
    for (args, expect) in cases {
        let out = std::process::Command::new(&exe).args(&args).output().expect("the mock runs");
        assert_eq!(out.status.code(), Some(1), "the mock exits 1 on: {}", args.join(" "));
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(err.to_lowercase().contains(expect), "the stderr names the fault ({expect}): {err}");
    }
}

/// Stage 9.9: the slot cache doors, end to end against the mock engine. The mock is raised with
/// the real planner's argv plus `--slot-save-path`, then the save and restore actions are driven
/// over raw TCP exactly as the host's slot cache drives them: a flat basename in the JSON body,
/// the answer read to the end of the exchange. A hostile name is refused by the door itself.
#[test]
fn the_slot_cache_save_and_restore_run_against_the_mock_engine() {
    let exe = mock_exe();
    let dir = std::env::temp_dir().join(format!("unstrata-slot-pipeline-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the temp folder creates");
    let model = dir.join("dummy.gguf");
    std::fs::write(&model, b"GGUF").expect("the dummy weights write");
    let cache = dir.join("slot_cache");
    let port = free_port();
    // The real planner's argv against the real page, plus the slot cache folder: the same tail the
    // production raise adds, so the mock proves it accepts the flag the host would hand it.
    let mut plan = llama_server_argv(
        &model,
        port,
        FIXTURE_HELP,
        None,
        0,
        4096,
        4,
        None,
        None,
        0,
        4 * 1024 * 1024 * 1024,
        16.0,
        10.0,
        0,
    );
    plan.args.push("--slot-save-path".to_string());
    plan.args.push(cache.display().to_string());
    let mut child = std::process::Command::new(&exe)
        .args(&plan.args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("the mock spawns");
    // The health poll names a dead child fast, exactly as the pipeline test above does.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Ok(mut stream) = TcpStream::connect_timeout(&localhost(port), Duration::from_secs(1)) {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let _ = stream.write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            let _ = stream.flush();
            let mut body = String::new();
            let _ = stream.read_to_string(&mut body);
            if body.contains("200 OK") && body.contains("\"ok\"") {
                break;
            }
        }
        if let Some(status) = child.try_wait().expect("the mock status can be read") {
            let mut stderr = String::new();
            if let Some(mut handle) = child.stderr.take() {
                let _ = handle.read_to_string(&mut stderr);
            }
            panic!("the mock exited before serving /health on port {port} ({status}): {stderr}");
        }
        assert!(Instant::now() < deadline, "the mock never answered /health on port {port}");
        std::thread::sleep(Duration::from_millis(150));
    }
    // The save door: a flat basename lands in the folder the launch named.
    let name = "abc123-4096-q8_0-q8_0-chat-1.bin";
    let body = format!("{{\"filename\":\"{name}\"}}");
    let mut stream = TcpStream::connect(localhost(port)).expect("the slot door answers");
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    write!(
        stream,
        "POST /slots/0?action=save HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
    .expect("the save request writes");
    let _ = stream.flush();
    let mut saved = String::new();
    stream.read_to_string(&mut saved).expect("the save answer reads");
    assert!(saved.contains("200 OK"), "the save door answers 200: {saved}");
    assert!(cache.join(name).is_file(), "the snapshot landed in the folder the launch named");
    // The restore door reads the same name back.
    let mut stream = TcpStream::connect(localhost(port)).expect("the slot door answers again");
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    write!(
        stream,
        "POST /slots/0?action=restore HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    )
    .expect("the restore request writes");
    let _ = stream.flush();
    let mut restored = String::new();
    stream.read_to_string(&mut restored).expect("the restore answer reads");
    assert!(restored.contains("200 OK"), "the restore door answers 200: {restored}");
    // A hostile name never reaches the folder: the door refuses it exactly as the host refuses it.
    let hostile = "{\"filename\":\"../escape.bin\"}";
    let mut stream = TcpStream::connect(localhost(port)).expect("the slot door answers");
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    write!(
        stream,
        "POST /slots/0?action=save HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        hostile.len(),
        hostile
    )
    .expect("the hostile request writes");
    let _ = stream.flush();
    let mut refused = String::new();
    stream.read_to_string(&mut refused).expect("the refusal reads");
    assert!(refused.contains("400"), "the door refuses a name that climbs: {refused}");
    assert!(!dir.join("escape.bin").exists(), "nothing escaped the folder");
    let _ = child.kill();
    let _ = child.wait();
    std::fs::remove_dir_all(&dir).ok();
}

/// Stage 9.8: the chat-triggered weight load, end to end against the mock engine. The service comes
/// up weightless, the chat ask finds it idle, pages the weights in through the full gated raise, and
/// the prompt streams - never the engine's bare "no model loaded". `chat_stream` IS the POST
/// /api/chat handler, so this drives the real path: the real spawn, the real job, the real port.
/// A raw chat ask to the engine on `port`, read to the end of the response. Raw TCP on purpose: it
/// proves what the engine itself answers, independent of the app's proxy conversion, exactly the
/// way the pipeline test above reads the mock.
fn raw_chat_post(port: u16) -> String {
    let mut stream = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).expect("the engine port answers");
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let body = r#"{"model":"mock-model","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    stream.write_all(req.as_bytes()).expect("the ask writes");
    let _ = stream.flush();
    let mut out = String::new();
    let _ = stream.read_to_string(&mut out);
    out
}

/// Stage 9.8: the chat-triggered weight load, end to end against the mock engine. The service comes
/// up weightless and refuses a chat ask the bare way; the chat ask (the /api/chat handler itself)
/// finds it idle, pages the weights in through the full gated raise, and the tree that now holds the
/// port streams - never the refusal. The load is proved at the state level (weightsLoaded, the
/// service gone) and the streaming at the socket level (raw TCP), so the proof does not lean on the
/// app's proxy conversion of the answer.
#[tokio::test]
async fn a_chat_ask_on_the_idle_service_pages_the_weights_in_and_streams() {
    // The engine port is a process-wide slot, and this test raises a real tree onto it: it joins the
    // port-slot queue every other engine test joins, so it runs alone while it holds the slot and
    // never binds the port out from under a test that probes it. The guard also releases any stale
    // port claim, so the raise below claims a fresh one.
    let _port_slot = super::PortSlotGuard::acquire();
    let exe = mock_exe();
    let dir = std::env::temp_dir().join(format!("unstrata-lazy-load-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let exe_dir = dir.join("exe");
    let data_dir = dir.join("data");
    std::fs::create_dir_all(exe_dir.join("engine")).expect("the engine folder");
    std::fs::create_dir_all(&data_dir).expect("the data folder");
    // The mock stands in for the engine under the name the kind decision reads.
    std::fs::copy(&exe, exe_dir.join("engine").join("llama-server.exe")).expect("the mock engine");
    // The dummy weights the run config names. The mock never reads them; the config names them so
    // the service decision (autoLoad off) and the chat-triggered load both have a file to point at.
    let model = dir.join("dummy.gguf");
    std::fs::write(&model, b"GGUF").expect("the dummy weights");
    // The run config: a named model, autoLoad off - so the service comes up weightless.
    let cfg = serde_json::json!({
        "engineMode": "embedded",
        "model_path": model.display().to_string(),
        "autoLoad": false,
        "args": []
    });
    std::fs::write(data_dir.join(super::RUN_CONFIG_FILE), cfg.to_string()).expect("the run config");
    // The launch path intentionally never probes. This isolated fixture performs the same explicit
    // POST-probe operation directly so its legacy mock binary has an exact cached capability page.
    let probe = super::packs::probe_pack(&data_dir, &exe_dir, "llama-cpp-cuda", None).expect("explicit mock capability probe");
    assert_eq!(probe["ok"], true, "the mock capability probe answers: {probe}");

    // The mock never pages a weight byte, so the RAM floor the real weights raise is charged for is
    // not this test's subject - the chat-triggered load mechanism is. Forcing past the guard makes
    // the test deterministic on any machine regardless of its transient free RAM, and every guard
    // assertion in the suite tolerates the forced pass (they accept an empty refusal), so the force
    // never breaks a parallel test. The seam is the app's own: start_guard and load_guard both read
    // UNSTRATA_V2_START_FORCE.
    std::env::set_var("UNSTRATA_V2_START_FORCE", "1");

    let state = Arc::new(crate::AppState::new(exe_dir, data_dir.clone()));
    // The service raise: weightless standby, exactly what auto-start or the Service Start button
    // produces. The port answers, so the watch task's confirmation is recorded here by hand.
    let running = super::start_with_model(&state.exe_dir, &state.data_dir, None).expect("the service raises");
    let service_pid = running.pid;
    assert!(running.lazy, "the service comes up weightless");
    crate::api::adopt_running(&state, running);
    state.mark_engine_up(true);
    assert!(crate::api::prompt::our_engine_up(&state), "the service is up");
    assert!(crate::api::prompt::idle_service_up(&state), "and it is the idle weightless service");
    let loadable = crate::api::prompt::loadable_model(&state).expect("the config's model is the one a chat ask pages in");
    assert!(loadable.ends_with("dummy.gguf"), "the loadable model is the config's file: {loadable}");

    // The weightless service refuses a chat ask the bare way - the exact answer a broken Stage 9.8
    // would surface to the person. Proved against the live service before the load.
    let service_reply = raw_chat_post(super::engine_port());
    assert!(
        service_reply.contains("no model loaded"),
        "the idle service refuses the bare way before any load: {service_reply}"
    );

    // The chat ask: the /api/chat handler itself, on the idle service. It pages the weights in.
    let body = hyper::body::Bytes::from(r#"{"model":"mock-model","messages":[{"role":"user","content":"hi"}],"stream":true}"#);
    let resp = crate::api::prompt::chat_stream(&state, body).await;
    let collected = resp.into_body().collect().await.expect("the stream reads to its end");
    let text = String::from_utf8_lossy(&collected.to_bytes()).into_owned();

    // The bare refusal never reached the person: the idle branch took the directed raise, not the
    // forward-into-the-service path that would have carried the service's "no model loaded".
    assert!(!text.contains("no model loaded"), "the ask never hit the engine's bare refusal: {text}");
    // The directed raise happened: the slot carries the weights tree and the service is gone.
    let slot = state.engine_running.lock().unwrap_or_else(|p| p.into_inner());
    let now = slot.as_ref().expect("a tree occupies the slot");
    assert!(!now.lazy && now.weights, "weightsLoaded became true - the host's fact about this tree");
    drop(slot);
    assert!(!crate::win::process_alive(service_pid), "the weightless service was ended to free the port");

    // The tree that now holds the port streams the answer: a raw ask gets the tokens, not the
    // refusal. Raw TCP keeps this proof independent of the app's proxy conversion of the answer.
    let weights_reply = raw_chat_post(super::engine_port());
    assert!(!weights_reply.contains("no model loaded"), "the weights tree streams; it does not refuse: {weights_reply}");
    assert!(
        weights_reply.contains("Hello from the mock engine") || weights_reply.contains("reasoning_content"),
        "the mock's tokens ride the weights tree: {weights_reply}"
    );

    // Best-effort cleanup: end whatever tree the test raised so the port is not held past the run.
    let mut slot = state.engine_running.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(mut running) = slot.take() {
        super::stop(&mut running);
    }
    drop(slot);
    let _ = std::fs::remove_dir_all(&dir);
    std::env::remove_var("UNSTRATA_V2_START_FORCE");
}