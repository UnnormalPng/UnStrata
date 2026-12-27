//! Runtime tests for the StreamGate cut semantics and the slot-0 ownership contract (Fix 3).
//!
//! Every test here drives real futures: the mock engine is an in-test `TcpListener` on a
//! throwaway loopback port, and the chat bodies are polled frame by frame exactly as the
//! window's reader drives them. There are no source-substring assertions and no spawned
//! engines: the auto-raise path is met with a run status that reports the tree as already
//! starting, so `initiate_raise` joins instead of raising, and the mock port answers in its
//! place.
//!
//! Lock discipline, one fixed order everywhere:
//! 1. `ENGINE_GLOBALS_TEST_LOCK` - a tokio lock - serializes every test in this file that reads
//!    or writes the slot owner, the claim sequence or the load generation. It is a tokio lock on
//!    purpose: those tests await while holding it, and a std guard never crosses an await here.
//! 2. `PortSlotGuard` - the process-wide port-slot queue every engine test joins - is held for
//!    the whole body of any test that swaps the engine port, exactly as the mock-pipeline test
//!    holds it. Its Drop stands the slot back down on both ends, so no test ever observes
//!    another test's port claim.
//! 3. The external-base window is cleared under the shared std lock and its guard is retained for
//!    the caller's work, including stream polling. A parallel external-base test therefore cannot
//!    change the target while a request or trial is in flight.

use super::*;
use super::prompt::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Serializes every test in this file that reads or writes the slot owner, the claim sequence or
/// the load generation. A tokio lock on purpose: the tests await while holding it.
static ENGINE_GLOBALS_TEST_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

/// Take the globals lock. The tests in this file are serialized one against another; the order is
/// always this lock first, then the port-slot guard.
async fn lock_engine_globals() -> tokio::sync::MutexGuard<'static, ()> {
    ENGINE_GLOBALS_TEST_LOCK.lock().await
}

/// Clear the external base and return the shared lock guard. Keeping that guard alive for the
/// caller's work prevents a parallel external-base test from changing the target mid-stream.
fn clear_external_base_window() -> std::sync::MutexGuard<'static, ()> {
    let guard = crate::api::tests::lock_external_base_test();
    set_external_base(None);
    guard
}

// ---------- the temp folders, removed on drop so a failed assertion leaves nothing behind ----------

/// A temp release folder for one test: the state is isolated, and the folder is removed when the
/// test ends, on panic unwinding included.
struct TestFolder {
    dir: std::path::PathBuf,
    state: Arc<AppState>,
}

impl TestFolder {
    fn new(tag: &str) -> TestFolder {
        let dir = std::env::temp_dir().join(format!("unstrata-stream-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("data")).expect("the temp folder is made");
        let state = Arc::new(AppState::new(dir.clone(), dir.join("data")));
        TestFolder { dir, state }
    }

    /// The auto-stream path refuses an unrelated listener. Model the mock as a managed launch
    /// owned by this test process, so the real liveness and listener-ownership checks still run.
    fn install_mock_running(&self) {
        let mut running = crate::engine::running_for_test(&self.state.data_dir);
        running.pid = std::process::id();
        running.launcher = String::from("mock");
        *self.state.engine_running.lock().unwrap_or_else(|p| p.into_inner()) = Some(running);
    }
}

impl Drop for TestFolder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A temp release folder with a fake weights file and the run config that names it, so the
/// slot-cache key machinery fingerprints real bytes. Removed on drop, unwinding included.
struct SlotSandbox {
    dir: std::path::PathBuf,
    state: Arc<AppState>,
    #[allow(dead_code)]
    weights: std::path::PathBuf,
}

impl SlotSandbox {
    fn new(tag: &str) -> SlotSandbox {
        let dir = std::env::temp_dir().join(format!("unstrata-slot-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("data")).expect("the temp folder is made");
        let weights = dir.join("weights-fake.gguf");
        std::fs::write(&weights, vec![7u8; 8192]).expect("the fake weights are written");
        // The run config: an args array (so the door accepts it) and the named weights file. The
        // slot-cache key reads the context and cache types from it, and the fingerprint samples it.
        let cfg = serde_json::json!({
            "engineMode": "embedded",
            "model_path": weights.display().to_string(),
            "args": []
        });
        std::fs::write(dir.join("data").join(crate::engine::RUN_CONFIG_FILE), cfg.to_string()).expect("the run config");
        let state = Arc::new(AppState::new(dir.clone(), dir.join("data")));
        let sandbox = SlotSandbox { dir, state, weights };
        sandbox.install_snapshot_config();
        sandbox
    }

    /// Install the same effective launch identity the real raise captures. The snapshot API
    /// deliberately does not re-read a raw run config during a turn.
    fn install_snapshot_config(&self) {
        let fingerprint = crate::engine::slot_cache::model_fingerprint(&self.weights);
        let model_sha = crate::engine::slot_cache::launched_model_fingerprint_from_fingerprint(
            &fingerprint,
            "slot-sandbox",
        );
        crate::engine::slot_cache::set_launched_snapshot_config(
            crate::engine::slot_cache::LaunchedSnapshotConfig {
                model_sha,
                context: 4096,
                cache_type_k: String::from("f16"),
                cache_type_v: String::from("f16"),
                flash_attn: String::from("off"),
                binary_sha256: String::new(),
                model_arch: String::new(),
                model_fingerprint: fingerprint,
            },
        );
    }
}

impl Drop for SlotSandbox {
    fn drop(&mut self) {
        crate::engine::slot_cache::reset_slot_state_for_tests();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

// ---------- the mock engine ----------

/// What the mock engine's chat door does once the socket answers.
#[derive(Clone)]
enum ChatScript {
    /// One delta, then the engine's own [DONE], then close: a clean completion.
    Complete,
    /// Deltas spaced apart, then [DONE], then close: the poll parks between the chunks.
    Spaced,
    /// One chunk, then silence with the socket held open: the silent upstream.
    Hold,
}

/// What the mock engine's slot doors answer.
#[derive(Clone)]
enum SlotScript {
    /// The slot doors answer success.
    Ok,
    /// The slot doors answer an error.
    Fail,
    /// Answer the save only after this long: the bounded save must time out first.
    SlowSave(std::time::Duration),
}

/// A mock engine on a throwaway loopback port: the chat door streams SSE per its script, the
/// health door answers, and the slot doors record every filename they are asked about.
struct MockEngine {
    port: u16,
    log: Arc<std::sync::Mutex<Vec<String>>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
}

impl MockEngine {
    /// Every request the mock saw, in order.
    fn requests(&self) -> Vec<String> {
        self.log.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Whether any recorded request carries the given needle.
    fn saw(&self, needle: &str) -> bool {
        self.requests().iter().any(|r| r.contains(needle))
    }
}

impl Drop for MockEngine {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Spawn the mock engine. The listener accepts until dropped; every connection is served on its
/// own task, so a held socket (the Hold script) never blocks the next trial's connection.
async fn spawn_mock_engine(chat: ChatScript, slot: SlotScript) -> MockEngine {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a throwaway loopback port binds");
    let port = listener.local_addr().expect("the mock engine has an address").port();
    let log: Arc<std::sync::Mutex<Vec<String>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let task_log = log.clone();
    let task_stop = stop.clone();
    tokio::spawn(async move {
        loop {
            if task_stop.load(Ordering::Relaxed) {
                break;
            }
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let log = task_log.clone();
            let chat = chat.clone();
            let slot = slot.clone();
            tokio::spawn(async move {
                serve_connection(&mut socket, &log, chat, slot).await;
            });
        }
    });
    MockEngine { port, log, stop }
}

/// One mock connection: read the request head and its body, record it, and answer per the
/// scripts. The chat door streams SSE; the slot doors answer and record the filename.
async fn serve_connection(
    socket: &mut tokio::net::TcpStream,
    log: &Arc<std::sync::Mutex<Vec<String>>>,
    chat: ChatScript,
    slot: SlotScript,
) {
    let mut head: Vec<u8> = Vec::new();
    let mut body: Vec<u8> = Vec::new();
    let mut buf = [0u8; 1024];
    let head_text = loop {
        match socket.read(&mut buf).await {
            Ok(0) | Err(_) => return,
            Ok(n) => {
                head.extend_from_slice(&buf[..n]);
                if let Some(pos) = head.windows(4).position(|w| w == b"\r\n\r\n") {
                    // Any bytes past the head separator are already the body's first bytes: the
                    // request head and its body can travel in one segment, and keeping them here
                    // is what stops the body read below from waiting for bytes that already
                    // arrived. Dropping them hangs the client forever.
                    body.extend_from_slice(&head[pos + 4..]);
                    break String::from_utf8_lossy(&head[..pos]).to_string();
                }
                if head.len() > 65_536 {
                    return;
                }
            }
        }
    };
    let mut lines = head_text.lines();
    let request_line = lines.next().unwrap_or_default().to_string();
    let mut parts = request_line.split(' ');
    let method = parts.next().unwrap_or_default().to_string();
    let target = parts.next().unwrap_or_default().to_string();
    let content_length: usize = lines
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.eq_ignore_ascii_case("content-length") {
                v.trim().parse().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    while body.len() < content_length {
        match socket.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let take = n.min(content_length - body.len());
                body.extend_from_slice(&buf[..take]);
            }
        }
    }

    // The chat door, on both spellings the host uses: the raw surface (`/chat/completions`) and
    // the OpenAI-compatible one the engine base appends (`/v1/chat/completions`).
    if target.contains("/chat/completions") {
        {
            let mut guard = log.lock().unwrap_or_else(|p| p.into_inner());
            guard.push(format!("{method} {target}"));
        }
        serve_chat(socket, chat).await;
        return;
    }
    if target.starts_with("/health") {
        {
            let mut guard = log.lock().unwrap_or_else(|p| p.into_inner());
            guard.push(format!("{method} {target}"));
        }
        let _ = short_response(socket, "200 OK", "application/json", b"{\"status\":\"ok\"}").await;
        return;
    }
    if target.starts_with("/slots/0") {
        let filename = serde_json::from_str::<serde_json::Value>(&String::from_utf8_lossy(&body))
            .ok()
            .and_then(|v| v["filename"].as_str().map(str::to_string))
            .unwrap_or_default();
        let action = if target.contains("action=save") { "save" } else { "restore" };
        {
            let mut guard = log.lock().unwrap_or_else(|p| p.into_inner());
            guard.push(format!("{method} {target} filename={filename}"));
        }
        match (action, &slot) {
            ("save", SlotScript::SlowSave(delay)) => {
                // The delay outlives the client's bounded save: the client gives up first, and the
                // write below then fails on a closed socket. The test never waits for this arm.
                tokio::time::sleep(*delay).await;
                let _ = short_response(socket, "200 OK", "application/json", b"{\"ok\":true}").await;
            }
            (_, SlotScript::Fail) => {
                let _ = short_response(socket, "500 Internal Server Error", "application/json", b"{\"error\":\"the slot door refused\"}").await;
            }
            _ => {
                let _ = short_response(socket, "200 OK", "application/json", b"{\"ok\":true}").await;
            }
        }
        return;
    }
    let _ = short_response(socket, "404 Not Found", "application/json", b"{\"error\":\"no such door\"}").await;
}

/// Answer the chat door: SSE frames per the script, with chunked transfer-encoding so the socket
/// can stay open after the last chunk the script allows (Hold) or close on [DONE].
async fn serve_chat(socket: &mut tokio::net::TcpStream, script: ChatScript) {
    let headers = "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\ncache-control: no-store\r\n\r\n";
    if socket.write_all(headers.as_bytes()).await.is_err() {
        return;
    }
    let delta = |text: &str| {
        format!(
            "data: {{\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{text}\"}},\"finish_reason\":null}}]}}\n\n"
        )
    };
    match script {
        ChatScript::Complete => {
            let _ = write_chunk(socket, delta("hello").as_bytes()).await;
            let _ = write_chunk(socket, b"data: [DONE]\n\n").await;
            let _ = end_chunked(socket).await;
            let _ = socket.shutdown().await;
        }
        ChatScript::Spaced => {
            for piece in ["one", "two", "three"] {
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                if write_chunk(socket, delta(piece).as_bytes()).await.is_err() {
                    return;
                }
            }
            let _ = write_chunk(socket, b"data: [DONE]\n\n").await;
            let _ = end_chunked(socket).await;
            let _ = socket.shutdown().await;
        }
        ChatScript::Hold => {
            // One chunk, then the socket stays open: the upstream is silent and the stream parks.
            let _ = write_chunk(socket, delta("first").as_bytes()).await;
            // Hold until the client closes: read-and-discard until EOF.
            let mut hold = [0u8; 256];
            loop {
                match socket.read(&mut hold).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
            }
        }
    }
}

/// One chunked-encoding frame on the wire.
async fn write_chunk(socket: &mut tokio::net::TcpStream, data: &[u8]) -> std::io::Result<()> {
    let header = format!("{:x}\r\n", data.len());
    socket.write_all(header.as_bytes()).await?;
    socket.write_all(data).await?;
    socket.write_all(b"\r\n").await
}

/// The chunked terminator: a zero-length frame, then the end of the body.
async fn end_chunked(socket: &mut tokio::net::TcpStream) -> std::io::Result<()> {
    socket.write_all(b"0\r\n\r\n").await
}

/// A short, complete HTTP answer.
async fn short_response(socket: &mut tokio::net::TcpStream, status: &str, ctype: &str, body: &[u8]) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status}\r\ncontent-type: {ctype}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        body.len()
    );
    socket.write_all(head.as_bytes()).await?;
    socket.write_all(body).await?;
    socket.flush().await?;
    let _ = socket.shutdown().await;
    Ok(())
}

/// One POST to the mock engine's chat door, returned as the raw upstream stream the chat bodies
/// wrap in production: the test drives the same bytes the window's reader would.
async fn reqwest_upstream(port: u16) -> Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>> {
    let client = reqwest::Client::builder().no_proxy().build().expect("the client builds");
    let resp = client
        .post(format!("http://127.0.0.1:{port}/chat/completions"))
        .header("content-type", "application/json")
        .body(r#"{"model":"unstrata","messages":[{"role":"user","content":"hi"}]}"#)
        .send()
        .await
        .expect("the mock engine answers");
    assert!(resp.status().is_success(), "the mock engine answers with a success");
    Box::pin(resp.bytes_stream())
}

/// The chat ask body the auto path carries: a session, a model and one message.
fn chat_bytes(session: &str) -> Bytes {
    Bytes::from(format!(
        r#"{{"model":"unstrata","sessionId":"{session}","messages":[{{"role":"user","content":"hi"}}]}}"#
    ))
}

// ---------- the drive harness ----------

/// What a drive produced: everything the body handed out, whether it reached its end, and how
/// many times the poll found the upstream silent - the park that registers a waker.
struct DriveReport {
    seen: String,
    ended: bool,
    parks: usize,
}

/// Drive a chat body frame by frame, exactly as the window's reader does, bounded by `budget`.
/// `on_frame` sees everything collected so far after every frame and may fire a Stop from inside;
/// the drive ends when the body ends (the end-of-stream of a finished body), when `on_frame`
/// returns true, or when the budget runs out - a hang fails the test, it never freezes cargo test.
async fn drive_chat_body(
    mut body: BoxBody,
    budget: std::time::Duration,
    mut on_frame: impl FnMut(&str) -> bool,
) -> DriveReport {
    let waker = futures::task::noop_waker();
    let deadline = tokio::time::Instant::now() + budget;
    let mut seen = String::new();
    let mut ended = false;
    let mut parks = 0usize;
    while tokio::time::Instant::now() < deadline {
        let mut stop = false;
        let mut pending = false;
        let mut failure = None;
        {
            // The poll context borrows the waker, so it is scoped to the poll alone: nothing it
            // borrows lives across the sleep below, which keeps the drive future Send.
            let mut cx = std::task::Context::from_waker(&waker);
            match body.as_mut().poll_frame(&mut cx) {
                std::task::Poll::Ready(Some(Ok(frame))) => {
                    if let Ok(data) = frame.into_data() {
                        seen.push_str(&String::from_utf8_lossy(&data));
                        stop = on_frame(&seen);
                    }
                }
                std::task::Poll::Ready(None) => ended = true,
                std::task::Poll::Ready(Some(Err(err))) => failure = Some(err.to_string()),
                std::task::Poll::Pending => pending = true,
            }
        }
        if let Some(err) = failure {
            panic!("the chat stream errored: {err}");
        }
        if ended || stop {
            break;
        }
        if pending {
            // The upstream is silent: the stream parked its waker. Re-poll on a short clock so a
            // Stop fired from the test side lands on the next poll, exactly as a wake would.
            parks += 1;
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }
    DriveReport { seen, ended, parks }
}

/// A waker that counts wakes, so a test can prove a parked monitor stream was never woken by a
/// chat cut.
struct CountWaker(Arc<AtomicUsize>);

impl std::task::Wake for CountWaker {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

/// A counting waker and the counter it feeds.
fn counting_waker() -> (std::task::Waker, Arc<AtomicUsize>) {
    let count = Arc::new(AtomicUsize::new(0));
    let waker = std::task::Waker::from(Arc::new(CountWaker(count.clone())));
    (waker, count)
}

/// Poll a condition on a short clock, bounded: true once it holds, false when the budget runs out.
async fn wait_until<F: FnMut() -> bool>(mut cond: F, budget: std::time::Duration) -> bool {
    let deadline = tokio::time::Instant::now() + budget;
    loop {
        if cond() {
            return true;
        }
        if tokio::time::Instant::now() >= deadline {
            return cond();
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
}

// ---------- (a) concurrent chats, session cuts, the global cut, forget_session ----------

/// Two chats run side by side over real sockets: a Stop carrying chat A's session cuts chat A at
/// once, while chat B completes cleanly. Chat A is the FrameBody, chat B the StreamedBody, so
/// both body types carry the per-session cut contract.
#[tokio::test]
async fn two_chats_run_concurrently_and_a_session_stop_cuts_only_its_own() {
    let folder = TestFolder::new("concurrent");
    let state = folder.state.clone();
    let mock_hold = spawn_mock_engine(ChatScript::Hold, SlotScript::Ok).await;
    let mock_done = spawn_mock_engine(ChatScript::Complete, SlotScript::Ok).await;

    let inner_a = reqwest_upstream(mock_hold.port).await;
    let body_a: BoxBody = Box::pin(frame_body_for_test_session(&state, inner_a, "chat-a"));
    let inner_b = reqwest_upstream(mock_done.port).await;
    let body_b: BoxBody = Box::pin(streamed_body_for_test(&state, inner_b, "chat-b"));

    // Chat A is driven alone: its session's Stop fires the moment its first chunk lands, and the
    // drive then runs to the stream's end on the cut.
    let st_a = state.clone();
    let task_a = tokio::spawn(async move {
        let mut fired = false;
        drive_chat_body(body_a, std::time::Duration::from_secs(20), |seen| {
            if !fired && seen.contains("first") {
                st_a.cut_session("chat-a");
                fired = true;
            }
            false
        })
        .await
    });
    // Chat B is driven to its clean completion in parallel: nobody cuts it.
    let task_b = tokio::spawn(async move {
        drive_chat_body(body_b, std::time::Duration::from_secs(20), |_seen| false).await
    });
    let report_a = task_a.await.expect("the chat-a drive finished");
    let report_b = task_b.await.expect("the chat-b drive finished");

    assert!(report_a.seen.contains("\"stopped\":true"), "chat A ended as a user cut: {}", report_a.seen);
    assert!(report_a.ended, "chat A reached its end after the cut");
    assert!(report_b.seen.contains("hello"), "chat B carried the engine's answer: {}", report_b.seen);
    assert!(report_b.seen.contains("data: [DONE]"), "chat B's pass-through carried the engine's [DONE]: {}", report_b.seen);
    assert!(!report_b.seen.contains("\"stopped\":true"), "chat B was never cut: {}", report_b.seen);
    assert!(report_b.ended, "chat B reached its end");
    assert_eq!(state.parked_stream_count(), 0, "both streams drained the parked map");
}

/// An empty sessionId is the global Stop: every live chat stream ends at once, while the monitor
/// feeds - the events and telemetry streams - ride above the cut and are never woken by it.
#[tokio::test]
async fn a_global_stop_cuts_both_chat_streams_and_spares_the_monitor_feeds() {
    let folder = TestFolder::new("global-stop");
    let state = folder.state.clone();
    let mock_a = spawn_mock_engine(ChatScript::Hold, SlotScript::Ok).await;
    let mock_b = spawn_mock_engine(ChatScript::Hold, SlotScript::Ok).await;

    let inner_a = reqwest_upstream(mock_a.port).await;
    let body_a: BoxBody = Box::pin(frame_body_for_test_session(&state, inner_a, "chat-a"));
    let inner_b = reqwest_upstream(mock_b.port).await;
    let body_b: BoxBody = Box::pin(streamed_body_for_test(&state, inner_b, "chat-b"));

    // The monitor ticket, exactly as the events door opens it, parked with a counting waker.
    let monitor = state.open_monitor_stream();
    assert!(monitor.kind == crate::StreamKind::Monitor, "the monitor door opens a monitor ticket");
    let (monitor_waker, monitor_wakes) = counting_waker();
    assert!(state.park_stream(&monitor, &monitor_waker), "the monitor stream parks");

    // Chat A's drive fires the global Stop - the cut the Stop door makes for an empty sessionId -
    // the moment its first chunk lands. Chat B is driven in parallel and ends on the same cut.
    let st = state.clone();
    let task_a = tokio::spawn(async move {
        let mut fired = false;
        drive_chat_body(body_a, std::time::Duration::from_secs(20), |seen| {
            if !fired && seen.contains("first") {
                st.cut_streams();
                fired = true;
            }
            false
        })
        .await
    });
    let task_b = tokio::spawn(async move {
        drive_chat_body(body_b, std::time::Duration::from_secs(20), |_seen| false).await
    });
    let report_a = task_a.await.expect("the chat-a drive finished");
    let report_b = task_b.await.expect("the chat-b drive finished");

    assert!(report_a.seen.contains("\"stopped\":true"), "the global Stop cut chat A: {}", report_a.seen);
    // Chat B is the StreamedBody: its cut frame is the pass-through stop marker, not the FrameBody
    // done frame, so the assertion reads that shape.
    assert!(report_b.seen.contains("\"stop\":true"), "the global Stop cut chat B too: {}", report_b.seen);
    assert!(!state.stream_cut(&monitor), "the monitor feed is never cut by a chat Stop");
    assert_eq!(monitor_wakes.load(Ordering::SeqCst), 0, "the parked monitor was never woken by the chat cut");

    state.unpark_stream(monitor.id);
    assert_eq!(state.parked_stream_count(), 0, "the parked map drained");
}

/// forget_session never prunes a session generation while a live stream still holds that session:
/// the delete door cuts first and forgets second, and the parked stream's baseline must survive
/// the forget. Once the stream is gone, the entry becomes prunable.
#[tokio::test]
async fn forget_session_never_prunes_a_session_a_live_stream_still_holds() {
    let folder = TestFolder::new("forget");
    let state = folder.state.clone();
    let (waker, _wakes) = counting_waker();
    // The stream parks BEFORE the cut: it holds the baseline the generation must not move under.
    let ticket = state.open_stream(Some(String::from("chat-c")));
    assert!(state.park_stream(&ticket, &waker), "the stream parks");
    state.cut_session("chat-c");
    state.forget_session("chat-c");
    assert!(
        state.stream_gate.lock().unwrap_or_else(|p| p.into_inner()).session_epochs.contains_key("chat-c"),
        "a live parked stream holds the session: the generation stays"
    );
    // The stream ends: now the generation is prunable, and the map does not grow without bound.
    state.unpark_stream(ticket.id);
    state.forget_session("chat-c");
    assert!(
        !state.stream_gate.lock().unwrap_or_else(|p| p.into_inner()).session_epochs.contains_key("chat-c"),
        "with no parked stream left, the entry is pruned"
    );
}

// ---------- (b) the silent-upstream races and the spaced completions ----------

/// Fifty trials of the silent-upstream race on the FrameBody: the mock sends one chunk and then
/// holds the socket open, and a Stop fires around that first chunk - even trials cut before the
/// stream parks, odd trials cut after it parked its waker. Every trial must end as a clean user
/// cut, never a hang, and the parked map must drain to zero.
#[tokio::test]
async fn fifty_silent_upstream_trials_end_cleanly_on_the_frame_body() {
    let folder = TestFolder::new("race-frame");
    let state = folder.state.clone();
    for trial in 0..50u32 {
        let mock = spawn_mock_engine(ChatScript::Hold, SlotScript::Ok).await;
        let inner = reqwest_upstream(mock.port).await;
        let body: BoxBody = Box::pin(frame_body_for_test_session(&state, inner, "race"));
        // The Stop fires around the first chunk: immediately for the even trials (the cut lands
        // before the park, on the top-of-poll check), after a short delay for the odd ones (the
        // stream has parked its waker by then, and the cut wakes it).
        let st = state.clone();
        let cutter = tokio::spawn(async move {
            let delay = if trial % 2 == 0 {
                std::time::Duration::from_millis(0)
            } else {
                std::time::Duration::from_millis(40)
            };
            tokio::time::sleep(delay).await;
            st.cut_session("race");
        });
        let report = tokio::time::timeout(
            std::time::Duration::from_secs(20),
            drive_chat_body(body, std::time::Duration::from_secs(18), |_seen| false),
        )
        .await
        .expect("the silent-upstream trial hung");
        cutter.await.expect("the cutter finished");
        assert!(report.seen.contains("\"stopped\":true"), "trial {trial}: the stream ended as a user cut: {}", report.seen);
        assert!(report.ended, "trial {trial}: the stream reached its end");
        assert_eq!(state.parked_stream_count(), 0, "trial {trial} left a parked stream");
        drop(mock);
    }
}

/// The same silent-upstream race on the auto-raise stream: the run status reports a tree that is
/// already starting, so `initiate_raise` joins instead of raising, and the mock port answers in
/// its place. Fifty trials, each bounded, each ending as a clean user cut.
#[tokio::test]
async fn fifty_silent_upstream_trials_end_cleanly_on_the_auto_stream() {
    let _globals = lock_engine_globals().await;
    crate::engine::slot_cache::clear_slot_owner_session();
    // Hold both process-wide windows for the whole trial loop. Releasing the port between trials
    // would let another engine test raise a mock and invalidate this test's managed launch.
    let _external_base_guard = clear_external_base_window();
    let _port_slot = crate::engine::PortSlotGuard::acquire();
    let folder = TestFolder::new("race-auto");
    let state = folder.state.clone();
    // The join path: a tree that reports itself starting needs no raise, so no engine is spawned.
    {
        let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
        status.phase = "Starting";
        status.pid = 0;
        status.launcher = String::new();
    }
    folder.install_mock_running();
    for trial in 0..50u32 {
        let mock = spawn_mock_engine(ChatScript::Hold, SlotScript::Ok).await;
        let mut report = None;
        for _attempt in 0..3 {
            // The whole-loop guards keep the external base and port claim stable across attempts.
            // The mock's request log below still proves whether the ask landed; a lost attempt
            // simply retries with the same isolated windows.
            crate::engine::set_engine_port_for_tests(mock.port);
            let body = chat_stream_auto(&state, chat_bytes("auto"), None, Some(String::from("auto"))).await.into_body();
            let st = state.clone();
            // The cut fires around the ask's dispatch: the cutter first waits for the mock to
            // record the POST - that guarantees the ask really left for the engine instead of
            // being cut before it ever dispatched - and the delay then lands the Stop around the
            // first chunk: immediately for the even trials (the cut lands while the stream is
            // still waiting on the upstream), after a short delay for the odd ones (the silent
            // upstream has parked the stream's waker by then).
            let cutter_log = mock.log.clone();
            let cutter = tokio::spawn(async move {
                let landed = wait_until(
                    move || {
                        let guard = cutter_log.lock().unwrap_or_else(|p| p.into_inner());
                        guard.iter().any(|r| r.contains("/chat/completions"))
                    },
                    std::time::Duration::from_secs(10),
                )
                .await;
                if !landed {
                    // The ask never left: nothing to cut. The attempt's own request-log check
                    // below reads the same fact and retries the trial.
                    return;
                }
                let delay = if trial % 2 == 0 {
                    std::time::Duration::from_millis(0)
                } else {
                    std::time::Duration::from_millis(40)
                };
                tokio::time::sleep(delay).await;
                st.cut_session("auto");
            });
            let outcome = tokio::time::timeout(
                std::time::Duration::from_secs(20),
                drive_chat_body(body, std::time::Duration::from_secs(18), |_seen| false),
            )
            .await;
            cutter.await.expect("the cutter finished");
            if mock.saw("/chat/completions") {
                report = Some(outcome.expect("the auto trial hung"));
                break;
            }
            // The ask never reached this mock: a parallel test owned the base for this attempt.
        }
        let report = report.expect("every attempt lost the base window to a parallel external-base test");
        assert!(report.seen.contains("\"stopped\":true"), "trial {trial}: the auto stream ended as a user cut: {}", report.seen);
        assert!(report.ended, "trial {trial}: the auto stream reached its end");
        assert_eq!(state.parked_stream_count(), 0, "trial {trial} left a parked stream");
        drop(mock);
    }
    crate::engine::slot_cache::clear_slot_owner_session();
}

/// Fifty clean completions with slightly spaced chunks, half the trials on the FrameBody and half
/// on the StreamedBody: the spacing forces the poll to find the upstream silent between chunks -
/// the park that registers a waker - and every stream must finish carrying every delta.
#[tokio::test]
async fn fifty_spaced_completions_finish_cleanly_across_both_body_types() {
    let folder = TestFolder::new("spaced");
    let state = folder.state.clone();
    for trial in 0..50u32 {
        let use_frame_body = trial % 2 == 0;
        let mock = spawn_mock_engine(ChatScript::Spaced, SlotScript::Ok).await;
        let inner = reqwest_upstream(mock.port).await;
        let body: BoxBody = if use_frame_body {
            Box::pin(frame_body_for_test_session(&state, inner, "spaced"))
        } else {
            Box::pin(streamed_body_for_test(&state, inner, "spaced"))
        };
        let report = tokio::time::timeout(
            std::time::Duration::from_secs(20),
            drive_chat_body(body, std::time::Duration::from_secs(18), |_seen| false),
        )
        .await
        .expect("the spaced trial hung");
        assert!(report.ended, "trial {trial}: the stream reached its end");
        assert!(report.parks > 0, "trial {trial}: the spacing forced a silent poll, so the waker was registered");
        for piece in ["one", "two", "three"] {
            assert!(report.seen.contains(piece), "trial {trial}: the {piece} delta arrived: {}", report.seen);
        }
        if use_frame_body {
            assert!(report.seen.contains("\"type\":\"done\""), "trial {trial}: the FrameBody closed on the done frame: {}", report.seen);
        } else {
            assert!(report.seen.contains("data: [DONE]"), "trial {trial}: the pass-through carried the engine's [DONE]: {}", report.seen);
        }
        assert!(!report.seen.contains("\"stopped\":true"), "trial {trial}: a clean completion is never a cut: {}", report.seen);
        assert_eq!(state.parked_stream_count(), 0, "trial {trial} left a parked stream");
        drop(mock);
    }
}

// ---------- (c) the unrelated-session Stop on the auto path ----------

/// Stopping chat B never aborts chat A's auto-proxy stream: both runs go through the auto path,
/// only B's session is cut, and A completes cleanly while B ends as a user cut.
#[tokio::test]
async fn stopping_one_chat_never_aborts_another_chats_auto_stream() {
    let _globals = lock_engine_globals().await;
    // The lock order is fixed everywhere: the external base first, then the port-slot queue;
    // both guards stay alive for the caller's work, so no two tests invert against each other.
    let _external_base_guard = clear_external_base_window();
    let _port_slot = crate::engine::PortSlotGuard::acquire();
    crate::engine::slot_cache::clear_slot_owner_session();
    let folder = TestFolder::new("auto-unrelated");
    let state = folder.state.clone();
    {
        let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
        status.phase = "Starting";
        status.pid = 0;
        status.launcher = String::new();
    }
    folder.install_mock_running();
    // Chat B runs on the hold mock (one chunk, then silence), chat A on the completing mock. B is
    // constructed and driven first, so its dispatch is pinned to the hold mock before the port
    // moves to the completing mock for A.
    let mock_hold = spawn_mock_engine(ChatScript::Hold, SlotScript::Ok).await;
    crate::engine::set_engine_port_for_tests(mock_hold.port);
    let body_b = chat_stream_auto(&state, chat_bytes("auto-b"), None, Some(String::from("auto-b"))).await.into_body();
    let st_b = state.clone();
    let task_b = tokio::spawn(async move {
        let mut fired = false;
        drive_chat_body(body_b, std::time::Duration::from_secs(30), |seen| {
            if !fired && seen.contains("first") {
                // Only B's session is cut. A is a different session and must never be reached.
                st_b.cut_session("auto-b");
                fired = true;
            }
            false
        })
        .await
    });
    assert!(
        wait_until(|| mock_hold.saw("/chat/completions"), std::time::Duration::from_secs(10)).await,
        "chat B's ask reached the hold mock"
    );
    // Now the port names the completing mock for chat A's dispatch.
    let mock_done = spawn_mock_engine(ChatScript::Complete, SlotScript::Ok).await;
    crate::engine::set_engine_port_for_tests(mock_done.port);
    let body_a = chat_stream_auto(&state, chat_bytes("auto-a"), None, Some(String::from("auto-a"))).await.into_body();
    let report_a = tokio::time::timeout(
        std::time::Duration::from_secs(20),
        drive_chat_body(body_a, std::time::Duration::from_secs(18), |_seen| false),
    )
    .await
    .expect("the chat-a drive hung");
    let report_b = task_b.await.expect("the chat-b drive finished");

    assert!(report_b.seen.contains("\"stopped\":true"), "chat B ended as the user cut it: {}", report_b.seen);
    assert!(report_b.ended, "chat B reached its end");
    assert!(report_a.seen.contains("hello"), "chat A carried the engine's answer: {}", report_a.seen);
    assert!(!report_a.seen.contains("\"stopped\":true"), "the unrelated Stop never touched chat A: {}", report_a.seen);
    assert!(report_a.ended, "chat A reached its end");
    assert!(mock_done.saw("/chat/completions"), "chat A's ask reached the completing mock");
    assert_eq!(state.parked_stream_count(), 0, "both streams drained the parked map");
    crate::engine::slot_cache::clear_slot_owner_session();
}

// ---------- (d) the slot-0 ownership contract ----------

/// Saving or renaming a chat in storage says nothing about which conversation occupies the
/// engine's slot 0: a storage save of chat B never re-keys the snapshot that chat A owns.
#[tokio::test]
async fn saving_a_chat_in_storage_never_rekeys_the_slot_owner() {
    let _globals = lock_engine_globals().await;
    // The lock order is fixed everywhere: the external base first, then the port-slot queue;
    // both guards stay alive for the caller's work, so no two tests invert against each other.
    let _external_base_guard = clear_external_base_window();
    let _port_slot = crate::engine::PortSlotGuard::acquire();
    let sandbox = SlotSandbox::new("storage");
    let state = sandbox.state.clone();
    let frame0 = frame0_fingerprint(&state);
    crate::engine::slot_cache::clear_slot_owner_session();
    crate::engine::slot_cache::set_slot_owner("chat-a", &frame0);
    let key_before = crate::engine::slot_snapshot_name(&state.exe_dir, &state.data_dir, &frame0)
        .expect("the owner keys a snapshot");
    assert!(key_before.contains("chat-a"), "the key carries the owning session: {key_before}");

    // Chat B is saved in storage - a different conversation entirely.
    let body = serde_json::json!({
        "id": "chat-b",
        "title": "Another chat",
        "messages": [
            { "role": "user", "content": "hello" },
            { "role": "assistant", "content": "hi there" }
        ]
    });
    let reply = crate::compat::save_session(body, &state);
    let (_, status) = match reply {
        crate::compat::Reply::Json(_value, status) => ((), status),
        _ => panic!("the storage save answers with a JSON reply"),
    };
    assert!(status.is_success(), "the storage save succeeds: {status}");
    assert_eq!(
        crate::engine::slot_cache::slot_owner_session().as_deref(),
        Some("chat-a"),
        "a storage save of another chat never re-keys the owner"
    );
    let key_after = crate::engine::slot_snapshot_name(&state.exe_dir, &state.data_dir, &frame0)
        .expect("the owner still keys a snapshot");
    assert_eq!(key_before, key_after, "the snapshot key is unchanged by the storage save");
    crate::engine::slot_cache::clear_slot_owner_session();
}

/// Switching from chat A to chat B: the claim saves the previous owner's KV under A's own key and
/// only then hands ownership over - and the save is inside the claim's await, so when the claim
/// returns the save has already landed and B's prompt can safely reach slot 0.
#[tokio::test]
async fn switching_sessions_saves_the_previous_owner_under_its_own_key() {
    let _globals = lock_engine_globals().await;
    // The lock order is fixed everywhere: the external base first, then the port-slot queue;
    // both guards stay alive for the caller's work, so no two tests invert against each other.
    let _external_base_guard = clear_external_base_window();
    let _port_slot = crate::engine::PortSlotGuard::acquire();
    let sandbox = SlotSandbox::new("transfer");
    let state = sandbox.state.clone();
    let mock = spawn_mock_engine(ChatScript::Complete, SlotScript::Ok).await;
    crate::engine::set_engine_port_for_tests(mock.port);
    let frame0 = frame0_fingerprint(&state);
    crate::engine::slot_cache::clear_slot_owner_session();
    crate::engine::slot_cache::set_slot_owner("chat-a", &frame0);
    let expected = crate::engine::slot_snapshot_name(&state.exe_dir, &state.data_dir, &frame0)
        .expect("the owner keys a snapshot");

    // Chat B's turn dispatches: the claim runs to completion before any prompt leaves for the
    // engine, so the mock must already hold the save when the await below resolves.
    crate::engine::claim_slot_owner(&state.exe_dir, &state.data_dir, &frame0, Some("chat-b")).await;
    let requests = mock.requests();
    let save = requests.iter().find(|r| r.contains("action=save")).expect("the transfer saved the previous owner");
    assert!(save.contains(&expected), "the save carried A's snapshot key: {save}");
    assert_eq!(
        crate::engine::slot_cache::slot_owner_session().as_deref(),
        Some("chat-b"),
        "ownership handed to B inside the claim"
    );
    crate::engine::slot_cache::clear_slot_owner_session();
}

/// A failing save never blocks the switching chat: the claim returns promptly - well inside the
/// bounded ceiling - and ownership still hands over.
#[tokio::test]
async fn a_failing_save_never_blocks_the_switching_chat() {
    let _globals = lock_engine_globals().await;
    // The lock order is fixed everywhere: the external base first, then the port-slot queue;
    // both guards stay alive for the caller's work, so no two tests invert against each other.
    let _external_base_guard = clear_external_base_window();
    let _port_slot = crate::engine::PortSlotGuard::acquire();
    let sandbox = SlotSandbox::new("save-fail");
    let state = sandbox.state.clone();
    let mock = spawn_mock_engine(ChatScript::Complete, SlotScript::Fail).await;
    crate::engine::set_engine_port_for_tests(mock.port);
    let frame0 = frame0_fingerprint(&state);
    crate::engine::slot_cache::clear_slot_owner_session();
    crate::engine::slot_cache::set_slot_owner("chat-a", &frame0);

    let started = std::time::Instant::now();
    let outcome = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        crate::engine::claim_slot_owner(&state.exe_dir, &state.data_dir, &frame0, Some("chat-b")),
    )
    .await;
    let elapsed = started.elapsed();
    outcome.expect("a failing save must not block the switching chat");
    assert!(elapsed < std::time::Duration::from_secs(4), "the failing save returned promptly: {elapsed:?}");
    assert!(mock.saw("action=save"), "the save was attempted");
    assert_eq!(
        crate::engine::slot_cache::slot_owner_session().as_deref(),
        Some("chat-b"),
        "ownership still hands to B after the failed save"
    );
    crate::engine::slot_cache::clear_slot_owner_session();
}

/// A save that hangs past the bounded ceiling: the claim gives up on the save at the ceiling and
/// the switching chat proceeds - ownership still hands over, and the whole claim stays bounded.
#[tokio::test]
async fn a_slow_save_times_out_bounded_and_never_blocks_the_switching_chat() {
    let _globals = lock_engine_globals().await;
    // The lock order is fixed everywhere: the external base first, then the port-slot queue;
    // both guards stay alive for the caller's work, so no two tests invert against each other.
    let _external_base_guard = clear_external_base_window();
    let _port_slot = crate::engine::PortSlotGuard::acquire();
    let sandbox = SlotSandbox::new("save-slow");
    let state = sandbox.state.clone();
    // The mock answers the save only after thirty seconds: far past the bounded ceiling.
    let mock = spawn_mock_engine(ChatScript::Complete, SlotScript::SlowSave(std::time::Duration::from_secs(30))).await;
    crate::engine::set_engine_port_for_tests(mock.port);
    let frame0 = frame0_fingerprint(&state);
    crate::engine::slot_cache::clear_slot_owner_session();
    crate::engine::slot_cache::set_slot_owner("chat-a", &frame0);

    let started = std::time::Instant::now();
    let outcome = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        crate::engine::claim_slot_owner(&state.exe_dir, &state.data_dir, &frame0, Some("chat-b")),
    )
    .await;
    let elapsed = started.elapsed();
    outcome.expect("the bounded save timed out instead of hanging");
    assert!(
        elapsed >= crate::engine::SLOT_SAVE_TIMEOUT,
        "the claim waited out the bounded save: {elapsed:?}"
    );
    assert!(
        elapsed < crate::engine::SLOT_SAVE_TIMEOUT + std::time::Duration::from_secs(3),
        "and returned promptly after the ceiling: {elapsed:?}"
    );
    assert!(mock.saw("action=save"), "the slow save was attempted");
    assert_eq!(
        crate::engine::slot_cache::slot_owner_session().as_deref(),
        Some("chat-b"),
        "ownership still hands to B after the timed-out save"
    );
    crate::engine::slot_cache::clear_slot_owner_session();
}

/// A stateless local call without a session invalidates ownership: the owner's KV is saved under
/// its own key first, then ownership is cleared, so the dirty KV the stateless call writes is
/// never snapshotted under the old session's key.
#[tokio::test]
async fn a_stateless_local_call_clears_ownership_never_leaving_dirty_kv() {
    let _globals = lock_engine_globals().await;
    // The lock order is fixed everywhere: the external base first, then the port-slot queue;
    // both guards stay alive for the caller's work, so no two tests invert against each other.
    let _external_base_guard = clear_external_base_window();
    let _port_slot = crate::engine::PortSlotGuard::acquire();
    let sandbox = SlotSandbox::new("stateless");
    let state = sandbox.state.clone();
    let mock = spawn_mock_engine(ChatScript::Complete, SlotScript::Ok).await;
    crate::engine::set_engine_port_for_tests(mock.port);
    let frame0 = frame0_fingerprint(&state);
    crate::engine::slot_cache::clear_slot_owner_session();
    crate::engine::slot_cache::set_slot_owner("chat-a", &frame0);
    let expected = crate::engine::slot_snapshot_name(&state.exe_dir, &state.data_dir, &frame0)
        .expect("the owner keys a snapshot");

    crate::engine::claim_slot_owner(&state.exe_dir, &state.data_dir, &frame0, None).await;
    let requests = mock.requests();
    let save = requests.iter().find(|r| r.contains("action=save")).expect("the stateless call saved the owner");
    assert!(save.contains(&expected), "the save carried A's snapshot key: {save}");
    assert_eq!(
        crate::engine::slot_cache::slot_owner_session(),
        None,
        "a stateless call invalidates ownership"
    );
}

/// The teardown contract: engine::stop - the one door every teardown passes through - clears slot-0
/// ownership and moves the load generation, so a raise watcher spawned against the old tree stands
/// down and no snapshot is ever keyed to a session whose KV is gone.
#[tokio::test]
async fn engine_stop_clears_ownership_and_bumps_the_load_generation() {
    let _globals = lock_engine_globals().await;
    // The lock order is fixed everywhere: the external base first, then the port-slot queue;
    // both guards stay alive for the caller's work, so no two tests invert against each other.
    let _external_base_guard = clear_external_base_window();
    let _port_slot = crate::engine::PortSlotGuard::acquire();
    let folder = TestFolder::new("stop");
    let state = folder.state.clone();
    crate::engine::slot_cache::clear_slot_owner_session();
    crate::engine::slot_cache::set_slot_owner("chat-a", "stop-frame0");
    let generation_before = crate::engine::load_generation();

    let mut running = crate::engine::running_for_test(&state.data_dir);
    let report = crate::engine::stop(&mut running);
    assert_eq!(report["running"], serde_json::json!(false), "the stop report says the tree is gone");
    assert_eq!(
        crate::engine::slot_cache::slot_owner_session(),
        None,
        "the teardown cleared the owner"
    );
    assert!(
        crate::engine::load_generation() > generation_before,
        "and moved the load generation: {} then {}",
        generation_before,
        crate::engine::load_generation()
    );
}

/// The restore guard: a stale load generation stands the restore down before the slot door is ever
/// touched, and a newer slot claim means the restore may run but must never overwrite the newer
/// ownership. A target of None - a standalone Load before any chat turn - skips cleanly.
#[tokio::test]
async fn a_stale_generation_or_newer_claim_stands_the_restore_down() {
    let _globals = lock_engine_globals().await;
    // The lock order is fixed everywhere: the external base first, then the port-slot queue;
    // both guards stay alive for the caller's work, so no two tests invert against each other.
    let _external_base_guard = clear_external_base_window();
    let _port_slot = crate::engine::PortSlotGuard::acquire();
    let sandbox = SlotSandbox::new("restore-guard");
    let state = sandbox.state.clone();
    let mock = spawn_mock_engine(ChatScript::Complete, SlotScript::Ok).await;
    crate::engine::set_engine_port_for_tests(mock.port);
    let frame0 = frame0_fingerprint(&state);
    // The snapshot file for chat A must exist for the restore to proceed at all.
    crate::engine::slot_cache::clear_slot_owner_session();
    crate::engine::slot_cache::set_slot_owner("chat-a", &frame0);
    let key_a = crate::engine::slot_snapshot_name(&state.exe_dir, &state.data_dir, &frame0)
        .expect("the owner keys a snapshot");
    let slot_dir = crate::engine::slot_cache::slot_dir(&state.data_dir);
    std::fs::create_dir_all(&slot_dir).expect("the slot cache folder");
    std::fs::write(slot_dir.join(&key_a), b"snapshot bytes").expect("the snapshot file");

    // Case one: no target - a standalone Load before any chat turn - skips the restore cleanly and
    // never reaches the slot door.
    let generation = crate::engine::load_generation();
    let claim_seq = crate::engine::slot_cache::slot_claim_seq();
    let err = crate::engine::restore_slot_snapshot(&state.exe_dir, &state.data_dir, &frame0, None, generation, claim_seq)
        .await
        .expect_err("no target means no conversation to restore");
    assert!(err.contains("no conversation"), "the skip names the missing conversation: {err}");
    assert!(!mock.saw("action=restore"), "a skipped restore never reaches the slot door");

    // Case two: a teardown raced the load, so the generation moved on - the restore stands down.
    let generation = crate::engine::load_generation();
    let claim_seq = crate::engine::slot_cache::slot_claim_seq();
    crate::engine::next_load_generation();
    // The simulated teardown is followed by a fresh launch fixture: capture its identity and
    // owner again so the stale restore can be checked without changing that new ownership.
    sandbox.install_snapshot_config();
    crate::engine::slot_cache::set_slot_owner("chat-a", &frame0);
    let err = crate::engine::restore_slot_snapshot(&state.exe_dir, &state.data_dir, &frame0, Some("chat-a"), generation, claim_seq)
        .await
        .expect_err("a stale generation stands the restore down");
    assert!(err.contains("moved on"), "the skip names the moved tree: {err}");
    assert!(!mock.saw("action=restore"), "a stale restore never reaches the slot door");
    assert_eq!(
        crate::engine::slot_cache::slot_owner_session().as_deref(),
        Some("chat-a"),
        "the skipped restore never touches ownership"
    );

    // Case three: a newer slot claim landed while the tree was loading - the restore itself may
    // run, but the newer ownership is never overwritten.
    let generation = crate::engine::load_generation();
    let claim_seq = crate::engine::slot_cache::slot_claim_seq();
    crate::engine::slot_cache::set_slot_owner("chat-newer", &frame0);
    let name = crate::engine::restore_slot_snapshot(&state.exe_dir, &state.data_dir, &frame0, Some("chat-a"), generation, claim_seq)
        .await
        .expect("with the generation current the restore proceeds");
    assert_eq!(name, key_a, "the restore keyed the snapshot to its target");
    assert!(mock.saw("action=restore"), "the restore reached the slot door");
    assert_eq!(
        crate::engine::slot_cache::slot_owner_session().as_deref(),
        Some("chat-newer"),
        "the newer claim is never overwritten by the restore"
    );
    crate::engine::slot_cache::clear_slot_owner_session();
}

/// A failed restore never claims ownership: the slot door's error comes back as the restore's own
/// error, and the owner stays exactly as it was - the failed restore leaves no claim behind.
#[tokio::test]
async fn a_failed_restore_never_claims_ownership() {
    let _globals = lock_engine_globals().await;
    // The lock order is fixed everywhere: the external base first, then the port-slot queue;
    // both guards stay alive for the caller's work, so no two tests invert against each other.
    let _external_base_guard = clear_external_base_window();
    let _port_slot = crate::engine::PortSlotGuard::acquire();
    let sandbox = SlotSandbox::new("restore-fail");
    let state = sandbox.state.clone();
    let mock = spawn_mock_engine(ChatScript::Complete, SlotScript::Fail).await;
    crate::engine::set_engine_port_for_tests(mock.port);
    let frame0 = frame0_fingerprint(&state);
    // The snapshot file for chat A exists, so the restore proceeds to the slot door - and the
    // slot door refuses.
    crate::engine::slot_cache::clear_slot_owner_session();
    crate::engine::slot_cache::set_slot_owner("chat-a", &frame0);
    let key_a = crate::engine::slot_snapshot_name(&state.exe_dir, &state.data_dir, &frame0)
        .expect("the owner keys a snapshot");
    let slot_dir = crate::engine::slot_cache::slot_dir(&state.data_dir);
    std::fs::create_dir_all(&slot_dir).expect("the slot cache folder");
    std::fs::write(slot_dir.join(&key_a), b"snapshot bytes").expect("the snapshot file");
    crate::engine::slot_cache::clear_slot_owner_session();

    let generation = crate::engine::load_generation();
    let claim_seq = crate::engine::slot_cache::slot_claim_seq();
    let err = crate::engine::restore_slot_snapshot(&state.exe_dir, &state.data_dir, &frame0, Some("chat-a"), generation, claim_seq)
        .await
        .expect_err("the failing slot door surfaces as the restore's error");
    assert!(mock.saw("action=restore"), "the restore reached the refusing slot door");
    assert!(err.contains("slot door") || err.contains("500"), "the error names the refusal: {err}");
    assert_eq!(
        crate::engine::slot_cache::slot_owner_session(),
        None,
        "a failed restore never claims ownership"
    );
}

/// Pass C defect 1 regression: the external SSE forward must carry a multi-line answer whole. A
/// real provider streams prose, a Markdown table, a fenced code block, KaTeX, a list and a JSON
/// blob as many small delta events; the host proxies every one of them to the window, and the
/// window's reader splits the proxied bytes on newlines, takes the `data:` payload of each line
/// and JSON-parses it. This test pins both ends of that contract at once: the raw bytes leaving
/// the host proxy (collected frame by frame off the response body, exactly as the window's
/// reader drives them) and the answer those bytes re-assemble into when they are read the way
/// the window reads them. A stop anywhere - a dropped delta, a truncated fence, an early close -
/// fails the equality, so the whole multi-line answer must cross intact, past the first fence.
#[tokio::test]
async fn the_external_forward_carries_a_multi_line_answer_past_the_first_code_fence() {
    let folder = TestFolder::new("external-fence");
    let state = folder.state.clone();

    // The intended answer, in the pieces a real provider streams them: prose, a Markdown table,
    // a fenced code block, KaTeX, a list, a JSON blob and a closing prose line. It carries the
    // exact hazard shapes the anti-loop sentinel once misread as a stuck sampler and cut the
    // stream on: a wide table rule without spaces, a long unbreakable token, a code separator and
    // a URL. Every piece also carries the characters the line-splitting and the JSON
    // re-serialization could chew: newlines, pipes, backticks, dollar signs, braces and quotes.
    // A 300-character unbreakable token, varied digit and letter so it is a long token and not
    // a repeated pattern: the shape a real answer carries (a hash, a deep path, a long name).
    let long_token: String = (0..30)
        .map(|i| {
            let letter = (b'a' + (i % 26) as u8) as char;
            format!("{letter}{}", i % 10)
        })
        .collect();
    let pieces: Vec<String> = vec![
        String::from("Here is the comparison.\n\n"),
        String::from("|model|size|\n|---|---|\n|qwen4|35B|\n\n"),
        String::from("```python\nprint(\"hello\")\n```\n\n"),
        String::from("The energy is $$E = mc^2$$.\n\n"),
        String::from("- first\n- second\n\n"),
        String::from("{\n  \"key\": \"value\",\n  \"n\": 1\n}\n\n"),
        String::from("The full path is "),
        String::from(&long_token),
        String::from(".\n\n"),
        String::from("The doc lives at https://example.com/docs/models/qwen4/usage.md\n\n"),
        String::from("That is the whole answer.\n"),
    ];
    let intended: String = pieces.concat();

    // The sentinel itself, fed the very text that crossed the wire: none of these legal shapes -
    // a wide table rule, a 300-character token, a code separator, a URL - is a stuck sampler.
    // Before the absolute floor stood, this answer channel cut streams on shapes like these; the
    // end-to-end assertions below fail the moment any of them truncates the answer again.
    {
        let mut watch = crate::api::think_loop::ThinkWatch::fresh();
        watch.feed(&intended);
        watch.feed("That is the whole answer.\n");
        assert!(
            !crate::api::think_loop::loop_detected(&watch),
            "the hazard shapes of a legal multi-line answer never arm the sentinel"
        );
    }

    // The mock external provider: one SSE event per piece, then the finish frame and [DONE].
    // It reads the request head and body so the socket closes cleanly, and it never touches the
    // built-in engine port - the listener is on a throwaway loopback address.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("the mock external provider binds");
    let port = listener.local_addr().expect("the mock has a port").port();
    assert_ne!(port, 8080, "the test never touches port 8080");
    let mock_task = tokio::spawn(async move {
        let Ok((mut socket, _)) = listener.accept().await else { return };
        // Read the request head plus its body by Content-Length, so the write side never errors.
        let mut head: Vec<u8> = Vec::new();
        let mut body: Vec<u8> = Vec::new();
        let mut buf = [0u8; 1024];
        let head_text = loop {
            match socket.read(&mut buf).await {
                Ok(0) | Err(_) => return,
                Ok(n) => {
                    head.extend_from_slice(&buf[..n]);
                    if let Some(pos) = head.windows(4).position(|w| w == b"\r\n\r\n") {
                        body.extend_from_slice(&head[pos + 4..]);
                        break String::from_utf8_lossy(&head[..pos]).to_string();
                    }
                    if head.len() > 65_536 {
                        return;
                    }
                }
            }
        };
        let content_length: usize = head_text
            .lines()
            .find_map(|l| {
                let (k, v) = l.split_once(':')?;
                if k.eq_ignore_ascii_case("content-length") {
                    v.trim().parse().ok()
                } else {
                    None
                }
            })
            .unwrap_or(0);
        while body.len() < content_length {
            match socket.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let take = n.min(content_length - body.len());
                    body.extend_from_slice(&buf[..take]);
                }
            }
        }
        let _ = socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-store\r\n\r\n")
            .await;
        for piece in &pieces {
            let frame = serde_json::json!({
                "id": "mock-ext",
                "object": "chat.completion.chunk",
                "model": "mock-external",
                "choices": [{ "index": 0, "delta": { "content": piece.as_str() }, "finish_reason": null }]
            });
            let _ = socket.write_all(format!("data: {frame}\n\n").as_bytes()).await;
            let _ = socket.flush().await;
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        let finish = serde_json::json!({
            "id": "mock-ext",
            "object": "chat.completion.chunk",
            "model": "mock-external",
            "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }]
        });
        let _ = socket.write_all(format!("data: {finish}\ndata: [DONE]\n\n").as_bytes()).await;
        let _ = socket.flush().await;
        // A short pause lets the host finish reading before the socket drops.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    });

    // The external window: the saved backend file and the in-memory base both point at the mock.
    let base = format!("http://127.0.0.1:{port}/v1");
    std::fs::write(
        state.data_dir.join(crate::engine::BACKEND_FILE),
        serde_json::json!({ "backend": "external", "externalEndpoint": base }).to_string(),
    ).expect("the backend file is written");
    let body = serde_json::json!({
        "model": "mock-external",
        "stream": true,
        "messages": [{ "role": "user", "content": "show me the whole thing" }]
    })
    .to_string();

    // The ask leaves through the real door, under the external-base lock (the same std-guard
    // shape the research end-to-end tests hold across their awaits).
    let wire = {
        let _external_base_guard = crate::api::tests::lock_external_base_test();
        set_external_base(Some(&base));
        let response = chat_stream(&state, Bytes::from(body)).await;
        let mut pinned = response.into_body();
        let waker = futures::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        let mut collected = String::new();
        for _ in 0..8192 {
            match pinned.as_mut().poll_frame(&mut cx) {
                std::task::Poll::Ready(Some(Ok(frame))) => {
                    if let Ok(data) = frame.into_data() {
                        collected.push_str(&String::from_utf8_lossy(&data));
                    }
                }
                std::task::Poll::Ready(None) => break,
                std::task::Poll::Ready(Some(Err(e))) => panic!("the external forward errored mid-stream: {e}"),
                std::task::Poll::Pending => {
                    // The mock is mid-flight between events: yield the runtime and poll again.
                    tokio::task::yield_now().await;
                }
            }
        }
        collected
    };
    let _ = mock_task.await;

    // The raw bytes leaving the host proxy carry every piece whole: the fence opener, the code
    // line and the fence closer all sit on the wire, past the table and the first prose chunk.
    assert!(wire.contains("```python"), "the fence opener is on the wire: {}", wire.len());
    assert!(wire.contains("```\\n") || wire.contains("```"), "the fence closer area is on the wire");
    assert!(wire.contains("$$E = mc^2$$"), "the KaTeX run is on the wire");

    // The bytes entering the window's reader re-assemble into exactly the intended answer: split
    // on newlines, take the `data:` payload, JSON-parse, collect the delta content - the same
    // walk ./src/native-chat.js drives over the proxied stream.
    let mut reader_text = String::new();
    let mut saw_done = false;
    for line in wire.lines() {
        let payload = match line.strip_prefix("data:") {
            Some(rest) => rest.trim(),
            None => line.trim(),
        };
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        let Ok(frame) = serde_json::from_str::<serde_json::Value>(payload) else { continue };
        if frame["type"].as_str() == Some("done") {
            saw_done = true;
        }
        if let Some(choice) = frame["choices"].as_array().and_then(|rows| rows.first()) {
            if let Some(text) = choice["delta"]["content"].as_str() {
                reader_text.push_str(text);
            }
        }
    }
    assert!(saw_done, "the forward closed the turn on a done frame: {}", wire.len());
    assert_eq!(
        reader_text, intended,
        "every line of the multi-line answer reached the window's reader, in order"
    );
}

/// Pass C defect 2 regression: an external-provider turn that runs write_file leaves the SAME
/// checkpoint the embedded path leaves, and Restore Files puts the turn's absence back. The flow
/// is the window's own tool loop, at the host level: the external provider announces the call on
/// turn 1, the host write door runs it exactly as ./src/tool-exec.js dispatches it, the
/// continuation turn closes the exchange, and the closing turn's ledger writes the checkpoint.
/// A session_id or workspace_root that went missing on the external path, or a tool loop that
/// skipped checkpoint creation, fails one of the assertions below.
#[tokio::test]
async fn the_external_write_file_turn_checkpoints_and_restores_like_the_embedded_one() {
    let folder = TestFolder::new("cow-external");
    let state = folder.state.clone();
    let note_path = "ckpt-note-external.txt";
    let note_content = "the external turn wrote this file\n";

    // The mock external provider: turn 1 (no tool result in the history) announces the write_file
    // call; turn 2 (the history carries the tool result) answers and closes. Two connections,
    // then the listener ends.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("the mock provider binds");
    let port = listener.local_addr().expect("the mock has a port").port();
    assert_ne!(port, 8080, "the test never touches port 8080");
    let mock_task = tokio::spawn(async move {
        for _ in 0..2 {
            let Ok((mut socket, _)) = listener.accept().await else { return };
            let mut head: Vec<u8> = Vec::new();
            let mut body: Vec<u8> = Vec::new();
            let mut buf = [0u8; 1024];
            let head_text = loop {
                match socket.read(&mut buf).await {
                    Ok(0) | Err(_) => break String::new(),
                    Ok(n) => {
                        head.extend_from_slice(&buf[..n]);
                        if let Some(pos) = head.windows(4).position(|w| w == b"\r\n\r\n") {
                            body.extend_from_slice(&head[pos + 4..]);
                            break String::from_utf8_lossy(&head[..pos]).to_string();
                        }
                        if head.len() > 65_536 {
                            break String::new();
                        }
                    }
                }
            };
            if head_text.is_empty() {
                continue;
            }
            let content_length: usize = head_text
                .lines()
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    if k.eq_ignore_ascii_case("content-length") {
                        v.trim().parse().ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            while body.len() < content_length {
                match socket.read(&mut buf).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let take = n.min(content_length - body.len());
                        body.extend_from_slice(&buf[..take]);
                    }
                }
            }
            let asked: serde_json::Value = serde_json::from_slice(&body).unwrap_or(serde_json::json!({}));
            let has_tool_result = asked["messages"]
                .as_array()
                .map(|rows| rows.iter().any(|m| m["role"].as_str() == Some("tool")))
                .unwrap_or(false);
            let _ = socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-store\r\n\r\n")
                .await;
            let chunk = |content: Option<&str>, finish: Option<&str>| {
                let mut delta = serde_json::Map::new();
                if let Some(text) = content {
                    delta.insert(String::from("content"), serde_json::json!(text));
                }
                let mut choice = serde_json::Map::new();
                choice.insert(String::from("index"), serde_json::json!(0));
                choice.insert(String::from("delta"), serde_json::Value::Object(delta));
                if let Some(reason) = finish {
                    choice.insert(String::from("finish_reason"), serde_json::json!(reason));
                }
                serde_json::json!({
                    "id": "mock-ext",
                    "object": "chat.completion.chunk",
                    "model": "mock-external",
                    "choices": [serde_json::Value::Object(choice)]
                })
            };
            if !has_tool_result {
                // Turn 1: the write_file announcement, in the OpenAI streaming shape.
                let mut delta = serde_json::Map::new();
                delta.insert(
                    String::from("tool_calls"),
                    serde_json::json!([{
                        "index": 0,
                        "id": "call_external_1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": serde_json::json!({ "path": note_path, "content": note_content }).to_string()
                        }
                    }]),
                );
                let call_frame = serde_json::json!({
                    "id": "mock-ext",
                    "object": "chat.completion.chunk",
                    "model": "mock-external",
                    "choices": [{ "index": 0, "delta": serde_json::Value::Object(delta), "finish_reason": null }]
                });
                let _ = socket.write_all(format!("data: {call_frame}\ndata: {}\ndata: [DONE]\n\n", chunk(None, Some("tool_calls"))).as_bytes()).await;
            } else {
                // Turn 2: the closing answer.
                let _ = socket
                    .write_all(format!("data: {}\ndata: {}\ndata: [DONE]\n\n", chunk(Some("The note is written."), None), chunk(None, Some("stop"))).as_bytes())
                    .await;
            }
            let _ = socket.flush().await;
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    });

    // The external window: the saved backend and the in-memory base point at the mock.
    let base = format!("http://127.0.0.1:{port}/v1");
    std::fs::write(
        state.data_dir.join(crate::engine::BACKEND_FILE),
        serde_json::json!({ "backend": "external", "externalEndpoint": base }).to_string(),
    ).expect("the backend file is written");

    // Turn 1: the external provider announces the write_file call.
    let turn1 = serde_json::json!({
        "model": "mock-external",
        "stream": true,
        "messages": [{ "role": "user", "content": "write the external checkpoint note" }]
    })
    .to_string();
    let (mut announced_name, mut announced_args) = (String::new(), String::new());
    {
        let _external_base_guard = crate::api::tests::lock_external_base_test();
        set_external_base(Some(&base));
        let response = chat_stream(&state, Bytes::from(turn1)).await;
        let mut pinned = response.into_body();
        let waker = futures::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        let mut wire = String::new();
        for _ in 0..4096 {
            match pinned.as_mut().poll_frame(&mut cx) {
                std::task::Poll::Ready(Some(Ok(frame))) => {
                    if let Ok(data) = frame.into_data() {
                        wire.push_str(&String::from_utf8_lossy(&data));
                    }
                }
                std::task::Poll::Ready(None) => break,
                std::task::Poll::Ready(Some(Err(e))) => panic!("turn 1 errored: {e}"),
                std::task::Poll::Pending => tokio::task::yield_now().await,
            }
        }
        for line in wire.lines() {
            let payload = match line.strip_prefix("data:") {
                Some(rest) => rest.trim(),
                None => line.trim(),
            };
            if payload.is_empty() || payload == "[DONE]" {
                continue;
            }
            let Ok(frame) = serde_json::from_str::<serde_json::Value>(payload) else { continue };
            if let Some(calls) = frame["choices"].as_array().and_then(|rows| rows.first()).and_then(|c| c["delta"]["tool_calls"].as_array()) {
                for call in calls {
                    let name = call["function"]["name"].as_str().unwrap_or("");
                    if !name.is_empty() {
                        announced_name = name.to_string();
                        announced_args = call["function"]["arguments"].as_str().unwrap_or("").to_string();
                    }
                }
            }
        }
    }
    assert_eq!(announced_name, "write_file", "turn 1 announced the write_file call");
    // The mock task is NOT awaited here: it still waits for turn 2's connection, and awaiting it
    // now would deadlock the test against its own mock. It is awaited at the very end.

    // The host write door runs the call, exactly as the window's tool loop dispatches it.
    let write_body = serde_json::json!({ "path": note_path, "content": note_content }).to_string();
    let (answer, status) = crate::api::tools::write_file(&state, write_body.as_bytes());
    assert_eq!(status, StatusCode::OK, "the write door accepted the external turn call: {answer}");
    assert_eq!(answer["created"], serde_json::json!(true), "the turn created the file");
    let landed = folder.dir.join(note_path);
    assert!(landed.is_file(), "the written file landed inside the isolated work root");

    // Turn 2: the continuation carries the assistant calls plus the tool result, and closes.
    let turn2 = serde_json::json!({
        "model": "mock-external",
        "stream": true,
        "messages": [
            { "role": "user", "content": "write the external checkpoint note" },
            { "role": "assistant", "content": "", "tool_calls": [{ "id": "call_external_1", "type": "function", "function": { "name": "write_file", "arguments": announced_args } }] },
            { "role": "tool", "tool_call_id": "call_external_1", "content": "wrote the file" }
        ]
    })
    .to_string();
    {
        let _external_base_guard = crate::api::tests::lock_external_base_test();
        set_external_base(Some(&base));
        let response = chat_stream(&state, Bytes::from(turn2)).await;
        let mut pinned = response.into_body();
        let waker = futures::task::noop_waker();
        let mut cx = std::task::Context::from_waker(&waker);
        let mut saw_done = false;
        for _ in 0..4096 {
            match pinned.as_mut().poll_frame(&mut cx) {
                std::task::Poll::Ready(Some(Ok(frame))) => {
                    if let Ok(data) = frame.into_data() {
                        let text = String::from_utf8_lossy(&data).to_string();
                        if text.contains("\"type\":\"done\"") {
                            saw_done = true;
                        }
                    }
                }
                std::task::Poll::Ready(None) => break,
                std::task::Poll::Ready(Some(Err(e))) => panic!("turn 2 errored: {e}"),
                std::task::Poll::Pending => tokio::task::yield_now().await,
            }
        }
        assert!(saw_done, "the continuation closed the turn");
    }

    // The verdict: the checkpoint door lists the external turn's checkpoint, and Restore Files
    // removes the file the turn created - its absence before the turn is the state put back.
    let listed = crate::api::tools::checkpoint_list(&state);
    let rows = listed["checkpoints"].as_array().cloned().unwrap_or_default();
    let mine = rows.iter().find(|c| {
        c["files"]
            .as_array()
            .map(|files| files.iter().any(|f| String::from(f["path"].as_str().unwrap_or("")).ends_with(note_path)))
            .unwrap_or(false)
    });
    let Some(mine) = mine else {
        panic!("the external write_file turn left no checkpoint the door lists: {listed}");
    };
    let id = mine["id"].as_str().expect("the checkpoint carries an id");
    let (restored, status) = crate::api::tools::restore_checkpoint(&state, id, "files");
    assert_eq!(status, StatusCode::OK, "the restore door answered: {restored}");
    assert!(restored["removed"].as_u64().unwrap_or(0) >= 1, "Restore Files removes the file the external turn created: {restored}");
    assert!(!landed.exists(), "the restored state is the file's absence");
    // Both connections served: the mock is done, and its task settles here.
    let _ = mock_task.await;
}