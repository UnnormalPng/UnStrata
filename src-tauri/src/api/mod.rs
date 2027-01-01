//! The whole HTTP surface of UnStrata_V2. Five live routes plus static files; nothing else.
//!
//! There is no catch-all proxy. The closed V1 bundle forwarded every unknown `/api/*` onto a
//! foreign Node host, which made this app a parasite on somebody else's engine. Here an unknown
//! route answers 404 with the reason, and the only upstream this app talks to is the engine it
//! raised itself, on 127.0.0.1:8080.
//!
//! Newlines are data, not whitespace. A generation body is parsed and its message strings are
//! normalised (`\r\n` and `\r` become `\n`) and re-serialised, so a structured prompt or a code
//! block reaches the engine with every line break intact. Engine frames are forwarded byte for
//! byte; nothing is trimmed on the way back.

pub(crate) use crate::compat;
pub(crate) use crate::engine;
pub(crate) use crate::AppState;
pub(crate) use futures::stream::{Stream, StreamExt};
pub(crate) use hyper::header::HeaderValue;
pub(crate) use hyper::body::{Bytes, Frame, Incoming, SizeHint};
pub(crate) use hyper::server::conn::http1;
pub(crate) use hyper::service::service_fn;
pub(crate) use hyper::{Method, Request, Response, StatusCode};
pub(crate) use hyper_util::rt::TokioIo;
pub(crate) use serde_json::Value;
pub(crate) use std::path::{Path, PathBuf};
pub(crate) use std::pin::Pin;
pub(crate) use std::sync::Arc;
pub(crate) use std::task::{Context, Poll};
pub(crate) use tokio::net::TcpListener;
pub(crate) use tokio::time::Duration;

pub(crate) const BUFFERED_TIMEOUT: Duration = Duration::from_secs(20);
// Inference budgets come from the persisted preferences on every request. The old fixed header,
// buffered-body, and stream-idle constants must not remain as hidden inference ceilings.
fn optional_timeout(seconds: u64) -> Option<Duration> {
    if seconds == 0 { None } else { Some(Duration::from_secs(seconds)) }
}

pub(crate) fn response_timeout(state: &Arc<AppState>) -> Option<Duration> {
    let prefs = compat::prefs_snapshot(state);
    optional_timeout(compat::pref_timeout_seconds(
        &prefs,
        "responseTimeoutSec",
        compat::DEFAULT_RESPONSE_TIMEOUT_SEC,
    ))
}

pub(crate) fn stream_idle_timeout(state: &Arc<AppState>) -> Option<Duration> {
    let prefs = compat::prefs_snapshot(state);
    optional_timeout(compat::pref_timeout_seconds(
        &prefs,
        "streamIdleTimeoutSec",
        compat::DEFAULT_STREAM_IDLE_TIMEOUT_SEC,
    ))
}

pub(crate) fn inference_timeouts(state: &Arc<AppState>) -> (Option<Duration>, Option<Duration>) {
    let prefs = compat::prefs_snapshot(state);
    (
        optional_timeout(compat::pref_timeout_seconds(
            &prefs,
            "responseTimeoutSec",
            compat::DEFAULT_RESPONSE_TIMEOUT_SEC,
        )),
        optional_timeout(compat::pref_timeout_seconds(
            &prefs,
            "streamIdleTimeoutSec",
            compat::DEFAULT_STREAM_IDLE_TIMEOUT_SEC,
        )),
    )
}
/// A bridge that is not listening must refuse in under a second. Without this a port that is
/// filtered instead of refused held the handler for the whole read timeout.
pub(crate) const CONNECT_TIMEOUT: Duration = Duration::from_millis(800);
pub(crate) const LOOPBACK_PROBE_TIMEOUT: Duration = Duration::from_secs(3);
pub(crate) const LOOPBACK_PROBE_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
pub(crate) const LOOPBACK_SLOT_TIMEOUT: Duration = Duration::from_secs(60);
pub(crate) const LOOPBACK_SLOT_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
pub(crate) const LOOPBACK_STREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// The first byte of a JSON body, 0x7b. A byte literal spelling that character put a brace inside a
/// string, which is the one place in this file where the brace count was uneven (984 open, 983
/// close); the number means the same thing to the kernel and keeps the source text balanced.
pub(crate) const JSON_FIRST_BYTE: &[u8] = &[0x7b];

/// Two shared clients, built once. A client per request made a new connection pool per request:
/// on loopback that is socket churn and TIME_WAIT pressure on Windows, and the pool could never
/// reuse a connection. `.0` streams (a generation may run minutes), `.1` is for buffered calls  - 
/// proxies, polls and aborts - where 20 s is the ceiling.
pub(crate) static SHARED_CLIENTS: std::sync::OnceLock<(reqwest::Client, reqwest::Client)> = std::sync::OnceLock::new();

pub(crate) fn shared_clients() -> &'static (reqwest::Client, reqwest::Client) {
    SHARED_CLIENTS.get_or_init(|| {
        let stream = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .build()
            .expect("shared stream client configuration");
        let buffered = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(BUFFERED_TIMEOUT)
            .build()
            .expect("shared buffered client configuration");
        (stream, buffered)
    })
}

/// The client every loopback call uses: the raised engine on its claimed port, and this app's own
/// routes. A system proxy, a VPN's PAC or `HTTPS_PROXY` in the environment would take a
/// request addressed to 127.0.0.1 and answer with the proxy's own failure, so this client never
/// consults one. The shared clients above stay proxy-aware: they are the ones that reach external
/// providers, and a provider behind a corporate proxy must keep working.
pub(crate) fn loopback_client() -> &'static reqwest::Client {
    static LOOPBACK: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    LOOPBACK.get_or_init(|| {
        reqwest::Client::builder()
            .no_proxy()
            .tcp_nodelay(true)
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(BUFFERED_TIMEOUT)
            .build()
            .expect("loopback buffered client configuration")
    })
}

/// Short bounded probes for the background health/metadata sampler. A slow poll can never occupy
/// a connection pool needed by a slot handover or a generation stream.
pub(crate) fn loopback_probe_client() -> &'static reqwest::Client {
    static LOOPBACK_PROBE: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    LOOPBACK_PROBE.get_or_init(|| {
        reqwest::Client::builder()
            .no_proxy()
            .tcp_nodelay(true)
            .connect_timeout(LOOPBACK_PROBE_CONNECT_TIMEOUT)
            .timeout(LOOPBACK_PROBE_TIMEOUT)
            .build()
            .expect("loopback probe client configuration")
    })
}

/// Slot save/restore has a different budget: a large KV restore may legitimately take a minute.
pub(crate) fn loopback_slot_client() -> &'static reqwest::Client {
    static LOOPBACK_SLOT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    LOOPBACK_SLOT.get_or_init(|| {
        reqwest::Client::builder()
            .no_proxy()
            .tcp_nodelay(true)
            .connect_timeout(LOOPBACK_SLOT_CONNECT_TIMEOUT)
            .timeout(LOOPBACK_SLOT_TIMEOUT)
            .build()
            .expect("loopback slot client configuration")
    })
}

/// The same rule for a generation: a stream aimed at this app's own engine must not be handed to a
/// proxy, and a stream aimed at an external provider must keep the proxy the provider needs. There
/// is deliberately no total timeout: prefill and generation can outlive any short request ceiling.
pub(crate) fn loopback_stream_client() -> &'static reqwest::Client {
    static LOOPBACK_STREAM: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    LOOPBACK_STREAM.get_or_init(|| {
        reqwest::Client::builder()
            .no_proxy()
            .tcp_nodelay(true)
            .connect_timeout(LOOPBACK_STREAM_CONNECT_TIMEOUT)
            .build()
            .expect("loopback streaming client configuration")
    })
}

/// The stream client for whichever backend this prompt is aimed at right now.
pub(crate) fn stream_client() -> &'static reqwest::Client {
    if external_mode() {
        client()
    } else {
        loopback_stream_client()
    }
}

pub(crate) fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Wall-clock ms of the last token frame this server actually pushed to a client.
///
/// The PCIe tile is a live NVML reading. NVML answers a non-zero blip even while nothing is
/// generating - the bus moves when the desktop composites, not only when the model runs - so a
/// PCIe number shown on an idle engine is a lie about our server. The tile is trusted only while
/// frames are really crossing this server; the window is short so the tile falls back to 0 right
/// after a generation ends rather than holding a stale number.
pub(crate) static BUS_LAST_FRAME_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How long after the last frame the bus still counts as hot.
pub(crate) const BUS_ACTIVE_WINDOW_MS: u64 = 2000;

/// Record that a frame crossed the bus. Called from `drain_frames`, the single choke point where
/// engine output becomes client output, so every pump (raw, auto, mock) marks itself.
pub fn mark_bus_frame() {
    BUS_LAST_FRAME_MS.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
}

/// True while frames crossed the bus inside `BUS_ACTIVE_WINDOW_MS`.
pub fn bus_is_hot() -> bool {
    let last = BUS_LAST_FRAME_MS.load(std::sync::atomic::Ordering::Relaxed);
    last > 0 && now_ms().saturating_sub(last) < BUS_ACTIVE_WINDOW_MS
}

/// The phase word this host may honestly print right now. While the backend is external the stored
/// phase is the provider card restored at cold start; only the liveness atomic knows whether the
/// provider answers this moment. When the probe says it does not, no service exists on this machine,
/// and every word derived from the phase reads Stopped instead of the stored card. A local engine
/// keeps its stored phase even while not up: the raise in flight answers Loading through it.
pub(crate) fn effective_phase(backend: &str, up: bool, status: &engine::Status) -> &'static str {
    if backend == "external" && !up {
        engine::LIFECYCLE_STOPPED
    } else {
        status.phase
    }
}

/// Block 2: the one authoritative lifecycle state object, built from the same four measured facts
/// every door carries. Both `/api/health` and `/api/engine` answer this exact object, so a screen
/// on either route reads the same word, the same model and the same note - the single source of
/// truth the six lifecycle words live in.
pub(crate) fn unified_state_payload(state: &Arc<AppState>, status: &engine::Status, model_id: &str, weights_loaded: bool) -> Value {
    let generating = bus_is_hot();
    let loading = state.load_in_flight.load(std::sync::atomic::Ordering::Relaxed);
    let (backend, endpoint) = engine::backend_of(&state.exe_dir, &state.data_dir);
    let up = state.engine_up.load(std::sync::atomic::Ordering::Relaxed);
    let phase = effective_phase(backend, up, status);
    let value = engine::unified_lifecycle(phase, weights_loaded, generating, loading);
    let note = if backend == "external" {
        match endpoint.as_deref() {
            Some(ep) => format!("external provider at {ep}"),
            None => String::from("external provider"),
        }
    } else {
        status.note.clone()
    };
    serde_json::json!({
        "value": value,
        "phase": phase,
        "model": model_id,
        "weightsLoaded": weights_loaded,
        "generating": generating,
        "loading": loading,
        "note": note,
        "states": engine::LIFECYCLE_ORDER,
    })
}

/// A concrete error type. A boxed trait-object error makes hyper's `Into<Box<dyn Error>>` bound
/// fail the higher-ranked lifetime check ("From is not general enough").
#[derive(Debug)]
pub(crate) struct ApiError(String);

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ApiError {}

pub(crate) type BoxBody = Pin<Box<dyn hyper::body::Body<Data = Bytes, Error = ApiError> + Send>>;

static ACTIVE_STREAM_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// RAII ownership of one inference request, including the slow prefill before the first body chunk.
/// The guard is moved into the response body, so headers returning never release it early.
pub(crate) struct ActiveStreamGuard {
    armed: bool,
}

impl ActiveStreamGuard {
    pub(crate) fn new() -> Self {
        // Slot 0 admission is taken once by the HTTP route before any prompt or role handler runs.
        // This guard is only the inference accounting ledger; taking another shared permit here
        // would make direct callers look admitted without closing the raw/GUI race.
        ACTIVE_STREAM_COUNT.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Self { armed: true }
    }

    /// Raw V1 already owns the exclusive Slot 0 permit. This constructor keeps the same active
    /// inference accounting without adding a second, shared Slot 0 holder.
    pub(crate) fn new_detached() -> Self {
        ACTIVE_STREAM_COUNT.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Self { armed: true }
    }
}

impl Drop for ActiveStreamGuard {
    fn drop(&mut self) {
        if self.armed {
            self.armed = false;
            ACTIVE_STREAM_COUNT.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        }
    }
}

pub(crate) fn active_stream_count() -> usize {
    ACTIVE_STREAM_COUNT.load(std::sync::atomic::Ordering::Acquire)
}

/// Body wrapper which keeps the inference guard alive through prefill and every body poll. EOF,
/// an upstream error, a client disconnect, or unwinding all release it exactly once.
pub(crate) struct ActiveStreamBody<B> {
    inner: B,
    active: Option<ActiveStreamGuard>,
}

impl<B> ActiveStreamBody<B> {
    pub(crate) fn new(inner: B, active: ActiveStreamGuard) -> Self {
        Self { inner, active: Some(active) }
    }
}

impl<B> hyper::body::Body for ActiveStreamBody<B>
where
    B: hyper::body::Body<Data = Bytes, Error = ApiError> + Unpin,
{
    type Data = Bytes;
    type Error = ApiError;

    fn poll_frame(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, ApiError>>> {
        let this = self.get_mut();
        let result = Pin::new(&mut this.inner).poll_frame(cx);
        if matches!(&result, Poll::Ready(None) | Poll::Ready(Some(Err(_)))) {
            this.active.take();
        }
        result
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

impl<B> Drop for ActiveStreamBody<B> {
    fn drop(&mut self) {
        self.active.take();
    }
}

/// Keeps the route-level shared Slot 0 admission alive until the response body is finished or
/// dropped. The guard is outside the prompt handlers so a streaming response cannot release it at
/// headers time while the upstream generation is still using Slot 0.
pub(crate) struct Slot0GuardBody {
    inner: BoxBody,
    guard: Option<engine::SharedSlot0Guard>,
}

impl Slot0GuardBody {
    fn new(inner: BoxBody, guard: engine::SharedSlot0Guard) -> Self {
        Self { inner, guard: Some(guard) }
    }
}

impl hyper::body::Body for Slot0GuardBody {
    type Data = Bytes;
    type Error = ApiError;

    fn poll_frame(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, ApiError>>> {
        let this = self.get_mut();
        let result = this.inner.as_mut().poll_frame(cx);
        if matches!(&result, Poll::Ready(None) | Poll::Ready(Some(Err(_)))) {
            this.guard.take();
        }
        result
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

fn with_slot0_guard(mut response: Response<BoxBody>, guard: engine::SharedSlot0Guard) -> Response<BoxBody> {
    let body = std::mem::replace(response.body_mut(), boxed(BufBody::new(Bytes::new())));
    *response.body_mut() = boxed(Slot0GuardBody::new(body, guard));
    response
}

pub(crate) struct BufBody {
    data: Option<Bytes>,
}

impl BufBody {
    fn new(data: Bytes) -> BufBody {
        BufBody { data: Some(data) }
    }
}

impl hyper::body::Body for BufBody {
    type Data = Bytes;
    type Error = ApiError;

    fn poll_frame(self: Pin<&mut BufBody>, _cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, ApiError>>> {
        Poll::Ready(self.get_mut().data.take().map(|d| Ok(Frame::data(d))))
    }

    fn is_end_stream(&self) -> bool {
        self.data.is_none()
    }

    fn size_hint(&self) -> SizeHint {
        match &self.data {
            Some(d) => SizeHint::with_exact(d.len() as u64),
            None => SizeHint::new(),
        }
    }
}

/// The upstream error type carries transport failures and the injectable idle deadline separately.
#[derive(Debug)]
pub(crate) enum UpstreamStreamError {
    Transport(reqwest::Error),
    IdleTimeout(Duration),
}

impl std::fmt::Display for UpstreamStreamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Transport(err) => write!(f, "{err}"),
            Self::IdleTimeout(timeout) => write!(f, "upstream stream idle timed out after {} s", timeout.as_secs()),
        }
    }
}

impl From<reqwest::Error> for UpstreamStreamError {
    fn from(err: reqwest::Error) -> Self {
        Self::Transport(err)
    }
}

pub(crate) type UpstreamStream = Pin<Box<dyn Stream<Item = Result<Bytes, UpstreamStreamError>> + Send>>;

struct IdleStreamState {
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>,
    timeout: Option<Duration>,
    finished: bool,
}

/// Re-arm one idle deadline for each upstream chunk. `None` is truly unlimited: the body still
/// polls Stop and client disconnect through its existing guards, and dropping the wrapper drops the
/// underlying response stream.
pub(crate) fn idle_timeout_stream(
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>,
    timeout: Option<Duration>,
) -> UpstreamStream {
    Box::pin(futures::stream::unfold(
        IdleStreamState { inner, timeout, finished: false },
        |mut state| async move {
            if state.finished {
                return None;
            }
            let next = match state.timeout {
                Some(timeout) => tokio::select! {
                    item = state.inner.next() => item.map(|result| result.map_err(UpstreamStreamError::from)),
                    _ = tokio::time::sleep(timeout) => {
                        state.finished = true;
                        Some(Err(UpstreamStreamError::IdleTimeout(timeout)))
                    }
                },
                None => state.inner.next().await.map(|result| result.map_err(UpstreamStreamError::from)),
            };
            match next {
                Some(item) => Some((item, state)),
                None => None,
            }
        },
    ))
}

/// Pass-through body for the token stream. Frames leave as they arrive; the abort flag ends the
/// stream on the next poll so Stop never waits for the engine to finish on its own.
pub(crate) struct StreamedBody {
    inner: Option<UpstreamStream>,
    state: Arc<AppState>,
    ticket: crate::StreamTicket,
    done: bool,
    /// Block 2: the prefill heartbeat. The first poll pushes one `{"prefill":true}` frame - the
    /// engine accepted the request and is processing the prompt - so the client's stall watch and
    /// the head strip know the engine is working before the first token lands. A long cold prefill
    /// is then progress on the wire, never silence.
    prefill_sent: bool,
    t0: u64,
    /// Held while the run is live; released when this body is dropped, whatever ended it.
    awake: AwakeGuard,
}

impl hyper::body::Body for StreamedBody {
    type Data = Bytes;
    type Error = ApiError;

    fn poll_frame(self: Pin<&mut StreamedBody>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, ApiError>>> {
        let this = self.get_mut();
        if this.done {
            return Poll::Ready(None);
        }
        if !this.prefill_sent {
            this.prefill_sent = true;
            return Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(b"data: {\"prefill\":true}\n\n")))));
        }
        if this.state.stream_cut(&this.ticket) {
            return Poll::Ready(Some(Ok(this.cut_frame())));
        }
        let Some(inner) = this.inner.as_mut() else {
            this.done = true;
            return Poll::Ready(None);
        };
        let polled = inner.as_mut().poll_next(cx);
        match polled {
            Poll::Pending => {
                // The Dekker second check lives inside park_stream: it re-reads the cut state under
                // the same lock the cut's bump-and-wake holds, so a Stop landing mid-park can never
                // leave this stream parked with a waker nobody will wake. A false answer means it was
                // cut while parking; end it now instead of parking.
                if this.state.park_stream(&this.ticket, cx.waker()) {
                    return Poll::Pending;
                }
                Poll::Ready(Some(Ok(this.cut_frame())))
            }
            Poll::Ready(None) => {
                this.inner = None;
                this.done = true;
                Poll::Ready(None)
            }
            Poll::Ready(Some(Ok(bytes))) => Poll::Ready(Some(Ok(Frame::data(bytes)))),
            Poll::Ready(Some(Err(err))) => {
                if let Some(inner) = this.inner.take() {
                    abort_upstream(inner, &this.state);
                }
                this.done = true;
                Poll::Ready(Some(Err(ApiError(err.to_string()))))
            }
        }
    }
}

impl StreamedBody {
    /// End the stream as a user cut: mark it done, drop the upstream (which closes the socket and
    /// tells the engine to stop generating) and hand back the stop frame. The `done` flag and the
    /// `inner` take both guard against a second call.
    fn cut_frame(&mut self) -> Frame<Bytes> {
        self.done = true;
        crate::log(&self.state.data_dir, &format!("stream cut: StreamedBody ticket {} opened at epoch {} ended at epoch {}\n", self.ticket.id, self.ticket.opened_global, self.state.stream_epoch_now()));
        if let Some(inner) = self.inner.take() {
            abort_upstream(inner, &self.state);
        }
        let aborted = serde_json::json!({
            "type": "aborted",
            "durationMs": now_ms().saturating_sub(self.t0),
            "reason": "stopped by the user"
        });
        let stop = serde_json::json!({"stop": true, "reason": "stopped by the user"});
        Frame::data(Bytes::from(format!("data: {aborted}\n\ndata: {stop}\n\n")))
    }
}

impl Drop for StreamedBody {
    fn drop(&mut self) {
        // The park entry goes first and idempotently: this stream is over, whatever ended it, so the
        // cut map must not keep a waker for a body that no longer exists. This is what returns the
        // map to zero after a run of completions.
        self.state.unpark_stream(self.ticket.id);
        // The reader went away mid-body. The upstream stream is dropped here, not drained: the socket
        // to :8080 closes on this call, and the engine is told to stop generating rather than keep
        // writing into a connection nobody reads.
        if let Some(inner) = self.inner.take() {
            abort_upstream(inner, &self.state);
        }
        // The keep-awake hold goes back on the same path. `release` reports the ledger so the
        // count is read, not assumed: a second run still streaming must not have its policy cut.
        let _left = self.awake.release();
    }
}

pub(crate) fn boxed(body: impl hyper::body::Body<Data = Bytes, Error = ApiError> + Send + 'static) -> BoxBody {
    Box::pin(body)
}

/// A test-only constructor: a StreamedBody over a synthetic upstream, with the session the stream
/// belongs to, so the runtime tests can drive it against the cut semantics directly - the raw
/// pass-through twin of the FrameBody test constructor.
#[cfg(test)]
pub(crate) fn streamed_body_for_test(
    state: &Arc<AppState>,
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>,
    session: &str,
) -> StreamedBody {
    StreamedBody {
        inner: Some(idle_timeout_stream(inner, None)),
        state: state.clone(),
        ticket: state.open_stream(Some(session.to_string())),
        done: false,
        prefill_sent: false,
        t0: now_ms(),
        awake: AwakeGuard::new(),
    }
}

/// End an upstream stream whose reader went away. The stream is dropped first, which closes the
/// connection to :8080 on this call - no background reader, no grace period, no buffer of bytes
/// nobody asked for. Then the engine is told to abort, so it stops producing tokens instead of
/// writing into a socket that is already gone. Only a raise this process owns is cancelled; a
/// foreign engine on 8080 is left alone, exactly as the rest of the host leaves it alone.
pub(crate) fn abort_upstream<E: Send + 'static>(
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, E>> + Send>>,
    state: &Arc<AppState>,
) {
    drop(inner);
    if !state.engine_owned.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let dir = state.data_dir.clone();
    tokio::spawn(async move {
        let cancelled = crate::api::prompt::engine_abort(&dir).await;
        crate::log(
            &dir,
            &format!("upstream aborted: the reader went away; the engine cancelled {cancelled} in-flight request(s)\n"),
        );
    });
}

/// The only mode gate for process shutdown. Authentication and Origin are enforced by `guarded`
/// before this function is called; this function never invents an unauthenticated route.
pub(crate) fn admin_shutdown(state: &AppState) -> Response<BoxBody> {
    match state.headless_shutdown.as_ref() {
        Some(sender) => {
            let _ = sender.send(true);
            json(
                serde_json::json!({"ok": true, "status": "shutting_down"}),
                StatusCode::ACCEPTED,
            )
        }
        None => json(
            serde_json::json!({"ok": false, "error": "headless shutdown is not available in GUI mode"}),
            StatusCode::CONFLICT,
        ),
    }
}

pub(crate) fn json(value: Value, status: StatusCode) -> Response<BoxBody> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .header("cache-control", "no-store")
        .body(boxed(BufBody::new(Bytes::from(value.to_string()))))
        .unwrap_or_else(|_| fallback_error())
}

pub(crate) fn fallback_error() -> Response<BoxBody> {
    // Built without a builder `unwrap`: this runs inside a request, and a panic here would reset
    // the connection instead of answering 500.
    let mut resp = Response::new(boxed(BufBody::new(Bytes::from(r#"{"error":"response could not be built"}"#))));
    *resp.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
    resp.headers_mut().insert("content-type", hyper::header::HeaderValue::from_static("application/json"));
    resp
}

/// The bytes a transcribe call carries, or the reason it was refused. Raw WAV bytes are used exactly as
/// they came; a body that starts like JSON may name a recording already on disk, and that name is checked
/// before anything opens it - an empty name, a NUL inside one (Windows cuts a path at the first NUL, so the
/// file it opens is not the file the caller meant) and a body that does not parse are refusals. A read that
/// fails answers with the kernel's own reason instead of being swallowed into an empty recording.
#[cfg(test)]
pub(crate) fn recording_bytes(body: &[u8]) -> Result<Vec<u8>, String> {
    let root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    recording_bytes_with_root(body, &root, None)
}

pub(crate) fn recording_bytes_with_state(state: &AppState, body: &[u8]) -> Result<Vec<u8>, String> {
    recording_bytes_with_root(body, &state.exe_dir, Some(&state.data_dir))
}

fn recording_bytes_with_root(body: &[u8], root: &Path, data_dir: Option<&Path>) -> Result<Vec<u8>, String> {
    if !body.starts_with(JSON_FIRST_BYTE) {
        return Ok(body.to_vec());
    }
    match serde_json::from_slice::<Value>(body).ok() {
        None => Err("the body starts like JSON but does not parse; post the WAV bytes themselves".to_string()),
        Some(shape) => {
            let named = shape["path"].as_str().unwrap_or("");
            if named.is_empty() {
                return Err("the body names no recording; post the WAV bytes or a path field".to_string());
            }
            if named.contains("\0") {
                return Err("the named recording carries a NUL byte; Windows cuts a path there, so the read is refused".to_string());
            }
            let mut gate = crate::path_gate::PathGate::new(root, crate::path_gate::Scope::Audio);
            if let Some(data_dir) = data_dir {
                gate = gate.with_data_dir(data_dir);
            }
            // Resolve the shape and containment without requiring the tail to exist. A missing
            // recording must reach File::open so its kernel error keeps the documented wording;
            // no bytes are read until the gate has approved the path.
            let path = gate.resolve_with(named, crate::path_gate::AccessMode::Read, false)
                .map_err(|reason| format!("the named recording was refused: {reason}"))?;
            use std::io::Read as _;
            let file = match std::fs::File::open(&path) {
                Ok(file) => file,
                Err(err) => return Err(format!("the named recording could not be opened: {err}")),
            };
            let mut found = Vec::new();
            match file.take(VOICE_UPLOAD_MAX_BYTES as u64 + 1).read_to_end(&mut found) {
                Ok(_) if found.len() > VOICE_UPLOAD_MAX_BYTES => Err("the named recording exceeds the 16 MB upload ceiling".to_string()),
                Ok(_) => Ok(found),
                Err(err) => Err(format!("the named recording could not be read: {err}")),
            }
        }
    }
}

/// A coordinate that arrives as JSON is clamped to what an i32 can hold before it is cast, so a far-off
/// number cannot wrap around into the middle of the desktop and click something the page never meant.
pub(crate) fn pinned_coord(raw: i64) -> i32 {
    let floor = i32::MIN as i64;
    let ceiling = i32::MAX as i64;
    raw.clamp(floor, ceiling) as i32
}

/// Read the explicit context that ties a request to one chat turn. Missing or blank identifiers are
/// refused by the desktop door; they are never converted into a shared `default` bucket.
pub(crate) fn turn_context_value(value: &Value) -> Option<(String, String)> {
    let session = value.get("sessionId").or_else(|| value.get("session_id")).and_then(Value::as_str).unwrap_or("").trim();
    let turn = value.get("turnId").or_else(|| value.get("turn_id")).or_else(|| value.get("turn")).and_then(Value::as_str).unwrap_or("").trim();
    if session.is_empty() || turn.is_empty() {
        return None;
    }
    Some((session.to_string(), turn.to_string()))
}

pub(crate) fn request_turn_context(body: &[u8]) -> Option<(String, String)> {
    let value: Value = serde_json::from_slice(body).ok()?;
    turn_context_value(&value)
}

pub(crate) fn query_turn_context(query: &str) -> Option<(String, String)> {
    let param = |wanted: &str| -> Option<String> {
        query.split('&').find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            if key == wanted { Some(percent_decode(value)) } else { None }
        })
    };
    let session = param("sessionId").or_else(|| param("session_id"))?;
    let turn = param("turnId").or_else(|| param("turn_id"))?;
    let session = session.trim();
    let turn = turn.trim();
    if session.is_empty() || turn.is_empty() { None } else { Some((session.to_string(), turn.to_string())) }
}

/// Every route the dispatcher answers. A 404 must list exactly this set, so a person reading the
/// error sees the whole engine rather than a subset of it (Task D11).
pub(crate) const ADVERTISED_ROUTES: &[&str] = &[
    "/api/health", "/api/hardware", "/api/diagnostics", "/api/bug-report", "/api/telemetry/stream", "/api/disk/drives", "/api/disk/benchmark",
    "/api/engine", "/api/engine/start", "/api/engine/stop",
    "/api/engine/reset",
    "/api/engine/ladder/rollback",
    "/api/engine/config", "/api/engine/backend", "/api/engine/kind", "/api/engine/logs", "/api/engine/presets", "/api/engine/presets/save",
    "/api/engine/presets/delete", "/api/engine/presets/apply", "/api/engine/metrics",
    "/api/engine/packs (GET: selective engine pack registry, active versions, channels and cached capabilities)",
    "/api/engine/packs/install (POST {engineId,channel,version}: verified managed install or external profile registration)",
    "/api/engine/packs/select (POST {engineId,version}: select an installed pack version)",
    "/api/engine/packs/pin (POST {engineId,version}: pin an installed version)",
    "/api/engine/packs/remove (DELETE {engineId,version}: remove an inactive managed version)",
    "/api/engine/packs/channel (POST {engineId,channel}: stable, nightly or pinned update channel)",
    "/api/engine/packs/custom/register (POST {path}: explicit opt-in custom binary registration)",
    "/api/engine/packs/custom (DELETE: remove only the custom opt-in registration)",
    "/api/engine/packs/probe (POST {engineId,version?}: explicit fresh capability probe cached by canonical path and SHA-256)",
    "/api/engine/packs/profile (POST {model,set}: save one model's isolated engine and launch profile)",
    "/api/packs/bench (GET: read-only cached four-metric pack benchmark records and disk-restore compatibility)",
    "/api/packs/bench (POST {binary,model,...}: explicitly triggered benchmark; refused with 409 during a stream or engine load)",
    "/api/engine/channels (GET: the installed engine channels, the routing mode, the manual channel and the hardware the auto router uses)",
    "/api/engine/route (POST {mode[,channel]}: set auto/manual routing and, in manual mode, the chosen channel)",
    "/api/engine/model-profile (POST {model}: the model's profile and the channel the router would pick for it)",
    "/api/engine/updater/install (POST {channel[,model]}: install or update one channel from GitHub Releases, with validation, staging and rollback)",
    "/api/engine/updater/delete (POST {channel}: remove one installed cloud channel after the engine is stopped; strictly the channel's own folder inside the engine root)",
    "/api/engine/updater/progress (GET: the phase, asset and byte count of the in-flight channel install, with the percent to one decimal)",
    "/api/engine/updater/latest (GET: the newest release GitHub serves for each cloud channel, with the install state beside it)",
    "/api/updates/check (GET: the release self-check - the manifest diff of the tracked UI tree and the binary, decided by hash, file by file)",
    "/api/updates/apply (POST: sync every changed file the manifest diff found; data, models and engine are never in any plan)",
    "/api/updates/progress (GET: the phase, the file in flight and the error of the in-flight sync)",
    "/api/app-settings", "/api/models", "/api/models/catalog", "/api/models/{id}/load",
    "/api/models/{id}/download", "/api/models/unload",
    "/api/models/paths (GET: the scanned roots with their GGUF counts | POST {action: add|remove, path}: add or drop one extra scan folder; the release folders themselves are never removed)",
    "/api/models/remote", "/api/models/remote/check", "/api/models/remote/download",
    "/api/models/remote/download/status (POST {repo,file}: how a detached fetch settled - running, done, failed with the reason, or cancelled)",
    "/api/models/remote/search (POST {q}: the hub's own GGUF search, ranked by downloads)",
    "/api/runtime", "/api/runtime/load", "/api/monitor", "/api/serving", "/api/native",
    "/api/native/logs", "/api/native/tune/effective", "/api/skills",
    "/api/workspaces", "/api/projects", "/api/setup", "/api/model-providers", "/api/image-models",
    "/api/workspace/pick (POST: opens the native folder browser and answers {path} or {cancelled}; the pill then writes the pick through POST /api/workspace)",
    "/api/events", "/api/palette", "/api/chat/stream", "/api/chat/raw", "/api/chat",
    "/api/chat/last-compaction (GET: the summarize boundary of the most recent prompt this process prepared)",
    "/api/themes/{id} (DELETE: removes a custom theme file; a built-in id is refused 403, a name Windows reserves is refused 400)",
    "/api/chat/folder", "/api/chat/stop",
    "/api/roles (GET: the three role budgets) | /api/roles/ask (POST: one role over the loaded worker)",
    "/api/roles/run (POST: a snippet run in the sandbox folder, with a bounded fix round)",
    "/api/native/clipboard (GET: the clipboard as text | POST: text onto the clipboard)",
    "/api/native/window (GET: the window in front of this desktop) | /api/native/diff (POST: git diff in a scoped folder)",
    "/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens", "/api/settings", "/api/sessions", "/api/sessions/save",
    "/api/sessions/{id}/title", "/api/sessions/{id}/messages/{index} (PATCH, DELETE)",
    "/api/sessions/{id} (DELETE: the chat's own JSONL file and its row in projects.json)",
    "/api/export/{id}", "/api/directive", "/api/memories", "/api/memories/save", "/api/extract",
    "/api/schemas (GET: the named structured-outputs schemas on disk, each with its schema object)",
    "/api/schemas/save (POST {id,name,schema}: write one named JSON Schema document into data/schemas; the id may not contain '..', '/' or '\\', and the schema must be an object)",
    "/api/schemas/delete (POST {id}: remove one named schema from data/schemas)",
    "/api/instructions (GET: the saved system-instruction presets on disk, each with its text and include-memories switch)",
    "/api/instructions/save (POST {id,name,text,include_memories}: write one saved preset into data/instructions; the id may not contain '..', '/' or a backslash)",
    "/api/instructions/delete (POST {id}: remove one saved preset from data/instructions)",
    "/api/search", "/api/titlebar", "/api/window", "/api/voice/availability", "/api/voice/transcribe",
    "/api/chat/search (POST {q|max}: a pattern over complete session transcripts, with the rows around each hit)",
    "/api/engine/moe-plan (GET ?model= | POST {model[,context,kv,noMmprojOffload,vision,computerUse]}: what one launch of that file would offload - a dry run priced offline from the GGUF header, the hardware probe and the MoE planner, with no engine binary required and nothing loaded or spawned by this route; a named context/kv also prices the KV window, the vision toggle prices the projector and computerUse picks the OS reserve)",
    "/api/engine/self-test (POST: the synthetic bench - a written header read back, a frame stream cut at walking offsets, synthetic transcript rows; under 2 s, no weights read, no engine spawned, no allocation asked of the card)",
    "/api/voice/{path} (forwarded to the voice bridge when it is up)", "/api/web/search",
    "/api/web/read_page (native page reader: http or https only, private addresses refused, 2 MiB body cap, clean text up to 256 KiB)",
    "/api/web/crawl (native bounded spider: same-host + path-prefix scope lock, depth 1..=2 and pages 1..=6 clamped, link-density pruning with BM25 section ranking, Qwen control tokens defanged and every page wrapped in external_web_content trust=untrusted)",
    "/api/web/settings (GET the stored web switches with both keys masked; POST merges provider, searxngUrl, searxngEnabled, jinaReader, proxy and the two keys into the settings file)",
    "/api/web/open_link (POST {url}: a deliberate click only - http and https survive the parser, the target goes to the Windows default browser through the shell)",
    "/api/usage (GET ?period=day|week|month|year|all|custom&model=&from=&to=: the token ledger read back, one row per model plus totals)",
    "/api/research/start (POST {session_id,job_id,query}: start a sequential deep-research job; sources are read by the app's own Rust functions, never over this port, and the job is persisted after every node)",
    "/api/research/status (POST {session_id,job_id}: the persisted state of one job, with the retained source text omitted)",
    "/api/research/cancel (POST {session_id,job_id}: ask a running job to stop at the next node boundary)",
    "/api/research/resume (POST {session_id,job_id}: continue a cancelled or failed job from its last persisted node)",
    "/api/tools/execute (native shell runner in this process: cmd.exe /c, 30 s budget, tool job guard; background: true hands the command to a waiting task and answers with a job_id)",
    "/api/tools/job_poll (POST {job_id}: the state of a background command job - live capture tails while running, the stored tail once settled; a settled job is reaped from the registry)",
    "/api/tools/job_kill (POST {job_id}: end a background command job - takes ownership of the per-job handle so the waiting task never closes it twice, closes the job object and reaps the tree by pid)",
    "/api/tools/read_slice (native line read: start_line..=end_line, 1-based, 8 MiB file cap)",
    "/api/tools/multi_edit (native transactional write: line:hash span pairs or one unique old_string/new_string, all-or-nothing through the durable temp-and-rename path, answers a unified diff with +adds/-dels)",
    "/api/tools/fast_search (native in-process scan: context slice per match, weights and build output skipped; mode references groups hits into definitions / implementation / tests, mode file_outline maps a file's blocks)",
    "/api/tools/diff_audit (working-tree audit: UTF-8 without BOM, CRLF/LF consistency, zero CJK and no !important in CSS over the git-changed files or an explicit paths list, plus concise diff stats)",
    "/api/tools/local_probe (loopback-only HTTP probe: GET/HEAD by default, POST on a short allowlist, a POST to this host's own port refused while generation is active, 5 s timeout and 2 KiB body cap)",
    "/api/tools/task_checkpoint (compact working-memory checkpoint, at most 350 characters, that rides the ephemeral suffix and never mutates frame 0)",
    "/api/tools/write_file (native whole-file create or replace inside the release root: transactional, reads the encoding back, answers with the diff)",
    "/api/tools/undo_edit (native CoW undo: restores the previous prompt's written files to their pre-turn bytes from the copy-on-write buffer, with an mtime refresh and a conflict check that refuses a file edited outside this host)",
    "/api/tools/static_check (native layered gates over one file: BOM, CJK, delimiter balance, custom-CSS !important, JSON/HTML well-formedness, and node --check or the pure-Rust fallback for JS; a pass records a verified invariant)",
    "/api/vault/manifest (POST: the note tree as categories with per-note bytes, mtime, cached token estimate and open tasks; the hidden .vault_history is never a hit)",
    "/api/vault/read | /api/vault/write | /api/vault/rename | /api/vault/delete | /api/vault/verify (POST {category,name[,body,author,chat_id,title,newName]}: plain .md notes under data/vault, frontmatter fields kept on update, the optional title is the display name the editor's Title input carries, square brackets refused in names and headings, writes atomic through a rename in the note's own folder)",
    "/api/vault/search | /api/vault/toggle | /api/vault/delta | /api/vault/touch | /api/vault/links (POST: notes-only search with a context slice; one checkbox by its exact line with the text or hash it was shown, a moved line answered 409; the +X / -Y a note owes the session once, keyed by lastNotifiedHash; the links walk answers outgoing and backlink [[Note#Heading]] references in one pass)",
    "/api/tools/read_skill (on-demand skill registry: data/skills/<name>.md, name is [a-zA-Z0-9_-], 32 KiB cap)",
    "/api/tools/compute_verify (read-only arithmetic: expression evaluation, linear solve, percent, bytes/pages/vram/KV conversions - nothing read from disk, nothing spawned)",
    "/api/tools/data_probe (read-only structural probe of JSON/JSONL/CSV/log: streamed shape, key census, filtered counts and a capped sample; 64 MiB and 200 000-line walk caps)",
    "/api/tools/sys_probe (read-only kernel facts: RAM, commit limit, VRAM, disk free, the legacy/unstrata/python processes and the occupied local ports - nothing spawned, signalled or bound)",
    "/api/tools/modular (GET: every tool folder under Release\\tools with its runtime, switch, timeout, approval door and parameter schema, plus the reason each refused folder was refused; POST /api/tools/modular/reload reads the folder again; POST /api/tools/modular/run {id,args,approval} runs one - JSON arguments on stdin and a JSON answer on stdout for python and executable, one loopback POST for http, cut at the manifest's own timeout_ms and refused before any spawn when the tool asks for an approval this call did not carry; POST /api/tools/modular/toggle {id,enabled} writes the switch)",
    "/api/modules (GET: built-in modules, optional managed runtimes and outgoing MCP servers from data_dir/modules-state.json)",
    "/api/modules/state (POST {id,action}: enable, disable, remove, restore or install without deleting a runtime payload)",
    "/api/modules/runtime/install (POST {id,version,url,sha256,size,format}: verified managed runtime install under data_dir/runtimes)",
    "/api/modules/runtime/verify (POST {id,version?}: re-hash the managed binary without spawning it)",
    "/api/modules/runtime/remove (POST {id,version?}: write a tombstone before deleting only the registered runtime version)",
    "/api/mcp/servers (GET: user-registered outgoing MCP servers; POST adds one)",
    "/api/mcp/servers/update (POST {id,...}: update a registered server)",
    "/api/mcp/servers/toggle (POST {id,enabled}: enable or disable without deleting configuration)",
    "/api/mcp/servers/remove (POST {id}: write an MCP tombstone)",
    "/api/mcp/servers/probe (POST {id}: explicit hardened HTTP or stdio health probe; GET never spawns)",
    "/api/search (POST with a web query is answered by the native Exa call in this process; a local pattern stays in this app)",
    "/api/desktop/inspect (native Win32 screen read: the window and its visible controls)",
    "/api/desktop/action (click | type through SendInput, in this process)",
    "/api/desktop/observe (the MSAA window-message tree: one bounded snapshot with [wN]/[eN] handles, this process and its own windows excluded, the App settings allowlist enforced on every call)",
    "/api/desktop/act (click | type_text | press_key | focus_window through that same tree, so a handle can never name something the snapshot never showed; destructive labels need this turn's token and a turn that read untrusted text is locked)",
    "/api/desktop/status (GET: the desktop switch, the allowlist, this turn's confirmation token and the guard's bounded audit trail)",
    "/api/vision/inspect (pixel read of a rectangle: crop, Pixel-Assert points, Pixel-Diff against the previous capture, PNG)",
    "/api/vision/config (GET | POST: the Vision Proxy slots, keys masked in the GET)",
    "/api/vision/ask (a padded crop plus the layout dump, to the Vision Proxy when it is enabled)",
    "/api/vision/ui-map (the layout inspector: DOM anomalies from the window, snapshot fallback when the page does not answer)",
    "/api/vision/ui-zoom (the DOM tree inside a rect, Pixel-Asserts at node centres, a padded crop)",
    "/api/vision/ui-map-callback (internal: the collector's reply, addressed by req_id)",
    "/api/fonts/import (POST: one .ttf, .otf or .woff2, the file's own bytes as the body and its name in the query; kept in Release\\data\\fonts, never in the tracked ui\\fonts folder)",
    "/api/fonts/{file} (GET: one face's bytes, the data folder's fonts first, then the shipped ones, for an @font-face in this window)",
    "/v1/models", "/metrics", "/v1/metrics", "/admin/shutdown (POST: authenticated headless-only graceful shutdown)"
];

/// The app's own version, reported in the bug report. Kept in one place so the report and the update
/// check never drift apart.
pub(crate) const APP_VERSION: &str = "2.0.0";

/// The two AST doors (POST /api/ast/outline and POST /api/ast/block) were retired in Batch 2, handlers
/// included: no shipped page, tool or engine worker asked for a block map. The navigator they sat on
/// stays - search_engine reads its language rule - and the map builders are now reached only by their
/// own tests, which is what the compiler is told about them.
/// Stage 4B.1: the seeker over complete transcripts, un-truncated. WHY it re-opens each session file
/// instead of trusting a stored copy of every message: the RAM index keeps only what the routes need (title,
/// row count, path), so the answer stays honest for arbitrarily long sessions without holding all history in
/// memory - and the rows shown around a hit come from the same whole-file walk that found it.
pub(crate) fn chat_search(state: &AppState, pattern: String, max: usize) -> Value {
    const CONTEXT_ROWS: usize = 2usize;
    let snapshot: Vec<crate::search_engine::HistoryEntry> = {
        // Reconciled with the folder on every ask, not built once: a save folds in the one transcript it
        // wrote, and an index trusted after that first save answers every later question with that single
        // chat (the seekers used to build only while the index was EMPTY, so the first message a person
        // sent sealed the index at one row for the rest of the window's life).
        let mut slot = state.history_index.lock().unwrap_or_else(|p| p.into_inner());
        crate::search_engine::refresh_history_index(&mut slot, &state.data_dir.join("sessions"));
        slot.iter().map(|entry| entry.clone()).collect()
    };
    const ZERO: usize = 0usize;
    let rows_covered = snapshot.iter().map(|entry| entry.rows).sum::<usize>() + ZERO;
    let needle = crate::search_engine::fold_needle(pattern.as_str());
    let hits = crate::search_engine::scan_history(&snapshot, &needle);
    const LIMIT_CAP: usize = 40usize;
    const DEFAULT_MAX: usize = 12usize;
    const ONE: usize = 1usize;
    let ranked = crate::search_engine::top_k_chat(&hits);
    let wanted = if max < ONE { DEFAULT_MAX } else { if max > LIMIT_CAP { LIMIT_CAP } else { max } };
    let shown = if ranked.len() < wanted { ranked.len() } else { wanted };
    serde_json::json!({
            "ok": true,
            "scope": "chat",
            "sessions": snapshot.len(),
            "historyRows": rows_covered,
            "hitsSeen": hits.len(),
            "count": shown,
            "matches": ranked.iter().take(shown).map(|hit| serde_json::json!({
                "session": hit.session_id,
                "title": hit.title,
                "line": hit.line,
                "text": hit.text,
                "file": session_path_for(&snapshot, hit.session_id.clone()),
                "context": context_rows(session_path_for(&snapshot, hit.session_id.clone()), hit.line, CONTEXT_ROWS)
            })).collect::<Vec<Value>>()
        })
}
/// The transcript a hit came from, by the id the index carries. An unknown id answers with an empty
/// path, which the row reader below refuses with an empty window rather than a failed read.
pub(crate) fn session_path_for(entries: &Vec<crate::search_engine::HistoryEntry>, id: String) -> String {
    let found = entries.iter().find(|entry| entry.id == id);
    match found { Some(entry) => entry.path.clone(), None => String::new() }
}
/// The rows around one transcript hit, read from the same complete file the hit was found in. WHY the
/// window is re-read rather than stored: the RAM index keeps only what the routes need (title, row
/// count, path), so an arbitrarily long session costs a few hundred bytes of memory and one bounded
/// read per answer instead of the whole history held forever.
pub(crate) fn context_rows(raw: String, line: usize, span: usize) -> Vec<String> {
    const ROW_MAX_BYTES: usize = 400;
    const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;
    const ONE: usize = 1usize;
    if raw.is_empty() || line < ONE {
        return Vec::new();
    }
    let Ok(file) = std::fs::File::open(&raw) else {
        return Vec::new();
    };
    let mut reader = std::io::BufReader::new(std::io::Read::take(file, MAX_FILE_BYTES));
    let from = line.saturating_sub(span);
    let from_1 = if from < ONE { ONE } else { from };
    let to_1 = line.saturating_add(span);
    let mut line_no = 0usize;
    let mut kept: Vec<String> = Vec::new();
    let mut buf: Vec<u8> = Vec::with_capacity(ROW_MAX_BYTES + 1);
    loop {
        buf.clear();
        let mut saw_any = false;
        let mut truncated = false;
        loop {
            let Ok(available) = std::io::BufRead::fill_buf(&mut reader) else {
                return Vec::new();
            };
            if available.is_empty() {
                break;
            }
            saw_any = true;
            if let Some(pos) = available.iter().position(|b| *b == b'\n') {
                if !truncated {
                    let take = pos.min((ROW_MAX_BYTES + 1).saturating_sub(buf.len()));
                    buf.extend_from_slice(&available[..take]);
                    if take < pos {
                        truncated = true;
                    }
                }
                std::io::BufRead::consume(&mut reader, pos + 1);
                break;
            }
            let len = available.len();
            if !truncated {
                let take = len.min((ROW_MAX_BYTES + 1).saturating_sub(buf.len()));
                buf.extend_from_slice(&available[..take]);
                if take < len {
                    truncated = true;
                }
            }
            std::io::BufRead::consume(&mut reader, len);
        }
        if !saw_any {
            break;
        }
        if !truncated && buf.last() == Some(&b'\r') {
            buf.pop();
        }
        line_no += 1;
        if line_no >= from_1 && line_no <= to_1 {
            let slice = if buf.len() > ROW_MAX_BYTES { &buf[..ROW_MAX_BYTES] } else { &buf[..] };
            kept.push(String::from_utf8_lossy(slice).to_string());
        }
        if line_no >= to_1 {
            break;
        }
    }
    if line > line_no {
        return Vec::new();
    }
    kept
}

/// Stage 5A: the offline dry-run answer for one weights file. WHY nothing is loaded here: the door
/// exists so a reader can see what a launch WOULD do - which expert blocks stay on the card and which
/// fall to DDR4 - before asking for that launch. The price is computed entirely inside this process:
/// the GGUF header (gguf.rs), the hardware probe (hardware.rs, through the telemetry bundle) and the
/// MoE block split (moe_plan.rs). No engine binary is required and none is probed: with
/// llama-server.exe stopped or missing the answer is still `ok`, because a calculator that refuses to
/// price on a machine that has not installed the engine yet is exactly the failure Stage 5A retires.
/// The request may name the window shape: context, kv (f16, q8_0, q4_0), the vision toggle and the
/// computer-use mode ("save_work" or "full_performance").
pub(crate) fn moe_plan_answer(state: &AppState, raw_model: String, ask: &Value) -> (Value, StatusCode) {
    let Some(path) = crate::api::tools::resolve_plan_model_path(&state, raw_model.as_str()) else {
        return (serde_json::json!({ "status": "error", "reason": format!("no model file at {raw_model}") }), StatusCode::NOT_FOUND);
    };
    // The window shape the caller asked for. A caller that names nothing (the old GET ?model= shape)
    // gets nulls for the KV figures, never invented ones.
    let context = ask["context"].as_u64().filter(|c| (512..=1_048_576).contains(c));
    let kv_name = match ask["kv"].as_str() {
        Some("q8_0") => "q8_0",
        Some("q4_0") => "q4_0",
        _ => "f16",
    };
    let wants_shape = ask.get("context").is_some();
    let vision_on = ask["vision"].as_bool().unwrap_or(false);
    let no_mmproj = ask["noMmprojOffload"].as_bool().unwrap_or(false);
    // The computer-use mode: "full_performance" lets the launch claim more of the machine, "save_work"
    // (the default) keeps the OS reserve whole. Both words map onto the one reserve source the launch
    // budget uses, so the calculator and the raise never disagree about the mode.
    let full_performance = ask["computerUse"].as_str() == Some("full_performance");
    let computer_use = if full_performance { "full_performance" } else { "save_work" };

    // The artifact's own facts. The MoE reader answers for an artifact that declares experts; the
    // shard scan answers for any readable GGUF v3, so a dense file is priced too instead of refused.
    // A file neither reader can open is a 400, never a price invented from its length.
    let facts = crate::engine::moe_plan::gguf_facts(&path);
    let Some(parent) = path.parent() else {
        return (
            serde_json::json!({ "status": "error", "reason": "model path has no parent directory" }),
            StatusCode::BAD_REQUEST,
        );
    };
    let scan_roots = vec![parent.to_path_buf()];
    let scan = crate::engine::gguf::scan_model_with_validator(&path, |candidate| {
        crate::engine::confined_model_candidate(&scan_roots, &state.data_dir, candidate)
    });
    if scan.is_none() && crate::engine::gguf::shard_group_with_validator(&path, |candidate| {
        crate::engine::confined_model_candidate(&scan_roots, &state.data_dir, candidate)
    }).is_none() {
        return (
            serde_json::json!({ "status": "error", "reason": "weights shard group failed confinement validation" }),
            StatusCode::BAD_REQUEST,
        );
    }
    if facts.is_none() && scan.is_none() {
        return (serde_json::json!({ "status": "error", "reason": "that file is not a GGUF v3 header this planner can read" }), StatusCode::BAD_REQUEST);
    }
    // A split pack is priced across ALL its shards: the header walk reads only the part it was
    // handed, so its facts carry that one part's length. The scan's summed total replaces it for
    // the block split, so a two-part Qwen4 pack never prices - and never offloads - like half a
    // model; this is the fix for "The host could not price this plan." on split GGUF files.
    let facts = match (facts, scan.as_ref()) {
        (Some(mut full), Some(set)) => {
            if set.total_bytes > full.total_bytes {
                full.total_bytes = set.total_bytes;
            }
            let scanned_shards = (set.shards_declared as u64).max(set.shards_found as u64);
            if scanned_shards > full.shard_count {
                full.shard_count = scanned_shards;
            }
            Some(full)
        }
        (full, _) => full,
    };
    let arch = facts
        .as_ref()
        .map(|f| f.arch.clone())
        .or_else(|| scan.as_ref().map(|s| s.arch.clone()))
        .unwrap_or_default();
    // The weights size: the shard scan's total when it walked the file (the honest figure for a
    // multi-shard set), the header's own length otherwise, and the file's length as the last resort.
    let weights_bytes = scan
        .as_ref()
        .map(|s| s.total_bytes)
        .or_else(|| facts.as_ref().map(|f| f.total_bytes))
        .unwrap_or_else(|| std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0));
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let weights_gib = weights_bytes as f64 / GIB;

    // The KV cache at the window asked for, priced from the file's own KV header with the same
    // arithmetic the launch budget uses. A hybrid (DeltaNet/next) artifact strides its cache over the
    // full-attention layers only; the shape reader already divides by that stride, and an MLA artifact
    // charges one latent vector per token, so both families price correctly here.
    let shape = crate::engine::gguf_meta(&path);
    let kv_gib = match (context, shape.as_ref()) {
        (Some(ctx), Some(sh)) => Some(sh.bytes_per_token(kv_name) * ctx as f64 / GIB),
        _ => None,
    };
    let kv_bytes = kv_gib.map(|k| (k * GIB) as u64).unwrap_or(0);

    // The vision toggle: a projector beside the weights rides the price only when the caller asked.
    let mmproj_path = if vision_on { crate::engine::vision_file(path.to_string_lossy().as_ref()) } else { None };
    let mmproj_bytes = mmproj_path
        .as_ref()
        .and_then(|p| std::fs::metadata(p).ok())
        .map(|m| m.len())
        .unwrap_or(0);
    let mmproj_on_card = mmproj_bytes > 0 && !no_mmproj;
    let mmproj_in_ram = mmproj_bytes > 0 && no_mmproj;

    // The machine's own readings, measured now: the card's free VRAM and the RAM free at this instant.
    let hw = compat::hardware_bundle(state);
    let vram_total = hw["gpu"]["vram_total_bytes"].as_u64().unwrap_or(0);
    let vram_used = hw["gpu"]["vram_used_bytes"].as_u64().unwrap_or(0);
    let vram_free = vram_total.saturating_sub(vram_used);
    let ram_free_gb = hw["memory"]["freeGb"].as_f64().unwrap_or(0.0);
    let ram_total_gib = hw["memory"]["totalGb"].as_f64().unwrap_or(0.0);
    let ram_free_bytes = hw["memory"]["free_bytes"].as_u64().unwrap_or((ram_free_gb * GIB) as u64);

    // The block split against the card's free room: the desktop reserve, the pinned prefix and the
    // RAM tail. The same pure arithmetic the launch planner reads, so the two never disagree.
    // The work mode claims at most WORK_CAP_RATIO of the card room the machine reports free; the
    // launch budget grows the VRAM reserve by the same fraction, so calculator and raise agree.
    let vram_free_mib = vram_free / (1024 * 1024);
    let vram_room_mib = if full_performance {
        vram_free_mib
    } else {
        (vram_free_mib as f64 * engine::WORK_CAP_RATIO) as u64
    };
    let split = facts.as_ref().map(|f| crate::engine::moe_plan::plan_split(f, vram_room_mib));
    let block_total = facts.as_ref().map(|f| f.block_count).unwrap_or(0);
    let (pinned_blocks, offloaded_blocks) = match &split {
        Some(s) => (s.pinned_blocks, s.offloaded_blocks),
        None => (0usize, 0usize),
    };

    // What the launch holds where: the card carries the non-expert tensors, the pinned experts, the KV
    // cache and any projector kept on it; system RAM carries the offloaded experts and any projector
    // held off the card. A dense artifact is priced as one block of bytes: what the free card cannot
    // hold spills to RAM, honestly, at whatever window the caller priced.
    let (card_plan_bytes, ram_plan_bytes) = match &split {
        Some(s) => {
            let experts_card = (s.pinned_blocks as u64).saturating_mul(s.expert_bytes_per_block);
            let card = s.overhead_bytes + experts_card + kv_bytes + if mmproj_on_card { mmproj_bytes } else { 0 };
            let ram = (s.offloaded_blocks as u64).saturating_mul(s.expert_bytes_per_block) + if mmproj_in_ram { mmproj_bytes } else { 0 };
            (card, ram)
        }
        None => {
            let total = weights_bytes + kv_bytes + mmproj_bytes;
            let on_card = total.min(vram_free);
            (on_card, total - on_card)
        }
    };
    let reserve_bytes = split.as_ref().map(|s| s.reserve_mib * 1024 * 1024).unwrap_or(0);
    let vram_headroom_gib = vram_free.saturating_sub(reserve_bytes).saturating_sub(card_plan_bytes) as f64 / GIB;
    // The honest ceiling: a card can never hold more than the memory it actually has free. A plan
    // that asks past that line - a huge KV window priced on top of the map - is not a "335 GiB of
    // graphics memory" sentence on a 16 GiB card: the figure the screen prints is the plan capped at
    // the card's free memory, and the deficit is named in its own sentence instead of being buried
    // inside an impossible total.
    let vram_shortfall_bytes = card_plan_bytes.saturating_sub(vram_free);
    let card_reported_bytes = card_plan_bytes.min(vram_free);
    // The RAM headroom carries the computer-use mode: "full_performance" spends the smaller OS reserve,
    // "save_work" the whole one, both from the one source the launch budget reads.
    let os_reserve_gib = engine::profile_reserve_gib(ram_total_gib, full_performance);
    let ram_headroom_gib = ram_free_bytes as f64 / GIB - ram_plan_bytes as f64 / GIB - os_reserve_gib;

    let fits_vram = match (kv_gib, vram_total) {
        (Some(kv), total) if total > 0 => Some(weights_gib + kv <= (total.saturating_sub(vram_used)) as f64 / GIB),
        _ => None,
    };
    let round2 = |x: f64| (x * 100.0).round() / 100.0;

    // The plain-English summary: one sentence per fact, every number read from the figures above.
    let mut summary_parts: Vec<String> = Vec::new();
    if facts.is_some() {
        summary_parts.push(format!("A {} GiB mixture-of-experts model.", round2(weights_gib)));
        if offloaded_blocks == 0 {
            summary_parts.push(format!("all {} expert blocks stay on the card.", block_total));
        } else if pinned_blocks == 0 {
            summary_parts.push(format!("no expert block fits the card: all {} run from system RAM.", block_total));
        } else {
            summary_parts.push(format!("{} of {} expert blocks stay on the card and {} run from system RAM.", pinned_blocks, block_total, offloaded_blocks));
        }
    } else {
        summary_parts.push(format!("A {} GiB dense model.", round2(weights_gib)));
        summary_parts.push(String::from("a dense artifact declares no routed experts, so its weights and cache are priced as one block against the card."));
    }
    if let (Some(ctx), Some(kv)) = (context, kv_gib) {
        summary_parts.push(format!("the {}-token KV cache costs {} GiB at {}.", ctx, round2(kv), kv_name));
    } else if wants_shape {
        summary_parts.push(String::from("the file's header declares no KV shape, so the cache is not priced."));
    }
    if mmproj_bytes > 0 {
        summary_parts.push(format!("the vision projector ({} GiB) {}.", round2(mmproj_bytes as f64 / GIB), if no_mmproj { "stays in system RAM" } else { "rides on the card" }));
    }
    if vram_headroom_gib >= 0.0 && ram_headroom_gib >= 0.0 {
        summary_parts.push(format!("the card keeps {} GiB of headroom after its reserve and the machine keeps {} GiB of RAM headroom in {} mode.", round2(vram_headroom_gib), round2(ram_headroom_gib), computer_use));
    } else if ram_headroom_gib < 0.0 {
        summary_parts.push(format!("system RAM is short by {} GiB in {} mode: the offload spills toward the drive.", round2(-ram_headroom_gib), computer_use));
    } else {
        summary_parts.push(format!("the card is short by {} GiB after its reserve in {} mode: the overflow runs from system RAM.", round2(-vram_headroom_gib), computer_use));
    }
    // The deficit, named when the plan asks the card for more than the card has free: the sentence
    // says exactly how much is missing and what it means, instead of an impossible total.
    if vram_shortfall_bytes > 0 {
        summary_parts.push(format!(
            "the card has {} GiB free, so the {} GiB the plan asks for is capped there: a {} GiB deficit that needs a smaller window, a smaller quant, or a bigger card.",
            round2(vram_free as f64 / GIB),
            round2(card_plan_bytes as f64 / GIB),
            round2(vram_shortfall_bytes as f64 / GIB)
        ));
    }
    // Stage 5C: the one sentence the "This computer" card prints whole. The figures are the plan's
    // own card and RAM charges, capped at what the card can actually hold, so the sentence and the
    // figures above can never disagree, and it rides every answer - a window change re-prices and
    // re-says it at once.
    summary_parts.push(format!(
        "This model will use about {} GiB of graphics memory and {} GiB of RAM.",
        round2(card_reported_bytes as f64 / GIB),
        round2(ram_plan_bytes as f64 / GIB)
    ));

    let mut notes: Vec<String> = Vec::new();
    // Stage 3B: the structured breakdown the Models plate prints. Every component comes from the
    // same figures the sentence above is built from: the weights split by where they ride (card or
    // system RAM), the KV cache at the window asked for, the card's desktop reserve as the buffer
    // line, the download size for the disk, and one comfort verdict for the whole plan.
    let weights_vram_bytes = match &split {
        Some(s) => s.overhead_bytes.saturating_add((s.pinned_blocks as u64).saturating_mul(s.expert_bytes_per_block)),
        None => card_plan_bytes.saturating_sub(kv_bytes).saturating_sub(if mmproj_on_card { mmproj_bytes } else { 0 }),
    };
    let weights_ram_bytes = match &split {
        Some(s) => (s.offloaded_blocks as u64).saturating_mul(s.expert_bytes_per_block),
        None => ram_plan_bytes.saturating_sub(if mmproj_in_ram { mmproj_bytes } else { 0 }),
    };
    let sys_buffers_gib = split.as_ref().map(|s| s.reserve_mib as f64 / 1024.0).unwrap_or(0.0);
    let disk_bytes = weights_bytes.saturating_add(mmproj_bytes);
    let verdict = if vram_shortfall_bytes > 0 || ram_headroom_gib < 0.0 {
        "wont_fit"
    } else if facts.is_some() {
        if offloaded_blocks == 0 {
            "comfortable"
        } else if pinned_blocks == 0 {
            "heavy"
        } else {
            "balanced"
        }
    } else if ram_plan_bytes == 0 {
        "comfortable"
    } else {
        "balanced"
    };
    // Block 2: the crisp one-line summary the Models plate prints above the breakdown - "Total: X.X GB
    // -- VRAM Y.Y GB, RAM Z.Z GB -- <verdict>". Every figure is the plan's own card and RAM charge
    // (the card capped at what it can actually hold), so the line and the chips below it can never
    // disagree. The deficit is named in the verdict word when the plan asks past the card or the RAM.
    let verdict_word = match verdict {
        "comfortable" => String::from("Comfortable"),
        "balanced" => String::from("Balanced (hybrid)"),
        "heavy" => String::from("Heavy"),
        _ => {
            if vram_shortfall_bytes > 0 {
                format!("Won't fit (card short {} GiB)", round2(vram_shortfall_bytes as f64 / GIB))
            } else {
                format!("Won't fit (RAM short {} GiB)", round2(-ram_headroom_gib))
            }
        }
    };
    let oneline = format!(
        "Total: {:.1} GB -- VRAM {:.1} GB, RAM {:.1} GB -- {}",
        (card_reported_bytes as f64 + ram_plan_bytes as f64) / GIB,
        card_reported_bytes as f64 / GIB,
        ram_plan_bytes as f64 / GIB,
        verdict_word
    );
    notes.push(String::from("priced offline: no engine binary is required or probed; the flags a real raise carries are gated on the binary's own help page at launch time"));
    if facts.is_some() {
        notes.push(String::from("the expert-block prices are estimates from the file's own length, not tensor measurements"));
    }
    if vision_on && mmproj_bytes == 0 {
        notes.push(String::from("no projector file sits beside these weights, so the vision toggle priced nothing"));
    }
    notes.push(format!("computer-use mode: {computer_use}"));
    let ubatch = crate::engine::moe_plan::ubatch_for(crate::engine::moe_plan::tdr_delay_ms());
    let threads = crate::engine::moe_plan::threads_for(crate::hardware::cpu_geometry().0 as usize);

    (
        serde_json::json!({
            "status": "ok",
            "dryRun": true,
            "offline": true,
            "moe": facts.is_some(),
            "model": raw_model,
            "resolved": crate::api::tools::display_path(&path),
            "arch": arch,
            "blocks": block_total,
            "experts": facts.as_ref().map(|f| f.expert_count).unwrap_or(0),
            "shards": facts.as_ref().map(|f| f.shard_count).unwrap_or(scan.as_ref().map(|s| s.shards_declared.max(1) as u64).unwrap_or(1)),
            "alignment": facts.as_ref().map(|f| f.alignment).unwrap_or(32),
            "bytes": weights_bytes,
            "planned": true,
            "style": match &facts { Some(f) => crate::engine::moe_plan::arch_style(f), None => arch.clone() },
            "pinnedBlocks": pinned_blocks,
            "offloadedBlocks": offloaded_blocks,
            "ubatch": ubatch,
            "threads": threads,
            "flags": Vec::<String>::new(),
            "notes": notes,
            // The calculator block: nulls when no window shape was asked for.
            "context": context,
            "kv": if wants_shape { Value::String(String::from(kv_name)) } else { Value::Null },
            "kvGiB": kv_gib.map(round2),
            "weightsGiB": round2(weights_gib),
            "vramTotalBytes": vram_total,
            "vramFreeBytes": vram_free,
            "ramFreeGb": round2(ram_free_gb),
            "fitsVram": fits_vram,
            "noMmprojOffload": no_mmproj,
            // Stage 5A: the offline figures the screen prints.
            "vision": vision_on,
            "computerUse": computer_use,
            "mmprojGiB": if mmproj_bytes > 0 { serde_json::json!(round2(mmproj_bytes as f64 / GIB)) } else { Value::Null },
            "vramPlanGiB": round2(card_reported_bytes as f64 / GIB),
            "vramPlanAskedGiB": round2(card_plan_bytes as f64 / GIB),
            "vramShortfallGiB": round2(vram_shortfall_bytes as f64 / GIB),
            "ramPlanGiB": round2(ram_plan_bytes as f64 / GIB),
            "vramHeadroomGiB": round2(vram_headroom_gib),
            "ramHeadroomGiB": round2(ram_headroom_gib),
            // Stage 3B: the structured breakdown and the comfort verdict.
            "weightsVramGiB": round2(weights_vram_bytes as f64 / GIB),
            "weightsRamGiB": round2(weights_ram_bytes as f64 / GIB),
            "mmprojVramGiB": if mmproj_on_card { serde_json::json!(round2(mmproj_bytes as f64 / GIB)) } else { Value::Null },
            "mmprojRamGiB": if mmproj_in_ram { serde_json::json!(round2(mmproj_bytes as f64 / GIB)) } else { Value::Null },
            "sysBuffersGiB": round2(sys_buffers_gib),
            "ramTotalGiB": round2(ram_total_gib),
            "diskGiB": round2(disk_bytes as f64 / GIB),
            "verdict": verdict,
            "verdictWord": verdict_word.clone(),
            "oneline": oneline.clone(),
            "workCapRatio": if full_performance { Value::Null } else { serde_json::json!(engine::WORK_CAP_RATIO) },
            "reserveMiB": split.as_ref().map(|s| s.reserve_mib).unwrap_or(0),
            "summary": summary_parts.join(" ")
        }),
        StatusCode::OK,
    )
}

pub(crate) fn not_found(route: &str) -> Response<BoxBody> {
    json(
        serde_json::json!({
            "error": "unknown route",
            "route": String::from(route),
            "routes": ADVERTISED_ROUTES
        }),
        StatusCode::NOT_FOUND,
    )
}

/// The desktop, tool and extraction routes read the disk, run a command or drive the real mouse, so
/// they answer only this window's own page. WebView2 navigates this app from `tauri://localhost`
/// (Windows paints it as `http://tauri.localhost`) and its fetches carry that origin; any other
/// origin that reaches 127.0.0.1:47931 is a foreign page and is refused before the body is read.
/// A request with no Origin header is not a browser - this process, curl, a test harness - and is
/// accepted only when its Host names this very port.
#[cfg(test)]
pub(crate) fn origin_guard_ok(headers: &hyper::HeaderMap) -> bool {
    origin_guard_ok_for_port(headers, crate::api_port())
}

/// Browser origins always name the window's real API port. Only the no-Origin Host fallback uses
/// the bound listener port, which lets an isolated test socket prove the same rule safely.
fn origin_guard_ok_for_port(headers: &hyper::HeaderMap, host_port: u16) -> bool {
    let port = crate::api_port();
    if let Some(origin) = headers.get("origin").and_then(|h| h.to_str().ok()) {
        return origin == "tauri://localhost"
            || origin == "http://tauri.localhost"
            || origin == format!("http://127.0.0.1:{port}")
            || origin == format!("http://localhost:{port}")
            || origin == format!("http://[::1]:{port}");
    }
    let Some(host) = headers.get("host").and_then(|h| h.to_str().ok()) else {
        return false;
    };
    host_matches_bound_port(host, host_port)
}

/// The routes the origin firewall covers. `/api/desktop/` and `/api/vision/` are prefixes: both
/// inspect and action drive the screen and the input, and the vision routes read pixels off the
/// desktop and hand images to a VLM.
pub(crate) fn guarded_route(path: &str) -> bool {
    path == "/admin/shutdown"
        || path == "/api/tools/execute"
        || path == "/api/tools/read_slice"
        // The write door is guarded by the same firewall as the read doors: a page from another origin
        // must not be able to ask for a byte to change on this disk.
        || path == "/api/tools/multi_edit"
        // The whole-file door writes to the same disk under the same scope rule, so it sits behind
        // the same firewall as its span-based sibling.
        || path == "/api/tools/write_file"
        // Package 2: undo_edit restores bytes onto the disk and static_check reads a named file, so
        // both sit behind the same firewall as the write and read doors they belong to.
        || path == "/api/tools/undo_edit"
        || path == "/api/tools/static_check"
        || path == "/api/tools/fast_search"
        // Phase 3.4A-2: the working-tree audit reads files, the local probe reaches out over the wire
        // and the task checkpoint writes to the process's working memory, so all three sit behind the
        // same firewall as the other tool doors: a page this app never served must not be able to ask
        // any of them.
        || path == "/api/tools/diff_audit"
        || path == "/api/tools/local_probe"
        || path == "/api/tools/task_checkpoint"
        || path == "/api/tools/read_skill"
        // The verification trio is guarded like the other tool routes: `data_probe` reads files and
        // `sys_probe` names the processes and ports on this machine, so a page from another origin
        // must not be able to ask either question.
        || path == "/api/tools/compute_verify"
        || path == "/api/tools/data_probe"
        || path == "/api/tools/sys_probe"
        // Stage 3: a modular tool starts a process, posts to a webhook and writes a switch, so all four
        // doors sit behind the same firewall as `/api/tools/execute`: a page this app never served must
        // not be able to ask for either.
        || path == "/api/tools/modular"
        || path.starts_with("/api/tools/modular/")
        // Module lifecycle and outgoing MCP doors read or change user-owned registry state. GET is
        // still read-only; every mutation also passes the boot-token gate below.
        || path == "/api/modules"
        || path.starts_with("/api/modules/")
        || path == "/api/mcp/servers"
        || path.starts_with("/api/mcp/servers/")
        // The bootstrap door downloads and writes executables (the engine channel or a verified tool),
        // so it sits behind the same firewall as the other tool doors: a page this app never served
        // must not be able to install a binary.
        || path == "/api/tools/bootstrap"
        // The background job doors act on commands this process spawned (read their captures, end
        // their trees), so they sit behind the same firewall as /api/tools/execute itself.
        || path == "/api/tools/job_poll"
        || path == "/api/tools/job_kill"
        || path == "/api/extract"
        // The vault reads and writes the person's own notes, so the whole prefix sits behind the
        // origin firewall: a page from another origin must not be able to read a note, let alone
        // rewrite one or tick a checkbox in it.
        || path.starts_with("/api/vault")
        // Staging writes an attachment's bytes to disk, so it is guarded like the routes that read
        // files: a page from another origin must not be able to ask for a write.
        || path == "/api/attachments/stage"
        || path == "/api/web/read_page"
        || path == "/api/web/settings"
        || path == "/api/web/open_link"
        || path == "/api/usage"
        // The spider fetches outside the machine, so it sits behind the same firewall as the reader:
        // a page from another origin must not be able to aim it at a host of its choice.
        || path == "/api/web/crawl"
        // The theme folder is still written by the DELETE door under `/api/themes/`, so a foreign page
        // must not be able to pull a shipped theme out of it or drop a file into it. The catalog and the
        // write door that used to sit at `/api/themes` itself were retired in Batch 2.
        || path.starts_with("/api/themes")
        // The compat doors that write files under the app folder - the skills folder, the session and
        // memory ledgers, the task and turn-version saves, the run settings and the models directory -
        // sit behind the same firewall: a page this app never served must not be able to rewrite what
        // this window stores. Their bodies are still read by the compat layer, which refuses an empty
        // name or a body it cannot read with its own reason.
        || path == "/api/skills"
        || path.starts_with("/api/skills/")
        // The transcript list, its history alias, every session-scoped door under /api/sessions/
        // (the save, the import, the export, the title, the meta patch, the message edits and the
        // delete), and the compat export: all of them answer from the person's own disk, so the
        // whole family sits behind the origin firewall. A page this app never served must not be
        // able to pull a transcript off the disk, drop one into the store, or rename one.
        || path == "/api/sessions"
        || path == "/api/history"
        || path.starts_with("/api/sessions/")
        || path.starts_with("/api/export/")
        // Deep-hardening Stage 3: the context inspector reads the live prompt assembly and the
        // session's memory, so it sits behind the same firewall as the doors that write them.
        || path == "/api/chat/context-inspect"
        || path == "/api/memories/save"
        // Phase 3.5: the schema and instruction doors write files under the app folder, so they sit
        // behind the same firewall as the other compat write doors: a page this app never served must
        // not be able to drop a file into data/schemas or data/instructions, or delete one.
        || path == "/api/schemas/save"
        || path == "/api/schemas/delete"
        || path == "/api/instructions/save"
        || path == "/api/instructions/delete"
        || path == "/api/tasks/save"
        || path == "/api/turn/versions/save"
        || path == "/api/run/settings/save"
        || path == "/api/storage/models-directory"
        || path.starts_with("/api/desktop/")
        || path.starts_with("/api/vision/")
        // Stage 4B.1: the seeker walks every transcript this process knows about, so a page from another
        // origin must not be able to ask that question. The MoE door names a weights file and probes the
        // shipped engine's usage page. The AST doors that used to sit in this list were retired in
        // Batch 2, handlers and all.
        || path == "/api/chat/search"
        // The summarize boundary of the most recent prompt: a fact about this window's own turn, so
        // a page from another origin must not be able to read when this chat last compacted.
        || path == "/api/chat/last-compaction"
        || path == "/api/engine/moe-plan"
        || path.starts_with("/api/engine/packs")
        || path == "/api/packs/bench"
        // The self-test bench writes into %TEMP% and paints synthetic rows, so it belongs to the window
        // the person is looking at rather than to any page that can reach the port.
        || path == "/api/engine/self-test"
        // Phase 3.4C: the deep-research doors start and resume background jobs, cancel them, and read
        // their persisted state, so a page from another origin must not be able to drive them: it would
        // read this window's sources and write its own report into the job store.
        || path == "/api/research/start"
        || path == "/api/research/status"
        || path == "/api/research/cancel"
        || path == "/api/research/resume"
        // Stage 3B: the extra scan folders decide which trees this host walks for weights, so a
        // foreign page must not be able to point the scanner at somebody else's disk.
        || path == "/api/models/paths"
        // Stage 9.7c: the workspace root decides which folder the file and command tools live in.
        // The read names folders on this machine and the write moves the tools' home, so both sit
        // behind the same firewall as the doors they scope.
        || path == "/api/workspace"
        // Wave 2 audit: the clipboard read is a sensitive local read - the clipboard can hold a
        // token, a password or a private message - so a page from another origin may not pull it,
        // and a client with no Origin header at all must name this boot's token (the chokepoint
        // below treats it like a transcript read). The write beside it was always gated as a
        // mutation.
        || path == "/api/native/clipboard"
        // Wave 4: the checkpoint list reads the session data dir's manifest folder, so it sits
        // behind the same firewall as the other disk-read doors.
        || path == "/api/checkpoints"
        // Wave 9: the mention doors read the workspace folder, so a foreign page may not walk it.
        || path == "/api/mentions/search"
        || path == "/api/mentions/read"
        // Wave 9: the per-model preset shelf and the reasoning probe read the data dir and the
        // weights header, so both sit behind the same firewall as the other disk-read doors.
        || path.starts_with("/api/models/preset")
        || path.starts_with("/api/models/thinking/")
}

/// A request that changes something on this machine. AUDIT3-002: the origin firewall used to be a list
/// of named routes, which meant a mutating route that was never added to the list was open to any page
/// that could reach the port. Reads stay as they were - a cross-origin page cannot read an answer this
/// server did not echo an origin for - but a write, a raise, a kill or a download needs the window's
/// own origin, listed or not.
pub(crate) fn mutating_method(method: &str) -> bool {
    matches!(method, "POST" | "PUT" | "PATCH" | "DELETE")
}

/// Origin is a firewall, not authentication. API reads are default-deny: only the health answer and
/// static font bytes are public. Every other API/V1 read, including engine state, logs and paths,
/// needs this boot's token; mutations always need it too.
pub(crate) fn request_requires_boot_token(method: &str, path: &str) -> bool {
    if path == "/admin/shutdown" {
        return true;
    }
    if mutating_method(method) {
        return true;
    }
    if path == "/api/health" || path == "/api/fonts" || path.starts_with("/api/fonts/") {
        return false;
    }
    path.starts_with("/api/") || path.starts_with("/v1/") || path == "/metrics"
}

/// The pure part of the existing Origin + boot-token gate. Keeping this decision separate lets an
/// offline test prove that a refused admin request cannot send the shutdown watch value.
pub(crate) struct RequestAuthDecision {
    pub origin_blocked: bool,
    pub token_blocked: bool,
    pub token_present: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GateDecision<R> {
    AuthRefuse(R),
    PlanRefuse,
    Proceed,
}

/// Authentication is decided first. Plan Mode is consulted only for an authenticated request whose
/// route policy actually needs the Plan Mode gate; an auth refusal never touches that closure.
pub(crate) fn auth_then_plan_gate<R>(
    auth: Result<(), R>,
    policy: tools::PlanRoutePolicy,
    check_plan_mode: impl FnOnce() -> bool,
) -> GateDecision<R> {
    if let Err(refusal) = auth {
        return GateDecision::AuthRefuse(refusal);
    }
    if matches!(
        &policy,
        tools::PlanRoutePolicy::Allow | tools::PlanRoutePolicy::InspectBody
    ) {
        return GateDecision::Proceed;
    }
    if check_plan_mode() {
        GateDecision::PlanRefuse
    } else {
        GateDecision::Proceed
    }
}

pub(crate) fn request_auth_decision(
    method: &str,
    path: &str,
    headers: &hyper::HeaderMap,
    boot_token: &str,
    bound_port: u16,
) -> Option<RequestAuthDecision> {
    // The raw drop-in routes have their own loopback Host/Origin and optional V1 key gate. The
    // internal boot token remains mandatory on every /api/* and /admin/* route.
    if proxy_v1::is_dropin_route(method, path) {
        return None;
    }
    let token_required = request_requires_boot_token(method, path);
    let origin_required = mutating_method(method) || guarded_route(path) || token_required;
    if !token_required {
        return None;
    }
    let has_origin = headers.get("origin").is_some();
    let origin_ok = !origin_required || !has_origin || origin_guard_ok_for_port(headers, bound_port);
    let token_given = headers
        .get("x-unstrata-token")
        .and_then(|header| header.to_str().ok())
        .map(str::to_string);
    let token_ok = token_given
        .as_deref()
        .map(|given| token_matches(given, boot_token))
        .unwrap_or(false);
    let origin_blocked = !origin_ok;
    let token_blocked = !token_ok;
    if !origin_blocked && !token_blocked {
        return None;
    }
    Some(RequestAuthDecision {
        origin_blocked,
        token_blocked,
        token_present: token_given.is_some(),
    })
}

pub(crate) fn auth_refusal_response(decision: &RequestAuthDecision) -> Response<BoxBody> {
    if !decision.origin_blocked && decision.token_blocked && decision.token_present {
        token_rejected()
    } else {
        forbidden_origin()
    }
}

/// The transcript family: the session list, the history alias, every session-scoped door and the
/// compat export. All of them answer from the person's own disk, so all of them sit behind the
/// origin firewall (see `guarded_route`) - and, for the reads among them, behind the boot token as
/// well: a browser always carries an Origin header, so a request WITHOUT one is a local process,
/// and a local process may read the transcripts only with this boot's token. This closes the bare
/// Host-header bypass that the origin firewall's fallback once allowed on these reads.
#[cfg(test)]
pub(crate) fn session_read_route(path: &str) -> bool {
    path == "/api/sessions"
        || path == "/api/history"
        || path.starts_with("/api/sessions/")
        || path.starts_with("/api/export/")
}

/// The per-model preset shelf and the reasoning probe read the data dir and the weights header,
/// so a client that is not a browser (no Origin header) may read them only with this boot's
/// token - the same demand the transcript family carries. A browser page is judged by the
/// origin firewall alone, exactly as before.
#[cfg(test)]
pub(crate) fn preset_read_route(path: &str) -> bool {
    path.starts_with("/api/models/preset") || path.starts_with("/api/models/thinking/")
}

/// Test-only token decision for session and preset reads.
#[cfg(test)]
pub(crate) fn session_read_needs_token(headers: &hyper::HeaderMap, boot_token: &str) -> bool {
    if headers.get("origin").is_some() {
        return false;
    }
    let given = headers
        .get("x-unstrata-token")
        .and_then(|h| h.to_str().ok())
        .unwrap_or("");
    !token_matches(given, boot_token)
}

/// How long a refused request is allowed to keep writing its body before the refusal goes back
/// anyway. Long enough for a browser's own POST payload, short enough that a socket which announces
/// a body and never sends one cannot hold a connection - and therefore a runtime worker - open.
pub(crate) const REFUSAL_DRAIN_MS: u64 = 250;

pub(crate) fn forbidden_origin() -> Response<BoxBody> {
    json(
        serde_json::json!({
            "status": "error",
            "error": "forbidden",
            "reason": "this route is this window's own: a page from another origin may not read the disk, run a command or drive the mouse",
            "note": format!("allowed origins: tauri://localhost, http://tauri.localhost, http://127.0.0.1:{}, http://localhost:{}; a client without an Origin header must carry a valid X-UnStrata-Token (minted per launch, delivered to the window at boot, never served over HTTP)", crate::api_port(), crate::api_port())
        }),
        StatusCode::FORBIDDEN,
    )
}

/// A fresh boot token, minted once per launch. Package 3: the bytes come from the OS entropy source
/// - `BCryptGenRandom` with the system-preferred RNG, the same provider the TLS stack reaches - so a
/// token is cryptographically unpredictable, not a clock reading folded through a hash. The old
/// SystemTime+PID+FNV recipe could be narrowed by an attacker who knew roughly when the window
/// opened; nothing about this boot's token is derivable now.
/// `UNSTRATA_V2_BOOT_TOKEN` overrides the mint strictly for isolated test harnesses: a Gate F stand
/// that must present the token over a raw socket cannot read it out of the running process, so the
/// harness names it in the environment of the instance it launches. The override is trimmed, capped
/// at 128 printable characters, and never logged.
pub fn new_boot_token() -> String {
    if let Ok(named) = std::env::var("UNSTRATA_V2_BOOT_TOKEN") {
        let trimmed: String = named.trim().chars().filter(|c| !c.is_control()).collect();
        if !trimmed.is_empty() && trimmed.len() <= 128 {
            return trimmed;
        }
    }
    let mut bytes = [0u8; 16];
    if os_random(&mut bytes) {
        let mut out = String::with_capacity(32);
        for byte in bytes {
            out.push_str(&format!("{byte:02x}"));
        }
        return out;
    }
    // Fail closed: a missing OS entropy source must never produce a predictable token.
    String::new()
}

/// The OS entropy source. Windows answers through `bcrypt.dll` - a system library, native FFI, no
/// new crate; the flag `BCRYPT_USE_SYSTEM_PREFERRED_RNG` means no handle and no state to manage.
/// Off Windows there is no bcrypt, and the caller falls back.
pub(crate) fn os_random(bytes: &mut [u8]) -> bool {
    #[cfg(target_os = "windows")]
    {
        #[link(name = "bcrypt")]
        extern "system" {
            fn BCryptGenRandom(handle: *mut core::ffi::c_void, buffer: *mut u8, len: u32, flags: u32) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        // Status codes are signed; 0 is BCRYPT_STATUS_SUCCESS.
        unsafe { BCryptGenRandom(core::ptr::null_mut(), bytes.as_mut_ptr(), bytes.len() as u32, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0 }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = bytes;
        false
    }
}

const TOKEN_COMPARE_MAX_BYTES: usize = 4096;

fn constant_time_digest_eq(left: &str, right: &str) -> subtle::Choice {
    use subtle::ConstantTimeEq;
    // Hash the same fixed-size buffer for every input. Longer keys are refused instead of making
    // hash time depend on key length; length equality is combined into the final Choice as well.
    let mut left_buffer = [0u8; TOKEN_COMPARE_MAX_BYTES];
    let mut right_buffer = [0u8; TOKEN_COMPARE_MAX_BYTES];
    let left_bytes = left.as_bytes();
    let right_bytes = right.as_bytes();
    let left_len = left_bytes.len().min(TOKEN_COMPARE_MAX_BYTES);
    let right_len = right_bytes.len().min(TOKEN_COMPARE_MAX_BYTES);
    for index in 0..TOKEN_COMPARE_MAX_BYTES {
        left_buffer[index] = if index < left_len { left_bytes[index] } else { 0 };
        right_buffer[index] = if index < right_len { right_bytes[index] } else { 0 };
    }
    let mut left_stream = crate::engine::moe_plan::Sha256Stream::new();
    left_stream.update(&left_buffer);
    let left_digest = left_stream.finish_hex();
    let mut right_stream = crate::engine::moe_plan::Sha256Stream::new();
    right_stream.update(&right_buffer);
    let right_digest = right_stream.finish_hex();
    let digest_equal = left_digest.as_bytes().ct_eq(right_digest.as_bytes());
    let lengths_equal = subtle::Choice::from(u8::from(left_bytes.len() == right_bytes.len()));
    let within_limit = subtle::Choice::from(u8::from(
        left_bytes.len() <= TOKEN_COMPARE_MAX_BYTES && right_bytes.len() <= TOKEN_COMPARE_MAX_BYTES
    ));
    digest_equal & lengths_equal & within_limit
}

pub(crate) fn constant_time_text_eq(left: &str, right: &str) -> bool {
    constant_time_digest_eq(left, right).into()
}

/// Compare two tokens without leaking their contents through an early mismatch. Empty tokens keep
/// the existing refusal contract, while both sides are still hashed before the final Choice is read.
pub(crate) fn token_matches(given: &str, expected: &str) -> bool {
    let nonempty = subtle::Choice::from(u8::from(!given.is_empty() && !expected.is_empty()));
    (constant_time_digest_eq(given, expected) & nonempty).into()
}

pub(crate) fn token_rejected() -> Response<BoxBody> {
    json(
        serde_json::json!({
            "status": "error",
            "error": "stale boot token",
            "reason": "the X-UnStrata-Token header is not this process's token; it is minted once per boot and never reused",
            "note": "ask the window for the current value through the get_boot_token IPC command"
        }),
        StatusCode::UNAUTHORIZED,
    )
}

/// The CORS answer for a preflight. Only an origin this app served gets an allow-origin echo, so a
/// foreign page learns that it is foreign instead of being handed a wildcard. The route never reads a
/// body on OPTIONS, so nothing here can be reached by a cross-origin POST that skipped the preflight.
pub(crate) fn preflight(headers: &hyper::HeaderMap, host_port: u16) -> Response<BoxBody> {
    let allowed = origin_guard_ok_for_port(headers, host_port);
    let origin = headers.get("origin").and_then(|h| h.to_str().ok()).unwrap_or("");
    let mut resp = Response::new(boxed(BufBody::new(Bytes::new())));
    *resp.status_mut() = StatusCode::NO_CONTENT;
    if allowed {
        if !origin.is_empty() {
            if let Ok(value) = HeaderValue::from_str(origin) {
                resp.headers_mut().insert("access-control-allow-origin", value);
            }
        }
        resp.headers_mut().insert(
            "access-control-allow-methods",
            HeaderValue::from_static("GET, POST, PATCH, DELETE, OPTIONS"),
        );
        resp.headers_mut().insert(
            "access-control-allow-headers",
            HeaderValue::from_static("content-type, x-unstrata-token, authorization, x-file-name"),
        );
        resp.headers_mut().insert("access-control-max-age", HeaderValue::from_static("3600"));
    }
    resp.headers_mut().insert("vary", HeaderValue::from_static("origin"));
    resp.headers_mut().insert("cache-control", HeaderValue::from_static(STATIC_NO_STORE));
    resp
}

/// The keep-awake ledger. A generation run or a tool cycle must not let the display blank or the
/// system idle timer fire mid-stream; the last body that leaves hands the policy back, so an error
/// path or a dropped body never leaves the machine pinned awake.
static AWAKE_BODIES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub(crate) fn enter_awake() {
    if AWAKE_BODIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        crate::win::keep_awake();
    }
}

pub(crate) fn exit_awake() {
    let left = AWAKE_BODIES.fetch_sub(1, std::sync::atomic::Ordering::Relaxed).saturating_sub(1);
    if left == 0 {
        crate::win::release_awake();
    }
}

/// How many bodies currently hold the keep-awake switch. The test reads it to prove that every exit
/// path - Stop, error, drop - puts the count back to zero.
pub(crate) fn awake_bodies() -> u32 {
    AWAKE_BODIES.load(std::sync::atomic::Ordering::Relaxed)
}

/// One hold on the keep-awake switch. It is handed back when the run ends, when it errors, when the
/// user presses Stop and when the reader simply goes away: the guard drops on every one of those
/// paths, so a torn stream never leaves the machine pinned awake.
pub(crate) struct AwakeGuard {
    held: bool,
}

impl AwakeGuard {
    pub(crate) fn new() -> Self {
        enter_awake();
        AwakeGuard { held: true }
    }

    /// Hands the hold back before the body is dropped. Returns how many bodies still hold the
    /// switch, so an exit path can report the ledger rather than assume the policy is free.
    pub(crate) fn release(&mut self) -> u32 {
        if self.held {
            self.held = false;
            exit_awake();
        }
        awake_bodies()
    }
}

impl Drop for AwakeGuard {
    fn drop(&mut self) {
        if self.held {
            self.held = false;
            exit_awake();
        }
    }
}

pub(crate) fn mime_for(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        // Windows hands a `.js` file to the mime registry as `text/plain`, and a module script that
        // arrives as plain text is refused by the page: this interface loads its modules by `<script
        // type="module">`, so the type is stated here rather than looked up.
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "txt" | "md" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// The cache promise every static answer carries. The UI is rewritten by this very app during a
/// self-development pass, and WebView2 keeps a disk cache of `index.html`, `app.js` and `style.css`;
/// a plain `no-store` was not enough on some builds - the page came back from the cache and showed
/// the old interface. `no-cache` forces a revalidate, `must-revalidate` forbids serving a stale copy
/// when the revalidate fails, and `no-store` forbids writing one at all.
pub const STATIC_NO_STORE: &str = "no-store, no-cache, must-revalidate";

/// Fonts are the one static thing that never changes: a `woff2` subset is named by its own hash and
/// is byte-identical across builds, so it may be kept for a year. Everything else stays `no-store`,
/// because this app rewrites its own UI during a self-development pass.
pub const FONT_IMMUTABLE: &str = "public, max-age=31536000, immutable";

/// The cache promise a static answer carries: fonts may be kept, everything else may not.
pub(crate) fn cache_for(rel: &str) -> &'static str {
    match rel.rsplit('.').next().unwrap_or("") {
        "woff2" | "woff" => FONT_IMMUTABLE,
        _ => STATIC_NO_STORE,
    }
}



/// Is this URI asking for the shipped interface by name? `/ui`, `/ui/` and everything under it. The
/// root already answers from `Release/ui`, so this prefix is the explicit way to name the same
/// folder; the legacy absolute asset URLs (`/assets/...`, `/unstrata-v2.js`) resolve against
/// `Release/ui` whether they arrive bare or under `/ui/`.
pub(crate) fn ui_prefixed_request(uri: &str) -> Option<&str> {
    if uri == "/ui" || uri == "/ui/" {
        return Some("");
    }
    uri.strip_prefix("/ui/")
}

/// Static files are read once per change: the fingerprint (size + mtime) re-reads a file that was
/// rewritten, so the no-store headers stay honest and the UI is never resurrected from a cache.
pub(crate) static STATIC_CACHE: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<PathBuf, (u64, Bytes)>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

pub(crate) fn fingerprint(path: &Path) -> Option<u64> {
    let meta = path.metadata().ok()?;
    let mtime = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_millis() as u64;
    Some(mtime ^ (meta.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

/// The window is served over plain HTTP on loopback by this server, not by Tauri's asset protocol, so
/// the policy travels as a header - a `csp` entry in `tauri.conf.json` would never reach it. The page
/// renders model output, crawled web text and other applications' window titles, and it sits next to a
/// shell door and a file-write door on the same port, so this is the line that keeps a crafted link or
/// snippet out of a script context: no inline script anywhere (the five boot blocks `index.html` used
/// to carry are files under `/boot/` now), no plugin object, no framing, no form post, and no
/// destination but this origin plus the loopback engine and voice ports. Inline *styles* stay allowed
/// because the theme engine writes a style element and KaTeX paints one.
pub const UI_CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; \
    img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self' http://127.0.0.1:*; \
    worker-src 'self' blob:; manifest-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; \
    form-action 'none'";

/// Every answer this server gives carries the same four headers. A missing one is a finding, not a
/// detail: `nosniff` is what stops a text file being run as script, and the referrer line is what stops
/// a loopback URL leaking into whatever link the user clicks next.
pub(crate) fn security_headers(mut resp: Response<BoxBody>) -> Response<BoxBody> {
    let headers = resp.headers_mut();
    headers.insert("content-security-policy", HeaderValue::from_static(UI_CSP));
    headers.insert("x-content-type-options", HeaderValue::from_static("nosniff"));
    headers.insert("referrer-policy", HeaderValue::from_static("no-referrer"));
    headers.insert("x-frame-options", HeaderValue::from_static("DENY"));
    resp
}

pub(crate) fn serve_static(ui_root: &Path, uri: &str) -> Response<BoxBody> {
    let rel = uri.trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };
    let Some(root) = tools::canonical_root(ui_root) else {
        return json(serde_json::json!({ "error": "the UI root could not be canonicalized" }), StatusCode::FORBIDDEN);
    };
    let mut candidate = root.clone();
    for part in rel.split(['/', '\\']) {
        match part {
            "" | "." => continue,
            ".." => {
                candidate.pop();
            }
            p => candidate.push(p),
        }
    }
    if !candidate.starts_with(&root) || (candidate.exists() && tools::path_has_reparse_point(&candidate, false)) {
        return json(serde_json::json!({ "error": "path escapes the UI folder" }), StatusCode::FORBIDDEN);
    }
    let Ok(real) = candidate.canonicalize() else {
        return json(serde_json::json!({ "error": "file not found", "path": rel }), StatusCode::NOT_FOUND);
    };
    if !real.starts_with(&root) || !real.is_file() || tools::path_has_reparse_point(&real, false) {
        return json(serde_json::json!({ "error": "path escapes the UI folder" }), StatusCode::FORBIDDEN);
    }
    let key = real.clone();
    let fp = fingerprint(&real);
    {
        let cache = STATIC_CACHE.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((seen, bytes)) = cache.get(&key) {
            if fp == Some(*seen) {
                return security_headers(
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", mime_for(rel))
                        .header("cache-control", cache_for(rel))
                        .body(boxed(BufBody::new(bytes.clone())))
                        .unwrap_or_else(|_| fallback_error()),
                );
            }
        }
    }
    let raw = match std::fs::read(&real) {
        Ok(raw) => raw,
        Err(_) => return json(serde_json::json!({ "error": "file not found", "path": rel }), StatusCode::NOT_FOUND),
    };
    let bytes = Bytes::from(raw);
    if let Some(seen) = fp {
        let mut cache = STATIC_CACHE.lock().unwrap_or_else(|p| p.into_inner());
        cache.insert(key, (seen, bytes.clone()));
    }
    security_headers(
        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", mime_for(rel))
            .header("cache-control", cache_for(rel))
            .body(boxed(BufBody::new(bytes)))
            .unwrap_or_else(|_| fallback_error()),
    )
}

/// A body is read whole or refused outright - never truncated. Silently cutting a payload is how
/// the engine answered "No messages provided": an empty body looks like an empty request. A frame
/// that arrives with an error is therefore a refusal (`Broken`), not an empty `Ok`.
pub(crate) enum BodyRead {
    Ok(Bytes),
    TooLarge,
    Broken,
}

pub(crate) async fn read_body(req: &mut Request<Incoming>) -> BodyRead {
    use http_body_util::BodyExt;
    const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;
    let mut chunks: Vec<Bytes> = Vec::new();
    let mut total: usize = 0;
    loop {
        match req.body_mut().frame().await {
            // Trailers and other non-data frames are ignored; only the bytes matter.
            Some(Ok(frame)) => {
                if let Ok(data) = frame.into_data() {
                    total += data.len();
                    if total > MAX_BODY_BYTES {
                        return BodyRead::TooLarge;
                    }
                    chunks.push(data);
                }
            }
            // The stream broke mid-body. Handing the engine an empty buffer here is what produced
            // "400 Invalid request: No messages provided", so the request is refused by name.
            Some(Err(_)) => return BodyRead::Broken,
            None => break,
        }
    }
    BodyRead::Ok(Bytes::from(chunks.concat()))
}

/// `\r\n` and bare `\r` become `\n`; existing `\n` are kept exactly. Applied to message strings
/// only, so JSON structure is untouched and no line break is ever cut. The live chat path forwards
/// bytes untouched (see `forward_body`), so this stays a UI contract pinned by tests rather than a
/// rewrite of the request the engine receives.
#[cfg(test)]
pub(crate) fn normalize_newlines(value: &mut Value) {
    match value {
        Value::String(text) => {
            if text.contains('\r') {
                *text = text.replace("\r\n", "\n").replace('\r', "\n");
            }
        }
        Value::Array(items) => {
            for item in items.iter_mut() {
                normalize_newlines(item);
            }
        }
        Value::Object(map) => {
            for (_key, item) in map.iter_mut() {
                normalize_newlines(item);
            }
        }
        _ => {}
    }
}

/// The generation body with its newlines normalised. An unparseable body is forwarded untouched
/// rather than rewritten, so a malformed request fails at the engine, not here. Test-only: the
/// live path forwards raw bytes, and the newline contract is enforced in the UI layer.
#[cfg(test)]
pub(crate) fn normalize_body(raw: Bytes) -> Bytes {
    let text = String::from_utf8_lossy(&raw);
    match serde_json::from_str::<Value>(&text) {
        Ok(mut value) => {
            normalize_newlines(&mut value);
            Bytes::from(value.to_string())
        }
        Err(_) => raw,
    }
}

/// The engine base. In embedded mode this is this app's own port; in external mode it is the
/// endpoint the person saved. Only ever one of those two - the dead official address is not here.
pub(crate) fn engine_base() -> String {
    let slot = EXTERNAL_BASE.lock().unwrap_or_else(|p| p.into_inner());
    if !slot.is_empty() {
        return slot.clone();
    }
    drop(slot);
    if external_mode() {
        return String::new();
    }
    format!("http://127.0.0.1:{}/v1", engine::engine_port())
}

/// The external OpenAI-compatible base while the backend is `external`. Empty means embedded, so
/// every proxy path keeps reading this app's own port.
pub(crate) static EXTERNAL_BASE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
static EXTERNAL_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_external_base(base: Option<&str>) {
    let mut slot = EXTERNAL_BASE.lock().unwrap_or_else(|p| p.into_inner());
    match base {
        Some(b) => *slot = b.trim_end_matches('/').to_string(),
        None => slot.clear(),
    }
    drop(slot);
    EXTERNAL_MODE.store(base.is_some(), std::sync::atomic::Ordering::Release);
}

/// A hand-edited external profile can name no endpoint. Keep the mode external even then: an empty
/// base is an error to show, never permission to fall back to this app's local engine port.
pub(crate) fn set_external_mode(enabled: bool) {
    EXTERNAL_MODE.store(enabled, std::sync::atomic::Ordering::Release);
}

/// Stage 3B: rewrite a chat body's model name to the external profile's stored model id, when one
/// is stored. `model` is a standard OpenAI field, so the rewrite rides under the allow-list and
/// never widens it; with no override the body is untouched. The local engine never reaches here -
/// the getter answers None while the backend is embedded.
pub(crate) fn external_model_patch(body: &mut Value) {
    if let Some(model) = engine::external_model_override() {
        body["model"] = Value::String(model);
    }
}

/// Whether the host is pointing at an external provider right now. The saved base is the only
/// source: an empty slot means the embedded core on this app's own port.
pub(crate) fn external_mode() -> bool {
    EXTERNAL_MODE.load(std::sync::atomic::Ordering::Acquire)
        || !EXTERNAL_BASE.lock().unwrap_or_else(|p| p.into_inner()).is_empty()
}

/// The provider's own model id, read from its OpenAI model list by the probe below. Empty until the
/// provider answers, so a screen can print a name only when the provider itself named it.
pub(crate) static EXTERNAL_MODEL: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

pub(crate) fn external_model_id() -> String {
    EXTERNAL_MODEL.lock().unwrap_or_else(|p| p.into_inner()).clone()
}

/// Forget the provider's model id. Called when the liveness probe finds the provider not answering,
/// so no surface can keep printing the name of a server that did not answer.
fn clear_external_model() {
    *EXTERNAL_MODEL.lock().unwrap_or_else(|p| p.into_inner()) = String::new();
}

/// Whether the engine the host points at answers at this moment. Embedded is this app's own port,
/// so a socket probe is enough. External is somebody else's server on somebody else's port, so the
/// probe is the OpenAI model list on the saved endpoint - a port check on 8080 would call a live
/// provider dead and drop the engine state every 1.5 s. The same read carries the provider's model
/// id back to the routes, because that id is the provider's fact, not this app's guess.
pub(crate) async fn engine_answers() -> bool {
    if external_mode() {
        if engine_base().is_empty() {
            clear_external_model();
            return false;
        }
        let Ok(resp) = engine::with_engine_auth(buffered_client().get(format!("{}/models", engine_base())))
            .timeout(BUFFERED_TIMEOUT)
            .send()
            .await
        else {
            // The provider did not answer. A name it gave earlier is a memory of a server that is
            // no longer there: the field is cleared, exactly as the /api/engine comment promises
            // ("an empty field is honest, a remembered name is not").
            clear_external_model();
            return false;
        };
        if !resp.status().is_success() {
            clear_external_model();
            return false;
        }
        let value = match crate::net_guards::bounded_io::read_response_capped(resp, 8 * 1024 * 1024).await {
            Ok(raw) => serde_json::from_slice::<Value>(&raw).unwrap_or(Value::Null),
            Err(_) => Value::Null,
        };
        let id = value["data"][0]["id"].as_str().unwrap_or("");
        *EXTERNAL_MODEL.lock().unwrap_or_else(|p| p.into_inner()) = String::from(id);
        return true;
    }
    // The no-state compatibility probe is external-only. Embedded callers must use the state-aware
    // probe below, which proves both the tracked child and its listener ownership.
    false
}

/// Embedded liveness with the tracked launch, its intentional-stop token and its listener owner.
pub(crate) async fn local_engine_answers(state: &AppState) -> bool {
    let launch = {
        let slot = state.engine_running.lock().unwrap_or_else(|p| p.into_inner());
        slot.as_ref().map(|running| {
            (
                running.pid,
                if running.port == 0 { engine::engine_port() } else { running.port },
                running.launch_generation,
                running.intentional_stop.clone(),
            )
        })
    };
    let Some((pid, port, generation, intentional_stop)) = launch else { return false; };
    if intentional_stop.load(std::sync::atomic::Ordering::Acquire) || !engine::launch_generation_is_current(generation) {
        return false;
    }
    if !engine::process_alive(pid) {
        return false;
    }
    engine::port_open_async(port).await && engine::port_owned_by_pid(pid, port)
}

/// State-aware liveness: external providers keep their existing endpoint probe, while embedded
/// engines never treat an unrelated loopback listener as our managed engine.
pub(crate) async fn engine_answers_for_state(state: &AppState) -> bool {
    if external_mode() {
        engine_answers().await
    } else {
        local_engine_answers(state).await
    }
}

/// Restore the saved backend at cold start. `data\engine_backend.json` is the only copy that
/// survives a restart: an external endpoint is written back into memory and the engine is reported
/// Running, so a chat opened right after a reboot reaches the provider instead of raising this
/// release's own core. A missing endpoint stays an explicit external-mode error, never a local fallback.
pub(crate) fn init_external_base(state: &AppState) {
    let (backend, endpoint) = engine::backend_of(&state.exe_dir, &state.data_dir);
    if backend != "external" {
        set_external_base(None);
        engine::set_external_key(None);
        engine::set_model_override(None);
        return;
    }
    let Some(base) = endpoint else {
        set_external_base(None);
        set_external_mode(true);
        {
            let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
            status.phase = "Stopped";
            status.pid = 0;
            status.config = String::new();
            status.launcher = String::new();
            status.engine = String::new();
            status.note = String::from("External provider is selected but no endpoint is saved. Open Models and enter an endpoint; no local engine was raised.");
        }
        crate::log(&state.data_dir, "cold start: backend is external but no endpoint is saved; external mode stays explicit\n");
        return;
    };
    set_external_base(Some(&base));
    // Stage 3B: the profile's key, model override and StrictOpenAi switch ride with the endpoint
    // out of the same file, so a cold start restores the whole card, not just the URL.
    let saved = engine::read_json(&state.data_dir.join(engine::BACKEND_FILE));
    engine::set_external_key(saved["apiKey"].as_str().map(str::trim).filter(|s| !s.is_empty()));
    engine::set_model_override(saved["modelId"].as_str().map(str::trim).filter(|s| !s.is_empty()));
    strict_openai::set_enabled(saved["strictOpenAi"].as_bool().unwrap_or(true));
    state.mark_external_up();
    {
        let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
        status.phase = "Running";
        status.pid = 0;
        status.config = String::new();
        status.launcher = String::new();
        status.engine = String::from(base.as_str());
        status.note = format!("External provider {base}: restored from data\\engine_backend.json; no subprocess was raised.");
    }
    crate::log(&state.data_dir, &format!("cold start: external provider restored: {base}\n"));
}


pub(crate) mod audit;
pub(crate) mod extract;
pub(crate) mod prompt;
pub(crate) mod proxy_v1;
pub(crate) mod roles;
pub(crate) mod sandbox;
pub(crate) mod hooks;
pub(crate) mod tools;
pub(crate) mod ast_api;
pub(crate) mod verify_tools;
pub(crate) mod web;
pub(crate) mod staging;
pub(crate) mod extract_more;
pub(crate) mod extract_office;
pub(crate) mod extract_archive;
pub(crate) mod extract_cache;
pub(crate) mod extract_pdf;
pub(crate) mod extract_media;
pub(crate) mod attach;
pub(crate) mod think_loop;
// Stage 2A: the StrictOpenAi allow-list that sanitizes chat payloads bound for an external
// OpenAI-compatible endpoint. The local managed worker never passes through it.
pub(crate) mod strict_openai;
pub(crate) mod register;
pub(crate) mod vault;
// The System Monitor's Storage & Disk Speed card: fixed-drive census and the unbuffered read benchmark.
pub(crate) mod disk_bench;
// Stage 3: the folder-based modular tool loader. `Release\tools\<tool_id>\tool.json` is the whole
// installation, so this is the one place the release asks the disk what tools exist.
pub(crate) mod modular_tools;
// Stage 3: persistent module lifecycle, optional managed runtimes and outgoing MCP configuration.
pub(crate) mod modules_registry;
pub(crate) mod managed_runtimes;
// The faces the person imports. `compat/fonts.rs` answers which stacks exist; this file moves the
// bytes of a `.ttf`, `.otf` or `.woff2` into `Release\data\fonts\` and serves them back to an
// `@font-face`. It is deliberately not the shipped `Release\ui\fonts` folder: that one is tracked
// content, and a window must never be able to rewrite the assets it was installed with.
pub(crate) mod fonts;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod chaos;
#[cfg(test)]
mod stream_tests;

pub use prompt::auto_raise;
pub use prompt::SYSTEM_DIRECTIVE_FILE;

// The split files share one module namespace: every helper below is reachable from every
// file, so a route handler in mod.rs can call the reader in web.rs and the extractor can
// call the path guard in tools.rs without a chain of explicit imports.
pub(crate) use extract::*;
pub(crate) use prompt::*;
pub(crate) use tools::*;
pub(crate) use web::*;

/// Task C2.1, unified in Package 3: dictation through the bundled whisper binary. The browser sends
/// 16 kHz mono WAV bytes; each request gets a unique RAII-guarded file under `Release\data\temp` and `Release\bin\whisper-cli.exe`
/// reads them back with `-nt -np`, so no timestamp or progress line can pollute the transcript. The
/// model is looked for ONLY in `Release\models\` - the old split that searched `Release\bin\models\`
/// is gone, and so is the mandatory Python bridge: :47932 is never raised, never listened on and
/// never forwarded to, which means a machine without Python keeps dictation. Nothing here raises the
/// engine, touches the weights folder's contents or opens a network socket.
/// The model file names this release accepts, in the order it tries them. `ggml-base.bin` is the
/// name the whisper.cpp downloads carry; `whisper-base.bin` is the older shipped name; the tiny
/// family is the fallback for a machine that cannot hold base.
pub const WHISPER_MODEL_NAMES: &[&str] = &["ggml-base.bin", "whisper-base.bin", "ggml-tiny.bin", "ggml-tiny.en.bin"];

/// The whisper-cli binary and the model file it would run, exactly as the routes will use them.
/// The model search is `Release\models\` only; a `ggml-tiny*` wildcard is included so any tiny
/// variant on disk is found, but the fixed names above are tried first.
pub(crate) fn voice_paths(state: &AppState) -> (std::path::PathBuf, std::path::PathBuf) {
    let cli = state.exe_dir.join("bin").join("whisper-cli.exe");
    let models = state.exe_dir.join("models");
    for name in WHISPER_MODEL_NAMES {
        let candidate = models.join(name);
        if candidate.is_file() {
            return (cli, candidate);
        }
    }
    // The tiny wildcard: any `ggml-tiny*.bin` the folder holds, in name order so the answer is stable.
    if let Ok(read) = std::fs::read_dir(&models) {
        let mut tiny: Vec<std::path::PathBuf> = read
            .flatten()
            .map(|entry| entry.path())
            .filter(|p| {
                p.file_name()
                    .map(|n| {
                        let text = n.to_string_lossy().to_ascii_lowercase();
                        text.starts_with("ggml-tiny") && text.ends_with(".bin")
                    })
                    .unwrap_or(false)
            })
            .collect();
        tiny.sort();
        if let Some(first) = tiny.into_iter().next() {
            return (cli, first);
        }
    }
    // Nothing found: report the canonical name so the reason and the screen have something to point at.
    (cli, models.join("ggml-base.bin"))
}

pub(crate) fn voice_reason(have_cli: bool, have_model: bool) -> String {
    if !have_cli {
        "whisper-cli.exe is not in Release\\bin, so dictation stays with the browser".to_string()
    } else if !have_model {
        format!(
            "no Whisper model in Release\\models (looked for {} and ggml-tiny*.bin)",
            &WHISPER_MODEL_NAMES[..2].join(", ")
        )
    } else {
        String::new()
    }
}

pub(crate) fn voice_availability(state: &AppState) -> Value {
    let (cli, model) = voice_paths(state);
    let have_cli = cli.is_file();
    let have_model = model.is_file();
    serde_json::json!({
        "available": have_cli && have_model,
        "exe": have_cli,
        "model": have_model,
        "cli_path": cli.to_string_lossy(),
        "model_path": model.to_string_lossy(),
        "modelNames": Value::Array(WHISPER_MODEL_NAMES.iter().map(|n| Value::String(n.to_string())).collect()),
        "reason": voice_reason(have_cli, have_model),
    })
}

/// The argv the bundled binary runs with, built in one place so the flag set can be read and pinned
/// by a test. `-m` and `-f` name the model and the recording. `-ng` is the flag `whisper-cli --help`
/// prints as `-ng, --no-gpu`: it keeps transcription on the processor. That is not a preference here.
/// `llama-server` is already holding the CUDA context, and on a 16 GB card a second process asking
/// whisper's ggml backend for VRAM either fails or pushes the loaded weights out - an OOM in the chat
/// the person was not even looking at. `-nt` and `-np` keep timestamps and progress lines out of the
/// stdout this route hands back as the transcript, and `--language auto` lets a non-English speaker dictate
/// without the host guessing a language.
pub(crate) fn whisper_argv(model: &Path, wav: &Path) -> Vec<String> {
    vec![
        String::from("-m"),
        model.to_string_lossy().to_string(),
        String::from("-f"),
        wav.to_string_lossy().to_string(),
        String::from("--language"),
        String::from("auto"),
        String::from("-ng"),
        String::from("-nt"),
        String::from("-np"),
    ]
}

/// The folder `whisper-cli.exe` is started from: its own `Release\bin`. Two reasons, both real. The
/// binary pulls `whisper.dll` and the `ggml*.dll` set that sits beside it, so starting it with the
/// engine folder as its working directory is how it ends up answering against a ggml build that is
/// not the one it shipped with. And anything it writes on the way - a stray output file, a relative
/// path taken from argv - then lands in the engine folder rather than in the app's own temp area.
/// A cli path with no parent (impossible for a real file) falls back to the process's own directory.
pub(crate) fn whisper_workdir(cli: &Path) -> PathBuf {
    match cli.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.to_path_buf(),
        _ => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    }
}

pub(crate) const VOICE_UPLOAD_MAX_BYTES: usize = 16 * 1024 * 1024;
static TEMP_MIC_MARK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// One request's recording. The guard removes the file on every exit path, including cancellation.
pub(crate) struct TempMicFile {
    path: PathBuf,
}

impl TempMicFile {
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempMicFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub(crate) fn create_temp_mic(data_dir: &Path, bytes: &[u8]) -> Result<TempMicFile, String> {
    use std::io::Write as _;
    let folder = data_dir.join("temp");
    std::fs::create_dir_all(&folder).map_err(|err| format!("the recording temp folder could not be made: {err}"))?;
    if crate::path_gate::path_has_reparse_point(&folder, true) {
        return Err(String::from("the recording temp folder or one of its ancestors is a reparse point"));
    }
    for _ in 0..128 {
        let mark = TEMP_MIC_MARK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = folder.join(format!("mic-{}-{}.wav", std::process::id(), mark));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut file) => {
                let guard = TempMicFile { path };
                file.write_all(bytes).and_then(|_| file.flush()).map_err(|err| format!("Could not write the recording: {err}"))?;
                return Ok(guard);
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(format!("Could not write the recording: {err}")),
        }
    }
    Err(String::from("Could not allocate a unique recording file"))
}

pub(crate) async fn transcribe(state: &AppState, wav: &[u8]) -> Value {
    let status = voice_availability(state);
    if status["available"] != Value::Bool(true) {
        return serde_json::json!({ "text": "", "available": false, "reason": status["reason"] });
    }
    if wav.is_empty() {
        return serde_json::json!({ "text": "", "available": true, "reason": "The recording was empty." });
    }
    if wav.len() > VOICE_UPLOAD_MAX_BYTES {
        return serde_json::json!({ "text": "", "available": true, "reason": "The recording exceeds the 16 MB upload ceiling." });
    }
    let temp = match create_temp_mic(&state.data_dir, wav) {
        Ok(temp) => temp,
        Err(reason) => return serde_json::json!({ "text": "", "available": true, "reason": reason }),
    };
    let (cli, model) = voice_paths(state);
    let argv = whisper_argv(&model, temp.path());
    let workdir = whisper_workdir(&cli);
    let spec = crate::process_runner::ProcessSpec::new(&cli, &workdir, std::time::Duration::from_secs(20))
        .args(argv)
        .output_caps(1024 * 1024, 1024 * 1024);
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    match crate::process_runner::run_async(spec, cancel).await {
        Ok(output) if output.timed_out => serde_json::json!({ "text": "", "available": true, "reason": "whisper ran past its 20 s budget; nothing was returned." }),
        Ok(output) if output.cancelled => serde_json::json!({ "text": "", "available": true, "reason": "whisper was cancelled; nothing was returned." }),
        Ok(output) if output.exit_code != 0 => serde_json::json!({
            "text": "",
            "available": true,
            "reason": format!("whisper-cli exited with code {}; nothing was returned.", output.exit_code),
            "stderr": output.stderr_text().trim().to_string(),
        }),
        Ok(output) => {
            if let Some(reason) = output.cleanup_error {
                return serde_json::json!({ "text": "", "available": true, "reason": format!("whisper-cli could not run: {reason}") });
            }
            let text = output.stdout_text().trim().to_string();
            serde_json::json!({
                "text": text,
                "available": true,
                "reason": if text.is_empty() { "whisper answered no text".to_string() } else { String::new() },
                "stderr": output.stderr_text().trim().to_string(),
            })
        }
        Err(err) => serde_json::json!({ "text": "", "available": true, "reason": format!("whisper-cli could not run: {err}") }),
    }
}

#[cfg(test)]
mod voice_exit_code_tests {
    use super::*;

    #[tokio::test]
    async fn whisper_nonzero_exit_is_not_a_clean_transcription() {
        let root = std::env::temp_dir().join(format!("unstrata-voice-exit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let exe = root.join("Release");
        let data = root.join("data");
        std::fs::create_dir_all(exe.join("bin")).expect("fake bin");
        std::fs::create_dir_all(exe.join("models")).expect("fake models");
        std::fs::copy(std::env::current_exe().expect("test executable"), exe.join("bin").join("whisper-cli.exe"))
            .expect("fake whisper executable");
        std::fs::write(exe.join("models").join("ggml-base.bin"), b"fixture").expect("fake model");
        let state = AppState::new(exe, data);
        let value = transcribe(&state, b"RIFF fixture").await;
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(value["text"], "");
        assert!(
            value["reason"].as_str().unwrap_or("").contains("exit"),
            "a failed child must not be reported as a clean transcription: {value}"
        );
    }
}

/// Percent-decode one query value. A malformed escape is kept verbatim rather than dropped, so a
/// pattern containing a literal `%` still searches for what the user typed.
/// The engine's own root. `/metrics` lives here, at the root of the port - the engine has no
/// `/v1/metrics`, so a poller built on `engine_base()` gets a 404 from a healthy engine. In external
/// mode the root is the saved endpoint with its `/v1` suffix removed, so the rates come from the
/// provider that is actually answering.
pub(crate) fn engine_root() -> String {
    let base = engine_base();
    match base.strip_suffix("/v1") {
        Some(root) => root.to_string(),
        None => base,
    }
}

/// The counters this app answers on `/metrics`, `/api/engine/metrics` and `/v1/metrics`. While the
/// engine is up this is the engine's own sample, taken by the watch task; while it is down the
/// answer is still 200 with the reason, so a background poller never reads a 404 as a failure and
/// never gets a made-up zero where a measurement is missing.
pub(crate) fn metrics_payload(state: &AppState) -> Value {
    let sample = compat::engine_metrics();
    if sample.is_object() {
        return sample;
    }
    let status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner()).clone();
    serde_json::json!({
        "engine": { "status": String::from(status.phase) },
        "requests": [],
        "slots": [],
        "note": "The engine is not up, so no token rate and no expert set are measured here. A stopped engine reports nothing measured, never a zero."
    })
}

/// The client `/api/engine/metrics` reads the engine's own port with: 500 ms for the whole exchange,
/// 300 ms to connect. A wedged engine must not hold the UI's answer open, so this client is not the
/// shared one - the proxies keep their own timeouts.
static METRICS_CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();

fn metrics_client() -> &'static reqwest::Client {
    METRICS_CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            // Only the embedded engine is ever read through this client (an external provider is
            // refused above), so the request is always to 127.0.0.1 and never to a proxy.
            .no_proxy()
            .tcp_nodelay(true)
            .timeout(Duration::from_millis(500))
            .connect_timeout(Duration::from_millis(300))
            .build()
            .expect("engine metrics client configuration")
    })
}

/// The five numbers the telemetry tiles read, all null. A number the engine did not report is null,
/// never a zero: a zero would be an invented measurement.
fn metrics_blank(source: &str, backend: &str, status: &str, note: String) -> Value {
    serde_json::json!({
        "source": source,
        "backend": backend,
        "status": status,
        "measured": false,
        "decode_tok_s": null,
        "prefill_tok_s": null,
        "kv_used_tokens": null,
        "kv_max_tokens": null,
        "active_slots": null,
        "note": note
    })
}

/// One number out of the engine's `live` block, trying the spellings the engine has used. The first
/// number wins; nothing reported is nothing, so the answer is null rather than a guess.
fn live_number(body: &Value, names: &[&str]) -> Value {
    for name in names {
        let value = &body["live"][name];
        if value.is_number() {
            return value.clone();
        }
    }
    Value::Null
}

/// The compact form `/api/engine/metrics` answers (spec v5.1, Block 2.2): the engine's raw body is
/// never handed to the WebView, only these five numbers plus where they came from.
fn compact_metrics(body: &Value, source: &str) -> Value {
    serde_json::json!({
        "source": source,
        "backend": "embedded",
        "status": "Running",
        "measured": true,
        "measuredAt": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|span| span.as_millis() as u64)
            .unwrap_or(0),
        "decode_tok_s": live_number(body, &["tok_s", "tok_s_mean", "decode_tok_s"]),
        "prefill_tok_s": live_number(body, &["prefill_tok_s_mean", "prefill_tok_s", "prefill_tok_s"]),
        "kv_used_tokens": live_number(body, &["context_tokens", "kv_used_tokens", "prompt_total"]),
        "kv_max_tokens": live_number(body, &["context_max", "kv_max_tokens", "ctx_capacity"]),
        "active_slots": live_number(body, &["running", "active_slots", "slots_active"])
    })
}

/// `GET /api/engine/metrics` (spec v5.1, Block 2.2). The WebView never opens port 8080: this process
/// reads the engine's own `/metrics` and hands back the compact numbers. Only an embedded backend
/// whose status is Running is read; anything else answers 200 with the reason and null numbers, so a
/// background poller never treats a stopped engine as a failed request.
async fn engine_metrics_proxy(state: &AppState) -> (Value, u16) {
    let source = format!("{}/metrics", engine_root());
    let (backend, _) = engine::backend_of(&state.exe_dir, &state.data_dir);
    let phase = String::from(
        state
            .engine_status
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .phase,
    );
    if backend != "embedded" {
        return (
            metrics_blank(
                "none",
                backend,
                phase.as_str(),
                String::from("An external provider is not this app's own engine, so no local port is read here."),
            ),
            200,
        );
    }
    if phase != "Running" {
        return (
            metrics_blank(
                source.as_str(),
                "embedded",
                phase.as_str(),
                format!("The embedded engine is {phase}; its metrics port is not read while it is not Running."),
            ),
            200,
        );
    }
    // The key rides with the request: the engine is raised with --api-key-file, and a keyless probe
    // is answered 401 - which spams the engine's own log on every UI poll and hides the failures
    // that matter behind a wall of "unauthorized". With the key the answer is the engine's own:
    // numbers when the build serves /metrics, an honest 501/404 sentence when it does not.
    let _probe_guard = match try_loopback_probe_guard() {
        Some(guard) => guard,
        None => {
            return (
                metrics_blank(
                    source.as_str(),
                    "embedded",
                    "Running",
                    String::from("A loopback engine probe is already in flight; no overlapping request was started."),
                ),
                200,
            );
        }
    };
    let answer = match engine::with_local_engine_auth(metrics_client().get(&source)).send().await {
        Err(err) => metrics_blank(
            source.as_str(),
            "embedded",
            "Running",
            format!("The engine's own /metrics did not answer within 500 ms: {err}"),
        ),
        Ok(response) => {
            let code = response.status().as_u16();
            if code != 200 {
                metrics_blank(
                    source.as_str(),
                    "embedded",
                    "Running",
                    format!("The engine's own /metrics answered {code}, so nothing is measured here."),
                )
            } else {
                match crate::net_guards::bounded_io::read_response_capped(response, 4 * 1024 * 1024).await {
                    Ok(raw) => match serde_json::from_slice::<Value>(&raw) {
                        Ok(body) => compact_metrics(&body, source.as_str()),
                        Err(err) => metrics_blank(
                            source.as_str(),
                            "embedded",
                            "Running",
                            format!("The engine's own /metrics answered with text that is not JSON: {err}"),
                        ),
                    },
                    Err(crate::net_guards::bounded_io::ReadCapError::TooLarge(limit)) => metrics_blank(
                        source.as_str(),
                        "embedded",
                        "Running",
                        format!("The engine's own /metrics exceeded the {limit}-byte limit."),
                    ),
                    Err(crate::net_guards::bounded_io::ReadCapError::Transport(err)) => metrics_blank(
                        source.as_str(),
                        "embedded",
                        "Running",
                        format!("The engine's own /metrics body could not be read: {err}"),
                    ),
                }
            }
        }
    };
    (answer, 200)
}

/// The UI state file (data/ui_state.json) and the door that read and patched it were retired in
/// Batch 2: the window keeps its choices behind /api/ui/settings, and nothing in the shipped page or
/// the engine ever asked /api/state a question. The theme names, the rail width range, the panel list
/// and the mic languages went with it - they existed only to validate that door body.
/// The streaming client: a generation may run for minutes, so its read timeout is 300 s.
pub(crate) fn client() -> &'static reqwest::Client {
    &shared_clients().0
}

/// The buffered client: proxies, polls and aborts. 20 s total, 800 ms to connect.
pub(crate) fn buffered_client() -> &'static reqwest::Client {
    &shared_clients().1
}
/// A body over a generated stream of SSE frames. Errors end the stream; they never panic inside a
/// request, because a panic here would reset the connection instead of closing the event stream.
pub(crate) struct SseBody {
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, ApiError>> + Send>>,
    finished: bool,
    /// UI Overhaul 4: the anti-sleep hold this body carries while it streams. The generation stream
    /// takes one hold at construction and lets it go with the last frame - or with the body itself
    /// when a client walks away mid-answer, so a dead connection can never leave the machine awake.
    guard: Option<crate::sleep_guard::Guard>,
}

impl SseBody {
    fn end_guard(&mut self) {
        if let Some(guard) = self.guard.take() {
            drop(guard);
        }
    }
}

impl Drop for SseBody {
    fn drop(&mut self) {
        self.end_guard();
    }
}

impl hyper::body::Body for SseBody {
    type Data = Bytes;
    type Error = ApiError;

    fn poll_frame(self: Pin<&mut SseBody>, cx: &mut Context<'_>) -> Poll<Option<Result<Frame<Bytes>, ApiError>>> {
        let this = self.get_mut();
        if this.finished {
            return Poll::Ready(None);
        }
        match this.inner.as_mut().poll_next(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(None) => {
                this.finished = true;
                this.end_guard();
                Poll::Ready(None)
            }
            Poll::Ready(Some(Ok(bytes))) => Poll::Ready(Some(Ok(Frame::data(bytes)))),
            Poll::Ready(Some(Err(err))) => {
                this.finished = true;
                this.end_guard();
                Poll::Ready(Some(Err(err)))
            }
        }
    }
}

/// `/api/events`: a monitor frame immediately, then every 5 s. The bundle's watchdog declares the
/// host offline after 10 s of silence and reloads state every 5 s; a heartbeat faster than that
/// threshold keeps the screens reading live values instead of reloading in a storm. The FIRST frame
/// is sent without waiting, so a freshly opened screen never sits in "Connecting..." for five seconds.
pub(crate) fn events(state: &Arc<AppState>) -> Response<BoxBody> {
    // A monitor stream: no session, and cut only by app shutdown, so a chat Stop or an engine
    // transition never drops the Monitor's live feed. The ticket is cloned into each unfold future
    // because the stream must be 'static; it never parks, so nothing to unpark.
    let ticket = state.open_monitor_stream();
    let stream = futures::stream::unfold((state.clone(), 0u32), move |(st, seq)| {
        let ticket = ticket.clone();
        async move {
            if st.stream_cut(&ticket) {
                return None;
            }
            if seq > 0 {
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
            let frame = compat::monitor_frame(&st);
            let text = format!("event: monitor\ndata: {}\n\n", frame);
            Some((Ok(Bytes::from(text)), (st, seq + 1)))
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream; charset=utf-8")
        .header("cache-control", "no-store")
        .header("x-accel-buffering", "no")
        .body(boxed(SseBody {
            inner: Box::pin(stream),
            finished: false,
            guard: None,
        }))
        .unwrap_or_else(|_| fallback_error())
}

/// One telemetry frame: the DXGI VRAM budget, RAM, the PCIe link and the engine's token rate. The
/// engine part is null while nothing is running - a stopped engine has no rate, never a made-up zero.
pub(crate) fn telemetry_frame() -> Value {
    let snap = crate::hardware::snapshot();
    let gpu = &snap["gpu"];
    let ram = &snap["ram"];
    let em = compat::engine_metrics();
    let engine = if em.is_object() {
        let live = &em["live"];
        serde_json::json!({
            "state": live["state"].as_str().unwrap_or("stopped"),
            "tokS": live["tok_s"].as_f64(),
            "prefillTokS": live["prefill_tok_s_mean"].as_f64(),
        })
    } else {
        Value::Null
    };
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    serde_json::json!({
        "ts": ts,
        "vramBudgetMb": gpu["vramTotalMb"].as_u64().unwrap_or(0),
        "vramUsedMb": gpu["vramUsedMb"].as_u64().unwrap_or(0),
        "pcieGen": gpu["pcieGen"].as_u64(),
        "pcieWidth": gpu["pcieWidth"].as_u64(),
        "ram": {
            "totalMb": ram["totalMb"].as_u64().unwrap_or(0),
            "freeMb": ram["freeMb"].as_u64().unwrap_or(0),
        },
        "engine": engine,
    })
}

/// `/api/telemetry/stream`: a hardware + engine frame immediately, then every 750 ms. The cadence sits
/// inside the 500-1000 ms window the Monitor asks for: fast enough that the VRAM budget and the token
/// rate read live, slow enough that probing NVML/DXGI/Win32 twice a second does not pile up. The FIRST
/// frame is sent without waiting, so a freshly opened screen never sits in "Connecting...".
pub(crate) fn telemetry_stream(state: &Arc<AppState>) -> Response<BoxBody> {
    // A monitor stream: no session, cut only by app shutdown. See `events` for the clone.
    let ticket = state.open_monitor_stream();
    let stream = futures::stream::unfold((state.clone(), 0u32), move |(st, seq)| {
        let ticket = ticket.clone();
        async move {
            if st.stream_cut(&ticket) {
                return None;
            }
            if seq > 0 {
                tokio::time::sleep(Duration::from_millis(750)).await;
            }
            let frame = telemetry_frame();
            let text = format!("event: telemetry\ndata: {}\n\n", frame);
            Some((Ok(Bytes::from(text)), (st, seq + 1)))
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream; charset=utf-8")
        .header("cache-control", "no-store")
        .header("x-accel-buffering", "no")
        .body(boxed(SseBody {
            inner: Box::pin(stream),
            finished: false,
            guard: None,
        }))
        .unwrap_or_else(|_| fallback_error())
}

// Stage 2C-3: `worker_control_base` and `worker_control` are gone. The Load and Unload actions no
// longer speak to a worker contract: the retired API worker is gone, and a direct llama-server
// raise answers a Load from its sidecar or re-raises the tree, and an Unload ends the tree.

/// A Load or Unload action runs one at a time. A second click while a pack is being raised would
/// fight the same tree for the same port, so it is refused with the reason rather than queued.
fn model_action_busy(state: &Arc<AppState>) -> Response<BoxBody> {
    json(
        serde_json::json!({
            "error": "another Load or Unload action is still running; this one was refused rather than queued.",
            "status": "Busy",
            "library": compat::library(state)
        }),
        StatusCode::CONFLICT,
    )
}

/// The phases a model action must not start in: the tree is raising weights or releasing them, and a
/// second raise inside that window would end a worker that is mid-load.
fn phase_blocks_model_action(state: &Arc<AppState>) -> Option<&'static str> {
    let phase = state.engine_status.lock().unwrap_or_else(|p| p.into_inner()).phase;
    match phase {
        "Starting" | "Loading" | "Unloading" => Some(phase),
        _ => None,
    }
}

fn action_refused(state: &Arc<AppState>, phase: &'static str, verb: &str) -> Response<BoxBody> {
    json(
        serde_json::json!({
            "error": format!("the engine is {phase}; a {verb} has to wait for that to finish."),
            "status": phase,
            "library": compat::library(state)
        }),
        StatusCode::CONFLICT,
    )
}

/// An RAII guard for the model-action in-flight lock: Drop resets the atomic flag even when the
/// action panics or the future is cancelled early, so the lock can never wedge after an abnormal end.
struct InFlightGuard<'a>(&'a std::sync::atomic::AtomicBool);

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Release the weights. Stage 2C-3: the worker's `/unload` contract is gone with the worker
/// stack. A direct llama-server launch holds its weights for the life of the process, so an
/// Unload ends the tree this app raised - the one answer that really returns the memory to
/// Windows. The bundle checks `library.loaded == null` and an empty `runtime.instances`, so both
/// are answered here.
pub(crate) async fn unload_model(state: &Arc<AppState>) -> Response<BoxBody> {
    if state.load_in_flight.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return model_action_busy(state);
    }
    let _guard = InFlightGuard(&state.load_in_flight);
    unload_model_inner(state).await
}

async fn unload_model_inner(state: &Arc<AppState>) -> Response<BoxBody> {
    if let Some(phase) = phase_blocks_model_action(state) {
        return action_refused(state, phase, "Unload");
    }
    // Streams are cut before anything is released: an answer that is still being written holds the
    // weights.
    state.cut_streams();
    {
        let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
        status.phase = "Unloading";
        status.note = String::from("Releasing weights...");
    }
    // Stage 9.9: the conversation's slot state goes to the NVMe cache before the tree ends, so the
    // next Load of the same model and window can warm straight into it. Best effort: the reason a
    // snapshot could not be written is logged, never a refusal of the unload it serves.
    {
        match engine::save_slot_snapshot(&state.exe_dir, &state.data_dir, prompt::frame0_fingerprint(&state).as_str()).await {
            Ok(name) => crate::log(&state.data_dir, &format!("slot cache: snapshot {name} saved before the unload\n")),
            Err(why) => crate::log(&state.data_dir, &format!("slot cache: no snapshot saved before the unload: {why}\n")),
        }
    }
    // Slot-0 ownership dies with the tree. The snapshot above (if any) was keyed to the owner while
    // the weights were still resident; once the tree ends there is no KV in slot 0 to own, so the
    // ownership is cleared rather than left pointing at a session whose KV is gone. The load
    // generation moves too, so a raise watcher spawned against the OLD tree skips its restore
    // instead of writing KV into whatever comes next.
    engine::cancel_pending_launches();
    crate::engine::slot_cache::clear_slot_owner_session();
    // Take the engine out first, release the guard, then kill: the mutex is never held across the
    // kernel calls that end the tree.
    let running = state.engine_running.lock().unwrap_or_else(|p| p.into_inner()).take();
    state.mark_engine_down();
    compat::clear_weights_loaded();
    *state.engine_status.lock().unwrap_or_else(|p| p.into_inner()) = engine::Status::stopped();
    // The weights are freed and the SERVICE stays: the owned transition stops the old tree, waits
    // for its port and raises a weightless service under the same launch lock as every other route.
    match engine::restart_service(state.exe_dir.clone(), state.data_dir.clone(), running).await {
        Ok((running, _, _)) => {
            let mut payload = adopt_running(&state, running);
            payload["unloaded"] = serde_json::json!(true);
            payload["weightsLoaded"] = Value::Bool(false);
            payload["note"] = serde_json::json!("The weights were released; the service was raised again.");
            json(payload, StatusCode::OK)
        }
        Err(reason) => {
            let mut payload = compat::library(state);
            payload["unloaded"] = serde_json::json!(true);
            payload["weightsLoaded"] = Value::Bool(false);
            payload["note"] = serde_json::json!(format!(
                "The weights were released; the service could not be raised again: {reason}"
            ));
            json(payload, StatusCode::OK)
        }
    }
}

fn cancelled_launch_payload() -> Value {
    serde_json::json!({
        "status": "Stopped",
        "running": false,
        "launchCancelled": true,
        "note": "The engine launch was cancelled by Stop."
    })
}

async fn blocking_value<F>(operation: F) -> Value
where
    F: FnOnce() -> Value + Send + 'static,
{
    match tokio::task::spawn_blocking(operation).await {
        Ok(value) => value,
        Err(error) => serde_json::json!({ "ok": false, "note": format!("the blocking view task failed: {error}") }),
    }
}

/// Load one catalog entry. When the worker is already up on this model's flags - the fingerprint of
/// the raise this action would perform equals the fingerprint of the raise that is running - the
/// worker's own `/load` raises the weights and nothing is restarted. When the flags differ, or
/// nothing is up, the tree is ended and raised on this model's flags. The sidecar is written inside
/// `start_with_model`, so the catalog already names the model loaded when this answers - the bundle
/// requires `loaded == id` and `state == "loaded"` in the same response.
pub(crate) async fn load_model(state: &Arc<AppState>, id: String) -> Response<BoxBody> {
    if state.load_in_flight.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return model_action_busy(state);
    }
    let _guard = InFlightGuard(&state.load_in_flight);
    load_model_inner(state.clone(), id).await
}

async fn load_model_inner(state: Arc<AppState>, id: String) -> Response<BoxBody> {
    let path = match compat::model_path_for(&state, &id) {
        Some(p) => p,
        None => {
            return json(
                serde_json::json!({
                    "error": format!("No model file named {id} is in the declared model folders."),
                    "library": compat::library(&state)
                }),
                StatusCode::NOT_FOUND,
            );
        }
    };
    if let Some(phase) = phase_blocks_model_action(&state) {
        return action_refused(&state, phase, "Load");
    }
    // Reuse is decided BEFORE the live memory gate. A running 50 GB model has depleted free
    // VRAM/RAM, so dynamic offload planning must not turn an identical Load into a reload.
    let running_signature = {
        let slot = state.engine_running.lock().unwrap_or_else(|p| p.into_inner());
        match slot.as_ref() {
            Some(running) if state.engine_is_up() => Some(running.signature.clone()),
            _ => None,
        }
    };
    let holds_these_weights = if let Some(actual) = running_signature {
        let exe_dir = state.exe_dir.clone();
        let data_dir = state.data_dir.clone();
        let model_path = std::path::PathBuf::from(path.as_str());
        let candidate = tokio::task::spawn_blocking(move || {
            engine::deterministic_load_fingerprint(&exe_dir, &data_dir, &model_path)
        }).await;
        match candidate {
            Ok(Ok(candidate)) => engine::launch_reuse_matches(&actual, &candidate, compat::weights_loaded() == Some(true)),
            _ => false,
        }
    } else {
        false
    };
    if holds_these_weights {
        let mut payload = compat::library(&state);
        payload["weightsLoaded"] = Value::Bool(true);
        payload["note"] = Value::String(String::from("Those weights are already loaded; nothing was restarted."));
        return json(payload, StatusCode::OK);
    }
    // Only a real mismatch reaches the live memory gate, and it runs off the async worker.
    let guard_path = path.clone();
    let guard = tokio::task::spawn_blocking(move || engine::load_guard(Some(guard_path.as_str()))).await;
    let guard = match guard {
        Ok(result) => result,
        Err(error) => Err(format!("the engine memory gate task failed: {error}")),
    };
    if let Err(reason) = guard {
        return json(
            serde_json::json!({
                "ok": false,
                "loaded": false,
                "weightsLoaded": compat::weights_loaded().unwrap_or(false),
                "error": String::from(reason.as_str()),
                "note": String::from(reason.as_str())
            }),
            StatusCode::INSUFFICIENT_STORAGE,
        );
    }
    // The conversation that occupied slot 0 before this swap, captured WHILE the owner is still
    // recorded: the raise watcher restores into it when the new tree comes up. None - a standalone
    // Load before any chat turn ever claimed the slot - and the watcher then skips the restore
    // cleanly instead of keying a snapshot to a placeholder.
    let restore_target = engine::slot_cache::slot_owner_session();
    // The flags changed, or nothing is up: the owned restart performs stop/wait/start under one
    // launch lock, so a concurrent start cannot slip between the old tree's teardown and this raise.
    let previous = {
        let previous = state.engine_running.lock().unwrap_or_else(|p| p.into_inner()).take();
        state.mark_engine_down();
        state.cut_streams();
        compat::clear_weights_loaded();
        let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
        *status = engine::Status::stopped();
        status.phase = "Loading";
        status.note = String::from("Loading weights... The engine tree is being raised on this model's flags.");
        previous
    };
    match engine::restart_with_model(state.exe_dir.clone(), state.data_dir.clone(), previous, Some(path.clone())).await {
        Ok((mut running, _, _)) => {
            if running.stop_if_launch_cancelled() {
                return json(
                    serde_json::json!({
                        "ok": false,
                        "loaded": false,
                        "status": "Stopped",
                        "error": "The engine launch was cancelled by Stop.",
                        "note": "The engine launch was cancelled by Stop."
                    }),
                    StatusCode::SERVICE_UNAVAILABLE,
                );
            }
            let pid = running.pid;
            let bound_port = if running.port == 0 { engine::engine_port() } else { running.port };
            let lazy = running.lazy;
            // The weights fact is taken before `running` moves into the slot: this Load raised the
            // tree WITH weights, and the watcher stamps that fact when the engine answers. Without
            // the stamp the state kept answering the config's lazy word - Standby over a tree that
            // was serving the weights all along.
            let weights = running.weights;
            // The shard-set size rides into the watcher: the readiness deadline scales with it, so a
            // 111.2 GiB multi-shard load is never declared dead while it is still reading NVMe.
            let model_gib = running.model_gib;
            let launch_generation = running.launch_generation;
            let intentional_stop = running.intentional_stop.clone();
            let config = running.config_path.display().to_string();
            let launcher = String::from(running.launcher.as_str());
            let engine_path = running.engine_path.display().to_string();
            let pack_engine_path = engine_path.clone();
            // Taken before `running` moves into the slot: the watcher needs the file the engine child
            // writes, and a death is read from it rather than guessed at.
            let log_path = running.log_path();
            {
                let mut slot = state.engine_running.lock().unwrap_or_else(|p| p.into_inner());
                if running.launch_cancelled() {
                    drop(slot);
                    running.stop_if_launch_cancelled();
                    state.mark_engine_down();
                    *state.engine_status.lock().unwrap_or_else(|p| p.into_inner()) = engine::Status::stopped();
                    return json(cancelled_launch_payload(), StatusCode::SERVICE_UNAVAILABLE);
                }
                *slot = Some(running);
                let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                status.phase = "Starting";
                status.note = if lazy {
                    format!(
                        "Engine server raised on {} (pid {pid}); the weights stay on disk until the first request reads {engine_path}.",
                        engine::engine_port()
                    )
                } else {
                    format!("Loading weights... The engine is starting on {} (pid {pid}).", engine::engine_port())
                };
                status.pid = pid;
                status.started_at_ms = now_ms();
                status.config = config;
                status.launcher = launcher;
                status.engine = engine_path;
            }
            state.mark_engine_owned(pid);
            let shared = state.clone();
            tokio::spawn(async move {
                // The watcher's captured facts: the load generation and the claim sequence as of
                // this raise. The restore below re-checks both, so a teardown or a newer slot claim
                // during the load stands the restore down instead of writing stale KV into the slot.
                let generation = engine::load_generation();
                let claim_seq = engine::slot_cache::slot_claim_seq();
                // The reason is read from the Engine log, not invented: a child that died mid-load is
                // `Failed` with its exit number and the last lines it wrote, never a silent `Stopped`.
                let (phase, reason) = engine::watch_ready_reason(pid, bound_port, &log_path, model_gib, launch_generation, intentional_stop).await;
                if !engine::launch_generation_is_current(launch_generation) {
                    return;
                }
                shared.mark_engine_up(phase == "Running");
                note_raise_weights(phase, weights);
                note_pack_first_run(&shared, &pack_engine_path, weights, phase, &reason);
                // Stage 9.9: once the weights tree is confirmed up, the conversation that owned the
                // slot before this swap is restored - if a snapshot exists for exactly this model,
                // window, cache types, Frame 0 and session - so the engine warms straight into the
                // conversation instead of re-processing the whole prefix. The target is None when no
                // chat turn ever claimed the slot, and the restore skips cleanly then. A miss is a
                // warm-up, never a failure.
                if phase == "Running" && !lazy {
                    match engine::restore_slot_snapshot(&shared.exe_dir, &shared.data_dir, prompt::frame0_fingerprint(&shared).as_str(), restore_target.as_deref(), generation, claim_seq).await {
                        Ok(name) => crate::log(&shared.data_dir, &format!("slot cache: snapshot {name} restored into the warm slot\n")),
                        Err(why) => crate::log(&shared.data_dir, &format!("slot cache: no snapshot restored ({why}); the engine warms from scratch\n")),
                    }
                }
                let mut status = shared.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                status.phase = phase;
                status.pid = pid;
                status.note = if phase == "Running" {
                    if lazy {
                        format!("Engine server up on {} (pid {pid}) - idle, no weights loaded. The first request loads the weights.", engine::engine_port())
                    } else {
                        format!("Engine up on {} (pid {pid}).", engine::engine_port())
                    }
                } else if phase == "Starting" {
                    format!(
                        "The engine is still filling its caches on {} (pid {pid}) after {} s - it is alive, so this is not a failure.",
                        engine::engine_port(),
                        engine::startup_ready_timeout_secs(model_gib)
                    )
                } else {
                    format!("The engine did not come up on {} (pid {pid}).\n{reason}", engine::engine_port())
                };
                if !crate::cli::term::engine_watch_quiet() { println!("[unstrata_v2] engine watch -> {phase}"); }
            });
            let mut payload = compat::library(&state);
            // The catalog names the model this action bound, but under a lazy raise nothing has
            // been allocated yet; the answer says so instead of implying a load that has not run.
            payload["weightsLoaded"] = Value::Bool(!lazy);
            json(payload, StatusCode::OK)
        }
        Err(reason) => {
            let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
            // A refusal is a failure of this raise, not the quiet "Stopped" a user reads as "nothing
            // happened": the reason is the note, and the UI draws it as a plate under their message.
            // A fresh disk with no binary is not a crash: it reads Missing, and the reason says so.
            let missing = engine::raise_error_code(&state.exe_dir, &state.data_dir, None) == engine::CODE_ENGINE_MISSING;
            status.phase = if missing { "Missing" } else { "Failed" };
            status.note = String::from(reason.as_str());
            json(
                serde_json::json!({
                    "ok": false,
                    "loaded": false,
                    "code": engine::raise_error_code(&state.exe_dir, &state.data_dir, Some(Path::new(path.as_str()))),
                    "error": String::from(reason.as_str()),
                    "note": String::from(reason.as_str()),
                    "status": "Failed",
                    "library": compat::library(&state)
                }),
                StatusCode::SERVICE_UNAVAILABLE,
            )
        }
    }
}

/// Stop and raise the same engine again. Refusals carry the reason, never a half-started process.
pub(crate) async fn restart_engine(state: &Arc<AppState>) -> Response<BoxBody> {
    let previous = state.engine_running.lock().unwrap_or_else(|p| p.into_inner()).take();
    state.mark_engine_down();
    *state.engine_status.lock().unwrap_or_else(|p| p.into_inner()) = engine::Status::stopped();
    let outcome = match previous {
        Some(running) => engine::restart(state.exe_dir.clone(), state.data_dir.clone(), Some(running)).await,
        None => engine::start_with_model_async(state.exe_dir.clone(), state.data_dir.clone(), None)
            .await
            .map(|fresh| (fresh, 0u32, 0u64)),
    };
    match outcome {
        Ok((mut running, _, _)) => {
            if running.stop_if_launch_cancelled() {
                return json(
                    serde_json::json!({
                        "ok": false,
                        "status": "Stopped",
                        "running": false,
                        "error": "The engine launch was cancelled by Stop.",
                        "note": "The engine launch was cancelled by Stop."
                    }),
                    StatusCode::SERVICE_UNAVAILABLE,
                );
            }
            let pid = running.pid;
            let bound_port = if running.port == 0 { engine::engine_port() } else { running.port };
            // The weights fact rides out of the restart too: a weightless restart stamps "no weights"
            // the moment the service answers, so the state never leans on the config's lazy word.
            let weights = running.weights;
            // The restart keeps the same scaled clock as the first raise: the shard set did not
            // shrink between the two.
            let model_gib = running.model_gib;
            let launch_generation = running.launch_generation;
            let intentional_stop = running.intentional_stop.clone();
            // Read before `running` moves into the slot: the restart's failure note comes from the
            // engine child's own log, not from a guess - and WHICH log is the launcher's answer, since
            // a direct llama-server raise writes engine_runtime.log and has no worker at all.
            let log_path = running.log_path();
            let pack_engine_path = running.engine_path.display().to_string();
            {
                let mut slot = state.engine_running.lock().unwrap_or_else(|p| p.into_inner());
                if running.launch_cancelled() {
                    drop(slot);
                    running.stop_if_launch_cancelled();
                    state.mark_engine_down();
                    *state.engine_status.lock().unwrap_or_else(|p| p.into_inner()) = engine::Status::stopped();
                    return json(cancelled_launch_payload(), StatusCode::SERVICE_UNAVAILABLE);
                }
                *slot = Some(running);
                let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                status.phase = "Starting";
                status.note = format!("Restarting: the engine is starting on {} (pid {pid}).", engine::engine_port());
                status.pid = pid;
                status.started_at_ms = now_ms();
            }
            state.mark_engine_owned(pid);
            let shared = state.clone();
            tokio::spawn(async move {
                let (phase, reason) = engine::watch_ready_reason(pid, bound_port, &log_path, model_gib, launch_generation, intentional_stop).await;
                if !engine::launch_generation_is_current(launch_generation) {
                    return;
                }
                shared.mark_engine_up(phase == "Running");
                note_raise_weights(phase, weights);
                note_pack_first_run(&shared, &pack_engine_path, weights, phase, &reason);
                let mut status = shared.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                status.phase = phase;
                status.pid = pid;
                status.note = if phase == "Running" {
                    format!("Engine up on {} (pid {pid}) after the restart.", engine::engine_port())
                } else if phase == "Starting" {
                    format!(
                        "Restart still filling its caches on {} (pid {pid}) after {} s - the worker is alive.",
                        engine::engine_port(),
                        engine::startup_ready_timeout_secs(model_gib)
                    )
                } else {
                    format!("The restart did not come up on {} (pid {pid}).\n{reason}", engine::engine_port())
                };
            });
            json(compat::engine_cfg(state), StatusCode::OK)
        }
        Err(reason) => {
            let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
            let missing = engine::raise_error_code(&state.exe_dir, &state.data_dir, None) == engine::CODE_ENGINE_MISSING;
            let word = if missing { "Missing" } else { "Failed" };
            status.phase = word;
            status.note = String::from(reason.as_str());
            json(
                serde_json::json!({ "error": String::from(reason.as_str()), "status": word }),
                StatusCode::SERVICE_UNAVAILABLE,
            )
        }
    }
}

/// Legacy normalized model-list helper retained for existing offline tests and compatibility
/// callers. The raw /v1/models route now uses proxy_v1 instead.
#[allow(dead_code)]
pub(crate) async fn engine_models(state: &AppState) -> Value {
    let status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let (engine_mode, model_id) = status.identity();
    let external = external_mode();
    let provider = if external { "external" } else { "local" };
    let is_local = !external;
    let effective_mode = if external { String::from("external") } else { engine_mode.clone() };
    let effective_model = if external { external_model_id() } else { model_id.clone() };
    if external && engine_base().is_empty() {
        return serde_json::json!({
            "data": [],
            "status": "Stopped",
            "error": "External provider is selected but no endpoint is saved.",
            "is_local": false,
            "provider": "external",
            "engine_mode": "external",
            "model_id": effective_model
        });
    }
    if external || local_engine_answers(state).await {
        let client = if external { buffered_client() } else { loopback_client() };
        let models_req = if external {
            engine::with_engine_auth(client.get(format!("{}/models", engine_base())))
        } else {
            engine::with_local_engine_auth(client.get(format!("{}/models", engine_base())))
        };
        match models_req.timeout(BUFFERED_TIMEOUT).send().await {
            Ok(resp) if resp.status().is_success() => {
                let mut body = match crate::net_guards::bounded_io::read_response_capped(resp, 8 * 1024 * 1024).await {
                    Ok(raw) => serde_json::from_slice::<Value>(&raw).unwrap_or_else(|_| Value::Object(serde_json::Map::new())),
                    Err(_) => Value::Object(serde_json::Map::new()),
                };
                if !body.is_object() {
                    body = Value::Object(serde_json::Map::new());
                }
                if !body["data"].is_array() {
                    body["data"] = Value::Array(Vec::new());
                }
                if let Some(rows) = body["data"].as_array_mut() {
                    for row in rows.iter_mut() {
                        if row.is_object() {
                            row["owned_by"] = Value::String(provider.to_string());
                            row["is_local"] = Value::Bool(is_local);
                            row["provider"] = Value::String(provider.to_string());
                        }
                    }
                }
                body["engine"] = serde_json::json!(engine_base());
                body["status"] = serde_json::json!(status.phase);
                body["is_local"] = Value::Bool(is_local);
                body["provider"] = Value::String(provider.to_string());
                body["engine_mode"] = Value::String(effective_mode.clone());
                body["model_id"] = Value::String(effective_model.clone());
                return body;
            }
            Ok(resp) => return serde_json::json!({
                "data": [],
                "status": status.phase,
                "error": "the engine refused the model list",
                "code": resp.status().as_u16(),
                "is_local": is_local,
                "provider": provider,
                "engine_mode": effective_mode,
                "model_id": effective_model
            }),
            Err(err) => return serde_json::json!({
                "data": [],
                "status": status.phase,
                "error": "the engine is not reachable",
                "reason": String::from(err.to_string().as_str()),
                "is_local": is_local,
                "provider": provider,
                "engine_mode": effective_mode,
                "model_id": effective_model
            }),
        }
    }
    serde_json::json!({
        "data": [],
        "status": status.phase,
        "note": String::from(status.note.as_str()),
        "engine": engine_base(),
        "is_local": is_local,
        "provider": provider,
        "engine_mode": effective_mode,
        "model_id": effective_model
    })
}

/// The tail of the engine worker's log, for the header tooltip. Long logs stay out of the layout.
/// The runtime log of the engine stack: `<release>\data\engine_runtime.log`. The worker's stdout,
/// its stderr and the engine process it raises all write here, so one file holds CUDA init, the
/// layer reads and the byte counts of the load that is happening now.
pub(crate) fn runtime_log(data_dir: &Path) -> PathBuf {
    data_dir.join("engine_runtime.log")
}

/// The last `max_bytes` of a log file, as text. The worker runs with `PYTHONUNBUFFERED`, so
/// `engine_runtime.log` grows without a ceiling; reading it whole once a second is what made the UI
/// poll cost memory and time on a long load. Only the tail is ever loaded, and the cut lands on a
/// line boundary so the first returned line is never a fragment.
pub(crate) fn read_tail(path: &Path, max_bytes: usize) -> String {
    use std::io::{Read, Seek};
    let Ok(meta) = path.metadata() else { return String::new() };
    let size = meta.len() as usize;
    if size <= max_bytes {
        return std::fs::read_to_string(path).unwrap_or_default();
    }
    let Ok(mut file) = std::fs::File::open(path) else { return String::new() };
    if file.seek(std::io::SeekFrom::Start((size - max_bytes) as u64)).is_err() {
        return String::new();
    }
    let mut buf = Vec::with_capacity(max_bytes);
    if file.take(max_bytes as u64).read_to_end(&mut buf).is_err() {
        return String::new();
    }
    let first_newline = buf.iter().position(|b| *b == b'\n').unwrap_or(0);
    String::from_utf8_lossy(&buf[first_newline..]).to_string()
}

pub(crate) const LOG_TAIL_BYTES: usize = 256_000;

pub(crate) fn log_tail(data_dir: &Path, lines: usize) -> String {
    let text = read_tail(&runtime_log(data_dir), LOG_TAIL_BYTES);
    let kept: Vec<&str> = text.lines().rev().take(lines).collect();
    kept.into_iter().rev().collect::<Vec<&str>>().join("\n")
}

/// The legacy worker header: the pre-migration Legacy worker printed `legacy generate` at the head
/// of every run. A file whose head still carries it is a log of the old engine, and the Engine log
/// must never display it, so the file is retired (cleared) the first time the log door sees it.
pub(crate) const LEGACY_WORKER_HEADER: &str = "legacy generate";

/// Retire stale pre-migration worker logs. Every `worker.out.*` and `worker.err.*` file under
/// `data/sidecar/` is checked, and one whose first bytes still name the legacy `legacy generate`
/// header is emptied: the old transcript is gone from the screen, and the engine's own next run
/// writes a fresh file. Current-era logs are never touched.
pub(crate) fn retire_legacy_worker_logs(data_dir: &Path) {
    let sidecar = data_dir.join("sidecar");
    let Ok(entries) = std::fs::read_dir(&sidecar) else { return };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let is_worker_log = name.starts_with("worker.out.") || name.starts_with("worker.err.");
        if !is_worker_log {
            continue;
        }
        let path = entry.path();
        if crate::path_gate::path_has_reparse_point(&path, false) {
            continue;
        }
        let Ok(file) = std::fs::File::open(&path) else { continue };
        let mut head = Vec::with_capacity(4096);
        let mut limited = std::io::Read::take(file, 4096);
        if std::io::Read::read_to_end(&mut limited, &mut head).is_err() {
            continue;
        }
        let head_text = String::from_utf8_lossy(&head).to_lowercase();
        if head_text.contains(LEGACY_WORKER_HEADER) {
            let _ = crate::compat::atomic_write_file(&path, "");
        }
    }
}

/// Which log the caller asked for. `worker.out.log` is the worker's own stdout - the real record of
/// inference - and lives under `data/sidecar/`. Any other name, or a file that is not on disk, falls
/// back to `engine_runtime.log`. The pair returned names the file that was ACTUALLY read, so the UI
/// never shows a source it did not get.
pub(crate) fn log_source(data_dir: &Path, source: Option<&str>) -> (String, PathBuf) {
    if source == Some("worker.out.log") {
        let path = data_dir.join("sidecar").join("worker.out.log");
        if path.is_file() {
            return (String::from("worker.out.log"), path);
        }
    }
    (String::from("engine_runtime.log"), runtime_log(data_dir))
}

/// The engine's realtime log, oldest line first. An absent or empty file answers with an empty
/// list plus the name of the file that was read - never an error the screen has to catch.
pub(crate) fn sidecar_log(data_dir: &Path, lines: usize, source: Option<&str>) -> (String, Vec<String>) {
    let (name, path) = log_source(data_dir, source);
    // A cleared log file still carries a byte-order mark, and a blank line is not a log line.
    let tail = |text: String| -> Vec<String> {
        let kept: Vec<String> = text
            .strip_prefix('\u{feff}')
            .unwrap_or(text.as_str())
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(String::from)
            .collect();
        let start = kept.len().saturating_sub(lines);
        kept[start..].to_vec()
    };
    (name, tail(read_tail(&path, LOG_TAIL_BYTES)))
}

/// The runtime log for the loading-progress ladder, capped at the tail. The file is rewritten on
/// every start, so this is the log of the load happening now, not of some earlier run.
pub(crate) fn sidecar_log_whole(data_dir: &Path) -> String {
    read_tail(&runtime_log(data_dir), LOG_TAIL_BYTES)
}

/// The host's own weights fact, stamped at the one door every raise watcher reaches: a raise that
/// answered Running has exactly the weights it was raised with resident - llama-server reads the
/// shard set before it listens - a weightless service has none, and a raise that never came up
/// leaves no sample. Every watcher calls this, so no door can leave the state answering the
/// config's lazy word while the engine's own fact sits unstamped.
pub(crate) fn note_raise_weights(phase: &str, weights: bool) {
    if phase == "Running" {
        compat::note_weights_loaded(&serde_json::json!({ "loaded": weights }));
    } else {
        compat::clear_weights_loaded();
    }
}

fn note_pack_first_run(state: &Arc<AppState>, engine_path: &str, weights: bool, phase: &str, reason: &str) {
    if !weights || engine_path.is_empty() { return; }
    // A foreign listener is not a crash of our child and must never roll back a pack.
    if phase == "Failed" && reason.starts_with("unowned-port:") { return; }
    let exe = Path::new(engine_path);
    let outcome = match phase {
        "Running" => engine::packs::first_run_succeeded(&state.data_dir, exe, true).map(|_| serde_json::json!({ "ok": true })),
        "Failed" => engine::packs::first_run_failed(&state.data_dir, exe, true, reason),
        _ => return,
    };
    if let Err(error) = outcome {
        crate::log(&state.data_dir, &format!("engine pack first-run update failed: {error}\n"));
    }
}

/// Put a freshly raised engine into the shared state and start the watch task. `POST
/// /api/engine/start` and a message that arrived while the engine was Stopped share this one path,
/// so a raise can never be recorded twice or half-recorded.
pub(crate) fn adopt_running(state: &Arc<AppState>, mut running: engine::Running) -> Value {
    if running.stop_if_launch_cancelled() {
        state.mark_engine_down();
        *state.engine_status.lock().unwrap_or_else(|p| p.into_inner()) = engine::Status::stopped();
        return cancelled_launch_payload();
    }
    let pid = running.pid;
    let bound_port = if running.port == 0 { engine::engine_port() } else { running.port };
    let lazy = running.lazy;
    let weights = running.weights;
    // The scaled readiness clock rides with the raise: the watcher gets the shard-set size, so a
    // 111.2 GiB load is never declared dead while it is still reading its parts from NVMe.
    let model_gib = running.model_gib;
    let launch_generation = running.launch_generation;
    let intentional_stop = running.intentional_stop.clone();
    let config = running.config_path.display().to_string();
    let launcher = String::from(running.launcher.as_str());
    let engine_path = running.engine_path.display().to_string();
    let pack_engine_path = engine_path.clone();
    // The previous engine is taken out of the slot and the guard is released BEFORE it is ended:
    // killing a process tree must never happen under a mutex another request is waiting on.
    let previous = state.engine_running.lock().unwrap_or_else(|p| p.into_inner()).take();
    if let Some(mut old) = previous {
        engine::stop(&mut old);
    }
    let log_path = running.log_path();
    // The lifecycle words are read from the config BEFORE the status mutex is taken, so a file read
    // never happens under a lock another request is waiting on.
    let lifecycle = engine::lifecycle_flags(&state.exe_dir, &state.data_dir);
    let payload = {
        let mut slot = state.engine_running.lock().unwrap_or_else(|p| p.into_inner());
        if running.launch_cancelled() {
            // Stop takes the same slot mutex after cancelling the epoch. Checking and installing
            // under this mutex closes the race between the check and a late adoption.
            drop(slot);
            running.stop_if_launch_cancelled();
            state.mark_engine_down();
            *state.engine_status.lock().unwrap_or_else(|p| p.into_inner()) = engine::Status::stopped();
            return cancelled_launch_payload();
        }
        // A previous engine is ended through `stop`, never dropped. Dropping a live `Running`
        // closes its owner pipe, the worker reads EOF and interrupts itself mid-load - which is
        // exactly how the log ended at "almost ready ..." with a KeyboardInterrupt.
        *slot = Some(running);
        let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
        status.phase = "Starting";
        status.note = if lazy {
            format!(
                "Engine service raised on {} (pid {pid}) with no weights allocated; it is standby until a Load asks for weights.",
                engine::engine_port()
            )
        } else {
            format!("The engine is starting on {} (pid {pid}).", engine::engine_port())
        };
        status.pid = pid;
        status.started_at_ms = now_ms();
        status.config = config;
        status.launcher = launcher;
        status.engine = engine_path;
        status.payload_with(lifecycle)
    };
    state.mark_engine_owned(pid);
    let shared = state.clone();
    tokio::spawn(async move {
        let (phase, reason) = engine::watch_ready_reason(pid, bound_port, &log_path, model_gib, launch_generation, intentional_stop).await;
        if !engine::launch_generation_is_current(launch_generation) {
            return;
        }
        shared.mark_engine_up(phase == "Running");
        note_pack_first_run(&shared, &pack_engine_path, weights, phase, &reason);
        // The host's own weights fact, stamped when the engine answers: a weights raise has its
        // weights resident once the port binds (llama-server reads the shard set before it listens),
        // the weightless service has none. The status bodies read this, so `weightsLoaded` never
        // depends on a probe the engine may not answer.
        note_raise_weights(phase, weights);
        let mut status = shared.engine_status.lock().unwrap_or_else(|p| p.into_inner());
        status.phase = phase;
        status.pid = pid;
        status.note = if phase == "Running" {
            if lazy {
                format!("Engine service up on {} (pid {pid}) - standby, no weights resident. Press Load model to page them in.", engine::engine_port())
            } else {
                format!("Engine up on {} (pid {pid}).", engine::engine_port())
            }
        } else if phase == "Starting" {
            format!(
                "The engine is still filling its caches on {} (pid {pid}) after {} s - it is alive, so this is not a failure.",
                engine::engine_port(),
                engine::startup_ready_timeout_secs(model_gib)
            )
        } else {
            format!("The engine did not come up on {} (pid {pid}).\n{reason}", engine::engine_port())
        };
        if !crate::cli::term::engine_watch_quiet() { println!("[unstrata_v2] engine watch -> {phase}"); }
    });
    payload
}
/// Batch 2 retired the doors that answer to nobody - the two AST doors, the document converter, the
/// download pair, the host tail, the per-model settings shelf, the UI state file and the theme catalog -
/// by deleting their handlers rather than gating them behind an operator switch. Audited on 2026-11-25 by
/// scanning every shipped script and every Python worker for each path and its prefix: no page, no view
/// and no engine component asks for them. A door nobody calls is still a door that has to be reviewed,
/// tested and kept honest, and none of that is worth paying for surface nothing uses. What was
/// `RETIRED_ROUTES`, `retired_route` and the `UNSTRATA_OPERATOR_SURFACE` switch is gone with them; one of
/// those paths now answers the ordinary 404, which lists the routes this build does serve.
fn endpoint_origin(value: &str) -> Option<(String, String, u16)> {
    let url = reqwest::Url::parse(value).ok()?;
    if url.scheme() != "http" && url.scheme() != "https" {
        return None;
    }
    let host = url.host_str()?.to_ascii_lowercase();
    let port = url.port_or_known_default()?;
    Some((url.scheme().to_ascii_lowercase(), host, port))
}

fn endpoint_is_loopback(value: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(value) else {
        return false;
    };
    matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "::1"))
}

fn same_endpoint_origin(left: &str, right: &str) -> bool {
    match (endpoint_origin(left), endpoint_origin(right)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

fn fetch_models_key(
    incoming: &Value,
    saved: &Value,
    typed: Option<&str>,
    saved_endpoint: Option<&str>,
    environment: Option<String>,
) -> Option<String> {
    let supplied = incoming["apiKey"].as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from);
    let new_origin = match (typed, saved_endpoint) {
        (Some(typed), Some(saved)) => !same_endpoint_origin(typed, saved),
        (Some(_), None) => true,
        _ => false,
    };
    if new_origin {
        return supplied;
    }
    supplied
        .or_else(|| saved["apiKey"].as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from))
        .or_else(|| environment.and_then(|value| {
            let trimmed = value.trim().to_string();
            (!trimmed.is_empty()).then_some(trimmed)
        }))
}

/// A loopback Host names the port this server actually bound. Bare loopback names are the HTTP
/// default-port spelling only; on every other port they are refused rather than guessed.
pub(crate) fn host_matches_bound_port(host: &str, port: u16) -> bool {
    host.eq_ignore_ascii_case(&format!("127.0.0.1:{port}"))
        || host.eq_ignore_ascii_case(&format!("localhost:{port}"))
        || host.eq_ignore_ascii_case(&format!("[::1]:{port}"))
        || (port == 80
            && (host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost") || host == "[::1]"))
}

fn request_bound_port(req: &Request<Incoming>) -> u16 {
    if let Some(port) = req.extensions().get::<ListenerPort>() {
        return port.0;
    }
    #[cfg(test)]
    let port = req.extensions().get::<TestListenerPort>().map(|port| port.0).unwrap_or_else(crate::api_port);
    #[cfg(not(test))]
    let port = {
        let _ = req;
        crate::api_port()
    };
    port
}

/// Fail closed before a desktop/visual route handler can touch the screen. The route-to-module map is
/// shared with native dispatch, so all seven wire tools use the same policy list as Frame 0.
pub(crate) fn desktop_visual_route_refusal(
    method: &str,
    path: &str,
    body: &[u8],
    control_on: bool,
) -> Option<(Value, StatusCode)> {
    let tool = modules_registry::route_module_ids(method, path, body)
        .into_iter()
        .find(|id| crate::router::smart_route::is_desktop_tool(id))?;
    if crate::router::smart_route::desktop_call_allowed(tool.clone(), control_on) {
        return None;
    }
    let reason = "desktop control is off: turn it on in App settings (desktopControlEnabled) before desktop or visual tools can run";
    Some((
        serde_json::json!({
            "ok": false,
            "status": "disabled",
            "code": "desktop_control_disabled",
            "tool": tool,
            "error": reason,
            "note": reason,
        }),
        StatusCode::FORBIDDEN,
    ))
}

fn proxy_recovery_config(state: &Arc<AppState>, upstream_base: String) -> proxy_v1::RecoveryConfig {
    let mut config = proxy_v1::RecoveryConfig::new(upstream_base);
    let (response_timeout, stream_idle_timeout) = inference_timeouts(state);
    config.response_timeout = response_timeout;
    config.stream_idle_timeout = stream_idle_timeout;
    config.abort_state = Some(state.clone());
    config.shutdown = state.headless_shutdown.as_ref().map(|sender| sender.subscribe());
    let restart_state = state.clone();
    let restart: proxy_v1::RestartHook = Arc::new(move || {
        let state = restart_state.clone();
        Box::pin(async move {
            if state.headless_shutdown.as_ref().is_some_and(|sender| *sender.borrow()) {
                return Err(String::from("daemon shutdown won the slot recovery race"));
            }
            let previous = state.engine_running.lock().unwrap_or_else(|p| p.into_inner()).take();
            // The sidecar is the launch's own record of the weights actually loaded. Restart with
            // that path instead of silently falling back to a weightless service when autoLoad was
            // false for an explicitly loaded model.
            let model = previous.as_ref().and_then(|running| {
                if !running.weights {
                    return None;
                }
                let text = std::fs::read_to_string(&running.config_path).ok()?;
                let record: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
                record["model"]
                    .as_str()
                    .map(str::to_string)
                    .filter(|model| !model.is_empty())
            });
            state.mark_engine_down();
            state.cut_streams();
            let outcome = match previous {
                Some(running) => engine::restart_with_model(
                    state.exe_dir.clone(),
                    state.data_dir.clone(),
                    Some(running),
                    model.clone(),
                )
                .await
                .map(|(fresh, _, _)| fresh),
                None => engine::start_with_model_async(
                    state.exe_dir.clone(),
                    state.data_dir.clone(),
                    model,
                )
                .await,
            };
            match outcome {
                Ok(running) => {
                    let _ = adopt_running(&state, running);
                    Ok(())
                }
                Err(reason) => Err(reason),
            }
        })
    });
    config.restart = Some(restart);
    config.bump_generation = Some(Arc::new(engine::next_load_generation));
    let log_state = state.clone();
    config.log = Some(Arc::new(move |message| {
        crate::log(&log_state.data_dir, &format!("v1 slot0 recovery: {message}\n"));
    }));
    config
}

pub(crate) fn resolve_engine_weights(state: &AppState, requested: &str) -> Option<String> {
    let found = compat::resolve_weights(&state.exe_dir, &state.data_dir, requested)?;
    let canonical = tools::resolve_model_path(state, &found)?;
    Some(canonical.to_string_lossy().to_string())
}

fn plan_normalize_config_text(raw: &str) -> String {
    let stripped = raw.strip_prefix(r"\\?\").unwrap_or(raw);
    let normalized = stripped.replace('/', "\\");
    if cfg!(windows) {
        normalized.to_ascii_lowercase()
    } else {
        normalized
    }
}

fn plan_config_value_matches(key: &str, incoming: &Value, persisted: &Value) -> bool {
    match (incoming, persisted) {
        (Value::String(left), Value::String(right)) if key == "model_path" => {
            plan_normalize_config_text(left) == plan_normalize_config_text(right)
        }
        _ => incoming == persisted,
    }
}

/// Parse one engine config document with at most one UTF-8 BOM removed.
pub(crate) fn parse_engine_config_text(text: &str) -> Option<Value> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    serde_json::from_str::<Value>(text).ok().filter(|value| value.is_object())
}

/// Pure Plan Mode start eligibility. `requested_model` is the already-confined resolved path, or
/// None when the request did not supply a resolvable model. Raw bytes are parsed here, before any
/// Value::Null fallback, so malformed JSON can never look like an empty start request.
fn plan_mode_engine_config_read_safe(state: &AppState) -> bool {
    let path = std::env::var_os("UNSTRATA_V2_ENGINE_CONFIG")
        .map(PathBuf::from)
        .unwrap_or_else(|| state.data_dir.join(engine::RUN_CONFIG_FILE));
    match std::fs::read_to_string(&path) {
        Ok(text) => parse_engine_config_text(&text).is_some(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
        Err(_) => false,
    }
}

pub(crate) fn plan_mode_start_eligible(
    raw: &[u8],
    persisted: &Value,
    persisted_model: Option<&str>,
    requested_model: Option<&str>,
) -> Result<(), String> {
    // Check the persisted document before the empty-body shortcut so a corrupt config cannot be
    // mistaken for an allowed weightless start.
    if !persisted.is_object() {
        return Err(String::from("persisted engine config is not an object"));
    }
    let text = std::str::from_utf8(raw).map_err(|_| String::from("engine start body is not UTF-8"))?;
    if text.trim().is_empty() {
        return Ok(());
    }
    let value: Value = serde_json::from_str(text).map_err(|_| String::from("engine start body is malformed JSON"))?;
    let Some(object) = value.as_object() else {
        return Err(String::from("engine start body must be a JSON object"));
    };
    for (key, incoming) in object {
        if key == "model" {
            if incoming.is_null() {
                // null is the weightless spelling of an omitted model, not a request to retain or
                // switch weights. Sibling fields still use the existing persisted-value checks.
                continue;
            }
            let Some(requested) = incoming.as_str() else {
                return Err(String::from("engine start model must be a string or null"));
            };
            if requested.trim().is_empty() {
                return Err(String::from("engine start model must not be empty"));
            }
            let Some(requested) = requested_model else {
                return Err(String::from("engine start model is outside the confined model roots"));
            };
            let Some(persisted_model) = persisted_model else {
                return Err(String::from("Plan Mode cannot configure a new model"));
            };
            if plan_normalize_config_text(requested) != plan_normalize_config_text(persisted_model) {
                return Err(String::from("Plan Mode cannot switch the persisted model"));
            }
            continue;
        }
        let Some(persisted_value) = persisted.get(key) else {
            return Err(String::from("Plan Mode cannot add engine config fields"));
        };
        if !plan_config_value_matches(key, incoming, persisted_value) {
            return Err(String::from("Plan Mode cannot change persisted engine config fields"));
        }
    }
    Ok(())
}

/// Pure Plan Mode launch choice. The caller has already checked that an explicit requested model is
/// the persisted model; an empty body or model=null deliberately stays weightless. The actual API
/// uses String paths, so this helper returns Option<String> rather than forcing a PathBuf conversion.
pub(crate) fn plan_mode_start_launch_decision(
    persisted_model: Option<&str>,
    persisted_confined: Option<&str>,
    requested_model: Option<&str>,
) -> (Option<String>, bool) {
    let weights = match (persisted_model, requested_model) {
        (Some(persisted), Some(requested))
            if plan_normalize_config_text(persisted) == plan_normalize_config_text(requested) =>
        {
            persisted_confined.map(str::to_string)
        }
        _ => None,
    };
    (weights, true)
}

pub(crate) async fn route(mut req: Request<Incoming>, ui_root: Arc<PathBuf>, state: Arc<AppState>) -> Response<BoxBody> {
    let method = req.method().clone();
    let uri = req.uri().path().to_string();
    let query = req.uri().query().unwrap_or("").to_string();

    // The window is served from this port, so every request must name this port. Test listeners
    // explicitly supply their own bound port; production always uses the one cached by api_port().
    let bound_port = request_bound_port(&req);
    if let Some(host) = req.headers().get("host").and_then(|h| h.to_str().ok()) {
        if !host_matches_bound_port(host, bound_port) {
            return json(serde_json::json!({ "error": "this app answers only its own loopback port" }), StatusCode::FORBIDDEN);
        }
    }

    // /api/* is the compat surface, /v1/* is the OpenAI-style facade of this app's own engine.
    // `/metrics` is the engine-counter route a poller asks for by name; anything else is a UI asset.
    // The root is the shipped interface: `/`, `/assets/*`, `/src/*`, `/css/*` and every other bare
    // path are served from `Release/ui`. There is no second interface folder: a draft beside the
    // shipped UI is never served, so a raw draft can't replace the root.
    if !uri.starts_with("/api/") && !uri.starts_with("/v1/") && uri != "/metrics" && uri != "/admin/shutdown" {
        if let Some(rel) = ui_prefixed_request(&uri) {
            return serve_static(&ui_root, rel);
        }
        return serve_static(&ui_root, &uri);
    }

    // A preflight asks nothing of the app: no body is read, nothing runs, nothing is written to the
    // trail. Only an origin this app served gets an allow-origin echo, so a foreign page learns that
    // it is foreign instead of being handed a wildcard. The restored preflight path is unconditional
    // in Build and Plan Mode; no Plan Mode authentication branch remains here.
    if method == Method::OPTIONS {
        // guarded() has already applied the Plan Mode policy. Direct Build Mode preflights keep the
        // original 204, Vary and Cache-Control behavior without reading a body or adding token auth.
        return preflight(req.headers(), bound_port);
    }
    if uri == "/admin/shutdown" {
        if method != Method::POST {
            return json(
                serde_json::json!({"ok": false, "error": "use POST /admin/shutdown"}),
                StatusCode::METHOD_NOT_ALLOWED,
            );
        }
        return admin_shutdown(&state);
    }

    // The routes that read the disk, run a command or drive the real mouse are this window's own.
    // The gate runs on the request headers, before the body is read: a page this app never served
    // must not reach the shell, the file reader or the mouse by simply knowing the port.
    if guarded_route(&uri) {
        if !origin_guard_ok_for_port(req.headers(), bound_port) {
            return forbidden_origin();
        }
        // A token that is present must be this process's token - minted once per boot, so a page
        // that cached an old one is refused rather than silently trusted. A client that sends no
        // header is judged by the Origin firewall alone, which is what the UI shipped today uses.
        if let Some(given) = req.headers().get("x-unstrata-token").and_then(|h| h.to_str().ok()) {
            if !token_matches(given, &state.boot_token) {
                return token_rejected();
            }
        }
    }

    // Plan Mode is a second gate after the route's own origin/token checks. Denied routes are
    // rejected before the 32 MiB body buffer; allowed and body-inspected routes continue unchanged
    // when Plan Mode is off.
    let route_policy = tools::plan_mode_route_policy(method.as_str(), &uri);
    let direct_auth_decision = request_auth_decision(
        method.as_str(),
        &uri,
        req.headers(),
        &state.boot_token,
        bound_port,
    );
    let mut early_plan_active = None;
    if !matches!(
        &route_policy,
        tools::PlanRoutePolicy::Allow | tools::PlanRoutePolicy::InspectBody
    ) {
        let active = tools::plan_mode_active(&state);
        early_plan_active = Some(active);
        if active {
            if let Some(decision) = &direct_auth_decision {
                return auth_refusal_response(decision);
            }
            return match route_policy {
                tools::PlanRoutePolicy::DenyRefused => tools::plan_mode_refused(&uri),
                tools::PlanRoutePolicy::DenyTool(tool) => {
                    json(tools::plan_mode_tool_refusal(&tool), StatusCode::FORBIDDEN)
                }
                _ => unreachable!(),
            };
        }
    }

    // POST and PATCH carry a body; the compat layer reads the PATCH bodies (skill toggles,
    // model-directory changes). Nothing else in this app takes a body.
    let body = if method == Method::POST || method == Method::PATCH || (method == Method::DELETE && uri.starts_with("/api/engine/packs/")) {
        match read_body(&mut req).await {
            BodyRead::Ok(bytes) => bytes,
            BodyRead::TooLarge => {
                return json(
                    serde_json::json!({
                        "error": "request body is larger than 32 MB",
                        "status": 413,
                        "note": "The body was refused whole, never cut down to an empty request."
                    }),
                    StatusCode::PAYLOAD_TOO_LARGE,
                );
            }
            // A body that broke mid-stream is refused here, so no empty buffer ever reaches the
            // engine as a request without messages.
            BodyRead::Broken => {
                return json(
                    serde_json::json!({
                        "error": "the request body did not arrive intact",
                        "status": 400,
                        "note": "The stream broke before the body was complete. Nothing was forwarded to the engine; an empty body is never sent as a request."
                    }),
                    StatusCode::BAD_REQUEST,
                );
            }
        }
    } else {
        Bytes::new()
    };

    let plan_active = if matches!(&route_policy, tools::PlanRoutePolicy::Allow) {
        None
    } else {
        Some(early_plan_active.unwrap_or_else(|| tools::plan_mode_active(&state)))
    };
    if let Some(active) = plan_active {
        if active {
            if let Some(decision) = &direct_auth_decision {
                return auth_refusal_response(decision);
            }
        }
    }
    if uri == "/api/models/remote/check"
        && tools::plan_mode_active(&state)
        && !plan_mode_engine_config_read_safe(&state)
    {
        return tools::plan_mode_refused(&uri);
    }
    if matches!(plan_active, Some(true)) && matches!(&route_policy, tools::PlanRoutePolicy::InspectBody) {
        match tools::plan_mode_body_policy(&uri, &body) {
            tools::PlanRoutePolicy::Allow => {}
            tools::PlanRoutePolicy::DenyRefused => return tools::plan_mode_refused(&uri),
            tools::PlanRoutePolicy::DenyTool(tool) => {
                return json(tools::plan_mode_tool_refusal(&tool), StatusCode::FORBIDDEN);
            }
            tools::PlanRoutePolicy::InspectBody => unreachable!(),
        }
    }
    // Read-only vault doors still distinguish a human click from an AI tool call. Human objects
    // without ai_tool_context keep their existing behavior; disallowed AI tools are refused here.
    if matches!(
            uri.as_str(),
            "/api/vault/manifest"
                | "/api/vault/read"
                | "/api/vault/search"
                | "/api/vault/links"
        ) && tools::plan_mode_active(&state)
    {
        if let Some(tool) = tools::plan_mode_request_tool(method.as_str(), &uri, &body) {
            if !tools::is_tool_allowed_in_plan_mode(&tool) {
                return json(tools::plan_mode_tool_refusal(&tool), StatusCode::FORBIDDEN);
            }
        }
    }

    // Raw drop-in V1 bypasses prompt.rs completely. The body above is still the exact wire byte
    // sequence; no prompt normalization, attachment pass, or slot-cache handover is invoked here.
    if proxy_v1::is_dropin_route(method.as_str(), &uri) {
        // Raw V1 does not execute tools itself, but a client-supplied catalog must still obey the
        // disk Plan Mode policy; a request's own "mode" field cannot re-enable write tools.
        let proxy_plan_active = tools::plan_mode_active(&state);
        let body = if proxy_plan_active {
            tools::filter_tool_schemas_for_state(&state, body, true)
        } else {
            body
        };
        if engine::backend_of(&state.exe_dir, &state.data_dir).0 == "external" {
            return json(
                serde_json::json!({"error": {"message": "raw V1 passthrough is embedded-only", "type": "server_error"}}),
                StatusCode::SERVICE_UNAVAILABLE,
            );
        }
        let upstream_base = format!("http://127.0.0.1:{}", engine::engine_port());
        let recovery = proxy_recovery_config(&state, upstream_base.clone());
        let upstream_uri = req.uri().clone();
        let upstream_headers = req.headers().clone();
        return proxy_v1::proxy(
            method,
            &upstream_uri,
            upstream_headers,
            body,
            upstream_base,
            engine::proxy_slot0_coordinator(),
            recovery,
            true,
        )
        .await;
    }

    // Module lifecycle is enforced before any native tool handler can spawn, write or fetch. The
    // check only reads modules-state.json; modular run has its own id-specific gate in modular_tools.
    if let Some((value, status)) = modules_registry::route_refusal(&state.data_dir, method.as_str(), &uri, &body) {
        return json(value, status);
    }
    if let Some((value, status)) = desktop_visual_route_refusal(
        method.as_str(),
        &uri,
        &body,
        crate::desktop::guard::control_enabled(&state),
    ) {
        return json(value, status);
    }

    // Tool permissions are enforced here as well as in the browser. In particular, the two search
    // doors share one path but must not share a bypass: a web query needs web, a file pattern docs.
    if let Some(family) = tools::request_tool_family(method.as_str(), &uri, &body) {
        let prefs = compat::prefs_snapshot(&state);
        if !tools::tool_family_allowed(&prefs, family) {
            return tools::tool_permission_refused(&uri, family);
        }
    }

    // Task 1.1: export a stored conversation. The format comes from the query, the id from the path.
    if method.as_str() == "GET" && uri.starts_with("/api/export/") {
        let id = uri["/api/export/".len()..].to_string();
        let format = query
            .split('&')
            .find(|p| p.starts_with("format="))
            .map(|p| &p[7..])
            .unwrap_or("md");
        if let compat::Reply::Json(value, status) = compat::export_session(&state, &id, format) {
            return json(value, status);
        }
    }

    // Deep-hardening Stage 2: the session-scoped export door (`GET /api/sessions/{id}/export`) and
    // the validated import door (`POST /api/sessions/import`). The id is percent-decoded here, the
    // same reading rule every other query-carrying door uses, and both doors answer through the
    // same storage functions the older `/api/export/` route uses - one writer, one reader.
    if method.as_str() == "GET" && uri.starts_with("/api/sessions/") && uri.ends_with("/export") {
        let id = percent_decode(&uri["/api/sessions/".len()..uri.len() - "/export".len()]);
        let format = query
            .split('&')
            .find(|p| p.starts_with("format="))
            .map(|p| &p[7..])
            .unwrap_or("md");
        if let compat::Reply::Json(value, status) = compat::export_session(&state, &id, format) {
            return json(value, status);
        }
    }
    if method.as_str() == "POST" && uri == "/api/sessions/import" {
        let parsed: Value = match serde_json::from_slice(&body) {
            Ok(value) => value,
            Err(_) => {
                return json(
                    serde_json::json!({
                        "error": "the import body is not valid JSON",
                        "status": 400,
                        "note": "Nothing was written: an import that cannot be read is refused whole."
                    }),
                    StatusCode::BAD_REQUEST,
                );
            }
        };
        if let compat::Reply::Json(value, status) = compat::import_session(&state, &parsed) {
            return json(value, status);
        }
    }
    // Deep-hardening Stage 3: the prompt and context token breakdown inspector. The body carries
    // the conversation frames (and optionally the tool schemas and the memory switch) exactly as
    // a chat turn would; the answer is the estimate of what the engine would receive.
    if method.as_str() == "POST" && uri == "/api/chat/context-inspect" {
        let parsed: Value = match serde_json::from_slice(&body) {
            Ok(value) => value,
            Err(_) => {
                return json(
                    serde_json::json!({
                        "error": "the inspect body is not valid JSON",
                        "status": 400,
                        "note": "Nothing was measured: an inspector that cannot read its input says so."
                    }),
                    StatusCode::BAD_REQUEST,
                );
            }
        };
        if let compat::Reply::Json(value, status) = prompt::context_inspect(&state, &parsed) {
            return json(value, status);
        }
    }

    // Package 3: `/api/voice/*` is answered natively below, by `Release\bin\whisper-cli.exe`. The
    // Python bridge on :47932 is retired - it is never raised, and Stage 2C-3 removed the launch
    // path's bridge hook with the worker stack - so there is no forward, no fallback and no
    // `bridge` field: one door, one owner, one honest answer. A machine without Python keeps
    // dictation exactly as a machine with it does.

    match (method.as_str(), uri.as_str()) {
        ("GET", "/api/health") => {
            let status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner()).clone();
            let (engine_mode, model_id) = status.identity();
            // The engine server and the weights are separate. A lazy raise answers on the engine port
            // while nothing is allocated, so `weightsLoaded` comes from the worker's own `loaded` flag;
            // with no sample yet, an idle raise is reported as NOT loaded. Both lifecycle switches come
            // out of `engine::lifecycle_flags`, the one reader (fix 1): this body used to print a hard
            // `autoLoad: false` while `/api/engine` printed the auto-start switch under that name.
            let lifecycle = engine::lifecycle_flags(&state.exe_dir, &state.data_dir);
            let lazy = lifecycle.lazy_load();
            let (backend, endpoint) = engine::backend_of(&state.exe_dir, &state.data_dir);
            let external = backend == "external";
            let weights_loaded = if external {
                false
            } else {
                match compat::weights_loaded() {
                    Some(v) => v,
                    None => status.phase == "Running" && !lazy,
                }
            };
            // Block 2: the one authoritative lifecycle word. `generating` is the bus fact (frames
            // crossed inside the hot window), `loading` is the in-flight guard a load action holds;
            // the derivation is a pure function of the same four facts every door already carries.
            let generating = bus_is_hot();
            // The active model name, local or external, computed once so the state object and the
            // body's own `model_id` can never print two different names for the same machine.
            let effective_model = if external { external_model_id() } else { model_id.clone() };
            // The honest phase word: an unreachable external provider reads Stopped, never the
            // stored cold-start card, so this body and its state object never disagree.
            let up = state.engine_up.load(std::sync::atomic::Ordering::Relaxed);
            let phase = effective_phase(backend, up, &status);
            let state_obj = unified_state_payload(&state, &status, effective_model.as_str(), weights_loaded);
            json(
                serde_json::json!({
                    "app": "UnStrata_V2",
                    "uiPort": crate::api_port(),
                    "enginePort": if external { 0 } else { engine::engine_port() },
                    "engineStatus": phase,
                    // Block 2: the single state object every surface reads. `value` is one of the
                    // six lifecycle words; `model` names the exact active model (empty when none is
                    // resident or the disk cannot back the name); the rest are the facts it derived
                    // from, so a screen can explain its own word instead of guessing.
                    "state": state_obj,
                    "generating": generating,
                    // Performance Package 1: the out-of-band task register - the goal, the verifications
                    // that passed, and the edit/command hypotheses that already failed. It lives beside
                    // the session, so no compaction can shrink it, and this door is where a screen or a
                    // QA script can read it back.
                    "taskRegister": register::snapshot(),
                    // The three-state lifecycle beside the phase word: no service, a service with
                    // nothing resident (WorkerIdle), or weights resident (ModelLoaded). Derived from the
                    // same two facts this body already carries, so no door can disagree.
                    "lifecycle": engine::lifecycle(phase, weights_loaded),
                    "autoLoad": lifecycle.auto_load,
                    "autoStart": lifecycle.auto_start,
                    "lazyLoad": lifecycle.lazy_load(),
                    "weightsLoaded": weights_loaded,
                    "weightsMode": if lazy { "on-demand" } else { "at-start" },
                    // Embedded mode is this release's own local legacy on 8080. External mode is a
                    // server somebody else raised, so it is not local and the port is not ours.
                    "is_local": !external,
                    // The same fact in the word the screens print beside a budget: a Remote server is
                    // not bounded by this host's RAM, and a budget block printed under it is a reading
                    // of this machine, not a limit on that one.
                    "engineLocation": if external { "Remote" } else { "Local" },
                    "provider": if external { "external" } else { "local" },
                    "engine_mode": if external { "external" } else { engine_mode.as_str() },
                    "engineBackend": backend,
                    "externalEndpoint": endpoint.unwrap_or_default(),
                    "activeBase": engine_base(),
                    // For an external provider the id is the provider's own, read from its model
                    // list; empty until the provider answers.
                    "model_id": effective_model.clone(),
                    // The stream epoch: Stop raises it, a stream opened before it is cut. Reading it
                    // here makes the cut observable without a debugger.
                    "streamEpoch": state.stream_epoch_now(),
                    // D8-1: the frame this window wears. The page paints its own corners and its own
                    // three controls only when the OS drew none; under `--safe-mode` the caption is
                    // back and the in-page controls hide. `windowMaximized` comes from the kernel, so
                    // the rounding follows the real window state instead of a guess from a resize.
                    "frameless": !crate::safe_mode(),
                    "windowMaximized": crate::win::is_maximized(state.caption_hwnd.load(std::sync::atomic::Ordering::Relaxed)),
                    "ours": true
                }),
                StatusCode::OK,
            )
        }
        // D8-1: the frame this window wears is the host's fact, not the page's guess. The page asks
        // once at boot - whether the OS drew a caption at all decides whether the in-page controls
        // exist - and again on every resize, because maximising a glass window squares its corners.
        ("GET", "/api/window") => json(
            serde_json::json!({
                "status": "ok",
                "frameless": !crate::safe_mode(),
                "maximized": crate::win::is_maximized(state.caption_hwnd.load(std::sync::atomic::Ordering::Relaxed)),
                "windowSeen": state.caption_hwnd.load(std::sync::atomic::Ordering::Relaxed) != 0,
                "actions": crate::win::WINDOW_ACTIONS
            }),
            StatusCode::OK,
        ),
        // R.3: the header's three window controls. The bundle has no Tauri window API (the config
        // declares windows: [] and withGlobalTauri: false), so the only honest path to the OS caption
        // is this route: one WM_SYSCOMMAND on the stored handle. A handle of 0 or an unknown action
        // answers ok:false with the real list - the UI then hides the control instead of painting a
        // button that does nothing.
        ("POST", "/api/window") => {
            let parsed: Value = if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&body).unwrap_or(Value::Null)
            };
            let action = String::from(parsed["action"].as_str().unwrap_or(""));
            let hwnd = state.caption_hwnd.load(std::sync::atomic::Ordering::Relaxed);
            // The kernel's own answer to WM_SYSCOMMAND is 0 whether or not the window moved, so the
            // state is read on both sides of the call and the report is built from what changed. A
            // page that is told a working Minimize failed hides its own controls and leaves the person
            // with a window they cannot bring back.
            let before = crate::win::window_state(hwnd);
            let asked = crate::win::window_action(hwnd, action.as_str());
            let after = crate::win::window_state(hwnd);
            // `SendMessageW` answers 0 for a `WM_SYSCOMMAND` it handled, so the kernel's return value
            // says nothing about the window. What the control did is read from the window itself: the
            // name has to be one this app accepts, and the state has to have moved the way that action
            // moves it. A page that is told a working Minimize failed hides its own controls and
            // leaves the person with a minimized window they cannot bring back.
            let named = crate::win::WINDOW_ACTIONS.contains(&action.as_str());
            let done = named && hwnd != 0 && crate::win::action_landed(action.as_str(), before, after);
            json(
                serde_json::json!({
                    "ok": done,
                    "applied": done,
                    "action": action,
                    "windowSeen": hwnd != 0,
                    "actions": crate::win::WINDOW_ACTIONS,
                    // Read back from the kernel after the action, so the tile that just toggled knows
                    // which glyph it wears next and the page keeps its controls instead of discarding
                    // a cluster that works.
                    "windowMaximized": after.maximized,
                    "windowMinimized": after.minimized,
                    "windowOnScreen": after.on_screen,
                    // Kept in the answer because it is the number that misled this door once: 0 here
                    // does not mean the window did not move.
                    "kernelAnswer": asked,
                    "note": if done {
                        "The OS moved the window through WM_SYSCOMMAND."
                    } else if hwnd == 0 {
                        "No window handle yet; the window was left as the OS drew it."
                    } else {
                        "The kernel refused that action, or the body named an action this app does not accept."
                    }
                }),
                StatusCode::OK,
            )
        }
        // The palette hands the caption colour it actually painted (--st-bg-base) and the ink it
        // painted beside it. CSS cannot reach the bar the OS draws, so DWM is asked here. A body
        // that names no colour, or a window that does not exist yet, answers painted:false - the
        // request is never answered as if the bar had changed.
        ("POST", "/api/titlebar") => {
            let parsed: Value = if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&body).unwrap_or(Value::Null)
            };
            let caption = crate::win::colorref(parsed["color"].as_str().unwrap_or(""));
            let text = crate::win::colorref(parsed["text"].as_str().unwrap_or(""));
            let dark = parsed["scheme"].as_str() == Some("dark");
            let hwnd = state.caption_hwnd.load(std::sync::atomic::Ordering::Relaxed);
            let painted = match (caption, text) {
                (Some(c), Some(t)) => crate::win::paint_caption(hwnd, c, t, dark),
                _ => false,
            };
            json(
                serde_json::json!({
                    "ok": painted,
                    "painted": painted,
                    "scheme": parsed["scheme"].as_str().unwrap_or("dark"),
                    "color": parsed["color"].as_str().unwrap_or(""),
                    "windowSeen": hwnd != 0,
                    "note": if painted {
                        "The OS caption was repainted through DWM."
                    } else if hwnd == 0 {
                        "No window handle yet; the caption was left as the OS drew it."
                    } else {
                        "The body named no hex colour, so the caption was left alone."
                    }
                }),
                StatusCode::OK,
            )
        }
        // The bundle reads `hardware.memory`, `hardware.gpus[]`, `hardware.processors[]`. The raw
        // snapshot nests cpu/gpu/ram instead, so the reshaped form is what this route answers;
        // the measured numbers and the declared limits are still inside it.
        // The engine counters, under the names a poller may ask for. All answer 200 with JSON; none
        // of them is a static asset lookup, so no poller ever sees a 404 here. `/api/engine/metrics`
        // is the compact proxy this process reads off the engine's own port (spec v5.1, Block 2.2);
        // `/metrics` and `/v1/metrics` keep the full sample the Monitor maps its tiles onto.
        ("GET", "/metrics") | ("GET", "/v1/metrics") => json(metrics_payload(&state), StatusCode::OK),
        ("GET", "/api/engine/metrics") => {
            let (payload, code) = engine_metrics_proxy(&state).await;
            json(payload, StatusCode::from_u16(code).unwrap_or(StatusCode::OK))
        }
        // The UI's own state on disk (spec v5.1, Block 2.1) was retired in Batch 2: the page keeps its
        // choices behind `/api/ui/settings`, and nothing in the shipped interface or the engine asked this
        // door a question. Its arms and its handlers left the tree with the route.
        ("GET", "/api/hardware") => json(compat::hardware_bundle(&state), StatusCode::OK),
        // The Environment & Hardware Diagnostics card: SMBIOS memory, binary preflight, WebView2, PCIe
        // link and the sysmem-fallback guidance. Every read is read-only and needs no admin rights.
        ("GET", "/api/diagnostics") => json(crate::hardware::diagnostics_bundle(&state.exe_dir, &state.data_dir), StatusCode::OK),
        // The sanitized GitHub issue bug report: the diagnostics bundle rendered as Markdown, with the
        // account name and local machine paths stripped so it can be pasted into an issue.
        ("GET", "/api/bug-report") => {
            let bundle = crate::hardware::diagnostics_bundle(&state.exe_dir, &state.data_dir);
            json(serde_json::json!({ "markdown": crate::hardware::build_bug_report(&bundle, APP_VERSION) }), StatusCode::OK)
        }
        // The telemetry stream: a hardware + engine frame immediately, then every 750 ms.
        ("GET", "/api/telemetry/stream") => telemetry_stream(&state),
        // The System Monitor's Storage & Disk Speed card. The census is read-only; the benchmark runs
        // only on an explicit click and off the async runtime, because it holds a disk for a moment.
        ("GET", "/api/disk/drives") => {
            let answer = tokio::task::spawn_blocking(|| disk_bench::list_drives())
                .await
                .unwrap_or_else(|_| serde_json::json!({ "drives": [] }));
            json(answer, StatusCode::OK)
        }
        ("POST", "/api/disk/benchmark") => {
            let drive = serde_json::from_slice::<Value>(&body)
                .ok()
                .and_then(|v| v["drive"].as_str().map(String::from))
                .unwrap_or_default();
            let answer = tokio::task::spawn_blocking(move || disk_bench::benchmark_drive(&drive))
                .await
                .unwrap_or_else(|_| Err("the benchmark did not finish".to_string()));
            match answer {
                Ok(view) => json(view, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "error": reason }), StatusCode::BAD_REQUEST),
            }
        }
        ("GET", "/api/workspace/baseline") => {
            /* Phase 9, item 3: the workspace as it stood when this prompt opened, so a file that was
               already dirty before the model touched it never blocks `finish_task`. The read runs off the
               runtime: it asks git, and git can take a moment on a large checkout. */
            let root = state.exe_dir.clone();
            let answer = tokio::task::spawn_blocking(move || tools::workspace_baseline(&root))
                .await
                .unwrap_or_else(|_| serde_json::json!({ "git": false, "files": [], "reason": "the baseline read did not finish" }));
            json(answer, StatusCode::OK)
        }
        ("GET", "/api/engine") => {
            let status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner()).clone();
            let mut payload = status.payload();
            // An external provider is not this release's local legacy: the route says so, so a screen
            // reading `provider` or `engine_mode` cannot call a foreign server a local engine.
            let (backend, endpoint) = engine::backend_of(&state.exe_dir, &state.data_dir);
            if backend == "external" {
                payload["engineBackend"] = Value::String(String::from("external"));
                payload["externalEndpoint"] = Value::String(endpoint.unwrap_or_default());
                payload["activeBase"] = Value::String(engine_base());
                payload["provider"] = Value::String(String::from("external"));
                payload["engine_mode"] = Value::String(String::from("external"));
                payload["is_local"] = Value::Bool(false);
                // The provider's own id from its model list. Until the provider answered, the field
                // stays empty: an empty field is honest, a remembered name is not.
                payload["model_id"] = Value::String(external_model_id());
                // The honest phase word: when the liveness probe says the provider is not answering,
                // no service exists on this machine, so the stored cold-start card must not print
                // "Running" beside a dead endpoint.
                if !state.engine_up.load(std::sync::atomic::Ordering::Relaxed) {
                    payload["status"] = Value::String(String::from(engine::LIFECYCLE_STOPPED));
                    payload["running"] = Value::Bool(false);
                }
            }
            payload["plan"] = engine::plan(&state.exe_dir, &state.data_dir);
            // Phase 9, item 5: which context endpoints this engine refused with 404 or 405. The ceiling
            // the screens show then comes from the run config rather than from the engine, and the reason
            // is on the record instead of being invisible.
            payload["ctxProbeRefusals"] = Value::from(
                engine::ctx_probe_refusals()
                    .into_iter()
                    .map(|(url, code)| serde_json::json!({ "url": url, "code": code }))
                    .collect::<Vec<Value>>(),
            );
            payload["log"] = serde_json::Value::String(log_tail(&state.data_dir, 40));
            // The two lifecycle switches, from the one reader (fix 1). `autoStart` is the switch the
            // Models screen shows and `pollEngine` writes into the app state; it used to be carried in
            // `autoLoad`, a field whose name says the opposite, while `/api/health` printed a hard false
            // for the same field. A refusal of the automatic raise is carried in `note`, so the manual
            // button says why nothing loaded.
            let lifecycle = engine::lifecycle_flags(&state.exe_dir, &state.data_dir);
            payload["autoStart"] = Value::Bool(lifecycle.auto_start);
            payload["autoLoad"] = Value::Bool(lifecycle.auto_load);
            // Whether the next raise loads the weights or leaves them on disk, and whether they are
            // in memory now. The Models screen labels the button from these, so an idle engine must
            // not read as a loaded one.
            payload["lazyLoad"] = Value::Bool(lifecycle.lazy_load());
            let weights_loaded = if backend == "external" {
                false
            } else {
                match compat::weights_loaded() {
                    Some(v) => v,
                    None => status.phase == "Running" && lifecycle.auto_load,
                }
            };
            payload["weightsLoaded"] = Value::Bool(weights_loaded);
            // The three-state word belongs in this body too. `/api/health` carried it and this route did
            // not, so the Models screen - which reads this one - had no way to tell WorkerIdle from
            // Stopped, and that difference is exactly what its two buttons act on (D7-1). The phase it
            // reads is the honest one: an unreachable external provider answers Stopped, never the
            // stored cold-start card.
            let up = state.engine_up.load(std::sync::atomic::Ordering::Relaxed);
            let phase = effective_phase(backend, up, &status);
            payload["lifecycle"] = Value::String(String::from(engine::lifecycle(phase, weights_loaded)));
            payload["weightsMode"] = Value::String(String::from(lifecycle.weights_mode()));
            // Block 2: the one authoritative lifecycle state, the same object `/api/health` answers, so
            // the Models screen (which reads this route) and the head strip (which reads health) can
            // never paint contradictory words about the same machine. The model name is whatever this
            // body already printed as `model_id`, local or external, so the two can never disagree.
            let current_model = payload["model_id"].as_str().unwrap_or("").to_string();
            payload["state"] = unified_state_payload(&state, &status, current_model.as_str(), weights_loaded);
            // The Models screen reads `engine.expert.map(...)` straight off this route; without the
            // settings the page throws into the app's error boundary.
            let (beginner, expert) = compat::engine_settings(&state);
            payload["beginner"] = beginner;
            payload["expert"] = expert;
            payload["autoLadder"] = engine::auto_ladder_status(
                &state.exe_dir,
                &state.data_dir,
                compat::active_model_path(&state).as_deref(),
            );
            json(payload, StatusCode::OK)
        }
        ("POST", "/api/engine/config") => {
            // Task 0.6: the launch controls the UI changed. The changes are checked whole before
            // anything is written, so one bad value leaves the config untouched.
            let incoming = serde_json::from_slice::<serde_json::Value>(&body)
                .unwrap_or_else(|_| serde_json::json!({ "set": {} }));
            let set = incoming["set"].clone();
            // HOTFIX: a local model pick writes model_path through this door, and the flip it
            // carries out of an external backend must leave the in-memory engine state as clean as
            // the backend door's own embedded branch leaves it. Without this, the chat door kept
            // forwarding to the saved provider until the next restart: the file said embedded while
            // the process still owned the external base.
            let was_external = engine::backend_of(&state.exe_dir, &state.data_dir).0 == "external";
            match engine::launch_apply(&state.exe_dir, &state.data_dir, &set) {
                Ok(view) => {
                    if was_external && set.get("model_path").is_some()
                        && engine::backend_of(&state.exe_dir, &state.data_dir).0 != "external"
                    {
                        set_external_base(None);
                        engine::set_external_key(None);
                        engine::set_model_override(None);
                        state.mark_engine_down();
                        *state.engine_status.lock().unwrap_or_else(|p| p.into_inner()) = engine::Status::stopped();
                        crate::log(&state.data_dir, "engine backend set to embedded by a local model pick\n");
                    }
                    if set.get("ctx_size").is_some() || set.get("maxContext").is_some() || set.get("model_path").is_some() {
                        engine::clear_ephemeral_ladder_ctx();
                    }
                    json(view, StatusCode::OK)
                }
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        ("GET", "/api/engine/config") => {
            let exe_dir = state.exe_dir.clone();
            let data_dir = state.data_dir.clone();
            let view = blocking_value(move || engine::launch_view(&exe_dir, &data_dir)).await;
            json(view, StatusCode::OK)
        },
        // ---- Stage 9.7c: the workspace root the file and command tools are scoped to ----
        // GET names the effective root and where it came from. POST sets it (a path this door
        // validates: absolute, existing, not a drive root, no dot-dot, never inside the OS tree or
        // this app's own data folders) or clears it with an empty path, which returns the doors to
        // the release's own folder.
        ("GET", "/api/workspace") => json(tools::workspace_view(&state), StatusCode::OK),
        ("POST", "/api/workspace") => {
            let parsed = serde_json::from_slice::<serde_json::Value>(&body).unwrap_or(serde_json::Value::Null);
            let raw = parsed["path"].as_str().unwrap_or("").trim().to_string();
            if raw.is_empty() {
                tools::clear_workspace_root(&state);
                json(tools::workspace_view(&state), StatusCode::OK)
            } else {
                match tools::store_workspace_root(&state, &raw) {
                    Ok(_) => json(tools::workspace_view(&state), StatusCode::OK),
                    /* The refusal carries the rule it broke under both keys the clients read: the
                       shell's transport names `error`, the ledger and the debug surfaces read `note`. */
                    Err(reason) => json(
                        serde_json::json!({ "ok": false, "error": reason, "note": reason }),
                        StatusCode::BAD_REQUEST,
                    ),
                }
            }
        }
        // ---- Stage 9.11: the native folder browser behind the workspace pill ----
        // The dialog is modal on its own thread, so it runs off the async pump: the route waits
        // for the person's pick (or their cancel) and answers the path, and the pill then writes
        // it through the same POST door every other surface uses. One storage rule, one validation.
        ("POST", "/api/workspace/pick") => {
            let picked = tokio::task::spawn_blocking(|| crate::win::pick_folder_dialog("Select the workspace folder"))
                .await
                .unwrap_or(None);
            json(
                serde_json::json!({
                    "ok": true,
                    "cancelled": picked.is_none(),
                    "path": picked.map(|p| p.display().to_string()).unwrap_or_default()
                }),
                StatusCode::OK,
            )
        }
        // ---- the backend switch: embedded core vs an external OpenAI-compatible server ----
        ("GET", "/api/engine/backend") => {
            let (backend, endpoint) = engine::backend_of(&state.exe_dir, &state.data_dir);
            // Stage 3B: the external profile card's facts ride with the switch. The key itself is
            // never answered back - the card learns only whether one is set and from where.
            let mut payload = serde_json::json!({
                "backend": backend,
                "externalEndpoint": endpoint.unwrap_or_default(),
                "activeBase": engine_base(),
                "embeddedPort": engine::engine_port()
            });
            let profile = engine::backend_profile(&state.data_dir);
            payload["apiKeySet"] = profile["apiKeySet"].clone();
            payload["apiKeySource"] = profile["apiKeySource"].clone();
            payload["modelId"] = profile["modelId"].clone();
            payload["strictOpenAi"] = profile["strictOpenAi"].clone();
            json(payload, StatusCode::OK)
        }
        ("POST", "/api/engine/backend") => {
            let incoming = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            // Stage 3B: the whole profile rides in one write - endpoint, key, model override and
            // the StrictOpenAi switch - and a field the request omits keeps its stored value.
            match engine::backend_set(&state.data_dir, &incoming) {
                Ok(saved) => {
                    if saved["backend"].as_str() == Some("external") {
                        // HOTFIX: taking the wheel while a weightless service this app raised is
                        // still running would orphan it on the band port - the slot is cleared but
                        // the process lives on holding the port, and the next local send would
                        // forward into a server that holds no model ("model not found"). Stop what
                        // the slot owns before the handover, exactly as the standby path stops it.
                        engine::cancel_pending_launches();
                        if let Some(mut running) = state.engine_running.lock().unwrap_or_else(|p| p.into_inner()).take() {
                            engine::stop(&mut running);
                        }
                        let base = saved["externalEndpoint"].as_str().unwrap_or("").to_string();
                        set_external_base(Some(&base));
                        engine::set_external_key(saved["apiKey"].as_str().map(str::trim).filter(|s| !s.is_empty()));
                        engine::set_model_override(saved["modelId"].as_str().map(str::trim).filter(|s| !s.is_empty()));
                        strict_openai::set_enabled(saved["strictOpenAi"].as_bool().unwrap_or(true));
                        state.mark_external_up();
                        let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                        status.phase = "Running";
                        status.pid = 0;
                        status.engine = base.clone();
                        status.note = format!("External provider {base}: the host proxies to it; no subprocess was raised.");
                        crate::log(&state.data_dir, &format!("engine backend set to external: {base}\n"));
                    } else {
                        set_external_base(None);
                        engine::set_external_key(None);
                        engine::set_model_override(None);
                        state.mark_engine_down();
                        *state.engine_status.lock().unwrap_or_else(|p| p.into_inner()) = engine::Status::stopped();
                        crate::log(&state.data_dir, "engine backend set to embedded\n");
                    }
                    let profile = engine::backend_profile(&state.data_dir);
                    json(
                        serde_json::json!({
                            "ok": true,
                            "status": if saved["backend"].as_str() == Some("external") { "Running" } else { "Stopped" },
                            "running": saved["backend"].as_str() == Some("external"),
                            "backend": saved["backend"].clone(),
                            "externalEndpoint": saved["externalEndpoint"].clone(),
                            "activeBase": engine_base(),
                            "apiKeySet": profile["apiKeySet"].clone(),
                            "apiKeySource": profile["apiKeySource"].clone(),
                            "modelId": profile["modelId"].clone(),
                            "strictOpenAi": profile["strictOpenAi"].clone()
                        }),
                        StatusCode::OK,
                    )
                }
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        // ---- UI Overhaul 2: the provider's model list, fetched host-side ----
        // The wire fence keeps this page talking to its own ports only, so the Fetch models door
        // rides the host: the stored endpoint and the stored key walk GET /v1/models, and a missing
        // endpoint or a missing key answers a refusal locally - no network call, no hang, so a button
        // pressed with nothing configured never waits. The ids come back as data and the card paints
        // them as chips that fill the manual model id field.
        ("POST", "/api/engine/fetch_models") => {
            let incoming = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let (backend, endpoint) = engine::backend_of(&state.exe_dir, &state.data_dir);
            let typed = incoming["endpoint"].as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from);
            let saved_endpoint = endpoint.clone();
            let base = typed.clone().or(endpoint)
                .map(|b| b.trim_end_matches('/').to_string())
                .filter(|b| !b.is_empty());
            let Some(base) = base else {
                return json(serde_json::json!({ "ok": false, "reason": "No endpoint to fetch from: press a provider preset or type one first." }), StatusCode::OK);
            };
            if typed.is_none() && backend != "external" {
                return json(serde_json::json!({ "ok": false, "reason": "The stored backend is the embedded engine; type an external endpoint to fetch its model list." }), StatusCode::OK);
            }
            let saved = engine::read_json(&state.data_dir.join(engine::BACKEND_FILE));
            let environment = std::env::var("UNSTRATA_EXTERNAL_API_KEY").ok();
            let key = fetch_models_key(&incoming, &saved, typed.as_deref(), saved_endpoint.as_deref(), environment);
            let anonymous_loopback = endpoint_is_loopback(&base);
            if key.is_none() && !anonymous_loopback {
                return json(serde_json::json!({ "ok": false, "reason": "No API key is set or stored for this endpoint; set one first." }), StatusCode::OK);
            }
            let Some(client) = web::exa_client() else {
                return json(serde_json::json!({ "ok": false, "reason": "The provider client could not be built." }), StatusCode::OK);
            };
            let mut request = client
                .get(format!("{base}/models"))
                .header(reqwest::header::USER_AGENT, web::WEB_SEARCH_USER_AGENT)
                .timeout(std::time::Duration::from_secs(8));
            if let Some(key) = key {
                request = request.header("Authorization", format!("Bearer {key}"));
            }
            let sent = request.send().await;
            match sent {
                Err(_) => {
                    let reason = if anonymous_loopback {
                        "The local provider could not be reached. Check that Ollama, vLLM, or UnStrata is running on this endpoint."
                    } else {
                        "The provider could not be reached. Check the endpoint and your connection."
                    };
                    json(serde_json::json!({ "ok": false, "reason": reason }), StatusCode::OK)
                }
                Ok(resp) => {
                    let code = resp.status().as_u16();
                    if code != 200 {
                        json(serde_json::json!({ "ok": false, "reason": format!("The provider answered HTTP {code}.") }), StatusCode::OK)
                    } else {
                        match modular_tools::read_response_bounded(resp, 1024 * 1024).await {
                            Ok((_, true)) => json(serde_json::json!({ "ok": false, "reason": "The provider model list exceeded the 1 MB response ceiling." }), StatusCode::OK),
                            Ok((bytes, _)) => {
                                let text = String::from_utf8_lossy(&bytes);
                                let parsed: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
                                let ids: Vec<String> = parsed["data"].as_array().cloned().unwrap_or_default()
                                    .into_iter()
                                    .filter_map(|row| row["id"].as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from))
                                    .take(24)
                                    .collect();
                                if ids.is_empty() {
                                    json(serde_json::json!({ "ok": false, "reason": "The provider answered no model ids; type the id by hand." }), StatusCode::OK)
                                } else {
                                    json(serde_json::json!({ "ok": true, "ids": ids, "base": base }), StatusCode::OK)
                                }
                            }
                            Err(_) => json(serde_json::json!({ "ok": false, "reason": "The provider model list could not be read." }), StatusCode::OK),
                        }
                    }
                }
            }
        }
        // ---- Package 3: the engine selection - this release's legacy vs upstream llama-server ----
        ("GET", "/api/engine/kind") => json(engine::engine_kind_options(&state.exe_dir, &state.data_dir), StatusCode::OK),
        ("POST", "/api/engine/kind") => {
            let incoming = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            match engine::set_engine_kind_choice(&state.exe_dir, &state.data_dir, incoming["engine"].as_str().unwrap_or("")) {
                Ok(view) => {
                    crate::log(&state.data_dir, &format!("engine kind set to {}\n", view["engine"].as_str().unwrap_or("")));
                    json(view, StatusCode::OK)
                }
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        // Pass 5B: cached reads never spawn; a run is explicit, off-worker, and mutually exclusive
        // with inference and with every engine lifecycle action.
        ("GET", "/api/packs/bench") => {
            let param = |wanted: &str| query.split('&').find_map(|pair| {
                let (key, value) = pair.split_once('=')?;
                (key == wanted).then(|| percent_decode(value))
            });
            let binary = param("binarySha256").unwrap_or_default();
            let arch = param("modelArch").unwrap_or_default();
            json(engine::packs::bench_view_with_compatibility(&state.data_dir, &binary, &arch), StatusCode::OK)
        },
        ("POST", "/api/packs/bench") => {
            let phase = state.engine_status.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).phase;
            let engine_load = state.load_in_flight.load(std::sync::atomic::Ordering::Acquire)
                || matches!(phase, "Starting" | "Loading" | "Unloading" | "Running" | "Ready" | "Loaded")
                || state.engine_owned.load(std::sync::atomic::Ordering::Acquire)
                || state.engine_up.load(std::sync::atomic::Ordering::Acquire)
                || state.engine_running.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).is_some();
            if active_stream_count() > 0 || engine_load {
                return json(
                    serde_json::json!({
                        "ok": false,
                        "code": "bench_conflict",
                        "note": "a pack benchmark cannot run during an active stream, engine load, or running/loaded engine",
                    }),
                    StatusCode::CONFLICT,
                );
            }
            let request = match serde_json::from_slice::<engine::pack_bench::BenchRunRequest>(&body) {
                Ok(request) => request,
                Err(error) => {
                    return json(
                        serde_json::json!({ "ok": false, "note": format!("invalid pack benchmark request: {error}") }),
                        StatusCode::BAD_REQUEST,
                    );
                }
            };
            let Some(guard) = engine::pack_bench::PackBenchRunGuard::claim() else {
                return json(
                    serde_json::json!({ "ok": false, "code": "bench_in_flight", "note": "another pack benchmark is already running" }),
                    StatusCode::CONFLICT,
                );
            };
            let data_dir = state.data_dir.clone();
            let exe_dir = state.exe_dir.clone();
            let outcome = tokio::task::spawn_blocking(move || {
                let _guard = guard;
                let mut runner = engine::pack_bench::PackBenchRunner::production(data_dir, exe_dir);
                runner.run_http_request(request)
            }).await;
            match outcome {
                Ok(Ok(records)) => json(serde_json::json!({ "ok": true, "records": records }), StatusCode::OK),
                Ok(Err(reason)) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
                Err(error) => json(
                    serde_json::json!({ "ok": false, "note": format!("the pack benchmark task failed: {error}") }),
                    StatusCode::INTERNAL_SERVER_ERROR,
                ),
            }
        }
        // ---- Stage 2: selective engine packs and isolated per-model profiles ----
        ("GET", "/api/engine/packs") => {
            let data_dir = state.data_dir.clone();
            let view = blocking_value(move || engine::packs::pack_view(&data_dir)).await;
            json(view, StatusCode::OK)
        },
        ("POST", "/api/engine/packs/install") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let id = parsed["engineId"].as_str().unwrap_or("").to_string();
            let channel = parsed["channel"].as_str().unwrap_or("stable").to_string();
            let version = parsed["version"].as_str().filter(|v| !v.is_empty()).map(String::from);
            let Some(install_guard) = engine::updater::InstallBusyGuard::claim() else {
                return json(serde_json::json!({ "ok": false, "code": "install_in_flight", "note": "another engine pack operation is already running" }), StatusCode::CONFLICT);
            };
            let data_dir = state.data_dir.clone();
            let outcome = tokio::task::spawn_blocking(move || {
                let _guard = install_guard;
                engine::packs::install_pack(&data_dir, &id, &channel, version.as_deref())
            }).await;
            match outcome {
                Ok(Ok(value)) => json(value, StatusCode::OK),
                Ok(Err(reason)) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
                Err(error) => json(serde_json::json!({ "ok": false, "note": format!("the pack install task failed: {error}") }), StatusCode::INTERNAL_SERVER_ERROR),
            }
        }
        ("POST", "/api/engine/packs/select") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let id = parsed["engineId"].as_str().unwrap_or("");
            let version = parsed["version"].as_str();
            match engine::packs::select_pack(&state.data_dir, id, version) {
                Ok(value) => json(value, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        ("POST", "/api/engine/packs/pin") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            match engine::packs::pin_pack(&state.data_dir, parsed["engineId"].as_str().unwrap_or(""), parsed["version"].as_str().unwrap_or("")) {
                Ok(value) => json(value, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        ("POST", "/api/engine/packs/channel") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            match engine::packs::set_channel(&state.data_dir, parsed["engineId"].as_str().unwrap_or(""), parsed["channel"].as_str().unwrap_or("")) {
                Ok(value) => json(value, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        ("DELETE", "/api/engine/packs/remove") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            match engine::packs::remove_pack(&state.data_dir, parsed["engineId"].as_str().unwrap_or(""), parsed["version"].as_str().unwrap_or("")) {
                Ok(value) => json(value, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        ("POST", "/api/engine/packs/custom/register") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let path = parsed["path"].as_str().unwrap_or("").to_string();
            let Some(install_guard) = engine::updater::InstallBusyGuard::claim() else {
                return json(serde_json::json!({ "ok": false, "code": "install_in_flight", "note": "another engine pack operation is already running" }), StatusCode::CONFLICT);
            };
            let data_dir = state.data_dir.clone();
            let outcome = tokio::task::spawn_blocking(move || {
                let _guard = install_guard;
                engine::packs::register_custom_binary(&data_dir, &path)
            }).await;
            match outcome {
                Ok(Ok(value)) => json(value, StatusCode::OK),
                Ok(Err(reason)) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
                Err(error) => json(serde_json::json!({ "ok": false, "note": format!("the custom registration task failed: {error}") }), StatusCode::INTERNAL_SERVER_ERROR),
            }
        }
        ("DELETE", "/api/engine/packs/custom") => match engine::packs::remove_custom_binary(&state.data_dir) {
            Ok(value) => json(value, StatusCode::OK),
            Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
        },
        ("POST", "/api/engine/packs/probe") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let id = parsed["engineId"].as_str().unwrap_or("").to_string();
            let version = parsed["version"].as_str().filter(|v| !v.is_empty()).map(String::from);
            let Some(install_guard) = engine::updater::InstallBusyGuard::claim() else {
                return json(serde_json::json!({ "ok": false, "code": "install_in_flight", "note": "another engine pack operation is already running" }), StatusCode::CONFLICT);
            };
            let data_dir = state.data_dir.clone();
            let exe_dir = state.exe_dir.clone();
            let outcome = tokio::task::spawn_blocking(move || {
                let _guard = install_guard;
                engine::packs::probe_pack(&data_dir, &exe_dir, &id, version.as_deref())
            }).await;
            match outcome {
                Ok(Ok(value)) => json(value, StatusCode::OK),
                Ok(Err(reason)) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
                Err(error) => json(serde_json::json!({ "ok": false, "note": format!("the capability probe task failed: {error}") }), StatusCode::INTERNAL_SERVER_ERROR),
            }
        }
        ("POST", "/api/engine/packs/profile") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            match engine::packs::save_model_profile(&state.data_dir, parsed["model"].as_str().unwrap_or(""), &parsed["set"]) {
                Ok(value) => json(value, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        // ---- Package 4: engine channels - the isolated per-channel engine folders and the smart router ----
        // The Models screen's routing shelf: which channels are installed, the current mode, the manual
        // channel, and the hardware facts the auto router uses. Read-only, never touches the network.
        ("GET", "/api/engine/channels") => json(
            engine::updater::channel_status(&state.exe_dir, &state.data_dir),
            StatusCode::OK,
        ),
        // Set the routing mode (auto/manual) and, in manual mode, the chosen channel. Validated against
        // the same lists the readers trust; a bad value is refused before anything is written.
        ("POST", "/api/engine/route") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let mode = parsed["mode"].as_str().unwrap_or("");
            // An empty channel is the same as no channel: manual mode with nothing chosen falls back to
            // the legacy binary instead of being refused, so the Manual button can always be entered.
            let channel = parsed["channel"].as_str().filter(|c| !c.is_empty());
            // Stage 8: the custom channel's binary path rides the same door. An absent key leaves the
            // stored path untouched; an empty string clears it.
            let custom_path = parsed.get("customPath").and_then(Value::as_str);
            match engine::set_engine_route(&state.data_dir, mode, channel, custom_path) {
                Ok(view) => json(view, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        // The profile of one model and the channel the router would pick for it - the routing reason the
        // Models screen shows next to the Auto/Manual selector. No weights are loaded, nothing is started.
        ("POST", "/api/engine/model-profile") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let model = parsed["model"].as_str().unwrap_or("").to_string();
            let exe_dir = state.exe_dir.clone();
            let data_dir = state.data_dir.clone();
            let view = blocking_value(move || engine::model_profile_view(&exe_dir, &data_dir, &model)).await;
            json(view, StatusCode::OK)
        }
        // Install (or update) one channel from GitHub Releases. The network and the disk swap run off the
        // async runtime; the active engine is taken out of its slot first so its binary can be replaced.
        ("POST", "/api/engine/updater/install") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let channel = parsed["channel"].as_str().map(String::from).unwrap_or_default();
            if engine::updater::channel_source(&channel).is_none() {
                return json(
                    serde_json::json!({ "ok": false, "note": format!("{channel} is not a cloud channel; it cannot be updated from GitHub") }),
                    StatusCode::BAD_REQUEST,
                );
            }
            // One install at a time: a second request while a download and swap are in flight is a
            // conflict, never a second extract into the same staging folder. The claim rides an RAII
            // guard that moves into the task, so the slot releases when the task ends - a clean
            // result, an error, or a panic unwinding through it alike.
            let Some(install_guard) = engine::updater::InstallBusyGuard::claim() else {
                return json(
                    serde_json::json!({ "ok": false, "code": "install_in_flight", "note": "an install is already running on this host; wait for it to finish before starting another" }),
                    StatusCode::CONFLICT,
                );
            };
            let Some(pack_id) = engine::packs::pack_id_for_legacy_channel(&channel) else {
                return json(
                    serde_json::json!({ "ok": false, "note": format!("{channel} is not a selective managed pack; use /api/engine/packs/install") }),
                    StatusCode::BAD_REQUEST,
                );
            };
            // A/B promotion never replaces the active binary in place, so a running user engine is
            // not stopped for an update. The compatibility door keeps its asynchronous response,
            // while the actual payload goes only to data_dir/engines.
            let data_dir = state.data_dir.clone();
            tokio::task::spawn_blocking(move || {
                let _install_guard = install_guard;
                engine::packs::install_pack(&data_dir, pack_id, "stable", None)
            });
            json(
                serde_json::json!({
                    "ok": true,
                    "started": true,
                    "channel": String::from(channel.as_str()),
                    "note": "the install is running on the host; poll /api/engine/updater/progress for the live phase, bytes and error",
                }),
                StatusCode::OK,
            )
        }
        // The B1 delete door: one installed cloud channel comes off the disk. The engine leaves its
        // slot first (the same teardown the install carries - the load generation moves, the slot
        // ownership dies, the streams cut), the tree is stopped through its Job Object so no channel
        // file is in use, and the folder goes through the updater's containment checks: strictly the
        // channel's own folder plus the updater's leftovers beside it. The models tree and the
        // engine root itself are unreachable through this door.
        ("POST", "/api/engine/updater/delete") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let channel = parsed["channel"].as_str().map(String::from).unwrap_or_default();
            // The channel is checked BEFORE the engine leaves its slot: a non-cloud channel is a
            // refusal on the spot, never a stopped engine and a delete that was never going to
            // happen.
            if engine::updater::channel_source(&channel).is_none() {
                return json(
                    serde_json::json!({ "ok": false, "note": format!("{channel} is not a cloud channel; only the updater's own channels can be deleted") }),
                    StatusCode::BAD_REQUEST,
                );
            }
            // The delete claims the single slot for as long as it removes the folder: a removal can
            // never race an install that is still staging its archive, and an install can never
            // start its extraction underneath a removal. Either door meeting a claimed slot answers
            // with the same conflict the install route gives.
            let Some(delete_guard) = engine::updater::InstallBusyGuard::claim() else {
                return json(
                    serde_json::json!({ "ok": false, "code": "install_in_flight", "note": "an install or delete is in flight on this host; wait for it to finish before touching the engine folder" }),
                    StatusCode::CONFLICT,
                );
            };
            let Some(pack_id) = engine::packs::pack_id_for_legacy_channel(&channel) else {
                return json(
                    serde_json::json!({ "ok": false, "note": format!("{channel} is not a selective managed pack; use /api/engine/packs/remove") }),
                    StatusCode::BAD_REQUEST,
                );
            };
            let data_dir = state.data_dir.clone();
            let view_data_dir = data_dir.clone();
            let view = blocking_value(move || engine::packs::pack_view(&view_data_dir)).await;
            let active = view["packs"].as_array().and_then(|rows| {
                rows.iter().find(|row| row["engineId"].as_str() == Some(pack_id))
            }).and_then(|row| row["activeVersion"].as_str().map(String::from));
            let Some(version) = active else {
                return json(serde_json::json!({ "ok": false, "note": "the legacy channel has no active selective pack version" }), StatusCode::BAD_REQUEST);
            };
            let outcome = tokio::task::spawn_blocking(move || {
                let _guard = delete_guard;
                engine::packs::remove_pack(&data_dir, pack_id, &version)
            })
            .await;
            match outcome {
                Ok(Ok(value)) => json(value, StatusCode::OK),
                Ok(Err(reason)) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
                Err(e) => json(serde_json::json!({ "ok": false, "note": format!("the delete task could not run: {e}") }), StatusCode::INTERNAL_SERVER_ERROR),
            }
        }
        // Stage 5A: the progress the in-flight install reports. Read-only, never touches the network:
        // the Models screen polls it while a several-hundred-megabyte archive crosses the wire.
        ("GET", "/api/engine/updater/progress") => json(
            serde_json::json!({
                "ok": true,
                "progress": engine::updater::install_progress(),
            }),
            StatusCode::OK,
        ),
        // Stage 3B: the read half of the engine updater - what GitHub holds right now, per channel.
        // The fetch runs on a worker thread; each channel answers with its latest tag or its own error.
        ("GET", "/api/engine/updater/latest") => {
            match tokio::task::spawn_blocking(engine::updater::latest_channel_state).await {
                Ok(value) => json(value, StatusCode::OK),
                Err(e) => json(serde_json::json!({ "ok": false, "reason": format!("the latest check could not run: {e}") }), StatusCode::INTERNAL_SERVER_ERROR),
            }
        }
        // Stage 3B: the release self-check - the manifest diff of the tracked UI tree (and the binary,
        // when a release asset publishes one), decided by hash, file by file. The network call runs on
        // a worker thread; the answer carries the plan or the honest reason it could not be built.
        ("GET", "/api/updates/check") => {
            let exe_dir = state.exe_dir.clone();
            match tokio::task::spawn_blocking(move || crate::app_update::check(&exe_dir)).await {
                Ok(Ok(mut value)) => {
                    // The installed build number rides the answer too: the About pane reads the release
                    // line off this door, and the manifest names the tracked side, not this binary.
                    if let Some(map) = value.as_object_mut() {
                        map.insert(String::from("current"), serde_json::json!(APP_VERSION));
                    }
                    json(value, StatusCode::OK)
                }
                Ok(Err(reason)) => json(serde_json::json!({ "ok": false, "reason": reason }), StatusCode::BAD_GATEWAY),
                Err(e) => json(serde_json::json!({ "ok": false, "reason": format!("the check task could not run: {e}") }), StatusCode::INTERNAL_SERVER_ERROR),
            }
        }
        // Stage 3B: the sync itself. It runs detached like the engine install: the route answers at
        // once and the screen reads the live phase from /api/updates/progress. The binary swap goes
        // through the replacement image; data, models and engine are never in any plan.
        ("POST", "/api/updates/apply") => {
            let exe_dir = state.exe_dir.clone();
            tokio::task::spawn_blocking(move || {
                let _ = crate::app_update::apply(&exe_dir);
            });
            json(
                serde_json::json!({
                    "ok": true,
                    "started": true,
                    "note": "the sync is running on the host; poll /api/updates/progress for the live phase and error",
                }),
                StatusCode::OK,
            )
        }
        // Stage 3B: the sync progress the screen polls while the download crosses the wire.
        ("GET", "/api/updates/progress") => json(
            serde_json::json!({
                "ok": true,
                "progress": crate::app_update::apply_progress(),
            }),
            StatusCode::OK,
        ),
        ("GET", "/api/engine/presets") => json(engine::preset_list(&state.data_dir), StatusCode::OK),
        ("POST", "/api/engine/presets/save") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            match engine::preset_save(&state.data_dir, &parsed) {
                Ok(list) => json(list, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        ("POST", "/api/engine/presets/delete") => {
            let id = serde_json::from_slice::<Value>(&body)
                .ok()
                .and_then(|v| v["id"].as_str().map(String::from))
                .unwrap_or_default();
            match engine::preset_delete(&state.data_dir, &id) {
                Ok(list) => json(list, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        ("POST", "/api/engine/presets/apply") => {
            let id = serde_json::from_slice::<Value>(&body)
                .ok()
                .and_then(|v| v["id"].as_str().map(String::from))
                .unwrap_or_default();
            match engine::preset_apply(&state.exe_dir, &state.data_dir, &id) {
                Ok(view) => json(view, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        // The per-model settings shelf (`/api/model-settings` and its two write doors) and the theme
        // catalog write door (`POST /api/themes`) were retired in Batch 2. The window edits its run
        // settings behind `/api/run/settings/*` and its paint behind `/api/palette`; nothing in the
        // shipped interface or the engine named these four, and their handlers went with them.
        ("GET", "/api/app-settings") => json(engine::app_settings(&state.data_dir), StatusCode::OK),
        ("POST", "/api/app-settings") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            match engine::app_settings_save(&state.data_dir, &parsed) {
                Ok(settings) => json(settings, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        // The pinned system frame (Task 2.3) is editable on Settings; the text is written whole.
        ("GET", "/api/directive") => json(
            serde_json::json!({ "file": SYSTEM_DIRECTIVE_FILE, "text": system_directive(&state) }),
            StatusCode::OK,
        ),
        ("POST", "/api/directive") => {
            let text = serde_json::from_slice::<Value>(&body)
                .ok()
                .and_then(|v| v["text"].as_str().map(String::from))
                .unwrap_or_default();
            let path = state.data_dir.join(SYSTEM_DIRECTIVE_FILE);
            let chars = text.chars().count();
            match compat::atomic_write_file(&path, &text) {
                Ok(_) => {
                    // The directive is frame 0's pinned section and a file the agent can slice; the
                    // watch is refreshed so the next read does not report this write as an outside edit.
                    tools::note_write(&state, &path);
                    json(serde_json::json!({ "ok": true, "chars": chars }), StatusCode::OK)
                }
                Err(err) => json(
                    serde_json::json!({ "ok": false, "note": format!("{} could not be written: {err}", path.display()) }),
                    StatusCode::BAD_REQUEST,
                ),
            }
        }
        ("POST", "/api/engine/start") => {
            let mut plan_launch_decision = None;
            let plan_start = if tools::plan_mode_active(&state) {
                // Read the selected config without run_config's corrupt-file backup writer. A malformed
                // or unreadable config is refused rather than migrated during a Plan Mode start.
                let config_path = std::env::var_os("UNSTRATA_V2_ENGINE_CONFIG")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| state.data_dir.join(engine::RUN_CONFIG_FILE));
                let persisted = match std::fs::read_to_string(&config_path) {
                    Ok(text) => match parse_engine_config_text(&text) {
                        Some(value) => value,
                        None => return tools::plan_mode_refused("/api/engine/start"),
                    },
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        engine::default_launch_config()
                    }
                    Err(_) => return tools::plan_mode_refused("/api/engine/start"),
                };
                let persisted_model = engine::resolved_model_path(&persisted, &state.exe_dir);
                let persisted_confined = persisted_model
                    .as_deref()
                    .and_then(|model| resolve_engine_weights(&state, model));
                if persisted_model.is_some() && persisted_confined.is_none() {
                    return tools::plan_mode_refused("/api/engine/start");
                }
                // The launch's ghost purge is the other possible engine_config rewrite. Refuse a
                // missing persisted weight or draft rather than letting that purge change the file.
                if persisted_model.as_deref().is_some_and(|model| !Path::new(model).is_file()) {
                    return tools::plan_mode_refused("/api/engine/start");
                }
                if let Some(args) = persisted["args"].as_array() {
                    if let Some(index) = args.iter().position(|arg| arg.as_str() == Some("--mtp")) {
                        let missing = args
                            .get(index + 1)
                            .and_then(Value::as_str)
                            .map(|model| {
                                !Path::new(&engine::resolve_launch_path(model, &state.exe_dir)).exists()
                            })
                            .unwrap_or(false);
                        if missing {
                            return tools::plan_mode_refused("/api/engine/start");
                        }
                    }
                }
                let requested = serde_json::from_slice::<Value>(&body)
                    .ok()
                    .and_then(|value| value.get("model").and_then(Value::as_str).map(String::from));
                let requested_confined = requested
                    .as_deref()
                    .and_then(|model| resolve_engine_weights(&state, model));
                if plan_mode_start_eligible(
                    &body,
                    &persisted,
                    persisted_confined.as_deref(),
                    requested_confined.as_deref(),
                )
                .is_err()
                {
                    return tools::plan_mode_refused("/api/engine/start");
                }
                plan_launch_decision = Some(plan_mode_start_launch_decision(
                    persisted_confined.as_deref(),
                    persisted_confined.as_deref(),
                    requested_confined.as_deref(),
                ));
                true
            } else {
                false
            };
            // External backend: the server belongs to somebody else, so neither the memory gate nor
            // the subprocess applies. The host only points its proxy at the saved endpoint and
            // answers Running.
            if engine::backend_of(&state.exe_dir, &state.data_dir).0 == "external" {
                let Some(base) = engine::backend_of(&state.exe_dir, &state.data_dir).1 else {
                    return json(
                        serde_json::json!({
                            "status": "Stopped",
                            "running": false,
                            "engineBackend": "external",
                            "note": "The backend is External Provider but no endpoint URL is saved. Set one in Settings -> Engine."
                        }),
                        StatusCode::BAD_REQUEST,
                    );
                };
                set_external_base(Some(&base));
                state.mark_external_up();
                {
                    let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                    status.phase = "Running";
                    status.pid = 0;
                    status.config = String::new();
                    status.launcher = String::new();
                    status.engine = String::from(base.as_str());
                    status.note = format!("External provider {base}: no subprocess was raised and no memory gate was applied.");
                    status.started_at_ms = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0);
                    let mut payload = status.payload_with(engine::lifecycle_flags(&state.exe_dir, &state.data_dir));
                    payload["engineBackend"] = serde_json::json!("external");
                    payload["externalEndpoint"] = serde_json::json!(base);
                    payload["provider"] = serde_json::json!("external");
                    payload["is_local"] = serde_json::json!(false);
                    payload["engine_mode"] = serde_json::json!("external");
                    crate::log(&state.data_dir, &format!("engine start: external provider {base}\n"));
                    return json(payload, StatusCode::OK);
                }
            }
            // The explicit raise. A message that arrived on a Stopped engine goes through the same
            // `initiate_raise` path, so a start is recorded once whichever door it came through.
            // The Models screen may name the pack to load; a path that is not on disk is refused
            // by name rather than handed to the engine as a mystery failure.
            let chosen: Option<String> = if plan_start {
                // The eligibility check already resolved the requested model. Use the persisted
                // config in memory so no model-settings launch_apply or config rewrite occurs.
                None
            } else {
                serde_json::from_slice::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|v| v.get("model").and_then(|m| m.as_str()).map(String::from))
            };
            // The button may name the pack by its catalog id (`qwen3.8-flash-next-gyro-s-tq1_0`),
            // by the path the screen prints (`Release\models\...`) or by an absolute path. Every
            // form resolves against this release's own scan; a name with no file is refused by name
            // rather than handed to the engine as a mystery failure.
            let weights = match chosen.as_deref() {
                Some(want) => match resolve_engine_weights(&state, want) {
                    Some(found) => Some(found),
                    None => {
                        return json(
                            serde_json::json!({
                                "status": "Stopped",
                                "running": false,
                                "code": engine::CODE_MODEL_MISSING,
                                "note": format!("No weights for \"{want}\". The catalog lists files that exist in Release\\models\\ and Release\\data\\models\\; this one does not.")
                            }),
                            StatusCode::BAD_REQUEST,
                        );
                    }
                },
                None => None,
            };
            let (weights, skip_launch_apply) = match plan_launch_decision {
                Some(decision) => decision,
                None => (weights, false),
            };
            // Settings remembered for this model go into the launch config before the raise, so
            // pressing Load on a pack carries its own context / KV / sampling overrides.
            if !skip_launch_apply {
                if let Some(found) = weights.as_deref().and_then(|w| engine::model_settings_for(&state.data_dir, w)) {
                    let mut set = found["set"].clone();
                    if let Some(custom) = found["customArgs"].as_array().filter(|c| !c.is_empty()) {
                        set["customArgs"] = Value::Array(custom.clone());
                    }
                    if set.as_object().map(|o| !o.is_empty()).unwrap_or(false) {
                        if let Err(reason) = engine::launch_apply(&state.exe_dir, &state.data_dir, &set) {
                            return json(
                                serde_json::json!({
                                    "status": "Stopped",
                                    "running": false,
                                    "note": format!("The settings saved for this model could not be applied: {reason}")
                                }),
                                StatusCode::BAD_REQUEST,
                            );
                        }
                    }
                }
            }
            {
                let guard = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                // A raise may follow a Stopped slot OR a Missing one: a clean PC whose auto-start was
                // refused reads Missing, and pressing Start must re-try the raise and answer with a
                // fresh engine_missing code, not bounce off the stored card with a bare conflict.
                if !engine::start_may_follow(&guard.phase) {
                    return json(guard.payload(), StatusCode::CONFLICT);
                }
            }
            let previous = state.engine_running.lock().unwrap_or_else(|p| p.into_inner()).take();
            state.mark_engine_down();
            match engine::restart_with_model(state.exe_dir.clone(), state.data_dir.clone(), previous, weights.clone()).await {
                Ok((running, _, _)) => json(adopt_running(&state, running), StatusCode::OK),
                Err(reason) => {
                    let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                    // A refusal is a reason, not a dead end: the button works again the moment the
                    // user frees the memory. A missing binary is the one refusal that names its own
                    // state - a clean PC reads Missing, matching the auto-raise, load and supervisor
                    // doors - while every other refusal leaves the engine Stopped.
                    let code = engine::raise_error_code(&state.exe_dir, &state.data_dir, weights.as_deref().map(|w| Path::new(w)));
                    status.phase = if code == engine::CODE_ENGINE_MISSING { "Missing" } else { "Stopped" };
                    status.note = String::from(reason.as_str());
                    let mut payload = status.payload_with(engine::lifecycle_flags(&state.exe_dir, &state.data_dir));
                    // Stage 5A: the structured code the window acts on. `engine_missing` is the one
                    // that paints the Install Engine button; the rest stay as the reason sentence.
                    payload["code"] = serde_json::json!(code);
                    json(payload, StatusCode::SERVICE_UNAVAILABLE)
                }
            }
        }
        ("POST", "/api/engine/ladder/rollback") => {
            if engine::backend_of(&state.exe_dir, &state.data_dir).0 == "external" {
                return json(
                    serde_json::json!({
                        "ok": false,
                        "note": "The external provider manages its own context window."
                    }),
                    StatusCode::CONFLICT,
                );
            }
            let Some(_rb_guard) = prompt::try_lock_ladder_rollback() else {
                return json(serde_json::json!({
                    "ok": false, "restarted": false,
                    "note": "Rollback in progress."
                }), StatusCode::CONFLICT);
            };
            let stop_epoch = engine::cancel_pending_launches();
            let _ladder_guard = prompt::lock_auto_ladder().await;
            if engine::current_launch_stop_epoch() != stop_epoch {
                return json(serde_json::json!({
                    "ok": false, "restarted": false,
                    "launchCancelled": true,
                    "note": "Engine stop cancelled."
                }), StatusCode::CONFLICT);
            }
            engine::clear_ephemeral_ladder_ctx();
            engine::set_auto_ladder_phase("idle", 0, 0);
            let active_model = compat::active_model_path(&state);
            let mut running = state.engine_running.lock().unwrap_or_else(|p| p.into_inner()).take();
            state.mark_engine_down();
            state.cut_streams();
            compat::clear_reported_ctx();
            let _ = engine_abort(&state.data_dir).await;
            let Some(model) = active_model else {
                if let Some(running) = running.as_mut() {
                    let _ = engine::stop(running);
                }
                *state.engine_status.lock().unwrap_or_else(|p| p.into_inner()) = engine::Status::stopped();
                return json(
                    serde_json::json!({
                        "ok": true,
                        "restarted": false,
                        "autoLadder": engine::auto_ladder_status(&state.exe_dir, &state.data_dir, None),
                    }),
                    StatusCode::OK,
                );
            };
            if engine::current_launch_stop_epoch() != stop_epoch {
                if let Some(r) = running.as_mut() { let _ = engine::stop(r); }
                return json(serde_json::json!({
                    "ok": false, "restarted": false,
                    "launchCancelled": true,
                    "note": "Engine stop cancelled."
                }), StatusCode::CONFLICT);
            }
            struct RollbackPhaseGuard;
            impl Drop for RollbackPhaseGuard {
                fn drop(&mut self) { engine::set_auto_ladder_phase("idle", 0, 0); }
            }
            let _phase_guard = RollbackPhaseGuard;
            engine::set_auto_ladder_phase("restarting", 0, 0);
            match engine::restart_with_model_at_epoch(
                state.exe_dir.clone(),
                state.data_dir.clone(),
                running,
                Some(model),
                stop_epoch,
            )
            .await
            {
                Ok((fresh, old_pid, elapsed_ms)) => {
                    let mut payload = adopt_running(&state, fresh);
                    if payload["launchCancelled"].as_bool() == Some(true) {
                        if payload.get("ok").is_none() { payload["ok"] = serde_json::json!(false); }
                        if payload.get("restarted").is_none() { payload["restarted"] = serde_json::json!(false); }
                        return json(payload, StatusCode::OK);
                    }
                    json(
                        serde_json::json!({
                            "ok": true,
                            "restarted": true,
                            "previousPid": old_pid,
                            "pid": payload["pid"],
                            "elapsedMs": elapsed_ms,
                            "autoLadder": engine::auto_ladder_status(
                                &state.exe_dir,
                                &state.data_dir,
                                compat::active_model_path(&state).as_deref(),
                            ),
                        }),
                        StatusCode::OK,
                    )
                }
                Err(why) => json(
                    serde_json::json!({ "ok": false, "note": why }),
                    StatusCode::INTERNAL_SERVER_ERROR,
                ),
            }
        }
        ("POST", "/api/engine/stop") => {
            // Cancel a launch which has not reached the shared slot yet; the atomic check never
            // waits for a slow blocking launch mutex.
            engine::cancel_pending_launches();
            engine::clear_ephemeral_ladder_ctx();
            engine::set_auto_ladder_phase("idle", 0, 0);
            // Disconnecting an external provider is a backend change, not a process kill. Persist the
            // embedded choice first; merely clearing EXTERNAL_BASE left the saved backend external and
            // sent the next provider-bound request to the local port instead.
            let was_external = engine::backend_of(&state.exe_dir, &state.data_dir).0 == "external";
            if was_external && !tools::plan_mode_active(&state) {
                if let Err(reason) = engine::backend_set(&state.data_dir, &serde_json::json!({ "backend": "embedded" })) {
                    return json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::INTERNAL_SERVER_ERROR);
                }
            }
            if was_external {
                engine::set_external_key(None);
                engine::set_model_override(None);
            }
            // The engine is taken out of the slot and the guard is dropped BEFORE the kill, so no
            // request ever blocks on a mutex held across the kernel calls that end the process tree.
            let mut running = state.engine_running.lock().unwrap_or_else(|p| p.into_inner()).take();
            state.mark_engine_down();
            set_external_base(None);
            // The engine is gone, so any stream that is live now must end; streams opened later are
            // left alone and raise the engine themselves.
            state.cut_streams();
            let report = match running.as_mut() {
                Some(running) => engine::stop(running),
                None => serde_json::json!({ "status": "Stopped", "running": false, "note": "Nothing was running." }),
            };
            *state.engine_status.lock().unwrap_or_else(|p| p.into_inner()) = engine::Status::stopped();
            json(report, StatusCode::OK)
        }
        // A reset ends this app's own engine tree and raises a fresh one on the same port. The
        // window keeps its own handles, so the Win32 window stays open; streams that are live right
        // now are cut, the owner pipe is dropped inside `engine::stop` so no stale reader survives,
        // and the fresh start re-reads `engine_config.json` from disk. The reply is the new pid  - 
        // the weights load afterwards and `/api/engine` reports the phase.
        ("POST", "/api/engine/reset") => {
            if engine::backend_of(&state.exe_dir, &state.data_dir).0 == "external" {
                let running = engine_answers_for_state(&state).await;
                return json(
                    serde_json::json!({
                        "status": if running { "Running" } else { "Stopped" },
                        "running": running,
                        "previousPid": 0,
                        "port": 0,
                        "externalEndpoint": engine_base(),
                        "is_local": false,
                        "provider": "external",
                        "engine_mode": "external",
                        "note": "The external provider is managed by its own service. No local engine was started, stopped, or reset."
                    }),
                    StatusCode::OK,
                );
            }
            engine::clear_ephemeral_ladder_ctx();
            engine::set_auto_ladder_phase("idle", 0, 0);
            // The engine leaves the slot before anything is killed, so no request ever waits on a
            // mutex held across the kernel calls that end the process tree.
            let mut running = state.engine_running.lock().unwrap_or_else(|p| p.into_inner()).take();
            state.mark_engine_down();
            state.cut_streams();
            // An in-flight generation is interrupted before the tree is ended, so the engine stops
            // producing tokens instead of writing into a socket nobody reads.
            let cancelled = engine_abort(&state.data_dir).await;
            let previous_pid = running.as_ref().map(|r| r.pid).unwrap_or(0);
            *state.engine_status.lock().unwrap_or_else(|p| p.into_inner()) = engine::Status::stopped();
            // A reset also forgets the numbers the run config copied from another machine. The resident
            // budget, the VRAM reserve and the decode pool are recomputed from THIS machine - free RAM,
            // the free commit window, installed RAM, the measured card, the physical cores - before the
            // fresh start reads the config again, so a leftover constant cannot hand a launch a budget
            // the system then ends mid-load. The file is rewritten only when something changed.
            let migrated = engine::migrate_run_config(&state.exe_dir, &state.data_dir);
            let outcome = match running.take() {
                Some(running) => engine::restart(state.exe_dir.clone(), state.data_dir.clone(), Some(running)).await,
                // Nothing was running: a reset is a plain raise, and it says so with previousPid 0.
                None => engine::start_with_model_async(state.exe_dir.clone(), state.data_dir.clone(), None)
                    .await
                    .map(|fresh| (fresh, 0u32, 0u64)),
            };
            match outcome {
                Ok((fresh, old_pid, elapsed_ms)) => {
                    let payload = adopt_running(&state, fresh);
                    if payload["launchCancelled"].as_bool() == Some(true) {
                        return json(payload, StatusCode::OK);
                    }
                    json(
                        serde_json::json!({
                            "status": "restarted",
                            "pid": payload["pid"],
                            "previousPid": old_pid,
                            "elapsedMs": elapsed_ms,
                            "resetBudgetMs": engine::RESET_BUDGET_MS,
                            "port": engine::engine_port(),
                            "phase": "Starting",
                            "running": true,
                            "config": payload["config"],
                            "launcher": payload["launcher"],
                            "engine": payload["engine"],
                            "cancelledRequests": cancelled,
                            // What the run config was rewritten to, when anything was stale. The screen
                            // shows the lines so a person can see which number this machine earned.
                            "migrated": &migrated,
                            "is_local": true,
                            "provider": "local",
                            // The shipped vocabulary: identity() answers "embedded", "mock" or
                            // "external", and this restart reports the local embedded engine.
                            "engine_mode": "embedded",
                            "note": format!(
                                "Engine tree {old_pid} ended; a fresh engine is starting on {} as pid {}. Weights load after this reply - /api/engine reports the phase.",
                                engine::engine_port(),
                                payload["pid"]
                            )
                        }),
                        StatusCode::OK,
                    )
                }
                Err(reason) => {
                    let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                    // The old engine is gone and the new one refused: that is Stopped with a reason,
                    // not a half-raised engine.
                    status.phase = "Stopped";
                    status.note = String::from(reason.as_str());
                    json(
                        serde_json::json!({
                            "status": "Stopped",
                            "restarted": false,
                            "running": false,
                            "pid": 0,
                            "previousPid": previous_pid,
                            "port": engine::engine_port(),
                            "note": String::from(status.note.as_str()),
                            "migrated": &migrated
                        }),
                        StatusCode::SERVICE_UNAVAILABLE,
                    )
                }
            }
        }
        ("POST", "/api/chat/raw") => {
            let body = tools::filter_tool_schemas_for_state(&state, body, tools::plan_mode_active(&state));
            chat_raw(&state, body).await
        }
        ("POST", "/api/chat/stream") => {
            let body = tools::filter_tool_schemas_for_state(&state, body, tools::plan_mode_active(&state));
            chat_stream(&state, body).await
        }
        // The interface's attachment-aware chat door forwards to this app's own engine and refuses
        // honestly when it is not up - never to a foreign host.
        // The attachment pass runs before the ask leaves: a file named in the prompt is read here so the
        // model sees its words rather than a path it cannot open, and a picture is described by the host's
        // own X-Ray when no vision file is bound. The reading blocks, so it runs on a thread of its own and
        // hands the wire copy back to this route; the session file keeps only what the user typed.
        ("POST", "/api/chat") => {
            let body = tools::filter_tool_schemas_for_state(&state, body, tools::plan_mode_active(&state));
            let wired = attach::prepared_body(&state, body.to_vec()).await;
            chat_stream(&state, wired.into()).await
        }
        // The managed roles run over this app's own loaded worker, each on its own budget and its own
        // isolated context. The budgets are readable; an ask that cannot be filled is refused.
        ("GET", "/api/roles") => json(roles::profiles(), StatusCode::OK),
        ("POST", "/api/roles/ask") => roles::ask(&state, body).await,
        // Generated code is run, not trusted: the snippet lands in the sandbox folder this app made, runs
        // under a wall clock, and a failure goes back to the coder for a bounded fix. A run that still
        // fails is refused with the failure named.
        ("POST", "/api/roles/run") => {
            if tools::plan_mode_active(&state) {
                return tools::plan_mode_refused("/api/roles/run");
            }
            let (answer, status) = sandbox::door(&state, body).await;
            json(answer, status)
        }
        // Windows hooks, read from the OS rather than inferred. Each one refuses with the reason when
        // the OS has nothing to say; none of them is a place to run a chosen program.
        ("GET", "/api/native/clipboard") => {
            let (answer, status) = hooks::clipboard_read();
            json(answer, status)
        }
        ("POST", "/api/native/clipboard") => {
            let (answer, status) = hooks::clipboard_write(body);
            json(answer, status)
        }
        ("GET", "/api/native/window") => {
            let (answer, status) = hooks::window();
            json(answer, status)
        }
        ("POST", "/api/native/diff") => {
            let (answer, status) = hooks::diff(&state, body).await;
            json(answer, status)
        }
        ("POST", "/api/chat/stop") => {
            // Wake and close this host's live response streams before any network wait. Only an owned
            // embedded llama-server has /api/abort; an external OpenAI provider is cancelled by dropping
            // its upstream response stream, never by calling a route its API does not declare.
            //
            // A non-empty sessionId scopes the cut to that chat alone: unrelated concurrent chats and
            // stateless streams keep running. An empty or absent sessionId is the global Stop (the
            // composer's, the stall watchdog's, engine teardown's) and cuts every live stream.
            let session = serde_json::from_slice::<serde_json::Value>(&body)
                .ok()
                .and_then(|v| {
                    v.get("sessionId")
                        .or_else(|| v.get("session_id"))
                        .and_then(|s| s.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                });
            match session.as_deref() {
                Some(sid) => state.cut_session(sid),
                None => state.cut_streams(),
            }
            let owned_local = !external_mode()
                && state.engine_owned.load(std::sync::atomic::Ordering::Relaxed);
            let cancelled = if owned_local { engine_abort(&state.data_dir).await } else { 0 };
            crate::log(&state.data_dir, &format!("chat stop: t={} session={:?} epoch={} state={:p}\n", now_ms(), session, state.stream_epoch_now(), Arc::as_ptr(&state)));
            json(serde_json::json!({ "stopped": true, "streaming": false, "engineCancelled": cancelled, "epoch": state.stream_epoch_now() }), StatusCode::OK)
        }
        // Nano-vision: read the screen as structure, and do one hardware thing on it. Both run in this
        // process through Win32 (`desktop_vision.rs`) - no Python, no bridge, no port to wait for.
        // A click and a keystream go to whatever window the OS routes them to, so this pair is the
        // local UI's own (127.0.0.1:47931), not something a remote host is given.
        ("POST", "/api/desktop/inspect") => {
            let filter = serde_json::from_slice::<Value>(&body)
                .ok()
                .and_then(|v| v["window"].as_str().map(String::from));
            json(crate::desktop_vision::inspect_window(filter.as_deref()), StatusCode::OK)
        }
        ("POST", "/api/desktop/action") => {
            let req = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let action = req["action"].as_str().unwrap_or("").to_string();
            // The SendInput surface is behind the App settings switch: a fresh install ships it off, so
            // synthetic mouse and keyboard input cannot reach the screen until the person turns it on.
            // The refusal is recorded like any other refused act, so the trail shows the ask and the
            // reason without ever sending an event.
            if !crate::desktop::guard::control_enabled(&state) {
                let reason = "desktop control is off: turn it on in App settings (desktopControlEnabled) before anything can be driven";
                state.audit.record("vision.refused", &serde_json::json!({ "action": action, "reason": reason }), now_ms());
                json(serde_json::json!({ "ok": false, "action": action, "note": reason }), StatusCode::FORBIDDEN)
            } else {
                let done = match action.as_str() {
                    "click" => {
                        // A coordinate arrives as JSON, so the client can send any integer at all. It is
                        // clamped to what an i32 can hold before the cast: a far-off number must not wrap
                        // around into the middle of the desktop and click something the page never meant.
                        let x = pinned_coord(req["x"].as_i64().unwrap_or(0));
                        let y = pinned_coord(req["y"].as_i64().unwrap_or(0));
                        crate::desktop_vision::perform_click(x, y).map(|_| serde_json::json!({ "ok": true, "action": "click", "x": x, "y": y }))
                    }
                    "type" => {
                        let text = req["text"].as_str().unwrap_or("").to_string();
                        crate::desktop_vision::perform_type(text.as_str()).map(|_| serde_json::json!({ "ok": true, "action": "type", "chars": text.chars().count() }))
                    }
                    other => Err(format!("unknown action {other:?}: this route answers click and type only")),
                };
                match done {
                    Ok(v) => json(v, StatusCode::OK),
                    Err(e) => {
                        // A refused hardware action is a fact worth keeping: what was asked, and why the
                        // host said no. The typed text never enters the trail - it is the payload a
                        // keystream carries, and a keystream is exactly where credentials go.
                        let reply = serde_json::json!({ "ok": false, "action": action.clone(), "note": e.clone() });
                        state.audit.record("vision.refused", &serde_json::json!({ "action": action, "reason": e }), now_ms());
                        json(reply, StatusCode::BAD_REQUEST)
                    }
                }
            }
        }
        // Phase 6B: the accessibility layer of the same desktop. `observe` reads the MSAA window-message
        // tree through raw FFI (no COM marshalling in this process), `act` presses through that same tree
        // so a handle can never name something the snapshot never showed, and `status` hands out the switch,
        // the allowlist and this turn's confirmation token. Window handles are resolved inside spawn_blocking
        // with a five-second budget, so a modal dialog cannot stall the async runtime.
        ("POST", "/api/desktop/observe") => {
            let (value, status) = crate::desktop::desktop_observe(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/desktop/act") => {
            let (value, status) = crate::desktop::desktop_act(&state, &body).await;
            json(value, status)
        }
        ("GET", "/api/desktop/status") => {
            let (session_id, turn_id) = query_turn_context(&query).unwrap_or_default();
            json(crate::desktop::desktop_status(&state, &session_id, &turn_id), StatusCode::OK)
        },
        // The vision layer. `inspect` is pixels only - GDI in this process, no model, no key. The
        // proxy routes read `data/vision_proxy.json`, which is off unless the user wrote it.
        ("POST", "/api/vision/inspect") => {
            let request = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            json(crate::vision::inspect(&state, &request), StatusCode::OK)
        }
        ("GET", "/api/vision/config") => json(crate::vision::masked(&crate::vision::load(&state.data_dir)), StatusCode::OK),
        ("POST", "/api/vision/config") => {
            let mut proposed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            // AUDIT3-004: this door's own GET hands out a mask, not the key. A client that posts back
            // what it was shown - the mask itself or the `__MASKED__` placeholder - is saying "keep
            // this slot's credential", so the real bytes come off disk before validation instead of
            // being written into the file as a mask that no provider will accept.
            crate::vision::keep_masked_keys(&mut proposed, &crate::vision::load(&state.data_dir));
            match crate::vision::validate(&proposed) {
                Ok(config) => match crate::vision::save(&state.data_dir, &config) {
                    Ok(()) => json(crate::vision::masked(&config), StatusCode::OK),
                    Err(reason) => json(serde_json::json!({ "ok": false, "error": reason }), StatusCode::INTERNAL_SERVER_ERROR),
                },
                Err(reason) => {
                    state.audit.record("vision.refused", &serde_json::json!({ "action": "config", "reason": reason.clone() }), now_ms());
                    json(serde_json::json!({ "ok": false, "error": reason }), StatusCode::BAD_REQUEST)
                }
            }
        }
        ("POST", "/api/vision/ask") => {
            let request = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let prompt = request["prompt"].as_str().unwrap_or("Describe what is on screen.").to_string();
            // No turn named means no bucket to share: the vision budget belongs to a turn, and one shared
            // bucket for the life of the process would end every session's vision after three looks.
            let turn = request["turn"].as_str().unwrap_or("").to_string();
            let (w, h, scale_x, scale_y) = crate::desktop_vision::desktop_geometry();
            let shot = match crate::vision::requested_rect(&request, w, h, scale_x, scale_y) {
                // A crop for a model is padded: the element alone has no border, no neighbour and no
                // background to read against.
                Some(rect) => crate::pixel::capture_screen(crate::vision::padded_rect(rect, w, h)),
                None => crate::pixel::capture_window(state.caption_hwnd.load(std::sync::atomic::Ordering::Relaxed), None),
            };
            let shot = match shot {
                Ok(shot) => shot,
                Err(reason) => return json(serde_json::json!({ "ok": false, "error": reason }), StatusCode::BAD_REQUEST),
            };
            let map = crate::vision::ui_map(&state).await;
            let full = format!("{prompt}\n\nlayout dump:\n{}", map["dump"].as_str().unwrap_or(""));
            let png = crate::pixel::png_rgba(shot.width, shot.height, &shot.rgba);
            json(crate::vision::ask(&state, &full, &png, &turn).await, StatusCode::OK)
        }
        ("POST", "/api/vision/ui-map") => json(crate::vision::ui_map(&state).await, StatusCode::OK),
        ("POST", "/api/vision/ui-zoom") => {
            let request = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            json(crate::vision::ui_zoom(&state, &request).await, StatusCode::OK)
        }
        // The collector's reply. It carries the request id the injected script was given, and lands in
        // the one-shot channel the layout route is waiting on. An id that already timed out is gone,
        // and saying so is the honest answer rather than a 200 for a reply nobody reads.
        ("POST", "/api/vision/ui-map-callback") => {
            let reply = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let req_id = reply["req_id"].as_str().unwrap_or("").to_string();
            let delivered = crate::vision::deliver(&req_id, reply);
            json(serde_json::json!({ "ok": delivered, "reqId": req_id }), if delivered { StatusCode::OK } else { StatusCode::GONE })
        }
        // Task 4.1, PASS 43: extract text from a document the user attached. This process reads the
        // file itself - a plain read for text, a ZIP walk for DOCX and XLSX - in under a millisecond.
        // No Python is raised, so there is no interpreter to wait for and no 10 s budget to hit.
        ("POST", "/api/extract") => {
            // Stage 3A.4a: the same file version is parsed once per session, not once per turn, and the
            // parse that does run gets its own blocking thread so a big archive cannot stall the async
            // message pump that carries every other request in this window.
            let (value, status) = extract_cache::extract_cached(&state, &body).await;
            json(value, status)
        }
        // The retired read_document door answers explicitly instead of falling through to a broken 404.
        // Its replacement is doc_extract on the live /api/extract route.
        ("POST", "/api/docs/convert") => json(
            serde_json::json!({
                "ok": false,
                "status": "deprecated",
                "code": "read_document_retired",
                "error": "read_document was retired; use doc_extract with POST /api/extract",
                "use": "doc_extract",
            }),
            StatusCode::GONE
        ),
        // Phase 3: an attachment dragged onto the composer or pasted out of the clipboard arrives as
        // bytes with no path this process may read. This route writes them once into the staged temp
        // folder and answers with the real path, so the card on screen names a file that exists; the
        // body ceiling belongs to this door alone (25 MB), while every other route keeps its own.
        ("POST", "/api/attachments/stage") => {
            let (value, status) = staging::stage_request(&req.headers(), &body[..]);
            json(value, status)
        }
        // Task C2.1: dictation. Availability is asked before the mic is bound, so the composer only
        // takes the click over when whisper is really on this disk.
        // Web search is native: this process calls api.exa.ai directly through the shared reqwest
        // pool. There is no sidecar on :47936, so a missing key answers 400 with the reason instead
        // of a 502 from a dead proxy, and one attempt is made with a 10 s budget.
        ("POST", "/api/web/search") => {
            let (value, status) = native_web_search(&state, &body).await;
            json(value, status)
        }
        // The page reader is native too: one GET in this process, http or https only, private
        // addresses refused before the socket is opened, 2 MiB of body, clean text up to 256 KiB.
        ("POST", "/api/web/read_page") => {
            let (value, status) = web_read_page(&state.data_dir, &body).await;
            if status == StatusCode::OK && value["ok"].as_bool().unwrap_or(false) {
                // Phase 6B lockdown: this turn ingested the text of a page from the web, which is not
                // the human's own words. See the note on the docs/convert stamp above for the rule.
                if let Some((session_id, turn_id)) = request_turn_context(&body) {
                    crate::desktop::guard::note_untrusted_ingestion(&state, &session_id, &turn_id, now_ms());
                }
            }
            json(value, status)
        }
        // The documentation spider is native too: one bounded walk behind the reader's SSRF, redirect
        // and body caps. Link-density pruning and BM25 section ranking run on every page it keeps, and
        // depth 1..=2 / pages 1..=6 are clamped here rather than trusted from the caller.
        // Stage 2: the web settings door and the link door. Both sit behind the origin firewall:
        // the settings file is this host's own record, and the link door hands one validated URL
        // to the shell, never to this window and never to a foreign scheme.
        ("GET", "/api/web/settings") => json(crate::api::web::web_settings_view(&state), StatusCode::OK),
        ("POST", "/api/web/settings") => {
            let parsed: Value = if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&body).unwrap_or(Value::Null)
            };
            let (value, status) = crate::api::web::web_config_write(&state, &parsed);
            json(value, status)
        }
        ("POST", "/api/web/open_link") => {
            let (value, status) = crate::api::web::open_link(&body).await;
            json(value, status)
        }
        // Stage 2: the usage ledger read back - period and model filters, one row per model plus
        // totals. An empty ledger answers zero rows, never an error.
        ("GET", "/api/usage") => json(crate::api::web::usage_report(&state, &query), StatusCode::OK),
        ("POST", "/api/web/crawl") => {
            // The domain rules travel with the walk: the seed and every link it finds are judged
            // against the stored lists before a socket opens.
            let gate = crate::api::web::DomainGate::from_config(&crate::api::web::web_config(&state));
            let (value, status) = crate::web::crawler::web_crawl_docs(&body, &gate).await;
            if status == StatusCode::OK && value["ok"].as_bool().unwrap_or(false) {
                // Phase 6B lockdown: the walk read whole pages of external text, so the turn is stamped
                // exactly as a single page read or a converted document is.
                if let Some((session_id, turn_id)) = request_turn_context(&body) {
                    crate::desktop::guard::note_untrusted_ingestion(&state, &session_id, &turn_id, now_ms());
                }
            }
            json(value, status)
        }
        // The sequential deep-research engine (Phase 3.4C): one job per thread, sources read by this
        // process's own Rust functions, every claim verified against the retained text, and the job
        // persisted after every node so a cancel can resume from the last finished node.
        ("POST", "/api/research/start") => {
            let (value, status) = crate::research::start(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/research/status") => {
            let (value, status) = crate::research::status(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/research/cancel") => {
            let (value, status) = crate::research::cancel(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/research/resume") => {
            let (value, status) = crate::research::resume(&state, &body).await;
            json(value, status)
        }
        // Shell execution is native: this process runs the command itself, in the tool job, with a
        // 30 s budget. Nothing is forwarded and no sidecar is involved, so there is no runner that
        // can be down and no port to wait for.
        ("POST", "/api/tools/execute") => {
            // Performance Package 1: an identical command that already failed in this session with
            // nothing written since is refused before it runs - the same action against the same
            // disk answers the same failure, and the register is what survives compaction to know.
            match register::repeat_refusal("command", &body) {
                Some(blocked) => json(blocked, StatusCode::CONFLICT),
                None => {
                    let (value, status) = tools_execute(&state, &body).await;
                    register::record_outcome("command", &body, status.as_u16(), &value);
                    json(value, status)
                }
            }
        }
        // The background job doors: poll reads the live capture tail of a running command (or the
        // stored tail once it settled), and kill ends the tree. Both are guarded by the firewall and
        // both answer with the same shape as execute.
        ("POST", "/api/tools/job_poll") => {
            let (value, status) = tools_job_poll(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/tools/job_kill") => {
            let (value, status) = tools_job_kill(&state, &body).await;
            json(value, status)
        }
        /* Wave 4: the CoW turn checkpoints. The list is a disk read and sits behind the origin
           firewall like the other transcript-family reads; the restore and the diff are writes
           the mutation gate already covers. */
        ("GET", "/api/checkpoints") => {
            json(tools::checkpoint_list(&state), StatusCode::OK)
        }
        ("POST", "/api/checkpoints/restore") => {
            let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let id = parsed.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let what = parsed.get("what").and_then(|v| v.as_str()).unwrap_or("files");
            let (value, status) = tools::restore_checkpoint(&state, id, what);
            json(value, status)
        }
        ("POST", "/api/checkpoints/diff") => {
            let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let id = parsed.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let path = parsed.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let (value, status) = tools::checkpoint_diff(&state, id, path);
            json(value, status)
        }
        /* Wave 9: the truncation prune. A turn edit or a regenerate drops the turns after the
           edited one; their checkpoints are orphans and go with them, while the blobs earlier
           turns still reference live in directories the cutoff keeps. */
        ("POST", "/api/checkpoints/prune") => {
            let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let before = parsed.get("beforeMs").and_then(|v| v.as_u64()).unwrap_or(0);
            let (value, status) = tools::checkpoint_prune(&state, before);
            json(value, status)
        }
        /* Wave 9: the @mention context doors. Both read the workspace folder and sit behind the
           origin firewall and the boot token like every other disk-read door. */
        ("POST", "/api/mentions/search") => {
            let (value, status) = tools::mention_search(&state, &body);
            json(value, status)
        }
        ("POST", "/api/mentions/read") => {
            let (value, status) = tools::mention_read(&state, &body);
            json(value, status)
        }
        // Reading a slice and searching are native too: this process opens the file itself and
        // walks its own folders, so neither route waits on a sidecar or a shell.
        ("POST", "/api/tools/read_slice") => {
            let (value, status) = read_slice(&state, &body);
            json(value, status)
        }
        // The write half of the same addressing: the slice prints `42:a3f1 | text`, this door takes
        // those anchors back and replaces the span they name - transactionally, and with the diff of
        // what it changed in the answer, which is what the transcript card paints.
        ("POST", "/api/tools/multi_edit") => {
            match register::repeat_refusal("edit", &body) {
                Some(blocked) => json(blocked, StatusCode::CONFLICT),
                None => {
                    let (value, status) = tools::multi_edit(&state, &body);
                    register::record_outcome("edit", &body, status.as_u16(), &value);
                    json(value, status)
                }
            }
        }
        // The whole-file door: the loop's most common intent ("write this file") had no path to the
        // disk, because the span door only rewrites a file that already exists.
        ("POST", "/api/tools/write_file") => {
            match register::repeat_refusal("write", &body) {
                Some(blocked) => json(blocked, StatusCode::CONFLICT),
                None => {
                    let (value, status) = tools::write_file(&state, &body);
                    register::record_outcome("write", &body, status.as_u16(), &value);
                    json(value, status)
                }
            }
        }
        // Package 2: undo the previous prompt's writes from the CoW buffer. Not a repeat-guarded
        // mutation - it restores bytes rather than applying a hypothesis, and running it twice is
        // exactly what the second call should answer ("nothing left to undo").
        ("POST", "/api/tools/undo_edit") => {
            let (value, status) = tools::undo_edit(&state, &body);
            json(value, status)
        }
        // Package 2: the layered static gates over one file (BOM, CJK, delimiters, !important,
        // JSON/HTML well-formedness, and node --check or the pure-Rust fallback for JS). A pass is
        // what lets the finish gate accept a CSS-only or JS-only change without a full cargo test.
        ("POST", "/api/tools/static_check") => {
            let (value, status) = tools::static_check_tool(&state, &body);
            json(value, status)
        }
        ("POST", "/api/tools/fast_search") => {
            let (value, status) = fast_search(&state, &body);
            json(value, status)
        }
        // The map of a file without its text: the agent asks where the blocks are, then slices only
        // the one it needs. Native, like the slice and the search - no sidecar, no shell.
        ("POST", "/api/tools/file_outline") => {
            let (value, status) = tools::outline_tool(&state, &body);
            json(value, status)
        }
        // The working-tree audit (Phase 3.4A-2): UTF-8 without BOM, consistent line endings, zero CJK
        // and no !important in CSS, over the files git reports as changed (or an explicit list).
        ("POST", "/api/tools/diff_audit") => {
            let (value, status) = tools::diff_audit(&state, &body);
            json(value, status)
        }
        // A narrow local probe: loopback only, GET/HEAD by default, POST on a short allowlist, and a
        // POST to this host's own port is refused while generation is active.
        ("POST", "/api/tools/local_probe") => {
            let (value, status) = tools::local_probe(&state, &body).await;
            json(value, status)
        }
        // A compact working-memory checkpoint that rides the ephemeral suffix, never frame 0.
        ("POST", "/api/tools/task_checkpoint") => {
            let (value, status) = tools::task_checkpoint(&state, &body);
            json(value, status)
        }
        // The one-click bootstrap for the external tools this release does not commit: the engine's
        // llama-server.exe through the channel updater (which takes the engine out of its slot first,
        // so its binary can be swapped), and whisper-cli/rg/uv as verified downloads into Release/bin.
        // The token gate above already protects this door.
        ("POST", "/api/tools/bootstrap") => {
            let parsed = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let tool = parsed["tool"].as_str().map(String::from).unwrap_or_default();
            let channel = parsed["channel"].as_str().map(String::from).unwrap_or_default();
            if tool == "llama-server" {
                // An empty channel falls back to the channel the router would pick for this machine.
                let channel = if channel.is_empty() {
                    engine::default_channel_with_presence(
                        crate::hardware::cuda_available(),
                        crate::hardware::gpu_vram_mib(),
                        crate::hardware::gpu_present(),
                    ).to_string()
                } else {
                    channel
                };
                let Some(pack_id) = engine::packs::pack_id_for_legacy_channel(&channel) else {
                    return json(serde_json::json!({ "ok": false, "note": format!("{channel} is not a selective managed pack") }), StatusCode::BAD_REQUEST);
                };
                let data_dir = state.data_dir.clone();
                let answer = tokio::task::spawn_blocking(move || {
                    engine::packs::install_pack(&data_dir, pack_id, "stable", None)
                })
                .await
                .unwrap_or_else(|_| Err("the install did not finish".to_string()));
                match answer {
                    Ok(view) => json(view, StatusCode::OK),
                    Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
                }
            } else {
                let exe_dir = state.exe_dir.clone();
                let answer = tokio::task::spawn_blocking(move || crate::bootstrap::install_bootstrap_tool(&exe_dir, &tool))
                    .await
                    .unwrap_or_else(|_| Err("the install did not finish".to_string()));
                match answer {
                    Ok(view) => json(view, StatusCode::OK),
                    Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
                }
            }
        }
        // The Knowledge Vault: notes as plain .md files under data/vault, so the same folder opens in
        // Obsidian or VS Code. Nothing here is watched - each door re-reads the disk against the hidden
        // snapshot beside the notes, which is what keeps a delta honest without a watcher.
        ("POST", "/api/vault/manifest") => {
            let (value, status) = vault::manifest_door(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/vault/read") => {
            let (value, status) = vault::read_door(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/vault/write") => {
            let (value, status) = vault::write_door(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/vault/rename") => {
            let (value, status) = vault::rename_door(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/vault/delete") => {
            let (value, status) = vault::delete_door(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/vault/verify") => {
            let (value, status) = vault::verify_door(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/vault/search") => {
            let (value, status) = vault::search_door(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/vault/toggle") => {
            let (value, status) = vault::toggle_door(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/vault/delta") => {
            let (value, status) = vault::delta_door(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/vault/touch") => {
            let (value, status) = vault::touch_door(&state, &body).await;
            json(value, status)
        }
        // UI Overhaul 3: the Structure & Links pane reads its outgoing and backlink references from
        // one walk of the vault, so the pane never reads every note one by one.
        ("POST", "/api/vault/links") => {
            let (value, status) = vault::links_door(&state, &body).await;
            json(value, status)
        }
        // The live Hugging Face window. These three doors are matched before the `/api/models/{id}/...`
        // shapes below, so a repository called "remote" is never mistaken for a model id.
        ("POST", "/api/models/remote") => {
            let (value, status) = crate::hf_repo::remote_door(&state, &body).await;
            json(value, status)
        }
        ("POST", "/api/models/remote/check") => {
            let (value, status) = crate::hf_repo::check_door(&state, &body);
            json(value, status)
        }
        ("POST", "/api/models/remote/download") => {
            let (value, status) = crate::hf_repo::download_door(&state, &body).await;
            json(value, status)
        }
        // The status the download door's 202 left open: the detached fetch's settled phase, read
        // back so a failed gated or anonymous download surfaces instead of hanging on "Fetching...".
        ("POST", "/api/models/remote/download/status") => {
            let (value, status) = crate::hf_repo::download_status_door(&state, &body);
            json(value, status)
        }
        ("POST", "/api/models/remote/search") => {
            let (value, status) = crate::hf_repo::search_door(&body).await;
            json(value, status)
        }
        // The skill registry is read on demand: the rules live on disk and only enter the context
        // when the turn asks for them. The name is validated before any path is built.
        ("POST", "/api/tools/read_skill") => {
            let (value, status) = read_skill(&state, &body);
            json(value, status)
        }
        // Block 6: the verification trio. A calculation is computed here rather than recited, a big
        // data file is reported as a shape rather than read into the context, and the machine's own
        // figures are read from the kernel. All three are read-only - no child process is spawned,
        // no process is opened for termination, no socket is bound, no file is written.
        ("POST", "/api/tools/compute_verify") => {
            let (value, status) = verify_tools::compute_verify(&body);
            json(value, status)
        }
        ("POST", "/api/tools/data_probe") => {
            let worker_state = state.clone();
            let worker_body = body.to_vec();
            match tokio::task::spawn_blocking(move || verify_tools::data_probe(&worker_state, &worker_body)).await {
                Ok((value, status)) => json(value, status),
                Err(_) => json(serde_json::json!({ "status": "error", "reason": "the data probe worker was cancelled" }), StatusCode::INTERNAL_SERVER_ERROR),
            }
        }
        ("POST", "/api/tools/sys_probe") => {
            let worker_state = state.clone();
            let worker_body = body.to_vec();
            match tokio::task::spawn_blocking(move || verify_tools::sys_probe(&worker_state, &worker_body)).await {
                Ok((value, status)) => json(value, status),
                Err(_) => json(serde_json::json!({ "status": "error", "reason": "the system probe worker was cancelled" }), StatusCode::INTERNAL_SERVER_ERROR),
            }
        }
        // Stage 3: persistent modules, managed runtimes and outgoing MCP registry.
        ("GET", "/api/modules") => {
            match modules_registry::modules_view(&state.exe_dir, &state.data_dir) {
                Ok(value) => json(value, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "error": reason }), StatusCode::SERVICE_UNAVAILABLE),
            }
        }
        ("POST", "/api/modules/state") => {
            let (value, status) = modules_registry::module_state_action(&state.exe_dir, &state.data_dir, &body);
            json(value, status)
        }
        ("POST", "/api/modules/runtime/install") => {
            let (value, status) = managed_runtimes::install_route(&state.data_dir, &body).await;
            json(value, status)
        }
        ("POST", "/api/modules/runtime/verify") => {
            let (value, status) = managed_runtimes::verify_route(&state.data_dir, &body).await;
            json(value, status)
        }
        ("POST", "/api/modules/runtime/remove") => {
            let (value, status) = managed_runtimes::remove_route(&state.data_dir, &body).await;
            json(value, status)
        }
        ("GET", "/api/mcp/servers") => {
            match modules_registry::mcp_list(&state.data_dir) {
                Ok(value) => json(value, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "error": reason }), StatusCode::SERVICE_UNAVAILABLE),
            }
        }
        ("POST", "/api/mcp/servers") => {
            let (value, status) = modules_registry::mcp_add(&state.data_dir, &body);
            json(value, status)
        }
        ("POST", "/api/mcp/servers/update") => {
            let (value, status) = modules_registry::mcp_update(&state.data_dir, &body);
            json(value, status)
        }
        ("POST", "/api/mcp/servers/toggle") => {
            let (value, status) = modules_registry::mcp_toggle(&state.data_dir, &body);
            json(value, status)
        }
        ("POST", "/api/mcp/servers/remove") => {
            let (value, status) = modules_registry::mcp_remove(&state.data_dir, &body);
            json(value, status)
        }
        ("POST", "/api/mcp/servers/probe") => {
            let (value, status) = modules_registry::mcp_probe(&state.data_dir, &body).await;
            json(value, status)
        }
        // Stage 3: the modular tools. `GET` answers what `Release\tools` holds right now, `run` runs one
        // for the Test Run button and for the chat loop, and `toggle` is the only door that writes the
        // person's switch. `reload` is the same read as `GET` under a name the Reload button uses, so a
        // folder dropped in after boot is seen without restarting the host.
        ("GET", "/api/tools/modular") => {
            json(modular_tools::listing(&state.exe_dir, &state.data_dir), StatusCode::OK)
        }
        ("POST", "/api/tools/modular/reload") => {
            json(modular_tools::listing(&state.exe_dir, &state.data_dir), StatusCode::OK)
        }
        ("POST", "/api/tools/modular/run") => {
            let (value, status) = modular_tools::run_with_plan_mode(&state.exe_dir, &state.data_dir, &body, tools::plan_mode_active(&state)).await;
            json(value, status)
        }
        ("POST", "/api/tools/modular/toggle") => {
            let (value, status) = modular_tools::toggle(&state.data_dir, &body);
            json(value, status)
        }
        ("POST", "/api/tools/modular/grant") => {
            let (value, status) = modular_tools::grant(&state.exe_dir, &state.data_dir, &body);
            json(value, status)
        }
        // Stage 4B.1: the transcript seeker and the MoE dry run. Both are guarded routes, so an origin that
        // is not this window's was already refused above. The two AST doors that used to sit here
        // (`/api/ast/outline`, `/api/ast/block`) were retired in Batch 2: the file tools answer a source
        // read through `/api/tools/read_slice`, and no page, tool or worker asked the block map.
        ("GET", "/api/chat/last-compaction") => {
            json(crate::api::prompt::last_compaction(), StatusCode::OK)
        }
        ("POST", "/api/chat/search") => {
            let parsed: Value = if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&body).unwrap_or(Value::Null)
            };
            const NO_PATTERN: &'static str = "";
            let pattern = parsed["q"]
                .as_str()
                .or_else(|| parsed["pattern"].as_str())
                .map(str::trim)
                .unwrap_or(NO_PATTERN);
            if pattern.is_empty() {
                return json(serde_json::json!({ "ok": false, "matches": [], "note": "POST /api/chat/search needs a pattern in q or pattern." }), StatusCode::OK);
            }
            const CHAT_SEARCH_DEFAULT: usize = 12;
            let max = parsed["max"].as_u64().map(|n| (n as usize).clamp(1usize, 40usize)).unwrap_or(CHAT_SEARCH_DEFAULT);
            json(chat_search(&state, pattern.to_string(), max), StatusCode::OK)
        }
        ("GET", "/api/engine/moe-plan") => {
            let raw_model = query
                .split('&')
                .find(|p| p.starts_with("model="))
                .and_then(|p| p.get(6..))
                .map(percent_decode)
                .unwrap_or_default();
            if raw_model.trim().is_empty() {
                return json(serde_json::json!({ "ok": false, "note": "GET /api/engine/moe-plan?model=path.gguf names the file to plan for." }), StatusCode::OK);
            }
            // The GET shape names a file only; the calculator's window shape rides the POST body.
            let (value, status) = moe_plan_answer(&state, raw_model, &serde_json::json!({}));
            json(value, status)
        }
        ("POST", "/api/engine/moe-plan") => {
            let parsed: Value = if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&body).unwrap_or(Value::Null)
            };
            const NO_NAME: &'static str = "";
            let raw_model = parsed["model"]
                .as_str()
                .or_else(|| parsed["path"].as_str())
                .unwrap_or(NO_NAME);
            if raw_model.trim().is_empty() {
                return json(serde_json::json!({ "ok": false, "note": "POST /api/engine/moe-plan names the file in model." }), StatusCode::OK);
            }
            // Stage 3B: the body may also carry the calculator's window shape - context, kv and
            // the mmproj offload toggle - which the answer prices from the file's own KV header.
            let (value, status) = moe_plan_answer(&state, raw_model.to_string(), &parsed);
            json(value, status)
        }
        // POST /api/engine/self-test is the synthetic bench: it writes its own headers in %TEMP%,
        // tortures the frame splitter with chunks of a walking size and paints synthetic transcript
        // rows. It never reads a weights file, never spawns the engine and never asks the card for
        // memory, so a screen can ask for it as often as it likes. A bench which cannot prove what it
        // wrote answers ok:false with the bench named, not an error the UI would have to guess about.
        ("POST", "/api/engine/self-test") => json(engine::bench_synthetic::self_test(), StatusCode::OK),
        // POST /api/search is the web-search alias when the body names a web query; the local
        // seeker keeps its own contract ({"q", "scope"}) and stays in compat.rs. A body that names
        // neither is not a web search, so it is handed to compat rather than forwarded.
        ("POST", "/api/search") => {
            let parsed: Value = if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&body).unwrap_or(Value::Null)
            };
            if wants_web_search(&parsed) {
                let (value, status) = native_web_search(&state, &body).await;
                json(value, status)
            } else if parsed["scope"].as_str() == Some("deep") {
                // Stage 4A, item 2: one request that reads the whole chat history AND the workspace
                // code in parallel. The older paths answered one domain per request, so a question
                // about an earlier session plus its source cost two round trips and two cold walks;
                // this one pays both inside a single spawn_blocking scan over the RAM index.
                let pattern = parsed["q"]
                    .as_str()
                    .or_else(|| parsed["pattern"].as_str())
                    .map(str::trim)
                    .unwrap_or("");
                if pattern.is_empty() {
                    return json(
                        serde_json::json!({
                            "ok": false,
                            "chatMatches": [],
                            "codeMatches": [],
                            "note": "POST /api/search with scope deep needs a pattern in q or pattern."
                        }),
                        StatusCode::OK,
                    );
                }
                let max = parsed["max"]
                    .as_u64()
                    .map(|n| (n as usize).clamp(1, SEARCH_MAX_MATCHES))
                    .unwrap_or(SEARCH_MAX_MATCHES);
                json(deep_search(&state, pattern.to_string(), max).await, StatusCode::OK)
            } else if parsed["scope"].as_str() == Some("chat") {
                // A chat scope is a transcript search, and that one stays in compat.rs.
                match compat::handle("POST", "/api/search", parsed, &state) {
                    Some(compat::Reply::Json(value, status)) => json(value, status),
                    _ => not_found("/api/search"),
                }
            } else {
                // Any other scope is a file question, so it is answered by the same native ripgrep
                // walk the GET route uses, over the folders a workspace actually holds. The old
                // compat path only read chat transcripts, so a workspace query always came back empty.
                let pattern = parsed["q"]
                    .as_str()
                    .or_else(|| parsed["pattern"].as_str())
                    .map(str::trim)
                    .unwrap_or("");
                if pattern.is_empty() {
                    return json(
                        serde_json::json!({
                            "ok": false,
                            "matches": [],
                            "count": 0,
                            "note": "POST /api/search needs a pattern in q or pattern."
                        }),
                        StatusCode::OK,
                    );
                }
                let max = parsed["max"]
                    .as_u64()
                    .map(|n| (n as usize).clamp(1, SEARCH_MAX_MATCHES))
                    .unwrap_or(SEARCH_MAX_MATCHES);
                json(run_search(&state, pattern, max, workspace_roots(&state)).await, StatusCode::OK)
            }
        }
        ("GET", "/api/voice/availability") => json(voice_availability(&state), StatusCode::OK),
        ("POST", "/api/voice/transcribe") => {
            // The browser posts raw WAV bytes; a JSON body carrying a path field is accepted too, so a
            // recording already on disk can be transcribed without being uploaded again. The route stays
            // outside the origin firewall (pinned by the firewall test), but the name it carries is checked
            // before anything opens it: an empty name, a NUL inside one and a body that starts like JSON
            // but does not parse are refusals with the reason, never a silent read of nothing.
            if body.len() > VOICE_UPLOAD_MAX_BYTES {
                return json(serde_json::json!({ "status": "refused", "reason": "The recording exceeds the 16 MB upload ceiling." }), StatusCode::PAYLOAD_TOO_LARGE);
            }
            match recording_bytes_with_state(&state, &body) {
                Err(reason) => json(serde_json::json!({ "status": "refused", "reason": reason }), StatusCode::BAD_REQUEST),
                Ok(wav) if wav.len() > VOICE_UPLOAD_MAX_BYTES => json(serde_json::json!({ "status": "refused", "reason": "The recording exceeds the 16 MB upload ceiling." }), StatusCode::PAYLOAD_TOO_LARGE),
                Ok(wav) => json(transcribe(&state, &wav).await, StatusCode::OK),
            }
        }
        // Task 2.2: the cross-session seeker. The pattern is a ripgrep regex, case-insensitive and
        // multiline; the run is bounded (200 ms, 200 matches) so a broad query cannot hang the UI.
        ("GET", "/api/search") => {
            let pattern = query
                .split('&')
                .find(|p| p.starts_with("q="))
                .and_then(|p| p.get(2..))
                .map(percent_decode)
                .unwrap_or_default();
            if pattern.trim().is_empty() {
                return json(serde_json::json!({ "ok": false, "matches": [], "note": "The seeker needs a pattern: /api/search?q=..." }), StatusCode::OK);
            }
            let max = query
                .split('&')
                .find(|p| p.starts_with("max="))
                .and_then(|p| p[4..].parse::<usize>().ok())
                .unwrap_or(SEARCH_MAX_MATCHES)
                .clamp(1, SEARCH_MAX_MATCHES);
            json(run_search(&state, &pattern, max, search_roots(&state)).await, StatusCode::OK)
        }
        // `GET /api/logs` was retired in Batch 2: the log drawer reads the realtime engine log through
        // the route below, and no shipped page asked for the host's own tail with this shape.
        // The realtime engine log for the log drawer: the last `lines` lines (40 by default), oldest
        // first, plus the phase the loader is standing in. `?source=worker.out.log` asks for the
        // worker's own stdout under `data/sidecar/`; without it, or when that file is not on disk,
        // the runtime log is read. A missing or empty file answers with an empty list, so the
        // terminal block says "nothing logged yet" instead of throwing inside React.
        ("GET", "/api/engine/logs") => {
            let lines = query
                .split('&')
                .find(|p| p.starts_with("lines="))
                .and_then(|p| p[6..].parse::<usize>().ok())
                .unwrap_or(40)
                .clamp(1, 400);
            let wanted = query
                .split('&')
                .find(|p| p.starts_with("source="))
                .map(|p| &p[7..]);
            // Reading a log is a pure GET. Legacy-log retirement runs once at startup, never here.
            let (source, kept) = sidecar_log(&state.data_dir, lines, wanted);
            let status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner()).clone();
            // The bar moves with the bytes that arrived, so it needs the size of the file the engine
            // is reading - measured from disk, never a constant carried from another machine. Both
            // halves of a Load are counted: the raise of the tree (`Starting`) and the worker reading
            // the weights on a live worker (`Loading`). Any other phase has nothing to measure.
            let whole = sidecar_log_whole(&state.data_dir);
            let (_, cfg) = engine::run_config(&state.exe_dir, &state.data_dir)
                .unwrap_or_else(|| (state.data_dir.join(engine::RUN_CONFIG_FILE), engine::default_launch_config()));
            let model = engine::resolved_model_path(&cfg, &state.exe_dir).unwrap_or_default();
            let weights = engine::weights_gib(&model);
            let plan = engine::kv_plan(&cfg, &model);
            let percent = if status.phase == "Starting" || status.phase == "Loading" {
                engine::load_percent_of(&whole, weights)
            } else {
                0
            };
            let (commit_limit_mb, commit_free_mb) = crate::hardware::commit_mb();
            json(
                serde_json::json!({
                    "source": source,
                    "lines": kept,
                    "text": kept.join("\n"),
                    "engineStatus": status.phase,
                    "lifecycle": engine::lifecycle(status.phase, compat::weights_loaded().unwrap_or(false)),
                    "note": String::from(status.note.as_str()),
                    "port": engine::engine_port(),
                    "pid": status.pid,
                    "loadingPercent": percent,
                    "weightsGiB": ((weights * 10.0).round() / 10.0),
                    "weightsLoaded": compat::weights_loaded(),
                    "weightsMode": String::from(engine::weights_mode_of(&cfg)),
                    "kvFormat": String::from(plan.kv_format.as_str()),
                    "kvFullGiB": ((plan.full_gib * 100.0).round() / 100.0),
                    "kvResidentGiB": ((plan.resident_gib * 100.0).round() / 100.0),
                    "kvPinnedGiB": ((plan.pinned_gib * 100.0).round() / 100.0),
                    "trainedContextTokens": plan.trained_context,
                    "ropeScale": plan.rope_scale,
                    "contextAskedTokens": plan.tokens_full,
                    "contextCeilingTokens": Value::from(engine::MAX_CONTEXT_CEILING as u64),
                    "commitLimitGiB": ((commit_limit_mb as f64 / 1024.0 * 10.0).round() / 10.0),
                    "commitFreeGiB": ((commit_free_mb as f64 / 1024.0 * 10.0).round() / 10.0),
                    "exitCode": if status.phase == "Stopped" { engine::process_exit_code(status.pid) } else { None },
                    "logTail": engine::log_tail(&whole, 20)
                }),
                StatusCode::OK,
            )
        }
        // The ladder the Models screen is built from: the files this disk holds (state
        // `downloaded`), the repository's own files that are not here yet (state `missing`, with
        // the repository's byte size), and the operator's own GGUF row.
        ("GET", "/api/models/catalog") => json(compat::catalog(&state), StatusCode::OK),
        // Stage 3B: the Models screen's scan roots. GET answers the roots this walk covers, each
        // with its GGUF count and weight bytes; POST adds or removes one extra folder from
        // `data\model_paths.json`. The two built-in roots are not removable through this door.
        ("GET", "/api/models/paths") => json(compat::model_paths_view(&state.exe_dir, &state.data_dir), StatusCode::OK),
        ("POST", "/api/models/paths") => {
            let incoming = serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null);
            let action = incoming["action"].as_str().unwrap_or("");
            let path = incoming["path"].as_str().unwrap_or("");
            let result = match action {
                "add" => compat::model_paths_add(&state.data_dir, path),
                "remove" => compat::model_paths_remove(&state.data_dir, path),
                _ => Err(String::from("action must be \"add\" or \"remove\".")),
            };
            match result {
                Ok(view) => json(view, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        // `GET /api/download` and `POST /api/download/stop` were retired in Batch 2. The Download row on
        // the Models screen starts its job through `/api/models/{id}/download` below and watches it
        // through that door's own answer; these two read and stopped the same job by a second name that
        // no page ever used.
        // A Download click on a catalog row. The id decides the repository and the file; the job is
        // this release's own native resumable fetch - .part fragment, sidecar provenance, completion
        // gate - pinned to the commit the repository names. The Python launcher this door used to
        // raise is gone with Stage 1.
        _ if method == Method::POST && uri.starts_with("/api/models/") && uri.ends_with("/download") => {
            download_start(&state, &uri["/api/models/".len()..uri.len() - "/download".len()]).await
        }
        /* Wave 9: the per-model parameter presets and the GGUF reasoning verdict. The model rides
           as a percent-encoded path segment - a weight path is not a body field, and a segment
           decodes exactly once. */
        _ if method == Method::GET && uri.starts_with("/api/models/preset/") => {
            let model = tools::percent_decode(&uri["/api/models/preset/".len()..]);
            json(
                serde_json::json!({ "ok": true, "set": engine::model_settings_for(&state.data_dir, model.as_str()) }),
                StatusCode::OK,
            )
        }
        _ if method == Method::GET && uri.starts_with("/api/models/thinking/") => {
            let Some(model) = tools::percent_decode_strict(&uri["/api/models/thinking/".len()..]) else {
                return json(
                    serde_json::json!({ "ok": false, "error": "invalid model path encoding" }),
                    StatusCode::BAD_REQUEST,
                );
            };
            json(engine::model_thinking(&state.exe_dir, &state.data_dir, model.as_str()), StatusCode::OK)
        }
        ("POST", "/api/models/preset/save") => {
            let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let model = parsed.get("model").and_then(|v| v.as_str()).unwrap_or("");
            let set = parsed.get("set").cloned().unwrap_or(Value::Null);
            match engine::model_preset_save(&state.data_dir, model, &set) {
                Ok(view) => json(view, StatusCode::OK),
                Err(reason) => json(serde_json::json!({ "ok": false, "note": reason }), StatusCode::BAD_REQUEST),
            }
        }
        // A face the person imported. The bytes ARE the body: a `<input type="file">` hands the page a
        // `File`, which is already the exact byte string this door wants, so no base64 envelope is
        // paid for on a loopback socket. The name rides in the query because a file name is not a path
        // segment - the path is this process's own, and a name inside it would be decoded twice.
        _ if method == Method::POST && uri == "/api/fonts/import" => fonts::font_import(&state, &query, &body),
        // One face back out, by bare name: the data folder first, then the shipped one, so every
        // `@font-face` in the window asks the same shape of URL for an imported and a built-in family.
        _ if method == Method::GET && uri.starts_with("/api/fonts/") => {
            fonts::font_file(&state, ui_root.as_path(), &uri["/api/fonts/".len()..])
        }
        _ => {
            if method == Method::DELETE && uri.starts_with("/api/themes/") {
                let id = &uri["/api/themes/".len()..];
                let clean_id = !id.is_empty()
                    && id.len() <= 64
                    && id.bytes().all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_' || byte == b'-');
                if !clean_id {
                    return json(serde_json::json!({ "error": "a theme id must be one clean JSON theme name" }), StatusCode::BAD_REQUEST);
                }
                let file = format!("{id}.json");
                if crate::path_gate::validate_shape(&file).is_err() {
                    return json(serde_json::json!({ "error": "the theme file name was refused by PathGate" }), StatusCode::BAD_REQUEST);
                }
                let root = crate::ui_root(&state.exe_dir).join("themes");
                let gate = crate::path_gate::PathGate::new(&root, crate::path_gate::Scope::Data)
                    .with_data_dir(&state.data_dir);
                let candidate = root.join(&file);
                if candidate.exists() {
                    if let Err(reason) = gate.resolve(&file, crate::path_gate::AccessMode::Delete) {
                        return json(serde_json::json!({ "error": reason }), StatusCode::BAD_REQUEST);
                    }
                }
            }
            // The original bundle's contract: the eleven boot facts, the catalog, the model
            // actions and the event stream. Every answer is built from this app's own state;
            // nothing is forwarded to a foreign host. A route this layer does not own still
            // answers 404 with the reason.
            let parsed: Value = if body.is_empty() {
                Value::Null
            } else {
                serde_json::from_slice(&body).unwrap_or(Value::Null)
            };
            let reply = compat::handle(method.as_str(), uri.as_str(), parsed.clone(), &state)
                .or_else(|| compat::handle_prefixed(method.as_str(), uri.as_str(), parsed, &state));
            match reply {
                Some(compat::Reply::Json(value, status)) => json(value, status),
                Some(compat::Reply::Load(id)) => load_model(&state, id).await,
                Some(compat::Reply::Unload) => unload_model(&state).await,
                Some(compat::Reply::Restart) => restart_engine(&state).await,
                Some(compat::Reply::Events) => events(&state),
                None => not_found(&uri),
            }
        }
    }
}

/// `POST /api/models/{id}/download`. The id is looked up in the catalog, so the repository and the
/// file name come from the real ladder - never from a name typed into a request body. A pack that
/// already lies in `Release\models\` answers `downloaded` without touching the network.
pub(crate) async fn download_start(state: &Arc<AppState>, id: &str) -> Response<BoxBody> {
    let catalog = compat::catalog(state);
    let profile = catalog["profiles"]
        .as_array()
        .and_then(|list| list.iter().find(|p| p["id"].as_str() == Some(id)).cloned());
    let profile = match profile {
        Some(p) => p,
        None => {
            return json(
                serde_json::json!({
                    "error": "unknown model",
                    "note": format!("The catalog of this release has no pack with id \"{id}\". /api/models/catalog lists the files that exist and the ones the repository ships."),
                    "status": 404
                }),
                StatusCode::NOT_FOUND,
            )
        }
    };
    if profile["state"].as_str() == Some("downloaded") {
        return json(
            serde_json::json!({
                "status": "downloaded",
                "note": format!("Already on this disk at {}. Nothing was fetched.", profile["path"].as_str().unwrap_or("")),
                "path": profile["path"],
                "bytes": profile["bytes"]
            }),
            StatusCode::OK,
        );
    }
    let repo = profile["repo"]["repo"].as_str().unwrap_or("").to_string();
    let file = profile["repo"]["file"].as_str().unwrap_or("").to_string();
    if repo.is_empty() || file.is_empty() {
        return json(
            serde_json::json!({
                "status": "refused",
                "note": "This pack has no repository to fetch from. Place your own .gguf file in Release\\data\\models\\ and load it."
            }),
            StatusCode::BAD_REQUEST,
        );
    }
    // The registry pack's repo and file come from the curated catalog, so the id carries no commit SHA
    // of its own: the native door resolves the commit it pins to, refuses rather than serving from
    // main when none can be named, and fetches through this release's own resumable .part stream with
    // the completion gate. The Python launcher this door used to raise is gone with Stage 1.
    let body = serde_json::to_vec(&serde_json::json!({ "repo": repo, "file": file })).unwrap_or_default();
    let (value, status) = crate::hf_repo::download_door(state, &body).await;
    json(value, status)
}

/// End every download this process raised, without building a response. The session-end sweep needs
/// the same cleanup as the route, and must not stop to render JSON while the OS is waiting. The
/// native fetches end with the window the same way: the cancel hand goes up, the fragment stays on
/// disk resumable, and nothing writes after the close.
pub fn end_download(state: &Arc<AppState>) -> Option<serde_json::Value> {
    crate::download::cancel_native_fetches();
    {
        let mut rows = state.downloads.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(row) = rows.last_mut() {
            if row["status"].as_str() == Some("running") {
                row["status"] = serde_json::json!("cancelled");
                row["note"] = serde_json::json!("Stopped by the operator. The file on disk was left as it stood.");
            }
        }
    }
    None
}

/// `POST /api/download/stop` was retired in Batch 2 with the route; the cleanup it wrapped is
/// `end_download` above, which the session-end sweep still calls.

/// Census refusals seen while binding the UI port. They are kept so `serve` can write them to the log:
/// a census that read nothing must never be reported to the operator as "no listener owns the port".
static BIND_CENSUS_NOTES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

pub(crate) fn bind_census_notes() -> Vec<String> {
    BIND_CENSUS_NOTES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

/// Spec v5.1, Block 1.1 replaces the old PASS 25 trick. `SO_REUSEADDR` is NOT declared: a reuse
/// socket lets a second process bind the same 127.0.0.1:47931 while the first is still serving, and
/// that double-owner state is exactly what the UI cannot see. The bind is therefore exclusive.
///
/// The port is censused BEFORE the bind: `GetExtendedTcpTable` is read for AF_INET and AF_INET6, and
/// any row in MIB_TCP_STATE_LISTEN on this port is a refusal naming the owning pid and address, so a
/// foreign listener on 127.0.0.1, 0.0.0.0, ::1 or :: is reported instead of fought over.
///
/// WSAEADDRINUSE (OS error 10048) with an empty census is a socket of the previous run that has not
/// finished leaving - a relaunch after a crash or a quick restart. That is retried 10 times at 50 ms
/// apart, never more than half a second, and the window then reports Offline with the reason.
///
/// The listening socket's handle is taken out of the inherit list on the spot. A handle carrying
/// HANDLE_FLAG_INHERIT is copied into every child the kernel starts with bInheritHandles=TRUE, and
/// the engine worker is spawned that way: an inheritable socket would land inside server.py, which
/// could then answer :47931 with its own body.
pub(crate) async fn bind_ui_port(port: u16) -> Result<TcpListener, String> {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    bind_loopback(addr, format!("127.0.0.1:{port}")).await
}

/// Headless binds are restricted to the three CLI-approved loopback names. `localhost` deliberately
/// uses the IPv4 loopback listener; `::1` uses IPv6 loopback. No LAN address can reach this function.
pub(crate) async fn bind_headless(host: &str, port: u16) -> Result<TcpListener, String> {
    if !matches!(host, "127.0.0.1" | "::1" | "localhost") {
        return Err(String::from("headless host must be loopback"));
    }
    let addr = if host == "::1" {
        std::net::SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], port))
    } else {
        std::net::SocketAddr::from(([127, 0, 0, 1], port))
    };
    bind_loopback(addr, format!("{host}:{port}")).await
}

async fn bind_loopback(addr: std::net::SocketAddr, label: String) -> Result<TcpListener, String> {
    let port = addr.port();
    // The census runs before every attempt, so a listener that appears while this app is retrying
    // is caught instead of overwritten.
    for attempt in 0..10 {
        let owners = if port == 0 {
            // Port zero asks the kernel for an ephemeral port; there is no port to census yet.
            Vec::new()
        } else {
            match crate::win::listen_pids_on_port(port) {
                Ok(rows) => rows,
                Err(reason) => {
                    let note = format!("the TCP census for {label} refused: {reason}; the bind itself is the check");
                    BIND_CENSUS_NOTES
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push(note.clone());
                    Vec::new()
                }
            }
        };
        if !owners.is_empty() {
            let who = owners
                .iter()
                .map(|(addr, pid)| format!("{addr} pid {pid}"))
                .collect::<Vec<String>>()
                .join(", ");
            return Err(format!("{label} is already LISTEN-ing on {who}; this app refuses to share its own port"));
        }
        match bind_once(addr) {
            Ok(listener) => return Ok(listener),
            Err(err) => {
                if !is_address_in_use(&err) {
                    return Err(err);
                }
                if attempt == 9 {
                    return Err(format!(
                        "{label} stayed busy through 10 retries (500 ms); nothing is LISTEN-ing on it, so a socket of the previous run is still leaving"
                    ));
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
        }
    }
    Err(format!("{label} could not be taken after 10 retries"))
}

/// One exclusive bind attempt: no reuse flag, and the socket handle is taken out of the inherit list
/// before the listener is handed to tokio.
fn bind_once(addr: std::net::SocketAddr) -> Result<TcpListener, String> {
    let domain = if addr.is_ipv4() { socket2::Domain::IPV4 } else { socket2::Domain::IPV6 };
    let socket = socket2::Socket::new(domain, socket2::Type::STREAM, Some(socket2::Protocol::TCP))
        .map_err(|err| format!("could not create a socket for {addr}: {err}"))?;
    // tokio polls the listener, so the socket has to be non-blocking before it is handed over.
    socket
        .set_nonblocking(true)
        .map_err(|err| format!("the socket for {addr} could not be made non-blocking: {err}"))?;
    socket
        .bind(&addr.into())
        .map_err(|err| format!("could not listen on {addr}: {err}"))?;
    socket
        .listen(1024)
        .map_err(|err| format!("could not listen on {addr}: {err}"))?;
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::io::AsRawSocket;
        let handle = socket.as_raw_socket() as u64;
        if !crate::win::clear_handle_inheritance(handle) {
            return Err(format!(
                "the listening socket for {addr} could not be taken out of the handle-inherit list; a child could inherit the UI port, so the bind is refused"
            ));
        }
        // The kernel's own answer is read back: a clear that reported success but left the flag set
        // would still hand the port to every child this app starts.
        if crate::win::handle_is_inheritable(handle).unwrap_or(false) {
            return Err(format!(
                "the listening socket for {addr} still carries the handle-inherit flag; the bind is refused"
            ));
        }
    }
    // socket2 hands the configured socket to the standard library, and tokio wraps it. The socket is
    // already non-blocking, which is what tokio requires before it polls the listener.
    let std_listener: std::net::TcpListener = socket.into();
    TcpListener::from_std(std_listener).map_err(|err| format!("could not listen on {addr}: {err}"))
}

/// WSAEADDRINUSE as Windows numbers it. Named once, so the phrases below are built from it rather than
/// repeating a long numeric run inside strings.
pub(crate) const WSAEADDRINUSE_OS_ERROR: u32 = 10048;

/// Whether a bind failure is WSAEADDRINUSE (OS error 10048 on Windows). The check reads the kernel's own
/// words, not bare digits: a port number or a pid printed inside another reason must not read as a busy
/// port, and only a real "address in use" answer is worth retrying. The census refusal ("already LISTEN-ing")
/// never reaches here - it returns before this check runs.
fn is_address_in_use(message: &str) -> bool {
    let lowered = message.to_lowercase();
    let os_form = format!("os error {}", WSAEADDRINUSE_OS_ERROR);
    lowered.contains(&os_form)
        || lowered.contains("wsaeaddrinuse")
        || lowered.contains("address already in use")
        || lowered.contains("address is in use")
}

/// The kind the trail records a request under. The path says what was asked for, the status says
/// whether it was granted; a refused call is a record of a refusal, which is the line the agent
/// reads back when it wonders why something did not happen.
pub(crate) fn trail_kind(path: &str, status: u16) -> &'static str {
    if status >= 400 {
        return "refused";
    }
    if path.starts_with("/api/desktop/") {
        "vision"
    } else if path.starts_with("/api/tools/") {
        "tool"
    } else if path.starts_with("/api/engine/") || path.starts_with("/v1/") || path == "/api/chat" {
        "engine"
    } else {
        "request"
    }
}

/// Run one request under `catch_unwind`. A panic answers 500 and is written to the log by the
/// panic hook; it never takes the process down, so a broken request cannot close the window.
///
/// Every API call also leaves one line in the audit trail. This is the single choke point every
/// request passes through, so the trail cannot be missed by a route that returns early; the line
/// carries the method, the path and the status - never the body, which is where a key would be.
/// Test transports opt into the boot token explicitly. Production never calls this helper.
/// The actual headless listener port travels with each request, so an ephemeral test listener and
/// an IPv6 loopback listener do not depend on a process-global port override.
#[derive(Clone, Copy)]
struct ListenerPort(pub u16);

#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct TestListenerPort(pub u16);

#[cfg(test)]
pub(crate) fn authorize_test_request(mut req: Request<Incoming>, state: &AppState, listener_port: u16) -> Request<Incoming> {
    req.extensions_mut().insert(TestListenerPort(listener_port));
    let has_token = req.headers().contains_key("x-unstrata-token");
    let no_auth = req.headers().contains_key("x-unstrata-test-no-auth");
    if !has_token && !no_auth {
        if let Ok(value) = hyper::header::HeaderValue::from_str(&state.boot_token) {
            req.headers_mut().insert("x-unstrata-token", value);
        }
    }
    req
}

pub(crate) async fn guarded(req: Request<Incoming>, ui: Arc<PathBuf>, state: Arc<AppState>) -> Result<Response<BoxBody>, ()> {
    use futures::FutureExt;
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let bound_port = request_bound_port(&req);
    let trails = path.starts_with("/api/") || path.starts_with("/v1/") || path == "/metrics" || path == "/admin/shutdown";
    let route_policy = tools::plan_mode_route_policy(method.as_str(), &path);
    // The CORS echo is decided from the request headers before the body is consumed: only an origin
    // this app served gets one, and the reply varies on it so a shared cache never hands a foreign
    // page this answer.
    let cors_origin = if guarded_route(&path) && origin_guard_ok_for_port(req.headers(), bound_port) {
        req.headers().get("origin").and_then(|h| h.to_str().ok()).map(str::to_string)
    } else {
        None
    };
    // AUDIT3-002: every request that changes something is this window's own, whether or not its path
    // is on the named list above. A cross-origin page cannot read what this port answers - the echo
    // just above only ever names an origin this app served - but a plain POST needs no preflight and a
    // browser sends it anyway, so an unlisted write was a door a foreign page could kick open blind:
    // raise or end the engine, start a multi-gigabyte download, close the window, cut the answer being
    // written, rewrite a preset.
    // Package 3 closes the other half of that door. A request with NO Origin header is not a browser -
    // it is a process on this PC - and it used to pass on `Host: 127.0.0.1:<port>` alone, which meant
    // any local process could call `/api/tools/execute`, raise the engine or start a download blind.
    // Such a request now opens a mutating door ONLY with this boot's `X-UnStrata-Token`: the value is
    // minted per launch from OS entropy, never written to disk, never served over HTTP, and handed to
    // the window through the injected initialization script - so nothing outside this process and its
    // own page can present it. A FOREIGN origin stays refused whatever it carries: the firewall
    // answers first and never hints at the token, exactly as the live-socket test pins.
    let auth_decision = request_auth_decision(
        method.as_str(),
        &path,
        req.headers(),
        &state.boot_token,
        bound_port,
    );
    // Raw V1 has a separate drop-in security policy. It runs before any body or upstream work;
    // /api/* and /admin/* never enter this branch.
    if proxy_v1::is_dropin_route(method.as_str(), &path) {
        let configured_api_key = std::env::var("UNSTRATA_V2_V1_API_KEY")
            .ok()
            .filter(|key| !key.is_empty());
        if let Some(response) = proxy_v1::security_refusal(
            req.headers(),
            bound_port,
            configured_api_key.as_deref(),
        ) {
            use http_body_util::BodyExt;
            let mut drained = req;
            let _ = tokio::time::timeout(
                std::time::Duration::from_millis(REFUSAL_DRAIN_MS),
                async { while drained.body_mut().frame().await.is_some() {} },
            )
            .await;
            if trails {
                let status = response.status().as_u16();
                let detail = serde_json::json!({ "method": method.as_str(), "path": path, "status": status });
                state.audit.record(trail_kind(&path, status), &detail, now_ms());
            }
            return Ok(response);
        }
    }

    // Authentication and raw-V1 security precede this pure decision. AuthRefuse never consults
    // Plan Mode; PlanRefuse is produced only after an authenticated request needs the gate.
    let auth: Result<(), RequestAuthDecision> = match auth_decision {
        Some(decision) => Err(decision),
        None => Ok(()),
    };
    let gate = auth_then_plan_gate(auth, route_policy.clone(), || tools::plan_mode_active(&state));
    match gate {
        GateDecision::AuthRefuse(decision) => {
            // Preserve the original refusal status and bounded drain in both modes.
            use http_body_util::BodyExt;
            let mut drained = req;
            let _ = tokio::time::timeout(
                std::time::Duration::from_millis(REFUSAL_DRAIN_MS),
                async { while drained.body_mut().frame().await.is_some() {} },
            )
            .await;
            if trails {
                let status = if decision.origin_blocked || !decision.token_present { 403 } else { 401 };
                let detail = serde_json::json!({ "method": method.as_str(), "path": path, "status": status });
                state.audit.record(trail_kind(&path, status), &detail, now_ms());
            }
            return Ok(auth_refusal_response(&decision));
        }
        GateDecision::PlanRefuse => {
            let response = match route_policy {
                tools::PlanRoutePolicy::DenyRefused => tools::plan_mode_refused(&path),
                tools::PlanRoutePolicy::DenyTool(tool) => {
                    json(tools::plan_mode_tool_refusal(&tool), StatusCode::FORBIDDEN)
                }
                _ => unreachable!(),
            };
            if trails {
                let detail = serde_json::json!({ "method": method.as_str(), "path": path, "status": 403 });
                state.audit.record(trail_kind(&path, 403), &detail, now_ms());
            }
            use http_body_util::BodyExt;
            let mut drained = req;
            let _ = tokio::time::timeout(
                std::time::Duration::from_millis(REFUSAL_DRAIN_MS),
                async { while drained.body_mut().frame().await.is_some() {} },
            )
            .await;
            return Ok(response);
        }
        GateDecision::Proceed => {}
    }
    // Admit GUI inference before any prompt or role handler can claim or write Slot 0. The permit
    // stays in this function until the response body has been wrapped, so raw V1 cannot slip into
    // the gap between this check and the prompt's own ActiveStreamGuard.
    let mut gui_slot = None;
    let mut admission_refused = false;
    if proxy_v1::is_gui_inference_route(method.as_str(), &path) {
        match engine::proxy_slot0_coordinator().try_acquire_shared() {
            Some(guard) => gui_slot = Some(guard),
            None => admission_refused = true,
        }
    }
    let outcome = if admission_refused {
        use http_body_util::BodyExt;
        let mut drained = req;
        let _ = tokio::time::timeout(
            std::time::Duration::from_millis(REFUSAL_DRAIN_MS),
            async { while drained.body_mut().frame().await.is_some() {} },
        )
        .await;
        Ok::<Response<BoxBody>, Box<dyn std::any::Any + Send>>(proxy_v1::slot_busy_response())
    } else {
        // The Arc is cloned, not moved: the trail line is written after the reply is built, and a clone
        // of a shared state handle costs one reference-count bump.
        let shared = Arc::clone(&state);
        // AssertUnwindSafe is honest here: the request is owned by this call and the shared state is
        // Mutex-guarded, so an unwind cannot leave a half-written structure for the next request.
        std::panic::AssertUnwindSafe(route(req, ui, shared)).catch_unwind().await
    };
    match outcome {
        Ok(mut reply) => {
            if let Some(guard) = gui_slot.take() {
                reply = with_slot0_guard(reply, guard);
            }
            // The policy is not only for the page: an API answer that a browser renders as a
            // document must carry the same ceiling, so the header goes on every reply this server
            // gives, static or JSON, before anything else decorates it.
            reply = security_headers(reply);
            if let Some(origin) = cors_origin {
                if !origin.is_empty() {
                    if let Ok(value) = HeaderValue::from_str(&origin) {
                        reply.headers_mut().insert("access-control-allow-origin", value);
                    }
                }
                reply.headers_mut().insert("vary", HeaderValue::from_static("origin"));
            }
            if trails {
                let status = reply.status().as_u16();
                let detail = serde_json::json!({ "method": method.as_str(), "path": path, "status": status });
                state.audit.record(trail_kind(&path, status), &detail, now_ms());
            }
            Ok(reply)
        }
        Err(_) => {
            if trails {
                let detail = serde_json::json!({ "method": method.as_str(), "path": path, "status": 500u16 });
                state.audit.record("panic", &detail, now_ms());
            }
            Err(())
        }
    }
}

/// The answer a panicked request gives. The app stays open; the UI reads Stopped/Offline.
pub(crate) fn handler_panicked() -> Response<BoxBody> {
    json(
        serde_json::json!({
            "error": "the request handler panicked; the app is still running",
            "status": "Stopped",
            "engine": engine_base()
        }),
        StatusCode::INTERNAL_SERVER_ERROR,
    )
}

/// The gap between two seconds of the poll loop below. A dead engine is noticed within this long
/// and never earlier than that: the census is a poll, not a wait on the child handle, because the
/// child has no joinable handle in this process - the Job Object ends the tree, the census sees it.
const SUPERVISOR_TICK_MS: u64 = 2_000;
/// How long a re-raised engine must stay alive before the death that preceded it stops counting
/// as "fast". Three fast deaths in a row pause the auto-restart, so a config that kills the tree
/// on boot cannot loop forever behind the window.
const FAST_DEATH_WINDOW_MS: u64 = 30_000;
/// The consecutive fast deaths that pause the auto-restart. The person can always raise the engine
/// by hand again; the pause only stops the supervisor from doing it on its own.
const FAST_DEATH_LIMIT: u32 = 3;

/// The engine watchdog. The start watch reports once, while the tree is coming up; nothing watched
/// it AFTER that. This task is the standing census: every two seconds it looks at the slot the
/// engine lives in, and when the record says an engine exists but its process is gone, it says so
/// in plain words, writes the death into the engine log, and - when the person left auto-start on -
/// raises a fresh tree through the one door every raise uses. The mock is never supervised: it
/// lives inside this process, so its pid is ours and can never be dead while we run.
pub(crate) fn spawn_engine_supervisor(state: Arc<AppState>) {
    tokio::spawn(async move {
        let mut fast_deaths = 0_u32;
        loop {
            tokio::time::sleep(Duration::from_millis(SUPERVISOR_TICK_MS)).await;
            // The snapshot is taken and the lock released before any file is read or any process
            // is touched: the census must never hold the slot while it works.
            let snapshot = {
                let slot = state.engine_running.lock().unwrap_or_else(|p| p.into_inner());
                slot.as_ref().map(|r| {
                    (
                        r.pid,
                        r.launcher.clone(),
                        r.log_path(),
                        r.started_at_ms,
                        r.launch_generation,
                        r.intentional_stop.load(std::sync::atomic::Ordering::SeqCst),
                    )
                })
            };
            let Some((pid, launcher, log_path, started_at_ms, generation, intentional_stop)) = snapshot else {
                continue;
            };
            if launcher == "mock" || intentional_stop || !engine::launch_generation_is_current(generation) {
                continue;
            }
            if engine::process_alive(pid) {
                continue;
            }
            // The tree is gone while this window still holds its record. Take the slot: closing
            // the dead job handle is one kernel call and frees nothing the OS has not already
            // freed, but it keeps the `Running` contract honest - one engine, one owner.
            let taken = {
                let mut slot = state.engine_running.lock().unwrap_or_else(|p| p.into_inner());
                slot.take()
            };
            if taken.is_none() {
                // Another door took it first (a manual restart or stop). Nothing to report.
                continue;
            }
            // The mode the tree was in: the sidecar names the weights this tree carried - empty for
            // the weightless service. A crash restores the SAME mode, so a death never silently
            // demotes a loaded engine to standby while a person is mid-conversation, and a service
            // that dies comes back as a service rather than paging weights nobody asked for.
            let restore_model = taken
                .as_ref()
                .and_then(|r| std::fs::read_to_string(&r.config_path).ok())
                .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                .and_then(|c| c["model"].as_str().map(String::from))
                .filter(|m| !m.trim().is_empty() && Path::new(m).is_file());
            state.mark_engine_down();
            // The reason is read from the child's own log, never invented.
            let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
            let exit = engine::process_exit_code(pid);
            let note = engine::death_note(&log_text, exit, pid);
            engine::record_death_in_log(&log_path, &note);
            {
                let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                status.phase = "Stopped";
                status.pid = pid;
                status.note = format!("The engine process (pid {pid}) is gone. {note}");
            }
            eprintln!("[unstrata_v2] engine supervisor: the tree (pid {pid}) is gone; {note}");
            // A death shortly after its own raise is a fast death: the config, not the clock, is
            // the suspect. Three of those in a row pause the auto-restart with a plain sentence.
            let uptime = now_ms().saturating_sub(started_at_ms);
            if uptime < FAST_DEATH_WINDOW_MS {
                fast_deaths = fast_deaths.saturating_add(1);
            } else {
                fast_deaths = 0;
            }
            let lifecycle = engine::lifecycle_flags(&state.exe_dir, &state.data_dir);
            if !lifecycle.auto_start {
                let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                status.note = format!(
                    "{}\nAuto-start is off, so nothing will raise it by itself. Press Load model to bring it back.",
                    status.note
                );
                continue;
            }
            if fast_deaths >= FAST_DEATH_LIMIT {
                let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                status.note = format!(
                    "{}\nThe engine died {} times in a row within {} s of each raise, so the auto-restart is paused. Check the engine log, then press Load model to try again.",
                    status.note, fast_deaths, FAST_DEATH_WINDOW_MS / 1000
                );
                continue;
            }
            match engine::restart_with_model(state.exe_dir.clone(), state.data_dir.clone(), taken, restore_model.clone()).await {
                Ok((running, _, _)) => {
                    let payload = adopt_running(&state, running);
                    if payload["launchCancelled"].as_bool() == Some(true) {
                        continue;
                    }
                    let fresh_pid = payload["pid"].as_u64().unwrap_or(0) as u32;
                    let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                    status.phase = "Starting";
                    status.note = format!(
                        "The engine died unexpectedly and is being raised again on {} (pid {fresh_pid}).",
                        engine::engine_port()
                    );
                    eprintln!("[unstrata_v2] engine supervisor: re-raised the engine (pid {fresh_pid}) after the unexpected death");
                }
                Err(reason) => {
                    let mut status = state.engine_status.lock().unwrap_or_else(|p| p.into_inner());
                    let missing = engine::raise_error_code(&state.exe_dir, &state.data_dir, None) == engine::CODE_ENGINE_MISSING;
                    status.phase = if missing { "Missing" } else { "Failed" };
                    status.note = if missing {
                        format!("llama-server is not installed on this disk, so the engine could not be raised again.\n{reason}")
                    } else {
                        format!("The engine died and could not be raised again.\n{reason}")
                    };
                    eprintln!("[unstrata_v2] engine supervisor: the re-raise failed: {reason}");
                }
            }
        }
    });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PollProbeState {
    Unknown,
    Ready,
    Unsupported,
}

/// Per-launch polling memory. Static metadata is fetched once; loading and unsupported endpoints
/// have distinct retry policies, and a cold-to-hot health transition starts a fresh metadata pass.
struct EnginePollPolicy {
    generation: u64,
    target_base_url: String,
    external: bool,
    healthy: bool,
    loading: bool,
    props: PollProbeState,
    config: PollProbeState,
    metrics: PollProbeState,
    slots: PollProbeState,
}

impl EnginePollPolicy {
    fn new(generation: u64, target_base_url: &str, external: bool) -> Self {
        Self {
            generation,
            target_base_url: target_base_url.to_string(),
            external,
            healthy: false,
            loading: false,
            props: PollProbeState::Unknown,
            config: PollProbeState::Unknown,
            metrics: PollProbeState::Unknown,
            slots: PollProbeState::Unknown,
        }
    }

    /// A new generation, endpoint, or backend mode starts a new polling cache. In particular, a
    /// 404 disable from one external provider must never disable metrics on the next provider.
    fn sync_target(&mut self, generation: u64, target_base_url: &str, external: bool) -> bool {
        if self.generation != generation
            || self.target_base_url.as_str() != target_base_url
            || self.external != external
        {
            *self = Self::new(generation, target_base_url, external);
            true
        } else {
            false
        }
    }

    fn note_health(&mut self, healthy: bool) -> bool {
        let reset = healthy && !self.healthy;
        if reset {
            self.props = PollProbeState::Unknown;
            self.config = PollProbeState::Unknown;
            self.metrics = PollProbeState::Unknown;
            self.slots = PollProbeState::Unknown;
            self.loading = false;
        }
        self.healthy = healthy;
        reset
    }

    fn note_status(&mut self, path: &str, status: u16) {
        let state = match path {
            "/props" => &mut self.props,
            "/config" => &mut self.config,
            "/metrics" => &mut self.metrics,
            "/slots" => &mut self.slots,
            _ => return,
        };
        if (200..300).contains(&status) {
            *state = PollProbeState::Ready;
            self.loading = false;
        } else if status == 503 {
            *state = PollProbeState::Unknown;
            self.loading = true;
        } else if status == 404 || status == 405 {
            *state = PollProbeState::Unsupported;
            self.loading = false;
        } else {
            self.loading = false;
        }
    }

    fn metadata_needed(&self, path: &str) -> bool {
        let state = match path {
            "/props" => self.props,
            "/config" => self.config,
            _ => return false,
        };
        state == PollProbeState::Unknown
    }

    fn metrics_needed(&self) -> bool {
        self.metrics != PollProbeState::Unsupported
    }

    fn slots_needed(&self) -> bool {
        self.slots != PollProbeState::Unsupported
    }

    fn delay_ms(&self) -> u64 {
        if self.loading { 3_000 } else { 1_500 }
    }
}

static LOOPBACK_PROBE_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));
static LOOPBACK_HEALTH_DEATH_LOCK: std::sync::LazyLock<tokio::sync::Mutex<()>> =
    std::sync::LazyLock::new(|| tokio::sync::Mutex::new(()));

pub(crate) fn try_loopback_probe_guard() -> Option<tokio::sync::MutexGuard<'static, ()>> {
    LOOPBACK_PROBE_LOCK.try_lock().ok()
}

/// Crash detection must not be starved by the metrics/metadata poller or a UI metrics proxy.
/// This guard has the same RAII release semantics as the shared probe guard, but its own lock.
pub(crate) fn try_health_death_probe_guard() -> Option<tokio::sync::MutexGuard<'static, ()>> {
    LOOPBACK_HEALTH_DEATH_LOCK.try_lock().ok()
}

/// A headless listener owns its connection tasks so shutdown can stop accepts and then join them.
/// No engine supervisor, metrics poller, Tauri runtime or auto-raise task is started here.
pub struct HeadlessServer {
    task: tokio::task::JoinHandle<()>,
    local_addr: std::net::SocketAddr,
}

impl HeadlessServer {
    pub fn local_addr(&self) -> std::net::SocketAddr {
        self.local_addr
    }

    pub async fn wait(self) {
        let _ = self.task.await;
    }
}

pub async fn serve_headless(
    host: &str,
    port: u16,
    ui_root: PathBuf,
    state: Arc<AppState>,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) -> Result<HeadlessServer, String> {
    init_external_base(&state);
    let listener = bind_headless(host, port).await?;
    let local_addr = listener.local_addr().map_err(|err| err.to_string())?;
    let bound_port = local_addr.port();
    let ui = Arc::new(ui_root);
    let task = tokio::spawn(async move {
        let mut connections = tokio::task::JoinSet::new();
        loop {
            if *shutdown.borrow() {
                break;
            }
            tokio::select! {
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        break;
                    }
                }
                accepted = listener.accept() => {
                    match accepted {
                        Ok((socket, _)) => {
                            let ui = ui.clone();
                            let state = state.clone();
                            let mut connection_shutdown = shutdown.clone();
                            connections.spawn(async move {
                                let io = TokioIo::new(socket);
                                let service = service_fn(move |req| {
                                    let ui = ui.clone();
                                    let state = state.clone();
                                    async move {
                                        let mut req = req;
                                        req.extensions_mut().insert(ListenerPort(bound_port));
                                        match guarded(req, ui, state).await {
                                            Ok(resp) => Ok::<_, ApiError>(resp),
                                            Err(_) => Ok::<_, ApiError>(handler_panicked()),
                                        }
                                    }
                                });
                                let connection = http1::Builder::new()
                                    .serve_connection(io, service)
                                    .with_upgrades();
                                tokio::pin!(connection);
                                loop {
                                    tokio::select! {
                                        result = connection.as_mut() => {
                                            if let Err(err) = result {
                                                eprintln!("[unstrata_v2] headless connection closed: {err}");
                                            }
                                            return;
                                        }
                                        changed = connection_shutdown.changed() => {
                                            if changed.is_err() || *connection_shutdown.borrow() {
                                                // Disable keep-alive before joining the connection task.
                                                // Hyper then closes an idle HTTP/1.1 socket instead of
                                                // leaving it parked until the outer shutdown timeout.
                                                connection.as_mut().graceful_shutdown();
                                                if let Err(err) = connection.as_mut().await {
                                                    eprintln!("[unstrata_v2] headless connection drained: {err}");
                                                }
                                                return;
                                            }
                                        }
                                    }
                                }
                            });
                        }
                        Err(_) => break,
                    }
                }
            }
        }
        drop(listener);
        while connections.join_next().await.is_some() {}
    });
    Ok(HeadlessServer { task, local_addr })
}

pub async fn serve(port: u16, ui_root: PathBuf, state: Arc<AppState>) -> Result<u16, String> {
    // Cold start: the backend choice only survives a restart on disk, so the saved external
    // endpoint is put back into memory before the first request can arrive. Without this the host
    // would answer embedded after a reboot even though the person chose an external provider.
    init_external_base(&state);
    // The audit trail runs on its own blocking thread. A request pushes a masked line into a bounded
    // channel with try_send and returns; a full queue drops the line instead of growing without limit,
    // and nothing in a reply path ever waits for the disk. The `data/logs` folder is created by the
    // writer rather than by startup, so a missing folder cannot fail the app.
    let (audit_tx, audit_rx) = tokio::sync::mpsc::channel::<String>(audit::AUDIT_QUEUE_CAPACITY);
    state.audit.attach(audit_tx);
    let trail = audit::audit_path(&state.data_dir);
    let done = state.audit.done();
    tokio::task::spawn_blocking(move || audit::writer_loop(audit_rx, trail, done));
    let boot_detail = serde_json::json!({ "port": port, "ui": ui_root.display().to_string() });
    state.audit.record("boot", &boot_detail, now_ms());
    let listener = bind_ui_port(port).await?;
    let bound = listener.local_addr().map_err(|e| e.to_string())?.port();
    // A census the kernel refused is written to the log. "Nothing listens on this port" must never be
    // claimed on a census that read nothing, so the refusal itself is what the operator sees.
    for note in bind_census_notes() {
        state.audit.record("boot", &serde_json::json!({ "census": note }), now_ms());
    }
    let ui = Arc::new(ui_root);

    // The engine watchdog stands up with the server: from this moment a tree that dies on its own
    // is noticed within two seconds, written into the engine log, and (with auto-start on) raised
    // again - so the window never sits on a silently dead engine.
    spawn_engine_supervisor(state.clone());

    // The engine's own numbers, sampled every 1.5 s while the engine the host points at answers.
    // Only two things in the Monitor come from the engine: the token rates and the expert/layer set
    // it holds in memory. When nothing answers the sample is cleared, so the screen shows nothing
    // rather than a stale number - and the hardware block keeps being read from NVML and Win32
    // regardless.
    let poll_state = state.clone();
    tokio::spawn(async move {
        // One line per change, not one line per poll: a healthy engine that does not serve the
        // path used to print "engine /metrics answered 404" every 1.5 s forever.
        let initial_target = engine_root();
        let mut policy = EnginePollPolicy::new(engine::load_generation(), &initial_target, external_mode());
        let mut last_report = String::new();
        loop {
            let target_base_url = engine_root();
            let external = external_mode();
            if policy.sync_target(engine::load_generation(), &target_base_url, external) {
                crate::engine::clear_ctx_probe_cache();
                compat::clear_reported_ctx();
                compat::clear_weights_loaded();
                *compat::ENGINE_METRICS.lock().unwrap_or_else(|p| p.into_inner()) = None;
                last_report.clear();
            }
            let alive = engine_answers_for_state(&poll_state).await;
            if policy.note_health(alive) {
                crate::engine::clear_ctx_probe_cache();
            }
            if alive {
                poll_state.mark_engine_up(true);
                if external {
                    // An external provider declares the OpenAI surface only: the model list and the
                    // chat door. The llama.cpp metrics and context-probe routes are not part of its
                    // API, so probing them would spend a request against a third party every 1.5 s,
                    // carry the profile key on every one, and clear the sample we can never replace.
                    // The liveness word above is all this loop owes the provider; the model id
                    // already rode back inside engine_answers().
                    tokio::time::sleep(Duration::from_millis(1500)).await;
                    continue;
                }
                let _probe_guard = match try_loopback_probe_guard() {
                    Some(guard) => guard,
                    None => {
                        tokio::time::sleep(Duration::from_millis(policy.delay_ms())).await;
                        continue;
                    }
                };
                if policy.metrics_needed() {
                let metrics_req = engine::with_local_engine_auth(loopback_probe_client().get(format!("{target_base_url}/metrics")));
                match metrics_req.send().await {
                    Ok(resp) if resp.status().is_success() => {
                        policy.note_status("/metrics", resp.status().as_u16());
                        if let Ok(raw) = crate::net_guards::bounded_io::read_response_capped(resp, 4 * 1024 * 1024).await {
                            if let Ok(value) = serde_json::from_slice::<Value>(&raw) {
                                compat::note_reported_ctx(&value);
                                *compat::ENGINE_METRICS.lock().unwrap_or_else(|p| p.into_inner()) = Some(value);
                            }
                        }
                        let report = String::from("ok");
                        if report != last_report {
                            last_report = report.clone();
                            eprintln!("[unstrata_v2] engine /metrics: ok");
                        }
                    }
                    Ok(resp) => {
                        policy.note_status("/metrics", resp.status().as_u16());
                        // A non-200 from the engine ends this sample; the loop never retries hard.
                        // The host's own weights fact is NOT touched here: this engine build answers
                        // 404 on /metrics because the endpoint is disabled unless --metrics rides the
                        // argv, and a missing monitor sample says nothing about weights that are
                        // resident and serving. Only the cold-port branch below - where the engine
                        // itself is gone - clears the fact.
                        let report = format!("answered {}", resp.status().as_u16());
                        if report != last_report {
                            last_report = report.clone();
                            eprintln!("[unstrata_v2] engine /metrics {report}");
                        }
                        compat::clear_reported_ctx();
                        *compat::ENGINE_METRICS.lock().unwrap_or_else(|p| p.into_inner()) = None;
                    }
                    Err(err) => {
                        policy.note_status("/metrics", 0);
                        // An errored sample request is a monitor gap, not a weights fact: the port
                        // answered the liveness probe a moment ago, and the weights stay stamped
                        // until the port itself goes cold or a teardown door clears them.
                        let report = format!("unreachable: {err}");
                        if report != last_report {
                            last_report = report.clone();
                            eprintln!("[unstrata_v2] engine /metrics {report}");
                        }
                        compat::clear_reported_ctx();
                        *compat::ENGINE_METRICS.lock().unwrap_or_else(|p| p.into_inner()) = None;
                    }
                }
                }

                // Static launch metadata is fetched once per healthy generation. A 503 remains
                // retryable with a gentle delay; 404/405 is a permanent refusal for this launch.
                for path in ["/props", "/config"] {
                    if !policy.metadata_needed(path) {
                        continue;
                    }
                    let url = format!("{target_base_url}{path}");
                    if crate::engine::ctx_probe_refused(&url) {
                        policy.note_status(path, 404);
                        continue;
                    }
                    let probe_req = engine::with_local_engine_auth(loopback_probe_client().get(url.as_str()));
                    match probe_req.send().await {
                        Ok(props) => {
                            let status = props.status().as_u16();
                            policy.note_status(path, status);
                            if status == 200 {
                                if let Ok(raw) = crate::net_guards::bounded_io::read_response_capped(props, 4 * 1024 * 1024).await {
                                    if let Ok(value) = serde_json::from_slice::<Value>(&raw) {
                                        compat::note_reported_ctx(&value);
                                        compat::note_weights_loaded(&value);
                                    }
                                }
                            } else {
                                crate::engine::note_ctx_probe_refusal(&url, status);
                            }
                        }
                        Err(_) => policy.note_status(path, 0),
                    }
                }

                // The shipped UI does not consume /slots during an active turn. Keep liveness and
                // metrics alive, but suspend this expensive probe until the stream guard drains.
                if active_stream_count() == 0 && policy.slots_needed() {
                    let url = format!("{target_base_url}/slots");
                    let probe_req = engine::with_local_engine_auth(loopback_probe_client().get(url.as_str()));
                    match probe_req.send().await {
                        Ok(props) => {
                            let status = props.status().as_u16();
                            policy.note_status("/slots", status);
                            if status == 200 {
                                if let Ok(raw) = crate::net_guards::bounded_io::read_response_capped(props, 4 * 1024 * 1024).await {
                                    if let Ok(value) = serde_json::from_slice::<Value>(&raw) {
                                        compat::note_reported_ctx(&value);
                                        compat::note_weights_loaded(&value);
                                    }
                                }
                            } else {
                                crate::engine::note_ctx_probe_refusal(&url, status);
                            }
                        }
                        Err(_) => policy.note_status("/slots", 0),
                    }
                }
            } else {
                // The port is cold: nothing is measured, and the engine is not up.
                poll_state.mark_engine_up(false);
                compat::clear_reported_ctx();
                compat::clear_weights_loaded();
                *compat::ENGINE_METRICS.lock().unwrap_or_else(|p| p.into_inner()) = None;
            }
            tokio::time::sleep(Duration::from_millis(policy.delay_ms())).await;
        }
    });

    tokio::spawn(async move {
        // A kernel that refuses the same handle every round must not spin a core at full speed:
        // consecutive refusals get a capped backoff (1 ms doubling to one second), and one line says
        // why, so the operator sees the port is fighting instead of watching the fan max out.
        let mut refusals = 0_u32;
        loop {
            match listener.accept().await {
                Ok((socket, _)) => {
                    refusals = 0;
                    let ui = ui.clone();
                    let state = state.clone();
                    tokio::spawn(async move {
                        let io = TokioIo::new(socket);
                        let service = service_fn(move |req| {
                            let ui = ui.clone();
                            let state = state.clone();
                            // A panic inside one request ends that request only. The server, the window
                            // and the engine state stay alive; the UI then shows Offline/Stopped rather
                            // than the process dying next to a foreign one.
                            async move {
                                match guarded(req, ui, state).await {
                                    Ok(resp) => Ok::<_, ApiError>(resp),
                                    Err(_) => Ok::<_, ApiError>(handler_panicked()),
                                }
                            }
                        });
                        if let Err(err) = http1::Builder::new().serve_connection(io, service).with_upgrades().await {
                            // A client hanging up (EventSource reload, a closed window) is a normal
                            // disconnect. It is logged and never turns into an exit.
                            eprintln!("[unstrata_v2] connection closed: {err}");
                        }
                    });
                }
                Err(reason) => {
                    if refusals < u32::MAX {
                        refusals += 1;
                    }
                    if refusals == 1 || refusals == 64 {
                        eprintln!("[unstrata_v2] the listener refused: {reason}; backing off instead of spinning");
                    }
                    let step_ms = (1_u64 << refusals.min(10)).min(1000);
                    tokio::time::sleep(Duration::from_millis(step_ms)).await;
                }
            }
        }
    });

    Ok(bound)
}

#[cfg(test)]
mod pass4b_tests {
    use super::*;
    use hyper::body::Body as _;

    #[test]
    fn loopback_clients_are_shared_and_keep_separate_budgets() {
        assert!(std::ptr::eq(loopback_probe_client(), loopback_probe_client()));
        assert!(std::ptr::eq(loopback_slot_client(), loopback_slot_client()));
        assert!(std::ptr::eq(loopback_stream_client(), loopback_stream_client()));
        assert!(!std::ptr::eq(loopback_probe_client(), loopback_slot_client()));
        assert!(!std::ptr::eq(loopback_slot_client(), loopback_stream_client()));
        assert!(LOOPBACK_PROBE_TIMEOUT >= Duration::from_secs(2));
        assert!(LOOPBACK_PROBE_TIMEOUT <= Duration::from_secs(3));
        assert_eq!(LOOPBACK_SLOT_TIMEOUT, Duration::from_secs(60));
        assert!(LOOPBACK_STREAM_CONNECT_TIMEOUT >= Duration::from_secs(5));
        // The external/shared clients remain the proxy-aware pool; no loopback client replaces them.
        assert!(std::ptr::eq(client(), &shared_clients().0));
        assert!(std::ptr::eq(buffered_client(), &shared_clients().1));
    }

    #[test]
    fn polling_policy_resets_on_health_generation_target_or_mode_transitions() {
        let local = "http://127.0.0.1:8080";
        let mut policy = EnginePollPolicy::new(1, local, false);
        policy.note_health(false);
        policy.note_health(true);
        policy.note_status("/props", 200);
        policy.note_status("/config", 200);
        assert!(!policy.metadata_needed("/props"));
        assert!(!policy.metadata_needed("/config"));
        policy.note_status("/metrics", 404);
        assert!(!policy.metrics_needed());
        policy.note_status("/props", 503);
        assert!(policy.metadata_needed("/props"));
        assert_eq!(policy.delay_ms(), 3_000);

        policy.note_health(false);
        policy.note_health(true);
        assert!(policy.metadata_needed("/props"));
        assert!(policy.metadata_needed("/config"));
        assert!(policy.metrics_needed());
        assert_eq!(policy.delay_ms(), 1_500);
        assert!(policy.sync_target(2, local, false));
        assert!(policy.metadata_needed("/props"));
        assert!(policy.metadata_needed("/config"));
        assert!(policy.metrics_needed());
        assert!(policy.slots_needed());

        policy.note_status("/metrics", 404);
        assert!(!policy.metrics_needed());
        assert!(policy.sync_target(2, "http://external-one/v1", true));
        assert!(policy.metrics_needed());
        assert!(policy.metadata_needed("/props"));
        policy.note_status("/props", 200);
        assert!(!policy.metadata_needed("/props"));
        assert!(policy.sync_target(2, "http://external-one/v1", false));
        assert!(policy.metadata_needed("/props"));
        assert!(!policy.sync_target(2, "http://external-one/v1", false));
    }

    #[test]
    fn health_death_guard_is_independent_and_released_by_drop() {
        let probe = try_loopback_probe_guard().expect("the shared probe guard starts free");
        let death = try_health_death_probe_guard().expect("crash detection has its own guard");
        assert!(try_loopback_probe_guard().is_none());
        assert!(try_health_death_probe_guard().is_none());
        drop(death);
        assert!(try_health_death_probe_guard().is_some());
        drop(probe);
        assert!(try_loopback_probe_guard().is_some());
    }

    #[test]
    fn active_stream_guard_covers_body_polls_eof_drop_and_unwind() {
        let before = active_stream_count();
        let body = ActiveStreamBody::new(
            BufBody::new(Bytes::from_static(b"x")),
            ActiveStreamGuard::new(),
        );
        assert_eq!(active_stream_count(), before + 1);
        let mut body = Box::pin(body);
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(body.as_mut().poll_frame(&mut cx), Poll::Ready(Some(Ok(_)))));
        assert_eq!(active_stream_count(), before + 1, "a body chunk must not release the guard");
        assert!(matches!(body.as_mut().poll_frame(&mut cx), Poll::Ready(None)));
        assert_eq!(active_stream_count(), before, "EOF must release the guard");

        {
            let _body = ActiveStreamBody::new(BufBody::new(Bytes::new()), ActiveStreamGuard::new());
            assert_eq!(active_stream_count(), before + 1);
        }
        assert_eq!(active_stream_count(), before, "early client drop must release the guard");

        let unwound = std::panic::catch_unwind(|| {
            let _guard = ActiveStreamGuard::new();
            assert_eq!(active_stream_count(), before + 1);
            panic!("intentional unwind");
        });
        assert!(unwound.is_err());
        assert_eq!(active_stream_count(), before, "unwind must release the guard");
        {
            let _detached = ActiveStreamGuard::new_detached();
            assert_eq!(active_stream_count(), before + 1, "raw detached guard is accounted");
        }
        assert_eq!(active_stream_count(), before, "detached guard releases on drop");
    }

    #[test]
    fn pack_bench_routes_use_the_existing_guard_and_token_gate() {
        assert!(guarded_route("/api/packs/bench"));
        assert!(request_requires_boot_token("GET", "/api/packs/bench"));
        assert!(request_requires_boot_token("POST", "/api/packs/bench"));
        assert!(ADVERTISED_ROUTES.iter().any(|route| route.starts_with("/api/packs/bench")));
    }

    #[test]
    fn batch2a2_pack_bench_post_is_denied_in_plan_mode() {
        assert_eq!(
            crate::api::tools::plan_mode_route_policy("POST", "/api/packs/bench"),
            crate::api::tools::PlanRoutePolicy::DenyRefused
        );
    }

    fn admin_headers(origin: Option<&str>, token: Option<&str>) -> hyper::HeaderMap {
        let mut headers = hyper::HeaderMap::new();
        headers.insert(
            "host",
            HeaderValue::from_str(&format!("127.0.0.1:{}", crate::api_port())).expect("loopback host header"),
        );
        if let Some(origin) = origin {
            headers.insert("origin", HeaderValue::from_str(origin).expect("origin header"));
        }
        if let Some(token) = token {
            headers.insert("x-unstrata-token", HeaderValue::from_str(token).expect("token header"));
        }
        headers
    }

    #[test]
    fn prefs_alias_has_the_same_auth_and_host_gates() {
        let port = crate::api_port();
        let token = "offline-test-token";
        for method in ["GET", "POST"] {
            for path in ["/api/ui/settings", "/api/prefs"] {
                assert!(request_requires_boot_token(method, path));
                let foreign = admin_headers(Some("https://foreign.invalid"), Some(token));
                let decision = request_auth_decision(method, path, &foreign, token, port)
                    .expect("a foreign Origin is refused on both preference paths");
                assert!(decision.origin_blocked);
                let missing = admin_headers(None, None);
                let decision = request_auth_decision(method, path, &missing, token, port)
                    .expect("a missing boot token is refused on both preference paths");
                assert!(decision.token_blocked);
                let valid = admin_headers(Some(&format!("http://127.0.0.1:{port}")), Some(token));
                assert!(request_auth_decision(method, path, &valid, token, port).is_none());
                let host_only = admin_headers(None, Some(token));
                assert!(origin_guard_ok_for_port(&host_only, port));
                let mut missing_host = host_only;
                missing_host.remove("host");
                assert!(!origin_guard_ok_for_port(&missing_host, port));
            }
        }
        assert!(host_matches_bound_port(&format!("127.0.0.1:{port}"), port));
        assert!(!host_matches_bound_port("127.0.0.1:1", port));
    }

    #[test]
    fn admin_shutdown_uses_the_existing_gates_and_gui_conflict() {
        assert!(guarded_route("/admin/shutdown"));
        assert!(request_requires_boot_token("POST", "/admin/shutdown"));
        assert!(ADVERTISED_ROUTES.iter().any(|route| route.starts_with("/admin/shutdown")));
        let mut state = AppState::new(PathBuf::from("C:\\unstrata-test"), PathBuf::from("C:\\unstrata-test-data"));
        state.boot_token = String::from("offline-test-token");
        let authenticated = admin_headers(Some("tauri://localhost"), Some("offline-test-token"));
        assert!(request_auth_decision("POST", "/admin/shutdown", &authenticated, &state.boot_token, crate::api_port()).is_none());
        assert_eq!(admin_shutdown(&state).status(), StatusCode::CONFLICT);
    }

    #[test]
    fn admin_shutdown_auth_refusals_do_not_trigger_and_headless_watch_is_idempotent() {
        let (sender, receiver) = tokio::sync::watch::channel(false);
        let mut state = AppState::new(PathBuf::from("C:\\unstrata-test"), PathBuf::from("C:\\unstrata-test-data"));
        state.boot_token = String::from("offline-test-token");
        state.headless_shutdown = Some(sender);

        let unauthenticated = admin_headers(None, None);
        let decision = request_auth_decision("POST", "/admin/shutdown", &unauthenticated, &state.boot_token, crate::api_port())
            .expect("missing token is refused");
        assert!(decision.token_blocked);
        assert_eq!(auth_refusal_response(&decision).status(), StatusCode::FORBIDDEN);
        assert!(!*receiver.borrow());

        let wrong_token = admin_headers(None, Some("wrong-token"));
        let decision = request_auth_decision("POST", "/admin/shutdown", &wrong_token, &state.boot_token, crate::api_port())
            .expect("wrong token is refused");
        assert_eq!(auth_refusal_response(&decision).status(), StatusCode::UNAUTHORIZED);
        assert!(!*receiver.borrow());

        let foreign = admin_headers(Some("https://foreign.invalid"), Some("offline-test-token"));
        let decision = request_auth_decision("POST", "/admin/shutdown", &foreign, &state.boot_token, crate::api_port())
            .expect("foreign Origin is refused");
        assert!(decision.origin_blocked);
        assert_eq!(auth_refusal_response(&decision).status(), StatusCode::FORBIDDEN);
        assert!(!*receiver.borrow());

        // A non-browser loopback CLI has no Origin header at all. A valid token is sufficient;
        // the browser Origin firewall must not turn that request into a 403.
        let cli = admin_headers(None, Some("offline-test-token"));
        assert!(request_auth_decision("POST", "/admin/shutdown", &cli, &state.boot_token, crate::api_port()).is_none());
        assert_eq!(admin_shutdown(&state).status(), StatusCode::ACCEPTED);
        assert_eq!(admin_shutdown(&state).status(), StatusCode::ACCEPTED);
        assert!(*receiver.borrow());
    }

    #[test]
    fn headless_ipv6_loopback_names_are_consistent() {
        let port = crate::api_port();
        let origin = admin_headers(Some(&format!("http://[::1]:{port}")), Some("offline-test-token"));
        assert!(origin_guard_ok_for_port(&origin, port));
        assert!(host_matches_bound_port(&format!("[::1]:{port}"), port));
        assert!(host_matches_bound_port("[::1]", 80));
        assert!(!host_matches_bound_port(&format!("[::1]:{}", port.wrapping_add(1)), port));
    }

    #[tokio::test]
    async fn headless_idle_keep_alive_drains_on_shutdown() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // serve_headless restores the process-wide backend during startup. Keep the same guard
        // used by external-base tests so this cannot clear another test's in-flight target.
        let _external_base_guard = crate::api::tests::lock_external_base_test();
        let data_dir = std::env::temp_dir().join(format!("unstrata-pass7a-drain-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data_dir);
        std::fs::create_dir_all(&data_dir).expect("temporary data directory");
        let mut state = AppState::new(PathBuf::from("C:\\unstrata-test"), data_dir.clone());
        state.boot_token = String::from("offline-test-token");
        let (sender, receiver) = tokio::sync::watch::channel(false);
        let server = serve_headless(
            "127.0.0.1",
            0,
            PathBuf::from("C:\\unstrata-test-ui"),
            Arc::new(state),
            receiver,
        )
        .await
        .expect("ephemeral headless listener");
        let port = server.local_addr().port();
        let mut stream = tokio::net::TcpStream::connect(std::net::SocketAddr::from(([127, 0, 0, 1], port)))
            .await
            .expect("loopback client connects");
        stream
            .write_all(
                format!("GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: keep-alive\r\n\r\n")
                    .as_bytes(),
            )
            .await
            .expect("keep-alive request is written");
        let mut response = [0u8; 2048];
        let read = tokio::time::timeout(Duration::from_millis(500), stream.read(&mut response))
            .await
            .expect("health response arrives")
            .expect("health response is readable");
        assert!(read > 0, "the connection completed a request and became idle");

        let started = std::time::Instant::now();
        sender.send(true).expect("shutdown watch remains alive");
        tokio::time::timeout(Duration::from_secs(1), server.wait())
            .await
            .expect("idle keep-alive connection drains in under one second");
        assert!(started.elapsed() < Duration::from_secs(1));
        drop(stream);
        let _ = std::fs::remove_dir_all(data_dir);
    }
}

#[cfg(test)]
mod pass9b_tests {
    use super::*;

    #[test]
    fn temp_mic_files_are_unique_and_raii_removes_them() {
        let root = std::env::temp_dir().join(format!("unstrata-pass9b-mic-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("temp root");
        let first_root = root.clone();
        let second_root = root.clone();
        let first_thread = std::thread::spawn(move || create_temp_mic(&first_root, b"first").expect("first mic"));
        let second_thread = std::thread::spawn(move || create_temp_mic(&second_root, b"second").expect("second mic"));
        let first = first_thread.join().expect("first thread");
        let second = second_thread.join().expect("second thread");
        let first_path = first.path().to_path_buf();
        let second_path = second.path().to_path_buf();
        assert_ne!(first_path, second_path);
        assert!(first_path.is_file() && second_path.is_file());
        drop(first);
        drop(second);
        assert!(!first_path.exists() && !second_path.exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn tool_capture_reader_enforces_its_byte_cap() {
        let root = std::env::temp_dir().join(format!("unstrata-pass9b-capture-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("temp root");
        let path = root.join("capture.out");
        std::fs::write(&path, vec![b'x'; 128]).expect("capture bytes");
        let exact = read_tool_file_bounded(&path, 128);
        assert!(!exact.contains("capture truncated"));
        let bounded = read_tool_file_bounded(&path, 32);
        assert!(bounded.contains("capture truncated"));
        assert!(bounded.len() <= 32 + "\n...[capture truncated]...".len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn http_chunks_keep_exact_cap_and_overflow_flag() {
        let mut data = Vec::new();
        let mut truncated = false;
        modular_tools::push_bounded_chunk(&mut data, &mut truncated, b"1234", 4);
        assert_eq!(data, b"1234");
        assert!(!truncated);
        modular_tools::push_bounded_chunk(&mut data, &mut truncated, b"5", 4);
        assert_eq!(data, b"1234");
        assert!(truncated);
    }

    #[test]
    fn token_comparison_preserves_length_difference_beyond_u8() {
        let expected = String::from("a");
        let given = format!("a{}", "\0".repeat(256));
        assert!(!token_matches(&given, &expected), "a 256-byte length difference cannot be truncated to zero");
        assert!(token_matches("a", "a"));
        assert!(constant_time_text_eq("", ""), "the general text comparator keeps empty equality");
        assert!(!token_matches("", ""), "the token door still refuses empty tokens");
    }

    #[test]
    fn token_comparison_bounds_long_keys_and_length_differences() {
        let maximum = "a".repeat(TOKEN_COMPARE_MAX_BYTES);
        assert!(constant_time_text_eq(&maximum, &maximum));
        let different = format!("{}b", &maximum[..maximum.len() - 1]);
        assert!(!constant_time_text_eq(&maximum, &different));
        let shorter = "a".repeat(16);
        assert!(!constant_time_text_eq(&maximum, &shorter));
        let too_long = format!("{maximum}a");
        assert!(!constant_time_text_eq(&too_long, &too_long), "over-limit keys fail closed");
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn foreground_execute_reads_back_runner_output() {
        let root = std::env::temp_dir().join(format!("unstrata-pass9b-foreground-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("data")).expect("temp data");
        let state = std::sync::Arc::new(crate::AppState::new(root.clone(), root.join("data")));
        let (value, status) = tools_execute(&state, br#"{"command":"echo pass9b","timeout_sec":1}"#).await;
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["status"].as_str(), Some("ok"), "{value}");
        assert!(value["stdout"].as_str().unwrap_or("").contains("pass9b"), "{value}");
        let _ = std::fs::remove_dir_all(&root);
    }
}

