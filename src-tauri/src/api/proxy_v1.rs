//! Raw loopback /v1 passthrough for external OpenAI and Anthropic clients.
//!
//! This module deliberately does not call the prompt normalizer. The request body is forwarded as
//! received, and the upstream response is not acknowledged until its real headers arrive.

use super::{ApiError, BoxBody, BufBody, Bytes, Frame, SizeHint, boxed, json};
use crate::engine;
use hyper::header::{HeaderName, HeaderValue};
use hyper::{Method, Response, StatusCode, Uri};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::sync::watch;

pub(crate) const DEFAULT_RECOVERY_GRACE: Duration = Duration::from_secs(8);
pub(crate) const DEFAULT_RECOVERY_POLL: Duration = Duration::from_millis(250);

const HOP_BY_HOP: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
];

pub(crate) fn is_dropin_route(method: &str, path: &str) -> bool {
    matches!(
        (method, path),
        ("POST", "/v1/chat/completions")
            | ("POST", "/v1/responses")
            | ("POST", "/v1/messages")
            | ("POST", "/v1/messages/count_tokens")
            | ("GET", "/v1/models")
    )
}

/// Existing GUI and role inference doors use the embedded Slot 0. Admission happens here, before
/// prompt normalization or a role request can touch the engine, and the response body carries the
/// permit through EOF. Raw V1 and these doors therefore exclude each other in both directions.
pub(crate) fn is_gui_inference_route(method: &str, path: &str) -> bool {
    method == "POST"
        && matches!(
            path,
            "/api/chat" | "/api/chat/stream" | "/api/chat/raw" | "/api/roles/ask"
        )
}

fn is_primary_inference(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions" | "/v1/responses" | "/v1/messages"
    )
}

fn proxy_session(body: &Bytes) -> Option<String> {
    let value = serde_json::from_slice::<serde_json::Value>(body).ok()?;
    value
        .get("sessionId")
        .or_else(|| value.get("session_id"))
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

fn secure_eq(left: &str, right: &str) -> bool {
    let left = left.as_bytes();
    let right = right.as_bytes();
    let mut difference = left.len() ^ right.len();
    let length = left.len().max(right.len());
    for index in 0..length {
        let a = left.get(index).copied().unwrap_or(0);
        let b = right.get(index).copied().unwrap_or(0);
        difference |= usize::from(a ^ b);
    }
    difference == 0
}

/// The optional V1 key is supplied by the caller, never read from the environment in this pure
/// helper. Both common client spellings are accepted; no boot token participates in this decision.
pub(crate) fn v1_api_key_allowed(headers: &hyper::HeaderMap, configured: Option<&str>) -> bool {
    let Some(expected) = configured.filter(|key| !key.is_empty()) else {
        return true;
    };
    let bearer = headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "));
    let api_key = headers.get("x-api-key").and_then(|value| value.to_str().ok());
    bearer.is_some_and(|value| secure_eq(value, expected))
        || api_key.is_some_and(|value| secure_eq(value, expected))
}

fn parse_host_authority(host: &str, default_port: u16) -> Option<(String, u16)> {
    if let Some(rest) = host.strip_prefix('[') {
        let close = rest.find(']')?;
        let name = rest[..close].to_ascii_lowercase();
        let after = &rest[close + 1..];
        let port = if after.is_empty() {
            default_port
        } else {
            after.strip_prefix(':')?.parse::<u16>().ok()?
        };
        return Some((name, port));
    }
    let (name, port) = match host.split_once(':') {
        Some((name, port)) => (name, port.parse::<u16>().ok()?),
        None => (host, default_port),
    };
    if name.is_empty() || name.contains(':') {
        return None;
    }
    Some((name.to_ascii_lowercase(), port))
}

fn origin_matches_loopback_host(origin: &str, host: &str, bound_port: u16) -> bool {
    // Origin is serialized without a path. In particular, a trailing slash is not silently accepted
    // as a different spelling of the same origin.
    if origin.ends_with('/') {
        return false;
    }
    let Ok(url) = reqwest::Url::parse(origin) else {
        return false;
    };
    if url.scheme() != "http"
        || url.path() != "/"
        || url.query().is_some()
        || url.fragment().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return false;
    }
    let origin_name = url.host_str().unwrap_or("").trim_matches(['[', ']']).to_ascii_lowercase();
    if !matches!(origin_name.as_str(), "127.0.0.1" | "localhost" | "::1") {
        return false;
    }
    let origin_port = url.port_or_known_default().unwrap_or(0);
    let Some((host_name, host_port)) = parse_host_authority(host, bound_port) else {
        return false;
    };
    origin_name == host_name && origin_port == host_port && host_port == bound_port
}

/// DNS-rebinding and browser-origin gate for the drop-in surface. `/api/*` and `/admin/*` do not
/// call this helper and retain their existing token and Origin rules.
pub(crate) fn security_refusal(
    headers: &hyper::HeaderMap,
    bound_port: u16,
    configured_api_key: Option<&str>,
) -> Option<Response<BoxBody>> {
    let host = match headers.get("host") {
        Some(value) => match value.to_str() {
            Ok(value) => Some(value),
            Err(_) => {
                return Some(json(
                    serde_json::json!({"error": "forbidden", "reason": "invalid loopback Host"}),
                    StatusCode::FORBIDDEN,
                ))
            }
        },
        None => None,
    };
    if let Some(host) = host {
        if !super::host_matches_bound_port(host, bound_port) {
            return Some(json(
                serde_json::json!({"error": "forbidden", "reason": "Host must name this loopback listener"}),
                StatusCode::FORBIDDEN,
            ));
        }
    }
    if let Some(origin) = headers.get("origin") {
        let origin = match origin.to_str() {
            Ok(origin) => origin,
            Err(_) => {
                return Some(json(
                    serde_json::json!({"error": "forbidden", "reason": "invalid Origin"}),
                    StatusCode::FORBIDDEN,
                ))
            }
        };
        let Some(host) = host else {
            return Some(json(
                serde_json::json!({"error": "forbidden", "reason": "Origin requires a loopback Host"}),
                StatusCode::FORBIDDEN,
            ));
        };
        if !origin_matches_loopback_host(origin, host, bound_port) {
            return Some(json(
                serde_json::json!({"error": "forbidden", "reason": "Origin must equal the loopback Host"}),
                StatusCode::FORBIDDEN,
            ));
        }
    }
    if !v1_api_key_allowed(headers, configured_api_key) {
        let mut response = json(
            serde_json::json!({"error": {"message": "invalid V1 API key", "type": "authentication_error"}}),
            StatusCode::UNAUTHORIZED,
        );
        response.headers_mut().insert(
            "www-authenticate",
            HeaderValue::from_static("Bearer"),
        );
        return Some(response);
    }
    None
}

fn connection_header_names(headers: &hyper::HeaderMap) -> std::collections::HashSet<String> {
    let mut names = std::collections::HashSet::new();
    for value in headers.get_all("connection") {
        if let Ok(text) = value.to_str() {
            for name in text.split(',') {
                let name = name.trim().to_ascii_lowercase();
                if !name.is_empty() {
                    names.insert(name);
                }
            }
        }
    }
    names
}

fn request_header_allowed(name: &HeaderName) -> bool {
    let name = name.as_str().to_ascii_lowercase();
    !HOP_BY_HOP.contains(&name.as_str())
        && name != "host"
        && name != "accept-encoding"
        && name != "content-length"
        && name != "authorization"
        && name != "x-api-key"
        && name != "origin"
        && !name.starts_with("x-unstrata-")
}

fn request_header_allowed_with_connection(
    name: &HeaderName,
    connection: &std::collections::HashSet<String>,
) -> bool {
    request_header_allowed(name) && !connection.contains(name.as_str())
}

fn response_header_allowed(
    name: &HeaderName,
    value: &HeaderValue,
    streaming: bool,
    exact_len: Option<usize>,
) -> bool {
    let name = name.as_str().to_ascii_lowercase();
    if HOP_BY_HOP.contains(&name.as_str())
        || name == "accept-encoding"
        || name.starts_with("x-unstrata-")
    {
        return false;
    }
    if name == "content-length" {
        let announced = value.to_str().ok().and_then(|text| text.parse::<usize>().ok());
        return !streaming && exact_len.is_some_and(|length| announced == Some(length));
    }
    true
}

fn response_header_allowed_with_connection(
    name: &HeaderName,
    value: &HeaderValue,
    streaming: bool,
    exact_len: Option<usize>,
    connection: &std::collections::HashSet<String>,
) -> bool {
    response_header_allowed(name, value, streaming, exact_len) && !connection.contains(name.as_str())
}

fn valid_upstream_base(base: &str) -> bool {
    let Ok(url) = reqwest::Url::parse(base) else {
        return false;
    };
    if url.scheme() != "http"
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return false;
    }
    matches!(
        url.host_str().unwrap_or("").trim_matches(['[', ']']),
        "127.0.0.1" | "localhost" | "::1"
    )
}

fn upstream_url(base: &str, uri: &Uri) -> String {
    let suffix = uri
        .path_and_query()
        .map(|value| value.as_str())
        .unwrap_or(uri.path());
    format!("{}{}", base.trim_end_matches('/'), suffix)
}

fn connect_error() -> Response<BoxBody> {
    json(
        serde_json::json!({
            "error": {"message": "the embedded engine is unreachable", "type": "server_error"},
            "message": "the embedded engine is unreachable"
        }),
        StatusCode::SERVICE_UNAVAILABLE,
    )
}

pub(crate) fn slot_busy_response() -> Response<BoxBody> {
    let mut response = json(
        serde_json::json!({
            "error": {"message": "slot 0 is busy or recovering", "type": "server_error", "code": "slot0_busy"},
            "message": "slot 0 is busy or recovering"
        }),
        StatusCode::SERVICE_UNAVAILABLE,
    );
    response
        .headers_mut()
        .insert("retry-after", HeaderValue::from_static("2"));
    response
}

pub type RestartHook = Arc<
    dyn Fn() -> Pin<Box<dyn Future<Output = Result<(), String>> + Send>> + Send + Sync,
>;
pub type GenerationHook = Arc<dyn Fn() -> u64 + Send + Sync>;
pub type LogHook = Arc<dyn Fn(String) + Send + Sync>;

#[derive(Clone)]
pub(crate) struct RecoveryConfig {
    pub(crate) upstream_base: String,
    pub(crate) grace: Duration,
    pub(crate) poll_interval: Duration,
    pub(crate) shutdown: Option<watch::Receiver<bool>>,
    pub(crate) restart: Option<RestartHook>,
    pub(crate) bump_generation: Option<GenerationHook>,
    pub(crate) log: Option<LogHook>,
    pub(crate) response_timeout: Option<Duration>,
    pub(crate) stream_idle_timeout: Option<Duration>,
    pub(crate) abort_state: Option<Arc<crate::AppState>>,
}

#[derive(Clone)]
struct ProxyCancel {
    state: Arc<crate::AppState>,
    ticket: crate::StreamTicket,
    cut_rx: watch::Receiver<u64>,
}

impl RecoveryConfig {
    pub(crate) fn new(upstream_base: String) -> Self {
        Self {
            upstream_base,
            grace: DEFAULT_RECOVERY_GRACE,
            poll_interval: DEFAULT_RECOVERY_POLL,
            shutdown: None,
            restart: None,
            bump_generation: None,
            log: None,
            response_timeout: Some(Duration::from_secs(crate::compat::DEFAULT_RESPONSE_TIMEOUT_SEC)),
            stream_idle_timeout: Some(Duration::from_secs(crate::compat::DEFAULT_STREAM_IDLE_TIMEOUT_SEC)),
            abort_state: None,
        }
    }
}

/// Slot 0 ownership is transferred to the recovery task before the synchronous Drop returns. The
/// recovery permit therefore excludes new primary requests without blocking inside Drop.
pub(crate) struct UpstreamCancelGuard {
    armed: bool,
    slot: Option<engine::ProxySlot0Permit>,
    abort: Option<tokio::task::AbortHandle>,
    recovery: RecoveryConfig,
    active: Option<super::ActiveStreamGuard>,
}

impl UpstreamCancelGuard {
    fn new(
        slot: engine::ProxySlot0Permit,
        abort: tokio::task::AbortHandle,
        recovery: RecoveryConfig,
    ) -> Self {
        Self {
            armed: true,
            slot: Some(slot),
            abort: Some(abort),
            recovery,
            active: Some(super::ActiveStreamGuard::new_detached()),
        }
    }

    /// Normal EOF and a completely buffered response disarm without any /slots poll or restart.
    pub(crate) fn disarm(mut self) {
        self.armed = false;
        self.abort.take();
        self.slot.take();
    }
}

impl Drop for UpstreamCancelGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        // Release the accounting permit before spawning recovery. In particular, restart code must
        // never observe this request's own stream as still active and wait on itself.
        self.active.take();
        if let Some(abort) = self.abort.take() {
            abort.abort();
        }
        let Some(slot) = self.slot.take() else {
            return;
        };
        let recovery_permit = slot.into_recovery();
        let config = self.recovery.clone();
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                let _permit = recovery_permit;
                recover_slot0(config).await;
            });
        } else {
            // Request handlers always run in Tokio. This fallback keeps a stray synchronous Drop
            // from panicking; it simply releases the recovery permit without doing network I/O.
            drop(recovery_permit);
        }
    }
}

type UpstreamStream = super::UpstreamStream;

/// The same guard moves into this body on the headers handoff. Dropping the body drops the upstream
/// stream first, closing the socket, and only then arms the recovery path.
pub(crate) struct ProxyUpstreamBody {
    inner: Option<UpstreamStream>,
    guard: Option<UpstreamCancelGuard>,
    state: Option<Arc<crate::AppState>>,
    ticket: Option<crate::StreamTicket>,
}

impl ProxyUpstreamBody {
    fn new(
        stream: UpstreamStream,
        guard: Option<UpstreamCancelGuard>,
        state: Option<Arc<crate::AppState>>,
        ticket: Option<crate::StreamTicket>,
    ) -> Self {
        Self {
            inner: Some(stream),
            guard,
            state,
            ticket,
        }
    }

    fn cut(&mut self) -> bool {
        let Some(state) = self.state.clone() else { return false; };
        let Some(ticket) = self.ticket.clone() else { return false; };
        if !state.stream_cut(&ticket) {
            return false;
        }
        if let Some(inner) = self.inner.take() {
            super::abort_upstream(inner, &state);
        }
        if let Some(guard) = self.guard.take() {
            guard.disarm();
        }
        true
    }
}

impl hyper::body::Body for ProxyUpstreamBody {
    type Data = Bytes;
    type Error = ApiError;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, ApiError>>> {
        let this = self.get_mut();
        if this.cut() {
            return Poll::Ready(Some(Err(ApiError(String::from("upstream stopped")))));
        }
        let Some(inner) = this.inner.as_mut() else {
            return Poll::Ready(None);
        };
        match inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(bytes))) => Poll::Ready(Some(Ok(Frame::data(bytes)))),
            Poll::Ready(Some(Err(err))) => {
                let inner = this.inner.take();
                if let Some(state) = this.state.clone() {
                    if let Some(inner) = inner {
                        super::abort_upstream(inner, &state);
                    }
                }
                if let Some(guard) = this.guard.take() {
                    drop(guard);
                }
                Poll::Ready(Some(Err(ApiError(err.to_string()))))
            }
            Poll::Ready(None) => {
                this.inner.take();
                if let Some(guard) = this.guard.take() {
                    guard.disarm();
                }
                Poll::Ready(None)
            }
            Poll::Pending => {
                if let (Some(state), Some(ticket)) = (this.state.clone(), this.ticket.clone()) {
                    if !state.park_stream(&ticket, cx.waker()) && this.cut() {
                        return Poll::Ready(Some(Err(ApiError(String::from("upstream stopped")))));
                    }
                }
                Poll::Pending
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_none()
    }

    fn size_hint(&self) -> SizeHint {
        SizeHint::new()
    }
}

impl Drop for ProxyUpstreamBody {
    fn drop(&mut self) {
        if let (Some(state), Some(ticket)) = (&self.state, &self.ticket) {
            state.unpark_stream(ticket.id);
        }
        if let Some(inner) = self.inner.take() {
            if let Some(state) = self.state.clone() {
                super::abort_upstream(inner, &state);
            }
        }
        self.guard.take();
    }
}

fn build_upstream_response<B>(
    status: StatusCode,
    headers: &hyper::HeaderMap,
    body: B,
    streaming: bool,
    exact_len: Option<usize>,
) -> Response<BoxBody>
where
    B: hyper::body::Body<Data = Bytes, Error = ApiError> + Send + 'static,
{
    let mut builder = Response::builder().status(status);
    let connection = connection_header_names(headers);
    for (name, value) in headers {
        if response_header_allowed_with_connection(name, value, streaming, exact_len, &connection) {
            builder = builder.header(name.clone(), value.clone());
        }
    }
    builder
        .body(boxed(body))
        .unwrap_or_else(|_| super::fallback_error())
}

async fn send_request(
    request: reqwest::RequestBuilder,
    authenticate: bool,
    timeout: Option<Duration>,
    cancel: Option<ProxyCancel>,
) -> Result<reqwest::Response, String> {
    let request = if authenticate {
        engine::with_engine_auth(request)
    } else {
        request
    };
    if let Some(mut cancel) = cancel {
        return super::prompt::send_with_header_timeout_and_cut_for(
            request,
            &cancel.state,
            &cancel.ticket,
            &mut cancel.cut_rx,
            timeout,
        )
        .await;
    }
    match timeout {
        Some(timeout) => tokio::time::timeout(timeout, request.send())
            .await
            .map_err(|_| String::from("upstream response headers timed out"))?
            .map_err(|err| err.to_string()),
        None => request.send().await.map_err(|err| err.to_string()),
    }
}

async fn finish_upstream(
    response: reqwest::Response,
    guard: Option<UpstreamCancelGuard>,
    buffered_timeout: Option<Duration>,
    idle_timeout: Option<Duration>,
    cancel: Option<ProxyCancel>,
) -> Response<BoxBody> {
    let status = response.status();
    let headers = response.headers().clone();
    let abort_state = cancel
        .as_ref()
        .map(|cancel| cancel.state.clone())
        .or_else(|| guard.as_ref().and_then(|guard| guard.recovery.abort_state.clone()));
    let event_stream = headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .map(|value| value.to_ascii_lowercase().starts_with("text/event-stream"))
        .unwrap_or(false);
    if status.is_success() && event_stream {
        let stream = super::idle_timeout_stream(Box::pin(response.bytes_stream()), idle_timeout);
        let ticket = cancel.as_ref().map(|cancel| cancel.ticket.clone());
        let body = ProxyUpstreamBody::new(stream, guard, abort_state, ticket);
        return build_upstream_response(status, &headers, body, true, None);
    }

    let read = crate::net_guards::bounded_io::read_response_capped(response, 64 * 1024 * 1024);
    let read = async move {
        match buffered_timeout {
            Some(timeout) => tokio::time::timeout(timeout, read)
                .await
                .map_err(|_| String::from("upstream response body timed out")),
            None => Ok(read.await),
        }
    };
    let buffered: Result<Result<Vec<u8>, crate::net_guards::bounded_io::ReadCapError>, String> =
        if let Some(mut cancel) = cancel {
            match super::prompt::race_stream_cut(
                read,
                &cancel.state,
                &cancel.ticket,
                &mut cancel.cut_rx,
            )
            .await
            {
                Ok(result) => result,
                Err(_) => {
                    super::prompt::abort_buffered_upstream(&cancel.state);
                    if let Some(guard) = guard {
                        guard.disarm();
                    }
                    return json(
                        serde_json::json!({"error": {"message": "upstream stopped", "type": "server_error"}, "stopped": true}),
                        StatusCode::OK,
                    );
                }
            }
        } else {
            read.await
        };
    let failed = !matches!(&buffered, Ok(Ok(_)));
    if failed {
        if let Some(state) = abort_state {
            super::prompt::abort_buffered_upstream(&state);
        }
    }
    if let Some(guard) = guard {
        guard.disarm();
    }
    match buffered {
        Ok(Ok(bytes)) => {
            let exact_len = bytes.len();
            build_upstream_response(
                status,
                &headers,
                BufBody::new(Bytes::from(bytes)),
                false,
                Some(exact_len),
            )
        }
        Ok(Err(crate::net_guards::bounded_io::ReadCapError::TooLarge(limit))) => json(
            serde_json::json!({"error": {"message": format!("the upstream response body exceeded the {limit}-byte limit"), "type": "server_error"}}),
            StatusCode::BAD_GATEWAY,
        ),
        Ok(Err(crate::net_guards::bounded_io::ReadCapError::Transport(_))) | Err(_) => json(
            serde_json::json!({"error": {"message": "the upstream response body could not be read", "type": "server_error"}}),
            StatusCode::BAD_GATEWAY,
        ),
    }
}

fn make_request(
    method: &Method,
    uri: &Uri,
    headers: &hyper::HeaderMap,
    body: Bytes,
    upstream_base: &str,
) -> reqwest::RequestBuilder {
    let url = upstream_url(upstream_base, uri);
    // Metadata and token-count calls have a bounded buffered budget; inference uses the streaming
    // pool. Both pools are no_proxy loopback clients and neither touches Slot 0 ownership.
    let client = if method == Method::GET || uri.path() == "/v1/messages/count_tokens" {
        super::loopback_client()
    } else {
        super::loopback_stream_client()
    };
    let mut request = if method == Method::GET {
        client.get(url)
    } else {
        client.request(method.clone(), url)
    };
    let connection = connection_header_names(headers);
    for (name, value) in headers {
        if request_header_allowed_with_connection(name, &connection) {
            request = request.header(name.clone(), value.clone());
        }
    }
    if method != Method::GET {
        request = request.body(body);
    }
    request
}

/// Proxy one already authenticated drop-in request. `count_tokens` and `/v1/models` never acquire
/// the primary Slot 0 permit, even while another inference owns it.
pub(crate) async fn proxy(
    method: Method,
    uri: &Uri,
    headers: hyper::HeaderMap,
    body: Bytes,
    upstream_base: String,
    coordinator: Arc<engine::ProxySlot0Coordinator>,
    recovery: RecoveryConfig,
    authenticate_upstream: bool,
) -> Response<BoxBody> {
    if !valid_upstream_base(&upstream_base) {
        return connect_error();
    }
    let path = uri.path();
    if !is_dropin_route(method.as_str(), path) {
        return json(
            serde_json::json!({"error": "method not allowed for this V1 route"}),
            StatusCode::METHOD_NOT_ALLOWED,
        );
    }
    let primary = is_primary_inference(path);
    let response_timeout = if primary {
        recovery.response_timeout
    } else {
        Some(super::LOOPBACK_PROBE_TIMEOUT)
    };
    let buffered_timeout = if primary {
        recovery.response_timeout
    } else {
        Some(super::BUFFERED_TIMEOUT)
    };
    let idle_timeout = if primary {
        recovery.stream_idle_timeout
    } else {
        Some(super::LOOPBACK_PROBE_TIMEOUT)
    };
    let cancel = if primary {
        recovery.abort_state.as_ref().map(|state| ProxyCancel {
            state: state.clone(),
            ticket: state.open_stream(proxy_session(&body)),
            cut_rx: state.stream_cut_tx.subscribe(),
        })
    } else {
        None
    };
    let request = make_request(&method, uri, &headers, body, &upstream_base);
    if !primary {
        // This branch includes count_tokens and models. It intentionally has no Slot 0 guard and no
        // recovery runner, so a busy primary stream cannot block a metadata or token-count call.
        return match send_request(request, authenticate_upstream, response_timeout, None).await {
            Ok(response) => finish_upstream(response, None, buffered_timeout, idle_timeout, None).await,
            Err(_) => connect_error(),
        };
    }

    if coordinator.is_busy() {
        return slot_busy_response();
    }
    let Some(slot) = coordinator.try_acquire_raw() else {
        return slot_busy_response();
    };
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let task_cancel = cancel.clone();
    let task = tokio::spawn(async move {
        let result = send_request(request, authenticate_upstream, response_timeout, task_cancel).await;
        let _ = sender.send(result);
    });
    let guard = UpstreamCancelGuard::new(slot, task.abort_handle(), recovery);
    match receiver.await {
        Ok(Ok(response)) => finish_upstream(
            response,
            Some(guard),
            buffered_timeout,
            idle_timeout,
            cancel,
        )
        .await,
        Ok(Err(_)) | Err(_) => {
            if let Some(state) = guard.recovery.abort_state.clone() {
                super::prompt::abort_buffered_upstream(&state);
            }
            guard.disarm();
            connect_error()
        }
    }
}

/// Defensive slot-0 parser. Unknown shapes are not treated as idle: they remain stuck until the
/// bounded grace window expires, which is the fail-safe recovery choice.
pub(crate) fn slot0_idle_from_json(value: &serde_json::Value) -> Option<bool> {
    let direct_processing = value.get("is_processing").and_then(|v| v.as_bool());
    if let Some(processing) = direct_processing {
        return Some(!processing);
    }
    if let Some(state) = value.get("state").and_then(|v| v.as_str()) {
        return Some(!matches!(state, "processing" | "generating" | "prefill" | "busy"));
    }
    let slots = value
        .as_array()
        .or_else(|| {
            value
                .get("data")
                .or_else(|| value.get("slots"))
                .and_then(|v| v.as_array())
        });
    let Some(slots) = slots else {
        return None;
    };
    if slots.is_empty() {
        return Some(true);
    }
    let slot = slots.iter().find(|slot| {
        slot.get("id").and_then(|v| v.as_u64()) == Some(0)
            || slot.get("index").and_then(|v| v.as_u64()) == Some(0)
            || slot.get("slot").and_then(|v| v.as_u64()) == Some(0)
    });
    let slot = slot.or_else(|| (slots.len() == 1).then(|| &slots[0]))?;
    if let Some(processing) = slot.get("is_processing").and_then(|v| v.as_bool()) {
        return Some(!processing);
    }
    if let Some(state) = slot.get("state").and_then(|v| v.as_str()) {
        return Some(!matches!(state, "processing" | "generating" | "prefill" | "busy"));
    }
    None
}

async fn fetch_slot0(base: &str, timeout: Duration) -> Result<Option<bool>, ()> {
    let url = format!("{}/slots", base.trim_end_matches('/'));
    let response = engine::with_local_engine_auth(
        super::loopback_probe_client()
            .get(url)
            .timeout(timeout),
    )
        .send()
        .await
        .map_err(|_| ())?;
    if !response.status().is_success() {
        return Err(());
    }
    let raw = crate::net_guards::bounded_io::read_response_capped(response, 4 * 1024 * 1024)
        .await
        .map_err(|_| ())?;
    let value = serde_json::from_slice::<serde_json::Value>(&raw).map_err(|_| ())?;
    Ok(slot0_idle_from_json(&value))
}

fn shutdown_triggered(shutdown: &Option<watch::Receiver<bool>>) -> bool {
    shutdown.as_ref().is_some_and(|receiver| *receiver.borrow())
}

async fn wait_for_shutdown(shutdown: &mut Option<watch::Receiver<bool>>) {
    match shutdown {
        Some(receiver) => {
            if *receiver.borrow() {
                return;
            }
            let _ = receiver.changed().await;
        }
        None => std::future::pending::<()>().await,
    }
}

async fn restart_stuck_slot(config: RecoveryConfig) {
    let mut shutdown = config.shutdown.clone();
    // Do not even enter the restart future when shutdown won the race. The biased select below
    // gives an already-visible shutdown priority over a newly spawned restart future.
    if shutdown_triggered(&shutdown) {
        return;
    }
    if let Some(bump) = config.bump_generation.as_ref() {
        bump();
    }
    if let Some(log) = config.log.as_ref() {
        log(String::from("slot 0 stayed stuck; requesting controlled engine restart"));
    }
    let Some(restart) = config.restart.as_ref() else {
        return;
    };
    tokio::select! {
        biased;
        _ = wait_for_shutdown(&mut shutdown) => {}
        _ = restart() => {
            if let Some(log) = config.log.as_ref() {
                log(String::from("controlled engine restart hook finished"));
            }
        }
    }
}

/// Bounded recovery runner. Every network wait and the restart hook are raced against the daemon
/// shutdown watch, and the recovery permit is held by the caller until this future completes.
pub(crate) async fn recover_slot0(config: RecoveryConfig) {
    let poll_interval = config.poll_interval.max(Duration::from_millis(1));
    let deadline = tokio::time::Instant::now() + config.grace;
    let mut shutdown = config.shutdown.clone();
    loop {
        let now = tokio::time::Instant::now();
        if now >= deadline {
            break;
        }
        let remaining = deadline.saturating_duration_since(now);
        let request_budget = poll_interval.min(remaining);
        let outcome = tokio::select! {
            result = fetch_slot0(&config.upstream_base, request_budget) => Some(result),
            _ = wait_for_shutdown(&mut shutdown) => return,
            _ = tokio::time::sleep(remaining) => None,
        };
        match outcome {
            Some(Ok(Some(true))) => return,
            Some(Ok(Some(false))) | Some(Ok(None)) | Some(Err(())) | None => {}
        }
        let now = tokio::time::Instant::now();
        if now >= deadline {
            break;
        }
        let delay = poll_interval.min(deadline.saturating_duration_since(now));
        tokio::select! {
            _ = tokio::time::sleep(delay) => {}
            _ = wait_for_shutdown(&mut shutdown) => return,
        }
    }
    restart_stuck_slot(config).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;
    use hyper::service::service_fn;
    use hyper::{Request, StatusCode};
    use hyper_util::rt::TokioIo;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::Mutex;
    use tokio::net::TcpListener;
    use tokio::task::JoinHandle;

    #[derive(Clone, Debug)]
    struct CapturedRequest {
        method: String,
        uri: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    async fn mock_server<F, Fut>(
        handler: F,
    ) -> (String, Arc<Mutex<Vec<CapturedRequest>>>, JoinHandle<()>)
    where
        F: Fn(CapturedRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Response<BoxBody>> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("ephemeral mock listener");
        let base = format!("http://{}", listener.local_addr().expect("mock address"));
        let captured = Arc::new(Mutex::new(Vec::new()));
        let handler = Arc::new(handler);
        let task_captured = captured.clone();
        let task = tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else {
                    break;
                };
                let handler = handler.clone();
                let captured = task_captured.clone();
                tokio::spawn(async move {
                    let service = service_fn(move |request: Request<hyper::body::Incoming>| {
                        let handler = handler.clone();
                        let captured = captured.clone();
                        async move {
                            let (parts, body) = request.into_parts();
                            let body = body
                                .collect()
                                .await
                                .map(|collected| collected.to_bytes())
                                .unwrap_or_else(|_| Bytes::new());
                            let request = CapturedRequest {
                                method: parts.method.to_string(),
                                uri: parts.uri.to_string(),
                                headers: parts
                                    .headers
                                    .iter()
                                    .map(|(name, value)| {
                                        (name.as_str().to_string(), value.to_str().unwrap_or("").to_string())
                                    })
                                    .collect(),
                                body: body.to_vec(),
                            };
                            captured.lock().unwrap_or_else(|p| p.into_inner()).push(request.clone());
                            let response = handler(request).await;
                            Ok::<_, ApiError>(response)
                        }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(socket), service)
                        .await;
                });
            }
        });
        (base, captured, task)
    }

    fn mock_response(status: StatusCode, content_type: &str, chunks: Vec<Bytes>) -> Response<BoxBody> {
        let frames = chunks
            .into_iter()
            .map(|bytes| Ok(Frame::data(bytes)))
            .collect::<Vec<Result<Frame<Bytes>, ApiError>>>();
        let body = http_body_util::StreamBody::new(futures::stream::iter(frames));
        Response::builder()
            .status(status)
            .header("content-type", content_type)
            .body(boxed(body))
            .expect("mock response")
    }

    fn add_header(response: &mut Response<BoxBody>, name: &str, value: &str) {
        response.headers_mut().insert(
            HeaderName::from_bytes(name.as_bytes()).expect("mock header name"),
            HeaderValue::from_str(value).expect("mock header value"),
        );
    }

    struct PendingAfterFirst {
        sent: bool,
    }

    impl hyper::body::Body for PendingAfterFirst {
        type Data = Bytes;
        type Error = ApiError;

        fn poll_frame(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
        ) -> Poll<Option<Result<Frame<Bytes>, ApiError>>> {
            let this = self.get_mut();
            if !this.sent {
                this.sent = true;
                return Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(b"data: first\n\n")))));
            }
            Poll::Pending
        }

        fn is_end_stream(&self) -> bool {
            false
        }

        fn size_hint(&self) -> SizeHint {
            SizeHint::new()
        }
    }

    fn pending_stream_response() -> Response<BoxBody> {
        Response::builder()
            .status(StatusCode::OK)
            .header("content-type", "text/event-stream")
            .body(boxed(PendingAfterFirst { sent: false }))
            .expect("pending mock response")
    }

    async fn call_proxy(
        base: &str,
        method: Method,
        path: &str,
        body: Bytes,
        coordinator: Arc<engine::ProxySlot0Coordinator>,
        recovery: RecoveryConfig,
    ) -> Response<BoxBody> {
        // Raw proxy admission clears the process-wide slot owner. Join the same engine test queue
        // so this call cannot invalidate an in-flight slot handover in another test.
        let _port_slot = crate::engine::PortSlotGuard::acquire();
        let uri: Uri = format!("http://127.0.0.1{path}").parse().expect("test URI");
        let mut headers = hyper::HeaderMap::new();
        headers.insert("host", HeaderValue::from_static("127.0.0.1:1"));
        headers.insert("content-type", HeaderValue::from_static("application/json"));
        proxy(
            method,
            &uri,
            headers,
            body,
            base.to_string(),
            coordinator,
            recovery,
            false,
        )
        .await
    }

    async fn response_parts(response: Response<BoxBody>) -> (StatusCode, hyper::HeaderMap, Bytes) {
        let status = response.status();
        let headers = response.headers().clone();
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("response body")
            .to_bytes();
        (status, headers, bytes)
    }

    fn recovery_for(base: &str, grace_ms: u64) -> RecoveryConfig {
        let mut config = RecoveryConfig::new(base.to_string());
        config.grace = Duration::from_millis(grace_ms);
        config.poll_interval = Duration::from_millis(10);
        config
    }

    fn install_hooks(
        config: &mut RecoveryConfig,
        generation: Arc<AtomicU64>,
        restarts: Arc<AtomicUsize>,
    ) {
        let generation_hook = generation.clone();
        config.bump_generation = Some(Arc::new(move || {
            generation_hook.fetch_add(1, Ordering::SeqCst) + 1
        }));
        let restart_hook = restarts.clone();
        config.restart = Some(Arc::new(move || {
            let restarts = restart_hook.clone();
            Box::pin(async move {
                restarts.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        }));
    }

    async fn wait_for_count(counter: &AtomicUsize, wanted: usize) {
        for _ in 0..100 {
            if counter.load(Ordering::SeqCst) >= wanted {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("counter did not reach {wanted}");
    }

    #[tokio::test]
    async fn raw_payload_and_header_hygiene_cover_all_inference_routes() {
        let (base, captured, server) = mock_server(|_| async {
            mock_response(StatusCode::OK, "application/json", vec![Bytes::from_static(b"{\"ok\":true}")])
        })
        .await;
        let payload = Bytes::from_static(
            b"{\"messages\":[{\"content\":\"<think>keep this</think>\"}],\"tools\":[{\"name\":\"z\"},{\"name\":\"a\"}]}",
        );
        for path in ["/v1/chat/completions", "/v1/responses", "/v1/messages"] {
            let response = call_proxy(
                &base,
                Method::POST,
                path,
                payload.clone(),
                Arc::new(engine::ProxySlot0Coordinator::new()),
                recovery_for(&base, 100),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
        }
        let requests = captured.lock().unwrap_or_else(|p| p.into_inner()).clone();
        assert_eq!(requests.len(), 3);
        for request in requests {
            assert_eq!(request.method, "POST");
            assert_eq!(request.body, payload.as_ref());
            assert!(!request.headers.iter().any(|(name, _)| name == "accept-encoding"));
            assert!(!request.headers.iter().any(|(name, value)| name == "host" && value == "127.0.0.1:1"));
            assert!(!request.headers.iter().any(|(name, _)| name.starts_with("x-unstrata-")));
            assert!(!request.headers.iter().any(|(name, _)| name == "authorization"));
        }
        server.abort();
    }

    #[tokio::test]
    async fn upstream_errors_keep_status_body_and_have_no_premature_sse() {
        let (base, _, server) = mock_server(|_| async {
            let mut response = mock_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "application/json",
                vec![Bytes::from_static(b"{\"error\":\"upstream failed\"}")],
            );
            add_header(&mut response, "connection", "keep-alive");
            add_header(&mut response, "transfer-encoding", "chunked");
            add_header(&mut response, "x-unstrata-token", "do-not-forward");
            response
        })
        .await;
        let response = call_proxy(
            &base,
            Method::POST,
            "/v1/chat/completions",
            Bytes::from_static(b"{}"),
            Arc::new(engine::ProxySlot0Coordinator::new()),
            recovery_for(&base, 100),
        )
        .await;
        let (status, headers, body) = response_parts(response).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body.as_ref(), b"{\"error\":\"upstream failed\"}");
        assert!(!body.windows(11).any(|window| window == b": keepalive"));
        assert!(!headers.contains_key("connection"));
        assert!(!headers.contains_key("transfer-encoding"));
        assert!(!headers.contains_key("x-unstrata-token"));
        let (bad_base, _, bad_server) = mock_server(|_| async {
            mock_response(
                StatusCode::BAD_REQUEST,
                "application/json",
                vec![Bytes::from_static(b"{\"error\":\"bad request\"}")],
            )
        })
        .await;
        let bad_response = call_proxy(
            &bad_base,
            Method::POST,
            "/v1/messages",
            Bytes::from_static(b"{}"),
            Arc::new(engine::ProxySlot0Coordinator::new()),
            recovery_for(&bad_base, 100),
        )
        .await;
        let (bad_status, _, bad_body) = response_parts(bad_response).await;
        assert_eq!(bad_status, StatusCode::BAD_REQUEST);
        assert_eq!(bad_body.as_ref(), b"{\"error\":\"bad request\"}");
        bad_server.abort();
        server.abort();
    }

    #[tokio::test]
    async fn streaming_chunks_are_transparent_and_hop_headers_are_stripped() {
        let (base, _, server) = mock_server(|_| async {
            let mut response = mock_response(
                StatusCode::OK,
                "text/event-stream",
                vec![
                    Bytes::from_static(b"data: one\n\n"),
                    Bytes::from_static(b"data: two\n\n"),
                ],
            );
            add_header(&mut response, "connection", "keep-alive");
            add_header(&mut response, "keep-alive", "timeout=5");
            add_header(&mut response, "content-length", "22");
            add_header(&mut response, "x-unstrata-internal", "private");
            response
        })
        .await;
        let response = call_proxy(
            &base,
            Method::POST,
            "/v1/responses",
            Bytes::from_static(b"{}"),
            Arc::new(engine::ProxySlot0Coordinator::new()),
            recovery_for(&base, 100),
        )
        .await;
        let (status, headers, body) = response_parts(response).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body.as_ref(), b"data: one\n\ndata: two\n\n");
        assert_eq!(headers.get("content-type").unwrap(), "text/event-stream");
        for name in ["connection", "keep-alive", "transfer-encoding", "content-length", "x-unstrata-internal"] {
            assert!(!headers.contains_key(name), "{name} leaked");
        }
        server.abort();
    }

    #[test]
    fn loopback_host_origin_and_optional_key_are_pure() {
        for (host, origin) in [
            ("127.0.0.1:49123", "http://127.0.0.1:49123"),
            ("localhost:49123", "http://localhost:49123"),
            ("[::1]:49123", "http://[::1]:49123"),
        ] {
            let mut headers = hyper::HeaderMap::new();
            headers.insert("host", HeaderValue::from_str(host).unwrap());
            headers.insert("origin", HeaderValue::from_str(origin).unwrap());
            assert!(security_refusal(&headers, 49123, None).is_none(), "{host}");
            headers.remove("origin");
            assert!(security_refusal(&headers, 49123, None).is_none(), "CLI without Origin");
        }
        let mut foreign = hyper::HeaderMap::new();
        foreign.insert("host", HeaderValue::from_static("evil.example:49123"));
        foreign.insert("origin", HeaderValue::from_static("http://evil.example:49123"));
        assert_eq!(security_refusal(&foreign, 49123, None).unwrap().status(), StatusCode::FORBIDDEN);
        let mut mismatch = hyper::HeaderMap::new();
        mismatch.insert("host", HeaderValue::from_static("127.0.0.1:49123"));
        mismatch.insert("origin", HeaderValue::from_static("http://127.0.0.1:49124"));
        assert_eq!(security_refusal(&mismatch, 49123, None).unwrap().status(), StatusCode::FORBIDDEN);

        let mut keyed = hyper::HeaderMap::new();
        keyed.insert("authorization", HeaderValue::from_static("Bearer local-key"));
        assert!(v1_api_key_allowed(&keyed, Some("local-key")));
        keyed.insert("authorization", HeaderValue::from_static("Bearer wrong"));
        keyed.insert("x-api-key", HeaderValue::from_static("local-key"));
        assert!(v1_api_key_allowed(&keyed, Some("local-key")));
        keyed.remove("x-api-key");
        assert!(!v1_api_key_allowed(&keyed, Some("local-key")));
        assert!(!v1_api_key_allowed(&hyper::HeaderMap::new(), Some("local-key")));
        let mut unauthorized = hyper::HeaderMap::new();
        unauthorized.insert("host", HeaderValue::from_static("127.0.0.1:49123"));
        let refusal = security_refusal(&unauthorized, 49123, Some("local-key")).expect("missing key refusal");
        assert_eq!(refusal.status(), StatusCode::UNAUTHORIZED);
        unauthorized.insert("authorization", HeaderValue::from_static("Bearer local-key"));
        assert!(security_refusal(&unauthorized, 49123, Some("local-key")).is_none());
    }

    #[test]
    fn dropin_auth_bypass_does_not_touch_api_gate() {
        let headers = hyper::HeaderMap::new();
        assert!(crate::api::request_auth_decision(
            "POST",
            "/v1/messages",
            &headers,
            "offline-test-token",
            49123,
        )
        .is_none());
        assert!(crate::api::request_auth_decision(
            "POST",
            "/api/engine/start",
            &headers,
            "offline-test-token",
            49123,
        )
        .is_some());
    }

    #[tokio::test]
    async fn count_tokens_bypasses_a_busy_slot_and_primary_conflict_is_fast() {
        let (base, captured, server) = mock_server(|request| async move {
            mock_response(StatusCode::OK, "application/json", vec![Bytes::from(request.body)])
        })
        .await;
        let coordinator = Arc::new(engine::ProxySlot0Coordinator::new());
        let held = coordinator.try_acquire_raw().expect("raw slot");
        let counted = call_proxy(
            &base,
            Method::POST,
            "/v1/messages/count_tokens",
            Bytes::from_static(b"{\"messages\":[]}"),
            coordinator.clone(),
            recovery_for(&base, 100),
        )
        .await;
        assert_eq!(counted.status(), StatusCode::OK);
        let models = call_proxy(
            &base,
            Method::GET,
            "/v1/models",
            Bytes::new(),
            coordinator.clone(),
            recovery_for(&base, 100),
        )
        .await;
        assert_eq!(models.status(), StatusCode::OK);
        let conflict = call_proxy(
            &base,
            Method::POST,
            "/v1/messages",
            Bytes::from_static(b"{}"),
            coordinator.clone(),
            recovery_for(&base, 100),
        )
        .await;
        assert_eq!(conflict.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(conflict.headers().get("retry-after").unwrap(), "2");
        assert!(captured.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|request| {
            request.uri.contains("/v1/messages/count_tokens")
        }));
        assert!(captured.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|request| {
            request.uri.contains("/v1/models")
        }));
        let recovering = held.into_recovery();
        let recovering_conflict = call_proxy(
            &base,
            Method::POST,
            "/v1/messages",
            Bytes::from_static(b"{}"),
            coordinator.clone(),
            recovery_for(&base, 100),
        )
        .await;
        assert_eq!(recovering_conflict.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(recovering_conflict.headers().get("retry-after").unwrap(), "2");
        drop(recovering);
        server.abort();
    }

    #[tokio::test]
    async fn normal_eof_disarms_without_slots_restart_or_generation_bump() {
        let (base, captured, server) = mock_server(|request| async move {
            if request.uri.contains("/slots") {
                mock_response(StatusCode::OK, "application/json", vec![Bytes::from_static(b"{\"data\":[{\"id\":0,\"is_processing\":false}]}")])
            } else {
                mock_response(StatusCode::OK, "text/event-stream", vec![Bytes::from_static(b"data: done\n\n")])
            }
        })
        .await;
        let generation = Arc::new(AtomicU64::new(0));
        let restarts = Arc::new(AtomicUsize::new(0));
        let mut recovery = recovery_for(&base, 100);
        install_hooks(&mut recovery, generation.clone(), restarts.clone());
        let response = call_proxy(
            &base,
            Method::POST,
            "/v1/chat/completions",
            Bytes::from_static(b"{}"),
            Arc::new(engine::ProxySlot0Coordinator::new()),
            recovery,
        )
        .await;
        let _ = response_parts(response).await;
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(restarts.load(Ordering::SeqCst), 0);
        assert_eq!(generation.load(Ordering::SeqCst), 0);
        assert!(!captured.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|request| request.uri.contains("/slots")));
        assert!(!server.is_finished());
        server.abort();
    }

    #[tokio::test]
    async fn phase_one_disconnect_aborts_and_recovers_stuck_slot() {
        let (base, _, server) = mock_server(|request| async move {
            if request.uri.contains("/slots") {
                mock_response(StatusCode::OK, "application/json", vec![Bytes::from_static(b"{\"data\":[{\"id\":0,\"is_processing\":true}]}")])
            } else {
                futures::future::pending::<Response<BoxBody>>().await
            }
        })
        .await;
        let generation = Arc::new(AtomicU64::new(0));
        let restarts = Arc::new(AtomicUsize::new(0));
        let mut recovery = recovery_for(&base, 60);
        install_hooks(&mut recovery, generation.clone(), restarts.clone());
        let _ = tokio::time::timeout(
            Duration::from_millis(30),
            call_proxy(
                &base,
                Method::POST,
                "/v1/chat/completions",
                Bytes::from_static(b"{}"),
                Arc::new(engine::ProxySlot0Coordinator::new()),
                recovery,
            ),
        )
        .await;
        wait_for_count(&restarts, 1).await;
        assert_eq!(generation.load(Ordering::SeqCst), 1);
        server.abort();
    }

    #[tokio::test]
    async fn phase_two_body_drop_aborts_and_recovers_stuck_slot() {
        let (base, _, server) = mock_server(|request| async move {
            if request.uri.contains("/slots") {
                mock_response(StatusCode::OK, "application/json", vec![Bytes::from_static(b"{\"data\":[{\"id\":0,\"is_processing\":true}]}")])
            } else {
                pending_stream_response()
            }
        })
        .await;
        let generation = Arc::new(AtomicU64::new(0));
        let restarts = Arc::new(AtomicUsize::new(0));
        let mut recovery = recovery_for(&base, 60);
        install_hooks(&mut recovery, generation.clone(), restarts.clone());
        let mut response = call_proxy(
            &base,
            Method::POST,
            "/v1/messages",
            Bytes::from_static(b"{}"),
            Arc::new(engine::ProxySlot0Coordinator::new()),
            recovery,
        )
        .await;
        let first = response.body_mut().frame().await.expect("first streamed frame");
        assert!(first.is_ok());
        drop(response);
        wait_for_count(&restarts, 1).await;
        assert_eq!(generation.load(Ordering::SeqCst), 1);
        server.abort();
    }

    #[tokio::test]
    async fn idle_slots_recover_without_restart_and_stuck_slots_restart() {
        let (idle_base, _, idle_server) = mock_server(|_| async {
            mock_response(StatusCode::OK, "application/json", vec![Bytes::from_static(b"{\"data\":[{\"id\":0,\"is_processing\":false}]}")])
        })
        .await;
        let generation = Arc::new(AtomicU64::new(0));
        let restarts = Arc::new(AtomicUsize::new(0));
        let mut idle = recovery_for(&idle_base, 150);
        install_hooks(&mut idle, generation.clone(), restarts.clone());
        recover_slot0(idle).await;
        assert_eq!(restarts.load(Ordering::SeqCst), 0);
        assert_eq!(generation.load(Ordering::SeqCst), 0);
        idle_server.abort();

        let (stuck_base, _, stuck_server) = mock_server(|_| async {
            mock_response(StatusCode::OK, "application/json", vec![Bytes::from_static(b"{\"data\":[{\"id\":0,\"is_processing\":true}]}")])
        })
        .await;
        let mut stuck = recovery_for(&stuck_base, 50);
        install_hooks(&mut stuck, generation.clone(), restarts.clone());
        recover_slot0(stuck).await;
        assert_eq!(restarts.load(Ordering::SeqCst), 1);
        assert_eq!(generation.load(Ordering::SeqCst), 1);
        stuck_server.abort();
    }

    #[tokio::test]
    async fn slot_recovery_sends_local_bearer_and_accepts_array_shape() {
        struct ClearKey;
        impl Drop for ClearKey {
            fn drop(&mut self) {
                engine::set_engine_api_key(None);
            }
        }
        let _port_slot = crate::engine::PortSlotGuard::acquire();
        engine::set_engine_api_key(Some(String::from("test-local-slot-key")));
        let _clear = ClearKey;

        let (base, captured, server) = mock_server(|request| async move {
            let authed = request.headers.iter().any(|(name, value)| {
                name.eq_ignore_ascii_case("authorization") && value == "Bearer test-local-slot-key"
            });
            if !authed {
                return mock_response(
                    StatusCode::UNAUTHORIZED,
                    "application/json",
                    vec![Bytes::from_static(b"{\"error\":\"unauthorized\"}")],
                );
            }
            mock_response(
                StatusCode::OK,
                "application/json",
                vec![Bytes::from_static(b"[{\"id\":0,\"is_processing\":false}]")],
            )
        })
        .await;

        let generation = Arc::new(AtomicU64::new(0));
        let restarts = Arc::new(AtomicUsize::new(0));
        let mut recovery = recovery_for(&base, 150);
        install_hooks(&mut recovery, generation.clone(), restarts.clone());
        recover_slot0(recovery).await;

        assert_eq!(restarts.load(Ordering::SeqCst), 0);
        assert_eq!(generation.load(Ordering::SeqCst), 0);
        let seen = captured.lock().unwrap_or_else(|p| p.into_inner());
        assert!(
            seen.iter().any(|req| req.uri.contains("/slots")),
            "recovery must poll /slots"
        );
        server.abort();
    }
    #[test]
    fn header_filters_reject_hop_and_inexact_lengths() {
        let length = HeaderName::from_static("content-length");
        assert!(response_header_allowed(
            &length,
            &HeaderValue::from_static("10"),
            false,
            Some(10),
        ));
        assert!(!response_header_allowed(
            &length,
            &HeaderValue::from_static("999"),
            false,
            Some(10),
        ));
        assert!(!response_header_allowed(
            &length,
            &HeaderValue::from_static("10"),
            true,
            Some(10),
        ));
        let transfer = HeaderName::from_static("transfer-encoding");
        assert!(!response_header_allowed(
            &transfer,
            &HeaderValue::from_static("chunked"),
            false,
            Some(10),
        ));
        let internal = HeaderName::from_static("x-unstrata-token");
        assert!(!request_header_allowed(&internal));
        let encoding = HeaderName::from_static("accept-encoding");
        assert!(!request_header_allowed(&encoding));
    }

    #[test]
    fn connection_nominated_headers_and_placeholder_auth_are_handled() {
        let mut headers = hyper::HeaderMap::new();
        headers.insert("host", HeaderValue::from_static("127.0.0.1:49123"));
        headers.insert("connection", HeaderValue::from_static("keep-alive, x-hop"));
        headers.insert("x-hop", HeaderValue::from_static("remove-me"));
        headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        headers.insert("anthropic-beta", HeaderValue::from_static("tools-2024-01-01"));
        headers.insert("authorization", HeaderValue::from_static("Bearer unstrata-local"));
        headers.insert("x-api-key", HeaderValue::from_static("unstrata-local"));
        let connection = connection_header_names(&headers);
        assert!(!request_header_allowed_with_connection(
            &HeaderName::from_static("x-hop"),
            &connection,
        ));
        assert!(request_header_allowed_with_connection(
            &HeaderName::from_static("anthropic-version"),
            &connection,
        ));
        assert!(request_header_allowed_with_connection(
            &HeaderName::from_static("anthropic-beta"),
            &connection,
        ));
        assert!(!request_header_allowed_with_connection(
            &HeaderName::from_static("authorization"),
            &connection,
        ));
        assert!(security_refusal(&headers, 49123, None).is_none());

        let mut response_headers = hyper::HeaderMap::new();
        response_headers.insert("connection", HeaderValue::from_static("x-response-hop"));
        response_headers.insert("x-response-hop", HeaderValue::from_static("remove-me"));
        let response_connection = connection_header_names(&response_headers);
        assert!(!response_header_allowed_with_connection(
            &HeaderName::from_static("x-response-hop"),
            &HeaderValue::from_static("remove-me"),
            false,
            Some(9),
            &response_connection,
        ));
    }

    #[tokio::test]
    async fn upstream_error_statuses_never_start_recovery() {
        for status in [StatusCode::BAD_REQUEST, StatusCode::UNPROCESSABLE_ENTITY, StatusCode::INTERNAL_SERVER_ERROR] {
            let (base, captured, server) = mock_server(move |_| async move {
                mock_response(status, "application/json", vec![Bytes::from_static(b"{\"error\":\"upstream\"}")])
            })
            .await;
            let generation = Arc::new(AtomicU64::new(0));
            let restarts = Arc::new(AtomicUsize::new(0));
            let mut recovery = recovery_for(&base, 40);
            install_hooks(&mut recovery, generation.clone(), restarts.clone());
            let response = call_proxy(
                &base,
                Method::POST,
                "/v1/chat/completions",
                Bytes::from_static(b"{}"),
                Arc::new(engine::ProxySlot0Coordinator::new()),
                recovery,
            )
            .await;
            assert_eq!(response.status(), status);
            let _ = response_parts(response).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
            assert_eq!(restarts.load(Ordering::SeqCst), 0);
            assert_eq!(generation.load(Ordering::SeqCst), 0);
            assert!(!captured.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|request| request.uri.contains("/slots")));
            server.abort();
        }
    }

    #[tokio::test]
    async fn loading_503_disarms_without_slots_poll_or_restart() {
        let (base, captured, server) = mock_server(|request| async move {
            if request.uri.contains("/slots") {
                mock_response(StatusCode::OK, "application/json", vec![Bytes::from_static(b"{\"data\":[{\"id\":0,\"is_processing\":true}]}")])
            } else {
                mock_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "application/json",
                    vec![Bytes::from_static(b"{\"error\":\"Loading model\"}")],
                )
            }
        })
        .await;
        let generation = Arc::new(AtomicU64::new(0));
        let restarts = Arc::new(AtomicUsize::new(0));
        let mut recovery = recovery_for(&base, 60);
        install_hooks(&mut recovery, generation.clone(), restarts.clone());
        let response = call_proxy(
            &base,
            Method::POST,
            "/v1/chat/completions",
            Bytes::from_static(b"{}"),
            Arc::new(engine::ProxySlot0Coordinator::new()),
            recovery,
        )
        .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let _ = response_parts(response).await;
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert_eq!(restarts.load(Ordering::SeqCst), 0);
        assert_eq!(generation.load(Ordering::SeqCst), 0);
        assert!(!captured.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|request| request.uri.contains("/slots")));
        server.abort();
    }

    #[tokio::test]
    async fn shutdown_before_recovery_never_calls_restart() {
        let (sender, receiver) = tokio::sync::watch::channel(false);
        sender.send(true).expect("shutdown watch is readable");
        let generation = Arc::new(AtomicU64::new(0));
        let restarts = Arc::new(AtomicUsize::new(0));
        let mut recovery = RecoveryConfig::new(String::from("http://127.0.0.1:1"));
        recovery.grace = Duration::ZERO;
        recovery.shutdown = Some(receiver);
        install_hooks(&mut recovery, generation.clone(), restarts.clone());
        recover_slot0(recovery).await;
        assert_eq!(restarts.load(Ordering::SeqCst), 0);
        assert_eq!(generation.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn slot_json_parser_is_defensive() {
        assert_eq!(slot0_idle_from_json(&serde_json::json!({"data": [{"id": 0, "is_processing": false}]})), Some(true));
        assert_eq!(slot0_idle_from_json(&serde_json::json!([{"id": 0, "is_processing": false}])), Some(true));
        assert_eq!(slot0_idle_from_json(&serde_json::json!([{"id": 0, "is_processing": true}])), Some(false));
        assert_eq!(slot0_idle_from_json(&serde_json::json!({"data": [{"id": 0, "state": "processing"}]})), Some(false));
        assert_eq!(slot0_idle_from_json(&serde_json::json!({"data": [{"id": 0}]})), None);
        assert_eq!(slot0_idle_from_json(&serde_json::json!({"data": []})), Some(true));
    }
}
