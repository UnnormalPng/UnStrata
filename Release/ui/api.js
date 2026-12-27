/*
 * UnStrata minimal UI transport.
 *
 * Verified against src-tauri/src/api/mod.rs, engine/budget.rs, engine/mod.rs,
 * engine/packs.rs, api/prompt.rs and compat/storage.rs in this repository.
 * There are no automatic retries: a failed request is shown with its raw
 * response, and polling is paused for authentication/HTTP failures.
 */

// Pre-seed either sessionStorage or localStorage with this exact key.
export const TOKEN_STORAGE_KEY = 'unstrata.token';
export const TOKEN_KEY = TOKEN_STORAGE_KEY;
let tokenOverride = '';

export class ApiError extends Error {
  constructor(message, { path = '', status = 0, payload = null, raw = '' } = {}) {
    super(message);
    this.name = 'ApiError';
    this.path = path;
    this.status = status;
    this.payload = payload;
    this.raw = raw;
  }
}

function storageGet(kind, key) {
  try {
    return kind === 'session' ? sessionStorage.getItem(key) : localStorage.getItem(key);
  } catch {
    return '';
  }
}

function storageSet(kind, key, value) {
  try {
    const store = kind === 'session' ? sessionStorage : localStorage;
    store.setItem(key, value);
  } catch {
    // Storage can be disabled in a WebView profile. The in-memory override still works.
  }
}

function storageRemove(kind, key) {
  try {
    const store = kind === 'session' ? sessionStorage : localStorage;
    store.removeItem(key);
  } catch {
    // Ignore unavailable storage.
  }
}

/**
 * The host injects window.__UNSTRATA_BOOT_TOKEN__ before document scripts.
 * The other hooks are fallbacks for a standalone WebView or a host wrapper.
 * Never write a token to localStorage automatically.
 */
export function getAuthToken() {
  if (tokenOverride) return tokenOverride;
  if (typeof window !== 'undefined') {
    if (typeof window.__UNSTRATA_BOOT_TOKEN__ === 'string' && window.__UNSTRATA_BOOT_TOKEN__) {
      return window.__UNSTRATA_BOOT_TOKEN__;
    }
    if (typeof window.__UNSTRATA_TOKEN__ === 'string' && window.__UNSTRATA_TOKEN__) {
      return window.__UNSTRATA_TOKEN__;
    }
  }
  if (typeof document !== 'undefined') {
    const meta = document.querySelector('meta[name="unstrata-token"]');
    const value = meta && meta.getAttribute('content');
    if (value) return value;
  }
  return storageGet('session', TOKEN_STORAGE_KEY) || storageGet('local', TOKEN_STORAGE_KEY);
}

export function setAuthToken(token) {
  const value = String(token || '').trim();
  tokenOverride = value;
  if (value) storageSet('session', TOKEN_STORAGE_KEY, value);
  else storageRemove('session', TOKEN_STORAGE_KEY);
  return value;
}

export function clearAuthToken() {
  tokenOverride = '';
  storageRemove('session', TOKEN_STORAGE_KEY);
  storageRemove('local', TOKEN_STORAGE_KEY);
}

function authFailure(path, status, payload, raw) {
  if (typeof window === 'undefined') return;
  const eventName = path.startsWith('/v1/') ? 'unstrata:v1-auth' : 'unstrata:auth';
  window.dispatchEvent(new CustomEvent(eventName, {
    detail: { path, status, payload, raw },
  }));
}

function payloadMessage(payload, raw) {
  if (payload && typeof payload === 'object') {
    const error = payload.error;
    if (typeof error === 'string' && error) return error;
    if (error && typeof error === 'object' && typeof error.message === 'string') return error.message;
    for (const key of ['message', 'note', 'reason']) {
      if (typeof payload[key] === 'string' && payload[key]) return payload[key];
    }
  }
  return raw || 'request failed';
}

async function responseError(response, path) {
  const raw = await response.text().catch(() => '');
  let payload = null;
  try { payload = raw ? JSON.parse(raw) : null; } catch { payload = null; }
  const status = response.status;
  if (status === 401 || status === 403) authFailure(path, status, payload, raw);
  const detail = payloadMessage(payload, raw);
  throw new ApiError(`HTTP ${status} ${path}: ${detail}`, { path, status, payload, raw });
}

function networkError(path, error) {
  if (error instanceof ApiError) return error;
  const aborted = error && error.name === 'AbortError';
  return new ApiError(
    aborted ? `Request cancelled ${path}` : `Network error ${path}: ${error && error.message ? error.message : String(error)}`,
    { path, status: 0, raw: error && error.stack ? String(error.stack) : '' },
  );
}

function combinedSignal(external, timeout) {
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (external) {
    if (external.aborted) controller.abort();
    else external.addEventListener('abort', abort, { once: true });
  }
  const timer = timeout > 0 ? setTimeout(abort, timeout) : null;
  return {
    signal: controller.signal,
    cleanup() {
      if (timer) clearTimeout(timer);
      if (external) external.removeEventListener('abort', abort);
    },
  };
}

function finishPriority(reason) {
  return reason === 'length' ? 3 : reason === 'tool_calls' ? 2 : reason === 'stop' ? 1 : 0;
}

/**
 * api.js owns the wire format. app.js only receives semantic events:
 * reasoning, content, tool-call fragments, finish metadata and errors.
 */
export class UnStrataApi {
  constructor({ apiBase = '' } = {}) {
    this.apiBase = String(apiBase || '').replace(/\/+$/, '');
  }

  url(path) {
    return `${this.apiBase}${path}`;
  }

  headers(extra = {}) {
    const headers = { Accept: 'application/json', ...extra };
    const token = getAuthToken();
    if (token) headers['X-UnStrata-Token'] = token;
    return headers;
  }

  async request(path, {
    method = 'GET', body, headers = {}, signal, timeout = 10000,
    expected = [200], rawBody = false,
  } = {}) {
    const init = {
      method,
      headers: this.headers(headers),
      signal: undefined,
    };
    if (body !== undefined) {
      if (rawBody) init.body = body;
      else {
        init.headers['Content-Type'] = 'application/json';
        init.body = JSON.stringify(body === undefined ? {} : body);
      }
    } else if (method !== 'GET') {
      init.headers['Content-Type'] = 'application/json';
      init.body = '{}';
    }
    const timed = combinedSignal(signal, timeout);
    init.signal = timed.signal;
    try {
      const response = await fetch(this.url(path), init);
      if (!expected.includes(response.status)) await responseError(response, path);
      const text = await response.text();
      if (!text) return null;
      try { return JSON.parse(text); } catch {
        throw new ApiError(`HTTP ${response.status} ${path}: response was not JSON`, {
          path, status: response.status, raw: text,
        });
      }
    } catch (error) {
      throw networkError(path, error);
    } finally {
      timed.cleanup();
    }
    }

  async json(path, options = {}) {
    const data = await this.request(path, options);
    if (data && typeof data === 'object' && data.ok === false) {
      const raw = JSON.stringify(data);
      throw new ApiError(`HTTP 200 ${path}: ${payloadMessage(data, raw)}`, {
        path, status: 200, payload: data, raw,
      });
    }
    return data;
  }

  getEngine() { return this.json('/api/engine'); }
  getModels() { return this.json('/api/models'); }
  getLoadedModels() { return this.json('/v1/models'); }
  getMonitor() { return this.json('/api/monitor'); }
  getHardware() { return this.json('/api/hardware'); }
  getConfig() { return this.json('/api/engine/config'); }
  getRunSettings() { return this.json('/api/run/settings'); }
  getUiSettings() { return this.json('/api/ui/settings'); }
  getSessions() { return this.json('/api/sessions'); }
  getSession(id) { return this.json(`/api/sessions/${encodeURIComponent(id)}`); }
  getLogs(lines = 80) { return this.json(`/api/engine/logs?lines=${Math.max(1, Math.min(400, lines))}`); }
  getPacks() { return this.json('/api/engine/packs'); }
  getBench() { return this.json('/api/packs/bench'); }
  getTools() { return this.json('/api/tools/modular'); }
  getMcps() { return this.json('/api/mcp/servers'); }
  getSkills() { return this.json('/api/skills'); }
  getVisionConfig() { return this.json('/api/vision/config'); }
  toggleTool(id, enabled) { return this.json('/api/tools/modular/toggle', { method: 'POST', body: { id, enabled } }); }
  toggleMcp(id, enabled) { return this.json('/api/mcp/servers/toggle', { method: 'POST', body: { id, enabled } }); }

  startEngine(model) {
    // VERIFIED: POST body is { "model": "<absolute GGUF path or catalog id>" }.
    return this.json('/api/engine/start', { method: 'POST', body: { model } });
  }
  stopEngine() { return this.json('/api/engine/stop', { method: 'POST', body: {} }); }
  resetEngine() { return this.json('/api/engine/reset', { method: 'POST', body: {} }); }
  shutdown() { return this.json('/admin/shutdown', { method: 'POST', body: {}, expected: [202] }); }

  // VERIFIED: launch_apply expects { "set": { ... } }, not a bare settings object.
  saveLaunch(set) { return this.json('/api/engine/config', { method: 'POST', body: { set } }); }
  // VERIFIED: save_model_profile expects { "model": ..., "set": { ... } }.
  saveProfile(model, set) { return this.json('/api/engine/packs/profile', { method: 'POST', body: { model, set } }); }
  // This is a read-like POST in the current backend, not a profile write.
  getModelProfile(model) { return this.json('/api/engine/model-profile', { method: 'POST', body: { model } }); }
  saveRunSettings(patch) { return this.json('/api/run/settings/save', { method: 'POST', body: patch }); }
  saveUiSettings(patch) { return this.json('/api/ui/settings', { method: 'POST', body: patch }); }
  saveSession(session) { return this.json('/api/sessions/save', { method: 'POST', body: session }); }
  renameSession(id, title) { return this.json(`/api/sessions/${encodeURIComponent(id)}/title`, { method: 'PATCH', body: { title } }); }
  deleteSession(id) { return this.json(`/api/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }); }

  // VERIFIED: sessionId scopes the cut; an absent/empty id is the global Stop.
  stopChat(sessionId = '') {
    return this.json('/api/chat/stop', { method: 'POST', body: sessionId ? { sessionId } : {} });
  }

  // VERIFIED: raw bytes + X-File-Name; the response is { ok, path, name, size, kind }.
  async stageAttachment(file) {
    return this.json('/api/attachments/stage', {
      method: 'POST',
      body: file,
      rawBody: true,
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-File-Name': encodeURIComponent(file.name),
      },
      timeout: 30000,
    });
  }

  async chatStream({ model, messages, sessionId = '', settings = {} }, handlers = {}) {
    const payload = { model, messages, stream: true, ...settings };
    if (sessionId) payload.sessionId = sessionId;
    let response;
    try {
      response = await fetch(this.url('/api/chat/stream'), {
        method: 'POST',
        headers: this.headers({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload),
        signal: handlers.signal,
      });
    } catch (error) {
      if (error && error.name === 'AbortError') return { stopped: true };
      throw networkError('/api/chat/stream', error);
    }
    if (!response.ok) await responseError(response, '/api/chat/stream');
    if (!response.body) throw new ApiError('HTTP 200 /api/chat/stream: response has no body stream');

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let dataLines = [];
    let finishReason = null;
    let stopped = false;
    let tokensOut = null;
    let durationMs = null;
    let errorFrame = null;

    const noteFinish = (reason) => {
      if (typeof reason !== 'string' || !reason) return;
      if (!finishReason || finishPriority(reason) > finishPriority(finishReason)) finishReason = reason;
    };

    const emit = (frame, source) => {
      if (!frame || typeof frame !== 'object') return;
      if (Array.isArray(frame.choices) && frame.choices.length) {
        const choice = frame.choices[0] || {};
        const delta = choice.delta || choice.message || {};
        if (source === 'sse') {
          if (typeof delta.reasoning_content === 'string') handlers.onReasoning?.(delta.reasoning_content);
          if (typeof delta.content === 'string') handlers.onContent?.(delta.content);
          if (Array.isArray(delta.tool_calls)) handlers.onToolCall?.(delta.tool_calls);
        }
        noteFinish(choice.finish_reason);
      }
      if (typeof frame.finish_reason === 'string') noteFinish(frame.finish_reason);
      if (frame.type === 'done') {
        tokensOut = Number.isFinite(frame.tokensOut) ? frame.tokensOut : tokensOut;
        durationMs = Number.isFinite(frame.durationMs) ? frame.durationMs : durationMs;
        noteFinish(frame.finish_reason);
        if (frame.stopped === true) stopped = true;
      }
      if (frame.type === 'error' || frame.error) {
        errorFrame = frame;
        handlers.onError?.(frame);
      }
      if (frame.stop === true || frame.stopped === true) stopped = true;
      // Bundle delta/reasoning lines intentionally are not emitted: api/chat/stream
      // sends the same content in OpenAI SSE form, which would duplicate it.
    };

    const dispatchData = (text) => {
      if (!text || text === '[DONE]') return;
      try { emit(JSON.parse(text), 'sse'); } catch { /* Ignore a malformed keep-alive frame. */ }
    };
    const processLine = (line) => {
      line = line.replace(/\r$/, '');
      if (line === '') {
        if (dataLines.length) {
          dispatchData(dataLines.join('\n'));
          dataLines = [];
        }
        return;
      }
      if (line.startsWith(':')) return;
      if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
        return;
      }
      if (/^(event|id|retry):/.test(line)) return;
      // The host also emits NDJSON bundle frames. Only their terminal/error
      // metadata is consumed; content arrives in the SSE representation.
      try { emit(JSON.parse(line), 'bundle'); } catch { /* Not JSON; ignore. */ }
    };

    try {
      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buffer += decoder.decode(chunk.value, { stream: true });
        let newline = buffer.indexOf('\n');
        while (newline >= 0) {
          processLine(buffer.slice(0, newline));
          buffer = buffer.slice(newline + 1);
          newline = buffer.indexOf('\n');
        }
      }
      buffer += decoder.decode();
      if (buffer) processLine(buffer);
      if (dataLines.length) dispatchData(dataLines.join('\n'));
    } catch (error) {
      if (error && error.name === 'AbortError') return { stopped: true, finishReason, tokensOut, durationMs };
      throw networkError('/api/chat/stream', error);
    } finally {
      try { reader.releaseLock(); } catch { /* already released */ }
    }
    return { stopped, finishReason, tokensOut, durationMs, error: errorFrame };
  }
}

/*
 * Remaining contract notes, deliberately isolated here rather than spread through UI code:
 * - cacheRamMiB is read by the launch planner, but launch_apply has no direct write key.
 *   The RAM control uses the verified extra_args ["--cache-ram", "N"] and dropArgs
 *   ["--cache-ram"] route instead; a hand-edited top-level cacheRamMiB is not writable
 *   through this API. Value 0 disables the prompt cache; -1 (no limit) is rejected by extra_args and the commit guard.
 * - The launch writer spells the resident key kvResident; per-model profiles use
 *   kv_resident. computerUseMode is a UI preference; computer_use is the launch config
 *   key produced by profile application. Do not interchange them in UI components.
 * - POST /api/engine/model-profile is a read-like POST. Profile writes go to
 *   /api/engine/packs/profile.
 */
