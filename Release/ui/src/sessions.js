/* The conversation store belongs to the host, not to this browser. Each chat is a JSONL file in the
   host's sessions folder; the list door answers headers (id, title, stamp, message count) and the
   per-chat door answers the transcript. This module reads those two doors and keeps the answer in
   memory. Browser storage holds no copy of a chat: a second profile, a cleared cache or a different
   window cannot disagree with the file, and there is no second transcript to reconcile against it. */
import { api, authorizedFetch } from './api-client.js';
/* The three shape guards live in ./src/state.js: a second copy here would drift from the one every
   painter already reads. */
import { arr, obj, str } from './state.js';

// Headers exactly as the host lists them: {id, title, updatedAt, messages} where messages is a count.
let rows = [];
// Transcripts this window has read or written, keyed by chat id.
let bodies = new Map();
let listing = false;
/* Counts local writes. A transcript pull that was already on the wire when a turn started must not
   overwrite the frames that turn just added, so pullBody compares this figure before and after. */
let writes = 0;

/* The save door has one owner so an unload can find what is still on the wire. Each entry is a
   monotonic generation plus its complete body. A request leaves `pending` only after the host answers
   with `ok !== false && written === true`; a newer generation always stays pending. */
const pending = new Map();
const generations = new Map();
const saveQueues = new Map();
/* A teardown burst may contain beforeunload, pagehide and unload. Only a transport that was
   actually invoked marks a generation as dispatched; an unconfirmed generation remains pending. */
const teardownDispatched = new Map();
let teardownActive = false;
let teardownTimer = null;
const metadataGroups = [
  ['category'], ['pinned'], ['custom_title', 'customTitle'], ['model'], ['token_count', 'tokenCount'],
];
const hasOwn = (value, key) => Object.prototype.hasOwnProperty.call(value, key);
const saveConfirmed = (answer) => !!answer && answer.ok !== false && answer.written === true;

function normalizedSessionBody(payload, key, previous) {
  const source = obj(payload);
  const body = { id: key, messages: arr(source.messages).slice() };
  const title = str(source.title).trim();
  if (title) body.title = title;
  else if (previous && str(previous.body.title).trim()) body.title = previous.body.title;
  else {
    const known = sessionTitle(key);
    if (known) body.title = known;
  }
  /* The host accepts these exact overlay keys. Aliases form one group, with the snake_case spelling
     first just as the Rust handler does. Only fields supplied by this payload are sent: an omitted
     or undefined field must not become null/undefined or be invented from an older pending body.
     Rust treats null as a clear for category/custom_title/model/token_count, but rejects it for
     pinned; a null pin therefore retains the last valid value instead of being forwarded. */
  for (const group of metadataGroups) {
    const supplied = group.find((field) => hasOwn(source, field) && source[field] !== undefined);
    if (!supplied) continue;
    const value = source[supplied];
    if (supplied === 'pinned' && value === null) {
      const prior = previous && group.find((field) => hasOwn(previous.body, field)
        && previous.body[field] !== null && previous.body[field] !== undefined);
      if (prior) body[prior] = previous.body[prior];
      continue;
    }
    body[supplied] = value;
  }
  /* A truncation door declares the cut so the host's shrink guard permits the shorter full truth. */
  if (source.replace === true) body.replace = true;
  return body;
}

function enqueueSessionSave(key, entry) {
  if (!bootToken()) {
    console.warn('[sessions] session save retained: no boot token');
    return Promise.resolve({ ok: false, error: 'boot token unavailable', status: 0 });
  }
  const previous = saveQueues.get(key) || Promise.resolve();
  /* Per-session promises serialize the wire. The next queued generation sends after this one, so an
     older snapshot can never finish after a newer one and overwrite it. */
  const run = previous.then(() => api.post('/api/sessions/save', entry.body)).then((answer) => {
    if (saveConfirmed(answer)) {
      const current = pending.get(key);
      if (current && current.gen === entry.gen) pending.delete(key);
    }
    return answer;
  }).catch(() => ({ ok: false, error: 'session save request failed', status: 0 }));
  saveQueues.set(key, run);
  run.finally(() => { if (saveQueues.get(key) === run) saveQueues.delete(key); });
  return run;
}

export async function saveSession(payload) {
  const key = str(obj(payload).id);
  if (!key) return { ok: false, error: 'no session id was given', status: 0 };
  const gen = (generations.get(key) || 0) + 1;
  generations.set(key, gen);
  // A newer generation is a new flush opportunity, even inside an old teardown burst.
  teardownDispatched.delete(key);
  const previous = pending.get(key);
  const entry = { gen, body: normalizedSessionBody(payload, key, previous) };
  pending.set(key, entry);
  writes += 1;
  return enqueueSessionSave(key, entry);
}

/* What the rail and the unload handler read: how many sessions still have an unconfirmed save. */
export function pendingSaves() {
  return pending.size;
}

function bootToken() {
  const value = window.__UNSTRATA_BOOT_TOKEN__;
  return typeof value === 'string' && value ? value : '';
}

function clearConfirmedUnload(key, entry, answer) {
  if (!saveConfirmed(answer)) return false;
  const current = pending.get(key);
  if (current && current.gen === entry.gen) pending.delete(key);
  return true;
}

function resetTeardownBurst() {
  teardownActive = false;
  teardownDispatched.clear();
  if (teardownTimer !== null) {
    clearTimeout(teardownTimer);
    teardownTimer = null;
  }
}

function beginTeardownBurst() {
  if (teardownActive) return;
  teardownActive = true;
  // If beforeunload was canceled and the tab stays open, the next flush may retry. During an
  // actual navigation the timer does not get a chance to run before pagehide/unload.
  teardownTimer = setTimeout(() => {
    teardownActive = false;
    teardownDispatched.clear();
    teardownTimer = null;
  }, 0);
}

/* true = confirmed and cleared; false = sent but unconfirmed/refused; null = no transport sent. */
function synchronousUnloadSave(key, entry, payload, token) {
  let sent = false;
  try {
    const request = new XMLHttpRequest();
    request.open('POST', new URL('/api/sessions/save', window.location.href).toString(), false);
    request.setRequestHeader('content-type', 'application/json');
    request.setRequestHeader('x-unstrata-token', token);
    request.send(payload);
    sent = true;
    teardownDispatched.set(key, entry.gen);
    if (request.status < 200 || request.status >= 300) return false;
    return clearConfirmedUnload(key, entry, JSON.parse(request.responseText));
  } catch (unused) {
    return sent ? false : null;
  }
}

function payloadBytes(payload) {
  try {
    if (typeof TextEncoder !== 'undefined') return new TextEncoder().encode(payload).length;
  } catch { /* try the Blob measurement below */ }
  try {
    if (typeof Blob !== 'undefined') return new Blob([payload]).size;
  } catch { /* an unknown size must never authorize a keepalive */ }
  return -1;
}

export function flushPendingSaves(event) {
  if (event && event.defaultPrevented) {
    resetTeardownBurst();
    return pending.size === 0;
  }
  beginTeardownBurst();
  const token = bootToken();
  if (!token) {
    if (pending.size) console.warn('[sessions] unload save retained: no boot token');
    return pending.size === 0;
  }
  for (const [key, entry] of [...pending.entries()]) {
    // Repeated dismissal events in this burst must not repeat a transport invocation. An async
    // saveQueue entry is deliberately not a reason to skip: the browser may cancel that fetch.
    if (teardownDispatched.get(key) === entry.gen) continue;
    const payload = JSON.stringify(entry.body);
    const result = synchronousUnloadSave(key, entry, payload, token);
    if (result === true) continue;
    if (result === false) {
      console.warn('[sessions] unload save was sent but unconfirmed; pending retained');
      continue;
    }
    /* Sync XHR is the only fallback above 60 KiB. Keepalive is strictly limited to 60 KiB of
       UTF-8 bytes (not JavaScript string length); larger payloads remain pending with a warning. */
    const bytes = payloadBytes(payload);
    if (bytes < 0) {
      console.warn('[sessions] unload save retained: UTF-8 payload size unavailable');
      continue;
    }
    if (bytes <= 60 * 1024 && typeof window.fetch === 'function') {
      console.warn('[sessions] sync unload save unavailable; using bounded keepalive');
      let request;
      try {
        // Invoke fetch now, rather than in a later microtask that may never run during teardown.
        request = authorizedFetch(new URL('/api/sessions/save', window.location.href).toString(), {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: payload,
          keepalive: true,
        });
      } catch (unused) {
        console.warn('[sessions] unload save retained: authorized transport unavailable');
        continue;
      }
      // fetch/authorizedFetch was invoked, so this generation is dispatched for this burst.
      teardownDispatched.set(key, entry.gen);
      const tracked = Promise.resolve(request).then(async (response) => {
        if (!response || !response.ok) return;
        let answer;
        try { answer = await response.json(); } catch { return; }
        clearConfirmedUnload(key, entry, answer);
      }).catch(() => { /* an unconfirmed keepalive remains pending */ });
      saveQueues.set(key, tracked);
      tracked.finally(() => { if (saveQueues.get(key) === tracked) saveQueues.delete(key); });
    } else {
      console.warn(`[sessions] unload save retained: ${bytes > 60 * 1024 ? 'over 60 KiB; sync XHR only' : 'authorized transport unavailable'}`);
    }
  }
  return pending.size === 0;
}

/* Cover all three dismissal events without adding a beforeunload prompt. */
if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
  window.addEventListener('beforeunload', flushPendingSaves);
  window.addEventListener('pagehide', flushPendingSaves);
  window.addEventListener('unload', flushPendingSaves);
}

export function sessionRows() {
  return rows;
}

/* The session row is the one pin owner. A pending pin on an unsaved row is carried by saveSession. */
export function sessionPinned(id) {
  const row = rows.find((entry) => str(obj(entry).id) === str(id));
  return obj(row).pinned === true;
}

export function setSessionPinnedLocal(id, pinned) {
  const key = str(id);
  if (!key) return;
  let row = rows.find((entry) => str(obj(entry).id) === key);
  if (!row) {
    row = { id: key, title: 'Untitled chat', updatedAt: '', messages: 0 };
    rows.unshift(row);
  }
  row.pinned = pinned === true;
  if (typeof document !== 'undefined') document.dispatchEvent(new CustomEvent('unstrata-rail'));
}

export async function setSessionPinned(id, pinned) {
  const key = str(id);
  const row = rows.find((entry) => str(obj(entry).id) === key);
  const saved = Boolean(row && str(obj(row).path));
  const previous = sessionPinned(key);
  const answer = await api.patch(`/api/sessions/${encodeURIComponent(key)}/meta`, { pinned: pinned === true });
  if (answer && answer.ok === true) {
    setSessionPinnedLocal(key, pinned);
    return { ...answer, pending: false };
  }
  if (!saved) {
    // The first save carries this pending flag in its header; no second preference owner is needed.
    setSessionPinnedLocal(key, pinned);
    return { ...(answer || {}), ok: false, pending: true };
  }
  setSessionPinnedLocal(key, previous);
  return { ...(answer || {}), ok: false, pending: false };
}

export function sessionBody(id) {
  return bodies.get(str(id)) || [];
}

// Whether this window has ever held the transcript of a chat. The difference matters to the painter:
// an empty body the host has never sent is not an empty chat, and clearing the column for it paints
// the empty-chat plate over a chat that has words - the flash a switch must never wear.
export function hasSessionBody(id) {
  return bodies.has(str(id));
}

export function sessionTitle(id) {
  const row = rows.find((s) => str(s.id) === str(id));
  return str(obj(row).title).trim();
}

// A chat the host just wrote, or one this window is about to write, is remembered here so the rail
// and the transcript read the same figures the file now carries.
export function rememberSession(id, messages, title, pinned, model = null) {
  const key = str(id);
  if (!key) return;
  writes += 1;
  bodies.set(key, arr(messages));
  const found = rows.find((s) => str(s.id) === key);
  const stamp = new Date().toISOString();
  if (found) {
    if (str(title).trim()) found.title = str(title).trim();
    if (typeof pinned === 'boolean') found.pinned = pinned;
    if (str(model).trim()) found.model = str(model).trim();
    found.messages = arr(messages).length;
    found.updatedAt = stamp;
    return;
  }
  const row = { id: key, title: str(title).trim() || 'Untitled chat', updatedAt: stamp, messages: arr(messages).length, pinned: pinned === true };
  if (str(model).trim()) row.model = str(model).trim();
  rows.unshift(row);
}

async function pullBody(id) {
  const key = str(id);
  if (!key) return [];
  const mark = writes;
  const answer = await api.get(`/api/sessions/${key}`);
  if (!answer || answer.ok === false) return bodies.get(key) || [];
  if (writes !== mark) return bodies.get(key) || [];
  const messages = arr(obj(answer).messages);
  bodies.set(key, messages);
  const header = obj(obj(answer).header);
  const found = rows.find((s) => str(s.id) === key);
  if (found) {
    if (str(header.title).trim()) found.title = str(header.title).trim();
    if (typeof header.pinned === 'boolean') found.pinned = header.pinned;
    found.messages = messages.length;
    if (str(header.updatedAt)) found.updatedAt = str(header.updatedAt);
  }
  return messages;
}

// One ask per boot: the headers, then the transcript of the chat this window is actually showing.
export async function loadSessions(openId) {
  if (listing) return rows;
  listing = true;
  try {
    const answer = await api.get('/api/sessions');
    if (answer && answer.ok !== false) rows = arr(obj(answer).sessions).filter((s) => str(obj(s).id).length > 0);
    const id = str(openId);
    if (id && !bodies.has(id)) await pullBody(id);
  } finally {
    listing = false;
  }
  return rows;
}

export async function loadSessionBody(id) {
  return pullBody(id);
}
