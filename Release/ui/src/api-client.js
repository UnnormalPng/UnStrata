/* The transport. It owns the wire and nothing else: no island is built here, no panel is painted
   here, and no other module is imported - state lives in ./state.js, the polls that read this
   transport live with the screens they paint. */

/* The native fetch, captured while this module is instantiated - before the entry patches
   window.fetch. Streaming and binary routes (the chat stream, a cue file, a wav upload) need the
   untouched fetch, so one copy is kept here and every module reads it from this file. */
export const nativeFetch = window.fetch.bind(window);

/* Transport health. A failure used to collapse into `{}`, which left the health pill reading "Idle"
   while the host was down - the reason was thrown away before anyone could paint it. The reason is
   kept here and handed to subscribers; this module still owns the wire and nothing else: it imports
   nothing, paints nothing, and a watcher that throws never breaks the wire. */
let lastFailure = null;
const watchers = new Set();
export function transportFailure() { return lastFailure; }
export function watchTransport(fn) {
    watchers.add(fn);
    return () => { watchers.delete(fn); };
  }
function reportTransport(path, reason, status) {
    lastFailure = { path, reason, status: num0(status), at: Date.now() };
    for (const fn of watchers) { try { fn(lastFailure); } catch { /* a watcher must not break the wire */ } }
  }
function num0(v) { const n = Number(v); return Number.isFinite(n) ? n : 0; }
function clearTransport() {
    // Stage 5C: ANY successful answer clears the last failure. The old rule (clear only when the
    // same path succeeded) kept a one-off refusal on one route poisoning the global "No host" pill
    // long after the host had answered other routes again.
    if (lastFailure) {
      lastFailure = null;
      for (const fn of watchers) { try { fn(null); } catch { /* a watcher must not break the wire */ } }
    }
  }
/* A failure still returns an object, so every caller that reads fields keeps working; `ok:false` and
   `error` are added so a caller that cares can tell a real answer from a dead wire. Stage 5C: only a
   DEAD WIRE marks the host down. An HTTP answer - even a 400 or a 404 - proves the host is alive and
   answering, so it must not trip the global "No host" pill; the sidebar telemetry used to drop to
   "No host / GPU unmeasured / RAM unmeasured" whenever the Models screen or the updater got a plain
   refusal or a slow route cut the watchdog. `dead` says which kind of failure this is. */
function failure(path, reason, status, dead) {
    if (dead !== false) reportTransport(path, reason, status);
    return { ok: false, error: reason, status: num0(status) };
  }

/* A refusal carries its own sentence (`{ error: { type, message } }` or `{ error: "..." }`), so the
   pill can name the cause instead of a bare status code. */
function reasonFrom(status, body) {
    const e = body && body.error;
    if (typeof e === 'string' && e.trim()) return e.trim();
    if (e && typeof e === 'object' && typeof e.message === 'string' && e.message.trim()) return e.message.trim();
    /* HOTFIX: several host doors spell their refusal reason under `reason` instead of `error`
       (the model check door among them). Reading that spelling keeps a refusal's own sentence on
       screen instead of collapsing it to the bare "the host answered 400". */
    if (body && typeof body.reason === 'string' && body.reason.trim()) return body.reason.trim();
    /* Night Stage B: the config, preset and updater doors spell their refusal under `note`. The
       Update door once printed the bare status while the host's own sentence sat unread in the
       body; reading the spelling keeps the cause on screen. */
    if (body && typeof body.note === 'string' && body.note.trim()) return body.note.trim();
    return `the host answered ${status}`;
  }
function readReason(r) {
    return r.text().then((text) => {
      try { return reasonFrom(r.status, JSON.parse(text)); } catch { return `the host answered ${r.status}`; }
    }).catch(() => `the host answered ${r.status}`);
  }

/* A watchdog on every fetch this transport makes: a host that stops answering must fail as a dead
   wire, not leave the poll that paints a screen hanging forever. Each request carries its own
   AbortController, so a slow route cannot cancel another one's answer and a cancelled request
   releases its timer in the same tick it rejects. The streaming routes take nativeFetch and are
   never cut here: a live answer is allowed to run as long as it keeps answering. */
const FETCH_TIMEOUT_MS = 8000;
/* The per-route watchdogs. The flat eight-second cut stranded every slow door: an engine load, a
   channel install or the model catalog scan legitimately outlives it, and the cut answer read as
   "the host is not answering" while the host was working fine. Each route class gets the ceiling
   its own work needs; everything else keeps the default. */
function timeoutForPath(path) {
    const p = String(path || '');
    /* The install and the load are the two long doors: a several-hundred-megabyte download and a
       multi-gigabyte weight read. Both may outlive five minutes on a slow disk, so the watchdog
       stands down for them and the screens read the live state from the progress poll instead. */
    if (p === '/api/engine/updater/install' || p === '/api/tools/bootstrap' || p === '/api/modules/runtime/install' || /\/api\/models\/.+\/(load|unload)$/.test(p)) {
        return 300000;
    }
    /* The managed runtime hash and the explicit MCP JSON-RPC probe have their own host-side work. */
    if (p === '/api/modules/runtime/verify' || p === '/api/modules/runtime/remove') {
        return 30000;
    }
    if (p === '/api/mcp/servers/probe') {
        return 15000;
    }
    /* The model catalog walks the weight trees; on a large shelf that is tens of seconds, not
       milliseconds. */
    if (p === '/api/models' || p.startsWith('/api/models?')) {
        return 30000;
    }
    /* Stage 5C: the price door walks every shard's header of a split pack in an external folder and
       reads the machine's own memory facts; on a slow disk that outlives the flat watchdog, and the
       cut answer used to read as a pricing failure. It gets the catalog's ceiling instead. */
    if (p === '/api/engine/moe-plan') {
        return 30000;
    }
    return FETCH_TIMEOUT_MS;
}
/* Package 3: the per-boot token. The host mints it once per launch from OS entropy and injects it
   into this window before any page script runs (`window.__UNSTRATA_BOOT_TOKEN__`); it is never
   served over HTTP and never written to disk. Mutations and guarded or sensitive reads require this
   token in addition to the origin firewall, so the transport attaches it to every request it makes.
   A page opened outside the host has no token and is refused by those doors rather than trusted on
   Origin alone. */
function bootToken() {
    const value = window.__UNSTRATA_BOOT_TOKEN__;
    return typeof value === 'string' && value ? value : '';
  }
function withBootToken(merged) {
    const token = bootToken();
    if (!token) return merged;
    const headers = merged.headers;
    if (!headers) {
      merged.headers = { 'x-unstrata-token': token };
    } else if (typeof Headers !== 'undefined' && headers instanceof Headers) {
      if (!headers.has('x-unstrata-token')) headers.set('x-unstrata-token', token);
    } else if (Array.isArray(headers)) {
      if (!headers.some((pair) => String(pair[0]).toLowerCase() === 'x-unstrata-token')) {
        merged.headers = headers.concat([['x-unstrata-token', token]]);
      }
    } else {
      const copy = Object.assign({}, headers);
      if (!Object.keys(copy).some((key) => key.toLowerCase() === 'x-unstrata-token')) {
        copy['x-unstrata-token'] = token;
      }
      merged.headers = copy;
    }
    return merged;
  }
/* The native fetch, with this boot's token already on it. A binary body - the dictation WAV - cannot
   go through the JSON helpers below, so it takes the untouched fetch, and the token with it: the door
   then never has to lean on the browser's Origin header to learn that the request left this window. */
export function authorizedFetch(path, init) {
    return nativeFetch(path, withBootToken(Object.assign({}, init || {})));
  }
function timed(path, init) {
    const controller = new AbortController();
    const merged = withBootToken(Object.assign({}, init || {}));
    merged.signal = controller.signal;
    const limitMs = timeoutForPath(path);
    const timer = setTimeout(() => { try { controller.abort(); } catch { /* already gone */ } }, limitMs);
    return fetch(path, merged)
      .then((r) => { clearTimeout(timer); return r; })
      .catch((e) => { clearTimeout(timer); return Promise.reject(e); });
}

export const api = {
    get: (path) => timed(path, { headers: { accept: 'application/json' } })
      .then((r) => {
        if (!r.ok) return readReason(r).then((reason) => failure(path, reason, r.status, false));
        return r.json()
          .then((body) => {
            if (!body || typeof body !== 'object') return failure(path, 'the host answered without a body', r.status, false);
            clearTransport(path);
            return body;
          })
          .catch(() => failure(path, 'the host answered, but not as JSON', r.status, false));
      })
      .catch((e) => failure(path, e && e.name === 'AbortError' ? `the host did not answer within ${Math.round(timeoutForPath(path) / 1000)}s` : 'the host is not answering', 0)),
    post: (path, body) => timed(path, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body || {}),
    }).then((r) => {
      if (!r.ok) return readReason(r).then((reason) => failure(path, reason, r.status, false));
      return r.json()
        .then((answer) => {
          if (!answer || typeof answer !== 'object') return failure(path, 'the host answered without a body', r.status, false);
          clearTransport(path);
          return answer;
        })
        .catch(() => failure(path, 'the host answered, but not as JSON', r.status, false));
    }).catch(() => failure(path, 'the host is not answering', 0)),
    /* DELETE is the verb the host uses to remove one named record (`DELETE /api/sessions/{id}`). A screen
       that offers Delete needs it; without it the only way to lose a chat was to delete its messages. */
    del: (path, body) => timed(path, {
      method: 'DELETE',
      headers: body === undefined ? { accept: 'application/json' } : { 'content-type': 'application/json', accept: 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    }).then((r) => {
      if (!r.ok) return readReason(r).then((reason) => failure(path, reason, r.status, false));
      return r.json()
        .then((answer) => {
          if (!answer || typeof answer !== 'object') return failure(path, 'the host answered without a body', r.status, false);
          clearTransport(path);
          return answer;
        })
        .catch(() => failure(path, 'the host answered, but not as JSON', r.status, false));
    }).catch(() => failure(path, 'the host is not answering', 0)),
    /* PATCH is the verb the host uses for an edit of one named record (`PATCH /api/skills/{name}`).
       Without it a switch on a screen had no way to write its own state. */
    patch: (path, body) => timed(path, {
      method: 'PATCH',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body || {}),
    }).then((r) => {
      if (!r.ok) return readReason(r).then((reason) => failure(path, reason, r.status, false));
      return r.json()
        .then((answer) => {
          if (!answer || typeof answer !== 'object') return failure(path, 'the host answered without a body', r.status, false);
          clearTransport(path);
          return answer;
        })
        .catch(() => failure(path, 'the host answered, but not as JSON', r.status, false));
    }).catch(() => failure(path, 'the host is not answering', 0)),
  };
  /* The permission table for the wire: which endpoint needs which switch. One copy lives here, in
     the transport, so the fetch wrapper, ./tool-exec.js and the tool card all read the same keys. */
  const TOOL_ROUTES = {
    '/api/tools/execute': ['execute_command', 'shell'],
    '/api/desktop/action': ['desktop_action', 'shell'],
    '/api/web/search': ['web_search', 'web'],
    '/api/web/read_page': ['web_read_page', 'web'],
    // The same route is the web-search alias or the local file seeker. asksWebSearch below
    // identifies the former; this entry covers the latter without leaving a permission gap.
    '/api/search': ['file_search', 'docs'],
    '/api/extract': ['doc_extract', 'docs'],
    '/api/tools/read_slice': ['read_slice', 'docs'],
    '/api/tools/fast_search': ['fast_search', 'docs'],
    '/api/tools/read_skill': ['read_skill', 'docs'],
    // The two write doors sit under the same family switch as the file reader: the plate labels that
    // family "Documents and files", and a person who let the loop read a file has already accepted
    // that this loop works on files. A refusal is answered by ./tool-exec.js before any request leaves.
    '/api/tools/multi_edit': ['multi_edit', 'docs'],
    '/api/tools/write_file': ['write_file', 'docs'],
    // Package 2: undo_edit puts bytes back on the disk, so it sits under the same family switch as the
    // two write doors it reverses. static_check only reads a named file and runs the gates over it, so
    // like the verification trio it is never gated by a switch.
    '/api/tools/undo_edit': ['undo_edit', 'docs'],
    '/api/tools/static_check': ['static_check', 'verify'],
    // The verification trio is read-only: it never spawns, never writes, so no switch gates it.
    '/api/tools/compute_verify': ['compute_verify', 'verify'],
    '/api/tools/data_probe': ['data_probe', 'verify'],
    '/api/tools/sys_probe': ['sys_probe', 'verify'],
  };
  /* The gated families, and the snapshot of the host's choice for them. The switches are a host
     preference (data_dir/ui_prefs.json), read once at boot by ./src/prefs.js, which pushes the answer
     here: the fetch patch gates a request synchronously and cannot await a door. No snapshot means the
     host has not answered yet, so nothing is blocked - the same behavior a missing switch had. */
  const TOOL_GATE_KINDS = ['shell', 'web', 'docs'];
  let toolPerms = null;
  export function setToolPermissions(value) {
    if (!Array.isArray(value)) {
      toolPerms = null;
      return;
    }
    toolPerms = value.map((kind) => String(kind)).filter((kind) => TOOL_GATE_KINDS.includes(kind));
  }
  export function toolPermissionOn(kind) {
    if (!TOOL_GATE_KINDS.includes(kind)) return true;
    if (toolPerms === null) return true;
    return toolPerms.includes(kind);
  }
  // A plain function declaration, not a const arrow: the entry patches window.fetch after this
  // module is instantiated, and a declaration is initialised at instantiation time.
  function asksWebSearch(path, init) {
    if (path === '/api/web/search') return true;
    if (path !== '/api/search') return false;
    if (!init || String(init.method || 'GET').toUpperCase() !== 'POST') return false;
    let body = null;
    try { body = JSON.parse(String(init.body || '')); } catch { return false; }
    if (!body || typeof body !== 'object' || Array.isArray(body)) return false;
    const engine = String(body.engine || '');
    if (engine === 'web' || engine === 'exa') return true;
    if (engine) return false;
    if (String(body.q || '').trim() || String(body.pattern || '').trim()) return false;
    return String(body.query || '').trim() !== '';
  }
export function toolGateFor(path, init) {
    if (asksWebSearch(path, init)) return toolPermissionOn('web') ? null : 'exa_search';
    const route = TOOL_ROUTES[path];
    if (!route) return null;
    return toolPermissionOn(route[1]) ? null : route[0];
  }

export { reportTransport };
