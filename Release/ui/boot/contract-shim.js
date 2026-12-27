/* Boot script, loaded as a classic script by index.html in the same order these blocks
   used to sit inline. They are separate files now because the window carries a strict
   Content-Security-Policy that allows no inline script at all. */
/* Contract shim, mounted before the module graph. The screens read lists straight off the wire
   (`/api/models` -> variants, `/api/serving` -> instances, `/api/skills` -> the list itself),
   with no guards of their own. A response missing one of those fields would throw inside the
   painter and leave the screen blank, so a missing list becomes an empty array here and a body
   that is not JSON becomes the host's idle contract. Streaming routes are passed through
   untouched: their body is a live stream, and reading it once would kill the reply. */
(() => {
  const NEED = [
    ['/v1/models', ['data']],
    ['/api/models', ['variants', 'downloads']],
    ['/api/serving', ['instances', 'requests']],
    ['/api/native', ['instances', 'jobs']],
    ['/api/model-providers', ['connections', 'providers', 'discovered']],
    ['/api/runtime', ['instances']],
    // The Monitor screen reads nested readings without a guard (`R.context.maxTokens`,
    // `R.expertCache.used`, `R.hardware.ramTotalGb`, `R.queue.waiting`, `R.totals.tokensOut`),
    // so the idle contract carries those objects with zeros and the screen renders
    // "nothing measured" instead of throwing.
    ['/api/monitor', ['requests', 'instances', 'expert'], {
      beginner: { contextLength: '32k' },
      context: { maxTokens: 0, used: 0 },
      expertCache: { used: 0 },
      hardware: { diskReadGbs: 0, diskWriteMbs: 0, ramTotalGb: 0, ramUsedGb: 0 },
      queue: { running: 0, waiting: 0 },
      totals: { decodeMs: 0, promptMs: 0, tokensOut: 0, uncachedTokens: 0 },
    }, { phaseLabel: 'Stopped' }],
    ['/api/engine', ['expert'], { beginner: { contextLength: '32k' } }],
    ['/api/projects', ['folders', 'unfiled']],
    ['/api/workspaces', ['workspaces', 'sessions']],
    ['/api/skills', []],
    ['/api/image-models', ['models']],
    // The boot probe reads ten routes at once (setup, hardware, models, engine, serving,
    // monitor, skills, providers, image-models, runtime) and then workspaces. A route the host
    // does not answer used to come back as an HTML error page or an empty 404 body, which the
    // client tried to parse as JSON. Every route the app reads is listed here, so an idle boot
    // answers JSON instead of markup.
    ['/api/hardware', ['gpus'], { memory: {} }],
    ['/api/tasks', ['tasks']],
    ['/api/agent/pending', ['pending', 'agents']],
    ['/api/app/mode', []],
    ['/api/voice/availability', []],
    ['/api/directive', []],
    ['/api/memories', ['files']],
    ['/api/search', ['results']],
    ['/api/window', []],
    ['/api/engine/config', ['values'], { values: {} }],
    ['/api/engine/logs', ['lines']],
    // The Monitor's log tail is this native route. It stays honest: an empty tail is the host's
    // own answer, and a refusal must reach the screen as the host's sentence. No key is forced
    // here - `log` is a string, and forcing it to a list is what made the tail read empty.
    ['/api/native/logs', []],
    ['/api/native/operations', ['jobs']],
    ['/api/sessions', ['sessions']],
    // A first visit that landed on #/setup must not paint a wizard over the screen. The host
    // answers complete/dismissed already; a 404 or an empty body used to leave those fields
    // missing, so the defaults below are the host's own answer and the app opens on Chat.
    ['/api/setup', ['steps'], { choices: {} }, { complete: true, dismissed: true, flowVersion: 2 }],
  ];
  const pathOf = (url) => {
    try { return new URL(url, location.origin).pathname; } catch { return String(url); }
  };
  const repair = (body, keys, objects, scalars) => {
    // A host that answers with a list (e.g. /api/skills -> the skill array) is passed through
    // untouched: wrapping a list into an object is what made the Skills screen throw.
    if (Array.isArray(body)) return JSON.stringify(body);
    const fixed = body && typeof body === 'object' ? body : {};
    for (const key of keys) {
      if (!Array.isArray(fixed[key])) fixed[key] = [];
    }
    // Some panels read a nested object without a guard (`engine.beginner.contextLength`),
    // so a missing object is filled with the value this host declares.
    for (const [key, defaults] of Object.entries(objects || {})) {
      if (!fixed[key] || typeof fixed[key] !== 'object') {
        fixed[key] = { ...defaults };
      } else {
        for (const [k, v] of Object.entries(defaults)) {
          if (fixed[key][k] === undefined || fixed[key][k] === null) fixed[key][k] = v;
        }
      }
    }
    // Scalar facts the flow gate reads (`setup.complete`, `setup.dismissed`). Only a missing
    // value is filled; a host that answered false keeps its own answer.
    for (const [key, value] of Object.entries(scalars || {})) {
      if (fixed[key] === undefined || fixed[key] === null) fixed[key] = value;
    }
    return JSON.stringify(fixed);
  };
  /* The API surface never answers with markup. `/api/*` and `/v1/*` are JSON routes; a stopped
     host or a plain static server answers them with an HTML error page, an empty 404 or a 501
     from a POST nobody implemented. A JSON answer is handed back untouched - no buffering, no
     re-read, no rebuilt Response - so the normal path costs nothing. Only a body that is not
     JSON is normalised into the idle contract. */
  const API_PATH = /^\/(api|v1)\//;
  const STREAMING = new Set(['/api/chat', '/api/chat/stream', '/api/chat/raw', '/api/events', '/api/voice/transcribe']);
  const isJson = (res) => (res.headers.get('content-type') || '').includes('json');
  // Routes the native screens read the wire themselves (./src/native.js) keep the host's status,
  // so a refusal paints the host's own sentence rather than a board of zeros: `/api/tasks`,
  // `/api/skills`, the engine doors, the tool list, the typefaces. `/api/engine` itself is not
  // honest - it is the boot contract, and a host that is not answering paints as stopped.
  const HONEST = new Set(['/api/monitor', '/api/tasks', '/api/tasks/save', '/api/skills', '/api/agent/pending', '/api/native/logs', '/api/engine/start', '/api/engine/stop', '/api/engine/restart', '/api/agent/tools', '/api/fonts', '/api/ui/settings', '/api/turn/versions', '/api/turn/versions/save', '/api/run/settings', '/api/run/settings/save', '/api/roles', '/api/roles/ask', '/api/roles/run', '/api/native/clipboard', '/api/native/window', '/api/native/diff']);
  // The model family is one route with a name at the end, so every variant of it keeps the
  // host's status: a missing model is the host's sentence, not a board of zeros.
  const honest = (path) => HONEST.has(path) || path === '/api/models' || path.startsWith('/api/models/');
  const STOPPED = {
    status: 'stopped',
    is_local: true,
    model_loaded: false,
    ready: false,
    connection: 'offline',
    phase: 'Stopped',
    note: 'The engine is stopped. Nothing on this machine is loading.',
    variants: [], downloads: [], instances: [], requests: [], jobs: [],
    workspaces: [], sessions: [], folders: [], unfiled: [], models: [], data: [],
    tasks: [], pending: [], agents: [], results: [], lines: [], files: [],
    connections: [], providers: [], discovered: [], expert: [],
    beginner: { contextLength: '32k' }, steps: [],
  };
  const jsonBody = (value, status) => new Response(JSON.stringify(value), {
    // The status stays honest: a route nobody answered is still a failed route. Only the BODY
    // is normalised, so the client never parses markup.
    status: status || 502,
    statusText: status && status !== 502 ? 'Failed' : 'Not available',
    headers: { 'content-type': 'application/json', 'cache-control': 'no-store' },
  });
  const orig = window.fetch.bind(window);
  window.fetch = (input, init) => {
    const url = String(typeof input === 'string' ? input : (input && input.url) || '');
    const path = pathOf(url);
    const out = orig(input, init);
    if (STREAMING.has(path) || !API_PATH.test(path)) return out;
    const hit = NEED.find(([p]) => path === p);
    if (!hit) {
      return out.then((res) => {
        if (!res) return res;
        if (isJson(res)) return res;
        return res.text().then((raw) => {
          let body = null;
          try { body = JSON.parse(raw || 'null'); } catch { body = null; }
          if (body !== null) return res;
          // A body that is not JSON at all becomes the idle contract, because the client cannot
          // parse markup. An honest route keeps its failing status.
          return jsonBody(STOPPED, honest(path) ? res.status : 200);
        });
      });
    }
    // A Response body can be consumed exactly once, so a repaired answer is always a NEW
    // Response built from one read of the text. A 404 whose body is plain text becomes the
    // repaired contract, not a corpse.
    return out.then((res) => {
      if (!res || !res.ok) return res;
      return res.text().then((raw) => {
        let body = null;
        try { body = JSON.parse(raw || 'null'); } catch { body = null; }
        const ok = res.ok && body !== null;
        const status = ok ? res.status : (honest(path) ? (res.status || 502) : 200);
        return new Response(repair(body, hit[1], hit[2], hit[3]), {
          status,
          statusText: ok ? res.statusText : (status === 200 ? 'OK' : 'Not available'),
          headers: { 'content-type': 'application/json', 'cache-control': 'no-store' },
        });
      });
    });
  };
})();
