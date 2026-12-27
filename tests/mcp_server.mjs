/* MCP server for UnStrata - a second door into the host API for any MCP client.
   Zero dependencies, Node 20+. Transport: stdio, JSON-RPC 2.0 (the MCP wire).
   Auth: the host's boot token, read from UNSTRATA_V2_BOOT_TOKEN - the same token
   every host door demands; the server refuses to start without it.

   The server is a thin, honest bridge: every tool maps 1:1 to an existing host
   route, and a fact the host did not answer comes back as the host's own words,
   never as a guess painted here.

   Usage:
     UNSTRATA_V2_API=http://127.0.0.1:PORT UNSTRATA_V2_BOOT_TOKEN=TOKEN node tests/mcp_server.mjs
     node tests/mcp_server.mjs --selftest        (no host needed; exercises the wire)

   Exit 0 = the wire answered every frame correctly in selftest mode. */

import readline from 'node:readline';
import net from 'node:net';
import { lookup } from 'node:dns/promises';

let API = (process.env.UNSTRATA_V2_API || '').replace(/\/+$/, '');
let TOKEN = process.env.UNSTRATA_V2_BOOT_TOKEN || '';
let validatedApi = '';
/* API and TOKEN are bindings, not constants: the selftest below swaps them for
   a stub and restores them, which is the only reason they are not const. */

/* ---------- argument containment ----------
   Every id an MCP client hands a tool travels into a host URL path or body. The
   law here is strict: an id is 1-128 characters of [A-Za-z0-9._-], must not start
   with a dot (so ".." and any dotfile shape is out), and must not contain ".."
   anywhere (no traversal even after a percent-decode on the far side). Anything
   else - a path, a UNC share, an NTFS alternate data stream, a junction hop -
   is refused before a request leaves this process. */
const ID_SHAPE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
function safeId(value, what) {
  const s = String(value ?? '');
  if (!ID_SHAPE.test(s) || s.includes('..')) {
    throw new Error(`refusing "${what}": an id is 1-128 characters of letters, digits, dot, underscore or dash and never starts with a dot or contains ".."`);
  }
  return s;
}
/* The arguments of one call must be a plain object: an array, a string or null is
   a client that got the wire wrong, and reading a member off it is how a shape
   mistake becomes a crash. */
function plainArgs(params) {
  const args = params && params.arguments;
  if (args === undefined || args === null) return {};
  if (typeof args !== 'object' || Array.isArray(args)) {
    throw new Error('arguments must be a JSON object');
  }
  return args;
}
/* The timeout law: a read is answered or abandoned in 30 seconds; a turn the model
   writes gets 5 minutes. A host that never answers releases the client instead of
   pinning the stream open forever. */
const READ_TIMEOUT_MS = 30_000;
const TURN_TIMEOUT_MS = 300_000;

/* ---------- the tool table: one row per host route ----------
   Each tool states its host method, its path template, and how the MCP arguments
   map onto the call. A tool that needs a body posts JSON; a read posts nothing.
   A row may declare `category`: the family name the host Settings Tools pane
   spells (shell, web, docs). Before dispatch the server checks the family against
   the host's own toolPermissions preference, so a category the person switched
   off is refused here exactly as the window refuses it - the bridge never runs a
   tool the Settings pane has switched off. */
const TOOLS = [
  {
    name: 'engine_status',
    description: 'The engine the host holds right now: loaded flag, weights, port, speed. Read-only.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    call: () => ({ method: 'GET', path: '/api/engine' })
  },
  {
    name: 'engine_start',
    description: 'Start the engine with the run config on disk. The host applies its own weight-aware admission guard; a refusal comes back as the host sentence.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    call: () => ({ method: 'POST', path: '/api/engine/start' })
  },
  {
    name: 'engine_stop',
    description: 'Stop the running engine and release its port. Refuses nothing the host would not refuse.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    call: () => ({ method: 'POST', path: '/api/engine/stop' })
  },
  {
    name: 'models_list',
    description: 'The models this disk holds, with size and quant as the host names them.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    call: () => ({ method: 'GET', path: '/api/models' })
  },
  {
    name: 'sessions_list',
    description: 'The saved chats, newest first, with the host own titles and timestamps.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    call: () => ({ method: 'GET', path: '/api/sessions' })
  },
  {
    name: 'session_read',
    description: 'One saved chat, messages as text. Argument: id (string, required).',
    inputSchema: {
      type: 'object',
      properties: { id: { type: 'string', description: 'The session id the host listed.' } },
      required: ['id'],
      additionalProperties: false
    },
    call: (a) => ({ method: 'GET', path: `/api/sessions/${encodeURIComponent(safeId(a.id, 'session id'))}` })
  },
  {
    name: 'chat_send',
    description: 'One turn in a chat: the host runs the model and answers. Arguments: text (string, required), session (string, optional - a fresh chat when absent).',
    inputSchema: {
      type: 'object',
      properties: {
        text: { type: 'string', description: 'The user turn to send.' },
        session: { type: 'string', description: 'Existing session id, or omit for a fresh chat.' }
      },
      required: ['text'],
      additionalProperties: false
    },
    /* A turn the model writes takes as long as it takes: the ceiling is five
       minutes, not the thirty seconds a read gets. */
    longTurn: true,
    call: (a) => {
      const text = typeof a.text === 'string' ? a.text : '';
      if (!text.trim()) throw new Error('chat_send needs text: a non-empty string');
      const body = { text };
      if (a.session !== undefined && a.session !== null && a.session !== '') {
        body.sessionId = safeId(a.session, 'session id');
      }
      return { method: 'POST', path: '/api/chat', body };
    }
  },
  {
    name: 'tools_list',
    description: 'The agent tools this host serves, each with its enabled flag.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    call: () => ({ method: 'GET', path: '/api/agent/tools' })
  },
  {
    name: 'budget_counters',
    description: 'The machine facts the Monitor screen reads: VRAM, RAM, context, temperatures.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
    call: () => ({ method: 'GET', path: '/api/monitor' })
  }
];

/* ---------- the wire ----------
   One JSON object per line, in and out. A frame that is not JSON is answered with
   a parse error and the stream stays alive: a client that typo one frame must not
   lose the session. */
function send(frame) {
  process.stdout.write(JSON.stringify(frame) + '\n');
}

function ok(id, result) {
  const frame = { jsonrpc: '2.0', id, result };
  send(frame);
  return frame;
}

function fail(id, code, message) {
  const frame = { jsonrpc: '2.0', id, error: { code, message } };
  send(frame);
  return frame;
}

const PARSE_ERROR = -32700;
const INVALID_REQUEST = -32600;
const METHOD_NOT_FOUND = -32601;
const INTERNAL = -32603;
/* One frame is one request: 1 MB is far past any honest JSON-RPC ask this bridge
   serves (the largest body is a chat turn) and far short of a memory flood. */
const MAX_FRAME_BYTES = 1_048_576;

/* The MCP method table. initialize answers the protocol handshake; tools/list and
   tools/call are the working doors; the rest of the MCP surface is intentionally
   absent - this server offers tools only, no prompts, no resources over the wire
   (the resources in the design doc are a later cut). */
async function handle(frame) {
  const { id, method, params } = frame || {};
  if (frame === null || typeof frame !== 'object' || typeof method !== 'string') {
    return fail(id ?? null, INVALID_REQUEST, 'a frame is an object with a string method');
  }
  if (method === 'initialize') {
    return ok(id, {
      protocolVersion: (params && params.protocolVersion) || '2024-11-05',
      capabilities: { tools: {} },
      serverInfo: { name: 'unstrata', version: '2.1.0' }
    });
  }
  if (method === 'notifications/initialized' || method === 'initialized') {
    return null; /* a notification: no answer, the stream just continues */
  }
  if (method === 'tools/list') {
    return ok(id, {
      tools: TOOLS.map((t) => ({ name: t.name, description: t.description, inputSchema: t.inputSchema }))
    });
  }
  if (method === 'tools/call') {
    const name = params && params.name;
    const tool = TOOLS.find((t) => t.name === name);
    if (!tool) return fail(id, METHOD_NOT_FOUND, `unknown tool "${name}"`);
    let args = null;
    try {
      args = plainArgs(params);
      /* The Settings law: a tool that declares a gated family is refused here when
         the person switched that family off in the host's Settings Tools pane. The
         answer rides the host's own preference door, cached for PrefsTtlMs so a
         burst of calls costs one read. A host that cannot answer leaves the family
         ungated - the tool table holds no file or shell doors, so the only families
         a row could ever declare are the three the pane spells. */
      if (tool.category) {
        const allowed = await allowedToolFamilies();
        if (allowed !== null && !allowed.includes(tool.category)) {
          throw new Error(`tool "${name}" is switched off: the family "${tool.category}" is not allowed in Settings -> Tools`);
        }
      }
      const call = tool.call(args);
      const answer = await hostFetch(call, tool.longTurn ? TURN_TIMEOUT_MS : READ_TIMEOUT_MS);
      const text = typeof answer === 'string' ? answer : JSON.stringify(answer, null, 2);
      return ok(id, { content: [{ type: 'text', text }], isError: false });
    } catch (err) {
      /* A refusal is a result, not a protocol failure: the client reads the host's
         own sentence and decides. isError marks it for the model, the wire stays whole. */
      return ok(id, { content: [{ type: 'text', text: String((err && err.message) || err) }], isError: true });
    }
  }
  return fail(id, METHOD_NOT_FOUND, `method "${method}" is not served`);
}

/* ---------- the Settings law for gated families ----------
   The host stores the allowed tool families at GET /api/ui/settings. The read is
   cached so a burst costs one request; a failed read yields null ("no answer, no
   invented refusal"), which the caller reads as "the pane has not switched this
   family off as far as we know". */
const PrefsTtlMs = 5000;
let prefsCache = null;
let prefsReadAt = 0;
async function allowedToolFamilies() {
  const now = Date.now();
  if (prefsCache !== null && now - prefsReadAt < PrefsTtlMs) return prefsCache;
  try {
    const answer = await hostFetch({ method: 'GET', path: '/api/ui/settings' }, READ_TIMEOUT_MS);
    const list = answer && Array.isArray(answer.toolPermissions) ? answer.toolPermissions : null;
    if (Array.isArray(list)) {
      prefsCache = list.map(String);
      prefsReadAt = now;
    }
    return prefsCache;
  } catch {
    return prefsCache;
  }
}

/* ---------- the host door ----------
   The API must be a loopback HTTP origin. Literal addresses are checked directly; a hostname is
   accepted only when every DNS answer is 127.0.0.1 or ::1. The boot token is mandatory, and redirects
   are errors rather than an opportunity to leave that origin. */
function loopbackAddress(address) {
  return address === '127.0.0.1' || address === '::1';
}

async function validateApi() {
  if (!API) throw new Error('UNSTRATA_V2_API is not set; there is no host to ask');
  if (!TOKEN) throw new Error('UNSTRATA_V2_BOOT_TOKEN is required');
  let url;
  try { url = new URL(API); } catch { throw new Error('UNSTRATA_V2_API is not a valid URL'); }
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password) {
    throw new Error('UNSTRATA_V2_API must be an HTTP(S) URL without userinfo');
  }
  const host = url.hostname.replace(/^\[|\]$/g, '');
  if (net.isIP(host)) {
    if (!loopbackAddress(host)) throw new Error('UNSTRATA_V2_API must use a loopback IP');
  } else {
    const addresses = await lookup(host, { all: true });
    if (!addresses.length || addresses.some((entry) => !loopbackAddress(entry.address))) {
      throw new Error('UNSTRATA_V2_API hostname must resolve only to loopback addresses');
    }
  }
  return url;
}

async function ensureApi() {
  if (validatedApi === API) {
    if (!TOKEN) throw new Error('UNSTRATA_V2_BOOT_TOKEN is required');
    return new URL(API);
  }
  const url = await validateApi();
  validatedApi = API;
  return url;
}

/* The boot token rides as the header the host checks. A non-200 answer is returned
   as text with its status, never retried: the API error sentinel law - a failing
   endpoint is reported once and the loop stops, it never spins. */
async function hostFetch(call, timeoutMs = READ_TIMEOUT_MS) {
  const base = await ensureApi();
  const target = new URL(call.path, base);
  if (target.origin !== base.origin) throw new Error('the host call left the validated loopback origin');
  const headers = { 'content-type': 'application/json', 'x-unstrata-token': TOKEN };
  const res = await fetch(target, {
    method: call.method,
    headers,
    body: call.body ? JSON.stringify(call.body) : undefined,
    redirect: 'error',
    /* The abandonment law: a host that stops answering releases the caller instead
       of pinning the stream open. The ceiling is a ceiling - an answer inside it
       is untouched. */
    signal: AbortSignal.timeout(timeoutMs)
  });
  const body = await res.text();
  if (!res.ok) throw new Error(`host answered ${res.status} on ${call.method} ${call.path}: ${body.slice(0, 400)}`);
  try { return JSON.parse(body); } catch { return body; }
}

/* ---------- stdio loop ---------- */
async function serveStdio() {
  try {
    await ensureApi();
  } catch (err) {
    process.stderr.write(`mcp_server: ${String((err && err.message) || err)}\n`);
    process.exit(2);
  }
  const rl = readline.createInterface({ input: process.stdin });
  rl.on('line', async (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    /* The frame ceiling: one JSON-RPC frame is a request, not a torrent. A line
       past the ceiling is refused with a parse error and the stream lives on, so a
       client that floods the pipe cannot grow this process without bound. */
    if (trimmed.length > MAX_FRAME_BYTES) {
      return fail(null, INVALID_REQUEST, `frame exceeds the ${MAX_FRAME_BYTES} byte ceiling`);
    }
    let frame = null;
    try { frame = JSON.parse(trimmed); } catch {
      return fail(null, PARSE_ERROR, 'the line is not JSON');
    }
    try {
      const answer = await handle(frame);
      if (answer) send(answer);
    } catch (err) {
      fail(frame && frame.id, INTERNAL, String((err && err.message) || err));
    }
  });
}

/* ---------- selftest: the wire without a host ----------
   Drives the full handshake and one of every tool shape against a stub, and checks
   the refusals too: a bad line, an unknown method, an unknown tool. Exits non-zero
   on the first miss, so this doubles as a contract test. */
async function selftest() {
  const savedApi = API;
  const savedToken = TOKEN;
  validatedApi = '';
  API = 'http://127.0.0.1:1/stub';
  TOKEN = 'stub-token';
  let miss = 0;
  const check = (name, cond, detail) => {
    if (!cond) { miss++; console.log(`FAIL  ${name}  [${detail}]`); }
    else console.log(`PASS  ${name}`);
  };
  TOKEN = '';
  const missingToken = await handle({ jsonrpc: '2.0', id: 90, method: 'tools/call', params: { name: 'engine_status', arguments: {} } });
  check('the boot token is mandatory', missingToken && missingToken.result && missingToken.result.isError === true && /BOOT_TOKEN/.test(missingToken.result.content[0].text), JSON.stringify(missingToken));
  TOKEN = 'stub-token';
  API = 'https://example.com';
  validatedApi = '';
  const foreignApi = await handle({ jsonrpc: '2.0', id: 91, method: 'tools/call', params: { name: 'engine_status', arguments: {} } });
  check('a non-loopback API is refused before fetch', foreignApi && foreignApi.result && foreignApi.result.isError === true, JSON.stringify(foreignApi));
  API = 'http://127.0.0.1:1/stub';
  validatedApi = '';
  /* Stub the host: every route answers a fixed sentence so the tool path is proven
     without a running engine. */
  /* A stub host URL so the tool path runs without a live engine; the fetch
     stub below answers it, nothing ever touches a real socket. */
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (url, opts) => ({
    ok: true,
    status: 200,
    text: async () => JSON.stringify({ stub: true, url: String(url), method: opts && opts.method })
  });
  const init = await handle({ jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2024-11-05' } });
  check('initialize answers the handshake', init && init.result && init.result.serverInfo.name === 'unstrata', JSON.stringify(init));
  const list = await handle({ jsonrpc: '2.0', id: 2, method: 'tools/list' });
  check('tools/list carries every tool', list && list.result.tools.length === TOOLS.length, `got ${list && list.result.tools && list.result.tools.length}`);
  const note = await handle({ jsonrpc: '2.0', method: 'notifications/initialized' });
  check('a notification gets no answer', note === null, JSON.stringify(note));
  for (const t of TOOLS) {
    const args = t.name === 'session_read' ? { id: 'abc' } : t.name === 'chat_send' ? { text: 'hi' } : {};
    const res = await handle({ jsonrpc: '2.0', id: 3, method: 'tools/call', params: { name: t.name, arguments: args } });
    check(`tool ${t.name} rides the wire`, res && res.result && Array.isArray(res.result.content) && res.result.isError === false, JSON.stringify(res));
  }
  const badTool = await handle({ jsonrpc: '2.0', id: 4, method: 'tools/call', params: { name: 'nope', arguments: {} } });
  check('an unknown tool is refused', badTool && badTool.error && badTool.error.code === METHOD_NOT_FOUND, JSON.stringify(badTool));
  /* The containment law: an id that tries to walk the path is refused before the
     request leaves, and a non-object argument shape is refused too. */
  let fetches = 0;
  globalThis.fetch = async () => { fetches += 1; return { ok: true, status: 200, text: async () => '{}' }; };
  const walk = await handle({ jsonrpc: '2.0', id: 7, method: 'tools/call', params: { name: 'session_read', arguments: { id: '../../etc/passwd' } } });
  check('a traversal id is refused', walk && walk.result && walk.result.isError === true && /refusing/.test(walk.result.content[0].text), JSON.stringify(walk));
  const dotStart = await handle({ jsonrpc: '2.0', id: 8, method: 'tools/call', params: { name: 'session_read', arguments: { id: '..hidden' } } });
  check('a dot-led id is refused', dotStart && dotStart.result && dotStart.result.isError === true, JSON.stringify(dotStart));
  const badShape = await handle({ jsonrpc: '2.0', id: 9, method: 'tools/call', params: { name: 'session_read', arguments: 'abc' } });
  check('non-object arguments are refused', badShape && badShape.result && badShape.result.isError === true && /object/.test(badShape.result.content[0].text), JSON.stringify(badShape));
  const noText = await handle({ jsonrpc: '2.0', id: 10, method: 'tools/call', params: { name: 'chat_send', arguments: { text: '   ' } } });
  check('an empty turn is refused', noText && noText.result && noText.result.isError === true, JSON.stringify(noText));
  check('refusals never reached the host', fetches === 0, `fetches=${fetches}`);
  /* Wave 5 chaos: malformed frames must come back as clean refusals, never a crash. An array is
     not a frame, an object id still gets an answer, and an id past the length ceiling is refused
     by the shape law before any request leaves. */
  const arrFrame = await handle([1, 2, 3]);
  check('an array frame is an invalid request', arrFrame && arrFrame.error && arrFrame.error.code === INVALID_REQUEST, JSON.stringify(arrFrame));
  const objId = await handle({ jsonrpc: '2.0', id: { deep: true }, method: 'initialize' });
  check('an object id still answers the handshake', objId && objId.result && objId.result.serverInfo.name === 'unstrata', JSON.stringify(objId).slice(0, 120));
  const longId = await handle({ jsonrpc: '2.0', id: 11, method: 'tools/call', params: { name: 'session_read', arguments: { id: 'a'.repeat(200) } } });
  check('an over-long id is refused by the shape law', longId && longId.result && longId.result.isError === true, JSON.stringify(longId).slice(0, 120));
  const badMethod = await handle({ jsonrpc: '2.0', id: 5, method: 'bogus/method' });
  check('an unknown method is refused', badMethod && badMethod.error && badMethod.error.code === METHOD_NOT_FOUND, JSON.stringify(badMethod));
  /* The refusal path: a host that answers 503 must come back as isError content, once. */
  globalThis.fetch = async () => ({ ok: false, status: 503, text: async () => 'service standby' });
  const refused = await handle({ jsonrpc: '2.0', id: 6, method: 'tools/call', params: { name: 'engine_status', arguments: {} } });
  check('a failing host is one honest refusal', refused && refused.result && refused.result.isError === true && /503/.test(refused.result.content[0].text), JSON.stringify(refused));
  globalThis.fetch = realFetch;
  API = savedApi;
  TOKEN = savedToken;
  console.log(miss ? `${miss} MISS(ES)` : 'selftest clean');
  process.exit(miss ? 1 : 0);
}

if (process.argv.includes('--selftest')) {
  await selftest();
} else {
  await serveStdio();
}