/* Full-stack E2E: the real app on a small model - zero dependencies, Node 20+.
   Launches an ISOLATED copy of the release exe in %TEMP% (its own data folder, its own engine port,
   its own single-instance tag), points its run config at a small GGUF, raises the engine through the
   chat's own auto-raise, and drives the real WebView2 over the DevTools protocol. It proves the whole
   chain a user actually walks: a message raises the engine, the answer streams into the bubble with
   its own numbers, a tool call runs through the loop and the turn's activity bar counts it, and the
   bar survives a reload from the host's session file.

   Usage:  node tests/engine_app_e2e_test.mjs [--model=PATH] [--keep] [--allow-skip]
     --model=PATH  the small GGUF to run (or UNSTRATA_SMALL_MODEL)
     --keep        leave the isolated instance and its folder for inspection
     --allow-skip  permit prerequisite or conditional skips; otherwise they are failures
   Exit 0 = every check passed; skipped checks require --allow-skip. */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = process.env.UNSTRATA_QA_REPO ? path.resolve(process.env.UNSTRATA_QA_REPO) : path.resolve(HERE, '..');
const ARG_MODEL = process.argv.find((a) => a.startsWith('--model='));
const KEEP = process.argv.includes('--keep');
const ALLOW_SKIP = process.argv.includes('--allow-skip');
const MODEL = ARG_MODEL ? ARG_MODEL.slice('--model='.length) : (process.env.UNSTRATA_SMALL_MODEL || '');
const EXE = path.join(REPO, 'src-tauri', 'target', 'release', 'unstrata_v2.exe');
const EXE_FALLBACK = path.join(REPO, 'Release', 'unstrata.exe');
/* The boot token this run names for its isolated instance: the host reads it from the
   environment (compat gate, new_boot_token), the transcript reads demand it from this
   non-browser client, and every raw ask below carries it. A fixed test value - the
   instance lives in %TEMP% with its own tag and dies with the run. */
const E2E_BOOT_TOKEN = 'e2e-boot-token-0123456789abcdef';

const results = [];
const skipped = [];
function check(name, ok, detail) {
  results.push({ name, ok: !!ok, detail: String(detail ?? '') });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail !== undefined ? `  [${detail}]` : ''}`);
}
/* A check that cannot run - because a registered finding keeps the path unwired, or because a
   small model answered a tool ask in prose - is named and skipped. It fails by default; pass
   --allow-skip to permit it explicitly, with the reason preserved for the next run. */
function skip(name, detail) {
  skipped.push({ name, detail: String(detail ?? '') });
  console.log(`SKIP  ${name}${detail !== undefined ? `  [${detail}]` : ''}`);
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function freePort() {
  return new Promise((resolve, rej) => {
    const srv = net.createServer();
    srv.once('error', rej);
    srv.listen(0, '127.0.0.1', () => {
      const port = srv.address().port;
      srv.close(() => resolve(port));
    });
  });
}

async function waitFor(name, fn, timeoutMs, everyMs = 400) {
  const deadline = Date.now() + timeoutMs;
  let last = null;
  while (Date.now() < deadline) {
    try {
      const v = await fn();
      if (v) return v;
      last = v;
    } catch (err) {
      last = String(err && err.message || err);
    }
    await sleep(everyMs);
  }
  console.log(`  [${name}] timed out (last: ${JSON.stringify(last).slice(0, 200)})`);
  return null;
}

class CDP {
  constructor(ws) {
    this.ws = ws;
    this.next = 1;
    this.pending = new Map();
    this.events = [];
    ws.addEventListener('message', (m) => {
      let msg = null;
      try { msg = JSON.parse(String(m.data)); } catch { return; }
      if (msg.id && this.pending.has(msg.id)) {
        const { res, rej } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) rej(new Error(`${msg.error.message}: ${JSON.stringify(msg.error.data || {})}`));
        else res(msg.result);
      } else if (msg.method) {
        this.events.push(msg);
        // The cap is generous: a 240 s wait with the UI's polling floods the ring, and an early
        // response (the chat stream's own) must not be evicted before the post-mortem reads it.
        if (this.events.length > 6000) this.events.shift();
      }
    });
  }
  static async connect(url) {
    const ws = new WebSocket(url);
    await new Promise((res, rej) => {
      ws.addEventListener('open', res, { once: true });
      ws.addEventListener('error', () => rej(new Error(`websocket to ${url} failed`)), { once: true });
    });
    return new CDP(ws);
  }
  send(method, params = {}) {
    const id = this.next++;
    return new Promise((res, rej) => {
      this.pending.set(id, { res, rej });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  async ev(fnBody) {
    const r = await this.send('Runtime.evaluate', {
      expression: `(() => { ${fnBody} })()`,
      returnByValue: true,
      awaitPromise: true,
    });
    if (r.exceptionDetails) throw new Error(`page threw: ${r.exceptionDetails.exception?.description || r.exceptionDetails.text}`);
    return r.result.value;
  }
  async shot(file) {
    const r = await this.send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(file, Buffer.from(r.data, 'base64'));
    return file;
  }
  close() { try { this.ws.close(); } catch { /* gone */ } }
}

async function httpJson(url) {
  for (let i = 0; i < 3; i += 1) {
    try {
      const r = await fetch(url, { headers: { 'x-unstrata-token': E2E_BOOT_TOKEN } });
      if (r.ok) return await r.json();
    } catch { /* retry */ }
    await sleep(300);
  }
  return null;
}

async function main() {
  if (!fs.existsSync(EXE) && !fs.existsSync(EXE_FALLBACK)) {
    console.log('SKIP  no built exe found; run cargo build --release first.');
    return ALLOW_SKIP ? 0 : 1;
  }
  if (!MODEL || !fs.existsSync(MODEL)) {
    console.log('SKIP  no small model given. Pass --model=<path to a small .gguf> or set UNSTRATA_SMALL_MODEL.');
    return ALLOW_SKIP ? 0 : 1;
  }
  const engineSrc = path.join(REPO, 'Release', 'engine');
  if (!fs.existsSync(path.join(engineSrc, 'upstream-cuda', 'llama-server.exe'))) {
    console.log('SKIP  the engine channel is not on disk.');
    return ALLOW_SKIP ? 0 : 1;
  }

  const TAG = `e2e-${Date.now()}`;
  const WORK = path.join(os.tmpdir(), `unstrata-e2e-${TAG}`);
  const SHOTS = path.join(WORK, 'shots');
  fs.mkdirSync(path.join(WORK, 'data', 'sessions'), { recursive: true });
  fs.mkdirSync(SHOTS, { recursive: true });

  // The app travels with its UI; the engine channel joins as a junction so 1.4 GB is not copied.
  const exeSrc = fs.existsSync(EXE) ? EXE : EXE_FALLBACK;
  fs.copyFileSync(exeSrc, path.join(WORK, 'unstrata.exe'));
  fs.cpSync(path.join(REPO, 'Release', 'ui'), path.join(WORK, 'ui'), { recursive: true });
  fs.mkdirSync(path.join(WORK, 'engine'), { recursive: true });
  const engineLink = path.join(WORK, 'engine', 'upstream-cuda');
  fs.symlinkSync(path.join(engineSrc, 'upstream-cuda'), engineLink, 'junction');
  // One modular tool the loop can really run: cmd.exe types a JSON file back through the pipe.
  const toolsDest = path.join(WORK, 'tools', 'seed_tool');
  fs.mkdirSync(toolsDest, { recursive: true });
  fs.writeFileSync(path.join(toolsDest, 'tool.json'), JSON.stringify({
    id: 'seed_tool',
    name: 'Seed tool',
    description: 'Prints a fixed JSON record. Call it to prove the tool loop runs end to end.',
    runtime: 'executable',
    command: 'cmd.exe',
    args: ['/c', 'type', 'seed.json'],
    timeout_ms: 15000,
    enabled: true,
    approval_required: false,
    parameters: { type: 'object', properties: { text: { type: 'string' } }, required: ['text'] },
  }));
  fs.writeFileSync(path.join(toolsDest, 'seed.json'), '{"ok": true, "seeded": true}\n');

  // The instance: its own record, its own engine band, the small model as the run config.
  // autoLoad TRUE is what makes the chat's own raise carry the weights: with it false the raise is
  // the weightless service standby and the first message goes to a server that holds no model.
  fs.writeFileSync(path.join(WORK, 'data', 'app_settings.json'), JSON.stringify({ autoStart: false, autoLoad: false }));
  fs.writeFileSync(path.join(WORK, 'data', 'ui_prefs.json'), JSON.stringify({ scheme: 'dark' }));
  fs.writeFileSync(path.join(WORK, 'data', 'engine_backend.json'), JSON.stringify({ backend: 'embedded', externalEndpoint: '' }));
  /* UNSTRATA_E2E_ARGS is a JSON array of extra llama-server flags the run carries verbatim -
     the CPU pin ("-ngl","0") the isolated-instance law demands on a machine that already holds
     a big model resident. Empty keeps the planner's own decisions untouched. */
  let extraArgs = [];
  try {
    const rawArgs = process.env.UNSTRATA_E2E_ARGS || '';
    if (rawArgs.trim()) {
      const parsed = JSON.parse(rawArgs);
      if (Array.isArray(parsed)) extraArgs = parsed.map(String);
    }
  } catch {
    console.log(`WARN  UNSTRATA_E2E_ARGS is not a JSON array; the run keeps the planner's own flags`);
  }
  fs.writeFileSync(path.join(WORK, 'data', 'engine_config.json'), JSON.stringify({
    model_path: MODEL,
    channel: 'upstream-cuda',
    cwd: path.join(WORK, 'engine'),
    /* The host's frame 0 (directive, skill index, modular tools, ephemeral suffix) runs to roughly
       7K tokens on its own; a 4096 window rejects the ask before the first word of it is read.
       16384 leaves the tester room, and the 0.5B's KV at that window is a few hundred megabytes. */
    ctx_size: 16384,
    autoStart: false,
    autoLoad: true,
    engineMode: 'embedded',
    args: extraArgs,
  }));

  const apiPort = await freePort();
  const cdpPort = await freePort();
  console.log(`isolated instance: api ${apiPort}, cdp ${cdpPort}, engine band 26000+, work ${WORK}`);

  const child = spawn(path.join(WORK, 'unstrata.exe'), [], {
    cwd: WORK,
    stdio: 'ignore',
    detached: false,
    env: {
      ...process.env,
      UNSTRATA_V2_UI_PORT: String(apiPort),
      UNSTRATA_V2_INSTANCE_TAG: TAG,
      UNSTRATA_V2_DATA_DIR: path.join(WORK, 'data'),
      UNSTRATA_V2_UI: path.join(WORK, 'ui'),
      // The engine band starts far above the shipped base: another app on this machine may expect
      // the default port, and a claim hunt that lands on it drives a server that is not ours.
      // Each test script owns its own band (this one: 26000) so two runs side by side never share
      // a port - a second host polling the first's engine with its own empty key is a wall of
      // "unauthorized" and a turn that never reaches the model.
      UNSTRATA_V2_ENGINE_PORT_BASE: '26000',
      /* The transcript reads now demand the boot token from non-browser clients: this
         harness reads /api/sessions over a raw socket, so the instance is told its token
         and httpJson carries it on every ask. */
      UNSTRATA_V2_BOOT_TOKEN: E2E_BOOT_TOKEN,
      /* No UNSTRATA_V2_START_FORCE here on purpose: the weight-aware admission guard prices the
         raise from the named GGUF's own shard sizes, so the tiny tester starts even on a machine
         already holding a big model resident. The override stays as the documented door for the
         rare machine that genuinely cannot spare the floor - the guard's own tests cover both
         sides (small admission under constraint, OOM refusal for oversized weights). */
      WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${cdpPort}`,
    },
  });
  fs.writeFileSync(path.join(WORK, 'pid.txt'), String(child.pid));

  const stop = () => {
    try { child.kill(); } catch { /* gone */ }
    /* The junction comes down FIRST, and the work folder is removed only after the link is confirmed
       gone: a recursive rmSync FOLLOWS a junction and deletes the tree the link points at - the
       release's whole engine channel. rmdirSync removes the junction itself and leaves the target
       intact, which is the only safe order for this layout. */
    let linkSafe = false;
    try { fs.rmdirSync(engineLink); } catch { /* already gone */ }
    try { linkSafe = !fs.existsSync(engineLink); } catch { linkSafe = false; }
    if (!KEEP) {
      if (linkSafe) {
        try { fs.rmSync(WORK, { recursive: true, force: true }); } catch { /* best effort */ }
      } else {
        console.log(`CLEANUP  the engine junction survived removal; ${WORK} is left in place so the engine tree stays safe. Remove it by hand once the junction is gone.`);
      }
    }
  };

  let cdp = null;
  try {
    const health = await waitFor('api health', async () => {
      const r = await fetch(`http://127.0.0.1:${apiPort}/api/health`).catch(() => null);
      return r && r.ok ? r.json() : null;
    }, 240000, 500);
    check('the isolated instance answers /api/health', !!health, health ? `engine=${health.engine ?? '?'}` : '');
    if (!health) return 1;

    const target = await waitFor('cdp page target', async () => {
      const list = await httpJson(`http://127.0.0.1:${cdpPort}/json/list`);
      return Array.isArray(list) ? list.find((t) => t.type === 'page' && t.webSocketDebuggerUrl) : null;
    }, 60000, 500);
    if (!target) { check('the WebView2 page answers CDP', false, 'no page target'); return 1; }
    cdp = await CDP.connect(target.webSocketDebuggerUrl);
    await cdp.send('Runtime.enable');
    await cdp.send('Page.enable');
    await cdp.send('Page.bringToFront');
    // Console, exceptions and network responses are captured so a red run names the page's own words
    // and the wire's own verdicts - the send's response status included.
    await cdp.send('Log.enable').catch(() => {});
    await cdp.send('Network.enable').catch(() => {});

    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${apiPort}/#/chat` });
    const painted = await waitFor('transcript', () => cdp.ev(`
      return !!document.querySelector('.st-composer textarea');
    `), 60000, 300);
    check('the chat screen paints with a composer', !!painted);
    if (!painted) return 1;
    /* The fresh-chat shot moved AFTER the click: a Page.captureScreenshot taken right before the
       send is the one harness difference the standalone repro does not carry, and the bisect that
       removes it is the next diagnostic step. The shot is evidence of the screen, not of the turn -
       it serves the same purpose wherever it sits. */

    /* ---- 1. The first message raises the engine and the answer arrives. ---- */
    const sent = await cdp.ev(`
      const area = document.querySelector('.st-composer textarea');
      if (!area) return false;
      area.value = 'Reply with exactly this one line, nothing else: E2E-OK';
      area.dispatchEvent(new Event('input', { bubbles: true }));
      const send = document.querySelector('.st-composer .st-btn--primary');
      if (!send) return false;
      send.click();
      return true;
    `);
    check('the composer sends the first message', sent === true);
    // The click's own aftermath, read two seconds later: a send() that ran turns the tile into Stop
    // and empties the field; a send() that never ran leaves both exactly as the click found them.
    await sleep(2000);
    const postClick = await cdp.ev(`
      const b = document.querySelector('.st-composer .st-btn--primary');
      const ta = document.querySelector('.st-composer textarea');
      return {
        buttonText: (b?.textContent || '').trim(), stop: b?.dataset?.stop || '', disabled: !!b?.disabled,
        textarea: ta?.value || '', rows: document.querySelectorAll('.st-msg').length,
      };
    `).catch(() => null);
    console.log(`  [post-click] ${JSON.stringify(postClick)}`);

    const answer = await waitFor('the answer', () => cdp.ev(`
      const rows = document.querySelectorAll('.st-msg--assistant');
      const last = rows[rows.length - 1];
      if (!last) return null;
      const bubble = last.querySelector('.st-bubble');
      const text = bubble ? (bubble.textContent || '').trim() : '';
      // The refusal plate is painted on the overlay host, not inside the row, so it is read from the
      // document - an engine that refuses is a fact the test must name, not a timeout it must guess.
      const err = document.querySelector('.error-notice');
      if (err && !(bubble && (bubble.textContent || '').trim())) return { err: (err.textContent || '').slice(0, 300) };
      // The send refusal notice rides above the composer (the pre-stream refusal door): a turn the
      // host refused before any content left the bubble is a named fact, and the test must see it.
      const notice = document.querySelector('.unstrata-send-notice');
      if (notice && !(bubble && text)) return { err: (notice.textContent || '').slice(0, 300) };
      // The stall watch's cut note is a different element (.unstrata-composer-note, auto-hidden
      // after five seconds but kept in the DOM): a turn the watch cut mid-raise is named here too.
      const stallNote = document.querySelector('.unstrata-composer-note');
      if (stallNote && !(bubble && text)) return { err: (stallNote.textContent || '').slice(0, 300) };
      return text.length > 0 ? { text } : null;
    `), 240000, 1000);
    check('the engine raises through the chat and answers', !!answer && !answer.err,
      answer ? (answer.err ? `refused: ${answer.err}` : `"${answer.text.slice(0, 80)}"`) : 'no answer arrived');
    if (!answer || answer.err) {
      // The host's own engine verdict, read from its status door: the phase and pid tell whether the
      // raise was attempted, refused, or never asked for - the three failures that look alike on screen.
      const engineView = await fetch(`http://127.0.0.1:${apiPort}/api/engine`).then((r) => r.json()).catch(() => null);
      console.log(`  [host /api/engine] ${JSON.stringify(engineView).slice(0, 400)}`);
      const consoleLines = cdp.events
        .filter((e) => e.method === 'Runtime.consoleAPICalled' || e.method === 'Runtime.exceptionThrown' || e.method === 'Log.entryAdded'
          || (e.method === 'Network.responseReceived' && String(e.params?.response?.url || '').includes('/api/'))
          || (e.method === 'Network.requestWillBeSent' && String(e.params?.request?.url || '').includes('/api/chat')))
        .map((e) => {
          const p = e.params || {};
          if (e.method === 'Log.entryAdded') return `[${p.entry?.level}] ${p.entry?.text}`;
          if (e.method === 'Runtime.exceptionThrown') return `[exception] ${p.exceptionDetails?.text} ${p.exceptionDetails?.exception?.description || ''}`;
          if (e.method === 'Network.requestWillBeSent') return `[net request] ${String(p.request?.url).slice(0, 120)} ${(p.request?.postData || '').slice(0, 160)}`;
          if (e.method === 'Network.responseReceived') return `[net ${p.response?.status}] ${String(p.response?.url).slice(0, 120)}`;
          return `[console.${p.type}] ${(p.args || []).map((a) => a.value ?? a.description ?? '').join(' ').slice(0, 200)}`;
        });
      for (const line of consoleLines.slice(-15)) console.log(`  [page] ${line.slice(0, 240)}`);
      // The host's own logs name the raise's fate.
      // A failed raise is a fact about the machine: the instance's own logs name it. They travel to
      // the console so a red run is diagnosable without re-running under --keep.
      for (const logName of ['unstrata.log', 'engine_runtime.log']) {
        const p = path.join(WORK, 'data', logName);
        if (fs.existsSync(p)) {
          const tail = fs.readFileSync(p, 'utf8').split('\n').filter((l) => l.trim()).slice(-40).join('\n');
          console.log(`  [${logName} tail]\n${tail}`);
        }
      }
      // What did the host actually send on the chat stream? The response body is the one witness
      // that separates "the engine never answered" from "the stream never reached the engine".
      for (const e of cdp.events) {
        if (e.method !== 'Network.responseReceived') continue;
        const url = String(e.params?.response?.url || '');
        if (!url.includes('/api/chat/stream')) continue;
        const rid = e.params?.requestId;
        if (!rid) continue;
        try {
          const r = await cdp.send('Network.getResponseBody', { requestId: rid });
          const body = String(r.body || '');
          console.log(`  [chat stream body] ${body.slice(0, 600)}`);
        } catch (err) {
          console.log(`  [chat stream body] unreadable: ${String(err && err.message).slice(0, 120)}`);
        }
      }
      // The data folder travels to the evidence shelf: the process dies with the test run, but the
      // files it wrote stay readable for the post-mortem. Only `data` - the engine junction beside
      // it points at the release's own tree and has no business in a copy.
      const shelf = path.join(REPO, 'try', 'e2e-failure-evidence');
      try {
        fs.rmSync(shelf, { recursive: true, force: true });
        fs.cpSync(path.join(WORK, 'data'), shelf, { recursive: true });
        console.log(`  [evidence] the data folder is kept at ${shelf}`);
      } catch { /* best effort */ }
    }
    check('the answer carries the asked line', !!answer && !answer.err && /E2E-OK/i.test(answer.text),
      answer && answer.text ? answer.text.slice(0, 80) : '');
    await cdp.shot(path.join(SHOTS, '02-first-answer.png'));

    /* The tool turn asks in a chat of its own. The 0.5B tester calls the tool reliably in a fresh
       context, but a prior turn sitting in the same session tilts it away from a structured tool_call -
       the history is the confounder, not the wiring - so the check opens a new chat and asks there. The
       engine is already up from the first turn, so this turn rides the running engine; nothing restarts.
       The native send owns its own tool loop - the fence's captureStream only ever saw the requests that
       went through the window.fetch wrapper, and this layer sends through nativeFetch - so the announced
       call is dispatched here and the result rides back as a continuation turn; the check passes the
       moment a turn produces the bar, and the bar's counts are read from the row's own ledger. ---- */
    const newChatOpened = await cdp.ev(`
      const btn = document.querySelector('[data-testid="new-chat-btn"]') || document.querySelector('.nav-new');
      if (!btn) return false;
      btn.click();
      return true;
    `).catch(() => false);
    console.log(`  [tool turn] new chat opened: ${newChatOpened}`);
    await sleep(800);
    let bar = null;
    for (let attempt = 1; attempt <= 3 && !bar; attempt += 1) {
      await cdp.ev(`
        const area = document.querySelector('.st-composer textarea');
        if (!area) return false;
        area.value = 'Call the seed_tool tool with the text e2e.';
        area.dispatchEvent(new Event('input', { bubbles: true }));
        document.querySelector('.st-composer .st-btn--primary').click();
        return true;
      `);
      // The turn opens (the tile flips to Stop), then closes (the tile returns to Send, and the bar -
      // if the loop ran - is painted above the answer in that same closing pass).
      await waitFor('the turn to open', () => cdp.ev(`
        const b = document.querySelector('.st-composer .st-btn--primary');
        return b && (b.textContent || '').trim() === 'Stop' ? true : null;
      `), 15000, 300);
      const closed = await waitFor('the turn to close', () => cdp.ev(`
        const b = document.querySelector('.st-composer .st-btn--primary');
        return b && (b.textContent || '').trim() === 'Send' ? true : null;
      `), 90000, 800);
      if (!closed) break;
      bar = await cdp.ev(`
        const rows = document.querySelectorAll('.st-msg--assistant');
        const last = rows[rows.length - 1];
        if (!last) return null;
        const bar = last.querySelector('.unstrata-turnedit');
        if (!bar) return null;
        return {
          summary: (bar.querySelector('.unstrata-turnedit__counts') || {}).textContent || '',
          rows: bar.querySelectorAll('.unstrata-turnedit__row').length,
          activity: last.dataset.activity || '',
          edits: last.dataset.edits || '',
        };
      `).catch(() => null);
      if (!bar) console.log(`  [tool turn] attempt ${attempt}: the model answered without a tool call; retrying`);
    }
    // What the model actually put on the wire for the tool turn, and what went out in the ask: the
    // request body shows whether the tool schemas rode it, the response body shows whether a
    // structured tool_call came back. The pair is the difference between a model limit and a wiring bug.
    try {
      const chatAsks = cdp.events.filter((e) => e.method === 'Network.requestWillBeSent'
        && String(e.params?.request?.url || '').includes('/api/chat/stream'));
      for (const e of chatAsks.slice(-2)) {
        const post = String(e.params?.request?.postData || '');
        let tools = 'n/a';
        let hasSystem = false;
        try {
          const parsed = JSON.parse(post);
          tools = Array.isArray(parsed.tools) ? `${parsed.tools.length}: ${parsed.tools.map((t) => t?.function?.name).join(',')}` : 'NONE';
          hasSystem = Array.isArray(parsed.messages) && parsed.messages.some((m) => m?.role === 'system');
        } catch { /* unparseable */ }
        console.log(`  [tool ask] tools on the request: ${tools}; system frame: ${hasSystem}`);
      }
      const chatReplies = cdp.events.filter((e) => e.method === 'Network.responseReceived'
        && String(e.params?.response?.url || '').includes('/api/chat/stream'));
      for (const e of chatReplies.slice(-2)) {
        const r = await cdp.send('Network.getResponseBody', { requestId: e.params.requestId });
        const body = String(r.body || '');
        const hasToolCall = /"tool_calls"/.test(body);
        const hasTag = /<tool_call/.test(body);
        // The answer's own words, so the dump names what the model actually said.
        const contentParts = [];
        for (const m of body.split('\n')) {
          const p = m.startsWith('data:') ? m.slice(5).trim() : m.trim();
          if (!p || p === '[DONE]') continue;
          try {
            const f = JSON.parse(p);
            const d = f?.choices?.[0]?.delta?.content;
            if (typeof d === 'string') contentParts.push(d);
          } catch { /* not a delta */ }
        }
        console.log(`  [tool stream] tool_calls=${hasToolCall} text_tag=${hasTag}; content="${contentParts.join('').slice(0, 120)}"`);
      }
    } catch (err) {
      console.log(`  [tool stream] unreadable: ${String(err && err.message).slice(0, 120)}`);
    }
    if (bar) {
      check('a tool call produces the turn activity bar', true,
        `summary="${bar.summary}" rows=${bar.rows}`);
      let acts = [];
      try { acts = JSON.parse(bar.activity || '[]'); } catch { acts = []; }
      check('the bar counts the real tool traffic', Array.isArray(acts) && acts.length > 0,
        acts.length ? acts.map((a) => `${a.kind}:${a.name}`).join(', ') : 'dataset.activity empty');
      await cdp.shot(path.join(SHOTS, '03-activity-bar.png'));
    } else {
      const outcome = await cdp.ev(`
        const rows = document.querySelectorAll('.st-msg--assistant');
        const last = rows[rows.length - 1];
        return { bubble: last ? (last.querySelector('.st-bubble')?.textContent || '').trim().slice(0, 120) : '' };
      `).catch(() => ({ bubble: '' }));
      check('a tool call produces the turn activity bar', false,
        `the model answered "${outcome.bubble}" in prose across 3 attempts - it never emitted a structured tool call`);
    }

    /* ---- 3. The session survives a reload: the host file carries the transcript. ----
       The reload navigates by the explicit chat id, the way the regression gate does: a bare #/chat
       relies on the sessionOpen preference, and the boot order that reads it can race the first
       bind - a test must not sit on a race the product's own doors avoid. */
    let activeId = await cdp.ev(`return window.unstrataActiveChatId ? window.unstrataActiveChatId() : '';`).catch(() => '');
    if (!activeId) {
      // The bridge answered empty: fall back to the host's own listing, the newest chat first, so
      // the reload still navigates by an explicit id - a bare #/chat leans on the sessionOpen
      // preference, and the boot order that reads it can race the first bind.
      const listing = await httpJson(`http://127.0.0.1:${apiPort}/api/sessions`).catch(() => null);
      const sessions = listing && Array.isArray(listing.sessions) ? listing.sessions : [];
      activeId = sessions.length ? String(sessions[0].id || '') : '';
    }
    console.log(`  [reload] active chat id: "${activeId}"`);
    await cdp.send('Page.navigate', { url: `about:blank` });
    await sleep(400);
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${apiPort}/#/chat/${activeId || ''}` });
    // The reloaded page's own state, read once the wait has had its chance: the hash it landed on,
    // whether the empty-chat plate is up, and what the session doors answer. A reload that paints
    // nothing is either a race the test sits on or a door that never opened - the state names which.
    await sleep(4000);
    const reloadState = await cdp.ev(`
      return {
        hash: location.hash,
        rows: document.querySelectorAll('.st-msg').length,
        startPlate: !!document.querySelector('.chat-start'),
        composer: !!document.querySelector('.st-composer textarea'),
        activeId: window.unstrataActiveChatId ? window.unstrataActiveChatId() : 'no bridge',
      };
    `).catch(() => null);
    console.log(`  [reload] page state: ${JSON.stringify(reloadState)}`);
    const afterReload = await waitFor('the transcript after reload', () => cdp.ev(`
      const users = document.querySelectorAll('.st-msg--user');
      const rows = document.querySelectorAll('.st-msg--assistant');
      const bars = document.querySelectorAll('.st-msg--assistant .unstrata-turnedit');
      const answerText = [...rows].map((r) => (r.querySelector('.st-bubble')?.textContent || '')).join('|');
      return { users: users.length, rows: rows.length, bars: bars.length, kept: /E2E-OK/.test(answerText) };
    `), 90000, 800);
    // The tool turn ran in a chat of its own, so the reload lands on THAT session: the check is that
    // its transcript and its activity bar come back from the host file, which is the persistence the
    // tool loop owes the person.
    check('the transcript reloads from the host file', !!afterReload && afterReload.users >= 1,
      afterReload ? `${afterReload.users} user rows, ${afterReload.rows} assistant rows, ${afterReload.bars} bar(s) after reload` : 'the transcript never repainted');
    if (bar) {
      check('the activity bar is repainted from the saved record', !!afterReload && afterReload.bars >= 1,
        afterReload ? `${afterReload.bars} bar(s) after reload` : '');
    } else {
      skip('the activity bar is repainted from the saved record', 'no bar was painted live (see the tool-turn skip)');
    }
    await cdp.shot(path.join(SHOTS, '04-after-reload.png'));
  } finally {
    if (cdp) cdp.close();
    if (KEEP) {
      console.log(`KEEP  the instance is still running (pid ${child.pid}), work ${WORK}. Stop it when done.`);
    } else {
      stop();
    }
  }

  const failed = results.filter((r) => !r.ok);
  const skippedNames = skipped.map((s) => s.name);
  console.log(`\n${results.length - failed.length}/${results.length} checks passed.`);
  if (skipped.length) {
    console.log(`skipped (${skipped.length}): ${skippedNames.join('; ')}`);
    for (const s of skipped) console.log(`  SKIP  ${s.name}  [${s.detail}]`);
  }
  return failed.length || (skipped.length && !ALLOW_SKIP) ? 1 : 0;
}

main().then((code) => process.exit(code)).catch((err) => {
  console.error('the test itself failed:', err);
  process.exit(2);
});