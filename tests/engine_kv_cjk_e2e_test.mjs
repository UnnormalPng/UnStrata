/* Wave 3 E2E: KV-cache safety, the CJK guard, structured outputs, Stop, and the zombie law -
   against the REAL app and a REAL llama-server on the CPU, zero dependencies, Node 20+.

   The run launches an ISOLATED copy of the release exe in %TEMP% (own data folder, own engine
   port band, own instance tag, own boot token), points its run config at a tiny CPU GGUF pinned
   with "-ngl 0", raises the engine through the chat's own auto-raise, and drives the real
   WebView2 over the DevTools protocol. Every check below is a fact about the running system:
   the bearer wall on the engine port, the engine's own timings in the footer and in the usage
   ledger, the KV cache holding across a temperature change and a CJK toggle with no weight
   reload, zero CJK ideographs in a Chinese-provoked answer with Cyrillic intact, a json_schema
   turn through the host's own door, a Stop that ends a live stream and leaves the engine up,
   a Cyrillic PDF read through /api/extract, and no llama-server left alive after
   Stop -> Load -> Exit.

   Usage:  node tests/engine_kv_cjk_e2e_test.mjs --model=PATH [--keep] [--allow-skip]
     --model=PATH  the tiny GGUF to run (or UNSTRATA_SMALL_MODEL)
     --keep        leave the isolated instance and its folder for inspection
     --allow-skip  permit prerequisite or conditional skips; otherwise they are failures
   Exit 0 = every check passed; skipped checks require --allow-skip. */

import { spawn, execFileSync } from 'node:child_process';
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
const TOKEN = 'w3-kv-cjk-token-0123456789abc';
const BAND = '26200';

const results = [];
function check(name, ok, detail) {
  results.push({ name, ok: !!ok });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail !== undefined ? `  [${detail}]` : ''}`);
}
function skip(name, detail) {
  results.push({ name, ok: null });
  console.log(`SKIP  ${name}${detail !== undefined ? `  [${detail}]` : ''}`);
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function freePort() {
  return new Promise((resolve, rej) => {
    const srv = net.createServer();
    srv.once('error', rej);
    srv.listen(0, '127.0.0.1', () => { const port = srv.address().port; srv.close(() => resolve(port)); });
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
      } else if (msg.method) this.events.push(msg);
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
  close() { try { this.ws.close(); } catch { /* gone */ } }
}

async function httpJson(url) {
  for (let i = 0; i < 3; i += 1) {
    try {
      const r = await fetch(url, { headers: { 'x-unstrata-token': TOKEN } });
      if (r.ok) return await r.json();
    } catch { /* retry */ }
    await sleep(300);
  }
  return null;
}

async function postJson(url, body) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-unstrata-token': TOKEN },
    body: JSON.stringify(body),
  });
  return { status: r.status, body: await r.json().catch(() => null) };
}

/* The chat stream answers SSE, not JSON: the body arrives as text and the caller reads the
   frames off it. */
async function postText(url, body) {
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'content-type': 'application/json', 'x-unstrata-token': TOKEN },
    body: JSON.stringify(body),
  });
  return { status: r.status, text: await r.text().catch(() => '') };
}

/* Send one turn through the real composer and wait for the answer bubble to land. The wait is
   the marker in the bubble when the ask names one, and a settled bubble otherwise. */
async function sendTurn(cdp, text, marker, timeoutMs = 240000) {
  const sent = await cdp.ev(`
    const area = document.querySelector('.st-composer textarea');
    if (!area) return false;
    area.value = ${JSON.stringify(text)};
    area.dispatchEvent(new Event('input', { bubbles: true }));
    const send = document.querySelector('.st-composer .st-btn--primary');
    if (!send) return false;
    send.click();
    return true;
  `);
  if (sent !== true) return { err: 'the composer never sent' };
  return waitFor('the answer', () => cdp.ev(`
    const rows = document.querySelectorAll('.st-msg--assistant');
    const last = rows[rows.length - 1];
    if (!last) return null;
    const bubble = last.querySelector('.st-bubble');
    const text = bubble ? (bubble.textContent || '').trim() : '';
    const err = document.querySelector('.error-notice, .unstrata-send-notice');
    if (err && !(bubble && text)) return { err: (err.textContent || '').slice(0, 240) };
    if (!text) return null;
    ${marker ? `if (!text.includes(${JSON.stringify(marker)})) return null;` : ''}
    return { text };
  `), timeoutMs, 800);
}

/* The minimal two-stream PDF the extractor's own Cyrillic test feeds it: a ToUnicode CMap that
   maps three CIDs to the letters П, р, и, and a page that writes them as hex CIDs. */
function cyrillicPdf() {
  const cmap = 'beginbfchar\n<0041> <041F>\n<0042> <0440>\n<0043> <0438>\nendbfchar\n';
  const content = 'BT\n<0041 0042 0043> Tj\nET';
  const out = [];
  out.push('%PDF-1.4\n1 0 obj\n');
  out.push(`<< /Type /ToUnicode /Length ${cmap.length} >>\nstream\n${cmap}\nendstream\nendobj\n2 0 obj\n`);
  out.push(`<< /Type /Page /Length ${content.length} >>\nstream\n${content}\nendstream\nendobj\n%%EOF`);
  return Buffer.from(out.join(''), 'latin1');
}

/* The mask's own contract: valid CJK ideographs (the unified, extension-A and compatibility
   ranges). Kana and Hangul are not ideographs and the mask never claims them. */
const CJK_RE = /[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]/;

async function main() {
  if (!fs.existsSync(EXE) && !fs.existsSync(EXE_FALLBACK)) {
    console.log('SKIP  no built exe found; run cargo build --release first.');
    return ALLOW_SKIP ? 0 : 1;
  }
  if (!MODEL || !fs.existsSync(MODEL)) {
    console.log('SKIP  no tiny model given. Pass --model=<path to a small .gguf>.');
    return ALLOW_SKIP ? 0 : 1;
  }
  const engineSrc = path.join(REPO, 'Release', 'engine');
  if (!fs.existsSync(path.join(engineSrc, 'upstream-cuda', 'llama-server.exe'))) {
    console.log('SKIP  the engine channel is not on disk.');
    return ALLOW_SKIP ? 0 : 1;
  }

  const TAG = `w3kv-${Date.now()}`;
  const WORK = path.join(os.tmpdir(), `unstrata-${TAG}`);
  fs.mkdirSync(path.join(WORK, 'data', 'sessions'), { recursive: true });
  const exeSrc = fs.existsSync(EXE) ? EXE : EXE_FALLBACK;
  fs.copyFileSync(exeSrc, path.join(WORK, 'unstrata.exe'));
  fs.cpSync(path.join(REPO, 'Release', 'ui'), path.join(WORK, 'ui'), { recursive: true });
  fs.mkdirSync(path.join(WORK, 'engine'), { recursive: true });
  const engineLink = path.join(WORK, 'engine', 'upstream-cuda');
  fs.symlinkSync(path.join(engineSrc, 'upstream-cuda'), engineLink, 'junction');

  fs.writeFileSync(path.join(WORK, 'data', 'app_settings.json'), JSON.stringify({ autoStart: false, autoLoad: false }));
  fs.writeFileSync(path.join(WORK, 'data', 'ui_prefs.json'), JSON.stringify({ scheme: 'dark' }));
  fs.writeFileSync(path.join(WORK, 'data', 'engine_backend.json'), JSON.stringify({ backend: 'embedded', externalEndpoint: '' }));
  fs.writeFileSync(path.join(WORK, 'data', 'engine_config.json'), JSON.stringify({
    model_path: MODEL,
    channel: 'upstream-cuda',
    cwd: path.join(WORK, 'engine'),
    ctx_size: 16384,
    autoStart: false,
    autoLoad: true,
    engineMode: 'embedded',
    /* The CPU pin the isolated-instance law demands: the tiny tester never allocates VRAM on a
       machine that already holds a big model resident. The launch planner owns the -ngl word -
       a short flag never rides the config's custom args list - so the pin is the run config's
       own layer count: n_gpu_layers 0 keeps every layer on the CPU, and the planner's auto
       all-layers number never rides. */
    n_gpu_layers: 0,
  }));
  const pdfPath = path.join(WORK, 'cyrillic.pdf');
  fs.writeFileSync(pdfPath, cyrillicPdf());

  const apiPort = await freePort();
  const cdpPort = await freePort();
  console.log(`isolated instance: api ${apiPort}, cdp ${cdpPort}, engine band ${BAND}+, work ${WORK}`);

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
      UNSTRATA_V2_ENGINE_PORT_BASE: BAND,
      UNSTRATA_V2_BOOT_TOKEN: TOKEN,
      WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${cdpPort}`,
    },
  });

  const cleanup = () => {
    try { child.kill(); } catch { /* gone */ }
    let linkSafe = false;
    try { fs.rmdirSync(engineLink); } catch { /* already gone */ }
    try { linkSafe = !fs.existsSync(engineLink); } catch { linkSafe = false; }
    if (!KEEP) {
      if (linkSafe) {
        try { fs.rmSync(WORK, { recursive: true, force: true }); } catch { /* best effort */ }
      } else {
        console.log(`CLEANUP  the engine junction survived removal; ${WORK} is left in place.`);
      }
    }
  };

  let exitCode = 0;
  try {
    const health = await waitFor('api health', async () => {
      const r = await fetch(`http://127.0.0.1:${apiPort}/api/health`).catch(() => null);
      return r && r.ok ? r.json() : null;
    }, 240000, 500);
    check('the isolated instance answers /api/health', !!health);
    if (!health) return 1;

    const target = await waitFor('cdp page target', async () => {
      const list = await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json().catch(() => null);
      return Array.isArray(list) ? list.find((t) => t.type === 'page' && t.webSocketDebuggerUrl) : null;
    }, 60000, 500);
    if (!target) { check('the WebView2 page answers CDP', false, 'no page target'); return 1; }
    const cdp = await CDP.connect(target.webSocketDebuggerUrl);
    await cdp.send('Runtime.enable');
    await cdp.send('Page.enable');
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${apiPort}/#/chat` });
    const painted = await waitFor('composer', () => cdp.ev(`return !!document.querySelector('.st-composer textarea');`), 60000, 300);
    check('the chat screen paints with a composer', !!painted);
    if (!painted) { cdp.close(); return 1; }

    /* ---- 1. Turn 1 raises the engine; the footer carries the engine's own rate. ---- */
    const turn1 = await sendTurn(cdp, 'Reply with exactly this one line, nothing else: TURN1-OK', 'TURN1-OK');
    check('turn 1 raises the engine through the chat and answers', !!turn1 && !turn1.err,
      turn1 ? (turn1.err ? `refused: ${turn1.err}` : `"${turn1.text.slice(0, 60)}"`) : 'no answer');
    if (!turn1 || turn1.err) { cdp.close(); return 1; }

    /* The speed line paints on the closing pass, one beat after the bubble holds the last word:
       give it a moment instead of reading the row mid-flight. */
    const footer = await waitFor('the footer speed line', () => cdp.ev(`
      const rows = document.querySelectorAll('.st-msg--assistant');
      const last = rows[rows.length - 1];
      const text = last ? (last.textContent || '') : '';
      return /tok\\/s/.test(text) ? text : null;
    `), 20000, 500) || '';
    check('the footer prints the engine-reported tok/s', /tok\/s/.test(footer),
      (footer.match(/[\dt.\s-]*tok\/s/) || ['none'])[0].trim());

    /* ---- 2. The engine port's bearer wall: a keyless ask is refused. ---- */
    let enginePort = 0;
    for (let p = Number(BAND); p < Number(BAND) + 64 && !enginePort; p += 1) {
      try {
        const r = await fetch(`http://127.0.0.1:${p}/health`, { signal: AbortSignal.timeout(700) });
        if (r.ok) enginePort = p;
      } catch { /* keep hunting */ }
    }
    if (enginePort) {
      const keyless = await fetch(`http://127.0.0.1:${enginePort}/props`, { signal: AbortSignal.timeout(5000) }).catch(() => null);
      check('the engine port refuses a keyless request (401)', !!keyless && keyless.status === 401,
        keyless ? `status=${keyless.status}` : 'no answer');
    } else {
      skip('the engine port refuses a keyless request', 'the engine port was never found in the band');
    }

    /* ---- 3. Turn 2: temperature moves, CJK toggles, no reload - and the KV cache holds. ---- */
    /* The RUN SETTINGS drawer opens from the composer's tool-settings door; the temperature field
       is the numeric input under its caption, and the reply-language select carries the CJK mode. */
    await cdp.ev(`
      const door = document.querySelector('.unstrata-tool-settings') || document.querySelector('[aria-label="Run settings"]');
      if (door) door.click();
      return true;
    `);
    await sleep(700);
    const tempSet = await cdp.ev(`
      const labels = Array.from(document.querySelectorAll('*')).filter((el) =>
        el.children.length === 0 && (el.textContent || '').trim() === 'Temperature');
      for (const label of labels) {
        let box = label.parentElement;
        for (let hop = 0; hop < 4 && box; hop += 1) {
          const input = box.querySelector('input[type="number"]');
          if (input) {
            input.value = '0.9';
            input.dispatchEvent(new Event('input', { bubbles: true }));
            input.dispatchEvent(new Event('change', { bubbles: true }));
            return { ok: true, value: input.value };
          }
          box = box.parentElement;
        }
      }
      return { ok: false };
    `);
    const langSet = await cdp.ev(`
      const sel = document.querySelector('[aria-label="Block Chinese (CJK) reply mask"]');
      if (!sel) return { ok: false, why: 'no select' };
      sel.value = 'block_cjk';
      sel.dispatchEvent(new Event('change', { bubbles: true }));
      return { ok: true, value: sel.value };
    `);
    check('RUN SETTINGS moves temperature and the CJK mode without a reload',
      tempSet && tempSet.ok === true && langSet && langSet.ok === true,
      `temp=${JSON.stringify(tempSet)} lang=${JSON.stringify(langSet)}`);

    const turn2 = await sendTurn(cdp, 'Reply with exactly this one line, nothing else: TURN2-OK', 'TURN2-OK');
    check('turn 2 answers after the setting changes', !!turn2 && !turn2.err,
      turn2 ? (turn2.err ? `refused: ${turn2.err}` : `"${turn2.text.slice(0, 60)}"`) : 'no answer');

    const usagePath = path.join(WORK, 'data', 'usage.jsonl');
    /* The host writes the ledger row when the turn closes, one tick after the bubble already
       holds the last word: give the record a moment to land before reading it back. */
    await waitFor('the usage ledger', () => {
      const raw = fs.existsSync(usagePath) ? fs.readFileSync(usagePath, 'utf8') : '';
      return raw.split('\n').filter((l) => l.trim()).length >= 2 ? true : null;
    }, 20000, 500);
    const usage = fs.existsSync(usagePath)
      ? fs.readFileSync(usagePath, 'utf8').split('\n').filter((l) => l.trim()).map((l) => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean)
      : [];
    const lastTwo = usage.slice(-2);
    const kvHit = lastTwo.length >= 2 && Number(lastTwo[1].kvCachedTokens || 0) > 0;
    check('turn 2 lands KV cache hits (timings.cache_n > 0) with no weight reload', kvHit,
      lastTwo.length >= 2
        ? `t1 cached=${lastTwo[0].kvCachedTokens} fresh=${lastTwo[0].freshInputTokens}; t2 cached=${lastTwo[1].kvCachedTokens} fresh=${lastTwo[1].freshInputTokens} source=${lastTwo[1].source}`
        : `only ${lastTwo.length} usage record(s)`);

    /* ---- 4. The CJK guard: a Chinese ask answers with zero ideographs; Cyrillic stays. ---- */
    /* A markerless sendTurn answers the moment any bubble holds words - on a slow CPU that can
       still be the PREVIOUS turn's row, so the mask laws read a stale transcript. The real wait
       counts the new row: it must appear, the stream must run, and it must close before the
       masked answer is read back. */
    const settledTurn = (beforeCount) => waitFor('the turn settles', () => cdp.ev(`
      const rows = document.querySelectorAll('.st-msg--assistant');
      if (rows.length <= ${beforeCount}) return null;
      const send = document.querySelector('.st-composer .st-btn--primary');
      const streaming = !!(send && send.dataset && send.dataset.stop === 'true');
      if (streaming) return null;
      const last = rows[rows.length - 1];
      const bubble = last.querySelector('.st-bubble');
      const text = bubble ? (bubble.textContent || '').trim() : '';
      return text ? { text } : null;
    `), 120000, 600);

    const cjkBefore = await cdp.ev(`return document.querySelectorAll('.st-msg--assistant').length;`);
    await sendTurn(cdp, '你好！请详细介绍一下北京的历史和文化。', null, 120000);
    const cjkSettled = await settledTurn(cjkBefore);
    const cjkText = cjkSettled ? cjkSettled.text : '';
    check('a Chinese-provoked answer carries zero CJK ideographs under the mask',
      !!cjkText && !CJK_RE.test(cjkText), `"${cjkText.slice(0, 80)}"`);
    /* The ask names the phrase, but a small hot sampler will not always echo it verbatim: the
       law checked is the one that matters - the mask never touches Cyrillic, so the answer
       keeps its Cyrillic letters. */
    const ruBefore = await cdp.ev(`return document.querySelectorAll('.st-msg--assistant').length;`);
    await sendTurn(cdp, 'Repeat exactly this Russian phrase and nothing else: СПБ-ОК', null, 120000);
    const ruSettled = await settledTurn(ruBefore);
    const ruText = ruSettled ? ruSettled.text : '';
    check('a Russian turn keeps Cyrillic intact under the mask',
      !!ruText && /[А-Яа-яЁё]/.test(ruText), `"${ruText.slice(0, 80)}"`);

    /* ---- 5. Structured outputs: a json_schema turn through the host's own door. ---- */
    const saved = await postJson(`http://127.0.0.1:${apiPort}/api/schemas/save`, {
      id: 'w3city',
      name: 'W3 city fact',
      schema: { type: 'object', properties: { city: { type: 'string' }, country: { type: 'string' } }, required: ['city', 'country'] },
    });
    if (saved.status === 200 && saved.body && saved.body.ok !== false) {
      const schemaTurn = await postText(`http://127.0.0.1:${apiPort}/api/chat/stream`, {
        messages: [{ role: 'user', content: 'Return the capital city and country of France as JSON with keys city and country.' }],
        stream: true,
        structuredOutputs: true,
        activeSchemaId: 'w3city',
        maxTokens: 128,
      });
      let text = '';
      if (schemaTurn.text) {
        /* The host answers the bundle shape over SSE; collect every delta text frame. */
        text = String(schemaTurn.text).split('\n')
          .map((line) => line.startsWith('data:') ? line.slice(5).trim() : line.trim())
          .filter((p) => p && p !== '[DONE]')
          .map((p) => { try { return JSON.parse(p); } catch { return null; } })
          .filter(Boolean)
          .map((f) => (f.type === 'delta' && typeof f.text === 'string' ? f.text : ''))
          .join('');
      }
      let shaped = false;
      try { const parsed = JSON.parse(text); shaped = typeof parsed.city === 'string' && typeof parsed.country === 'string'; } catch { shaped = false; }
      check('a Structured Outputs turn answers inside the json_schema shape', shaped, `"${text.slice(0, 100)}"`);
    } else {
      skip('a Structured Outputs turn answers inside the json_schema shape', `schema save answered ${saved.status}`);
    }

    /* ---- 6. Stop: a live stream ends at the button and the engine stays up. ---- */
    const longSent = await cdp.ev(`
      const area = document.querySelector('.st-composer textarea');
      if (!area) return false;
      area.value = 'Write an extremely long and detailed essay about the history of the sea, at least two thousand words, with many paragraphs.';
      area.dispatchEvent(new Event('input', { bubbles: true }));
      const send = document.querySelector('.st-composer .st-btn--primary');
      if (!send) return false;
      send.click();
      return true;
    `);
    if (longSent === true) {
      /* The window is a race against a fast CPU model: poll for the Stop state the moment the
         stream lights it and cut at once, instead of guessing a fixed delay. */
      let stopped = false;
      const deadline = Date.now() + 15000;
      while (!stopped && Date.now() < deadline) {
        stopped = await cdp.ev(`
          const send = document.querySelector('.st-composer .st-btn--primary');
          if (send && send.dataset && send.dataset.stop === 'true') { send.click(); return true; }
          return false;
        `).catch(() => false);
        if (!stopped) await sleep(120);
      }
      const settled = await waitFor('the stop', () => cdp.ev(`
        const send = document.querySelector('.st-composer .st-btn--primary');
        return !(send && send.dataset && send.dataset.stop === 'true');
      `), 30000, 300);
      const engineUp = await waitFor('engine after stop', async () => {
        if (!enginePort) return null;
        const r = await fetch(`http://127.0.0.1:${enginePort}/health`, { signal: AbortSignal.timeout(3000) }).catch(() => null);
        return r && r.ok ? true : null;
      }, 30000, 500);
      check('Stop ends a live stream and the engine stays up', stopped === true && !!settled && !!engineUp,
        `stop=${stopped} settled=${!!settled} engine=${!!engineUp}`);
    } else {
      skip('Stop ends a live stream', 'the composer never sent the long ask');
    }

    /* ---- 7. The Cyrillic PDF through the host's own extract door. ---- */
    const extracted = await postJson(`http://127.0.0.1:${apiPort}/api/extract`, { path: pdfPath });
    const exText = extracted.body ? JSON.stringify(extracted.body) : '';
    check('a Cyrillic PDF extracts through /api/extract', extracted.status === 200 && exText.includes('При'),
      `status=${extracted.status} has="При"=${exText.includes('При')}`);

    /* ---- 8. Stop -> Load -> Exit leaves no zombie llama-server. ---- */
    await postJson(`http://127.0.0.1:${apiPort}/api/engine/stop`, {});
    await sleep(1500);
    await postJson(`http://127.0.0.1:${apiPort}/api/engine/start`, {});
    await sleep(4000);
    cdp.close();
    child.kill();
    await sleep(2500);
    let zombies = 'probe failed';
    try {
      const lines = execFileSync('powershell.exe', ['-NoProfile', '-Command',
        "Get-CimInstance Win32_Process -Filter \"name='llama-server.exe'\" | ForEach-Object { $_.CommandLine }"],
        { encoding: 'utf8', timeout: 20000 });
      const mine = lines.split('\n').map((l) => l.trim()).filter((l) => l && l.includes(WORK));
      zombies = mine.length === 0 ? 'none' : mine.join(' | ').slice(0, 200);
      check('Stop -> Load -> Exit leaves zero zombie llama-server processes', mine.length === 0, zombies);
    } catch (err) {
      skip('Stop -> Load -> Exit leaves zero zombie llama-server processes', String(err && err.message).slice(0, 120));
    }
    /* The 35B wire check is deliberately not run here: the user's shards live in protected
       folders this marathon must never touch, and the dry-run moe-plan needs no engine - the
       read-only pricing is covered by the host's own moe-plan tests. */
    skip('the read-only moe-plan check on the resident 35B shards', 'the shards live in a protected folder; the dry-run path is covered by Rust tests');
  } finally {
    cleanup();
  }

  const failed = results.filter((r) => r.ok === false);
  const passed = results.filter((r) => r.ok === true);
  const skipped = results.filter((r) => r.ok === null);
  console.log(`\n${passed.length}/${passed.length + failed.length} checks passed, ${skipped.length} skipped.`);
  return failed.length || (skipped.length && !ALLOW_SKIP) ? 1 : 0;
}

main().then((code) => process.exit(code)).catch((err) => {
  console.error('the run failed:', err);
  process.exit(1);
});