/* Wave 9: the per-model preset shelf and the HISTORY filter, end to end in a real isolated
   WebView2. A fake four-byte GGUF on the models root gives the shelf something to key on:
   selecting it in RUN SETTINGS and pressing a reasoning pill saves the preset, and the host's
   own door reads it back. The HISTORY screen then filters by the typed query with a 150 ms
   debounce and Escape restores the whole list. The instance lives in %TEMP% and dies at the end. */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';

const REPO = 'C:\\UnStrataV2.1';
const EXE = path.join(REPO, 'src-tauri', 'target', 'release', 'unstrata_v2.exe');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function freePort() {
  return new Promise((resolve, rej) => {
    const srv = net.createServer();
    srv.once('error', rej);
    srv.listen(0, '127.0.0.1', () => { const p = srv.address().port; srv.close(() => resolve(p)); });
  });
}

class CDP {
  constructor(ws) {
    this.ws = ws; this.next = 1; this.pending = new Map();
    ws.addEventListener('message', (m) => {
      const msg = JSON.parse(String(m.data));
      if (msg.id && this.pending.has(msg.id)) { this.pending.get(msg.id)(msg); this.pending.delete(msg.id); }
    });
  }
  static async connect(url) {
    const ws = new WebSocket(url);
    await new Promise((res, rej) => { ws.addEventListener('open', res, { once: true }); ws.addEventListener('error', rej, { once: true }); });
    return new CDP(ws);
  }
  send(method, params = {}) {
    const id = this.next++;
    this.ws.send(JSON.stringify({ id, method, params }));
    return new Promise((res) => this.pending.set(id, res));
  }
  async ev(body) {
    const r = await this.send('Runtime.evaluate', { expression: `(async () => { ${body} })()`, returnByValue: true, awaitPromise: true });
    return r.result && r.result.result ? r.result.result.value : null;
  }
}

let failures = 0;
function check(name, cond, detail) {
  if (!cond) { failures += 1; console.log(`FAIL  ${name}${detail !== undefined ? `  [${detail}]` : ''}`); }
  else console.log(`ok    ${name}`);
}

const WORK = path.join(os.tmpdir(), `unstrata-preset-hist-${Date.now()}`);
const MODELS = path.join(WORK, 'models');
const at = (m) => new Date(1764000000000 + m * 60000).toISOString();
fs.mkdirSync(path.join(WORK, 'data', 'sessions'), { recursive: true });
fs.mkdirSync(MODELS, { recursive: true });
fs.writeFileSync(path.join(MODELS, 'fake.gguf'), Buffer.from([0x47, 0x47, 0x55, 0x46]));
for (const [id, title] of [['alpha-one', 'Alpha chat'], ['beta-two', 'Beta notes']]) {
  fs.writeFileSync(path.join(WORK, 'data', 'sessions', `${id}.jsonl`), [
    JSON.stringify({ createdAt: at(0), id, title, type: 'session', updatedAt: at(3) }),
    JSON.stringify({ content: `hello from ${title}`, role: 'user', type: 'message', at: at(0) }),
    JSON.stringify({ content: 'answer', role: 'assistant', type: 'message', at: at(1) }),
  ].join('\n') + '\n');
}
fs.writeFileSync(path.join(WORK, 'data', 'ui_prefs.json'), JSON.stringify({ scheme: 'dark' }));
fs.cpSync(path.join(REPO, 'Release', 'ui'), path.join(WORK, 'ui'), { recursive: true });
fs.copyFileSync(EXE, path.join(WORK, 'unstrata.exe'));
fs.mkdirSync(path.join(WORK, 'engine'), { recursive: true });
fs.symlinkSync(path.join(REPO, 'Release', 'engine', 'upstream-cuda'), path.join(WORK, 'engine', 'upstream-cuda'), 'junction');

const apiPort = await freePort();
const cdpPort = await freePort();
const TOKEN = 'preset-hist-token-0123456789';
const child = spawn(path.join(WORK, 'unstrata.exe'), [], {
  cwd: WORK, stdio: 'ignore',
  env: {
    ...process.env,
    UNSTRATA_V2_UI_PORT: String(apiPort),
    UNSTRATA_V2_INSTANCE_TAG: `preset-hist-${Date.now()}`,
    UNSTRATA_V2_DATA_DIR: path.join(WORK, 'data'),
    UNSTRATA_V2_UI: path.join(WORK, 'ui'),
    UNSTRATA_V2_BOOT_TOKEN: TOKEN,
    UNSTRATA_V2_MODELS_DIR: MODELS,
    WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${cdpPort}`,
  },
});

try {
  for (let i = 0; i < 240; i++) {
    try { const r = await fetch(`http://127.0.0.1:${apiPort}/api/health`); if (r.ok) break; } catch { /* booting */ }
    await sleep(500);
  }
  let target = null;
  for (let i = 0; i < 120 && !target; i++) {
    try { const l = await (await fetch(`http://127.0.0.1:${cdpPort}/json/list`)).json(); target = Array.isArray(l) ? l.find((t) => t.type === 'page' && t.webSocketDebuggerUrl) : null; } catch { /* waiting */ }
    await sleep(400);
  }
  const cdp = await CDP.connect(target.webSocketDebuggerUrl);
  await cdp.send('Runtime.enable');
  await cdp.send('Page.enable');

  /* ---- the preset shelf ---- */
  await cdp.send('Page.navigate', { url: `http://127.0.0.1:${apiPort}/#/chat` });
  await sleep(2200);
  await cdp.ev(`const b = document.querySelector('.composer-tuning') || document.querySelector('[aria-label="Run settings"]'); if (b) b.click(); return true;`);
  await sleep(900);
  const chosen = await cdp.ev(`
    const sel = document.querySelector('.unstrata-run__model-select');
    if (!sel) return null;
    const opt = [...sel.options].find((o) => o.value);
    if (!opt) return null;
    sel.value = opt.value;
    sel.dispatchEvent(new Event('change', { bubbles: true }));
    return opt.value;
  `);
  check('the RUN SETTINGS selector lists the disk model', Boolean(chosen), JSON.stringify(chosen));
  await sleep(1200);
  const pill = await cdp.ev(`
    const auto = document.querySelector('.unstrata-capsule-pill[data-level="auto"]');
    if (!auto) return null;
    auto.click();
    return true;
  `);
  check('the reasoning pills answer for the selected model', pill === true);
  await sleep(700);
  const stored = await (await fetch(`http://127.0.0.1:${apiPort}/api/models/preset/${encodeURIComponent(chosen || '')}`, { headers: { 'x-unstrata-token': TOKEN } })).json();
  check('the preset persists on the host under the model id', stored && stored.set && stored.set.thinking === 'auto', JSON.stringify(stored).slice(0, 160));

  /* ---- the HISTORY filter ---- */
  await cdp.send('Page.navigate', { url: `http://127.0.0.1:${apiPort}/#/history` });
  await sleep(1800);
  const all = await cdp.ev(`return document.querySelectorAll('.history-row').length;`);
  check('the HISTORY screen lists both seeded chats', all === 2, `rows=${all}`);
  await cdp.ev(`
    const box = document.querySelector('.history-search__input');
    box.value = 'alpha';
    box.dispatchEvent(new Event('input', { bubbles: true }));
    return true;
  `);
  await sleep(500);
  const filtered = await cdp.ev(`return [...document.querySelectorAll('.history-row__name')].map((n) => n.textContent);`);
  check('the debounce settles on one matching chat', Array.isArray(filtered) && filtered.length === 1 && filtered[0] === 'Alpha chat', JSON.stringify(filtered));
  await cdp.ev(`
    const box = document.querySelector('.history-search__input');
    box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    return true;
  `);
  await sleep(400);
  const restored = await cdp.ev(`return { rows: document.querySelectorAll('.history-row').length, value: document.querySelector('.history-search__input').value };`);
  check('Escape clears the filter and restores the list', restored && restored.rows === 2 && restored.value === '', JSON.stringify(restored));
  cdp.ws.close();
} finally {
  try { child.kill(); } catch { /* gone */ }
  await sleep(600);
  try { fs.rmdirSync(path.join(WORK, 'engine', 'upstream-cuda')); } catch { /* no junction */ }
  try { fs.rmSync(WORK, { recursive: true, force: true }); } catch { /* best effort */ }
}

console.log(failures === 0 ? 'preset + history: all checks passed' : `preset + history: ${failures} check(s) failed`);
process.exit(failures === 0 ? 0 : 1);