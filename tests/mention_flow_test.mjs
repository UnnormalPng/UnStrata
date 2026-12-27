/* The @mention flow, end to end in a real isolated WebView2: typing `@` opens the popover,
   typing filters it, Enter selects without ever sending the chat (the capture-phase interceptor
   stops the key before the composer's own send door sees it), the typed slice is replaced, a chip
   hangs on the wrapping bar, and selecting the same target twice leaves one chip. Escape closes.
   The instance lives in %TEMP% with its own workspace folder and is removed at the end. */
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

const WORK = path.join(os.tmpdir(), `unstrata-mention-flow-${Date.now()}`);
const WS = path.join(WORK, 'workspace');
fs.mkdirSync(path.join(WORK, 'data', 'sessions'), { recursive: true });
fs.mkdirSync(WS, { recursive: true });
fs.writeFileSync(path.join(WS, 'notes.md'), '# notes\nthe mention test file\n');
fs.cpSync(path.join(REPO, 'Release', 'ui'), path.join(WORK, 'ui'), { recursive: true });
fs.copyFileSync(EXE, path.join(WORK, 'unstrata.exe'));
fs.mkdirSync(path.join(WORK, 'engine'), { recursive: true });
fs.symlinkSync(path.join(REPO, 'Release', 'engine', 'upstream-cuda'), path.join(WORK, 'engine', 'upstream-cuda'), 'junction');
fs.writeFileSync(path.join(WORK, 'data', 'ui_prefs.json'), JSON.stringify({ scheme: 'dark' }));

const apiPort = await freePort();
const cdpPort = await freePort();
const child = spawn(path.join(WORK, 'unstrata.exe'), [], {
  cwd: WORK, stdio: 'ignore',
  env: {
    ...process.env,
    UNSTRATA_V2_UI_PORT: String(apiPort),
    UNSTRATA_V2_INSTANCE_TAG: `mention-flow-${Date.now()}`,
    UNSTRATA_V2_DATA_DIR: path.join(WORK, 'data'),
    UNSTRATA_V2_UI: path.join(WORK, 'ui'),
    UNSTRATA_V2_BOOT_TOKEN: 'mention-flow-token-0123456789',
    UNSTRATA_V2_WORKSPACE_DIR: WS,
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
  await cdp.send('Page.navigate', { url: `http://127.0.0.1:${apiPort}/#/chat` });
  await sleep(2500);

  const painted = await cdp.ev(`return !!document.querySelector('.st-composer textarea');`);
  check('the composer paints', painted === true);

  /* Type a lone @: the popover opens over the workspace's one file. */
  await cdp.ev(`
    const ta = document.querySelector('.st-composer textarea');
    ta.focus();
    ta.value = '@';
    ta.dispatchEvent(new Event('input', { bubbles: true }));
    return true;
  `);
  const opened = await cdp.ev(`
    const pop = document.querySelector('.unstrata-mention');
    return { open: pop && pop.dataset.open === 'true', rows: pop ? pop.querySelectorAll('[role="option"]').length : 0 };
  `);
  check('typing @ opens the popover with the workspace files', opened && opened.open === true && opened.rows >= 1, JSON.stringify(opened));

  /* Filter to the file, then Enter selects without sending. */
  await cdp.ev(`
    const ta = document.querySelector('.st-composer textarea');
    ta.value = '@notes';
    ta.setSelectionRange(6, 6);
    ta.dispatchEvent(new Event('input', { bubbles: true }));
    return true;
  `);
  await sleep(600);
  const filtered = await cdp.ev(`
    const pop = document.querySelector('.unstrata-mention');
    const rows = pop ? [...pop.querySelectorAll('[role="option"]')].map((r) => r.textContent) : [];
    return rows;
  `);
  check('the popover filters to the typed query', Array.isArray(filtered) && filtered.some((t) => t.includes('notes.md')), JSON.stringify(filtered));

  const rowsBefore = await cdp.ev(`return document.querySelectorAll('.st-msg').length;`);
  await cdp.ev(`
    const ta = document.querySelector('.st-composer textarea');
    ta.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    return true;
  `);
  await sleep(700);
  const afterEnter = await cdp.ev(`
    const ta = document.querySelector('.st-composer textarea');
    const pop = document.querySelector('.unstrata-mention');
    const chips = [...document.querySelectorAll('.unstrata-mention-chip__label')].map((c) => c.textContent);
    return { value: ta.value, open: pop && pop.dataset.open === 'true', chips, rows: document.querySelectorAll('.st-msg').length };
  `);
  check('Enter selects the option and closes the popover', afterEnter && afterEnter.open === false, JSON.stringify(afterEnter));
  check('the typed slice is replaced by the chip word', afterEnter && afterEnter.value.startsWith('@notes.md '), JSON.stringify(afterEnter && afterEnter.value));
  check('a chip hangs on the bar', afterEnter && afterEnter.chips.length === 1 && afterEnter.chips[0] === '@notes.md', JSON.stringify(afterEnter && afterEnter.chips));
  check('the capture-phase Enter never sent the chat', afterEnter && afterEnter.rows === rowsBefore, `rows ${rowsBefore} -> ${afterEnter && afterEnter.rows}`);

  /* Selecting the same target again leaves one chip: dedupe. */
  await cdp.ev(`
    const ta = document.querySelector('.st-composer textarea');
    ta.value = ta.value + '@notes';
    ta.setSelectionRange(ta.value.length, ta.value.length);
    ta.dispatchEvent(new Event('input', { bubbles: true }));
    return true;
  `);
  await sleep(600);
  await cdp.ev(`
    const ta = document.querySelector('.st-composer textarea');
    ta.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    return true;
  `);
  await sleep(500);
  const dedup = await cdp.ev(`
    return { chips: document.querySelectorAll('.unstrata-mention-chip').length };
  `);
  check('selecting the same target twice leaves one chip', dedup && dedup.chips === 1, JSON.stringify(dedup));

  /* Escape closes the popover. */
  await cdp.ev(`
    const ta = document.querySelector('.st-composer textarea');
    ta.value = '@';
    ta.setSelectionRange(1, 1);
    ta.dispatchEvent(new Event('input', { bubbles: true }));
    return true;
  `);
  await sleep(400);
  await cdp.ev(`
    const ta = document.querySelector('.st-composer textarea');
    ta.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    return true;
  `);
  await sleep(300);
  const closed = await cdp.ev(`
    const pop = document.querySelector('.unstrata-mention');
    return pop ? pop.dataset.open !== 'true' : true;
  `);
  check('Escape closes the popover', closed === true);

  /* The chip bar takes no layout when empty after removal. */
  await cdp.ev(`
    const x = document.querySelector('.unstrata-mention-chip__x');
    if (x) x.click();
    return true;
  `);
  await sleep(300);
  const emptyBar = await cdp.ev(`
    const bar = document.querySelector('.unstrata-mention-chips');
    return { display: bar ? getComputedStyle(bar).display : 'missing', chips: document.querySelectorAll('.unstrata-mention-chip').length };
  `);
  check('the chip bar hides itself when empty', emptyBar && emptyBar.display === 'none' && emptyBar.chips === 0, JSON.stringify(emptyBar));
  cdp.ws.close();
} finally {
  try { child.kill(); } catch { /* gone */ }
  await sleep(600);
  try { fs.rmdirSync(path.join(WORK, 'engine', 'upstream-cuda')); } catch { /* no junction */ }
  try { fs.rmSync(WORK, { recursive: true, force: true }); } catch { /* best effort */ }
}

console.log(failures === 0 ? 'mention flow: all checks passed' : `mention flow: ${failures} check(s) failed`);
process.exit(failures === 0 ? 0 : 1);