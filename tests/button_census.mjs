/* Button census - the dead-door sweep - zero dependencies, Node 20+.
   Launches an ISOLATED copy of the release exe in %TEMP% (its own data folder, autoStart/autoLoad
   off, its own ports, its own single-instance tag) and walks every screen. On each screen every
   visible interactive control is measured: does it carry a listener of its own, does it sit under a
   delegated click handler, or does it answer to a native behaviour (summary toggle, anchor
   navigation, form submit, label proxy)? A control with none of the three is a dead door - a tile
   that looks actionable and does nothing - and is listed.

   The sweep is a report by default: dead doors are named, never failed. --strict turns the report
   into a gate (exit 1 on any dead control), for the day the census is expected to stay clean.

   Usage:  node tests/button_census.mjs [--strict] [--keep] [--screen=NAME]
   Exit 0 = report printed (and, with --strict, no dead control found). */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const STRICT = process.argv.includes('--strict');
const KEEP = process.argv.includes('--keep');
const ONLY_SCREEN = (process.argv.find((a) => a.startsWith('--screen=')) || '').slice('--screen='.length);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const TAG = `census-${Date.now()}`;
const WORK = path.join(os.tmpdir(), `unstrata-census-${TAG}`);
const SHOTS = path.join(WORK, 'shots');

const SCREENS = [
  { name: 'chat', hash: '#/chat' },
  { name: 'models', hash: '#/models' },
  { name: 'monitor', hash: '#/monitor' },
  { name: 'tasks', hash: '#/tasks' },
  { name: 'skills', hash: '#/skills' },
  { name: 'settings', hash: '#/settings' },
  { name: 'history', hash: '#/history' },
];

/* ---------- the DevTools protocol over the built-in WebSocket ---------- */
/* Copied from tests/audit_leaks.mjs: the same native client, the same rules. */
class CDP {
  constructor(ws) {
    this.ws = ws;
    this.next = 1;
    this.pending = new Map();
    ws.addEventListener('message', (m) => {
      let msg = null;
      try { msg = JSON.parse(String(m.data)); } catch { return; }
      if (msg.id && this.pending.has(msg.id)) {
        const { res, rej } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) rej(new Error(`${msg.error.message}: ${JSON.stringify(msg.error.data || {})}`));
        else res(msg.result);
      }
    });
  }
  static async connect(url) {
    const ws = new WebSocket(url);
    await new Promise((res, rej) => {
      ws.addEventListener('open', res, { once: true });
      ws.addEventListener('error', () => rej(new Error(`websocket failed`)), { once: true });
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

async function httpJson(url) {
  for (let i = 0; i < 5; i += 1) {
    try {
      const r = await fetch(url);
      if (r.ok) return await r.json();
    } catch { /* retry */ }
    await sleep(300);
  }
  return null;
}

/* The census body. getEventListeners is the DevTools command-line API, so the evaluate carries
   includeCommandLineAPI. A control counts as alive when ANY of these is true:
     1. it carries a listener of its own (click, change, input, submit, keydown, pointerdown...);
     2. an ancestor carries a delegated click/pointer handler (the frame's own delegation pattern);
     3. it answers to a native behaviour with no JS: SUMMARY toggles its details, an anchor navigates,
        a control inside a form submits, a LABEL proxies its control, a checkbox/radio/select carries
        its own state UI, or it is disabled (inert by intent, named as such).
   Everything else is a dead door: it looks actionable and does nothing. */
const CENSUS_BODY = `
  const sel = 'button, a[href], input, select, textarea, summary, [role="button"]';
  const out = [];
  const seen = new Set();
  for (const el of document.querySelectorAll(sel)) {
    if (seen.has(el)) continue;
    seen.add(el);
    const st = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    if (st.display === 'none' || st.visibility === 'hidden' || r.width < 1 || r.height < 1) continue;
    const tag = el.tagName.toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();
    const label = (el.getAttribute('aria-label') || el.textContent || el.title || el.value || '').trim().slice(0, 60);
    const testid = el.getAttribute('data-testid') || '';
    const cls = String(el.className).slice(0, 60);
    const disabled = el.disabled === true || el.getAttribute('aria-disabled') === 'true';

    const hasClick = (lis) => Boolean((lis.click && lis.click.length) || (lis.pointerdown && lis.pointerdown.length) || (lis.mousedown && lis.mousedown.length));
    let own = 0;
    let delegated = false;
    try {
      const lis = getEventListeners(el);
      own = Object.values(lis).reduce((n, arr) => n + (arr ? arr.length : 0), 0);
    } catch { own = 0; }
    if (!own) {
      let p = el.parentElement;
      while (p && p !== document.documentElement) {
        try {
          if (hasClick(getEventListeners(p))) { delegated = true; break; }
        } catch { /* a node without the API */ }
        p = p.parentElement;
      }
    }
    /* Document-level listeners are this UI's capture-phase door pattern (the file picker, the engine
       chip, new-chat): a handler there may still refuse this very control, so a document click
       listener makes the control REVIEW, never a clean pass. Only a control with no listener of its
       own, under no delegated ancestor, and no document click handler at all is dead. */
    let docClick = false;
    if (!own && !delegated) {
      try { docClick = hasClick(getEventListeners(document)); } catch { docClick = false; }
    }
    const native = tag === 'summary' || tag === 'a'
      || (el.closest('form') && (type === 'submit' || tag === 'select' || (tag === 'input' && ['checkbox', 'radio'].includes(type))))
      || (tag === 'label' && (el.htmlFor || el.querySelector('input, select, textarea')))
      || (tag === 'input' && ['checkbox', 'radio', 'range', 'color', 'file'].includes(type))
      || (tag === 'select' || tag === 'textarea');
    const alive = own > 0 || delegated || native || disabled;
    out.push({
      tag, type, label, testid, cls, disabled,
      own, delegated, native, docClick, alive,
      why: alive
        ? (own ? 'own-listener' : delegated ? 'delegated' : native ? 'native' : 'disabled')
        : docClick ? 'REVIEW' : 'DEAD',
    });
  }
  return out;
`;

async function main() {
  const freshExe = path.join(REPO, 'src-tauri', 'target', 'release', 'unstrata_v2.exe');
  const exeSrc = fs.existsSync(freshExe) ? freshExe : path.join(REPO, 'Release', 'unstrata.exe');
  if (!fs.existsSync(exeSrc)) throw new Error(`release exe missing: ${exeSrc}`);
  fs.mkdirSync(path.join(WORK, 'data', 'sessions'), { recursive: true });
  fs.mkdirSync(SHOTS, { recursive: true });
  fs.copyFileSync(exeSrc, path.join(WORK, 'unstrata.exe'));
  fs.cpSync(path.join(REPO, 'Release', 'ui'), path.join(WORK, 'ui'), { recursive: true });
  fs.writeFileSync(path.join(WORK, 'data', 'app_settings.json'), JSON.stringify({ autoStart: false, autoLoad: false }));
  fs.writeFileSync(path.join(WORK, 'data', 'ui_prefs.json'), JSON.stringify({ scheme: 'dark' }));

  const port = await freePort();
  const cdpPort = await freePort();
  console.log(`census instance: api ${port}, cdp ${cdpPort}, work ${WORK}`);

  const child = spawn(path.join(WORK, 'unstrata.exe'), [], {
    cwd: WORK,
    detached: false,
    stdio: 'ignore',
    env: {
      ...process.env,
      UNSTRATA_V2_UI_PORT: String(port),
      UNSTRATA_V2_INSTANCE_TAG: TAG,
      UNSTRATA_V2_DATA_DIR: path.join(WORK, 'data'),
      UNSTRATA_V2_UI: path.join(WORK, 'ui'),
      // The census owns its own engine band (27000): a second host polling another run's engine
      // with its own empty key is a wall of "unauthorized" and a turn that never reaches the model.
      UNSTRATA_V2_ENGINE_PORT_BASE: '27000',
      WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${cdpPort}`,
    },
  });
  fs.writeFileSync(path.join(WORK, 'pid.txt'), String(child.pid));

  const stop = () => {
    try { child.kill(); } catch { /* gone */ }
    if (!KEEP) {
      try { fs.rmSync(WORK, { recursive: true, force: true }); } catch { /* best effort */ }
    }
  };

  let cdp = null;
  const dead = [];
  const review = [];
  const rows = [];
  try {
    for (let i = 0; i < 240; i += 1) {
      try {
        const r = await fetch(`http://127.0.0.1:${port}/api/health`);
        if (r.ok) break;
      } catch { /* coming up */ }
      await sleep(500);
    }
    const target = await httpJson(`http://127.0.0.1:${cdpPort}/json/list`);
    const page = Array.isArray(target) ? target.find((t) => t.type === 'page' && t.webSocketDebuggerUrl) : null;
    if (!page) throw new Error('no CDP page target');
    cdp = await CDP.connect(page.webSocketDebuggerUrl);
    await cdp.send('Runtime.enable');
    await cdp.send('Page.enable');
    await cdp.send('Page.bringToFront');

    for (const screen of SCREENS) {
      if (ONLY_SCREEN && screen.name !== ONLY_SCREEN) continue;
      await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/${screen.hash}` });
      await sleep(2500); // the screens mount and paint on the refresh tick
      // The census body runs through the command-line API door: getEventListeners lives there.
      const r = await cdp.send('Runtime.evaluate', {
        expression: `(() => { ${CENSUS_BODY} })()`,
        returnByValue: true,
        includeCommandLineAPI: true,
      });
      const list = r.result && r.result.value ? r.result.value : [];
      await cdp.shot(path.join(SHOTS, `${screen.name}.png`));
      for (const c of list) {
        rows.push({ screen: screen.name, ...c });
        if (!c.alive && c.why === 'DEAD') dead.push({ screen: screen.name, ...c });
        if (!c.alive && c.why === 'REVIEW') review.push({ screen: screen.name, ...c });
      }
      console.log(`${screen.name}: ${list.length} controls, ${list.filter((c) => !c.alive && c.why === 'DEAD').length} dead, ${list.filter((c) => !c.alive && c.why === 'REVIEW').length} review`);
    }
  } finally {
    if (cdp) cdp.close();
    stop();
  }

  console.log(`\n${rows.length} controls measured across the walk.`);
  if (dead.length) {
    console.log(`\nDEAD DOORS (${dead.length}) - no listener of their own, under no delegated ancestor, and no document handler:`);
    for (const d of dead) {
      console.log(`  [${d.screen}] <${d.tag}${d.type ? ` type=${d.type}` : ''}> "${d.label || '(no label)'}" testid=${d.testid || '-'} class=${d.cls}`);
    }
  } else {
    console.log('\nNo dead doors found.');
  }
  if (review.length) {
    console.log(`\nREVIEW (${review.length}) - wired through a document-level handler the census cannot attribute to them individually; confirmed by hand or left as a known pattern:`);
    for (const d of review) {
      console.log(`  [${d.screen}] <${d.tag}${d.type ? ` type=${d.type}` : ''}> "${d.label || '(no label)'}" testid=${d.testid || '-'} class=${d.cls}`);
    }
  }
  fs.writeFileSync(path.join(REPO, 'try', 'button_census.json'), JSON.stringify({ rows, dead, review }, null, 2));
  console.log(`full report: try/button_census.json`);
  return STRICT && dead.length ? 1 : 0;
}

main().then((code) => process.exit(code)).catch((err) => {
  console.error('the census itself failed:', err);
  process.exit(2);
});