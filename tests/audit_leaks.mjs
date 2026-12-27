/* Stage 9.6: the automated CDP leak and layout audit.
 *
 * Launches an ISOLATED copy of the release exe in %TEMP% (its own data folder, autoStart and
 * autoLoad off, its own UI port and CDP port, a unique instance tag), walks the screens in full
 * tab-switching cycles, and measures what leaks: net event listeners and intervals across the
 * cycles, detached DOM nodes and JS event listeners before and after, idle MutationObserver
 * removals per screen, and the 1920x1080 layout geometry (horizontal overflow, clipped
 * interactive controls). Every screen is screenshotted in the run's theme for visual inspection.
 *
 * The DevTools protocol rides the built-in WebSocket - the same native CDP client the regression
 * gate uses. No external browser automation dependency, no Playwright.
 *
 * Usage:  node tests/audit_leaks.mjs [--theme=dark|light] [--keep]
 *
 * Nothing here touches the user's running instance, the release data folder or any model weights.
 * Every route is warmed once before the GC baseline; only the measured navigation cycles count.
 * Exit 0 means no steady-state growth, redundant same-value repaint or true clipping. Changed
 * telemetry is reported separately as live updates; exit 1 preserves any real finding.
 * The isolated folder is removed on exit unless --keep is given. The pre-overhaul UI backup in
 * try\ui_backup_before_overhaul is never touched by this script.
 */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import net from 'node:net';
import { fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const THEME_ARG = process.argv.find((a) => a.startsWith('--theme='));
const THEME = THEME_ARG ? THEME_ARG.slice('--theme='.length) : 'dark';
if (THEME !== 'dark' && THEME !== 'light') {
  console.error(`unknown theme "${THEME}": the audit knows dark and light only`);
  process.exit(2);
}
const KEEP = process.argv.includes('--keep');

const TAG = `audit-${Date.now()}`;
const WORK = path.join(os.tmpdir(), `unstrata-audit-${TAG}`);
const SHOTS = path.join(WORK, 'shots');

/* The screens the audit walks, in the frame's own route table order. Hash routes: the router is
   the only authority for what is on screen. History is frame-drawn (#/history rewrites to the
   chat layer); Settings is the frame's own dialog route. Each is a distinct mount, which is what
   a leak shows up against. */
const SCREENS = [
  { name: 'chat', hash: '#/chat' },
  { name: 'models', hash: '#/models' },
  { name: 'monitor', hash: '#/monitor' },
  { name: 'tasks', hash: '#/tasks' },
  { name: 'skills', hash: '#/skills' },
  { name: 'settings', hash: '#/settings' },
  { name: 'history', hash: '#/history' },
  { name: 'notes', hash: '#/notes' },
];
const CYCLES = 5;

/* ---------- the DevTools protocol over the built-in WebSocket ---------- */
/* Copied verbatim from tests/ui_regression_gate.mjs: the same native client, the same rules. */
class CDP {
  constructor(ws) {
    this.ws = ws;
    this.next = 1;
    this.pending = new Map();
    this.handlers = new Map();
    ws.addEventListener('message', (m) => {
      let msg = null;
      try { msg = JSON.parse(String(m.data)); } catch { return; }
      if (msg.id && this.pending.has(msg.id)) {
        const { res, rej } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) rej(new Error(`${msg.error.message}: ${JSON.stringify(msg.error.data || {})}`));
        else res(msg.result);
      }
      if (msg.method && this.handlers.has(msg.method)) {
        for (const fn of this.handlers.get(msg.method)) {
          try { fn(msg.params); } catch { /* a diagnostic listener cannot break the audit */ }
        }
      }
    });
  }
  on(method, fn) {
    if (!this.handlers.has(method)) this.handlers.set(method, new Set());
    this.handlers.get(method).add(fn);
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
    if (r.exceptionDetails) {
      throw new Error(`page threw: ${r.exceptionDetails.exception?.description || r.exceptionDetails.text}`);
    }
    return r.result.value;
  }
  async shot(file) {
    const r = await this.send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(file, Buffer.from(r.data, 'base64'));
    return file;
  }
  close() { try { this.ws.close(); } catch { /* gone */ } }
}

async function waitFor(what, fn, timeoutMs, everyMs = 250) {
  const until = Date.now() + timeoutMs;
  for (;;) {
    try {
      const v = await fn();
      if (v) return v;
    } catch { /* not yet */ }
    if (Date.now() > until) throw new Error(`${what}: timed out after ${timeoutMs} ms`);
    await sleep(everyMs);
  }
}

function freePort() {
  return new Promise((res, rej) => {
    const s = net.createServer();
    s.on('error', rej);
    s.listen(0, '127.0.0.1', () => {
      const p = s.address().port;
      s.close(() => res(p));
    });
  });
}

async function httpJson(url, tries = 3) {
  for (let i = 0; i < tries; i++) {
    try {
      const r = await fetch(url);
      return await r.json();
    } catch {
      if (i === tries - 1) throw new Error(`http ${url} failed`);
      await sleep(400);
    }
  }
}

/* The counter injection: wraps the listener and interval primitives so the net count across the
   whole walk is one number. It rides addScriptToEvaluateOnNewDocument, so it is in place before
   the first paint and survives every hash navigation (the document never reloads between screens,
   which is exactly why a listener left behind by one screen is still counted on the next).

   The stack capture is the diagnostic half: while `capture` is on - the walk sets it once the
   baseline is read - every attachment records where it came from, so a per-cycle climb can be
   traced to its source instead of guessed at. The ring holds the walk's attachments, not the
   boot's. */
const COUNTERS = `
  window.__audit = { listeners: 0, timers: 0, capture: false, stacks: [] };
  const __oa = EventTarget.prototype.addEventListener;
  const __or = EventTarget.prototype.removeEventListener;
  const __oi = window.setInterval;
  const __oc = window.clearInterval;
  EventTarget.prototype.addEventListener = function () {
    window.__audit.listeners += 1;
    if (window.__audit.capture) {
      const lines = (new Error().stack || '').split('\\n').slice(2, 7).join(' <- ');
      window.__audit.stacks.push(lines);
      /* The ring keeps the LATEST attachments: the boot and the first mounts are known work, and a
         per-cycle climb shows up in what was attached last. */
      if (window.__audit.stacks.length > 80) window.__audit.stacks.shift();
    }
    return __oa.apply(this, arguments);
  };
  EventTarget.prototype.removeEventListener = function () { window.__audit.listeners -= 1; return __or.apply(this, arguments); };
  window.setInterval = function () { window.__audit.timers += 1; return __oi.apply(this, arguments); };
  window.clearInterval = function () { window.__audit.timers -= 1; return __oc.apply(this, arguments); };
`;

/* The detached-DOM and listener census the kernel keeps: garbage-collect first, then count. */
async function domCounters(cdp) {
  await cdp.send('HeapProfiler.enable');
  await cdp.send('HeapProfiler.collectGarbage');
  await sleep(300);
  await cdp.send('HeapProfiler.collectGarbage');
  const r = await cdp.send('Memory.getDOMCounters');
  return { nodes: r.nodes, jsEventListeners: r.jsEventListeners, documents: r.documents };
}

/* One screen's idle flicker census: observe the body for five seconds with the screen at rest.
   Same-value writes are redundant repaints; changed text and structural updates are reported as
   live telemetry so a real sensor reading is not mistaken for a leak. */
async function idleRemovedNodes(cdp) {
  return cdp.ev(`
    const seen = { added: 0, removed: 0, sameValue: 0, liveText: 0, liveStructural: 0, samples: [], sameSamples: [] };
    const label = (node) => {
      if (!node || node.nodeType !== 1) return 'text';
      const classes = String(node.className || '').split(/\\s+/).filter(Boolean).slice(0, 3).join('.');
      return node.tagName.toLowerCase() + (classes ? '.' + classes : '');
    };
    const textOf = (node) => String(node && node.textContent || '').replace(/\\s+/g, ' ').trim().slice(0, 60);
    const ob = new MutationObserver((records) => {
      for (const r of records) {
        seen.added += r.addedNodes.length;
        seen.removed += r.removedNodes.length;
        const removedText = Array.from(r.removedNodes).map(textOf).join('');
        const addedText = Array.from(r.addedNodes).map(textOf).join('');
        const sameText = removedText === addedText && (removedText.length > 0 || addedText.length > 0);
        const structural = Array.from(r.addedNodes).some((n) => n.nodeType === 1)
          || Array.from(r.removedNodes).some((n) => n.nodeType === 1);
        if (sameText) seen.sameValue += 1;
        else if (removedText || addedText) seen.liveText += 1;
        if (structural && !sameText) seen.liveStructural += 1;
        const sample = {
          target: label(r.target),
          added: r.addedNodes.length,
          removed: r.removedNodes.length,
          text: textOf(r.target),
          removedText: removedText || Array.from(r.removedNodes).map(textOf).join('|'),
          sameValue: sameText,
          liveText: !sameText && Boolean(removedText || addedText),
          liveStructural: structural && !sameText,
        };
        if (seen.samples.length < 8) seen.samples.push(sample);
        if (sameText && seen.sameSamples.length < 8) seen.sameSamples.push(sample);
      }
    });
    ob.observe(document.body, { childList: true, subtree: true });
    return new Promise((res) => setTimeout(() => { ob.disconnect(); res(seen); }, 5000));
  `);
}

/* The 1920x1080 geometry: horizontal overflow past the viewport, and interactive controls the
   viewport clips or collapses. A control below the fold is not clipped when a vertical scroller
   can reach it; horizontal overflow and non-scrollable clipping still count. Every screen is
   judged at the same size regardless of the window's own bounds. */
async function geometry(cdp) {
  return cdp.ev(`
    const de = document.documentElement;
    const vw = window.innerWidth, vh = window.innerHeight;
    const overflowX = Math.max(0, de.scrollWidth - vw);
    const bad = [];
    const scrollReachable = (el) => {
      for (let p = el.parentElement; p; p = p.parentElement) {
        const st = getComputedStyle(p);
        if (/(auto|scroll)/.test(st.overflowY) && p.scrollHeight > p.clientHeight + 1) return true;
      }
      return false;
    };
    const sel = 'button, a[href], input, select, textarea, [role="button"], [onclick]';
    for (const el of document.querySelectorAll(sel)) {
      const r = el.getBoundingClientRect();
      const st = getComputedStyle(el);
      if (st.display === 'none' || st.visibility === 'hidden' || r.width === 0 || r.height === 0) continue;
      const clippedRight = r.right > vw + 1;
      const clippedBottom = r.bottom > vh + 1 && !scrollReachable(el);
      const offLeft = r.left < -1;
      if (clippedRight || clippedBottom || offLeft) {
        bad.push({ tag: el.tagName.toLowerCase(), cls: String(el.className).slice(0, 40), right: Math.round(r.right), bottom: Math.round(r.bottom) });
      }
    }
    return { vw, vh, overflowX, clipped: bad.length, sample: bad.slice(0, 6) };
  `);
}

async function main() {
  const freshExe = path.join(REPO, 'src-tauri', 'target', 'release', 'unstrata_v2.exe');
  const exeSrc = fs.existsSync(freshExe) ? freshExe : path.join(REPO, 'Release', 'unstrata.exe');
  if (!fs.existsSync(exeSrc)) throw new Error(`release exe missing: ${exeSrc}`);
  fs.mkdirSync(path.join(WORK, 'data', 'sessions'), { recursive: true });
  fs.mkdirSync(SHOTS, { recursive: true });
  const exe = path.join(WORK, 'unstrata.exe');
  fs.copyFileSync(exeSrc, exe);
  /* The UI travels with the binary: ui_root(exe) is exe_dir/ui, so a copy beside the exe is what
     a shipped release serves. Fresh every run, because WORK is a new folder. */
  const uiSrc = path.join(REPO, 'Release', 'ui');
  const uiDest = path.join(WORK, 'ui');
  fs.cpSync(uiSrc, uiDest, { recursive: true });
  /* The isolated instance never raises the engine and never pages a model: both lifecycle
     spellings are off, and the scheme this run walks is seeded as the host's record. */
  fs.writeFileSync(path.join(WORK, 'data', 'app_settings.json'), JSON.stringify({ autoStart: false, autoLoad: false }));
  fs.writeFileSync(path.join(WORK, 'data', 'ui_prefs.json'), JSON.stringify({ scheme: THEME }));

  const port = await freePort();
  const cdpPort = await freePort();
  console.log(`isolated audit instance: port ${port}, cdp ${cdpPort}, work ${WORK}, theme ${THEME}`);

  const child = spawn(exe, [], {
    cwd: WORK,
    detached: false,
    stdio: 'ignore',
    env: {
      ...process.env,
      UNSTRATA_V2_UI_PORT: String(port),
      UNSTRATA_V2_INSTANCE_TAG: TAG,
      UNSTRATA_V2_DATA_DIR: path.join(WORK, 'data'),
      UNSTRATA_V2_UI: uiDest,
      WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${cdpPort}`,
    },
  });

  let cdp = null;
  const findings = { theme: THEME, work: WORK, screens: [], dom: null, listenerSeries: [], errors: [], consoleErrors: [], failedAssets: [] };
  try {
    await waitFor('api health', async () => {
      const r = await fetch(`http://127.0.0.1:${port}/api/health`);
      return r.ok ? await r.json() : null;
    }, 240000, 500);

    const target = await waitFor('cdp page target', async () => {
      const list = await httpJson(`http://127.0.0.1:${cdpPort}/json/list`);
      return Array.isArray(list) ? list.find((t) => t.type === 'page' && t.webSocketDebuggerUrl) : null;
    }, 60000, 500);
    cdp = await CDP.connect(target.webSocketDebuggerUrl);
    await cdp.send('Runtime.enable');
    await cdp.send('Page.enable');
    await cdp.send('Page.bringToFront');
    cdp.on('Runtime.consoleAPICalled', (params) => {
      if (params.type !== 'error') return;
      const text = (params.args || []).map((arg) => String(arg.value ?? arg.description ?? '')).join(' ');
      findings.consoleErrors.push(text.slice(0, 500));
    });
    cdp.on('Runtime.exceptionThrown', (params) => {
      findings.consoleErrors.push(String(params.exceptionDetails?.text || 'uncaught exception').slice(0, 500));
    });
    cdp.on('Network.loadingFailed', (params) => {
      if (params.canceled) return;
      findings.failedAssets.push(String(params.errorText || 'network failure').slice(0, 300));
    });
    cdp.on('Network.responseReceived', (params) => {
      const response = params.response || {};
      if (Number(response.status) < 400) return;
      let name = String(response.url || '');
      try { name = new URL(name).pathname; } catch { /* keep the original name */ }
      findings.failedAssets.push(`${response.status} ${name}`.slice(0, 300));
    });
    await cdp.send('Network.enable');
    /* The counter injection rides the next document, so arm it before the first navigation. */
    await cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: COUNTERS });
    /* One viewport for every screen: the geometry is judged at 1920x1080 regardless of the
       window's own bounds. */
    await cdp.send('Emulation.setDeviceMetricsOverride', { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });

    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${port}/#/chat` });
    await waitFor('first paint', () => cdp.ev(`return document.querySelectorAll('*').length > 20;`), 60000, 400);
    await sleep(1500);

    /* Warm every route once before reading the baseline. The old audit measured the first mounts as
       leak: cold screens, cached answers and first-listener attachments all landed after this point. */
    for (const screen of SCREENS) {
      await cdp.ev(`location.hash = ${JSON.stringify(screen.hash)}; return true;`);
      await sleep(700);
    }
    await sleep(1000);
    findings.dom = { before: await domCounters(cdp) };
    const base = await cdp.ev(`return window.__audit ? { listeners: window.__audit.listeners, timers: window.__audit.timers } : null;`);
    findings.baselineCounters = base;
    /* The warm-up's attachments are baseline, not leak; the measured walk's are what the stacks are for. */
    await cdp.ev(`window.__audit.capture = true; return true;`);

    /* The walk: CYCLES full passes over every screen. Listener and timer nets are read after each
       pass, so a leak shows as a monotonic climb across the series. Each screen is also idled
       for its flicker census and screenshotted, on the first pass only (the later passes measure
       the leak, they do not need another picture of the same screen). */
    for (let cycle = 0; cycle < CYCLES; cycle++) {
      /* The stack ring resets at each cycle's start: the first cycle's mounts are known work, and
         an emptied ring makes every later cycle's snapshot exactly what that cycle added. */
      await cdp.ev(`window.__audit.stacks.length = 0; return true;`);
      const steady = cycle === CYCLES - 1;
      for (const screen of SCREENS) {
        try {
          await cdp.ev(`location.hash = ${JSON.stringify(screen.hash)}; return true;`);
          await sleep(700);
          if (cycle === 0) {
            /* The first measured pass records geometry and a screenshot after the warm-up. The idle
               census stays on the last pass, when route answers and first-mount work have settled. */
            const geo = await geometry(cdp);
            const shot = await cdp.shot(path.join(SHOTS, `${THEME}-${screen.name}.png`));
            findings.screens.push({ name: screen.name, hash: screen.hash, idleRemoved: null, idleAdded: null, idleSamples: [], idleSameSamples: [], geometry: geo, shot });
          }
          if (steady) {
            /* The last pass measures a settled screen: everything is mounted and the pollers run,
               so any removal counted here is a true flicker leak. */
            const idle = await idleRemovedNodes(cdp);
            const rec = findings.screens.find((s) => s.name === screen.name);
            if (rec) {
              rec.idleRemoved = idle.removed;
              rec.idleAdded = idle.added;
              rec.idleSameValue = idle.sameValue;
              rec.idleLiveText = idle.liveText;
              rec.idleLiveStructural = idle.liveStructural;
              rec.idleSamples = idle.samples || [];
              rec.idleSameSamples = idle.sameSamples || [];
            }
          }
        } catch (e) {
          findings.errors.push(`screen ${screen.name} cycle ${cycle}: ${e.message}`);
        }
      }
      const counters = await cdp.ev(`return window.__audit ? { listeners: window.__audit.listeners, timers: window.__audit.timers } : null;`);
      findings.listenerSeries.push({ cycle: cycle + 1, counters });
      findings.cycleStacks = findings.cycleStacks || {};
      findings.cycleStacks[cycle + 1] = await cdp.ev(`return window.__audit ? window.__audit.stacks.slice(0, 30) : [];`);
    }

    findings.dom = { before: findings.dom.before, after: await domCounters(cdp) };
    findings.listenerStacks = await cdp.ev(`return window.__audit ? window.__audit.stacks.slice(-40) : [];`);

    /* The verdict, per theme: DOM/listener growth and true clipping fail. Same-value writes are
       redundant repaints and fail too; changed telemetry is reported separately as live updates. */
    const d0 = findings.dom.before, d1 = findings.dom.after;
    findings.verdict = {
      domNodeGrowth: d1.nodes - d0.nodes,
      domListenerGrowth: d1.jsEventListeners - d0.jsEventListeners,
      domDocumentGrowth: d1.documents - d0.documents,
      listenerNetGrowth: (findings.listenerSeries[CYCLES - 1]?.counters?.listeners ?? 0) - (base?.listeners ?? 0),
      timerNetGrowth: (findings.listenerSeries[CYCLES - 1]?.counters?.timers ?? 0) - (base?.timers ?? 0),
      screensWithIdleRepaint: findings.screens.filter((s) => (s.idleSameValue || 0) > 0).map((s) => s.name),
      screensWithLiveUpdates: findings.screens.filter((s) => (s.idleLiveText || 0) + (s.idleLiveStructural || 0) > 0).map((s) => s.name),
      screensWithStructuralUpdates: findings.screens.filter((s) => (s.idleLiveStructural || 0) > 0).map((s) => s.name),
      screensWithOverflow: findings.screens.filter((s) => s.geometry.overflowX > 0).map((s) => s.name),
      screensWithClipped: findings.screens.filter((s) => s.geometry.clipped > 0).map((s) => s.name),
      consoleErrors: findings.consoleErrors.length,
      failedAssets: findings.failedAssets.length,
    };
  } catch (e) {
    findings.fatal = e.message;
  } finally {
    if (cdp) cdp.close();
    try { child.kill(); } catch { /* gone */ }
    await sleep(800);
  }

  console.log(JSON.stringify(findings, null, 2));
  if (!KEEP) {
    try { fs.rmSync(WORK, { recursive: true, force: true }); } catch { /* best effort */ }
  } else {
    console.log(`kept: ${WORK}`);
  }
  const v = findings.verdict || {};
  const failed = Boolean(
    findings.fatal
    || findings.errors.length
    || findings.consoleErrors.length
    || findings.failedAssets.length
    || (v.domNodeGrowth || 0) > 0
    || (v.domListenerGrowth || 0) > 0
    || (v.domDocumentGrowth || 0) > 0
    || (v.listenerNetGrowth || 0) > 0
    || (v.timerNetGrowth || 0) > 0
    || (v.screensWithIdleRepaint || []).length
    || (v.screensWithOverflow || []).length
    || (v.screensWithClipped || []).length
  );
  process.exit(failed ? 1 : 0);
}

main().catch((e) => { console.error(e); process.exit(1); });