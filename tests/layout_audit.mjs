/* Deep-hardening Stage 8: the isolated layout geometry and theme contrast audit.

   Launches an ISOLATED copy of the release exe in %TEMP% (its own data folder, autoStart/autoLoad
   off, its own single-instance tag, its own free ports, the repo UI served from disk) and drives the
   real WebView2 over the DevTools protocol. Nothing here touches the user's running instance, the
   release data folder or any model weights, and the whole tree is removed in a finally block even
   when a check fails.

   For BOTH schemes - the canonical presets OLED Black (#000000 canvas) and Pure White (#ffffff
   canvas), the two strictly achromatic ladders - every screen is visited (Chat, Models, Monitor,
   Skills, Tasks, History, Notes, App Settings) and every Stage 5/6
   overlay is opened (Command Palette, Context Inspector, Shortcuts modal), and each surface is held
   to four laws:
     1. Zero horizontal overflow: no element's scrollWidth may exceed the window's clientWidth.
     2. Zero clipped controls: no visible button or label may hide its own text (an intentional
        ellipsis truncation excepted - that is a choice, not a bug).
     3. Non-zero bounding boxes: every visible control has a real box.
     4. Contrast: the page ink on the canvas meets WCAG AA (4.5:1) in both schemes.
   The studio retired its five extra palettes (Night Stage C); the release keeps the two strictly
   achromatic ladders. The two-theme cycle walks OLED Black and Pure White: each lands its own canvas,
   holds contrast at WCAG AA, and the cycle leaves the DOM flat. The family toggle's contract (one
   press flips the family, the next restores the exact dark palette) is pinned at the end.

   Usage:  node tests/layout_audit.mjs
   Exit 0 = every check passed. */

import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { setDownloadBehavior } from './cdp_download.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = process.env.UNSTRATA_QA_REPO ? path.resolve(process.env.UNSTRATA_QA_REPO) : path.resolve(HERE, '..');
const TAG = `layout-${Date.now()}`;
const WORK = path.join(os.tmpdir(), `unstrata-layout-audit-${TAG}`);

const results = [];
function check(name, ok, detail) {
  results.push({ name, ok: !!ok, detail: String(detail ?? '') });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail !== undefined ? `  [${detail}]` : ''}`);
}
function sleep(ms) { return new Promise((res) => setTimeout(res, ms)); }
async function httpJson(url) {
  const r = await fetch(url);
  return r.json();
}
function freePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.listen(0, '127.0.0.1', () => {
      const port = srv.address().port;
      srv.close(() => resolve(port));
    });
    srv.on('error', reject);
  });
}
async function waitFor(label, fn, timeoutMs, stepMs) {
  const at = Date.now();
  for (;;) {
    let value = null;
    try { value = await fn(); } catch { value = null; }
    if (value) return value;
    if (Date.now() - at > timeoutMs) throw new Error(`timed out waiting for ${label}`);
    await sleep(stepMs || 300);
  }
}

/* A minimal CDP client on the runtime WebSocket Node ships with. */
class CDP {
  static async connect(url) {
    const ws = new WebSocket(url);
    await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
    const cdp = new CDP(ws);
    cdp.seq = 0;
    ws.onmessage = (event) => {
      const msg = JSON.parse(event.data);
      if (msg.id && cdp.waiters.has(msg.id)) {
        const { resolve, reject } = cdp.waiters.get(msg.id);
        cdp.waiters.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message));
        else resolve(msg.result);
      }
    };
    return cdp;
  }
  constructor(ws) { this.ws = ws; this.waiters = new Map(); }
  send(method, params) {
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      this.waiters.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params: params || {} }));
    });
  }
  async ev(expression) {
    /* The same wrapping the gate's client uses: the body runs inside an arrow function, so a
       `return` inside the body is legal and the value rides returnByValue. */
    const r = await this.send('Runtime.evaluate', { expression: `(() => { ${expression} })()`, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw new Error(`page threw: ${JSON.stringify(r.exceptionDetails.exception?.description || r.exceptionDetails.text)}`);
    return r.result.value;
  }
}

/* The theme canvases, exactly as the palette declares them: pure black is rgb(0, 0, 0) -
   and pure white is rgb(255, 255, 255). */
const SCHEMES = {
  dark: { canvas: 'rgb(0, 0, 0)' },
  light: { canvas: 'rgb(255, 255, 255)' },
};

/* The screens in rail order. The Monitor carries one view - the route alone, no pill click. */
const SCREENS = [
  { id: 'chat', hash: '#/chat/audit_chat', screen: null },
  { id: 'models', hash: '#/models', screen: 'models' },
  { id: 'monitor', hash: '#/monitor', screen: 'monitor' },
  { id: 'skills', hash: '#/skills', screen: 'skills' },
  { id: 'tasks', hash: '#/tasks', screen: 'tasks' },
  { id: 'history', hash: '#/history', screen: 'history' },
  { id: 'notes', hash: '#/notes', screen: 'notes' },
  { id: 'settings', hash: '#/settings', screen: 'settings' },
];

/* The geometry + contrast audit, run inside the page on every surface. The client wraps the body in
   an arrow function, so this is a plain body ending in a return - not a self-executing expression. */
const AUDIT_JS = `
  const de = document.documentElement;
  const body = document.body;
  const widthOverflow = Math.max(de.scrollWidth - de.clientWidth, body.scrollWidth - body.clientWidth);
  /* The effective canvas: the first opaque background walking up from the body. */
  let canvas = 'rgba(0, 0, 0, 0)';
  let node = body;
  while (node) {
    const cs = getComputedStyle(node);
    const bg = cs.backgroundColor;
    if (bg && bg !== 'rgba(0, 0, 0, 0)' && bg !== 'transparent') { canvas = bg; break; }
    node = node.parentElement;
  }
  const ink = getComputedStyle(body).color;
  /* WCAG relative luminance from an rgb()/rgba() string. */
  const lum = (str) => {
    const m = /rgba?\\(([^)]+)\\)/.exec(str);
    if (!m) return 1;
    const parts = m[1].split(',').map((p) => parseFloat(p));
    const [r, g, b] = parts;
    const ch = (v) => { const s = v / 255; return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4); };
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b);
  };
  const l1 = lum(ink);
  const l2 = lum(canvas);
  const ratio = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  /* The visible-control census: only nodes with client rects are on screen. */
  let zeroBox = 0;
  let clipped = 0;
  const clippedNames = [];
  const controls = [...document.querySelectorAll('button, [role="button"], input, select, textarea, a[href], .nav__item')];
  for (const el of controls) {
    if (!el.getClientRects().length) continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    const rect = el.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) { zeroBox += 1; continue; }
    /* An ellipsis truncation is an intentional choice; anything else hiding its own
       content horizontally is a clipped control. */
    if (cs.textOverflow === 'ellipsis' && cs.overflow === 'hidden') continue;
    if (el.scrollWidth > el.clientWidth + 2) {
      clipped += 1;
      clippedNames.push(String(el.className || el.tagName).slice(0, 42));
    }
  }
  /* Stage 7 law: every icon inside a visible button carries a real box, and the clipped-container
     census counts any element that hides its own overflow without scrolling. */
  let iconZero = 0;
  const iconHrefs = [];
  const iconButtons = [...document.querySelectorAll('button')];
  for (const btn of iconButtons) {
    if (!btn.getClientRects().length) continue;
    const bcs = getComputedStyle(btn);
    if (bcs.display === 'none' || bcs.visibility === 'hidden') continue;
    for (const svg of btn.querySelectorAll('svg')) {
      if (!svg.getClientRects().length) continue;
      const scs = getComputedStyle(svg);
      if (scs.display === 'none' || scs.visibility === 'hidden') continue;
      const r = svg.getBoundingClientRect();
      if (!(r.width > 0 && r.height > 0)) iconZero += 1;
      for (const use of svg.querySelectorAll('use')) {
        const href = use.getAttribute('href') || use.getAttribute('xlink:href') || '';
        if (href) iconHrefs.push(href);
      }
    }
  }
  let hiddenOverflow = 0;
  const hiddenNames = [];
  for (const el of document.querySelectorAll('div, section, aside, main, ul, ol')) {
    if (!el.getClientRects().length) continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    if (cs.overflow !== 'hidden') continue;
    /* The same exception the control census carries: a one-line ellipsis truncation is the design's
       own choice (the KPI captions are written as "one line and ellipses"), not content a person
       cannot reach - the full figure rides the value line above it. */
    if (cs.textOverflow === 'ellipsis' && cs.whiteSpace === 'nowrap') continue;
    if (el.scrollWidth > el.clientWidth + 2 || el.scrollHeight > el.clientHeight + 4) {
      hiddenOverflow += 1;
      hiddenNames.push(String(el.className || el.tagName).slice(0, 42));
    }
  }
  /* UI Overhaul 1 - the RGB neutrality law. Every visible element's computed background, border and
     text colour is sampled (plus the solid thumb of every range input, the one painted surface a
     pseudo-element can answer): red, green and blue must agree within two channels or the colour is
     not achromatic and the window carries a cast. Gradients answer as transparent and are skipped -
     a gradient layer is parsed by the paint engine, not by getComputedStyle. */
  const NEUTRAL_TOL = 2;
  let neutralSamples = 0;
  let neutralBad = 0;
  const neutralNames = [];
  const neutralOf = (str) => {
    const m = /rgba?\\(([^)]+)\\)/.exec(String(str));
    if (!m) return;
    const parts = m[1].split(',').map((p) => parseFloat(p));
    const [r, g, b] = parts;
    if (![r, g, b].every((v) => Number.isFinite(v))) return;
    neutralSamples += 1;
    if (Math.abs(r - b) > NEUTRAL_TOL || Math.abs(g - b) > NEUTRAL_TOL) {
      neutralBad += 1;
      if (neutralNames.length < 5) neutralNames.push(String(str));
    }
  };
  for (const el of document.querySelectorAll('*')) {
    if (!el.getClientRects().length) continue;
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden') continue;
    /* The Workstation Theme Studio exception: the swatch band previews every palette at once - its
       dots carry each preset's own canvas and accent, including the tinted ones - so the band is a
       picture of the OTHER themes, not a surface of the one being painted. The achromatic law samples
       the window's own surfaces, never the preview strip. */
    if (el.closest && el.closest('.theme-swatch-row')) continue;
    if (cs.backgroundColor && cs.backgroundColor !== 'rgba(0, 0, 0, 0)' && cs.backgroundColor !== 'transparent') neutralOf(cs.backgroundColor);
    if (parseFloat(cs.borderTopWidth) > 0) neutralOf(cs.borderTopColor);
    if (cs.color) neutralOf(cs.color);
    if (el.type === 'range') {
      try {
        const tcs = getComputedStyle(el, '::-webkit-slider-thumb');
        if (tcs && tcs.backgroundColor && tcs.backgroundColor !== 'rgba(0, 0, 0, 0)') neutralOf(tcs.backgroundColor);
      } catch { /* the engine does not expose the pseudo-element */ }
    }
  }
  return { widthOverflow, canvas, ink, ratio: Math.round(ratio * 100) / 100, zeroBox, clipped, clippedNames: clippedNames.slice(0, 5), iconZero, iconHrefs: iconHrefs.slice(0, 400), hiddenOverflow, hiddenNames: hiddenNames.slice(0, 5), neutralSamples, neutralBad, neutralNames };
`;

/* Block 5: the intra-row overlap law. Every visible control and leaf label inside the header band and
   the composer card, pairwise: two boxes crossing by more than two pixels on BOTH axes are a control
   painted over another control - the measured 21x30 / 29x14 / 40x14 px collisions at tight widths
   with the drawer open are exactly this. A nested pair (a label inside its own button, a glyph
   inside its own tile) is one control, not a collision: the inner rect sits fully inside the outer
   one, so containment skips it. Icon internals (svg and their children) are not controls and never
   enter the census; wrapper containers are skipped for the same reason - their rect is the union of
   the controls inside them. */
const OVERLAP_JS = `
  const isControl = (el) => {
    const tag = el.tagName;
    if (tag === 'BUTTON' || tag === 'A' || tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return true;
    if (el.getAttribute && el.getAttribute('role') === 'button') return true;
    return false;
  };
  const isLabel = (el) => el.children.length === 0 && (el.textContent || '').trim().length > 0;
  const rows = [
    document.querySelector('.main__head'),
    document.querySelector('.st-composer'),
  ].filter(Boolean);
  const nodes = [];
  const walk = (n, parentIdx) => {
    for (const kid of n.children) {
      const cs = getComputedStyle(kid);
      if (cs.display === 'none' || cs.visibility === 'hidden') continue;
      const r = kid.getBoundingClientRect();
      const visible = r.width > 0 && r.height > 0;
      const idx = nodes.length;
      nodes.push({ parent: parentIdx, in: false, name: (kid.tagName + '.' + String(kid.className || '')).slice(0, 30), x: r.x, y: r.y, w: r.width, h: r.height });
      if (visible && (isControl(kid) || isLabel(kid))) nodes[idx].in = true;
      walk(kid, idx);
    }
  };
  for (const row of rows) walk(row, -1);
  const boxes = [];
  nodes.forEach((n, i) => { if (n.in) boxes.push(i); });
  const contains = (a, b) => a.x <= b.x + 2 && b.x + b.w <= a.x + a.w + 2 && a.y <= b.y + 2 && b.y + b.h <= a.y + a.h + 2;
  const overlaps = [];
  for (let i = 0; i < boxes.length; i += 1) {
    for (let j = i + 1; j < boxes.length; j += 1) {
      const a = nodes[boxes[i]];
      const b = nodes[boxes[j]];
      if (contains(a, b) || contains(b, a)) continue;
      const ox = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
      const oy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
      if (ox > 2 && oy > 2) overlaps.push({ a: a.name, b: b.name, ox: Math.round(ox), oy: Math.round(oy) });
    }
  }
  const head = document.querySelector('.main__head');
  const hr = head ? head.getBoundingClientRect() : null;
  return { census: boxes.length, headH: hr ? Math.round(hr.height) : 0, overlaps: overlaps.slice(0, 6) };
`;

/* The sprite census, run once per scheme: every sprite href any visible use element carries must
   resolve to a symbol id the served sprite file really declares - a dangling href paints a blank
   square, which is the failure this law retires. */
const SPRITE_CHECK_JS = `
  return (async () => {
    const hrefs = new Set();
    document.querySelectorAll('use').forEach((u) => {
      const h = u.getAttribute('href') || u.getAttribute('xlink:href') || '';
      if (h && h.includes('#')) hrefs.add(h);
    });
    const files = new Set([...hrefs].map((h) => h.split('#')[0]));
    const known = new Set();
    for (const f of files) {
      const r = await fetch('/' + f.replace(/^\\//, ''));
      if (!r.ok) return { ok: false, why: f + ' answered ' + r.status };
      const t = await r.text();
      const re = /symbol\\s+id="([^"]+)"/g;
      let m;
      while ((m = re.exec(t)) !== null) known.add(m[1]);
    }
    const missing = [...hrefs].filter((h) => !known.has(h.split('#')[1]));
    return { ok: missing.length === 0, missing: missing.slice(0, 5), count: hrefs.size };
  })();
`;

/* The Models two-column law: at least two visible children of the grid sit side by side, each
   wider than 300px. A collapsed single column or a dead void fails this. */
const MODELS_COLUMNS_JS = `
  const kids = [...document.querySelectorAll('.native-model-layout > *')]
    .map((el) => el.getBoundingClientRect())
    .filter((r) => r.width > 1 && r.height > 1);
  let sideBySide = 0;
  let widestPair = 0;
  for (let i = 0; i < kids.length; i += 1) {
    for (let j = i + 1; j < kids.length; j += 1) {
      const a = kids[i]; const b = kids[j];
      if (Math.abs(a.top - b.top) < 40 && a.width > 300 && b.width > 300) {
        sideBySide += 1;
        widestPair = Math.max(widestPair, Math.min(a.width, b.width));
      }
    }
  }
  return { sideBySide, widestPair };
`;

/* Night Stage B: the local cards stay on screen while the external provider answers. The Expert
   settings accordion and the Graphics memory bar must carry a real painted box at every audited
   width - the Stage 8 hide law is retired, and a regression here would lock the person out of the
   very card that explains the backend switch. */
const MODELS_VISIBILITY_JS = `
  const box = (n) => {
    if (!n) return false;
    const cs = getComputedStyle(n);
    const r = n.getBoundingClientRect();
    return cs.display !== 'none' && cs.visibility !== 'hidden' && r.height > 4 && r.width > 4;
  };
  return {
    expert: box(document.querySelector('.model-expert')),
    vram: box(document.querySelector('.model-hw__bar-row[data-hwbar="vram"]')),
  };
`;

async function main() {
  const freshExe = path.join(REPO, 'src-tauri', 'target', 'release', 'unstrata_v2.exe');
  const exeSrc = fs.existsSync(freshExe) ? freshExe : path.join(REPO, 'Release', 'unstrata.exe');
  if (!fs.existsSync(exeSrc)) throw new Error(`release exe missing: ${exeSrc}`);
  fs.mkdirSync(path.join(WORK, 'data', 'sessions'), { recursive: true });
  const exe = path.join(WORK, 'unstrata.exe');
  fs.copyFileSync(exeSrc, exe);
  fs.cpSync(path.join(REPO, 'Release', 'ui'), path.join(WORK, 'ui'), { recursive: true });
  const toolsSrc = path.join(REPO, 'Release', 'tools');
  if (fs.existsSync(toolsSrc)) {
    fs.mkdirSync(path.join(WORK, 'tools'), { recursive: true });
    for (const id of ['word_counter', 'host_clock']) {
      const from = path.join(toolsSrc, id);
      if (fs.existsSync(from)) fs.cpSync(from, path.join(WORK, 'tools', id), { recursive: true });
    }
  }
  /* The isolated instance: the engine never raises, the scheme boots dark, one small session gives
     the Chat screen and the Context Inspector something real to measure. */
  fs.writeFileSync(path.join(WORK, 'data', 'app_settings.json'), JSON.stringify({ autoStart: false, autoLoad: false }));
  fs.writeFileSync(path.join(WORK, 'data', 'ui_prefs.json'), JSON.stringify({ scheme: 'dark' }));
  const at = (mins) => new Date(1764000000000 + mins * 60000).toISOString();
  const lines = [
    JSON.stringify({ createdAt: at(0), id: 'audit_chat', title: 'Audit chat', type: 'session', updatedAt: at(2) }),
    JSON.stringify({ content: 'a first prompt about geometry', role: 'user', type: 'message', at: at(0) }),
    JSON.stringify({ content: 'an answer long enough to wrap on a narrow window and still keep its box', role: 'assistant', type: 'message', at: at(1) }),
  ];
  fs.writeFileSync(path.join(WORK, 'data', 'sessions', 'audit_chat.jsonl'), `${lines.join('\n')}\n`);

  const apiPort = await freePort();
  const cdpPort = await freePort();
  console.log(`isolated instance: api ${apiPort}, cdp ${cdpPort}, work ${WORK}`);
  const child = spawn(exe, [], {
    cwd: WORK,
    stdio: 'ignore',
    detached: false,
    env: {
      ...process.env,
      UNSTRATA_V2_UI_PORT: String(apiPort),
      UNSTRATA_V2_INSTANCE_TAG: TAG,
      UNSTRATA_V2_DATA_DIR: path.join(WORK, 'data'),
      UNSTRATA_V2_UI: path.join(WORK, 'ui'),
      WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${cdpPort}`,
    },
  });
  fs.writeFileSync(path.join(WORK, 'pid.txt'), String(child.pid));

  let cdp = null;
  try {
    const health = await waitFor('api health', async () => {
      const r = await fetch(`http://127.0.0.1:${apiPort}/api/health`);
      return r.ok ? r.json() : null;
    }, 240000, 500);
    check('isolated instance answers /api/health', !!health, `engine=${health?.engine ?? '?'}`);

    const target = await waitFor('cdp page target', async () => {
      const list = await httpJson(`http://127.0.0.1:${cdpPort}/json/list`);
      return Array.isArray(list) ? list.find((t) => t.type === 'page' && t.webSocketDebuggerUrl) : null;
    }, 60000, 500);
    cdp = await CDP.connect(target.webSocketDebuggerUrl);
    await cdp.send('Runtime.enable');
    await cdp.send('Page.enable');
    await cdp.send('Page.bringToFront');
    try {
      await cdp.send('Browser.grantPermissions', {
        permissions: ['clipboardReadWrite', 'clipboardSanitizedWrite'],
        origin: `http://127.0.0.1:${apiPort}`,
      });
    } catch { /* the page answers without the grant */ }
    /* The download law: every WebView2 download lands in this run's isolated %TEMP% folder (deleted
       with the rest of WORK), never the person's real Downloads folder. */
    await setDownloadBehavior(cdp, path.join(WORK, 'downloads'));
    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${apiPort}/#/chat/audit_chat` });
    try {
      await waitFor('transcript painted', () => cdp.ev(`
        return document.querySelectorAll('.st-msg--user').length >= 1 && document.querySelectorAll('.st-msg--assistant').length >= 1;
      `), 30000, 300);
    } catch (err) {
      /* Diagnostics for a boot that never paints: the URL the page settled on, the shell state, and
         whether the Stage 5/6 modules loaded at all. */
      let state = {};
      try {
        const probe = await cdp.ev(`return { probe: 1 + 1, ready: document.readyState, href: location.href };`);
        console.error(`PROBE ${JSON.stringify(probe)}`);
      } catch (probeErr) {
        console.error(`PROBE-FAIL ${String(probeErr && probeErr.message ? probeErr.message : probeErr)}`);
      }
      try {
        state = await cdp.ev(`
          return {
            href: location.href,
            ready: document.readyState,
            htmlLen: document.documentElement.outerHTML.length,
            text: (document.body.innerText || '').slice(0, 240),
            palette: !!window.unstrataCommandPalette,
            transfer: !!window.unstrataChatTransfer,
            search: !!window.unstrataGlobalSearch,
            chats: document.querySelectorAll('.nav__chat').length,
            msgs: document.querySelectorAll('.st-msg').length,
          };
        `);
      } catch (stateErr) {
        console.error(`STATE-FAIL ${String(stateErr && stateErr.message ? stateErr.message : stateErr)}`);
      }
      console.error(`DIAG ${JSON.stringify(state)}`);
      throw err;
    }
    await sleep(1200);

    for (const scheme of ['dark', 'light']) {
      const want = SCHEMES[scheme];
      /* The canonical preset is named explicitly: OLED Black for the dark canvas, Pure White for the
         light one. The strict R==G==B law below is the two achromatic presets' alone. */
      await cdp.ev(`if (typeof window.unstrataThemeSet === 'function') window.unstrataThemeSet('${scheme === 'light' ? 'pure-white' : 'oled-black'}'); else if (typeof window.unstrataSchemeSet === 'function') window.unstrataSchemeSet('${scheme}'); return true;`);
      await waitFor(`scheme ${scheme}`, () => cdp.ev(`return document.documentElement.dataset.theme === '${scheme}';`), 15000, 200);
      await sleep(500);

      /* Law 4, first: the canvas itself, before any screen is visited. */
      const canvasNow = await cdp.ev(`
        const cs = getComputedStyle(document.body);
        let node = document.body;
        let found = 'rgba(0, 0, 0, 0)';
        while (node) {
          const s = getComputedStyle(node);
          if (s.backgroundColor && s.backgroundColor !== 'rgba(0, 0, 0, 0)' && s.backgroundColor !== 'transparent') { found = s.backgroundColor; break; }
          node = node.parentElement;
        }
        return found;
      `);
      check(`the ${scheme} canvas is the declared colour`, canvasNow === want.canvas, `${canvasNow} want ${want.canvas}`);

      for (const screen of SCREENS) {
        await cdp.ev(`window.location.hash = '${screen.hash}'; return true;`);
        await sleep(900);
        if (screen.pill) {
          await cdp.ev(`
            const pill = document.querySelector('.monitor-viewtoggle__pill[data-view="${screen.pill}"]');
            if (pill && pill.getAttribute('aria-pressed') !== 'true') pill.click();
            return true;
          `);
          await sleep(500);
        }
        const audit = await cdp.ev(AUDIT_JS);
        check(`${scheme}/${screen.id}: zero horizontal overflow`, audit.widthOverflow <= 0, `overflow=${audit.widthOverflow}px`);
        check(`${scheme}/${screen.id}: no clipped control`, audit.clipped === 0, `${audit.clipped} clipped ${JSON.stringify(audit.clippedNames)}`);
        check(`${scheme}/${screen.id}: every visible control has a box`, audit.zeroBox === 0, `${audit.zeroBox} zero-box`);
        check(`${scheme}/${screen.id}: every button icon has a real box`, audit.iconZero === 0, `${audit.iconZero} zero-box icons`);
        check(`${scheme}/${screen.id}: no clipped scroll container`, audit.hiddenOverflow === 0, `${audit.hiddenOverflow} hidden ${JSON.stringify(audit.hiddenNames)}`);
        check(`${scheme}/${screen.id}: contrast meets AA`, audit.ratio >= 4.5, `ratio=${audit.ratio} ink=${audit.ink} canvas=${audit.canvas}`);
        check(`${scheme}/${screen.id}: every sampled surface is achromatic`, audit.neutralBad === 0,
          `${audit.neutralBad}/${audit.neutralSamples} non-neutral ${JSON.stringify(audit.neutralNames)}`);
        if (screen.id === 'models') {
          const cols = await cdp.ev(MODELS_COLUMNS_JS);
          check(`${scheme}/models: two side-by-side columns above 300px`, cols.sideBySide >= 1 && cols.widestPair > 300, `pairs=${cols.sideBySide} narrowest=${Math.round(cols.widestPair)}px`);
          const vis = await cdp.ev(MODELS_VISIBILITY_JS);
          check(`${scheme}/models: Expert settings and the Graphics memory bar stay visible`, vis.expert === true && vis.vram === true, JSON.stringify(vis));
        }
      }

      /* The sprite law for this scheme: every sprite href on the page resolves to a real symbol. */
      const sprite = await cdp.ev(SPRITE_CHECK_JS);
      check(`${scheme}: every sprite href resolves to a declared symbol`, sprite.ok === true, `${sprite.why || `${sprite.missing?.length ?? 0} missing of ${sprite.count}`}`);

      /* The chat-header law: with RUN SETTINGS open the header stays strictly single-line. */
      await cdp.ev(`window.location.hash = '#/chat/audit_chat'; return true;`);
      await sleep(700);
      await cdp.ev(`
        const btn = document.querySelector('button[aria-label="Run settings"], button[title="Run settings"]');
        if (btn) btn.click();
        return true;
      `);
      await waitFor(`run settings open`, () => cdp.ev(`return document.documentElement.dataset.unstrataInspector === 'open';`), 8000, 200).catch(() => {});
      const headLine = await cdp.ev(`
        const head = document.querySelector('.main__head');
        if (!head) return { found: false };
        const r = head.getBoundingClientRect();
        return { found: true, height: Math.round(r.height), scroll: head.scrollHeight, client: head.clientHeight };
      `);
      check(`${scheme}/chat+run-settings: header stays single-line`, headLine.found === true && headLine.height <= 64 && headLine.scroll <= headLine.client + 2, JSON.stringify(headLine));
      await cdp.ev(`
        const btn = document.querySelector('button[aria-label="Run settings"], button[title="Run settings"]');
        const open = document.documentElement.dataset.unstrataInspector === 'open';
        if (btn && open) btn.click();
        return true;
      `);
      await sleep(400);

      /* The three overlays: opened through the window APIs the palette and the header use. */
      const overlays = [
        { id: 'command-palette', open: `if (window.unstrataCommandPalette) window.unstrataCommandPalette.open('');`, close: `if (window.unstrataCommandPalette) window.unstrataCommandPalette.close();` },
        { id: 'context-inspector', open: `if (window.unstrataChatTransfer) void window.unstrataChatTransfer.openContextInspector();`, close: `if (window.unstrataChatTransfer) window.unstrataChatTransfer.closeInspector();` },
        { id: 'shortcuts-modal', open: `if (window.unstrataCommandPalette) window.unstrataCommandPalette.openCheatsheet();`, close: `if (window.unstrataCommandPalette) window.unstrataCommandPalette.closeCheatsheet();` },
      ];
      for (const overlay of overlays) {
        await cdp.ev(overlay.open);
        await sleep(overlay.id === 'context-inspector' ? 1500 : 700);
        const audit = await cdp.ev(AUDIT_JS);
        check(`${scheme}/${overlay.id}: zero horizontal overflow`, audit.widthOverflow <= 0, `overflow=${audit.widthOverflow}px`);
        check(`${scheme}/${overlay.id}: no clipped control`, audit.clipped === 0, `${audit.clipped} clipped ${JSON.stringify(audit.clippedNames)}`);
        check(`${scheme}/${overlay.id}: every visible control has a box`, audit.zeroBox === 0, `${audit.zeroBox} zero-box`);
        check(`${scheme}/${overlay.id}: contrast meets AA`, audit.ratio >= 4.5, `ratio=${audit.ratio} ink=${audit.ink} canvas=${audit.canvas}`);
        await cdp.ev(overlay.close);
        await sleep(300);
      }
    }

    /* ---- The two-scheme cycle (Night Stage C) ----
       The studio retired its five extra palettes; the release keeps OLED Black and Pure White. The
       cycle below walks those two, keeps the flat-DOM law across the move, and pins the family
       toggle's contract on the two sides that remain. */
    const CYCLE_THEMES = ['oled-black', 'pure-white'];
    const setCycleTheme = async (id) => {
      await cdp.ev(`if (typeof window.unstrataThemeSet === 'function') window.unstrataThemeSet('${id}'); return true;`);
      await waitFor(`theme ${id}`, () => cdp.ev(`return document.documentElement.dataset.palette === '${id}';`), 15000, 200);
      await sleep(400);
    };
    /* The flat DOM law: on the settings screen - the one screen the theme band lives on - walk the
       two-theme cycle and count the nodes at every step. A theme move repaints the cascade and
       re-syncs the pressed state; it re-mounts nothing, so every count lands on the same number and
       the listener surface stays flat. A growing count would mean a pane re-mounting per move. */
    await cdp.ev(`window.location.hash = '#/settings'; return true;`);
    await sleep(900);
    const domCounts = [];
    for (const id of CYCLE_THEMES) {
      await setCycleTheme(id);
      domCounts.push(await cdp.ev('return document.querySelectorAll("*").length;'));
    }
    const domSpread = Math.max(...domCounts) - Math.min(...domCounts);
    check('the two-theme cycle leaves the DOM flat (listener surface unchanged)', domSpread <= 4, `counts ${JSON.stringify(domCounts)} spread ${domSpread}`);

    /* The family toggle's contract on the two remaining sides: one press flips the family, the next
       press restores the exact dark palette. */
    await setCycleTheme('oled-black');
    await cdp.ev(`if (typeof window.unstrataThemeToggle === 'function') window.unstrataThemeToggle(); return true;`);
    await sleep(500);
    const toggledLight = await cdp.ev(`return document.documentElement.dataset.theme;`);
    check('the toggle from the dark side lands on the light family', toggledLight === 'light', `got ${toggledLight}`);
    await cdp.ev(`if (typeof window.unstrataThemeToggle === 'function') window.unstrataThemeToggle(); return true;`);
    await sleep(500);
    const toggledBack = await cdp.ev(`return { family: document.documentElement.dataset.theme, palette: document.documentElement.dataset.palette };`);
    check('the toggle back restores the exact dark palette', toggledBack.family === 'dark' && toggledBack.palette === 'oled-black', JSON.stringify(toggledBack));

    /* ---- Stage 9.7c-C2: the multi-viewport responsive pass ----
       The five real desktop viewports the person reported breakage across: 1920x1080 at 100%
       scaling, the 1440x880 launch window, 1280x720 at 150% DPI, 1024x768 compact at 125%, and
       760x640 - the Windows half-screen snap at 125%. `Emulation.setDeviceMetricsOverride` re-lays
       the page as if the window were that size: media queries fire, the fluid grid re-resolves and
       AUDIT_JS measures the same four laws at every width. Dark only - the geometry is
       scheme-independent and the two-scheme pass above already covers colour at the launch size.
       Three screens carry the pass (chat, models, settings): the widest columns in the release, so
       a fluid break shows on one of them before it hides on a list-only screen. */
    await cdp.ev(`if (typeof window.unstrataSchemeSet === 'function') window.unstrataSchemeSet('dark'); return true;`);
    await sleep(400);
    const VIEWPORTS = [
      { w: 1920, h: 1080 },
      { w: 1440, h: 880 },
      { w: 960, h: 700 },
      { w: 1280, h: 720 },
      { w: 1024, h: 768 },
      { w: 900, h: 560 },
      { w: 760, h: 640 },
      { w: 640, h: 480 },
    ];
    const VP_SCREENS = [
      { id: 'chat', hash: '#/chat/audit_chat' },
      { id: 'models', hash: '#/models' },
      { id: 'settings', hash: '#/settings' },
    ];
    for (const vp of VIEWPORTS) {
      try {
        await cdp.send('Emulation.setDeviceMetricsOverride', { width: vp.w, height: vp.h, deviceScaleFactor: 1, mobile: false });
      } catch (err) {
        check(`viewport ${vp.w}x${vp.h}: the metrics override lands`, false, String(err && err.message ? err.message : err));
        continue;
      }
      await sleep(700);
      const landed = await cdp.ev('return { w: window.innerWidth, h: window.innerHeight };');
      check(`viewport ${vp.w}x${vp.h}: the metrics override lands`, landed.w === vp.w && landed.h === vp.h, `inner=${landed.w}x${landed.h}`);
      for (const screen of VP_SCREENS) {
        await cdp.ev(`window.location.hash = '${screen.hash}'; return true;`);
        await sleep(800);
        const audit = await cdp.ev(AUDIT_JS);
        check(`responsive ${vp.w}x${vp.h}/${screen.id}: zero horizontal overflow`, audit.widthOverflow <= 0, `overflow=${audit.widthOverflow}px`);
        check(`responsive ${vp.w}x${vp.h}/${screen.id}: no clipped control`, audit.clipped === 0, `${audit.clipped} clipped ${JSON.stringify(audit.clippedNames)}`);
        check(`responsive ${vp.w}x${vp.h}/${screen.id}: every visible control has a box`, audit.zeroBox === 0, `${audit.zeroBox} zero-box`);
        /* Block 5: the intra-row overlap law rides every responsive screen too, drawer closed -
           a head or composer collision must never regress at any audited width. */
        const overlap = await cdp.ev(OVERLAP_JS);
        check(`responsive ${vp.w}x${vp.h}/${screen.id}: zero intra-row control overlaps`, overlap.overlaps.length === 0, `${overlap.overlaps.length} overlaps ${JSON.stringify(overlap.overlaps)}`);
        if (screen.id === 'models') {
          const vis = await cdp.ev(MODELS_VISIBILITY_JS);
          check(`responsive ${vp.w}x${vp.h}/models: Expert settings and the Graphics memory bar stay visible`, vis.expert === true && vis.vram === true, JSON.stringify(vis));
        }
      }
      /* The head law at this width too. The single-line band is the law from 761px up; at 760px and
         below the sheet designs the head as the two-row grid on purpose (titles and doors above,
         the toolbar across the band), so the narrow widths are held to the grid's own budget -
         two tidy rows, no wrap inside either. */
      await cdp.ev(`window.location.hash = '#/chat/audit_chat'; return true;`);
      await sleep(600);
      const headNow = await cdp.ev(`
        const head = document.querySelector('.main__head');
        if (!head) return { found: false };
        const r = head.getBoundingClientRect();
        return { found: true, height: Math.round(r.height), rows: getComputedStyle(head).display };
      `);
      const headCap = vp.w <= 760 ? 96 : 64;
      check(`responsive ${vp.w}x${vp.h}: header stays within its row budget`, headNow.found === true && headNow.height <= headCap, `${JSON.stringify(headNow)} cap=${headCap}`);
    }
    try { await cdp.send('Emulation.clearDeviceMetricsOverride'); } catch { /* nothing to clear */ }
    await sleep(400);

    /* ---- Block 5: the drawer-open collision law ----
       The state the reported symptom names: a narrow window with RUN SETTINGS open, in both schemes.
       UI Overhaul 2: RUN SETTINGS is chat-exclusive now - its one door lives in the composer's
       second row, and the drawer anchors to the chat column - so the law measures the chat screen. The door is pressed with a real trusted mouse event - a synthetic
       click on the first matching node did not move the drawer in the diagnostic boot - the row is
       measured with the overlap law and the row budget, and the door is pressed closed again before
       the next size so every state is measured from the same clean starting point. */
    const pressDoor = async () => {
      const box = await cdp.ev(`
        const btn = document.querySelector('button[aria-label="Run settings"], button[title="Run settings"]');
        if (!btn) return null;
        const r = btn.getBoundingClientRect();
        if (!(r.width > 0 && r.height > 0)) return null;
        return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
      `);
      if (!box) return false;
      await cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: box.x, y: box.y });
      await cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: box.x, y: box.y, button: 'left', clickCount: 1 });
      await cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: box.x, y: box.y, button: 'left', clickCount: 1 });
      return true;
    };
    for (const scheme of ['dark', 'light']) {
      await cdp.ev(`if (typeof window.unstrataSchemeSet === 'function') window.unstrataSchemeSet('${scheme}'); return true;`);
      await waitFor(`scheme ${scheme}`, () => cdp.ev(`return document.documentElement.dataset.theme === '${scheme}';`), 15000, 200);
      for (const vp of [{ w: 1280, h: 720 }, { w: 1024, h: 768 }, { w: 900, h: 600 }]) {
        await cdp.send('Emulation.setDeviceMetricsOverride', { width: vp.w, height: vp.h, deviceScaleFactor: 1, mobile: false });
        await sleep(700);
        for (const screen of [{ id: 'chat', hash: '#/chat/audit_chat' }]) {
          await cdp.ev(`window.location.hash = '${screen.hash}'; return true;`);
          await sleep(800);
          const pressed = await pressDoor();
          const opened = await waitFor('drawer open', () => cdp.ev(`return document.documentElement.dataset.unstrataInspector === 'open';`), 6000, 200).catch(() => false);
          check(`drawer-open ${scheme}/${vp.w}x${vp.h}/${screen.id}: the door opens the drawer`, pressed === true && opened === true, `pressed ${pressed}, opened ${opened}`);
          const audit = await cdp.ev(AUDIT_JS);
          check(`drawer-open ${scheme}/${vp.w}x${vp.h}/${screen.id}: zero horizontal overflow`, audit.widthOverflow <= 0, `overflow=${audit.widthOverflow}px`);
          const overlap = await cdp.ev(OVERLAP_JS);
          check(`drawer-open ${scheme}/${vp.w}x${vp.h}/${screen.id}: zero intra-row control overlaps`, overlap.overlaps.length === 0, `${overlap.overlaps.length} overlaps ${JSON.stringify(overlap.overlaps)}`);
          const headCap = vp.w <= 760 ? 96 : 64;
          check(`drawer-open ${scheme}/${vp.w}x${vp.h}/${screen.id}: header stays within its row budget`, overlap.headH <= headCap, `headH ${overlap.headH} cap=${headCap}`);
          /* Block 5: at the overlay widths the run panel is a fixed sheet - it must sit fully inside
             the viewport, right edge on screen, never a column that runs past the window. */
          if (vp.w <= 900) {
            const fit = await cdp.ev(`
              const panel = document.querySelector('.unstrata-runpanel[data-open="true"]');
              if (!panel) return { found: false };
              const r = panel.getBoundingClientRect();
              return { found: true, right: Math.round(r.right), left: Math.round(r.left), vw: window.innerWidth };
            `);
            check(`drawer-open ${scheme}/${vp.w}x${vp.h}/${screen.id}: the sheet sits fully inside the viewport`, fit.found === true && fit.right <= fit.vw + 2 && fit.left >= 0, JSON.stringify(fit));
          }
          /* Closing goes through Escape, not the door: with the drawer open the door hides itself
             (the settings tile is redundant while its column is on screen), so a press aimed at it
             finds no visible target. Escape is the drawer's own registered close owner. */
          await cdp.send('Input.dispatchKeyEvent', { type: 'rawKeyDown', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
          await cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 });
          await waitFor('drawer closed', () => cdp.ev(`return document.documentElement.dataset.unstrataInspector !== 'open';`), 6000, 200).catch(() => {});
          await sleep(300);
        }
      }
    }
    try { await cdp.send('Emulation.clearDeviceMetricsOverride'); } catch { /* nothing to clear */ }
    await sleep(300);
  } finally {
    if (child && child.pid) {
      try { execFileSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' }); } catch { /* already gone */ }
    }
    try { fs.rmSync(WORK, { recursive: true, force: true }); } catch { /* best effort */ }
    console.log(`cleaned ${WORK}`);
  }

  const failed = results.filter((r) => !r.ok);
  console.log(`\\n${results.length - failed.length}/${results.length} checks passed`);
  if (failed.length) {
    for (const f of failed) console.log(`FAILED  ${f.name}  [${f.detail}]`);
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(`AUDIT ERROR: ${err && err.stack ? err.stack : err}`);
  process.exit(2);
});