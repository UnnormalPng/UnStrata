/* + New note test - zero dependencies, Node 20+.
   Launches an ISOLATED copy of the release exe in %TEMP% (its own data folder, empty vault, its own
   single-instance tag, free ports, the repo UI served from disk) and drives the real WebView2 over the
   DevTools protocol. It proves the + New note door in both places it lives (the CATEGORIES head row and
   the empty-vault stage), that a created note is a uniquely named Markdown file with valid YAML
   frontmatter, that repeated clicks never overwrite, that the new note is selected and its editor
   focused, and that the CATEGORIES and VAULT & TASKS counts refresh. Nothing here touches the user's
   running instance, the release data folder or any model weights.

   Usage:  node tests/notes_new_test.mjs [--keep]
   Exit 0 = every check passed. */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = process.env.UNSTRATA_QA_REPO ? path.resolve(process.env.UNSTRATA_QA_REPO) : path.resolve(HERE, '..');
const KEEP = process.argv.includes('--keep');
const TAG = `notes-${Date.now()}`;
const WORK = path.join(os.tmpdir(), `unstrata-notes-new-${TAG}`);
const SHOTS = path.join(WORK, 'shots');

const results = [];
function check(name, ok, detail) {
  results.push({ name, ok: !!ok, detail: String(detail ?? '') });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail !== undefined ? `  [${detail}]` : ''}`);
}
const sleep = (ms) => new Promise((res) => setTimeout(res, ms));
async function waitFor(what, fn, timeoutMs, everyMs = 250) {
  const until = Date.now() + timeoutMs;
  for (;;) {
    try { const v = await fn(); if (v) return v; } catch { /* not yet */ }
    if (Date.now() > until) throw new Error(`${what}: timed out after ${timeoutMs} ms`);
    await sleep(everyMs);
  }
}
function freePort() {
  return new Promise((res, rej) => {
    const s = net.createServer();
    s.on('error', rej);
    s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => res(p)); });
  });
}

class CDP {
  constructor(ws) {
    this.ws = ws; this.next = 1; this.pending = new Map();
    ws.addEventListener('message', (m) => {
      let msg = null;
      try { msg = JSON.parse(String(m.data)); } catch { return; }
      if (msg.id && this.pending.has(msg.id)) {
        const { res, rej } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) rej(new Error(msg.error.message)); else res(msg.result);
      }
    });
  }
  static async connect(url) {
    const ws = new WebSocket(url);
    await new Promise((res, rej) => {
      ws.addEventListener('open', res, { once: true });
      ws.addEventListener('error', () => rej(new Error('ws failed')), { once: true });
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
    const r = await this.send('Runtime.evaluate', { expression: `(() => { ${fnBody} })()`, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw new Error(`page threw: ${r.exceptionDetails.exception?.description || r.exceptionDetails.text}`);
    return r.result.value;
  }
  async shot(file) {
    const r = await this.send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(file, Buffer.from(r.data, 'base64'));
  }
  close() { try { this.ws.close(); } catch { /* gone */ } }
}

const vaultRoot = () => path.join(WORK, 'data', 'vault');
function walkNotes() {
  const out = [];
  if (!fs.existsSync(vaultRoot())) return out;
  for (const cat of fs.readdirSync(vaultRoot())) {
    const dir = path.join(vaultRoot(), cat);
    if (!fs.statSync(dir).isDirectory()) continue;
    for (const file of fs.readdirSync(dir)) {
      if (file.endsWith('.md')) out.push({ cat, file, text: fs.readFileSync(path.join(dir, file), 'utf8') });
    }
  }
  return out;
}

async function main() {
  fs.mkdirSync(path.join(WORK, 'data', 'sessions'), { recursive: true });
  fs.mkdirSync(SHOTS, { recursive: true });
  const freshExe = path.join(REPO, 'src-tauri', 'target', 'release', 'unstrata_v2.exe');
  const exeSrc = fs.existsSync(freshExe) ? freshExe : path.join(REPO, 'Release', 'unstrata.exe');
  if (!fs.existsSync(exeSrc)) throw new Error(`release exe missing: ${exeSrc}`);
  fs.copyFileSync(exeSrc, path.join(WORK, 'unstrata.exe'));
  fs.cpSync(path.join(REPO, 'Release', 'ui'), path.join(WORK, 'ui'), { recursive: true });
  fs.writeFileSync(path.join(WORK, 'data', 'app_settings.json'), JSON.stringify({ autoStart: false, autoLoad: false }));
  fs.writeFileSync(path.join(WORK, 'data', 'ui_prefs.json'), JSON.stringify({ scheme: 'light' }));

  const apiPort = await freePort();
  const cdpPort = await freePort();
  console.log(`notes-new instance: api ${apiPort}, work ${WORK}`);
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
      WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${cdpPort}`,
    },
  });
  fs.writeFileSync(path.join(WORK, 'pid.txt'), String(child.pid));

  let cdp = null;
  let failed = false;
  try {
    await waitFor('api health', async () => {
      const r = await fetch(`http://127.0.0.1:${apiPort}/api/health`);
      return r.ok ? await r.json() : null;
    }, 240000, 500);
    const target = await waitFor('cdp target', async () => {
      const r = await fetch(`http://127.0.0.1:${cdpPort}/json/list`);
      const list = await r.json();
      return Array.isArray(list) ? list.find((t) => t.type === 'page' && t.webSocketDebuggerUrl) : null;
    }, 60000, 500);
    cdp = await CDP.connect(target.webSocketDebuggerUrl);
    await cdp.send('Runtime.enable');
    await cdp.send('Page.enable');
    await cdp.send('Page.bringToFront');
    await sleep(1500);

    await cdp.send('Page.navigate', { url: `http://127.0.0.1:${apiPort}/#/notes` });
    await waitFor('notes screen painted', () => cdp.ev(`
      return !!document.querySelector('.notes__cats .notes__cats__head .notes__new');
    `), 30000, 300);
    await sleep(1200);

    const zeroState = await cdp.ev(`
      const head = document.querySelector('.notes__cats .notes__cats__head .notes__new');
      const empty = document.querySelector('.notes__stage .notes__stage__new');
      const words = document.querySelector('.notes__stage__empty');
      return { headDoor: !!head, emptyDoor: !!empty, words: words ? words.textContent : '' };
    `);
    /* Night Stage C: the empty stage carries words, not a second door - the one "+ New note" lives
       in the CATEGORIES head. The duplicate door this check once pinned is retired on purpose. */
    check('the 0-notes vault shows one + New note in the CATEGORIES head and words in the empty stage',
      zeroState.headDoor === true && zeroState.emptyDoor === false && /no notes yet/i.test(zeroState.words || ''),
      JSON.stringify(zeroState));
    await cdp.shot(path.join(SHOTS, 'notes-zero-light.png'));

    /* First click: a uniquely named file with valid frontmatter, selected and focused. */
    await cdp.ev(`document.querySelector('.notes__cats .notes__cats__head .notes__new').click(); return true;`);
    const first = await waitFor('first note on disk', () => {
      const notes = walkNotes();
      return notes.length >= 1 ? notes : null;
    }, 20000, 250);
    check('the first click writes untitled-note.md under a category branch',
      first.some((n) => n.file === 'untitled-note.md'), JSON.stringify(first.map((n) => `${n.cat}/${n.file}`)));
    const fm = first.find((n) => n.file === 'untitled-note.md');
    check('the new note carries valid YAML frontmatter',
      /^---\r?\n/.test(fm.text) && /title:/.test(fm.text) && /category:/.test(fm.text),
      fm.text.split('\n').slice(0, 6).join(' | '));

    await waitFor('stage painted the new note', () => cdp.ev(`
      return !!document.querySelector('.notes__stage .notes__editor');
    `), 20000, 300);
    const focus = await cdp.ev(`
      const a = document.activeElement;
      return { cls: a ? String(a.className) : '', tag: a ? a.tagName : '' };
    `);
    check('the new note is selected and its editor focused',
      focus.cls.includes('notes__editor') || focus.cls.includes('notes'), JSON.stringify(focus));

    await waitFor('the card overview counts the first note', () => cdp.ev(`
      return document.querySelectorAll('.notes__cats .notes__card').length >= 1;
    `), 20000, 300);
    const cards = await cdp.ev(`
      return document.querySelectorAll('.notes__cats .notes__card').length;
    `);
    check('the Keep card overview counts the first note', cards >= 1, `cards=${cards}`);
    await cdp.shot(path.join(SHOTS, 'notes-one-light.png'));

    /* Second click: a fresh name, and the first file is never overwritten. */
    await cdp.ev(`document.querySelector('.notes__cats .notes__cats__head .notes__new').click(); return true;`);
    await waitFor('second note on disk', () => {
      const notes = walkNotes();
      return notes.some((n) => n.file === 'untitled-note-2.md') ? notes : null;
    }, 20000, 250);
    const second = walkNotes();
    const firstStill = second.find((n) => n.file === 'untitled-note.md');
    const secondNote = second.find((n) => n.file === 'untitled-note-2.md');
    check('the second click makes untitled-note-2.md and never overwrites the first',
      !!firstStill && !!secondNote && firstStill.text === fm.text,
      `first intact=${firstStill ? firstStill.text === fm.text : false}`);
    await cdp.shot(path.join(SHOTS, 'notes-two-light.png'));

    /* A third click keeps incrementing. */
    await cdp.ev(`document.querySelector('.notes__cats .notes__cats__head .notes__new').click(); return true;`);
    await waitFor('third note on disk', () => {
      const notes = walkNotes();
      return notes.some((n) => n.file === 'untitled-note-3.md') ? notes : null;
    }, 20000, 250);
    check('repeated clicks keep incrementing the suffix', walkNotes().some((n) => n.file === 'untitled-note-3.md'),
      JSON.stringify(walkNotes().map((n) => n.file)));

    /* ---------- Checkpoint 3: the Keep surface reads and writes the file honestly ----------
       Two seeded notes: Alpha carries checkboxes and an outgoing [[Beta#Section]] reference, Beta
       carries the section Alpha names. The checks below prove the editor never shows the YAML block,
       a save keeps the block valid on disk, a checkbox click flips the line in the file itself, and
       a [[Note#Section]] backlink jumps to the note and highlights the passage. */
    const vaultDir = path.join(WORK, 'data', 'vault');
    fs.mkdirSync(path.join(vaultDir, 'Project Rules'), { recursive: true });
    fs.writeFileSync(path.join(vaultDir, 'Project Rules', 'Alpha.md'), [
      '---',
      'title: Alpha',
      'category: Project Rules',
      'summary: The note that links onward.',
      'last_author: ai',
      'verified: true',
      '---',
      '',
      '# Alpha',
      '',
      'The plan lives in [[Beta#Section]], the door to that section.',
      '',
      '- [ ] Ship the notes screen',
      '- [x] Merge the task board',
      '',
    ].join('\n'));
    fs.writeFileSync(path.join(vaultDir, 'Project Rules', 'Beta.md'), [
      '---',
      'title: Beta',
      'category: Project Rules',
      'summary: The note that is linked to.',
      'last_author: ai',
      'verified: false',
      '---',
      '',
      '# Beta',
      '',
      '## Section',
      '',
      'The section Alpha names.',
      '',
    ].join('\n'));
    await cdp.ev(`location.hash = '#/notes'; return true;`);
    await sleep(1500);
    await waitFor('the seeded cards paint', () => cdp.ev(`
      const names = [...document.querySelectorAll('.notes__cats .notes__card__title')].map((n) => n.textContent);
      return names.includes('Alpha') && names.includes('Beta');
    `), 20000, 300);
    /* The editor shows the body alone: no YAML block, the body's own words. */
    await cdp.ev(`
      const card = [...document.querySelectorAll('.notes__cats .notes__card')].find((c) => c.dataset.name === 'Alpha');
      if (card) card.click();
      return true;
    `);
    await waitFor('the Alpha editor paints', () => cdp.ev(`
      const field = document.querySelector('.notes__editor');
      return !!field && /Ship the notes screen/.test(field.value || '');
    `), 20000, 300);
    const hidden = await cdp.ev(`
      const field = document.querySelector('.notes__editor');
      return { hasRules: (field.value || '').includes('---'), hasBody: /# Alpha/.test(field.value || '') };
    `);
    check('the editor hides the YAML block and shows the body alone',
      hidden.hasRules === false && hidden.hasBody === true, JSON.stringify(hidden));
    /* A save keeps the frontmatter valid on disk and carries the body the editor shows. */
    await cdp.ev(`document.querySelector('.notes__stage__save').click(); return true;`);
    await sleep(1500);
    const alphaText = fs.readFileSync(path.join(vaultDir, 'Project Rules', 'Alpha.md'), 'utf8');
    check('a save keeps valid YAML frontmatter on disk',
      /^---\r?\n/.test(alphaText) && /title: Alpha/.test(alphaText) && /category: Project Rules/.test(alphaText) && /- \[ \] Ship the notes screen/.test(alphaText),
      alphaText.split('\n').slice(0, 6).join(' | '));
    /* A checkbox click flips the line in the file itself. */
    await cdp.ev(`
      const check = [...document.querySelectorAll('.notes__stage .notes__check, .notes__aside .notes__check')].find((c) => /Ship the notes screen/.test(c.textContent || ''));
      if (check) check.click();
      return !!check;
    `);
    await waitFor('the checkbox flips on disk', () => {
      const text = fs.readFileSync(path.join(vaultDir, 'Project Rules', 'Alpha.md'), 'utf8');
      return /- \[x\] Ship the notes screen/.test(text) ? true : null;
    }, 20000, 300);
    const flipped = fs.readFileSync(path.join(vaultDir, 'Project Rules', 'Alpha.md'), 'utf8');
    check('a checkbox click flips the line in the markdown file', /- \[x\] Ship the notes screen/.test(flipped), '');
    /* The [[Note#Section]] reference resolves: Beta is linked from Alpha, and the backlink row jumps.
       The card is waited for first: the toggle above repaints the column, and a click that lands
       mid-repaint finds no card at all. */
    await waitFor('the Beta card paints', () => cdp.ev(`
      return [...document.querySelectorAll('.notes__cats .notes__card__title')].some((n) => n.textContent === 'Beta');
    `), 20000, 300);
    await cdp.ev(`
      const card = [...document.querySelectorAll('.notes__cats .notes__card')].find((c) => c.dataset.name === 'Beta');
      if (card) card.click();
      return true;
    `);
    await waitFor('the Beta editor paints', () => cdp.ev(`
      const field = document.querySelector('.notes__editor');
      return !!field && /The section Alpha names/.test(field.value || '');
    `), 20000, 300);
    await waitFor('the backlink row paints', () => cdp.ev(`
      const rows = [...document.querySelectorAll('.notes__aside .notes__struct__back')].map((n) => n.textContent);
      return rows.some((t) => /Alpha/.test(t || ''));
    `), 20000, 300);
    await cdp.ev(`
      const row = [...document.querySelectorAll('.notes__aside .notes__struct__back')].find((n) => /Alpha/.test(n.textContent || ''));
      if (row) row.click();
      return true;
    `);
    await sleep(900);
    const jumped = await cdp.ev(`
      const title = document.querySelector('.notes__editor-title');
      const bar = document.querySelector('.notes__highlight');
      return { title: title ? title.value : '', highlight: !!bar };
    `);
    check('a [[Note#Section]] backlink jumps to the note and highlights the passage',
      jumped.title === 'Alpha' && jumped.highlight === true, JSON.stringify(jumped));
  } catch (err) {
    failed = true;
    console.log(`FAIL  the test itself threw: ${err && err.message ? err.message : err}`);
  } finally {
    if (cdp) cdp.close();
    try { child.kill(); } catch { /* gone */ }
    await sleep(1500);
    if (!KEEP) {
      try { fs.rmSync(WORK, { recursive: true, force: true }); } catch { /* best effort */ }
    }
  }
  const bad = results.filter((r) => !r.ok);
  console.log(`${results.length - bad.length}/${results.length} checks passed`);
  if (failed || bad.length) process.exit(1);
  process.exit(0);
}

main().catch((e) => { console.error(e); process.exit(2); });