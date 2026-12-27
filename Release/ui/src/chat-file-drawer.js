/* chat-file-drawer.js - Stage 4: the per-prompt file report. One collapsible bar under every
   assistant turn that changed files ("N files changed +X -Y"), the file list it expands to, and the
   right-side drawer each file opens: a "Prompt Diff" view with the lines this prompt removed and
   added, and a "Full File" view with line numbers read through the host's own slice door.

   The records are the plain data the send loop already keeps on the message (the same entries the
   session file carries), so a chat reopened from disk paints the same report without reading a
   file. Everything enters the DOM through textContent: a diff line is data, never markup. */

import { api } from './api-client.js';
import { arr, num, obj, str } from './state.js';
import { el, sprite } from './native-frame.js';

/* ---- web source chips ---------------------------------------------------------------------
   A web-grounded turn carries the sources it really read. Both tool loops - the native send loop in
   ./native-chat.js and the streaming loop in ./chat-render.js - capture them BEFORE the trace
   truncates, they ride the message, and the row paints them as local monochrome chips: one letter
   badge taken from the domain itself plus the domain. No external favicon request is ever made, and
   a click opens the link through the host's own door, /api/web/open_link - never through a raw
   anchor. Everything here enters the DOM through textContent: a source is data, never markup. */
export const WEB_SOURCE_CAP = 16;

export function webSourceDomain(url) {
  try {
    return String(new URL(url).hostname || '').replace(/^www\./, '').toLowerCase();
  } catch {
    return '';
  }
}

/* One source into the list: http and https only, one entry per URL, the cap held. */
export function pushWebSource(out, seen, raw) {
  const url = str(obj(raw).url).trim();
  if (!url || out.length >= WEB_SOURCE_CAP) return;
  let scheme = '';
  try {
    scheme = String(new URL(url).protocol);
  } catch {
    return;
  }
  if (scheme !== 'http:' && scheme !== 'https:') return;
  if (seen.has(url)) return;
  seen.add(url);
  const domain = str(obj(raw).domain) || webSourceDomain(url);
  out.push({ url, title: str(obj(raw).title).slice(0, 160), domain });
}

/* The sources one web tool result carries: search rows, the read page itself, crawled pages. Any
   other tool answers an empty list, and a malformed result answers nothing rather than throwing. */
export function webSourcesOfToolResult(name, result) {
  const out = [];
  const seen = new Set();
  const lower = String(name || '').toLowerCase();
  if (lower === 'web_search') {
    for (const item of arr(obj(result).results)) pushWebSource(out, seen, item);
  } else if (lower === 'web_read_page') {
    pushWebSource(out, seen, { url: str(obj(result).finalUrl) || str(obj(result).url), domain: str(obj(result).host) });
  } else if (lower === 'web_crawl' || lower === 'web_crawl_docs') {
    for (const item of arr(obj(result).pages)) pushWebSource(out, seen, item);
  }
  return out;
}

/* The message's own sources: the stamped list first, then any trace entries that carry their own. */
export function collectMessageWebSources(message) {
  const out = [];
  const seen = new Set();
  for (const item of arr(obj(message).webSources)) pushWebSource(out, seen, item);
  for (const call of arr(obj(message).toolCalls)) {
    for (const item of arr(obj(call).sources)) pushWebSource(out, seen, item);
  }
  return out;
}

/* The chip row under a web-grounded answer: a quiet count, then one button per source. */
export function webSourceChipRow(sources) {
  if (!sources.length) return null;
  const rowEl = el('div', 'unstrata-srcrow', { 'data-testid': 'web-source-chips' });
  rowEl.append(el('span', 'unstrata-srcrow__label', { text: `Found ${sources.length} ${sources.length === 1 ? 'source' : 'sources'}` }));
  for (const source of sources) {
    const chip = el('button', 'unstrata-srcchip', { type: 'button', title: source.title || source.url });
    chip.append(el('span', 'unstrata-srcchip__badge', { text: (source.domain || '?').slice(0, 1).toUpperCase() }));
    chip.append(el('span', 'unstrata-srcchip__domain', { text: source.domain || 'link' }));
    chip.addEventListener('click', () => {
      void api.post('/api/web/open_link', { url: source.url });
    });
    rowEl.append(chip);
  }
  return rowEl;
}

/* The diff parser the edit report reuses: one pass over the unified body, one row per line, the
   counts the bar prints. A hunk header and the two file stamps are meta rows, not counts. */
function parseDiffLines(diff) {
  const rows = [];
  let adds = 0;
  let dels = 0;
  for (const line of String(diff || '').split('\n')) {
    if (line.startsWith('+++') || line.startsWith('---')) {
      rows.push(['meta', line]);
    } else if (line.startsWith('@@')) {
      rows.push(['hunk', line]);
    } else if (line.startsWith('+')) {
      adds += 1;
      rows.push(['add', line]);
    } else if (line.startsWith('-')) {
      dels += 1;
      rows.push(['del', line]);
    } else {
      rows.push(['ctx', line]);
    }
  }
  return { rows, adds, dels };
}

function entryCounts(entry) {
  const data = obj(entry);
  const parsed = parseDiffLines(str(data.diff));
  return {
    file: str(data.file) || str(data.path) || 'a file',
    adds: num(data.adds, parsed.adds),
    dels: num(data.dels, parsed.dels),
    lines: num(data.linesAfter, 0),
    diff: str(data.diff),
  };
}

/* ---- the right-side drawer ------------------------------------------------ */

let drawer = null;
let drawerEntries = [];
let drawerIndex = 0;
let drawerView = 'diff';

function drawerClose() {
  if (!drawer) return;
  const dying = drawer;
  drawer = null;
  dying.remove();
  document.removeEventListener('keydown', drawerKey, true);
}

function drawerKey(ev) {
  if (ev.key === 'Escape') {
    ev.preventDefault();
    ev.stopPropagation();
    drawerClose();
  }
}

function drawerBody() {
  const body = drawer && drawer.querySelector('.unstrata-filedrawer__body');
  if (!body) return;
  body.textContent = '';
  const entry = drawerEntries[drawerIndex];
  const counts = entryCounts(entry);
  if (drawerView === 'diff') {
    if (!counts.diff) {
      body.append(el('div', 'unstrata-filedrawer__empty xs muted', { text: 'This record carries no diff body.' }));
      return;
    }
    const pre = el('pre', 'unstrata-filedrawer__diff');
    for (const [kind, line] of parseDiffLines(counts.diff).rows) {
      pre.append(el('span', `unstrata-diff-line unstrata-diff-line--${kind}`, { text: line }));
    }
    body.append(pre);
    return;
  }
  /* The full file rides the host's own slice door - the same door the tools read through - so the
     drawer never reaches around the host for bytes. The slice caps at 2000 lines, which is what the
     door answers with; a longer file says so through its own cut flag. */
  body.append(el('div', 'unstrata-filedrawer__loading xs muted', { text: 'Reading the file...' }));
  void api.post('/api/tools/read_slice', { path: counts.file, start_line: 1, end_line: 2000, hashlines: false }).then((answer) => {
    const data = obj(answer);
    if (data.ok === false || (!str(data.content) && data.status !== 'ok')) {
      body.textContent = '';
      body.append(el('div', 'unstrata-filedrawer__empty xs muted', { text: str(data.error) || str(data.reason) || 'The host could not read this file.' }));
      return;
    }
    const text = str(data.content);
    body.textContent = '';
    const pre = el('pre', 'unstrata-filedrawer__full');
    const start = num(data.start_line, 1);
    const lines = text.split('\n');
    lines.forEach((line, index) => {
      const row = el('div', 'unstrata-filedrawer__line');
      row.append(el('span', 'unstrata-filedrawer__num xs muted', { text: String(start + index) }));
      row.append(el('span', 'unstrata-filedrawer__text', { text: line }));
      pre.append(row);
    });
    body.append(pre);
    const cut = data.cut === true;
    if (cut) {
      body.append(el('div', 'unstrata-filedrawer__empty xs muted', { text: 'The file is longer than the drawer reads; the slice door cut it.' }));
    }
  }).catch(() => {
    body.textContent = '';
    body.append(el('div', 'unstrata-filedrawer__empty xs muted', { text: 'The file could not be read.' }));
  });
}

function drawerPaint() {
  if (!drawer) return;
  const head = drawer.querySelector('.unstrata-filedrawer__tabs');
  const toggle = drawer.querySelector('.unstrata-filedrawer__views');
  if (head) {
    head.textContent = '';
    drawerEntries.forEach((entry, index) => {
      const counts = entryCounts(entry);
      const tab = el('button', 'unstrata-filedrawer__tab', {
        type: 'button',
        'aria-selected': index === drawerIndex ? 'true' : 'false',
        title: counts.file,
      }, [el('span', null, { text: counts.file.split(/[\\/]/).pop() || counts.file })]);
      tab.addEventListener('click', () => {
        drawerIndex = index;
        drawerPaint();
      });
      head.append(tab);
    });
  }
  if (toggle) {
    toggle.textContent = '';
    for (const view of ['diff', 'full']) {
      const btn = el('button', 'unstrata-filedrawer__view', {
        type: 'button',
        'aria-pressed': drawerView === view ? 'true' : 'false',
        text: view === 'diff' ? 'Prompt Diff' : 'Full File',
      });
      btn.addEventListener('click', () => {
        drawerView = view;
        drawerPaint();
      });
      toggle.append(btn);
    }
  }
  drawerBody();
}

/* Open the drawer on one record of the turn. A second open replaces the first: one drawer per
   window, one file in focus at a time. */
function openFileDrawer(entries, index = 0) {
  drawerClose();
  drawerEntries = Array.isArray(entries) ? entries : [];
  if (!drawerEntries.length) return;
  drawerIndex = Math.max(0, Math.min(index, drawerEntries.length - 1));
  drawerView = 'diff';
  drawer = el('div', 'unstrata-filedrawer', { role: 'region', 'aria-label': 'File changes', 'data-testid': 'file-drawer' });
  const head = el('div', 'unstrata-filedrawer__head');
  head.append(el('span', 'unstrata-filedrawer__title', {}, [
    sprite('i-file', 14),
    el('span', null, { text: 'File changes' }),
  ]));
  const close = el('button', 'unstrata-filedrawer__close', {
    type: 'button',
    title: 'Close',
    'aria-label': 'Close the file drawer',
  }, [sprite('i-x', 14)]);
  close.addEventListener('click', drawerClose);
  head.append(close);
  const tabs = el('div', 'unstrata-filedrawer__tabs', { role: 'tablist' });
  const views = el('div', 'unstrata-filedrawer__views');
  const body = el('div', 'unstrata-filedrawer__body');
  drawer.append(head, tabs, views, body);
  document.body.append(drawer);
  document.addEventListener('keydown', drawerKey, true);
  drawerPaint();
}

/* ---- the turn bar ---------------------------------------------------------- */

/* One collapsible bar for the turn's file edits. Closed it is one line: how many files changed and
   what it cost. Open it lists every touched file with its counts, and every row opens the drawer on
   that file. A turn with no edits builds nothing. */
export function turnEditBar(entries) {
  const list = (Array.isArray(entries) ? entries : []).filter((entry) => str(obj(entry).diff).trim());
  if (!list.length) return null;
  const counts = list.map(entryCounts);
  const adds = counts.reduce((sum, c) => sum + c.adds, 0);
  const dels = counts.reduce((sum, c) => sum + c.dels, 0);
  const bar = el('details', 'unstrata-turnedit', { 'data-testid': 'turn-edit-bar' });
  const summary = el('summary', 'unstrata-turnedit__head');
  summary.append(el('span', 'unstrata-turnedit__mark xs muted', { text: 'file edits' }));
  summary.append(el('span', 'unstrata-turnedit__counts', {}, [
    el('span', 'unstrata-turnedit__files', { text: counts.length === 1 ? '1 file changed' : `${counts.length} files changed` }),
    el('span', 'unstrata-turnedit__adds', { text: `+${adds}` }),
    el('span', 'unstrata-turnedit__dels', { text: `-${dels}` }),
  ]));
  bar.append(summary);
  const body = el('div', 'unstrata-turnedit__body');
  /* With a single file the summary above already carries the only counts there are: a row repeating
     the same `+3 -1` one line below read as the number painted twice. The row keeps its counts only
     where they name something the summary does not - a per-file split of a multi-file turn. */
  const perFile = counts.length > 1;
  counts.forEach((c, index) => {
    const row = el('button', 'unstrata-turnedit__row', {
      type: 'button',
      title: `Open ${c.file} in the file drawer`,
    }, [
      el('span', 'unstrata-turnedit__rowfile', { text: c.file }),
      el('span', 'unstrata-turnedit__rowcounts', {}, perFile ? [
        el('span', 'unstrata-turnedit__adds', { text: `+${c.adds}` }),
        el('span', 'unstrata-turnedit__dels', { text: `-${c.dels}` }),
        el('span', 'xs muted', { text: c.lines > 0 ? `${c.lines} lines` : '' }),
      ] : [
        el('span', 'xs muted', { text: c.lines > 0 ? `${c.lines} lines` : '' }),
      ]),
    ]);
    row.addEventListener('click', () => openFileDrawer(list, index));
    body.append(row);
  });
  bar.append(body);
  return bar;
}

/* The per-turn activity bar: one compact, clickable summary above the final answer that counts every
   action this turn performed by category - edited, read, ran, searched - and expands to the full list.
   Modified file paths stay clickable into the diff drawer. Built entirely with textContent, never a
   single innerHTML node. */
const ACTIVITY_ORDER = ['edited', 'read', 'ran', 'searched'];
const ACTIVITY_VERB = { edited: 'Edited', read: 'Read', ran: 'Ran', searched: 'Searched' };

/* The one classifier, shared by every writer of the ledger: a tool name becomes one of the four
   categories. Write doors first (an edit that also says "search" in its name is an edit), then reads,
   then searches; everything else a turn performs - a command, a desktop action, a modular tool - is
   work that ran. Whole-name matching keeps the rules stable against a tool added later. */
export function activityKindOf(toolName) {
  const lower = String(toolName || '').toLowerCase();
  if (!lower) return 'ran';
  if (/(edit|write|patch|apply)/.test(lower)) return 'edited';
  if (/(read|outline|skill)/.test(lower)) return 'read';
  if (/(search|grep|find|web)/.test(lower)) return 'searched';
  return 'ran';
}

const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

export function turnActivityBar(actions, editEntries, durationMs) {
  const acts = (Array.isArray(actions) ? actions : []).slice();
  const eds = (Array.isArray(editEntries) ? editEntries : []).filter((e) => str(obj(e).diff).trim());
  const byKind = { edited: [], read: [], ran: [], searched: [] };
  for (const a of acts) if (byKind[a.kind]) byKind[a.kind].push(a);
  if (!acts.length && !eds.length) return null;
  const bar = el('details', 'unstrata-turnedit', { 'data-testid': 'turn-activity-bar' });
  const summary = el('summary', 'unstrata-turnedit__head');
  const parts = [];
  for (const kind of ACTIVITY_ORDER) {
    const n = byKind[kind].length;
    if (!n) continue;
    const noun = kind === 'ran' ? plural(n, 'command') : kind === 'searched' ? plural(n, 'search') : plural(n, 'file');
    parts.push(`${ACTIVITY_VERB[kind]} ${noun}`);
  }
  /* The grouped feed leads with the turn's total tool traffic - "4 tool calls:" - so the summary
     reads as one count first and the category breakdown after it, the shape the sweep asks for. */
  if (acts.length) parts.unshift(`${plural(acts.length, 'tool call')}:`);
  const elapsed = num(durationMs, 0);
  if (elapsed > 0) parts.push(`${(elapsed / 1000).toFixed(1)}s`);
  // Edit counts dominate the summary when the turn changed files, with the total change beside them.
  if (eds.length && !byKind.edited.length) {
    const adds = eds.reduce((sum, e) => sum + num(obj(e).adds, 0), 0);
    const dels = eds.reduce((sum, e) => sum + num(obj(e).dels, 0), 0);
    parts.unshift(`Edited ${plural(eds.length, 'file')}${adds || dels ? ` (+${adds} -${dels})` : ''}`);
  }
  summary.append(el('span', 'unstrata-turnedit__counts', {}, parts.map((p) => el('span', 'unstrata-turnedit__files', { text: p }))));
  bar.append(summary);
  const body = el('div', 'unstrata-turnedit__body');
  // A row is a button only when it has somewhere to open; the rest are plain spans so a dead button
  // never sits in the transcript.
  const pushRow = (label, detail, onOpen) => {
    const row = onOpen
      ? el('button', 'unstrata-turnedit__row', { type: 'button', title: detail || label }, [
        el('span', 'unstrata-turnedit__rowfile', { text: label }),
      ])
      : el('span', 'unstrata-turnedit__row unstrata-turnedit__row--static', { title: detail || label }, [
        el('span', 'unstrata-turnedit__rowfile', { text: label }),
      ]);
    if (onOpen) row.addEventListener('click', onOpen);
    body.append(row);
  };
  // Edited files first, each clickable into the diff drawer. The per-file change rides the row's own
  // text, so the counts the old edit bar carried are not lost by the category summary.
  if (eds.length) {
    eds.forEach((entry, index) => {
      const c = entryCounts(entry);
      const change = c.adds || c.dels ? ` (+${c.adds} -${c.dels})` : '';
      pushRow(`${c.file}${change}`, `Open ${c.file} in the file drawer`, () => openFileDrawer(eds, index));
    });
  }
  for (const kind of ['read', 'ran', 'searched']) {
    for (const a of byKind[kind]) {
      pushRow(a.name + (a.path ? ` - ${a.path}` : ''), a.path || a.name, null);
    }
  }
  bar.append(body);
  return bar;
}
