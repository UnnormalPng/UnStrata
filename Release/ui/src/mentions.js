/* @MENTIONS - the composer's inline context picker.
   Typing `@` at the start of the draft, or after whitespace before the caret, opens a sleek
   keyboard-navigable popover over the workspace's files, the vault's notes and the skill
   registry. A mid-word `@` - an email address, a handle - never opens it. Selecting an entry
   replaces the typed `@query` slice, stages the mention once, and hangs a removable chip on a
   wrapping bar above the composer; the chips ride the next turn through the same staged-context
   block the folder and note picker use, so there is one pipeline and no second state.

   The keydown interceptor is registered in the capture phase and owns one AbortController: a
   reinstall drops every listener in one abort(). While the popover is open it answers
   ArrowUp, ArrowDown, Enter, Tab and Escape itself - selection and dismissal preventDefault and
   stopImmediatePropagation, so Enter never submits the chat and Escape never reaches the
   transcript - and while it is closed it stays completely out of the way. Option rows are built
   only while the popover is open and removed with it, so no hidden control ever lingers in the
   DOM for the button census to count. */
import { api } from './api-client.js';
import { arr, obj, str } from './state.js';

const staged = [];
/* Read-only privacy snapshot; never resolves mention contents or performs a host request. */
export function stagedMentionSnapshot() { return staged.map((item) => ({ ...item })); }
let controller = null;
let pop = null;
let chipBar = null;
let options = [];
let active = 0;
let openQuery = null;
let files = [];
let notes = [];
let skills = [];
let debounce = 0;

/* ---------- the pure half ----------
   The rules that decide where an `@` opens a mention, how the typed slice is replaced and how a
   staged mention never duplicates itself live in ./mentions-core.js, where the unit tests drive
   them without a browser. This module re-exports them for whoever wants the whole mention
   vocabulary from one door. */
import { detectMentionQuery, replaceMentionSlice, dedupeStage } from './mentions-core.js';

export { detectMentionQuery, replaceMentionSlice, dedupeStage };

/* ---------- the three sources ---------- */

async function loadSources() {
  const [f, m, s] = await Promise.all([
    api.post('/api/mentions/search', { query: '' }).catch(() => null),
    api.post('/api/vault/manifest', {}).catch(() => null),
    api.get('/api/skills').catch(() => null),
  ]);
  files = arr(obj(f).files).map((row) => ({ kind: 'file', ref: str(obj(row).path), label: str(obj(row).name) || str(obj(row).path) }));
  notes = [];
  for (const group of arr(obj(m).categories)) {
    for (const file of arr(obj(group).files)) {
      const name = str(obj(file).name);
      if (name) notes.push({ kind: 'note', ref: `${str(obj(group).name)}/${name}`, label: name, detail: str(obj(group).name) });
    }
  }
  /* The registry door answers a bare array of rows; a wrapper is tolerated, never assumed. */
  const skillRows = Array.isArray(s) ? s : arr(obj(s).skills);
  skills = skillRows.map((row) => ({ kind: 'skill', ref: str(obj(row).name || obj(row).id), label: str(obj(row).name || obj(row).id) })).filter((row) => row.ref);
}

/* ---------- the popover ---------- */

function visibleOptions() {
  const q = openQuery ? openQuery.text.toLowerCase() : '';
  const all = files.concat(notes, skills);
  if (!q) return all.slice(0, 24);
  return all.filter((o) => o.label.toLowerCase().includes(q) || o.ref.toLowerCase().includes(q)).slice(0, 24);
}

function paintOptions() {
  if (!pop) return;
  pop.textContent = '';
  options = visibleOptions();
  if (active >= options.length) active = 0;
  if (!options.length) {
    const empty = document.createElement('div');
    empty.className = 'unstrata-mention__empty xs muted';
    empty.textContent = 'no file, note or skill holds that';
    pop.append(empty);
    return;
  }
  options.forEach((opt, index) => {
    const row = document.createElement('button');
    row.type = 'button';
    row.className = 'unstrata-mention__row';
    row.setAttribute('role', 'option');
    row.setAttribute('aria-selected', index === active ? 'true' : 'false');
    row.dataset.active = index === active ? 'true' : 'false';
    const kind = document.createElement('span');
    kind.className = 'unstrata-mention__kind xs muted';
    kind.textContent = opt.kind;
    const label = document.createElement('span');
    label.className = 'unstrata-mention__label';
    label.textContent = opt.label;
    row.append(kind, label);
    if (opt.detail) {
      const detail = document.createElement('span');
      detail.className = 'unstrata-mention__detail xs muted';
      detail.textContent = opt.detail;
      row.append(detail);
    }
    /* mousedown carries preventDefault so the textarea never blurs mid-click: the selection
       lands on mouseup's own click, not on a focus event that cancelled it. */
    row.addEventListener('mousedown', (event) => { event.preventDefault(); event.stopPropagation(); });
    row.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      choose(opt);
    });
    pop.append(row);
  });
}

function openPopover(query) {
  openQuery = query;
  if (!pop) {
    pop = document.createElement('div');
    pop.className = 'unstrata-mention';
    pop.setAttribute('role', 'listbox');
    pop.setAttribute('aria-label', 'Mention a file, note or skill');
    const wrap = document.querySelector('.composerwrap') || document.querySelector('.st-composer');
    if (wrap) wrap.append(pop);
  }
  pop.dataset.open = 'true';
  active = 0;
  paintOptions();
}

function closePopover() {
  openQuery = null;
  if (pop) {
    pop.dataset.open = 'false';
    /* The rows die with the popover: no hidden option buttons linger in the DOM. */
    pop.textContent = '';
    options = [];
  }
}

function choose(opt) {
  const ta = document.querySelector('.st-composer textarea');
  if (!ta || !openQuery) return;
  const next = replaceMentionSlice(ta.value, openQuery, opt.label);
  ta.value = next.value;
  ta.dispatchEvent(new Event('input', { bubbles: true }));
  ta.focus();
  ta.setSelectionRange(next.caret, next.caret);
  const kept = dedupeStage(staged, { kind: opt.kind, ref: opt.ref, label: opt.label });
  if (kept.length !== staged.length) {
    staged.length = 0;
    staged.push(...kept);
  }
  paintChips();
  closePopover();
}

/* ---------- the chip bar ---------- */

function paintChips() {
  if (!chipBar) return;
  chipBar.textContent = '';
  chipBar.dataset.open = staged.length ? 'true' : 'false';
  /* The bar keeps its box out of the layout when empty, so the composer's height never moves
     for chips nobody staged. */
  chipBar.style.display = staged.length ? 'flex' : 'none';
  for (const item of staged) {
    const chip = document.createElement('span');
    chip.className = 'unstrata-mention-chip';
    const label = document.createElement('span');
    label.className = 'unstrata-mention-chip__label xs';
    label.textContent = `@${item.label}`;
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'unstrata-mention-chip__x';
    remove.setAttribute('aria-label', `Remove the ${item.kind} mention ${item.label}`);
    remove.textContent = '×';
    remove.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      const idx = staged.indexOf(item);
      if (idx >= 0) staged.splice(idx, 1);
      paintChips();
    });
    chip.append(label, remove);
    chipBar.append(chip);
  }
}

/* ---------- the wire block ----------
   One line pair per staged mention, resolved through the same doors the picker uses: a file
   through the mention read, a note through the vault, a skill through its registry door. A
   mention that cannot be read says so instead of vanishing, so the model never wonders why the
   words it was given are empty. */
export async function mentionsContextLines() {
  if (!staged.length) return [];
  const lines = [];
  for (const item of staged) {
    let body = '';
    let reason = '';
    try {
      if (item.kind === 'file') {
        const answer = obj(await api.post('/api/mentions/read', { path: item.ref }));
        if (str(obj(answer).status) === 'ok') body = str(answer.text).slice(0, 2400);
        else reason = str(answer.reason) || 'the host could not read this file';
      } else if (item.kind === 'note') {
        const at = item.ref.indexOf('/');
        const answer = obj(await api.post('/api/vault/read', { category: at > 0 ? item.ref.slice(0, at) : '', name: at > 0 ? item.ref.slice(at + 1) : item.ref }));
        body = str(answer.text).slice(0, 2400);
        if (!body) reason = 'the host could not read this note';
      } else {
        const answer = obj(await api.post('/api/tools/read_skill', { name: item.ref }));
        body = str(answer.content).slice(0, 2400);
        if (!body) reason = 'the host could not read this skill';
      }
    } catch {
      reason = 'the host did not answer';
    }
    lines.push(body ? `${item.kind} ${item.ref}:\n${body}` : `${item.kind} ${item.ref}: (${reason})`);
  }
  return lines;
}

/* ---------- the interceptor ---------- */

/* Both listeners ride the document in the capture phase and answer only for the composer's
   textarea: a route switch that rebuilds the composer node cannot orphan the interceptor, and
   the capture phase still runs before the composer's own send door ever sees the key. */
function isComposerField(target) {
  return !!(target && target.closest && target.closest('.st-composer textarea'));
}

function onKeydown(event) {
  if (!isComposerField(event.target)) return;
  if (!openQuery || !pop) return;
  if (event.key === 'ArrowDown') {
    event.preventDefault();
    event.stopImmediatePropagation();
    active = (active + 1) % Math.max(1, options.length);
    paintOptions();
    return;
  }
  if (event.key === 'ArrowUp') {
    event.preventDefault();
    event.stopImmediatePropagation();
    active = (active - 1 + Math.max(1, options.length)) % Math.max(1, options.length);
    paintOptions();
    return;
  }
  if (event.key === 'Enter' || event.key === 'Tab') {
    if (!options.length) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    choose(options[active] || options[0]);
    return;
  }
  if (event.key === 'Escape') {
    event.preventDefault();
    event.stopImmediatePropagation();
    closePopover();
  }
}

function onInput(event) {
  if (!isComposerField(event.target)) return;
  const ta = event.target;
  const query = detectMentionQuery(ta.value, ta.selectionStart);
  if (!query) {
    closePopover();
    return;
  }
  /* A live query opens (or keeps) the popover: the node is created here and the rows are
     rebuilt on every keystroke beneath it. */
  openQuery = query;
  openPopover(query);
  /* The file list re-asks the host with the live query, debounced so a burst of keystrokes is
     one ask, not one per key. */
  window.clearTimeout(debounce);
  debounce = window.setTimeout(async () => {
    const answer = await api.post('/api/mentions/search', { query: query.text }).catch(() => null);
    files = arr(obj(answer).files).map((row) => ({ kind: 'file', ref: str(obj(row).path), label: str(obj(row).name) || str(obj(row).path) }));
    if (openQuery) paintOptions();
  }, 150);
}

/* One install per boot: a second install drops the first's listeners and rebuilds the nodes. */
export function installMentions() {
  const ta = document.querySelector('.st-composer textarea');
  const wrap = document.querySelector('.composerwrap');
  if (!ta || !wrap) return false;
  if (controller) controller.abort();
  controller = new AbortController();
  const signal = controller.signal;
  if (!chipBar) {
    chipBar = document.createElement('div');
    chipBar.className = 'unstrata-mention-chips';
    chipBar.style.display = 'none';
    wrap.insertBefore(chipBar, wrap.firstChild);
  }
  paintChips();
  document.addEventListener('keydown', onKeydown, { capture: true, signal });
  document.addEventListener('input', onInput, { capture: true, signal });
  /* The three sources load once per install; a reinstall drops them with every other listener. */
  void loadSources();
  return true;
}

