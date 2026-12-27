/* Command palette: one monochrome overlay for actions, navigation and the quick switcher.

   Why it exists: Ctrl + K already opens the global search sheet (./src/global-search.js), which asks the
   host for chats, notes, skills and settings. That sheet answers "where is this phrase?"; the palette
   answers "what can I do here?". Ctrl + P and Ctrl + Shift + P open this overlay, and a leading ">" in
   the search sheet switches it into the same action mode (see ./src/global-search.js), so one vocabulary
   covers both doors.

   The palette filters, per keystroke and without asking the host, across:
   - Navigation: the eight rail views (Chat, Models, Monitor, Skills, Tasks, History, Notes, App Settings).
   - Actions: New Chat, Toggle Dark/Light Theme, Load/Unload Model, Inspect Context, Export Current Chat,
     Toggle CJK Block. Every action runs an existing door - a button
     press, an API post or a custom event - it never reimplements a screen's logic here.
   - Recent chats, local models, skills and notes: the four lists the window already knows how to ask for
     (GET /api/sessions, GET /api/models, GET /api/skills, POST /api/vault/manifest), fetched once per
     open and filtered in memory.

   The overlay reuses the global search sheet's own CSS recipe (the `unstrata-gsearch` classes in
   ./components.css): one plate, one scroller, monochrome tokens, no new scheme, no override, no blur.
   Rows are built once and repainted per keystroke; the node count is flat across opens. Every string is
   written with textContent - user, model and imported text never rides innerHTML.

   The global chords this file claims (New chat, App settings, view slots 1-7, the shortcuts cheat sheet)
   are EXCLUSIVE claims in ./src/shortcuts.js: this standalone layer paints the only surface that answers
   them, so the frame-era defaults step aside - but the person's own chord table still wins. All of them
   stand down while a text input or the IME is active. */

import { api } from './api-client.js';
import { mount, spriteIcon } from './dom.js';
import { closeEveryDrawer } from './monitor.js';
import { claimChord, registerEscapeOwner, insideComposer } from './shortcuts.js';
import { arr, obj, str, replyLanguage, setReplyLanguage } from './state.js';
import { chooseNote } from './vault.js';

/* The rail views, in the order the rail paints them. Ctrl + 1 .. Ctrl + 7 walk the first seven; the
   eighth (App settings) owns Ctrl + , instead, so the digit slots never spend a press on it. */
const NAV_VIEWS = [
  { id: 'chat', label: 'Chat', words: 'conversation home reply' },
  { id: 'history', label: 'History', words: 'past chats archive clock' },
  { id: 'models', label: 'Models', words: 'weights gguf engine start load' },
  { id: 'monitor', label: 'Monitor', words: 'system gauge stats gpu ram' },
  { id: 'skills', label: 'Skills', words: 'rules knowledge trigger' },
  { id: 'tasks', label: 'Tasks', words: 'jobs goals checkpoint' },
  { id: 'notes', label: 'Notes', words: 'vault markdown editor' },
  { id: 'settings', label: 'App Settings', words: 'preferences theme appearance tools storage audio about' },
];

function go(hash) {
  window.location.hash = hash;
}

function pressNewChat() {
  const btn = document.querySelector('[data-testid="new-chat-btn"]');
  if (btn && typeof btn.click === 'function') btn.click();
}

function toggleTheme() {
  const current = typeof window.unstrataScheme === 'function' ? str(window.unstrataScheme()) : 'dark';
  if (typeof window.unstrataSchemeSet === 'function') {
    window.unstrataSchemeSet(current === 'light' ? 'dark' : 'light');
  }
}

function loadModel() {
  void api.post('/api/runtime/load', {});
}

function unloadModel() {
  void api.post('/api/models/unload', {});
}

function inspectContext() {
  /* The inspector modal is owned by ./src/native.js (Stage 6 wires it to the host door); the palette
     asks for it the way every other surface does - with an event, never by reaching into the screen. */
  document.dispatchEvent(new CustomEvent('unstrata-open-inspector'));
}

function exportChat() {
  document.dispatchEvent(new CustomEvent('unstrata-export-chat'));
}

function toggleCjk() {
  setReplyLanguage(replyLanguage === 'block_cjk' ? 'off' : 'block_cjk');
}

const ACTIONS = [
  { label: 'New Chat', words: 'start fresh conversation', glyph: 'i-plus', run: pressNewChat },
  { label: 'Toggle Dark/Light Theme', words: 'appearance scheme dark light', glyph: 'i-settings', run: toggleTheme },
  { label: 'Load Model', words: 'raise engine weights start inference', glyph: 'i-models', run: loadModel },
  { label: 'Unload Model', words: 'stop engine release weights', glyph: 'i-models', run: unloadModel },
  { label: 'Inspect Context', words: 'token breakdown window headroom compaction', glyph: 'i-gauge', run: inspectContext },
  { label: 'Export Current Chat', words: 'download markdown json html transcript', glyph: 'i-file', run: exportChat },
  { label: 'Toggle CJK Block', words: 'reply mask block chinese language', glyph: 'i-chat', run: toggleCjk },
];

/* The four dynamic lists, fetched once per open. A door that refuses answers as an empty list, never as
   a crash: the palette is a convenience, and a host that is mid-restart still shows its actions. */
let recentChats = null;
let localModels = null;
let skillsCache = null;
let noteList = null;

async function refresh() {
  try {
    recentChats = arr(obj(await api.get('/api/sessions')).sessions);
  } catch {
    recentChats = recentChats || [];
  }
  try {
    localModels = arr(obj(await api.get('/api/models')).variants);
  } catch {
    localModels = localModels || [];
  }
  try {
    const answer = await api.get('/api/skills');
    skillsCache = Array.isArray(answer) ? answer : arr(obj(answer).skills);
  } catch {
    skillsCache = skillsCache || [];
  }
  try {
    const manifest = obj(await api.post('/api/vault/manifest', {}));
    noteList = arr(obj(manifest).categories).flatMap((group) => {
      const category = str(obj(group).name);
      return arr(obj(group).files).map((file) => ({ category, name: str(obj(file).name) }));
    });
  } catch {
    noteList = noteList || [];
  }
}

/* One fuzzy score: a substring hits first (earlier is better), then an in-order character walk scores by
   length matched. A needle that matches nothing scores -1 and the entry is dropped. */
function fuzzyScore(haystack, needle) {
  const hay = String(haystack || '').toLowerCase();
  const need = String(needle || '').trim().toLowerCase();
  if (!need) return 1;
  const at = hay.indexOf(need);
  if (at >= 0) return 10000 - at;
  let cursor = 0;
  let matched = 0;
  for (const ch of need) {
    const found = hay.indexOf(ch, cursor);
    if (found < 0) return -1;
    cursor = found + 1;
    matched += 1;
  }
  return matched;
}

/* The grouped answer both doors paint from: navigation, actions and the four lists, each group fuzzy
   filtered and capped. The caller renders; this function only decides what matches and in which order. */
const GROUP_CAP = 8;

function filterActions(needle) {
  const groups = [];
  const push = (name, glyph, entries) => {
    const scored = entries
      .map((entry) => ({ ...entry, score: fuzzyScore(`${entry.label} ${entry.words || ''}`, needle) }))
      .filter((entry) => entry.score >= 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, GROUP_CAP);
    if (scored.length) groups.push({ name, glyph, entries: scored });
  };
  push('Navigation', 'i-chat', NAV_VIEWS.map((view) => ({
    label: view.label,
    words: view.words,
    glyph: 'i-chat',
    run: () => go(`#/${view.id}`),
  })));
  push('Actions', 'i-plus', ACTIONS);
  push('Chats', 'i-clock', (recentChats || []).slice(0, 30).map((row) => ({
    label: str(obj(row).title) || str(obj(row).id) || 'chat',
    words: `recent chat ${str(obj(row).id)}`,
    glyph: 'i-clock',
    run: () => {
      const id = str(obj(row).id);
      if (typeof window.unstrataOpenChat === 'function') window.unstrataOpenChat(id);
      else go(`#/chat/${id}`);
    },
  })));
  push('Models', 'i-models', (localModels || []).slice(0, 30).map((variant) => ({
    label: str(obj(variant).name) || str(obj(variant).id) || 'model',
    words: `local model ${str(obj(variant).state)}`,
    glyph: 'i-models',
    run: () => go('#/models'),
  })));
  push('Skills', 'i-skills', (skillsCache || []).slice(0, 30).map((skill) => ({
    label: str(obj(skill).name) || str(obj(skill).id) || 'skill',
    words: str(obj(skill).description),
    glyph: 'i-skills',
    run: () => go('#/skills'),
  })));
  push('Notes', 'i-file', (noteList || []).slice(0, 30).map((note) => ({
    label: note.name,
    words: `note ${note.category}`,
    glyph: 'i-file',
    run: () => {
      chooseNote(note.category, note.name);
      if (/^#\/notes/i.test(window.location.hash || '')) {
        document.dispatchEvent(new CustomEvent('unstrata-vault-pick'));
      } else {
        go('#/notes');
      }
    },
  })));
  return groups;
}

/* ---- the overlay ------------------------------------------------------------ */

function make(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text) node.textContent = text;
  return node;
}

let sheet = null;
let field = null;
let list = null;
let statusLine = null;
let rows = [];
let cameFrom = null;

function isOpen() {
  return !!sheet && sheet.dataset.open === 'true';
}

function select(index) {
  const previous = rows.findIndex((entry) => entry.node.dataset.active === 'true');
  if (previous >= 0) rows[previous].node.dataset.active = 'false';
  if (!rows.length) return;
  const next = (index + rows.length) % rows.length;
  rows[next].node.dataset.active = 'true';
  const node = rows[next].node;
  const box = list.getBoundingClientRect();
  const own = node.getBoundingClientRect();
  if (own.top < box.top) list.scrollTop -= box.top - own.top;
  else if (own.bottom > box.bottom) list.scrollTop += own.bottom - box.bottom;
}

function addRow(group, glyph, label, sub, run) {
  const button = make('button', 'unstrata-gsearch__row');
  button.type = 'button';
  button.append(spriteIcon(glyph, 14));
  const words = make('span', 'unstrata-gsearch__words');
  words.append(make('span', 'unstrata-gsearch__title', label));
  if (sub) words.append(make('span', 'unstrata-gsearch__sub', sub));
  button.append(words);
  button.append(make('span', 'unstrata-gsearch__kind', group.name.toLowerCase()));
  const entry = { node: button, run };
  button.addEventListener('click', () => take(entry));
  rows.push(entry);
  return button;
}

function take(entry) {
  if (!entry) return;
  close();
  entry.run();
}

function paint() {
  rows = [];
  list.textContent = '';
  const needle = str(field.value).trim();
  const groups = filterActions(needle);
  let total = 0;
  for (const group of groups) {
    list.append(make('div', 'unstrata-gsearch__group', group.name));
    for (const entry of group.entries) {
      list.append(addRow(group, entry.glyph || 'i-chat', entry.label, entry.words || '', entry.run));
      total += 1;
    }
  }
  statusLine.textContent = total ? `${total} match(es).` : (needle ? `Nothing matches "${needle}".` : 'Type to filter, or pick a command.');
  select(rows.length ? 0 : -1);
}

function close() {
  if (!sheet) return;
  sheet.dataset.open = 'false';
  const back = cameFrom;
  cameFrom = null;
  if (back && typeof back.focus === 'function' && document.contains(back)) back.focus();
}

function open(prefill) {
  build();
  if (isOpen()) {
    field.focus();
    field.select();
    return;
  }
  cameFrom = document.activeElement;
  closeEveryDrawer();
  sheet.dataset.open = 'true';
  document.documentElement.dataset.unstrataPalette = 'open';
  if (typeof prefill === 'string' && prefill.length) {
    field.value = prefill;
  }
  field.focus();
  field.select();
  void refresh().then(() => { if (isOpen()) paint(); });
  paint();
}

function build() {
  if (sheet) return sheet;
  sheet = make('div', 'unstrata-gsearch');
  sheet.dataset.open = 'false';
  sheet.setAttribute('role', 'dialog');
  sheet.setAttribute('aria-modal', 'true');
  sheet.setAttribute('aria-label', 'Command palette');
  const plate = make('div', 'unstrata-gsearch__plate');
  const bar = make('div', 'unstrata-gsearch__bar');
  bar.append(spriteIcon('i-search', 15));
  field = make('input', 'unstrata-gsearch__input');
  field.type = 'search';
  field.placeholder = 'Search actions, chats, models, skills and notes';
  field.setAttribute('aria-label', 'Command palette filter');
  field.autocomplete = 'off';
  field.spellcheck = false;
  bar.append(field);
  plate.append(bar);
  list = make('div', 'unstrata-gsearch__results');
  statusLine = make('div', 'unstrata-gsearch__status xs muted');
  plate.append(list, statusLine);
  sheet.append(plate);
  sheet.addEventListener('pointerdown', (event) => {
    if (event.target === sheet) close();
  });
  plate.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      close();
      return;
    }
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      if (!rows.length) return;
      const at = rows.findIndex((entry) => entry.node.dataset.active === 'true');
      select(event.key === 'ArrowDown' ? (at < 0 ? 0 : at + 1) : (at < 0 ? rows.length - 1 : at - 1));
      return;
    }
    if (event.key === 'Enter' && event.target !== field) {
      const active = rows.find((entry) => entry.node.dataset.active === 'true');
      if (active) {
        event.preventDefault();
        take(active);
      }
    }
  });
  field.addEventListener('input', () => paint());
  field.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      if (!rows.length) return;
      const at = rows.findIndex((entry) => entry.node.dataset.active === 'true');
      select(event.key === 'ArrowDown' ? (at < 0 ? 0 : at + 1) : (at < 0 ? rows.length - 1 : at - 1));
      return;
    }
    if (event.key === 'Enter') {
      event.preventDefault();
      const active = rows.find((entry) => entry.node.dataset.active === 'true') || rows[0];
      if (active) take(active);
    }
  });
  mount(sheet);
  document.body.append(sheet);
  return sheet;
}

/* ---- the shortcuts cheat sheet ---------------------------------------------- */

let cheat = null;
let cheatCameFrom = null;

function cheatIsOpen() {
  return !!cheat && cheat.dataset.open === 'true';
}

function closeCheatsheet() {
  if (!cheat) return;
  cheat.dataset.open = 'false';
  const back = cheatCameFrom;
  cheatCameFrom = null;
  if (back && typeof back.focus === 'function' && document.contains(back)) back.focus();
}

function openCheatsheet() {
  if (cheat && cheatIsOpen()) {
    return;
  }
  if (!cheat) {
    cheat = make('div', 'unstrata-gsearch');
    cheat.dataset.open = 'false';
    cheat.setAttribute('role', 'dialog');
    cheat.setAttribute('aria-modal', 'true');
    cheat.setAttribute('aria-label', 'Keyboard shortcuts');
    const plate = make('div', 'unstrata-gsearch__plate');
    const bar = make('div', 'unstrata-gsearch__bar');
    bar.append(make('span', 'unstrata-gsearch__title', 'Keyboard shortcuts'));
    const quit = make('button', 'unstrata-gsearch__close');
    quit.type = 'button';
    quit.title = 'Close (Escape)';
    quit.setAttribute('aria-label', 'Close shortcuts');
    quit.append(spriteIcon('i-x', 14));
    quit.addEventListener('click', () => closeCheatsheet());
    bar.append(quit);
    plate.append(bar);
    const body = make('div', 'unstrata-gsearch__results');
    body.dataset.testid = 'shortcuts-cheatsheet-body';
    const table = typeof window.unstrataChords !== 'undefined' && typeof window.unstrataChords.chordTable === 'function'
      ? window.unstrataChords.chordTable()
      : [];
    for (const entry of table) {
      const line = make('div', 'unstrata-gsearch__row');
      const words = make('span', 'unstrata-gsearch__words');
      words.append(make('span', 'unstrata-gsearch__title', entry.name));
      words.append(make('span', 'unstrata-gsearch__sub', entry.chord));
      line.append(words);
      line.append(make('span', 'unstrata-gsearch__kind', entry.screen || 'every screen'));
      body.append(line);
    }
    if (!table.length) {
      body.append(make('div', 'unstrata-gsearch__group', 'No chords claimed yet.'));
    }
    plate.append(body);
    cheat.append(plate);
    cheat.addEventListener('pointerdown', (event) => {
      if (event.target === cheat) closeCheatsheet();
    });
    mount(cheat);
    document.body.append(cheat);
  }
  cheatCameFrom = document.activeElement;
  cheat.dataset.open = 'true';
}

/* ---- the chords --------------------------------------------------------------- */

claimChord('command-palette', { key: 'p' }, null, () => open(''));
claimChord('command-palette-shift', { key: 'p', shift: true }, null, () => open(''));
registerEscapeOwner('command-palette', isOpen, close);
registerEscapeOwner('shortcuts-cheatsheet', cheatIsOpen, closeCheatsheet);

/* The global layer chords. Each one is EXCLUSIVE (the frame-era defaults step aside, the person's own
   table still wins) and stands down while a text input or the IME is active, so typing in the composer
   never switches the screen out from under the keys. */
const notWhileTyping = (event) => !insideComposer(event);
claimChord('new-chat', { key: 'n' }, notWhileTyping, pressNewChat, true);
claimChord('app-settings', { key: ',' }, notWhileTyping, () => go('#/settings'), true);
const VIEW_SLOTS = ['chat', 'history', 'models', 'monitor', 'skills', 'tasks', 'notes'];
VIEW_SLOTS.forEach((view, index) => {
  claimChord(`view-${view}`, { key: String(index + 1) }, notWhileTyping, () => go(`#/${view}`), true);
});
claimChord('shortcuts-cheatsheet', { key: '/' }, notWhileTyping, openCheatsheet, true);

/* The audit and the regression gate read this. */
window.unstrataCommandPalette = {
  open,
  close,
  isOpen,
  rowCount: () => rows.length,
  filterActions,
  openCheatsheet,
  closeCheatsheet,
  cheatsheetOpen: cheatIsOpen,
};

export { open as openCommandPalette, close as closeCommandPalette, isOpen as commandPaletteOpen, filterActions as paletteFilterActions, filterActions };