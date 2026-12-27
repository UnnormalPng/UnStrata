/* The History screen - Step 6 (2026-11-30), modeled on Google AI Studio's saved-chats surface.
   One module, mounted after the coordinator's graph the same way ./src/global-search.js and
   ./src/fps.js are: it asks the host's own doors and paints into a `.main__body` the shell's
   route loop already hides and shows, so nothing here keeps a copy of a transcript.

   What the screen is:
   * a list of every chat on disk - title, category, the model that answered, message count,
     token count and the clock, straight from GET /api/sessions (the Step 6 meta fields);
   * a search box over title, category and model, and a sort door (updated, name, tokens, turns);
   * project categories as folders down the left: All chats, Unfiled, and every category the
     chats carry or the person declared through POST /api/projects - a typed-in name becomes a
     folder the moment it files its first chat;
   * per-row doors: Open, Pin/Unpin, Rename, Move to Category, Delete - each one a single host
     call (PATCH /api/sessions/{id}/meta, PATCH .../title, DELETE ...), never a local lie.

   No blocking dialog is opened here (Phase 9 law: a parked renderer is a dead run): the text
   doors use one small glass sheet with an input, and the destructive door asks the same way. */
import { api } from './api-client.js';
import { arr, num, obj, str } from './state.js';
import { agoLabel } from './monitor.js';
/* Deep-hardening Stage 6: the History toolbar carries the import door; the transfer module owns the
   host door, the file reader and the validation feedback. */
import { importSessionPrompt } from './chat-transfer.js';
/* Stage 3B dedup: the element factory, the sprite builder and the category-name cleaner were local
   copies here; the owners are ./native-frame.js (shared paint primitives) and ./native-rail.js (the
   rail's own category rule), and one definition per name is the contract now. */
import { el, sprite } from './native-frame.js';
import { cleanCategoryName } from './native-rail.js';
/* Wave 9: the search also walks the transcripts this window already holds in memory, so a chat
   whose loaded body holds the words matches without a single disk read per keystroke. */
import { hasSessionBody, sessionBody, setSessionPinned } from './sessions.js';

/* ---- helpers ------------------------------------------------------------ */

/* Stage 5B: the stamp parser reads every shape the disk has ever held. The host writes ISO-8601 UTC
   (`2026-11-24T09:31:51.123Z`), but transcripts written before the ISO fix carry a bare epoch count
   in a string field (`"1764000000000"`, or even seconds in `"1764000000"`), and `Date.parse` answers
   NaN for all of them - which is what painted "unknown" beside real chats. A digit-only stamp is
   therefore read as a number: milliseconds when it is already that wide, seconds when it is not. */
const stampMs = (row) => {
  const raw = obj(row).updatedAt;
  if (typeof raw === 'number' && Number.isFinite(raw)) return raw > 0 ? raw : 0;
  const text = str(raw).trim();
  if (!text) return 0;
  if (/^\d+$/.test(text)) {
    const n = Number(text);
    if (!Number.isFinite(n) || n <= 0) return 0;
    // Ten digits is seconds, thirteen (or more) is milliseconds; anything between is read as ms.
    return text.length <= 10 ? n * 1000 : n;
  }
  const parsed = Date.parse(text);
  if (Number.isFinite(parsed)) return parsed;
  // A space-separated stamp (`2026-11-24 09:31:51`) parses as NaN in some engines; retry with a T.
  const alt = Date.parse(text.replace(' ', 'T'));
  return Number.isFinite(alt) ? alt : 0;
};

/* The clock in the column: "Nov 30, 2026 22:14" - month names are a fixed ASCII table so the
   screen reads the same on every machine, no matter what locale the webview carries. */
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
function dateTimeLabel(ms) {
  if (!(ms > 0)) return 'unknown';
  const d = new Date(ms);
  if (Number.isNaN(d.getTime())) return 'unknown';
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  return `${MONTHS[d.getMonth()]} ${d.getDate()}, ${d.getFullYear()} ${hh}:${mm}`;
}

const countLabel = (n) => `${n} ${n === 1 ? 'chat' : 'chats'}`;

const tokensLabel = (row) => {
  const n = num(obj(row).tokenCount, 0);
  return n > 0 ? String(n) : '-';
};

/* One small glass sheet where a blocking dialog would be: an input (optional) and two doors.
   Enter answers, Escape cancels, a click outside cancels. Resolves the text, or null when the
   person walked away - the same contract native.js keeps with the dialogs it captured. */
function askSheet({ heading, note = '', placeholder = '', initial = '', okLabel = 'Save', confirmOnly = false }) {
  return new Promise((resolve) => {
    const veil = el('div', 'unstrata-sheet-veil');
    const sheet = el('div', 'unstrata-sheet', { role: 'dialog', 'aria-modal': 'true', 'aria-label': heading });
    sheet.append(el('div', 'unstrata-sheet__heading', { text: heading }));
    if (note) sheet.append(el('div', 'unstrata-sheet__note', { text: note }));
    let input = null;
    if (!confirmOnly) {
      input = el('input', 'unstrata-sheet__input', { type: 'text', placeholder });
      input.value = initial;
      sheet.append(input);
    }
    const row = el('div', 'unstrata-sheet__row');
    const cancel = el('button', 'st-btn', { type: 'button', text: 'Cancel' });
    const ok = el('button', 'st-btn st-btn--primary', { type: 'button', text: okLabel });
    row.append(cancel, ok);
    sheet.append(row);
    const done = (value) => {
      document.removeEventListener('keydown', key, true);
      veil.remove();
      resolve(value);
    };
    cancel.addEventListener('click', () => done(null));
    ok.addEventListener('click', () => done(input ? input.value : ''));
    const key = (event) => {
      if (event.key === 'Escape') { event.preventDefault(); done(null); }
      if (event.key === 'Enter' && !event.isComposing) { event.preventDefault(); done(input ? input.value : ''); }
    };
    veil.addEventListener('pointerdown', (event) => { if (event.target === veil) done(null); });
    document.addEventListener('keydown', key, true);
    sheet.dataset.unstrataIgnore = 'true';
    veil.append(sheet);
    veil.dataset.unstrataIgnore = 'true';
    document.body.append(veil);
    if (input) { input.focus(); input.select(); }
    else ok.focus();
  });
}

/* ---- data --------------------------------------------------------------- */

let rows = [];
let declared = [];
let loadedOnce = false;

async function askData() {
  const listing = obj(await api.get('/api/sessions'));
  rows = arr(listing.sessions);
  try {
    const folder = obj(await api.get('/api/chat/folder'));
    declared = arr(folder.declared);
  } catch {
    /* The declared list is the folder rail's garnish when the chats already carry categories;
       a silent folder door never blanks the list. */
  }
  loadedOnce = true;
}

function categoryNames() {
  const names = new Set();
  for (const name of declared) {
    const clean = cleanCategoryName(str(name));
    if (clean) names.add(clean);
  }
  for (const row of rows) {
    const clean = cleanCategoryName(str(obj(row).category));
    if (clean) names.add(clean);
  }
  return [...names].sort((a, b) => a.localeCompare(b));
}

const UNFILED = '__unfiled__';

function visibleRows() {
  const needle = searchBox ? searchBox.value.trim().toLowerCase() : '';
  let list = rows.slice();
  if (category === UNFILED) list = list.filter((row) => !str(obj(row).category).trim());
  else if (category) list = list.filter((row) => str(obj(row).category) === category);
  if (needle) {
    list = list.filter((row) => {
      const hay = `${str(obj(row).title)} ${str(obj(row).category)} ${str(obj(row).model)}`.toLowerCase();
      if (hay.includes(needle)) return true;
      /* The words a chat actually holds, read from the transcript this window already keeps in
         memory: a search never touches the disk per keystroke, and a chat whose loaded body holds
         the words matches even when its title never said them. */
      const id = str(obj(row).id);
      if (!hasSessionBody(id)) return false;
      const body = sessionBody(id)
        .map((m) => str(obj(m).content))
        .join(' ')
        .toLowerCase();
      return body.includes(needle);
    });
  }
  const by = {
    updated: (a, b) => stampMs(b) - stampMs(a),
    name: (a, b) => str(obj(a).title).localeCompare(str(obj(b).title)),
    tokens: (a, b) => num(obj(b).tokenCount, 0) - num(obj(a).tokenCount, 0),
    messages: (a, b) => num(obj(b).messages, 0) - num(obj(a).messages, 0),
  }[sortKey] || ((a, b) => stampMs(b) - stampMs(a));
  return list.sort(by);
}

/* ---- row doors ----------------------------------------------------------- */

async function pinRow(row, pinned) {
  await setSessionPinned(str(obj(row).id), !pinned);
  await refresh();
}

async function renameRow(row) {
  const current = str(obj(row).title) || 'Untitled chat';
  const asked = await askSheet({ heading: 'Chat title', initial: current, okLabel: 'Rename' });
  if (asked === null) return;
  const title = asked.trim();
  if (!title) return;
  await api.patch(`/api/sessions/${encodeURIComponent(str(obj(row).id))}/title`, { title });
  await refresh();
}

async function moveRow(row) {
  const current = str(obj(row).category);
  const known = categoryNames();
  const asked = await askSheet({
    heading: 'Move to category',
    note: known.length ? `Known: ${known.join(', ')}. A new name creates the folder. Blank unfiles.` : 'A new name creates the folder. Blank unfiles the chat.',
    placeholder: current || 'Category name',
    initial: current,
    okLabel: 'Move',
  });
  if (asked === null) return;
  const name = cleanCategoryName(asked);
  if (name === null) {
    flashNote('A category is one plain name: no path separators, no control characters, at most 64 characters.');
    return;
  }
  await api.patch(`/api/sessions/${encodeURIComponent(str(obj(row).id))}/meta`, { category: name || null });
  if (name) { void api.post('/api/projects', { folder: name }).catch(() => {}); }
  await refresh();
}

async function deleteRow(row) {
  const title = str(obj(row).title) || 'Untitled chat';
  const sure = await askSheet({
    heading: `Delete "${title}"?`,
    note: 'The transcript file goes with it. This cannot be undone here.',
    okLabel: 'Delete',
    confirmOnly: true,
  });
  if (sure === null) return;
  await api.del(`/api/sessions/${encodeURIComponent(str(obj(row).id))}`);
  await refresh();
}

function openMenu(anchorNode, row) {
  document.querySelectorAll('.unstrata-chatmenu').forEach((node) => node.remove());
  const menu = el('div', 'unstrata-chatmenu', { role: 'menu' });
  menu.dataset.unstrataIgnore = 'true';
  const close = () => {
    menu.remove();
    document.removeEventListener('pointerdown', away, true);
    document.removeEventListener('keydown', key);
  };
  const away = (event) => { if (!menu.contains(event.target) && event.target !== anchorNode) close(); };
  const key = (event) => { if (event.key === 'Escape') close(); };
  const item = (label, glyph, run) => {
    const line = el('button', 'unstrata-chatmenu__item', { type: 'button', role: 'menuitem', title: label }, [sprite(glyph, 14), el('span', '', { text: label })]);
    line.addEventListener('click', () => {
      close();
      void Promise.resolve().then(run).catch(() => { void refresh(); });
    });
    menu.append(line);
  };
  const id = str(obj(row).id);
  const pinned = obj(row).pinned === true;
  item('Open', 'i-chat', () => { window.location.hash = `#/chat/${encodeURIComponent(id)}`; });
  item(pinned ? 'Unpin' : 'Pin', 'i-pin', () => pinRow(row, pinned));
  item('Rename', 'i-pencil', () => renameRow(row));
  item('Move to Category', 'i-folder', () => moveRow(row));
  item('Delete', 'i-trash', () => deleteRow(row));
  document.body.append(menu);
  const box = anchorNode.getBoundingClientRect();
  menu.style.left = `${Math.round(Math.max(8, Math.min(box.right - menu.offsetWidth, window.innerWidth - menu.offsetWidth - 8)))}px`;
  const menuH = menu.offsetHeight;
  let top = box.bottom + 4;
  if (top + menuH > window.innerHeight - 8) top = Math.max(8, box.top - menuH - 4);
  menu.style.top = `${Math.round(top)}px`;
  document.addEventListener('pointerdown', away, true);
  document.addEventListener('keydown', key);
}

/* The screen has no composer of its own, so a refused name says itself in a transient line
   under the toolbar - the same flash idea the composer note uses, painted here. */
let noteTimer = 0;
function flashNote(text) {
  if (!screen) return;
  let line = screen.querySelector('.history-screen__note');
  if (!line) {
    line = el('div', 'history-screen__note', { 'aria-live': 'polite' });
    screen.append(line);
  }
  line.textContent = text;
  if (noteTimer) clearTimeout(noteTimer);
  noteTimer = setTimeout(() => { line.textContent = ''; }, 6000);
}

/* ---- painting ------------------------------------------------------------ */

let screen = null;
let catsBox = null;
let tableBox = null;
let countNode = null;
let searchBox = null;
let sortSelect = null;
let category = '';
let sortKey = 'updated';

function buildScreen() {
  const body = el('div', 'main__body history-screen', { 'data-screen': 'history', hidden: 'true' });
  body.dataset.unstrataIgnore = 'true';
  /* The shared header bar owns the screen's name (the Stage 4A law: one title per screen), so this
     head carries only the folder door and sits at the right edge above the folder rail. */
  const head = el('div', 'history-screen__head');
  const newCat = el('button', 'history-screen__newcat', { type: 'button', title: 'New category' }, [sprite('i-folder-plus', 14), el('span', '', { text: 'New category' })]);
  newCat.addEventListener('click', () => {
    void (async () => {
      const asked = await askSheet({ heading: 'New category', placeholder: 'Folder name', okLabel: 'Create' });
      if (asked === null) return;
      const name = cleanCategoryName(asked);
      if (name === null) { flashNote('A category is one plain name: no path separators, no control characters, at most 64 characters.'); return; }
      if (!name) return;
      const answer = await api.post('/api/projects', { folder: name }).catch((err) => ({
        ok: false,
        error: String(err && err.message ? err.message : err),
      }));
      if (!answer || answer.ok !== true) {
        flashNote(`The folder was not created: ${answer?.error || 'the host refused this change.'}`);
        return;
      }
      category = name;
      await refresh();
    })();
  });
  head.append(newCat);
  body.append(head);

  const grid = el('div', 'history-screen__grid');

  catsBox = el('nav', 'history-cats', { 'aria-label': 'Chat categories' });
  grid.append(catsBox);

  const main = el('section', 'history-main');
  const toolbar = el('div', 'history-toolbar');
  const searchWrap = el('label', 'history-search');
  searchWrap.append(sprite('i-search', 14));
  searchBox = el('input', 'history-search__input', { type: 'search', placeholder: 'Search chats by name, category, model or words', 'aria-label': 'Search chats' });
  /* Wave 9: the filter is debounced at 150 ms - a burst of keystrokes repaints once, not once per
     key - and Escape clears the field and restores the whole list in one move. */
  let searchDebounce = 0;
  searchBox.addEventListener('input', () => {
    window.clearTimeout(searchDebounce);
    searchDebounce = window.setTimeout(() => paintRows(), 150);
  });
  searchBox.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && searchBox.value) {
      event.preventDefault();
      event.stopPropagation();
      searchBox.value = '';
      window.clearTimeout(searchDebounce);
      paintRows();
    }
  });
  searchWrap.append(searchBox);
  toolbar.append(searchWrap);
  sortSelect = el('select', 'history-sort', { 'aria-label': 'Sort chats' });
  for (const [value, label] of [['updated', 'Last updated'], ['name', 'Name'], ['tokens', 'Tokens'], ['messages', 'Turns']]) {
    sortSelect.append(el('option', '', { value, text: label }));
  }
  sortSelect.value = sortKey;
  sortSelect.addEventListener('change', () => { sortKey = sortSelect.value || 'updated'; paintRows(); });
  toolbar.append(sortSelect);
  /* Deep-hardening Stage 6: the import door beside the sort select. A picked JSON transcript rides
     the host's validated import under a fresh collision-safe id, and a success repaints this list. */
  const importBtn = el('button', 'history-import', { type: 'button', title: 'Import chat JSON', 'aria-label': 'Import chat JSON', 'data-testid': 'history-import-btn' }, [sprite('i-folder-plus', 14), el('span', '', { text: 'Import' })]);
  importBtn.addEventListener('click', () => {
    importSessionPrompt(() => { void refresh(); });
  });
  toolbar.append(importBtn);
  countNode = el('span', 'history-count');
  toolbar.append(countNode);
  main.append(toolbar);

  tableBox = el('div', 'history-table', { role: 'table', 'aria-label': 'Saved chats' });
  const headRow = el('div', 'history-thead', { role: 'row' });
  for (const [cls, label] of [
    ['history-cell--title', 'Chat'],
    ['history-cell--cat', 'Category'],
    ['history-cell--model', 'Model'],
    ['history-cell--num', 'Turns'],
    ['history-cell--num', 'Tokens'],
    ['history-cell--when', 'Last updated'],
    ['history-cell--more', ''],
  ]) {
    headRow.append(el('span', `history-cell ${cls}`, { role: 'columnheader', text: label }));
  }
  tableBox.append(headRow);
  main.append(tableBox);
  grid.append(main);
  body.append(grid);
  return body;
}

/* Stage 9.7b: the shelf is rebuilt only when what it would show actually moved - the selection, the
   totals, the names, the counts. Every History visit refreshes through here, and an ungated rebuild
   re-attached a click listener to every category line even when the shelf had not changed. */
let catsSig = '';

function paintCats() {
  const total = rows.length;
  const unfiled = rows.filter((row) => !str(obj(row).category).trim()).length;
  const counts = new Map();
  for (const row of rows) {
    const name = cleanCategoryName(str(obj(row).category));
    if (name) counts.set(name, (counts.get(name) || 0) + 1);
  }
  const names = categoryNames();
  const sig = [category, total, unfiled, names.map((n) => `${n}:${counts.get(n) || 0}`).join(',')].join('|');
  if (sig === catsSig) return;
  catsSig = sig;
  catsBox.textContent = '';
  const cat = (id, label, count) => {
    const line = el('button', 'history-cat', { type: 'button', 'aria-pressed': category === id ? 'true' : 'false', title: label });
    line.append(el('span', 'history-cat__name', { text: label }));
    line.append(el('span', 'history-cat__count', { text: String(count) }));
    line.addEventListener('click', () => { category = id; paintAll(); });
    catsBox.append(line);
  };
  cat('', 'All chats', total);
  cat(UNFILED, 'Unfiled', unfiled);
  for (const name of names) {
    cat(name, name, counts.get(name) || 0);
  }
}

/* Stage 9.7b: the same gate as the category shelf - the table is rebuilt only when the filter or the
   rows it would show actually moved. Every row carries three listeners, and an ungated rebuild on
   every visit was the largest per-visit climb the audit measured. */
let rowsSig = '';

function paintRows() {
  const list = visibleRows();
  const needle = searchBox ? searchBox.value.trim().toLowerCase() : '';
  const rowSig = (row) => {
    const record = obj(row);
    return `${str(record.id)}:${str(record.title)}:${record.pinned === true ? 1 : 0}:${num(record.messages, 0)}:${tokensLabel(row)}:${stampMs(row)}:${str(record.category)}:${str(record.model)}`;
  };
  const sig = [needle, category, loadedOnce ? 1 : 0, list.length, list.map(rowSig).join(',')].join('|');
  if (sig === rowsSig) return;
  rowsSig = sig;
  tableBox.textContent = '';
  const headRow = el('div', 'history-thead', { role: 'row' });
  for (const [cls, label] of [
    ['history-cell--title', 'Chat'],
    ['history-cell--cat', 'Category'],
    ['history-cell--model', 'Model'],
    ['history-cell--num', 'Turns'],
    ['history-cell--num', 'Tokens'],
    ['history-cell--when', 'Last updated'],
    ['history-cell--more', ''],
  ]) {
    headRow.append(el('span', `history-cell ${cls}`, { role: 'columnheader', text: label }));
  }
  tableBox.append(headRow);
  if (countNode) countNode.textContent = countLabel(list.length);
  if (!list.length) {
    tableBox.append(el('div', 'history-empty', { text: loadedOnce ? 'No chats match this search or category.' : 'No saved chats yet.' }));
    return;
  }
  for (const row of list) {
    const id = str(obj(row).id);
    const title = str(obj(row).title) || 'Untitled chat';
    const pinned = obj(row).pinned === true;
    const ms = stampMs(row);
    const line = el('div', 'history-row', { role: 'row', tabindex: '0', 'data-chat': id, 'aria-label': title });
    const titleCell = el('span', 'history-cell history-cell--title', { role: 'cell' });
    if (pinned) titleCell.append(el('span', 'history-row__pin', { title: 'Pinned', 'aria-label': 'Pinned' }, [sprite('i-pin', 12)]));
    titleCell.append(el('span', 'history-row__name', { text: title }));
    line.append(titleCell);
    line.append(el('span', 'history-cell history-cell--cat', { role: 'cell', text: str(obj(row).category) || 'Unfiled' }));
    line.append(el('span', 'history-cell history-cell--model', { role: 'cell', text: str(obj(row).model) || '-' }));
    line.append(el('span', 'history-cell history-cell--num', { role: 'cell', text: String(num(obj(row).messages, 0)) }));
    line.append(el('span', 'history-cell history-cell--num', { role: 'cell', text: tokensLabel(row) }));
    const when = el('span', 'history-cell history-cell--when', { role: 'cell' });
    when.append(el('span', 'history-row__ago', { text: ms > 0 ? agoLabel(ms) : 'unknown' }));
    when.append(el('span', 'history-row__stamp', { text: dateTimeLabel(ms) }));
    line.append(when);
    const moreCell = el('span', 'history-cell history-cell--more', { role: 'cell' });
    const more = el('button', 'history-row__more', { type: 'button', title: `Actions for ${title}`, 'aria-label': `More actions for ${title}`, 'aria-haspopup': 'menu' }, [sprite('i-ellipsis', 14)]);
    more.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      openMenu(more, row);
    });
    moreCell.append(more);
    line.append(moreCell);
    const open = () => { window.location.hash = `#/chat/${encodeURIComponent(id)}`; };
    line.addEventListener('click', open);
    line.addEventListener('keydown', (event) => {
      if (event.key === 'Enter') { event.preventDefault(); open(); }
    });
    tableBox.append(line);
  }
}

function paintAll() {
  if (!screen) return;
  paintCats();
  paintRows();
}

async function refresh() {
  try {
    await askData();
  } catch {
    /* The list keeps the last answer it painted; a silent host must not blank a screen. */
  }
  paintAll();
  /* The rail lists the same chats - ask the coordinator to repaint its rows. */
  document.dispatchEvent(new CustomEvent('unstrata-sessions-changed'));
}

/* ---- mounting ------------------------------------------------------------- */

/* Block 3: the sidebar's lower menu carried a second "History" door - a nav tile that jumped to the
   same chat history the HISTORY list at the top of the sidebar already shows. It was one control
   painted twice, so the tile is gone. The #/history screen itself stays: this module still mounts it,
   and it remains reachable by its route (the command palette and any direct link), but the sidebar
   no longer repeats the top list as a bottom tile. */

let mounted = false;
let tries = 0;
function mount() {
  if (mounted) return;
  const main = document.querySelector('.app > .main');
  if (!main) {
    /* The coordinator assembles the shell on its own module pass; if this module is first in
       line, one animation frame is all the gap can be. A screen that never appears is worse
       than one frame late, but a mount into a missing shell would silently drop the door. */
    if (tries++ < 60) requestAnimationFrame(mount);
    return;
  }
  mounted = true;
  screen = buildScreen();
  main.append(screen);
  /* The shell painted its one-screen-at-a-time pass before this body existed, and the boot flow
     still lands on this body's `hidden` a beat after this module evaluates. The screen's own
     visibility is this module's fact, so it asserts it: at mount, for the next few frames while
     the boot settles, on every hash change, and when the view choices arrive. The hash is the
     whole truth - the same one the route loop reads. */
  const syncVisible = () => {
    screen.hidden = !(/^#\/history/i.test(str(window.location.hash)));
  };
  syncVisible();
  requestAnimationFrame(syncVisible);
  requestAnimationFrame(() => requestAnimationFrame(syncVisible));
  window.addEventListener('hashchange', () => {
    syncVisible();
    if (/^#\/history/i.test(str(window.location.hash))) void refresh();
  });
  document.addEventListener('unstrata-prefs', () => { syncVisible(); if (screen && !screen.hidden) void refresh(); });
  void refresh();
}

mount();
