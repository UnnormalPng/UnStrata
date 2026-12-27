/* Global search: one frosted sheet over the window for chats, notes, skills and settings.

   Why it exists: the header magnifier used to open a plate that searched ONE thing - the session files -
   and the settings doors, the skills and the notes could only be reached by walking the rail for them.
   One field answers all four.

   The transcript is never pulled into this window to be searched. The host owns the sessions folder and
   the vault folder, and it already answers two search doors:
   - `POST /api/search { q, scope: "deep", max }` scans the host's history index and its code roots in
     parallel, inside the host, and answers with `chatMatches` (session, title, line, text);
   - `POST /api/vault/search { query, context_lines, max_matches }` scans the notes and caps its answer.
   Asking those doors keeps the JSONL bodies on disk: a window that searched its own copy would hold every
   chat in the JS heap for as long as it stayed open. The `catalog` scope is deliberately NOT used here -
   it is the workspace file walk, and that walk excludes `*.jsonl` by design.

   Skills and settings are the opposite case. They are two short lists the window already keeps - the
   skills arrive once from `GET /api/skills` (the door answers the list itself), the settings doors are
   five fixed names - so they are filtered here, in memory, per keystroke. Sending either to the host
   would be a request to search a list this layer is holding anyway.

   One sheet, built on the first ask and reused for every one after it. Nothing is rebuilt per keystroke:
   only the result rows are repainted, and the paint is capped, so thirty opens leave the same node count
   the first one did. The debounce is a single timer that is cleared before it is re-armed, and a sequence
   number drops an answer whose query has already been typed past. */
import { api } from './api-client.js';
import { mount, spriteIcon } from './dom.js';
import { closeEveryDrawer } from './monitor.js';
import { claimChord, registerEscapeOwner } from './shortcuts.js';
import { arr, obj, str } from './state.js';
import { sessionTitle } from './sessions.js';
import { chooseNote, vaultSearch } from './vault.js';
import { filterActions } from './command-palette.js';

/* A keystroke asks for nothing. The ask runs when the field has been quiet for this long, which is what
   keeps a burst of typing to one scan of the sessions folder instead of one per character. */
const DEBOUNCE_MS = 200;
/* Rows per group. The host may answer 200 chat rows and 12 note rows; a sheet that painted all of them
   would be a list nobody scrolls. The rest is counted and named, never hidden silently. */
const GROUP_CAP = 8;
const SNIPPET_MAX = 160;
/* What to ask the deep door for. The host clamps this to 200 and splits the budget between the history
   and the code roots; the sheet then folds the history rows per chat and paints eight, so 60 is already
   more than the plate can show and keeps one scan's payload small. */
const DEEP_ROWS = 60;

/* The settings doors, with the words a person is likeliest to type for them. Every tab here is one
   of the five tabs in ./src/native-settings.js (`SETTINGS_TABS`); no search result can point at a
   pane that the Settings screen does not build. Models and Storage live on their own screens and are
   deliberately not represented by a fake Settings tab. */
const SETTINGS_DOORS = [
  { tab: 'appearance', label: 'Appearance', words: 'theme glass blur glow wallpaper motion font typeface text size ink colour color clock format telemetry composer strip' },
  { tab: 'tools', label: 'Tools', words: 'permissions shell execute web search exa api key mcp tools' },
  { tab: 'updates', label: 'Updates', words: 'updates engine channel install release github version check' },
  { tab: 'audio', label: 'Audio', words: 'microphone speaker dictation voices volume cue sound video fps' },
  { tab: 'about', label: 'About', words: 'version build host license paths diagnostics' },
];

const overlayHost = () => document.body;
/* The sheet and its three parts. One node each, created on the first open. */
let sheet = null;
let field = null;
let list = null;
let note = null;
/* The debounce timer, the answer guard, and the one-in-flight rule for the session scan. */
let timer = 0;
let sequence = 0;
let scanning = false;
let staleAsk = false;
/* The rows on screen, in arrow-key order. Replaced whole by every paint, capped by GROUP_CAP per group,
   so this array cannot grow across opens. */
let rows = [];
/* The host's skill list, read once per window and kept because it is short: the Skills screen polls it
   every five seconds while it is on screen, and this sheet reads it only when a query needs it. */
let skillsCache = null;

/* A search row from the deep door is one message line, already clipped by the host. A row from another
   shape is a frame, and a frame whose tail was cut is not JSON, so its `content` is read with a scanner.
   A line that is neither is printed as it came. */
function snippetOf(raw) {
  const line = str(raw);
  let body = '';
  try {
    const frame = JSON.parse(line);
    body = str(obj(frame).content);
  } catch {
    const cut = /"content"\s*:\s*"((?:[^"\\]|\\.)*)/.exec(line);
    body = cut ? str(cut[1]) : '';
  }
  const clean = body.replace(/\\r/g, ' ').replace(/\\n/g, ' ').replace(/\\t/g, ' ')
    .replace(/\\"/g, '"').replace(/\s+/g, ' ').trim();
  const text = clean || line.replace(/\s+/g, ' ').trim();
  return text.length > SNIPPET_MAX ? `${text.slice(0, SNIPPET_MAX - 1)}...` : text;
}

function make(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text) node.textContent = text;
  return node;
}

function row(kind, glyph, title, sub, run) {
  const button = make('button', `unstrata-gsearch__row unstrata-gsearch__row--${kind}`);
  button.type = 'button';
  button.append(spriteIcon(glyph, 14));
  const words = make('span', 'unstrata-gsearch__words');
  words.append(make('span', 'unstrata-gsearch__title', title));
  if (sub) words.append(make('span', 'unstrata-gsearch__sub', sub));
  button.append(words);
  button.append(make('span', 'unstrata-gsearch__kind', kind));
  /* A row is a door, not a preview: the sheet shuts and the screen it names takes the window. What the
     click hands to `take` is the row's record, because `run` lives on the record and not on the node -
     handing it the button shut the sheet and moved the window nowhere. */
  const entry = { node: button, run };
  button.addEventListener('click', () => take(entry));
  rows.push(entry);
  return button;
}

/* Closing first, then moving: a sheet left open over the screen it just opened would hide the answer. */
function take(entry) {
  if (!entry) return;
  close();
  entry.run();
}

/* A group header, plus the rows under it. An empty group paints nothing at all: four headings three of
   which say "nothing" is a wall, not an answer. */
function group(host, title, items, build) {
  if (!items.length) return;
  host.append(make('div', 'unstrata-gsearch__group', title));
  const shown = items.slice(0, GROUP_CAP);
  for (const item of shown) host.append(build(item));
  if (items.length > shown.length) {
    host.append(make('div', 'unstrata-gsearch__more xs muted', `${items.length - shown.length} more`));
  }
}

/* ---- the four sources ----------------------------------------------------- */

/* Chats: the host's deep door. One request scans the RAM history index and the workspace files in
   parallel inside the host, and the transcript never enters this window. The `catalog`/workspace scope
   cannot answer this question - that walk excludes `*.jsonl` on purpose, because reading the app's own
   history back as source is a different job. Rows are folded per chat: twenty hits in one conversation
   are one place to go. */
async function chatRows(q) {
  const answer = await api.post('/api/search', { q, scope: 'deep', max: DEEP_ROWS });
  const body = obj(answer);
  /* `ok:false` arrives with a `note` naming the reason (a scan that could not run), and that sentence is
     the answer the status line owes the person - not "nothing holds this". */
  if (body.ok === false) return { rows: [], error: str(body.error || body.note), note: '' };
  const chats = new Map();
  for (const hit of arr(body.chatMatches)) {
    const record = obj(hit);
    const id = str(record.session);
    if (!id) continue;
    const held = chats.get(id);
    if (held) { held.hits += 1; continue; }
    chats.set(id, { id, title: str(record.title), hits: 1, snippet: snippetOf(record.text) });
  }
  const items = [...chats.values()].sort((a, b) => b.hits - a.hits);
  return { rows: items, error: '', note: str(body.note) };
}

/* Notes: the host's vault scan. `file` is the note with its .md tail; ./vault.js counts a note by the name
   without it, and stripping a tail that is not there changes nothing. */
async function noteRows(q) {
  const answer = obj(await vaultSearch(q));
  if (answer.ok === false || str(answer.status) === 'error') return { rows: [], error: str(answer.reason || answer.error), note: '' };
  const items = arr(answer.matches).map((hit) => {
    const record = obj(hit);
    return {
      category: str(record.category) || 'notes',
      name: str(record.file).replace(/\.md$/i, ''),
      snippet: snippetOf(record.text),
      line: str(record.line),
    };
  });
  return { rows: items, error: '', note: str(answer.note) };
}

/* Skills: one read of the host's list, then a local filter. A skill is chosen by name, description or
   trigger word, which is how the Skills screen names it on its own row. */
async function skillRows(q) {
  if (skillsCache === null) {
    /* The door answers with the list itself, not with an object holding it: the Skills screen reads the
       same array. A future answer that does wrap it is still read, so one shape change cannot silently
       turn this source into "no skills" forever - the cache would keep the empty answer for the window. */
    const answer = await api.get('/api/skills');
    const list = Array.isArray(answer) ? answer : arr(obj(answer).skills);
    skillsCache = answer && obj(answer).ok === false ? [] : list;
  }
  const needle = q.toLowerCase();
  return skillsCache.filter((skill) => {
    const record = obj(skill);
    const hay = `${str(record.name)} ${str(record.id)} ${str(record.description)} ${arr(record.triggers).map(str).join(' ')}`;
    return hay.toLowerCase().includes(needle);
  });
}

/* Settings: the local index. The match is a substring of the tab's name or of the words typed for it. */
function settingsRows(q) {
  const needle = q.toLowerCase();
  return SETTINGS_DOORS.filter((door) => `${door.label} ${door.words}`.toLowerCase().includes(needle));
}

/* ---- the paint ------------------------------------------------------------ */

function status(text) {
  if (note) note.textContent = text;
}

function go(hash) {
  window.location.hash = hash;
}

/* Deep-hardening Stage 5: the command mode of the sheet. The groups and entries come from the palette's
   own filter (./src/command-palette.js); this sheet only paints them with its own row builder, so the
   arrow keys, Enter and Escape keep answering exactly as they do for a search result. */
function actionMode(needle) {
  const groups = filterActions(needle);
  let total = 0;
  for (const group of groups) {
    list.append(make('div', 'unstrata-gsearch__group', group.name));
    for (const entry of group.entries) {
      list.append(row(group.name.toLowerCase(), entry.glyph || 'i-chat', entry.label, entry.words || '', entry.run));
      total += 1;
    }
  }
  if (total) status(`${total} command(s) and place(s).`);
  else if (needle) status(`Nothing matches "${needle}".`);
  else status('Type after the > to filter commands.');
  select(rows.length ? 0 : -1);
}

async function ask() {
  const q = str(field.value).trim();
  rows = [];
  list.textContent = '';
  /* Deep-hardening Stage 5: a leading ">" switches the sheet into command mode - the same vocabulary
     the Ctrl + P palette paints (./src/command-palette.js), filtered here by the same function, so one
     list answers both doors. The host is never asked: commands and the local lists are in memory. */
  if (q.startsWith('>')) {
    sequence += 1;
    actionMode(q.slice(1).trim());
    return;
  }
  if (q.length < 2) {
    sequence += 1;
    status('Two letters start the search. Type > for commands.');
    return;
  }
  const mine = ++sequence;
  status('Asking the host...');
  /* One scan at a time. A query that lands while an older scan is still on the wire sets `staleAsk` and
     the scan re-runs the moment it is free, so the sheet always shows the LAST thing typed without two
     disk walks running at once. */
  if (scanning) { staleAsk = true; return; }
  scanning = true;
  let chats = { rows: [], error: '', note: '' };
  let notes = { rows: [], error: '', note: '' };
  let skills = [];
  try {
    [chats, notes] = await Promise.all([chatRows(q), noteRows(q)]);
    if (mine !== sequence) return;
    skills = await skillRows(q);
    if (mine !== sequence) return;
  } finally {
    scanning = false;
    if (staleAsk) {
      staleAsk = false;
      void ask();
      return;
    }
  }
  const settings = settingsRows(q);
  const total = chats.rows.length + notes.rows.length + skills.length + settings.length;
  group(list, 'Chats', chats.rows, (item) => row('chat', 'i-chat',
    item.title || sessionTitle(item.id) || item.id,
    `${item.snippet || 'a line in this chat'} - ${item.hits} matching line(s)`,
    () => {
      /* The move goes through the layer that owns which chat is open (./src/native.js). A hash written
         here would be snapped back to the active chat by that same router a tick later, which reads like
         the sheet doing nothing. */
      if (typeof window.unstrataOpenChat === 'function') window.unstrataOpenChat(item.id);
      else go(`#/chat/${item.id}`);
    }));
  group(list, 'Notes', notes.rows, (item) => row('note', 'i-file',
    item.name || 'note',
    `${item.category}${item.line ? ` - line ${item.line}` : ''}${item.snippet ? ` - ${item.snippet}` : ''}`,
    () => {
      /* The choice lives in ./vault.js, which owns the note this window shows. The screen repaints from a
         hash change; when the Notes screen is already the screen on show there is no hash change to wait
         for, so the pick is announced to ./src/native.js directly. */
      chooseNote(item.category, item.name);
      if (/^#\/notes/i.test(window.location.hash || '')) {
        document.dispatchEvent(new CustomEvent('unstrata-vault-pick'));
      } else {
        go('#/notes');
      }
    }));
  group(list, 'Skills', skills, (item) => row('skill', 'i-skills',
    str(obj(item).name) || str(obj(item).id) || 'skill',
    str(obj(item).description) || 'on the Skills screen',
    () => go('#/skills')));
  group(list, 'Settings', settings, (item) => row('setting', 'i-settings',
    `${item.label} settings`, item.words.split(' ').slice(0, 6).join(', '),
    () => {
      /* The tab list belongs to the Settings screen, and its own click handler selects the tab and
         repaints the pane - the one way in that does not copy that screen's logic here. The route lands
         on the next hashchange, so the click waits for it unless the Settings screen is already up. */
      const tab = document.querySelector(`#settings-tab-${item.tab}`);
      const press = () => { if (tab && typeof tab.click === 'function') tab.click(); };
      if (document.documentElement.dataset.route === 'settings') press();
      else window.addEventListener('hashchange', press, { once: true });
      go('#/settings');
    }));
  const errors = [chats.error, notes.error].filter(Boolean);
  const hostNotes = [chats.note, notes.note].filter(Boolean);
  if (errors.length) status(`The host refused: ${errors.join(' / ')}`);
  else if (!total && hostNotes.length) status(hostNotes.join(' '));
  else if (!total) status(`Nothing holds "${q}".`);
  else status(`${total} match(es): ${[chats.rows.length ? 'chats' : '', notes.rows.length ? 'notes' : '',
    skills.length ? 'skills' : '', settings.length ? 'settings' : ''].filter(Boolean).join(', ')}.`);
  select(rows.length ? 0 : -1);
}

/* ---- the sheet ------------------------------------------------------------ */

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

function isOpen() {
  return !!sheet && sheet.dataset.open === 'true';
}

/* The thing the sheet took focus from. A closed sheet is `display: none`, so a focus left inside it lands
   on `<body>` and the keyboard stops reaching anything until the mouse is touched again. */
let cameFrom = null;

/* The header magnifier is a door, so it wears the door's own open state (`data-open`), which is the one
   recipe every header tile in this sheet already answers to. Ctrl + K opens the same sheet without going
   through the tile, so the flag is written here, by the thing that owns the state, rather than waiting for
   a header repaint that a modal open does not cause. */
function paintDoor(on) {
  const door = document.querySelector('.unstrata-tool-search');
  if (door) door.dataset.open = on ? 'true' : 'false';
}

function close() {
  if (!sheet) return;
  sheet.dataset.open = 'false';
  if (timer) { clearTimeout(timer); timer = 0; }
  /* An answer that is still on the wire has nowhere to paint, so the guard is retired with the sheet. */
  sequence += 1;
  delete document.documentElement.dataset.unstrataSearch;
  paintDoor(false);
  const back = cameFrom;
  cameFrom = null;
  if (back && typeof back.focus === 'function' && document.contains(back)) back.focus();
}

function open() {
  build();
  /* Already open: the sheet keeps what it shows. A second Ctrl + K is not a request to re-ask the host,
     so the status line is left alone rather than claiming a scan that no timer is running. */
  if (isOpen()) { field.focus(); field.select(); return; }
  cameFrom = document.activeElement;
  closeEveryPanel();
  sheet.dataset.open = 'true';
  document.documentElement.dataset.unstrataSearch = 'open';
  paintDoor(true);
  field.focus();
  field.select();
  status(str(field.value).trim().length >= 2 ? 'Asking the host...' : 'Two letters start the search.');
  /* A sheet reopened with a query still in the field asks again: the files behind that query may have
     changed while the sheet was shut, and an answer this window painted earlier is not a fact. */
  if (str(field.value).trim().length >= 2) {
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => { timer = 0; void ask(); }, DEBOUNCE_MS);
  }
}

/* The drawers close behind the sheet: the search plate, the log drawer and the run panel are surfaces
   under a modal, and leaving them open behind a scrim paints three glass layers for nothing. Their owner
   is ./src/monitor.js, so the close is asked for there rather than copied here. */
function closeEveryPanel() {
  closeEveryDrawer();
}

function build() {
  if (sheet) return sheet;
  sheet = make('div', 'unstrata-gsearch');
  sheet.dataset.open = 'false';
  sheet.setAttribute('role', 'dialog');
  sheet.setAttribute('aria-modal', 'true');
  sheet.setAttribute('aria-label', 'Global search');
  const plate = make('div', 'unstrata-gsearch__plate');
  const bar = make('div', 'unstrata-gsearch__bar');
  bar.append(spriteIcon('i-search', 15));
  field = make('input', 'unstrata-gsearch__input');
  field.type = 'search';
  field.placeholder = 'Search chats, notes, skills and settings';
  field.setAttribute('aria-label', 'Search everything');
  field.autocomplete = 'off';
  field.spellcheck = false;
  const quit = make('button', 'unstrata-gsearch__close');
  quit.type = 'button';
  quit.title = 'Close (Escape)';
  quit.setAttribute('aria-label', 'Close search');
  quit.append(spriteIcon('i-x', 14));
  quit.addEventListener('click', () => close());
  bar.append(field, quit);
  /* One listener for the field, and one timer for the whole sheet: a keystroke replaces the pending ask
     instead of stacking another. */
  field.addEventListener('input', () => {
    if (timer) clearTimeout(timer);
    timer = setTimeout(() => { timer = 0; void ask(); }, DEBOUNCE_MS);
  });
  /* The sheet is a descendant of <body>, so these keys are answered here before the chord registry sees
     them on the document. Escape closes the sheet and is not passed on; the arrows and Enter walk the
     rows. */
  plate.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      close();
      return;
    }
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      /* With nothing marked yet, Down lands on the first row and Up on the last; from a marked row each
         key steps and the ends wrap. */
      event.preventDefault();
      const at = rows.findIndex((entry) => entry.node.dataset.active === 'true');
      if (!rows.length) return;
      select(event.key === 'ArrowDown' ? (at < 0 ? 0 : at + 1) : (at < 0 ? rows.length - 1 : at - 1));
      return;
    }
    if (event.key === 'Enter' && event.target !== field) {
      const active = rows.find((entry) => entry.node.dataset.active === 'true');
      if (active) { event.preventDefault(); take(active); }
    }
  });
  /* Enter in the field goes to the first row, which is the row the arrows would land on. */
  field.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') return;
    const active = rows.find((entry) => entry.node.dataset.active === 'true') || rows[0];
    if (active) { event.preventDefault(); take(active); }
  });
  list = make('div', 'unstrata-gsearch__results');
  /* No list role here: the rows are buttons, and a `role=list` container whose children are not
     listitems is a promise the reader cannot keep. Each row announces itself as a button. */
  note = make('div', 'unstrata-gsearch__status xs muted');
  const foot = make('div', 'unstrata-gsearch__foot xs muted');
  foot.append(note);
  plate.append(bar, list, foot);
  sheet.append(plate);
  /* A click on the scrim - the plate is a child, so anything else is a click inside - is the same close
     as the x tile. */
  sheet.addEventListener('pointerdown', (event) => {
    if (event.target === sheet) close();
  });
  mount(sheet);
  const host = overlayHost();
  if (host) host.append(sheet);
  return sheet;
}

/* ---- the wiring ----------------------------------------------------------- */

/* The header magnifier. ./src/dom.js owns the tile and announces the ask; this file answers it, so the
   two modules never import each other for one door. Ctrl + K is the same door from the keyboard: the
   chord registry in ./src/shortcuts.js answers it, and Ctrl + F is left exactly as it was - the inline
   find over the chat on screen, which is a different question from "where is this phrase?". */
document.addEventListener('unstrata-global-search', () => open());
claimChord('search', { key: 'k' }, null, () => open());
registerEscapeOwner('global-search', isOpen, () => close());

/* The audit and the regression gate read this: a sheet that exists must be closeable, and a sheet that is
   open must report itself as open. */
window.unstrataGlobalSearch = {
  open,
  close,
  isOpen,
  /* The rows on screen right now, for a gate that has to count them: a fixed cap, never a growing list. */
  rowCount: () => rows.length,
  /* The skills list this window is holding, so a gate can see the cache is bounded by the host's answer. */
  skillsHeld: () => (skillsCache === null ? 0 : skillsCache.length),
  sheetMounted: () => !!sheet,
};

export { open as openGlobalSearch, close as closeGlobalSearch, isOpen as globalSearchOpen };
