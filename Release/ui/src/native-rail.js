/* native-rail.js - Stage 3A: the chat rail (pins, rows, the row menu, categories) and the rail gauges. Split out of native.js without behavior changes. */

import { abortRun, dropRunner } from './agent-runner.js';
import { agoLabel } from './monitor.js';
import { api } from './api-client.js';
import { arr, inspector, num, obj, str } from './state.js';
import { el, plate, sprite } from './native-frame.js';
import { exportSessionFile, importSessionPrompt } from './chat-transfer.js';
import { history } from './native-monitor.js';
import { loadSessions, sessionPinned, sessionRows, setSessionPinned } from './sessions.js';
import { route, ROUTES } from './native.js';
import { openTuningModal } from './modal.js';
import { schedule } from './scheduler.js';
import { flashComposerNote } from './dom.js';
import { setPanelHz } from './pacing.js';
import { store } from './native-chat.js';

const RAIL_LIMIT = 12;

/* The rail's chat rows are painted here, from the headers ./src/sessions.js holds. A rail built before
   the host answered would list chats this window has never seen, so every repaint happens after an
   answer lands: boot, open, save, rename. */
async function togglePin(id, pinned) {
  const answer = await setSessionPinned(id, !pinned);
  if (answer && answer.pending) {
    flashComposerNote('The pin will be written with the first save of this chat.');
  } else if (!answer || answer.ok !== true) {
    flashComposerNote(`The chat header was not updated: ${answer?.error || 'the host refused this change.'}`);
  }
  paintChatRail();
}

/* One row: the outline dialog glyph, the title, and the one door at the end of the line. Step 6
   (2026-11-30): the inline pin glyph is gone - a second glyph per row read as clutter and half
   the point of the pin was discoverable only by hover. Pin, Rename, Move to Category, Branch and
   Delete all live in the `...` menu now, and the door stays visible rather than waiting for the
   pointer. The menu click stops before it reaches the row, so acting on a chat never opens it. */
/* The row's last-update stamp in milliseconds, in every shape the host has ever answered it: a
   number, an ISO string, or a bare epoch (the History screen's own reader accepts the same three,
   including seconds). Zero when none parse - and a zero stamp paints no hint at all. */
function chatStampOf(row) {
  const raw = obj(row).updatedAt;
  if (typeof raw === 'number' && Number.isFinite(raw)) return raw;
  const text = str(raw);
  if (!text) return 0;
  if (/^\d+$/.test(text)) {
    const n = Number(text);
    /* Ten digits are seconds, thirteen are milliseconds; both are honest epoch figures. */
    return text.length <= 10 ? n * 1000 : n;
  }
  const parsed = Date.parse(text);
  return Number.isFinite(parsed) ? parsed : 0;
}

function chatRow(row, pinned) {
  const id = str(obj(row).id);
  const title = str(obj(row).title) || 'Untitled chat';
  const item = el('button', 'nav__chat', { type: 'button', 'data-chat': id, 'aria-label': title });
  item.append(el('span', 'nav__chat__icon', {}, [sprite('i-chat', 16)]));
  item.append(el('span', 'nav__chat__title', { text: title }));
  /* The relative time beside the title. Chats named "1" or "3" - a name a person types in a hurry
     - are the same line otherwise; the stamp is what tells them apart, and the same `agoLabel` the
     recent-chats popover already reads, so the two lists can never disagree about "yesterday". */
  const stamp = chatStampOf(row);
  if (stamp > 0) {
    const when = el('span', 'nav__chat__when', { text: agoLabel(stamp) });
    when.title = title;
    item.append(when);
  }
  const more = el('button', 'nav__chat__more', {
    type: 'button',
    title: 'Pin, rename, move, branch or delete this chat',
    'aria-label': `More actions for ${title}`,
    'aria-haspopup': 'menu',
  }, [sprite('i-ellipsis', 14)]);
  more.addEventListener('click', (event) => {
    event.preventDefault();
    event.stopPropagation();
    openRowMenu(more, id, title, pinned);
  });
  item.append(more);
  item.dataset.active = id === str(store.activeId) ? 'true' : 'false';
  return item;
}

/* The row menu. Step 6 (2026-11-30) settled its doors: Pin/Unpin, Rename, Move to Category, Branch,
    Delete. The old `Copy` line became `Branch`: the copy opens in place under a "(branch)" name, so
    the transcript this window holds forks from the moment it was last saved - which is what a person
    reaching for "branch" means - and one name for that action beats two glyphs offering the same
    thing. The category travels with the branch: a chat filed under Research branches under Research. */
async function branchChat(id) {
  const session = obj(await api.get(`/api/sessions/${encodeURIComponent(id)}`));
  const header = obj(session.header);
  const messages = arr(session.messages)
    .map((row) => ({ role: str(row.role), content: str(row.content) }))
    .filter((row) => row.role && row.content);
  const copyId = `s_${Math.random().toString(36).slice(2, 14)}`;
  const title = `${str(header.title) || 'Untitled chat'} (branch)`;
  const category = str(obj(session.meta).category);
  await api.post('/api/sessions/save', { id: copyId, title, messages, category: category || null });
  store.activeId = copyId;
  await loadSessions(copyId).catch(() => {});
  paintChatRail();
  flashComposerNote(`Branched as "${title}".`);
}

/* A category is the chat's own record - the header meta field, one plain name. The picker offers
   every category the chats on disk already carry plus the folders this release declared, so the
   person moves chats between names that exist and a new type-in creates the folder as it files.
   The name law is the host's own: no separators, no control characters, at most 64 characters - a
   name that could escape the index is refused here as well as at the door. */
function cleanCategoryName(text) {
  const name = String(text || '').trim();
  if (!name) return '';
  if (name.length > 64 || name.includes('/') || name.includes('\\') || [...name].some((c) => c < ' ')) {
    return null;
  }
  return name;
}

async function knownCategories() {
  const names = new Set();
  for (const row of sessionRows()) {
    const name = cleanCategoryName(str(obj(row).category));
    if (name) names.add(name);
  }
  try {
    const answer = obj(await api.get('/api/chat/folder'));
    for (const declared of arr(answer.declared)) {
      const name = cleanCategoryName(str(declared));
      if (name) names.add(name);
    }
  } catch {
    /* The folder index is the picker's garnish, not its floor: the chat's own categories are enough. */
  }
  return [...names].sort((a, b) => a.localeCompare(b));
}

async function moveToCategory(id, title) {
  const known = await knownCategories();
  const input = el('input', 'st-field', { type: 'text', value: '', 'aria-label': 'Category name' });
  const note = el('p', 'st-ws-note', { text: `Known: ${known.length ? known.join(', ') : 'none yet'}. Blank unfiles it.` });
  openTuningModal({
    id: 'chat-category',
    title: `Move "${title}"`,
    sections: [input, note],
    primaryLabel: 'Move',
    secondaryLabel: 'Cancel',
    onPrimary: (shell) => {
      const name = cleanCategoryName(input.value);
      if (name === null) {
        note.textContent = 'A category is one plain name: no path separators, no control characters, at most 64 characters. Nothing was changed.';
        return;
      }
      shell.close('move');
      void updateCategory(id, name);
    },
    onSecondary: (shell) => shell.close('cancel'),
  });
  input.focus();
}

async function updateCategory(id, name) {
  await api.patch(`/api/sessions/${encodeURIComponent(id)}/meta`, { category: name || null });
  /* A type-in name is a folder from the moment it files its first chat: declaring it keeps it in
     the picker even after the chat moves out again. The declaration is the projects index's own
     door; a refusal there never undoes the chat's filed header. */
  if (name) { void api.post('/api/projects', { folder: name }).catch(() => {}); }
  await loadSessions(str(store.activeId)).catch(() => {});
  paintChatRail();
  flashComposerNote(name ? `Filed under "${name}".` : 'The chat is unfiled again.');
}

function renameChat(id, current) {
  const input = el('input', 'st-field', { type: 'text', value: current, 'aria-label': 'Chat title' });
  openTuningModal({
    id: 'chat-rename',
    title: 'Rename chat',
    sections: [input],
    primaryLabel: 'Rename',
    secondaryLabel: 'Cancel',
    onPrimary: (shell) => {
      const title = input.value.trim();
      if (!title) { flashComposerNote('A chat needs a title; nothing was changed.'); return; }
      shell.close('rename');
      void updateTitle(id, title);
    },
    onSecondary: (shell) => shell.close('cancel'),
  });
  input.focus();
}

async function updateTitle(id, title) {
  await api.patch(`/api/sessions/${encodeURIComponent(id)}/title`, { title });
  await loadSessions(str(store.activeId)).catch(() => {});
  paintChatRail();
}

function deleteChat(id, title) {
  openTuningModal({
    id: 'chat-delete',
    title: 'Delete chat?',
    sections: [el('p', 'st-ws-note', { text: `Delete "${title}"? Its file goes with it.` })],
    primaryLabel: 'Delete chat',
    secondaryLabel: 'Cancel',
    onPrimary: (shell) => {
      shell.close('delete');
      void removeChat(id);
    },
    onSecondary: (shell) => shell.close('cancel'),
  });
}

async function removeChat(id) {
  /* A chat that goes away takes its run record with it. The record holds a read ledger, a file-hash
     history and an AbortController, and nothing else would ever free them; a run still working here is
     stopped first so it cannot paint a frame into a transcript that no longer exists. */
  abortRun(str(id), 'the chat was deleted');
  dropRunner(str(id));
  await api.del(`/api/sessions/${encodeURIComponent(id)}`);
  await loadSessions(str(store.activeId)).catch(() => {});
  paintChatRail();
}

/* The menu is one small sheet anchored under the door that opened it, closing on the same rules the other
   sheets use: a click outside, Escape, or choosing an item. It is built outside the row because a row is
   torn down whenever the host answers, and a menu inside it would vanish mid-click. */
function openRowMenu(anchor, id, title, pinned) {
  document.querySelectorAll('.unstrata-chatmenu').forEach((node) => node.remove());
  const menu = el('div', 'unstrata-chatmenu', { role: 'menu' });
  const close = () => {
    menu.remove();
    document.removeEventListener('pointerdown', away, true);
    document.removeEventListener('keydown', key);
  };
  const away = (event) => { if (!menu.contains(event.target) && event.target !== anchor) { close(); } };
  const key = (event) => { if (event.key === 'Escape') { close(); } };
  const item = (label, glyph, run) => {
    const row = el('button', 'unstrata-chatmenu__item', { type: 'button', role: 'menuitem', title: label }, [sprite(glyph, 14), el('span', '', { text: label })]);
    /* Every door here starts async work. The promise used to be dropped (`void run()`), so a refusal
       left the rail painted as the menu had left it and the rejection vanished; the catch repaints from
       what the host actually holds. */
    row.addEventListener('click', () => {
      close();
      void Promise.resolve().then(run).catch(() => paintChatRail());
    });
    menu.append(row);
  };
  /* Step 6 law: the five doors, in the order a person reaches for them. */
  item(pinned ? 'Unpin' : 'Pin', 'i-pin', () => togglePin(id, pinned));
  item('Rename', 'i-pencil', () => renameChat(id, title));
  item('Move to Category', 'i-folder', () => moveToCategory(id, title));
  item('Branch', 'i-branch', () => branchChat(id));
  /* Deep-hardening Stage 6: the transfer doors. The three export formats ride here because the row menu
     is the chat's own menu - the header door opens the same one - and the import door picks a JSON
     transcript into the store under a fresh collision-safe id. */
  item('Export Markdown', 'i-file', () => exportSessionFile(id, 'md'));
  item('Export JSON', 'i-file', () => exportSessionFile(id, 'json'));
  item('Export HTML', 'i-file', () => exportSessionFile(id, 'html'));
  item('Import JSON', 'i-folder-plus', () => importSessionPrompt(() => {
    void loadSessions(str(store.activeId)).catch(() => {});
    paintChatRail();
  }));
  item('Delete', 'i-trash', () => deleteChat(id, title));
  document.body.append(menu);
  const box = anchor.getBoundingClientRect();
  menu.style.left = `${Math.round(Math.max(8, Math.min(box.left, window.innerWidth - menu.offsetWidth - 8)))}px`;
  /* The same clamp the left edge gets, for the bottom: a menu opened near the foot of a short window
     flips above its anchor instead of running off the screen; if even that would not fit, it stops at
     the top margin. */
  const menuH = menu.offsetHeight;
  let menuTop = box.bottom + 4;
  if (menuTop + menuH > window.innerHeight - 8) menuTop = Math.max(8, box.top - menuH - 4);
  menu.style.top = `${Math.round(menuTop)}px`;
  document.addEventListener('pointerdown', away, true);
  document.addEventListener('keydown', key);
}

function railGroup(label, cls) {
  const group = el('div', 'nav__group ' + cls);
  group.append(el('div', 'nav__group__label', { text: label }));
  return group;
}

function paintChatRail() {
  const scroll = document.querySelector('.nav__scroll');
  if (!scroll) return;
  /* The rows live in containers this layer owns; the rail's other control (the collapsed-rail
     "Recent chats" button, mounted by ./src/sidebar.js) stays where it was put. `.nav__chats` keeps its
     name so that control still finds its anchor. */
  let pins = scroll.querySelector('.nav__pins');
  if (!pins) {
    pins = railGroup('Pinned', 'nav__pins');
    scroll.append(pins);
  }
  let box = scroll.querySelector('.nav__chats');
  if (!box) {
    box = railGroup('History', 'nav__chats');
    scroll.append(box);
  }
  pins.dataset.testid = 'sidebar-pinned';
  box.dataset.testid = 'sidebar-history';
  const rows = sessionRows().filter((row) => num(obj(row).messages) > 0);
  /* The session row/header is the only pin owner; History and the rail read the same state. */
  const ids = new Set(rows.filter((row) => sessionPinned(str(obj(row).id))).map((row) => str(obj(row).id)));
  /* QA sprint Pass 5: the chat this window holds open stays on the rail even when it falls past
     the cap. A deep link or a search result can open a chat the top-rows slice would otherwise
     hide, and then the highlight the person reads - the open chat's own row - vanished from the
     rail entirely. The open row steps in front of the capped list; the cap still holds for the
     rest, so the rail never grows past its shape. */
  const activeId = str(store.activeId);
  const ensureOpenVisible = (list) => {
    const capped = list.slice(0, RAIL_LIMIT);
    if (!activeId || capped.some((row) => str(obj(row).id) === activeId)) return capped;
    const openRow = list.find((row) => str(obj(row).id) === activeId);
    return openRow ? [openRow, ...capped] : capped;
  };
  const pinned = ensureOpenVisible(rows.filter((row) => ids.has(str(obj(row).id))));
  const history = ensureOpenVisible(rows.filter((row) => !ids.has(str(obj(row).id))));
  /* Stage 4A - the sidebar flicker fix. The rail used to clear both containers and rebuild every
     row on every call, and a tab navigation calls it through several paths in one tick - so the
     list visibly emptied and refilled between screens. The signature below names exactly what the
     rows would show (the open chat, then every row's identity, title, count and stamp); when it
     matches the last paint, the containers are left exactly as they stand and nothing is touched.
     The containers themselves stay mounted for the life of the window: they are created once,
     above, and only their children ever change. */
  const rowSig = (row) => {
    const record = obj(row);
    return `${str(record.id)}:${str(record.title)}:${num(record.messages)}:${str(record.updatedAt)}:${sessionPinned(str(record.id)) ? 1 : 0}`;
  };
  const signature = `${str(store.activeId)}|${pinned.map(rowSig).join(',')}|${history.map(rowSig).join(',')}`;
  if (signature === railSignature) return;
  railSignature = signature;
  const pinnedLabel = pins.querySelector('.nav__group__label');
  const historyLabel = box.querySelector('.nav__group__label');
  /* An empty shelf caption is noise: with no pinned chats the "Pinned" word sat alone above "History"
     and read as a broken section. The group container stays mounted (the `sidebar-pinned` anchor is a
     test contract), only its caption steps aside while the shelf is empty. */
  if (pinnedLabel) pinnedLabel.hidden = pinned.length === 0;
  pins.textContent = '';
  box.textContent = '';
  if (pinnedLabel) pins.append(pinnedLabel);
  if (historyLabel) box.append(historyLabel);
  /* Each group answers its own question. The History group keeps its own empty sentence, "No chats
     yet", under its label. The Pinned group no longer paints a "No pinned yet" placeholder: an empty
     shelf under a caption read as noise, and the group's own anchor (`sidebar-pinned`, on the
     container above) stays in the DOM whether or not anything is pinned. */
  for (const row of pinned) pins.append(chatRow(row, true));
  if (!history.length) emptyGroupLine(box, 'No chats yet');
  for (const row of history) box.append(chatRow(row, false));
}

/* The last row set the rail painted. One string, one owner: `paintChatRail` above. */
let railSignature = '';

/* The one line a chat group paints when it holds nothing: not a row, not a door, a sentence. */
function emptyGroupLine(group, text) {
  group.append(el('div', 'nav__chat nav__chat--empty', { text }));
}

/* ---- markup ------------------------------------------------------------- */

/* A nav door: the outline glyph and the word beside it, on one vertical axis. Only the doors that carry
   a route answer a screen; the theme door carries none and is wired by ./theme.js. */
function navItem(id, label, icon) {
  const item = el('button', 'nav__item', { type: 'button', 'data-route': id, 'aria-label': label, title: label });
  item.append(el('span', 'nav__item__icon', {}, [sprite(icon, 16)]));
  item.append(el('span', 'nav__item__label', { text: label }));
  return item;
}

/* The live plate at the foot of the sidebar: two thin bars, VRAM and RAM, each with its percentage at
   the right end. It is a reading, not a control - no click, no door - so it carries no role a pointer
   would claim. The bar is 4px tall and round at both ends; the fill is written as a percentage by the
   painter below, and a reading the host never answered stays "unmeasured" rather than an empty bar that
   reads as a zero. */
function gaugeRow(kind, label, value) {
  const row = el('div', 'nav__gauge__row', { 'data-gauge': kind });
  row.append(el('span', 'nav__gauge__label', { text: label }));
  const bar = el('div', 'nav__gauge__bar', {
    role: 'progressbar',
    'aria-valuemin': '0',
    'aria-valuemax': '100',
    'aria-valuenow': '0',
    'aria-label': `${label} usage`,
  });
  bar.append(el('span', 'nav__gauge__fill'));
  row.append(bar);
  row.append(el('span', 'nav__gauge__value', { text: value }));
  return row;
}

function railMarkup() {
  const nav = el('nav', 'nav', { 'aria-label': 'Main navigation', 'data-testid': 'rail-nav' });
  const top = el('div', 'nav__top');
  /* Phase UI-1: the brand row is the wordmark alone - a crisp "UnStrata" with no logo tile beside it.
     The circular mark was a duplicate of the name, and in the collapsed 54px strip it read as a stray
     icon. The word rides the nav axis only, and the strip stays clean. */
  top.append(el('div', 'nav__brand', {}, [
    el('span', 'nav__brand__mark', { text: 'UnStrata' }),
  ]));
  /* A translucent capsule, not a white brick: the glyph and the word sit on one hairline ring, and the
     sheet carries the glass so the capsule reads as part of the panel it lives in. */
  const newChat = el('button', 'nav-new', { type: 'button', 'aria-label': 'New chat', 'data-testid': 'new-chat-btn' }, [
    el('span', 'nav-new__icon', {}, [sprite('i-plus', 16)]),
    el('span', 'nav-new__label', { text: 'New chat' }),
  ]);
  top.append(newChat);
  /* The chat history is the working surface, so it rides directly under the capsule; the navigation
     axis - Models, Monitor, Skills, Tasks, Notes and App settings - sits below the history list,
     and the engine status closes the column. In the collapsed strip the history scroller folds away
     (CSS drops its stretch in rail mode), so the same order reads as one compact icon stack with
     no empty band between the tiles. */
  const scroll = el('div', 'nav__scroll');
  const bottom = el('div', 'nav__bottom');
  /* Step 6: `history` rides in ROUTES so the route door accepts `#/history`, but its nav item is
     built by ./history-view.js beside the screen it paints - this list builds the rest of the axis. */
  /* UI Overhaul 3: Tasks left the axis - it lives inside Notes now - so a route marked nav:false
     still resolves as a door but never paints as a primary item. Five clean items remain. */
  for (const route of ROUTES.filter((r) => r.id !== 'chat' && r.id !== 'history' && r.nav !== false)) {
    bottom.append(navItem(route.id, route.label, route.icon));
  }
  /* The palette door is gone from the rail: the appearance controls live in Settings -> Appearance
     ("Glass & Typography", "Glow & Ambient Silk") and nowhere else, so the sidebar carries no theme
     icon at any width. */
  const foot = el('div', 'nav__foot', { 'data-testid': 'sidebar-footer-meters' });
  const chip = el('div', 'enginechip', { tabindex: '0', role: 'button', 'aria-label': 'Engine and weights' });
  chip.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    event.preventDefault();
    event.stopPropagation();
    location.hash = '#/models';
  });
  chip.append(el('span', 'enginechip__title', { text: 'Engine stopped' }));
  chip.append(el('span', 'enginechip__sub', { text: 'No weights loaded' }));
  foot.append(chip);
  /* The plate sits under the engine status, but it is not the engine's: the bars carry what the sensor
     answers for this machine, loaded weights or not. Before the first answer arrives they say so in
     words rather than painting a zero that reads as a measurement. */
  const gauge = el('div', 'nav__gauge', { 'aria-label': 'Live hardware' });
  gauge.append(gaugeRow('gpu', 'VRAM', 'unmeasured'));
  gauge.append(gaugeRow('ram', 'RAM', 'unmeasured'));
  foot.append(gauge);
  nav.append(top, scroll, bottom, foot);
  return nav;
}

/* Block 3: the non-actionable "Engine stopped - a message will raise it" band above the composer is
   gone, with its painter. The sidebar engine chip still names the state, and the actionable banner
   above the composer is ./src/dom.js flashComposerNote - neither needs a second status plate. */

/* ---- the sidebar's live plate ----------------------------------------------
   `/api/hardware` answers with the machine's own memory, so the two bars are the host's numbers, never
   a guess: `gpus[0].vramPercent` for dedicated VRAM and `memory.usedPercent` for system RAM, each with
   the host's own percentage fallback behind it. The plate is furniture, so the job runs on every screen
   (routes null) at the same pace the rest of the rail keeps. */
/* The last reading each bar was given. The rail asks the host every two seconds, and most answers carry
   the same numbers as the one before them; a reading that did not move writes nothing - no inline
   width, no aria value, no text node - so the plate costs no layout and no mutation at all. */
const gaugePaint = new Map();
/* Block 3: the wattage and peak-load readings are gone. The plate is two clean bars now - VRAM and RAM -
   each filled to the host's own percentage and labelled with that percentage, nothing else. */

function writeGauge(kind, pct, text) {
  const row = document.querySelector(`.nav__gauge__row[data-gauge="${kind}"]`);
  if (!row) return;
  const fill = row.querySelector('.nav__gauge__fill');
  const bar = row.querySelector('.nav__gauge__bar');
  const value = row.querySelector('.nav__gauge__value');
  const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
  const width = `${clamped.toFixed(1)}%`;
  const now = String(Math.round(clamped));
  const key = `${width}|${now}|${text}`;
  if (gaugePaint.get(kind) === key && value && value.textContent === text) return;
  gaugePaint.set(kind, key);
  if (fill) fill.style.width = width;
  if (bar) bar.setAttribute('aria-valuenow', now);
  if (value && value.textContent !== text) value.textContent = text;
}

async function paintRailGauge() {
  const plate = document.querySelector('.nav__gauge');
  if (!plate) return null;
  const hw = obj(await api.get('/api/hardware'));
  /* Stage 5C: a transient miss must never repaint a known-good reading as "unmeasured". The updater
     and the Models screen can make one hardware probe slow or fail; when that happens the rail keeps
     the last honest numbers on screen instead of dropping to "unmeasured". Only a real answer - one
     that carries the machine's own gpus or memory block - repaints the gauges. */
  const answered = hw && hw.ok !== false && (Array.isArray(hw.gpus) || obj(hw.memory) && Object.keys(obj(hw.memory)).length > 0);
  if (!answered) return null;
  // The rail reads the hardware door on every screen, so this is where the panel's own refresh rate
  // enters the window: ./src/pacing.js keeps it, every animation reads it back, and the Monitor
  // prints it. A payload without the display block leaves the last honest reading in place.
  setPanelHz(obj(hw.display).refreshHzExact);
  /* Block 3: two clean bars and nothing else. The VRAM bar fills to the host's dedicated-VRAM
     percentage (its throttled nvidia-smi probe, with the NVML path behind it) and reads "VRAM N%";
     the RAM bar fills to the host's system-RAM percentage and reads "RAM N%". No wattage, no peak,
     no utilisation share - the noisy text that used to sit beside the bars is gone. A reading the host
     never answered stays "unmeasured" rather than becoming a zero that reads as a measurement. */
  const gpu = obj(arr(hw.gpus)[0] || {});
  const mem = obj(gpu.memory);
  const hostVramPct = Number(gpu.vramPercent);
  const usedGb = Number(mem.usedGb);
  const totalGb = Number(mem.totalGb);
  let vramPct = Number.isFinite(hostVramPct) && hostVramPct >= 0 ? hostVramPct : null;
  if (vramPct === null && Number.isFinite(usedGb) && Number.isFinite(totalGb) && totalGb > 0) {
    vramPct = (usedGb / totalGb) * 100;
  }
  /* Block 5: the value span carries the percentage alone. The row's left label already names the
     bar ("VRAM" / "RAM"), so printing the name again beside the number read "VRAM VRAM 41%". */
  writeGauge('gpu', vramPct === null ? 0 : vramPct, vramPct === null ? 'unmeasured' : `${Math.round(vramPct)}%`);
  const memory = obj(hw.memory);
  const hostRamPct = Number(memory.usedPercent);
  const ramTotal = Number(memory.totalGb);
  const ramUsed = Number(memory.usedGb);
  let ramPct = Number.isFinite(hostRamPct) && hostRamPct >= 0 ? hostRamPct : null;
  if (ramPct === null && Number.isFinite(ramTotal) && ramTotal > 0 && Number.isFinite(ramUsed)) {
    ramPct = (ramUsed / ramTotal) * 100;
  }
  writeGauge('ram', ramPct === null ? 0 : ramPct, ramPct === null ? 'unmeasured' : `${Math.round(ramPct)}%`);
  return true;
}

schedule('railgauge', () => paintRailGauge(), 2000, null);

export { cleanCategoryName, paintChatRail, railMarkup };
