import { anchor, grabEdge, layoutRect, layoutWidth, mount, railRoot, scheduleRefresh, spriteIcon, unanchor, zoomFactor } from './dom.js';
import { sessionRows } from './sessions.js';
import { agoLabel } from './monitor.js';
import { num, obj, str } from './state.js';
import { uiPref, writeUiPref } from './prefs.js';
import { claimChord, insideComposer } from './shortcuts.js';
/* The sidebar carries exactly one wordmark, and it belongs to the nav axis: ./src/native.js paints
   `.nav__brand__mark` with the word "UnStrata" above the glass New chat capsule. A logo disc mounted
   here on top of that word was a duplicate of the name, so this module builds no brand node at all. */

  /* Rail mode swaps the top of the 54px strip for one control: the expand button, which is the only way
     back to the full column. The chats tile that used to sit under it is gone - the reference strip
     carries the toggle and New chat on top and nothing else above the navigation, and a second chat
     glyph read as a stray icon. Recent chats stay reachable: hovering New chat opens the same menu
     (railChatsTrigger falls through to it), and expanding the column shows the HISTORY list. */
export function placeBrand() {
  placeRailExpand();
}

  /* ---------- Rail controls this layer owns ----------
     One node is built here and mounted into the frame's own slot: the expand button that takes the
     logo's place at the top of the 54px strip. It carries data-unstrata-ignore, so the observer skips
     it and the frame never claims or removes it. The icon is a stroked path, so it follows the theme's
     ink at any zoom. */
let railExpand = null;

  function railTopSlot() {
    const top = document.querySelector('.nav__top');
    if (top) return top;
    const nav = railRoot();
    return nav && nav.getBoundingClientRect().width > 0 ? nav : null;
  }

function placeRailExpand() {
    if (!railExpand) {
      railExpand = document.createElement('button');
      railExpand.className = 'unstrata-rail-expand';
      railExpand.type = 'button';
      railExpand.setAttribute('aria-label', 'Expand sidebar');
      railExpand.setAttribute('title', 'Expand sidebar');
      railExpand.appendChild(spriteIcon('i-rail-expand', 15));
      mount(railExpand);
      railExpand.addEventListener('click', (event) => {
        event.preventDefault();
        event.stopPropagation();
        expandSidebar();
      });
    }
    const slot = railTopSlot();
    if (!slot) { unanchor(railExpand); return null; }
    anchor(railExpand, railTopSlot, 'prepend');
    return railExpand;
  }

  /* The chats tile that used to be mounted here is retired (UI_ENGINE_CHECKLIST item 4.3): the strip's
     hover target for recent chats is New chat, which railChatsTrigger already falls back to. */

  /* The column's width and the rail flag are view choices the host stores (`sidebarWidth`, `railMode`
     in data\ui_prefs.json). The host accepts a width only inside the band this column can paint, so the
     reader trusts the answer and falls back to the default when nobody has dragged the handle yet. */
  const FULL_MIN = 150;
  const FULL_MAX = 340;
  const RAIL_SNAP = 120;
  /* Below this window width the full column cannot coexist with the chat column, so the strip takes
     over on its own: the same 54px rail a manual drag produces, with the expand button as the way back. */
  const VIEWPORT_RAIL_MAX = 900;
const RAIL_W = 54;
/* The reference mockup puts the rail at 160px of a 1024px window, so the default is written as that
   share of the window rather than as a fixed pixel figure: at 1024 the reference rail is 160px and at
   1600 it is 248px, and a single constant would make one of those two wrong. The share is clamped to
   the band this column can paint so the reading never collapses on a wide window. */
function referenceSidebarWidth() {
    /* The workstation drawing fixes the rail at 240px: one figure, not a share of the window, so the
       rail reads the same at 1024 and at 1920. The band above still clamps a width a person dragged. */
    return 240;
  }
  const storedSidebarWidth = () => {
    const raw = Number(uiPref('sidebarWidth'));
    return Number.isFinite(raw) && raw >= FULL_MIN && raw <= FULL_MAX ? Math.round(raw) : 0;
  };
  /* A stored rail flag is a choice about a NARROW window, not a life sentence. It used to seed the
     wanted width with 54px, and since writeSidebar derives the mode from that width, one old collapse
     kept the column at icons on a 1440px window that has room for the whole list - which is what the
     person saw and called crooked. The flag now only holds where the column genuinely cannot fit. */
  let railMode = uiPref('railMode') === true && window.innerWidth < VIEWPORT_RAIL_MAX;
  /* A width this column paints because the window is that wide is not the same fact as a width a
     person dragged. The pref is only ever written by a drag or an arrow key (persistSidebar), so
     holding one is the proof a person chose it, and only then does the column refuse to follow the
     window. */
  let sidebarPersonal = storedSidebarWidth() > 0;
  let sidebarWidth = sidebarPersonal ? storedSidebarWidth() : referenceSidebarWidth();
  /* The choices hydrate when the door answers, so a boot never posts its defaults over a width or a
     rail flag the host already holds. A narrow window still takes the strip over on its own. */
  document.addEventListener('unstrata-prefs', () => {
    railMode = uiPref('railMode') === true && window.innerWidth < VIEWPORT_RAIL_MAX;
    const stored = storedSidebarWidth();
    sidebarPersonal = stored > 0;
    sidebarWidth = stored > 0 ? stored : referenceSidebarWidth();
    wantedWidth = sidebarWidth;
    writeSidebar();
  });
  let wantedWidth = sidebarWidth;
  let sidebarFrame = 0;
  /* A drag or a key step writes the host only after the frame has painted, so the choice stored is the
     width and rail flag this column actually settled on - not a mid-drag figure the band refuses. */
  let persistPending = false;
  function schedulePersist() { persistPending = true; }
function writeSidebar() {
    sidebarFrame = 0;
    /* The rail threshold is its own number (RAIL_SNAP = 120), not FULL_MIN: dragging the column below
       120px snaps it to the 54px strip, and anywhere above 120px brings the full column back - which
       then clamps to the canonical 150..340 band. Using FULL_MIN here would snap at 150px and make the
       120..150 range unreachable. */
    railMode = wantedWidth < RAIL_SNAP || window.innerWidth < VIEWPORT_RAIL_MAX;
    const w = railMode ? RAIL_W : Math.round(Math.min(FULL_MAX, Math.max(FULL_MIN, wantedWidth)));
    sidebarWidth = w;
    document.documentElement.style.setProperty('--unstrata-nav-w', `${w}px`);
    document.documentElement.dataset.unstrataRail = railMode ? 'true' : 'false';
    if (persistPending) { persistPending = false; persistSidebar(); }
  }
/* Wave 4: the rail toggle the Ctrl+B chord answers. The column collapses to its 54px strip and
   back to the full list; the choice persists like any drag, so a reload paints it. */
let railToggleFn = null;
export function toggleSidebarRail() { if (railToggleFn) railToggleFn(); }

function applySidebarWidth(w) {
    wantedWidth = w;
    if (!sidebarFrame) sidebarFrame = requestAnimationFrame(writeSidebar);
  }
  railToggleFn = () => {
    const collapsed = railCollapsed();
    applySidebarWidth(collapsed ? FULL_MIN : RAIL_SNAP - 1);
    schedulePersist();
  };
  /* The chord is exclusive: the frame-era default list names Ctrl+B for the host app's own
     sidebar, and this build paints the only surface that answers it. A chord the person assigned
     in Settings -> Keyboard shortcuts still wins. */
  claimChord('sidebar-rail', { key: 'b' }, (event) => !insideComposer(event), () => toggleSidebarRail(), true);

  function persistSidebar() {
    /* The values written are the ones writeSidebar settled on: a width inside the band the host accepts,
       and the rail flag the painted column carries. Writing one is also the proof that a person chose
       it, which is what stops a later resize from moving the column out from under them. */
    sidebarPersonal = true;
    void writeUiPref('railMode', railMode);
    void writeUiPref('sidebarWidth', railMode ? sidebarWidth : Math.min(FULL_MAX, Math.max(FULL_MIN, sidebarWidth)));
  }
let sidebarHandle = null;
  function makeSidebarHandle() {
    if (sidebarHandle) { return sidebarHandle; }
    sidebarHandle = document.createElement('div');
    sidebarHandle.className = 'unstrata-resize';
    sidebarHandle.setAttribute('role', 'separator');
    sidebarHandle.setAttribute('aria-label', 'Sidebar width');
    sidebarHandle.setAttribute('aria-orientation', 'vertical');
    sidebarHandle.setAttribute('tabindex', '0');
    sidebarHandle.addEventListener('pointerdown', (event) => {
      event.preventDefault();
      /* The width is derived from where the pointer IS, in layout pixels, not from how far it has
         travelled: the edge lands under the cursor immediately, and a grab anywhere inside the 10px
         strip keeps its own offset instead of snapping the panel by up to 5px. The grab itself, the
         dragging flags, the capture and the listener pair are the shared part in ./src/dom.js, which
         the drawer edge beside the rail uses as well. */
      const nav = railRoot();
      const edge = nav ? layoutRect(nav).right : sidebarWidth;
      const grab = event.clientX / zoomFactor() - edge;
      grabEdge(sidebarHandle, event, (e) => {
        applySidebarWidth(e.clientX / zoomFactor() - grab);
        scheduleRefresh();
      }, () => {
        schedulePersist();
        scheduleRefresh();
      });
    });
    /* Keyboard resize: the arrows move the column by 16px and cross the rail threshold the same way a
       drag does, so the separator stays usable without a mouse. */
    sidebarHandle.addEventListener('keydown', (event) => {
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') { return; }
      event.preventDefault();
      const base = railMode ? RAIL_SNAP - 1 : sidebarWidth;
      applySidebarWidth(base + (event.key === 'ArrowRight' ? 16 : -16));
      schedulePersist();
      scheduleRefresh();
    });
    mount(sidebarHandle);
    /* The divider is mounted INSIDE the sidebar and pinned to its right edge by CSS
     (`.nav { position: relative }` + `.unstrata-resize { position: absolute; right: -5px; top: 0;
     bottom: 0; width: 10px }`). It stretches with the column because it is a child of the column,
     not because a measured height was written into a style attribute. */
    anchor(sidebarHandle, () => {
      const nav = railRoot();
      return nav && nav.getBoundingClientRect().width > 0 ? nav : null;
    });
    return sidebarHandle;
  }
export function placeSidebarHandle() {
    makeSidebarHandle();
    const nav = railRoot();
    /* The rail/full state lives on the root (`data-unstrata-rail`), not on the sidebar node: the frame
       replaces `.nav` when the screen swaps, and a flag written on a replaced node would be lost. */
  }
  /* A window that crosses the rail boundary must re-snap on its own. The attribute is the only state
     the CSS reads, so the resize handler rewrites it instead of measuring anything. */
  window.addEventListener('resize', () => {
    /* Item 3.2: the share the mockup means follows the window. A width nobody chose is not a choice to
       keep, so the full column takes the new window's share; a width a person dragged stays where they
       left it, and a strip is 54px at any width. */
    let reshaped = false;
    if (!sidebarPersonal && !railMode) {
      const next = referenceSidebarWidth();
      if (next !== wantedWidth) { wantedWidth = next; reshaped = true; }
    }
    const rail = wantedWidth < RAIL_SNAP || window.innerWidth < VIEWPORT_RAIL_MAX;
    if (rail !== railMode) { sidebarFrame = 0; writeSidebar(); }
    else if (reshaped && !sidebarFrame) { sidebarFrame = requestAnimationFrame(writeSidebar); }
    scheduleRefresh();
  });
  const POP_LIMIT = 5;
const POP_OPEN_MS = 120;
const POP_TRIGGER_LEAVE_MS = 200;
  const POP_MENU_LEAVE_MS = 150;
let chatPop = null;
let popOpenTimer = 0;
let popCloseTimer = 0;
  // The hover timers are shared: the rail trigger arms them in this module and the coordinator's
  // hover handler arms them too. An imported binding is read-only in the importer, so the
  // coordinator writes them through these setters.
function setPopOpenTimer(value) { popOpenTimer = value; }
function setPopCloseTimer(value) { popCloseTimer = value; }
  // A header stamp is a number or an ISO string from the host's index; both are read here so sorting
  // and the relative word never depend on which shape the host answered with.
  const chatStamp = (s) => {
    const raw = obj(s).updatedAt;
    if (typeof raw === 'number' && Number.isFinite(raw)) return raw;
    const text = str(raw);
    if (!text) return 0;
    const parsed = Date.parse(text);
    return Number.isFinite(parsed) ? parsed : 0;
  };
function railCollapsed() {
    if (railMode || document.documentElement.dataset.unstrataRail === 'true') return true;
    const nav = railRoot();
    if (!nav) return false;
    return nav.getBoundingClientRect().width <= RAIL_W;
  }
function railChatsTrigger() {
    /* The trigger must be something a person can actually see and hover. The frame's strip comes first
       when it really carries rows (an empty `.nav-recent` measures 0x0 and is not a control); New chat
       is the fallback, and in the collapsed strip it is the only chat door on screen - which is exactly
       where the pointer is when someone wants the recent list. */
    const strip = document.querySelector('.nav-recent:not(:empty)');
    if (strip && strip.getBoundingClientRect().width > 0) return strip;
    const chat = document.querySelector('.nav-recent__chat');
    if (chat && chat.getBoundingClientRect().width > 0) return chat;
    const fresh = document.querySelector('.nav-new');
    return fresh && fresh.getBoundingClientRect().width > 0 ? fresh : null;
  }
  function recentChats(limit) {
    /* ./src/sessions.js holds the headers the host listed; `messages` there is a count, so a chat with
       no frames is not a conversation and never reaches the rail. */
    return sessionRows()
      .filter((row) => num(obj(row).messages, 0) > 0 && str(obj(row).title).trim().length > 0)
      .slice()
      .sort((a, b) => chatStamp(b) - chatStamp(a))
      .slice(0, limit);
  }
function chatPopover() {
    if (chatPop) return chatPop;
    const box = document.createElement('div');
    box.className = 'sidebar-chat-popover';
    box.dataset.unstrataIgnore = 'true';
    box.setAttribute('role', 'menu');
    box.setAttribute('aria-label', 'Recent chats');
    box.hidden = true;
    box.dataset.open = 'false';
    box.addEventListener('pointerenter', () => {
      if (popCloseTimer) { clearTimeout(popCloseTimer); popCloseTimer = 0; }
    });
    box.addEventListener('pointerleave', () => {
      popCloseTimer = setTimeout(hideChatPopover, POP_MENU_LEAVE_MS);
    });
    document.body.appendChild(box);
    /* The created node is the module's own binding. Without this write every call built another menu
       and the old ones stayed in <body> hidden, so a long session carried a dozen of them. */
    chatPop = box;
    return box;
  }
  /* Titles are written through `textContent`, so a chat name never reaches the screen as markup. */
  function fillChatPopover() {
    const box = chatPopover();
    box.textContent = '';
    const list = recentChats(POP_LIMIT);
    if (!list.length) {
      const empty = document.createElement('div');
      empty.className = 'sidebar-chat-popover__empty';
      empty.textContent = 'No saved chats yet.';
      box.appendChild(empty);
      return;
    }
    for (const chat of list) {
      const id = str(obj(chat).id);
      const title = str(obj(chat).title).trim() || 'Untitled';
      const row = document.createElement('button');
      row.className = 'sidebar-chat-popover__row';
      row.type = 'button';
      row.setAttribute('role', 'menuitem');
      row.title = title;
      const name = document.createElement('span');
      name.className = 'sidebar-chat-popover__title';
      name.textContent = title;
      const when = document.createElement('span');
      when.className = 'sidebar-chat-popover__when';
      when.textContent = agoLabel(chatStamp(chat));
      row.append(name, when);
      row.addEventListener('click', (event) => {
        event.preventDefault();
        event.stopPropagation();
        hideChatPopover();
        if (id) location.hash = `#/chat/${id}`;
      });
      box.appendChild(row);
    }
  }
function placeChatPopover() {
    const trigger = railChatsTrigger();
    if (!trigger || !railCollapsed()) return false;
    const r = layoutRect(trigger);
    const box = chatPopover();
    const room = layoutWidth() - r.right - 16;
    box.style.width = `${Math.round(Math.min(300, Math.max(220, room)))}px`;
    // The rail is 64px wide, so the menu lands at 68px: a 4px gap is close enough that the pointer
    // crossing it does not read as a leave, and the timers keep the menu open across it.
    box.style.left = `${Math.round(r.right + 4)}px`;
    box.style.top = `${Math.round(Math.max(12, r.top))}px`;
    return true;
  }
function showChatPopover() {
    if (!placeChatPopover()) return;
    fillChatPopover();
    clampChatPopover();
    const box = chatPopover();
    box.hidden = false;
    box.dataset.open = 'true';
  }
  /* The menu is clamped at the bottom edge as well as the top one: a long recent-chats list on a short
     window used to hang off the foot of the screen, so the plate slides up until its last row sits above
     the fold. A menu taller than the viewport keeps its top where it is and lets the sheet clip it. */
  function clampChatPopover() {
    if (!chatPop) return;
    const zoom = zoomFactor();
    if (!(zoom > 0)) return;
    const viewH = window.innerHeight / zoom;
    const height = chatPop.offsetHeight || 0;
    const current = parseFloat(String(chatPop.style.top || '').replace(/px$/, ''));
    if (!Number.isFinite(current)) return;
    const limit = viewH - height - 12;
    if (limit >= 12 && current > limit) chatPop.style.top = `${Math.round(limit)}px`;
  }

export function hideChatPopover() {
    if (popOpenTimer) { clearTimeout(popOpenTimer); popOpenTimer = 0; }
    if (popCloseTimer) { clearTimeout(popCloseTimer); popCloseTimer = 0; }
    if (chatPop) {
      chatPop.hidden = true;
      chatPop.dataset.open = 'false';
    }
  }
export function syncChatPopover() {
    if (!chatPop || chatPop.hidden === true) return;
    if (!railCollapsed() || !placeChatPopover()) hideChatPopover();
  }
function expandSidebar() {
    /* Expanding is a width write, not a preference write. The rail flag lives on <html> and on the
       host's view choices, so applySidebarWidth + writeSidebar bring the column back; the stored choice
       is written only by a real drag or a keyboard step, never by a boot that has not heard the door. */
    const full = sidebarWidth >= FULL_MIN && sidebarWidth <= FULL_MAX ? sidebarWidth : referenceSidebarWidth();
    applySidebarWidth(full);
    writeSidebar();
    scheduleRefresh();
  }

export { POP_OPEN_MS, POP_TRIGGER_LEAVE_MS, chatPop, placeChatPopover, popCloseTimer, popOpenTimer, railCollapsed, setPopCloseTimer, setPopOpenTimer, showChatPopover, writeSidebar };
