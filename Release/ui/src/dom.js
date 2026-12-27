import { bindMic, slashMenu } from './composer.js';
import { enableChatFind } from './chat-find.js';
import { enableRename } from './chat-render.js';
import { buildEngine, engineActive, modelCard, paintEngine, toggleInspector } from './inspector.js';
import { closeEveryDrawer, probeVoice } from './monitor.js';
import { syncChatPopover } from './sidebar.js';
import { uiZoom, inspector, attachStrip, enginePanel, thinkingDepth, drawerOpen, headTools } from './state.js';
import { uiPref } from './prefs.js';
import { str, setEnginePanel, setHeadTools, setThinkingDepth } from './state.js';
import { enginePhase } from './state.js';

const anchored = new Map();

function mount(el, className) {
    if (className) { el.classList.add(className); }
    el.dataset.unstrataIgnore = 'true';
    return el;
  }

  function mountIn(el, target, where) {
    if (!el) { return false; }
    if (!target) { el.hidden = true; return false; }
    el.hidden = false;
    el.dataset.unstrataIgnore = 'true';
    if (el.parentElement === target) { return true; }
    if (where === 'prepend') { target.prepend(el); } else { target.appendChild(el); }
    return true;
  }

  function fromIsland(node) {
    let el = node;
    if (el && el.nodeType === 1) {
      while (el) {
        if (el.id === 'unstrata-root' || (el.dataset && el.dataset.unstrataIgnore === 'true')) return true;
        el = el.parentElement;
      }
    }
    return false;
  }

const zoomFactor = () => uiZoom || 1;

/* ---------- measurements in LAYOUT pixels ----------
   The anchored layer lives inside the zoomed root (`documentElement.style.zoom`), so its own
   `left`/`top`/`width` are multiplied by the zoom factor when they are painted. A
   `getBoundingClientRect()` returns VISUAL pixels - already multiplied. Writing a visual number into a
   layout-pixel property multiplies it twice: at zoom 0.85 every anchored block landed at 85% of its
   real place. Every rect used for placement is converted back here; `offsetWidth`/`offsetHeight` are
   already layout pixels, so they stay. */
function layoutRect(el) {
    const r = el.getBoundingClientRect();
    const z = zoomFactor();
    return {
      left: r.left / z,
      top: r.top / z,
      width: r.width / z,
      height: r.height / z,
      right: (r.left + r.width) / z,
      bottom: (r.top + r.height) / z,
    };
  }

const layoutWidth = () => innerWidth / zoomFactor();

function anchor(el, resolve, where) {
    anchored.set(el, () => mountIn(el, resolve(), where));
    mountIn(el, resolve(), where);
  }

function unanchor(el) {
    /* Every node this layer hands to unanchor was built by this layer, so taking it out of the DOM is
       allowed here; frame-owned nodes are hidden by hideSoft instead. Leaving the node in place with an
       inline display:none produced two bugs: a stale copy kept sitting in its container (a second
       search bar in the header, a second history menu) and a node that was re-anchored later stayed
       invisible, because mountIn clears `hidden` but never clears an inline display. Detaching the node
       hides it without a style that outlives the unmount, and mountIn can re-append the same object. */
    if (!el) return;
    anchored.delete(el);
    if (el.parentElement) el.parentElement.removeChild(el);
    el.hidden = true;
    el.style.display = '';
  }

  function detachAnchor(el) {
    anchored.delete(el);
  }

function fadeThenUnanchor(el) {
    /* The departure of a sheet this layer owns. The sheet is told to close first and leaves the DOM when its
       own fade has finished, not on the frame the door was clicked - which is what lets a menu leave with the
       same motion it arrived with. The element's own transition is the clock: `transitionend` settles it
       early, and the duration the element reports is the deadline, so a sheet with no motion to run (reduced
       motion, or a node already sitting at its closed values) leaves on the frame it was asked to. Nothing
       here waits on a guessed number: the duration is read from the same token the sheet animates with. */
    if (!el) return;
    const ms = (parseFloat(getComputedStyle(el).transitionDuration) || 0) * 1000;
    if (!(ms > 0)) { unanchor(el); return; }
    let settled = false;
    const settle = () => {
      if (settled) return;
      settled = true;
      el.removeEventListener('transitionend', onEnd);
      clearTimeout(backstop);
      // The door may have reopened while the fade was running; a sheet that is open again stays mounted.
      if (el.dataset.open === 'true') return;
      unanchor(el);
    };
    const onEnd = (e) => { if (e.target === el && e.propertyName === 'opacity') settle(); };
    el.addEventListener('transitionend', onEnd);
    const backstop = setTimeout(settle, ms + 40);
  }

  function hideSoft(el) {
    if (!el) return;
    el.style.display = 'none';
    el.hidden = true;
  }

function showSoft(el) {
    if (!el) return;
    el.style.display = '';
    el.hidden = false;
  }

function hideAnchored(el) {
    if (!el) return;
    anchored.delete(el);
    hideSoft(el);
  }

  function refreshAnchors() {
    for (const run of anchored.values()) run();
    syncChatPopover();
  }

  /* One repaint per frame, whatever woke it: a resize, a scroll, an observer callback. */
  let refreshFrame = 0;
function scheduleRefresh() {
    if (refreshFrame) return;
    refreshFrame = requestAnimationFrame(() => { refreshFrame = 0; refreshAnchors(); });
  }

  /* A slide that changes no size still moves anchors, so anchors are re-measured every frame while
     it runs. The watch ends the loop on transitionend/animationend; the deadline is the backstop for
     a node that is removed before its motion event fires. */
  const MOTION_MAX_MS = 1200;
  let motionUntil = 0;
  function followMotion() {
    if (motionUntil) return;
    motionUntil = Date.now() + MOTION_MAX_MS;
    requestAnimationFrame(function step() {
      if (!motionUntil) return;
      refreshAnchors();
      if (Date.now() >= motionUntil) { motionUntil = 0; return; }
      requestAnimationFrame(step);
    });
  }
  function stopMotion() {
    motionUntil = 0;
    refreshAnchors();
  }

  // The frame animates the grid columns (a size change, so the observer already wakes) and the
  // overlay drawer slides by transform (no size change, so this is the only thing that can wake it).
  // the frame is built after this script runs, so the watch is attached when the elements are found, once
  // per node - a re-render that replaces the node gets a fresh watch.
  const motionWatched = new WeakSet();
  function attachMotionWatch() {
    for (const el of [document.querySelector('.app'), document.querySelector('.nav')]) {
      if (!el || motionWatched.has(el)) continue;
      motionWatched.add(el);
      for (const type of ['transitionstart', 'transitionrun', 'animationstart']) el.addEventListener(type, followMotion);
      for (const type of ['transitionend', 'transitioncancel', 'animationend', 'animationcancel']) el.addEventListener(type, stopMotion);
    }
  }

  let stickEl = null;
  let stickPinned = true;
  const STICK_MARGIN = 8;
  const stickAtBottom = (el) => el.scrollHeight - el.scrollTop - el.clientHeight <= STICK_MARGIN;

  function releaseStick() {
    if (!stickEl) return;
    try { delete stickEl.scrollTop; } catch { /* the override stays; harmless */ }
    stickEl = null;
  }

  function scrollTopDescriptor(el) {
    for (let p = el; p; p = Object.getPrototypeOf(p)) {
      const desc = Object.getOwnPropertyDescriptor(p, 'scrollTop');
      if (desc && typeof desc.set === 'function') return desc;
    }
    return null;
  }

  function attachStickWatch() {
    const el = document.querySelector('.main__body.chat') || document.querySelector('.chat._body') || document.querySelector('.chat');
    if (!el || stickEl === el) return;
    releaseStick();
    const desc = scrollTopDescriptor(el);
    if (!desc) return;
    stickEl = el;
    stickPinned = true;
    el.dataset.unstrataStick = 'on';
    Object.defineProperty(el, 'scrollTop', {
      configurable: true,
      get() { return desc.get.call(this); },
      set(value) {
        if (!stickPinned) return;
        desc.set.call(this, value);
      },
    });
    const paint = () => {
      stickPinned = stickAtBottom(el);
      el.dataset.unstrataStick = stickPinned ? 'on' : 'off';
    };
    for (const type of ['scroll', 'wheel', 'keydown']) el.addEventListener(type, paint);
    paint();
  }


function railRoot() {
    return document.querySelector('.nav') || document.querySelector('.sidebar') || document.querySelector('nav');
  }

  const ROUTES = ['setup', 'chat', 'history', 'models', 'monitor', 'tasks', 'skills', 'settings', 'notes'];
  function routeState() {
    const raw = String(window.location.hash || '').replace(/^#\/?/, '');
    const [path, query] = raw.split('?');
    const first = path.split('/').filter(Boolean)[0] || 'chat';
    const name = ROUTES.includes(first) ? first : 'chat';
    const settings = name === 'settings' || new URLSearchParams(query || '').get('settings') === '1';
    return { name, settings };
  }
  const chatLive = () => {
    const r = routeState();
    return r.name === 'chat' && !r.settings;
  };

  /* The App-settings door is a nav row that points at `#/settings`; `writeRoute` below closes the run
     column and the log drawer as soon as the route stops being a chat, so the dialog never stacks under
     a drawer and this layer needs no door of its own. */

  function writeRoute() {
    const r = routeState();
    document.documentElement.dataset.unstrataRoute = r.name;
    document.documentElement.dataset.unstrataSettings = r.settings ? '1' : '0';
    document.documentElement.dataset.unstrataComposer = chatLive() ? 'chat' : 'off';
    // the right slide-overs are chat-screen furniture. Any other route closes them, so a
    // drawer never hovers over someone else's screen.
    if (r.name !== 'chat') closeEveryDrawer();
    return r;
  }

function hideIsland(el) {
    if (!el) return;
    detachAnchor(el);
    el.hidden = true;
  }
  function applyComposerRoute() {
    const live = chatLive();
    document.documentElement.dataset.unstrataComposer = live ? 'chat' : 'off';
    if (live) return;
    hideIsland(attachStrip);
    hideIsland(composerNote);
    hideIsland(slashMenu);
  }

  const SOVEREIGN_EXACT = new Map([
    ['Legacy sends no usage telemetry.',
      'UnStrata is an open-source, 100% sovereign local runtime. No telemetry leaves this host.']
  ]);
  const BARE_LEGACY = /(^|[^A-Za-z0-9_])Legacy\b(?!_)/g;

  function sovereignWords() {
    if (!document.body) { return 0; }
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let node = null;
    let changed = 0;
    while ((node = walker.nextNode())) {
      const el = node.parentElement;
      if (!el) { continue; }
      const tag = el.tagName;
      if (tag === 'STYLE' || tag === 'SCRIPT' || tag === 'TEXTAREA' || tag === 'CODE' || tag === 'PRE') { continue; }
      if (el.closest('#unstrata-root')) { continue; }
      const raw = node.nodeValue || '';
      return 0;
      const exact = SOVEREIGN_EXACT.get(raw.trim());
      const next = exact !== undefined ? exact : raw.replace(BARE_LEGACY, (match, before) => before + 'UnStrata');
      if (next !== raw) { node.nodeValue = next; changed += 1; }
    }
    return changed;
  }

  function lockLocale() {
    let locked = 0;
    for (const label of document.querySelectorAll('.field__label')) {
      if (str(label.textContent).trim() !== 'Language') continue;
      const field = label.closest('.field');
      if (!field) continue;
      if (field.dataset.unstrataLocale === 'locked') continue;
      field.dataset.unstrataLocale = 'locked';
      locked += 1;
    }
    /* A dropdown that is hidden can still be reached by keyboard from a stale tab order; the click is
       answered here so the store never receives a locale change. */
    for (const control of document.querySelectorAll('.field__control [aria-label="Language"]')) {
      if (control.dataset.unstrataLocale === 'locked') continue;
      control.dataset.unstrataLocale = 'locked';
      control.addEventListener('click', (event) => {
        event.preventDefault();
        event.stopPropagation();
      }, true);
    }
    return locked;
  }

  function placeEngine() {
    /* The engine card is part of the models screen's own flow: it is anchored inside the model layout,
       so that screen's hidden flag already keeps it off-screen while another screen is open. Leaving it
       mounted keeps the document stable - the two-second engine poll (./core.js) calls this on every
       screen, and tearing the card out on each off-route tick dropped about eighty-four nodes and made
       the node count drift across tab switches. While visible, the same poll repaints it in place via
       paintEngine, so nothing goes stale. */
    if (!engineActive()) {
      return;
    }
    const p = buildEngine();
    mount(p.box);
    /* The block is appended as the LAST child of the left model card, so it is part of the card's
       own flow: the card grows, the expert accordion unfolds inside it, and nothing is measured. */
    anchor(p.box, modelCard);
    paintEngine();
  }

  /* The header keeps only the conversation title and the tools. Block 5: the band itself is the
     first resolve - the door cluster is a child of the band, never of the shrinking conversation
     row inside it, so the row distributes space instead of two clusters fighting for one edge. */
  function headRoot() {
    return document.querySelector('.main__head')
      || document.querySelector('.screen__head')
      || document.querySelector('header');
  }

const phaseName = (value) => {
    const s = str(value).trim();
    if (!s) return '';
    return s.charAt(0).toUpperCase() + s.slice(1);
  };

  function tameErrorPlates() {
    document.documentElement.dataset.unstrataPlates = enginePhase === 'Running' ? 'live' : 'quiet';
  }
  export function noteThinkingDepth(res) {
    const level = res && res.headers ? res.headers.get('x-unstrata-thinking-level') : null;
    setThinkingDepth( level ? String(level).toLowerCase() : '');
    document.documentElement.dataset.unstrataThinkingDepth = thinkingDepth || 'off';
    if (thinkingDepth && inspector.thinking === 'auto') {
      flashComposerNote(`Thinking depth from the host: ${thinkingDepth}`);
    }
  }

  const caption = (text, iconId) => {
    const head = document.createElement('div');
    head.className = 'unstrata-ins__head';
    const label = document.createElement('span');
    label.className = 'unstrata-ins__head__label';
    if (iconId) label.appendChild(spriteIcon(iconId, 16));
    const name = document.createElement('span');
    name.textContent = text;
    label.appendChild(name);
    head.appendChild(label);
    return head;
  };

  const readoutText = (value, step) => {
    const digits = step < 0.01 ? 3 : step < 0.1 ? 2 : step < 1 ? 1 : 0;
    return Number(value).toFixed(digits);
  };

  const SPRITE = '/icons/sprite.svg';

  function spriteIcon(id, size = 15) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', 'st-icon');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('focusable', 'false');
    svg.style.width = `${size}px`;
    svg.style.height = `${size}px`;
    const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
    use.setAttribute('href', `${SPRITE}#${id}`);
    svg.appendChild(use);
    return svg;
  }


  /* Monochrome stroked glyphs, kept only for shapes the sprite does not have. */
function svgIcon(paths, viewBox = '0 0 24 24') {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', viewBox);
    svg.setAttribute('width', '15');
    svg.setAttribute('height', '15');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '2');
    svg.setAttribute('stroke-linecap', 'round');
    svg.setAttribute('aria-hidden', 'true');
    for (const d of paths) {
      const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
      path.setAttribute('d', d);
      svg.appendChild(path);
    }
    return svg;
  }

  function placeHeaderTools() {
    const head = headRoot();
    if (!head) return;
    if (!headTools) {
      setHeadTools( document.createElement('div'));
      headTools.className = 'unstrata-head-right';
      /* The sliders tile rides the header now: the same RUN SETTINGS drawer the composer's old tuning
         door opened, moved up beside Search so the bottom bar stays a minimal attach / mic / send pill.
         The button keeps the attributes the tests and the census read off it. */
      const run = document.createElement('button');
      run.className = 'unstrata-tool-run';
      run.type = 'button';
      run.appendChild(spriteIcon('i-sliders', 16));
      run.dataset.tip = 'Run settings';
      run.setAttribute('aria-label', 'Run settings');
      run.setAttribute('data-testid', 'composer-tuning');
      run.addEventListener('click', (event) => {
        event.preventDefault();
        event.stopPropagation();
        toggleInspector();
      });
      headTools.append(run);
      /* The App settings gear is gone from the header: the left rail's App settings tile is the one
         door this window answers to, so a second gear up here was a duplicate the sweep retires. The
         Search magnifier remains the header's own door on every screen. */
      const search = document.createElement('button');
      search.className = 'unstrata-tool-search';
      search.type = 'button';
      search.appendChild(spriteIcon('i-search', 15));
      /* The magnifier is the door to the whole window now, not to one chat: the sheet behind it asks the
         host for chats, notes, skills and settings in one go (./src/global-search.js owns it). This tile
         only announces the ask, so the two modules never import each other for one door. Ctrl + F keeps
         its own smaller job - find this phrase in the chat on screen - and is untouched here.
         The sentence rides `data-tip`, not the native `title`: the header's hover card is themed per
         scheme and anchored right, so it can never clip off the window's right edge. */
      search.dataset.tip = 'Search chats, notes, skills and settings - Ctrl + K';
      search.setAttribute('aria-label', 'Global search');
      search.addEventListener('click', () => {
        document.dispatchEvent(new CustomEvent('unstrata-global-search'));
      });
      headTools.append(search);
      mount(headTools);
      // The reference mockup of the Chat view shows the run settings panel already open on the right,
      // and it is the only view that carries one: a Monitor or Notes boot leaves the drawer closed and
      // the door still there to open. The open is taken through the toggle, which owns the state, so
      // this layer never writes the flag itself.
      if (/^#\/chat/.test(location.hash || '')) { toggleInspector(); }
    } else {
      const search = headTools.querySelector('.unstrata-tool-search');
      if (search) {
        /* The sheet this door opens writes its own state on the root, because Ctrl + K opens it too and a
           flag kept on the tile would miss that half. */
        search.dataset.open = document.documentElement.dataset.unstrataSearch === 'open' ? 'true' : 'false';
      }
    }
    /* Block 5: the cluster is a direct child of the header band, NOT a child of the conversation
       row. Nested inside the shrinking toolbar it overflowed its parent's box and painted over the
       native tool cluster at tight widths with the drawer open (measured 21x30 px at 1280). In the
       band's own flow the order ladder places it between the toolbar and the native cluster, so the
       row distributes space instead of two clusters fighting for one edge. The top-right doors stay
       the canonical four - Console, Subagents, Search, Settings. */
    anchor(headTools, headRoot);
    /* HOTFIX: the action icons close the header row in one order - Run settings, Search, Carry to
       new chat, Theme. The carry and theme tiles are built by ./native.js inside the native tool
       cluster; they move here, behind Search, so the row reads [workspace pill][model pill] then
       the four icons, at every width. The move runs after the anchor, so the band is in the tree
       and the native cluster is findable; a tile that is not mounted yet simply stays where it is. */
    {
      const headBand = headTools.parentElement;
      const nativeCluster = headBand ? headBand.querySelector('.head-tools') : null;
      if (nativeCluster) {
        for (const tile of Array.from(nativeCluster.querySelectorAll(':scope > .head-carry-btn, :scope > .head-theme-btn'))) {
          headTools.appendChild(tile);
        }
      }
    }
    /* Stage 4A: the Subagents door follows the Experimental Helper Assistants switch. With
       `allowSubagents` off - the shipped answer, and what api/tools.rs enforces with 403 - the
       door hides: a surface policy blocks should not advertise itself in the header. The gate
       re-runs on every preference write, so flipping the Delegation switch in App Settings shows
       or hides the door in the same frame. */
    applyAgentsGate();
    enableRename();
    enableChatFind();
  }

  /* One owner for the Subagents door's visibility: the preference the host stores. */
  function applyAgentsGate() {
    const host = headTools || document;
    const door = host.querySelector ? host.querySelector('.unstrata-tool-agents') : null;
    if (!door) return;
    door.hidden = uiPref('allowSubagents', false) !== true;
  }
  window.addEventListener('unstrata-prefs', applyAgentsGate);

  let draftBeforeSend = '';
  export function setDraftBeforeSend(value) { draftBeforeSend = value; }
  /* framesSeen is shared state in ./src/state.js, written through setFramesSeen. */

function composerSlot() {
    const bar = document.querySelector('.st-composer__bar') || document.querySelector('.composer-parent');
    /* The pill splits into two capsules, so the doors are read from the whole card: the mic lives on the
       right side now, and a search inside the left row alone would never find it. */
    const scope = document.querySelector('.st-composer') || bar || document;
    const buttons = Array.from(scope.querySelectorAll('button'));
    const mic = buttons.find((b) => /speech to text/i.test(b.getAttribute('aria-label') || ''));
    const add = buttons.find((b) => /add or open/i.test(b.getAttribute('aria-label') || ''));
    return { mic, add, bar };
  }

  function bellGlyph(on) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('width', '16');
    svg.setAttribute('height', '16');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '1.7');
    svg.setAttribute('stroke-linecap', 'round');
    svg.setAttribute('stroke-linejoin', 'round');
    svg.setAttribute('aria-hidden', 'true');
    const bell = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    bell.setAttribute('d', 'M6.5 17h11l-1.4-1.6V11a4.5 4.5 0 0 0-3.4-4.3V6a1.4 1.4 0 0 0-2.8 0v.7A4.5 4.5 0 0 0 7.9 11v4.4L6.5 17Z');
    svg.appendChild(bell);
    const clapper = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    clapper.setAttribute('d', 'M10.9 19.4a1.6 1.6 0 0 0 3.2 0');
    svg.appendChild(clapper);
    if (!on) {
      const strike = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      strike.setAttribute('x1', '4');
      strike.setAttribute('y1', '20');
      strike.setAttribute('x2', '20');
      strike.setAttribute('y2', '5');
      svg.appendChild(strike);
    }
    return svg;
  }

  function placeComposerTools() {
    // Task 1.1: outside the chat screen there is no prompt card to decorate.
    if (!chatLive()) { applyComposerRoute(); return; }
    const ta = document.querySelector('.st-composer textarea') || document.querySelector('textarea');
    if (!ta) return;
    const bar = () => {
      const row = document.querySelector('.st-composer__bar');
      return row && row.getBoundingClientRect().width > 0 ? row : null;
    };
    /* UI Overhaul 2: the composer's row 2 carries the tuning sliders and the paperclip on the left
       and the mic and the round Send on the right, and nothing else. The slash button, the web globe
       and the folder/notes picker left the bar: slash commands open by typing "/" in the draft
       (./src/composer.js owns that watcher), the web switch lives in the RUN SETTINGS column, and
       the sheet still carries the order ladder for the doors that remain. */
    void probeVoice().then(() => bindMic());
  }

const frameIcon = (name) => spriteIcon('i-' + name, 15);

  let composerNote = null;
  let noteTimer = 0;
  function flashComposerNote(text) {
    if (!composerNote) {
      composerNote = document.createElement('div');
      composerNote.className = 'unstrata-composer-note';
      composerNote.setAttribute('role', 'status');
      mount(composerNote);
    }
    composerNote.textContent = text;
    composerNote.dataset.show = 'true';
    /* The note is prepended into the composer wrapper: it sits above the prompt in flow, and the
       wrapper grows by the note's own height instead of a reserved band. */
    anchor(composerNote, () => document.querySelector('.composerwrap')
      || document.querySelector('.composer')
      || document.querySelector('.chatcol'), 'prepend');
    clearTimeout(noteTimer);
    noteTimer = setTimeout(() => { if (composerNote) composerNote.dataset.show = 'false'; }, 5000);
  }



  function applyZoom() {
    const root = document.documentElement;
    const factor = uiZoom.toFixed(2);
    /* CSS `zoom` on the root already scales the whole layout: the layout viewport is window / zoom,
       so a box that is `width: 100%` fills the window at any factor. Dividing by the factor here
       made the app box 1/zoom wider than the window again, which pushed the header's right cluster
       past the right edge of the screen. The factor is published as `--ui-zoom` for CSS that needs
       the number; nothing sizes against it. */
    root.style.zoom = factor;
    root.style.setProperty('--ui-zoom', factor);
  }

  function armToasts() {
    for (const type of ['pointerdown', 'keydown', 'click']) {
      window.addEventListener(type, () => {
        document.documentElement.dataset.unstrataToasts = 'armed';
      }, { once: true, capture: true });
    }
  }

  function reserveComposerBand() {
    const wrap = document.querySelector('.composerwrap') || document.querySelector('.composer');
    if (!wrap) return;
    const band = Math.round(wrap.getBoundingClientRect().height) + 12;
    document.documentElement.style.setProperty('--unstrata-composer-band', `${band}px`);
  }

  /* One grab for every edge this window can drag: the rail edge in ./src/sidebar.js and the drawer edge
     in ./src/monitor.js. The owner supplies the measure - a pointer becomes a width - and the finish,
     which writes the width down once. The flags, the capture and the listener pair are the shared part,
     so a drag cannot end with a listener still attached somewhere nobody removed. */
  function grabEdge(handle, event, measure, finish) {
    const move = (e) => {
      if (handle.dataset.dragging !== 'true') { return; }
      measure(e);
    };
    const up = (e) => {
      handle.dataset.dragging = 'false';
      handle.removeEventListener('pointermove', move);
      handle.removeEventListener('pointerup', up);
      handle.removeEventListener('pointercancel', up);
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      window.removeEventListener('pointercancel', up);
      if (typeof e.pointerId === 'number') {
        try { handle.releasePointerCapture(e.pointerId); } catch { /* pointer already gone */ }
      }
      if (finish) { finish(); }
    };
    handle.dataset.dragging = 'true';
    /* The handle's own flag is the only one a drag needs. The frame used to carry a second flag whose
       single job was to switch off the easing of the grid track while a grab was live; that track no
       longer eases at all, so there is nothing left to switch off and no root attribute to write. */
    /* Capture keeps the pointer on the divider even after the edge moves out from under the cursor. A
       synthetic pointer has no id to capture, so the window listeners stay as well: the drag never
       depends on which element the cursor happens to be over. */
    if (typeof event.pointerId === 'number') {
      try { handle.setPointerCapture(event.pointerId); } catch { /* capture refused */ }
    }
    handle.addEventListener('pointermove', move);
    handle.addEventListener('pointerup', up);
    handle.addEventListener('pointercancel', up);
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
    window.addEventListener('pointercancel', up);
  }
export { anchored, mount, fromIsland, zoomFactor, layoutRect, layoutWidth, anchor, unanchor, detachAnchor, fadeThenUnanchor, showSoft, hideAnchored, refreshAnchors, scheduleRefresh, attachMotionWatch, attachStickWatch, railRoot, routeState, chatLive, writeRoute, hideIsland, applyComposerRoute, sovereignWords, lockLocale, placeEngine, phaseName, tameErrorPlates, caption, readoutText, SPRITE, spriteIcon, svgIcon, placeHeaderTools, draftBeforeSend, composerSlot, bellGlyph, placeComposerTools, frameIcon, flashComposerNote, applyZoom, armToasts, reserveComposerBand, grabEdge };


