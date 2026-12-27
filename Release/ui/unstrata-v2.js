/* UnStrata wire layer - the entry of the interface. It mounts the native frame, wires the facts this
   host answers (engine, weights, History, transport, fonts, the rail) and keeps the send path honest.
   It owns no markup of its own and no colour of its own: ./src/native.js builds the frame,
   ./src/chat-render.js owns the transcript, ./theme.js paints the theme and the sheets own the paint.
   Every list read here goes through arr()/obj(), so a missing field is an empty list, never a
   TypeError. */

import { api, toolGateFor, reportTransport } from './src/api-client.js';
import { timeFormat } from './src/modals.js';
import { fontChoice, fontOptions } from './src/fonts.js';
import { POP_OPEN_MS, POP_TRIGGER_LEAVE_MS, chatPop, hideChatPopover, placeChatPopover, popCloseTimer, popOpenTimer, railCollapsed, setPopCloseTimer, setPopOpenTimer, showChatPopover, writeSidebar } from './src/sidebar.js';
import { registerEscapeOwner } from './src/shortcuts.js';
import { mountShell } from './src/native.js';
import { slashMenu } from './src/composer.js';
import { uiPref, writeUiPref } from './src/prefs.js';
import { sessionRows, sessionBody, sessionTitle, rememberSession as rememberChat, flushPendingSaves, pendingSaves } from './src/sessions.js';
/* The wire rules the transcript owns: a frame's words, the text-only copy that goes into the session
   file, and the clock stamp. One owner in ./src/chat-render.js, read here and by ./src/native.js. */
import { frameText, textFrame, stampedWire } from './src/chat-store.js';

/* Each binding is imported from the module that declares it. There is no pass-through hub: a name has
   one owner, and this file reads that owner. */
import { start } from './src/core.js';
import { railRoot, applyZoom, scheduleRefresh } from './src/dom.js';
import { openPanel, closeEveryDrawer, writeDrawerWidth, taskBlock, cueSrc, recording } from './src/monitor.js';
import { raiseEngine } from './src/inspector.js';
import { toolRefusal } from './src/tool-exec.js';
import { attachedFiles, filePicker } from './src/chat-attachments.js';
import { findHits, findIndex } from './src/chat-find.js';
import { captureStream, origFetch, katexToString, rowHeights, editButtons, deleteButtons } from './src/chat-render.js';
import { scrubTurnThoughts, activeText, turnKey, currentSessionId, savedSessions, isDigestFrame, mergeSessionFrames, droppedFrames } from './src/chat-store.js';
import { arr, chatSettingsEnvelope, obj, str, enginePhase, transcriptCut, versionStore, voiceAvailable, soundVolume, strictEnglishOn, contentSafetyOn, inspector, drawer, drawerOpen, agentTurns, toolLoopBlocked, lastToolSig, writeInspector, soundOn, soundProfile, findBar, uiZoom, ZOOM_MAX, ZOOM_MIN, setAgentTurns, setLastChatPayload, setLastToolSig, setToolLoopBlocked, setUiZoom } from './src/state.js';

/* Newlines are data. A stored transcript is normalised (\r\n and bare \r become \n) and never
   trimmed, so a structured message or a code block keeps every line it was written with. */
const normalizeNewlines = (value) => {
    if (typeof value === 'string') return value.replace(/\r\n?/g, '\n');
    if (Array.isArray(value)) return value.map(normalizeNewlines);
    if (value && typeof value === 'object') {
      const out = {};
      for (const [k, v] of Object.entries(value)) out[k] = normalizeNewlines(v);
      return out;
    }
    return value;
  };

/* Space is reserved by an inline padding on the element, never by moving its children: a style
   attribute is not a structural mutation, so nothing has to be re-mounted after a reservation. */
function reserve(el, prop, value) {
    if (!el) return;
    if (el.style[prop] !== value) el.style[prop] = value;
  }

  /* ---------- Task 1.1: the router is the only authority for what is on screen ----------
     The frame keeps its own route table (setup, chat, models, tuning, serving, monitor, tasks,
     skills, settings) and rewrites `#/settings` to `#/chat?settings=1`, so Settings is a chat route
     carrying a query. The composer, its doors and the telemetry row belong to the chat screen ONLY.
     On Models, Skills, Monitor, Tasks or Settings they are unmounted from the hidden root and hidden by
     CSS; before this gate the telemetry string kept the coordinates of the composer it was last
     anchored to and stayed painted at the bottom of every other screen. */

  /* ---------- Two rooms, two doors ----------
     `#/settings` is the frame's own dialog: the APP's settings (Appearance, Models, Tools, Storage,
     Engine, About) in a centred modal whose tab rail is the dialog's left column. The right 340px
     column is the RUN inspector - the parameters of the generation in flight (system prompt,
     temperature, top-k, min-p, output length). The dock tile opens the first, the header door opens
     the second, and neither ever opens the other. */

  /* A block mounted inside a native container is taken out through its own `hidden` attribute; the
     stylesheet honours that attribute with display:none !important. Nothing is removed from a the frame
     container, so the frame keeps its children. */

  /* ---------- the brand: the shipped logo, with a vector fallback ----------
     The legacy host-app lockup (.nav__brand / .brand--lockup -> .brand__img / .brand__fallback) is
     hidden by CSS and never deleted: the frame owns that node, and pulling its children out is what
     crashed the frame's error plate. The mark this layer paints is the installed logo file,
     `/brand/logo.png`, drawn as a 28x28 disc with a round cut, centred in the rail. If that file is
     not on the host, the vector rings below are the fallback, so the rail never shows an empty disc. */
/* The disc node is declared in src/sidebar.js, the only module that writes it; this file reads it. */

  /* The mark is two CONCENTRIC rings, sized from the shipped icon file rather than guessed: the
     geometry below is measured off `Release\ico\UnStrata_2.png` (1000x1000 canvas, centre 500,500).
     - outer rim - black band from r=389 to r=435, so the stroke centre sits at r=412 and the band is
       46px wide -> in a 24-unit viewBox (scale 0.024): r=9.9, stroke-width=1.1;
     - inner rim - black band from r=215 to r=293, stroke centre r=254, band 78px wide -> r=6.1,
       stroke-width=1.87;
     - the annulus between the two rims is the grey backing (the PNG carries light/grey pixels from
       r=293 to r=389), and the core inside the inner rim is the light interior (r=78..215).
     The fills come from the theme tokens so the rim stays ink on both canvases: the backing is
     `--st-surface` (grey on white, contrast on black) and the core is `--st-bg`. Inline styles carry
     `!important` because the stylesheet pins the two circles with its own stroke width, and the
     measured band is what must win. */

  /* The installed logo, as a round disc. The node is ours, so an error handler may swap it for the
     vector rings; nothing the frame owns is touched. */



  /* ---------- Task 2.1: sovereign wording ----------
     The frame ships its own locale strings, and several of them still read the old name: the legacy
     lockup inside the Settings dialog, the version line in About, the privacy note, the language
     hint and the font select. Those nodes are frame-owned, so deleting a node or its children is
     what crashed the frame's error plate - rewriting a LEAF text node's `nodeValue` is not a structural
     change, the frame keeps the element and its handlers.
     Only a bare word is rewritten: `UnStrata` (preceded by a letter) and identifiers such as
     `Legacy_V2` are left alone, and style/script/code/textarea text is never touched. The island is
     skipped - it already says UnStrata. */

  /* ---------- Task 4.5: the locale is locked to English (US) ----------
     The frame's Appearance section carries a Language dropdown whose hint is upstream text
     ("Choose the language used throughout Legacy."). That row is frame-owned, so deleting it would
     be a structural mutation and would trip the frame's error plate - the same lesson 2.1 learned. The row
     is instead marked with a data attribute on its own wrapper and taken out of the paint by a CSS
     rule (`07-panels.css`), which is what this layer already does for fold rows and virtual rows.
     The document's `lang` is locked here, not negotiated: it is written once and written again by an
     observer whenever anything tries to change it, so a locale switch never reaches the document. */

  /* `lang` is en, always. The observer only writes when the value drifted, so re-setting it never
     re-triggers the observer. */
  function lockLang() {
    const root = document.documentElement;
    if (root.getAttribute('lang') !== 'en') root.setAttribute('lang', 'en');
  }
  if (document.documentElement) {
    lockLang();
    const langGuard = new MutationObserver(() => { lockLang(); });
    langGuard.observe(document.documentElement, { attributes: true, attributeFilter: ['lang'] });
  }

  /* ---------- Settings: the update section is out, Diagnostics answers to our own log drawer ----------
     "Check for updates", "Update available" and "Roll back\u2026" talk to the upstream release
     infrastructure. This app is standalone: it never asks the network for a newer build, so the whole
     section is marked and taken out of the paint by CSS (`07-panels.css`). The Diagnostics card keeps
     its heading, but its "View logs" button opens OUR engine-log drawer: the click is answered in the
     capture phase, so the frame's own handler never runs and nothing is removed from the tree. */

  /* ---------- manual sidebar width ----------
     The frame's collapse button is gone, so the sidebar is not a drawer that opens and closes: it is
     a real column whose width the person sets by dragging the divider. The width is stored under
     `unstrata.sidebar.v1` and applied as `--unstrata-nav-w` on the root; the grid rule reads that
     variable, so the sidebar, the screen, the composer and the telemetry row all follow it with no
     re-layout trick and nothing has to be re-measured by hand. */
  /* Crossing 180px is the rail threshold: below it the panel snaps into the canonical 64px strip, above
     it the full column comes back. The snap is a state change - one attribute plus one variable - never
     a remount, so the pointer capture on the divider survives the crossing and the drag keeps running. */

  /* One write per frame. `pointermove` only records the width the cursor asks for; the variable is
     applied inside requestAnimationFrame, so a burst of events costs one layout instead of one each. */
  /* Storage is written when the drag ends, not per frame: a held pointer would otherwise hit
     localStorage sixty times a second for a number nobody has read yet. */
  writeSidebar();


  /* The handle is built once, whether or not the sidebar exists yet: the frame is built after this script,
     so a pass that found no `.nav` used to leave no handle at all until the next re-place tick, and the
     divider was simply missing for the first second of the session. The anchor resolves its target on
     every repaint, so the strip appears the moment the sidebar does and hides when it goes away. */


  /* ---------- recent chats fly out beside the collapsed rail ----------
     In the 64px strip a chat is only an icon, so reaching a recent chat means expanding the sidebar
     first. Hovering the rail's own chats strip (`.nav-recent`, the frame's "Recent chats" row; the
     first `.nav-recent__chat` icon, or `.nav-new` when the strip is not mounted) opens a compact menu
     with the freshest chats, and one click lands on `#/chat/<id>` - the same route the rail's own rows
     take. The menu is a fixed block on `<body>` marked `data-unstrata-ignore="true"`, so this layer's
     observers skip it and the frame never accounts for it. Its coordinates come from `layoutRect`, because
     the overlay lives inside the zoomed root: a visual-pixel number would land at 1/zoom of its place.
     The frame's own hover card (`.nav-chat-tooltip`) is hidden by CSS, so this is the only preview. */
  const POP_TRIGGER_SELECTOR = '.unstrata-rail-history, .nav-recent:not(:empty), .nav-recent__chat, .nav-new';





  /* The host's index is the memory copy; localStorage is the fallback when the index has not arrived
     yet. Only chats with a real user message are listed - a ghost "New conversation" is not a chat. */






  /* Repainted with the other anchored blocks; an expanded sidebar already shows the list, so the
     menu closes instead of duplicating it. */

  document.addEventListener('pointerover', (event) => {
    const node = event.target && event.target.closest ? event.target.closest(POP_TRIGGER_SELECTOR) : null;
    if (!node) return;
    if (!railCollapsed()) { hideChatPopover(); return; }
    if (popCloseTimer) { clearTimeout(popCloseTimer); setPopCloseTimer(0); }
    if (chatPop && chatPop.hidden === false) { placeChatPopover(); return; }
    if (popOpenTimer) return;
    setPopOpenTimer(setTimeout(() => { setPopOpenTimer(0); showChatPopover(); }, POP_OPEN_MS));
  }, true);

  document.addEventListener('pointerout', (event) => {
    const node = event.target && event.target.closest ? event.target.closest(POP_TRIGGER_SELECTOR) : null;
    if (!node) return;
    const next = event.relatedTarget;
    if (chatPop && next && (next === chatPop || chatPop.contains(next))) return;
    if (popOpenTimer) { clearTimeout(popOpenTimer); setPopOpenTimer(0); }
    if (!chatPop || chatPop.hidden === true) return;
    setPopCloseTimer(setTimeout(hideChatPopover, POP_TRIGGER_LEAVE_MS));
  }, true);

  // A click outside the menu closes it at once; a click on a row is answered by the row's own handler.
  document.addEventListener('pointerdown', (event) => {
    if (!chatPop || chatPop.hidden === true) return;
    const node = event.target;
    if (node && node.closest && (node.closest('.sidebar-chat-popover') || node.closest(POP_TRIGGER_SELECTOR))) return;
    hideChatPopover();
  }, true);

  /* P6: Escape is answered by the one registry in ./src/shortcuts.js, not by a listener of its own.
     The popover is closed only while it is open, so an Escape that belongs to the host app - closing its
     palette, its dialog, its rail - still reaches the host app untouched. */
  registerEscapeOwner('chat-popover', () => !!chatPop && chatPop.hidden !== true, hideChatPopover);

  /* Task 5.1: the badge carries exactly three canonical words - Ready, Running, Stopped.
     `enginePhase` still holds the host's own phase verbatim, and the detail line under the badge
     prints it, so nothing is hidden; the badge itself only says which of the three it is.
     "Ready" is the honest word for a stopped engine whose weights are on disk and can be raised;
     a phase that is mid-transition is Running, and a failed start is Stopped with the reason. */

  /* The badge's word is the canonical three-state answer, and the dot colour follows that word, not
     the host's raw phase: a stopped engine whose weights are on disk and can be raised reads Ready
     (green), one whose run config names no weights reads Stopped (gray), a mid-transition or a live
     instance reads Running (blue). */

  /* ---------- Task 5.1 / 5.2: the engine controls live INSIDE the left model card ----------
     The bottom dock is gone. There is no viewport-wide footer under the grid, no preset wall, no
     pack catalog, no detached injection: the card's own action band carries the badge, the raise
     control and Reset, and Expert mode unfolds inside the same card. The band is the frame's node
     (`.native-model-actions`), so this layer hides it with CSS and paints the canonical row into
     the room the card leaves for it - the card grows by an inline padding-bottom, which is a style
     change, never a structural mutation of the frame's tree. */
  /* The engine facts are shared state: they live in ./src/state.js and every module reads them from
     there. This layer writes them through the setters imported from that module, so a write here and
     a read in the sidebar or the composer are one and the same binding. */
  /* The loaded model's own name comes from the host's answer about a LIVE engine, never from the run
     config, never from local storage: a Stopped engine holds no model, so the Run settings shutter
     must say "No model loaded" rather than print a pack that is not in memory. `engineRunning` is
     the host's `running` flag; the name is only ever read while that flag and the phase agree. */
  /* The shutter's model row repaints from the same two facts the engine card uses, so a Stop or a
     refused raise clears the name in the same frame instead of leaving yesterday's pack on screen. */

  /* The card's own action band is the anchor. `.native-model-actions` is the frame's node and this
     layer hides it with CSS (the composer rules in /unstrata-ui.css), so the canonical row paints into the room the card
     leaves for it instead of being appended into a container the frame owns. */

  /* ---------- Task 0.6: launch parameters ----------
     Every control writes to Release\models\engine_config.json through /api/engine/config, so the
     next engine start carries it; the block below prints the argv that start will actually run.
     Nothing here invents a flag - the host maps each control onto an option the engine accepts. */

  /* The values the launch rows hold right now - the same object a preset or a per-model save
     carries, so "Save current" never invents a key the host does not accept. */

  /* the frame's "Use your own GGUF..." door opens its own picker, and in this release there
     is no dialog behind that call - the ask died silently. The click is taken in the capture phase,
     before the frame's handler runs, and a hidden file input is opened instead. A browser hands back a
     file's name, never its disk path, so the name is matched against the catalog this host scans from
     Release\\models and the matched id is handed to POST /api/engine/start. A file outside that tree
     is reported honestly: no path is invented and nothing is pretended. */

  /* The raise control is one glyph plus one word. Its glyph follows the phase: play while the
     weights are down, stop while they are resident. */

  /* The frame prints the family name twice: the chip title reads "Qwen3.8-Flash-Next Gyro-S" and the
     sub line reads "Gyro-S \u00b7 GPU 1", so the two lines merge into one garbled string. The family is
     already on the sub line, so the title keeps only the model name and the pair reads
     "Qwen3.8-Flash-Next" over "Gyro-S \u00b7 GPU 1". Only a LEAF text node is rewritten - the element and
     its the frame handlers stay, which is what keeps the frame quiet. */

  /* Nothing reserves space anymore. The engine block sits inside the left model card and the Monitor
     toggles card is appended into the screen's own flow, so both containers grow on their own; an
     inline padding written from a measured height is what made the grid jump. */

  /* Task 5.1 / 5.2: the controls sit inside the left card. The card grows because its own content
     grew - a container in flow, never a plate pinned over the viewport. */

  /* headBox is gone: appending a wrapper into the frame's header was a mutation of a frame-owned
     container. The header tools are anchored in the hidden root instead. */

  /* The canonical facts of the loaded model are read once per visit: the run config, the weights on
     disk and the local path are files, not live telemetry, so re-reading them every second is noise. */

  /* The host spells its phase in lowercase (`stopped`, `running`); the badge words are capitalised,
     so the phase is normalised before it reaches PHASE_WORD rather than guessed at. */


  /* PCIe belongs to a running request, not to an idle link. Two honest sources: the engine's own
     live state from /api/monitor, and the bus reading from /api/hardware - NVML reports the bytes
     that are really crossing the link, so the tile shows that measurement and this flag only says
     whether a chat stream is moving through this server right now. */

  /* ---------- Task 4.1: the canonical runtime-health pill ----------
     Five states, one node. The pill is the hidden root's own block, so the frame never owns it and the error
     boundary cannot fall when the router swaps screens. Its colour comes from three signals that
     already exist in this layer, not from an invented number:
       - the engine's live state from /api/monitor (pollBusy, every 750 ms),
       - the stream counter captureStream raises (framesSeen - a chunk arrived, or nothing did),
       - the refusal the reply box raises (pendingRefusal / data-unstrata-refusal),
       - the queue depth the monitor reports.
     The state is also written onto <html> as data-unstrata-chat-status, which is what the CSS gate
     reads - the spinner reset in 4.2 hangs off the same flag, so no frame-owned node is mutated. */
  /* monitorState and queueDepth are shared state in ./src/state.js; writes go through setMonitorState
     and setQueueDepth imported from there. */





  /* P0.2: the runtime word belongs to the bottom-left model card, not to a dark bar over the prompt.
     The pill is mounted as the FIRST row inside the footer chip, so the card reads as two lines:
     [dot + Idle/Reading/Queued/Error] then the model name. The chip is a flex column with
     `overflow: visible`, so no letter is ever clipped. */

  /* ---------- Send stays usable while the engine is Stopped ----------
     The frame disables Send until a model instance reports "ready", and a stopped engine honestly
     reports none. That gate answers "can this be served right now", not "may this message be
     written" - a message raises the engine by itself. So this layer lifts the gate only when the
     run config names weights that exist; every other reason the frame disables Send (an empty
     draft, a bare "/", a streaming Stop button) is kept exactly as it is. */

  /* The send arrow: one stem and one head, drawn in strokes. The sprite's paper-plane carries a faint
     filled path, which is the grey smudge inside the tile; this glyph is contour only. */


  /* ---------- History: its own screen, its own nav item ----------
     The frame's router rewrites an unknown route (#/history -> #/chat), so History is drawn by
     this layer instead of being asked of the router. The list comes from the stored transcripts,
     which the frame never mutates in the DOM. */
  /* The rail's own chat list and the History screen are gone. The frame draws `.nav-recent`
     with its own pin, so a second list of five chats was a duplicate of a feature that already
     exists - it sat outside the rail and looked like a foreign widget. */

  /* ---------- the composer while the engine sleeps ----------
      A stopped engine is not an error: a message raises it. So the field says what is happening in
      plain words, Send stays usable, and the red plates the frame spams for a dead port are cut -
      one system line in the chat is the honest answer, and the host's own auto-raise does the work. */

  /* The frame paints a red plate for every failed request. While the engine is raising, those
     plates are noise the person already sees in the log terminal. They are hidden by CSS through a
     flag on <html> - never removed from the DOM: deleting a frame-owned node is exactly what made
     the frame's error plate fall with the old name in the error plate. */

  document.addEventListener('click', (event) => {
    const button = event.target && event.target.closest ? event.target.closest('.st-composer__bar button') : null;
    if (!button) return;
    if (!/^send$/i.test(str(button.textContent).trim())) return;
    if (enginePhase === 'Running' || enginePhase === 'Starting' || enginePhase === 'Loading') return;
    // The raise is started silently. Loading progress belongs to the engine capsule and the log
    // terminal; writing a system paragraph into the transcript is what duplicated the loading sheet
    // under the composer.
    raiseEngine(null);
  }, true);

  /* ---------- right inspector: generation parameters, AI Studio layout ----------
     The frame has no panel for sampling knobs, so this layer owns one. Values live in
     localStorage and ride along in the generation payload; nothing is sent that the host
     cannot forward. */
  /* Two switches with a real default: the reply language masks CJK out of the box (the three-word
     Reply Language row in the run column is the door now; the legacy `strictEnglishOn` key follows
     it), and Content safety is ON - a stored "false" is the only way to run the suppression route.
     The keys and their accessors live in ./src/state.js. */
  /* Run settings contract. The ranges are the ones the panel shows: Temperature 0.0-1.0, Min-p
     0.0-0.2, Top-k 1-100, Output length up to 65536 (default 65536), and stop sequences ride as a list. */
  /* Content safety is the master of the bypass: Yes is the plain route (`off`), No is the direct
     technical mode (`stealth_code` with the boolean override). Step 7A retired the segmented
     controller - the drawer keeps one Refusal suppression switch, and this sync keeps the stored
     mode honest when the host's choices land. The sync runs on the event, never at module load:
     writing at load would post this window's defaults over the bypass the host already stored. */
  document.addEventListener('unstrata-prefs', () => {
    const wanted = contentSafetyOn() ? 'off' : 'stealth_code';
    if (inspector.bypassMode === wanted) return;
    inspector.bypassMode = wanted;
    void writeInspector(inspector);
  });

  /* Monitor's label row: an icon and a caption on the left, the reading on the right. The icon is a
     sprite symbol (never raw unicode), 16px, and it carries no plate - the glyph is the whole mark. */

  /* A slider readout is printed with the decimals its own step needs: a step of 0.05 must read
     0.05, never a clipped "0.". The digits are tabular in CSS, so the column cannot jitter. */

  /* A two-position switch: Yes / No, one active at a time, the same pill contract as the bypass
     controller. It is a pair of buttons, not a checkbox - the state is read, not guessed. */

  /* The Run settings column. It is a third grid column of `.app`, not a floating sheet: opening it
     pushes the chat column narrower and the bubbles stay centred inside what is left. Nothing here
     is appended to <body>, and every control is a monochrome sprite glyph - no unicode glyph. */

  /* The Run settings column is the third child of `.app`: a real grid column, opened by
     `data-unstrata-inspector="open"` on the root, which the CSS turns into a 340px track. Closing it
     removes the track, so the chat column widens back - no overlay, no fixed sheet, no measured rect. */

  /* the two right drawers are mutually exclusive slide-overs inside `.app` - the layout
     container itself, never <body>. Only one may be open; opening one closes the other. They belong
     to the chat screen, so a door clicked on another route first moves to `#/chat`. */

  const OUTSIDE_EXEMPT = '.unstrata-runpanel, .unstrata-logdrawer, .unstrata-agents, .unstrata-search, '
    + '.unstrata-resize, .unstrata-drawer-resize, .unstrata-tool-settings, .unstrata-tool-search, '
    + '.unstrata-tool-agents, .unstrata-tool-console, .unstrata-toast, .unstrata-modal';
  function isOutsideClick(target) {
    return target && target.closest && !target.closest(OUTSIDE_EXEMPT);
  }

  /* Step 7A: the two right drawers - RUN SETTINGS and Subagents - are LOCKED open. They carry
     multi-field controls (sliders dragged mid-turn, selects, a tag input that commits on blur), and
     a click that lands anywhere in the chat used to slam the plate shut in the middle of a setting.
     They close only through their own enlarged top-right X, through the header door that opened
     them, through Escape, when a second drawer takes the track, or when the route leaves the chat.
     The Console drawer and the search sheet keep the old "click outside closes" behaviour: neither
     holds a control you drag. A DRAG on either resize strip never closes anything: the strips are
     their own exempt controls. */
  const LOCKED_DRAWERS = '.unstrata-runpanel, .unstrata-agents';
  document.addEventListener('pointerdown', (event) => {
    const panel = openPanel();
    if (!panel) return;
    if (panel.matches(LOCKED_DRAWERS)) return;
    if (!isOutsideClick(event.target)) return;
    closeEveryDrawer();
  }, true);

  /* ---------- the generation payload: inspector values merged without losing anything ----------
     The body the frame built is parsed, extended, and re-serialised. A body that is not JSON is
     forwarded untouched, so a request is never rewritten into an empty one. */
  /* A chat request must never reject. The frame throws on a rejected fetch and the frame's error
     boundary replaces the whole screen with the old name in the error plate; a torn socket is
     therefore answered here with a 200 and valid JSON, so the page stays alive and the refusal
     lands inside the message bubble instead of taking the window down. */
  const CHAT_PATHS = new Set(['/api/chat', '/api/chat/stream', '/api/chat/raw', '/v1/chat/completions']);
  /* ---------- the wire fence: this page talks to its own ports only ----------
     The release owns one fixed loopback port - the host on 47931 - and one that is NOT fixed: the
     engine service is
     raised on the first free port of a band that starts at 8080 and runs 64 wide. A page that wrote
     8080 down would both refuse its own engine on a machine where somebody else already owns 8080 and
     wave through that stranger's server. Package 3 retired the voice bridge on 47932 - dictation runs
     natively through the release's own whisper-cli - so that number is no longer waved through either.
     The fence therefore reads the host's claim: until the first
     answer arrives the whole band passes, and from then on only the claimed port does. A request naming
     any other host is answered here rather than sent, so nothing leaves this machine from the UI. A chat
     request is answered with a 200 and a JSON refusal, because a rejected fetch takes the whole screen
     down through the frame's error plate; anything else gets a 403 the caller can read. */
  const LOCAL_PORTS = new Set([47931]);
  const ENGINE_PORT_BASE = 8080;
  const ENGINE_PORT_BAND = 64;
  let enginePortClaimed = 0;
  const enginePortOk = (port) => port === enginePortClaimed
    || (port >= ENGINE_PORT_BASE && port < ENGINE_PORT_BASE + ENGINE_PORT_BAND);
  /* The host's claim, published by the poll that reads the engine facts. After the first answer the
     band narrows to that one number, so a listener on any other port of the band is no longer
     reachable from this page. */
  const setEnginePortClaim = (value) => {
    const port = Number(value);
    enginePortClaimed = Number.isInteger(port) && port >= 1 && port <= 65535 ? port : 0;
  };
  if (typeof window !== 'undefined') window.__unstrataEnginePort = setEnginePortClaim;
  const LOCAL_HOSTS = new Set(['127.0.0.1', 'localhost', '::1', '[::1]']);
  const isLocalTarget = (input) => {
    let url = null;
    try {
      const raw = typeof input === 'string' ? input : (input && input.url) || String(input);
      url = new URL(raw, location.origin);
    } catch {
      return true; // a relative path resolves to this page's own origin, which is one of our ports
    }
    /* The server this page was loaded from is always allowed: in the release that is the host on 47931,
       and a page served from any other loopback port must still be able to reach its own server. The
       fence is about leaving this machine, not about which port number is written down. */
    if (url.origin === location.origin) return true;
    if (!LOCAL_HOSTS.has(url.hostname.toLowerCase())) return false;
    if (url.port) {
      const port = Number(url.port);
      return LOCAL_PORTS.has(port) || enginePortOk(port);
    }
    return url.origin === location.origin;
  };
  const remoteRefusal = (path, chat) => new Response(JSON.stringify({
    error: {
      type: 'offline',
      message: `UnStrata_V2 answers on its own local ports only (47931 and the engine port claimed from ${ENGINE_PORT_BASE}); ${path} is not one of them.`,
    },
  }), {
    status: chat ? 200 : 403,
    headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' },
  });
  const targetPath = (input) => {
    try { return new URL(typeof input === 'string' ? input : (input && input.url) || String(input), location.origin).pathname; }
    catch { return String(input); }
  };
  /* the same permission gate on the wire. Callers that reach the host directly (the folder
     door, the document reader, the frame's own search) are answered here too, so a disabled tool has
     no second path. `POST /api/search` is the web-search alias only when the body names a web query:
     `engine: "web" | "exa"`, or a `query` with no local `q`/`pattern` - the same rule the host applies
     before it forwards to the Exa bridge. A local pattern search is never gated. */
  const toolRefusalResponse = (name) => new Response(JSON.stringify(toolRefusal(name)), {
    status: 200,
    headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' },
  });
  /* ---------- the agent fence: turns, repeats, and the context guard ----------
     A tool loop is three ways to burn the same machine: endless turns, the same command over and
     over, and a tool result big enough to push the KV window out. All three are cut here, at the
     one place this layer owns the wire - the fetch wrapper and the stream reader.
     - MAX_AGENT_TURNS: three iterations inside one user turn. The fourth request goes out with no
       tools at all, so the model has nothing to call and must write the final answer.
     - Loop detection: the signature of the previous call is `name + JSON.stringify(arguments)`. An
       identical call is not run; the turn is stopped with the reason in the bubble.
     - Context guard: a tool result longer than TOOL_RESULT_CAP is cut to 750 + marker + last 750
       before it travels back to the model.
     Today the endpoints this host owns are executed here: `dispatchToolCall` runs the call, the
     guards above decide whether it runs at all, and the result travels back as a labelled turn, so the
     model continues instead of leaving the ask in the bubble. The engine's own MCP frames
      (`finish_reason: "tool_calls"` and the `unstrata_mcp` chunks) read the same guards. */
  const STOP_NOTE = 'Tool loop stopped after 3 turns. Write the final answer now, with no further tool calls.';

  /* ---------- the client tool dispatcher ----------
     The model can ask for a tool; nothing in this release ran one, so the ask stayed in the bubble as
     raw text and the answer never continued. `dispatchToolCall` runs the endpoints this host owns and
     answers a name it does not own with a real error. One request per call, no retry: a refused
     endpoint is reported to the model, not hammered. */
  /* ---------- the permission gate on tool calls ----------
      Settings -> Tools decides what the assistant may use. Three permissions are honored here:
      `shell` (execute_command, run_shell, desktop_action), `web` (web_search, exa_search, web_read_page)
      and `docs` (read_document, doc_extract, read_slice, fast_search, read_skill). Each lives under its own storage key and defaults to on,
      so a machine with no saved switch behaves as it did before.
      A call whose permission is off never reaches the host: `dispatchToolCall` answers it in place, and
      the fetch wrapper answers the same routes for callers that do not go through the dispatcher. The
      refusal is a 200 with a JSON body, not a rejected fetch - a rejection would take the whole screen
      down through the frame's error plate - and it carries the reason the model must read. */
  /* The dialog's own checkboxes are the source of truth while it is open, so their state is mirrored
     into storage on every repaint. A row whose label this layer cannot read is left alone. */

  /* the robot badge counts what is really in flight. `/api/agent/pending` on this host is a
     constant empty list, so the badge could never light. This wrapper raises the in-flight count when
     a tool request leaves and lowers it when the answer arrives - one per call, including a refused
     endpoint - so the header shows the number of processes actually running and returns to 0. */

  /* A tool ask arrives as text (`<tool_call>{...}</tool_call>`, or with attributes on the tag) or as the
     OpenAI `tool_calls` field. A body that is not JSON is an error the model reads, not a silent skip. */

  /* The badge is one line inside the answer it belongs to: mono, muted, one hairline. The sheet this
     package may not touch holds no class for it, so the metrics ride on the node itself. */

  /* The loop: read the ask, guard it, run it, cut the result to the context guard, feed it back as a
     labelled turn, and let the continuation paint. The result travels as a user turn because the host
     accepts that role verbatim; a `tool` role is not part of this release's message contract. */
  const socketClosed = (path, err) => {
    const why = err && err.name === 'AbortError'
      ? 'the request was stopped'
      : (err && err.message ? String(err.message) : String(err));
    const note = 'Inference error: the engine socket closed the connection';
    const frame = { type: 'error', error: 'engine_socket_closed', message: `${note} (${why})`, status: 502, engine: path };
    return new Response(`${JSON.stringify(frame)}\n`, {
      status: 200,
      headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' },
    });
  };
  window.fetch = (input, init) => {
    const path = targetPath(input);
    if (!isLocalTarget(input)) return Promise.resolve(remoteRefusal(path, CHAT_PATHS.has(path)));
    const gated = toolGateFor(path, init);
    if (gated) return Promise.resolve(toolRefusalResponse(gated));
    if (path === '/api/chat/stream' && init && init.body) {
      let parsed = null;
      try { parsed = JSON.parse(String(init.body)); } catch { parsed = null; }
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        // One envelope for every chat path; the rule lives in chatSettingsEnvelope (./src/state.js).
        Object.assign(parsed, chatSettingsEnvelope(inspector));
        // Task 2.1: the next turn is built from versions[active_version] - the shadow rows the
        // frame left behind never travel to the engine, and consecutive answers collapse to one.
        // Turn-level thought scrubbing runs on the same copy: prior answers travel without thinking.
        parsed.messages = scrubTurnThoughts(serializeVersions(Array.isArray(parsed.messages) ? parsed.messages : []));
        // Task 2.3: the composer trims a draft before sending. The textarea still holds the blank
        // lines the user typed, so the payload gets the untrimmed text back - \n and \n\n survive.
        const ta = document.querySelector('.composer textarea, .st-composer textarea, textarea.st-input');
        const raw = ta ? str(ta.value) : '';
        if (raw && raw !== raw.trim()) {
          for (let i = parsed.messages.length - 1; i >= 0; i--) {
            const msg = obj(parsed.messages[i]);
            if (msg.role === 'user' && frameText(msg) === raw.trim()) {
              // A turn that carries parts keeps them: the words go back untrimmed, the picture stays
              // where it was attached.
              parsed.messages[i] = Array.isArray(msg.content)
                ? { ...msg, content: msg.content.map((p) => (obj(p).type === 'text' ? { ...p, text: raw } : p)) }
                : { ...msg, content: raw };
              break;
            }
          }
        }
        if (inspector.system.trim()) {
          const messages = Array.isArray(parsed.messages) ? parsed.messages : [];
          if (!messages.some((m) => obj(m).role === 'system')) {
            parsed.messages = [{ role: 'system', content: inspector.system }, ...messages];
          }
        }
        // The fence counts iterations inside ONE user turn: a fresh user message resets the counter,
        // the signature and the block. Every chat request after that is one iteration of the loop.
        const lastMsg = obj(parsed.messages[parsed.messages.length - 1]);
        if (lastMsg.role === 'user') {
          setAgentTurns(0);
          setLastToolSig('');
          setToolLoopBlocked(false);
        }
        setAgentTurns(agentTurns + 1);
        if (toolLoopBlocked) {
          // Nothing to call: the tools are off the wire, and the stop note rides as one system turn
          // (added once, so a blocked turn never stacks a new note per request).
          delete parsed.tools;
          delete parsed.unstrata_mcp;
          if (!parsed.messages.some((m) => str(obj(m).content).startsWith(STOP_NOTE))) {
            parsed.messages = [...parsed.messages, { role: 'system', content: STOP_NOTE }];
          }
        }
        setLastChatPayload(parsed);
        rememberSession(parsed);
        /* The model needs the clock to the second. The stamp rides only the WIRE copy of the last
           user message: earlier turns stay byte-identical, so the KV prefix of the dialogue is not
           invalidated, and the transcript on disk stays clean - `rememberSession` above already
           stored the unstamped text. */
        init = { ...init, body: JSON.stringify(stampedWire(parsed)) };
      }
    }
    const res = origFetch(input, init);
    if (CHAT_PATHS.has(path)) {
      return res.then((r) => {
        if (r.body) {
          try { void captureStream(r.clone()); } catch { /* the clone is optional; the frame keeps the original bytes */ }
        }
        return r;
      }).catch((err) => socketClosed(path, err));
    }
    /* `/api/agent/tools` is read by the native Settings pane (./src/native.js), which reads `tools` and
       paints the host's own sentence when the host refuses. The completion this block used to add -
       `groups`, `search.provider`, `browser`, `custom` - belonged to the legacy the frame tools screen, and
       forcing a 200 here hid a refusal behind an idle caption. It is gone: the tool list reaches the
       pane as the host answered it. */
    return res;
  };

  /* The same fence on XMLHttpRequest. The frame uses fetch, but a chunk that reaches for XHR must not
     be the one that leaves the machine: a remote address is rewritten to this host's own refused path,
     so the request stays on a loopback port this release answers. */
  const xhrOpen = XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open = function (method, url, ...rest) {
    const target = isLocalTarget(url) ? url : '/api/offline';
    return xhrOpen.call(this, method, target, ...rest);
  };

  /* ---------- the the host app reconnect watchdog is cut off at the source ----------
     The frame opens an EventSource on /api/events and, on any error, declares the host "offline"
     and re-opens it; its Retry button reloads every screen. That is the old host's machinery, and
     a single torn event stream must not put the whole interface into a reconnect storm. The error
     listener is never installed, so the app stays live; the engine's real state is reported by this
     layer's own polls and by the capsule in the header. */
  const origEventSource = window.EventSource;
  if (origEventSource) {
    window.EventSource = function (url, options) {
      const source = new origEventSource(url, options);
      if (String(url).includes('/api/events')) {
        const add = source.addEventListener.bind(source);
        source.addEventListener = (type, handler, opts) => {
          if (type === 'error') return;
          return add(type, handler, opts);
        };
        /* The drop is still reported - to this layer, not to the frame. Without this listener a torn
           stream left no trace anywhere, so "Idle" looked like a healthy host. One report per source:
           a reconnecting stream fires `error` on every retry, and that must not spam the pill. */
        let reported = false;
        add('error', () => {
          if (reported) return;
          reported = true;
          reportTransport('/api/events', 'the event stream dropped', 0);
        });
        add('open', () => {
          reported = false;
          succeedTransport('/api/events');
        });
      }
      return source;
    };
    window.EventSource.prototype = origEventSource.prototype;
  }

  /* ---------- the reply receiver: every chunk shape is understood ----------
     The frame parses one JSON line per frame and reads `frame.text`. The engine speaks OpenAI
     SSE (`data: {"choices":[{"delta":{"content":...,"reasoning_content":...}}]}`), and this app's
     proxy forwards both formats. So the receiver takes the delta from whichever key carries it -
     `text`, `delta.content`, `delta`, `choices[0].delta.content` or `content` - and writes the
     answer into the bubble as plain text while the stream runs. The frame's own render wins as
     soon as it paints real text into the bubble; a refusal with no answer becomes an error plate
     instead of a blank bubble. Nothing is parsed outside try/catch and nothing throws. */

  /* The reply is drawn in the hidden root, pinned over the bubble it belongs to. The bubble's own
     children are never touched, so the frame clearing them cannot throw inside the frame's error plate. */

  /* A second generation is read into a private buffer instead of the live bubble: the frame owns
     the bubble, and a regenerate must land as a NEW version, not as a rewrite of the old one. */

  /* ---------- Task 2.4: LaTeX through the frame's own KaTeX ----------
     The chunk exports renderToString; its stylesheet is injected into the hidden root so the
     glyphs exist there too. $$ ... $$ renders in displayMode (a centred block), $ ... $ renders inline
     without breaking the surrounding words, and fenced code is never touched. If the chunk is not
     there, the raw source stays on screen - a missing font must not swallow the formula. */

  /* Text goes in as DOM nodes, never as innerHTML: the reply is untrusted engine output. Newlines
     survive because the hidden root keeps white-space: pre-wrap on every text block. */

  /* ---------- a diff is a foldable block, not a wall of text ----------
     A fenced block whose language is `diff`, or whose lines are +/-, is read out of the frame's
     `pre` and painted in this layer's own <details> island right after it. The frame's block is
     marked and hidden by CSS - never removed: pulling a frame-owned node out of its parent is what
     falls through the frame's error plate. The fold state is remembered per file in
     `unstrata.diffOpen.v1`, so a reload keeps every block exactly where the person left it. */

  /* A block with no file name in its header is keyed by its own content, so its fold state survives
     a re-render of the same text and does not collide with another block. */

  /* ---------- Task 2.1: tree branching - one message, several versions ----------
     A message is { id, role, active_version, versions: [...] }. The frame paints one row per
     generation, so the versions of a turn are the consecutive assistant rows that follow the same
     user turn: the FIRST row stays on screen as the message, the rest are marked and hidden by CSS
     - never deleted, because the frame owns them and deleting is what crashed the frame's error plate.
     A compact switcher under the bubble steps through the versions; switching repaints the bubble
     at once. Only versions[active_version] ever leaves the machine: the request body is collapsed
     here and the session file is rewritten under the same rule. No new chat session is created. */
  /* versionStore is shared state in ./src/state.js: the edit pass and the composer's delete path
     both read the same Map. */

  /* Editing a sent prompt cuts the transcript: turns above `transcriptCut` stay, everything from the
     edited prompt onward leaves the request, the rail copy and the file. `null` means no cut. The
     binding lives in ./src/state.js, and both writers use setTranscriptCut imported from there. */

  /* Turn-level thought scrubbing: the reasoning of a COMPLETED turn must not ride into the next
     request. A carried-over thinking block is what makes a model re-reason from scratch on a simple
     question, so prior assistant frames travel as the final answer only: the thinking markers are
     cut out of the text, and the separate reasoning channel (`reasoning`, `reasoning_content`) is
     dropped from the frame. The turn in flight is never touched - it is not in this array yet.
     Nothing is rewritten in the transcript or the rendered thread; this is the wire copy only. */

  /* Consecutive assistant messages collapse into one message carrying the active version, so the
     next turn is serialized as the text the user is actually looking at. */
  function serializeVersions(messages) {
    let turn = 0;
    const out = [];
    for (const m of arr(messages)) {
      const msg = obj(m);
      if (!msg || typeof msg.role !== 'string') continue;
      if (msg.role === 'user') {
        turn += 1;
        if (transcriptCut !== null && turn > transcriptCut) continue;
        out.push(m);
        continue;
      }
      if (transcriptCut !== null && turn > transcriptCut) continue;
      const text = activeText(turnKey(currentSessionId(), turn));
      if (msg.role === 'assistant') {
        if (out.length && obj(out[out.length - 1]).role === 'assistant') continue;
        out.push({ ...msg, content: text || str(msg.content) });
        continue;
      }
      out.push(text ? { ...msg, content: text } : m);
    }
    return out;
  }

  /* The newest assistant turn still on screen. A turn below it is history, and its versions are the
     ground the later turns stand on. */

  /* dropping the version the person is reading. The list loses that entry and the display
     moves to the version before it; when a single version is left the plate hides itself (CSS keys on
     `data-count`). The transcript on disk is rewritten in one write, so the file carries exactly the
     version that is on screen. */

  /* The request for a regenerated turn: everything up to that turn's user prompt, with every
     earlier answer replaced by the version the user is currently reading. */

  /* ---------- sessions on disk ----------
      A chat is a file in the host's sessions folder, written when a real user message exists. "New chat"
      never touches the disk, and this browser holds no copy of a conversation: ./src/sessions.js reads
      the host's list and keeps it in memory, so there is nothing to mirror and nothing to migrate. */
  /* Task L.1: the profile carries no keys this UI does not own. A conversation is a file on the host, so
     the browser copies the old frame left behind are dropped here instead of carried forward, and a
     `legacy.` key that appears later is removed rather than renamed. */
  const DEAD_KEYS = ['unstrata.sessions.v1', 'unstrata.transcript.v1', 'unstrata.session.id', 'unstrata.tools.shell.v1', 'unstrata.tools.web.v1', 'unstrata.tools.docs.v1', 'unstrata.tasks.v1', 'unstrata.telemetry.v1', 'unstrata.telemetry.footprint', 'unstrata.drawerWidth.v1', 'unstrata.sidebar.v1', 'unstrata.sidebar.rail.v1', 'unstrata.prefs.v2', 'unstrata.shortcuts.v1', 'unstrata.diffOpen.v1', 'unstrata.versions.v1', 'unstrata.inspector.v1', 'unstrata.themeMode.v1', 'unstrata.theme.v1', 'unstrata.bg', 'unstrata.palette.v1'];
  function purgeForeignStorage() {
    try {
      const doomed = [];
      for (let i = 0; i < localStorage.length; i += 1) {
        const key = localStorage.key(i);
        if (!key) continue;
        if (DEAD_KEYS.indexOf(key) >= 0) doomed.push(key);
      }
      for (const key of doomed) localStorage.removeItem(key);
    } catch { /* storage is off */ }
  }
  purgeForeignStorage();

  /* ---------- Task 1.2: a ghost conversation never reaches the rail ----------
     A chat that was never written has no file, so the host's list carries no row for it. The rail marks
     a link whose id is not in that list (`cutGhostRail` in ./src/chat-render.js) and CSS hides the row;
     nothing is deleted, because removing a node another layer owns is what crashed the frame's error plate. */

  /* A frame's words and the transcript copy of a frame come from ./src/chat-render.js: `frameText`
     reads what a turn says (a picture part contributes nothing), `textFrame` drops the bytes so the
     session file stays words. Both are needed here because the draft check and the session merge run
     in this layer. */
  function userText(parsed) {
    const messages = arr(parsed.messages);
    const last = messages.filter((m) => obj(m).role === 'user').pop();
    const content = frameText(last);
    return content.trim() ? content : '';
  }

  /* ---------- the transcript is never shortened ----------
     Compaction is a wire-only transform: `prepare_prompt` in api.rs collapses the oldest turns into
     one `[CONVERSATION_DIGEST]` frame in the copy that leaves for the C++ engine, and on nothing
     else. The invariant this layer holds is the other half of that: the JSONL file keeps EVERY turn,
     so scrolling to the top of a long chat still shows the first message and an old turn can still be
     read. The merge reads two sources - the transcript the host holds for this chat and the outgoing
     wire copy - drops any digest frame, and writes the union back. A digest frame is a prompt artifact,
     never a turn, so it is never stored. */

  function rememberSession(parsed) {
    const text = userText(parsed);
    if (!text) return;
    // A real user message is the moment a draft stops being a draft: this is the only place a chat is
    // written, and the rail row appears with it.
    document.documentElement.dataset.unstrataDraft = 'false';
    const id = currentSessionId() || `chat-${Date.now()}`;
    // Which chat this window shows is a choice the host stores, not a key in browser storage.
    void writeUiPref('sessionOpen', id);
    // Never overwrite a transcript with a shorter payload: the host's transcript and the request messages
    // are merged, and the host keeps the union it is given. A compacted wire copy therefore cannot
    // rewrite the file into a fragment of the conversation.
    const storedMessages = sessionBody(id).filter((m) => !isDigestFrame(m));
    let transcript = mergeSessionFrames(id, [storedMessages, arr(parsed.messages).map(textFrame)]);
    if (transcriptCut === null && transcript.length < storedMessages.length) {
      // Without a cut the union may only grow; with a cut the deletion IS the transcript.
      transcript = storedMessages.filter((m) => obj(m).role !== 'system' && !isDigestFrame(m));
    }
    const title = sessionTitle(id) || text.split('\n')[0].slice(0, 60) || 'Untitled chat';
    void api.post('/api/sessions/save', { id, title, messages: transcript }).then((answer) => {
      if (obj(answer).written === true) {
        savedSessions.add(id);
        rememberChat(id, transcript, title);
      }
    });
  }

  /* the merge is turn-keyed. An assistant turn contributes exactly one frame - the version
     the person is reading - and a frame the person deleted (`droppedFrames`) never comes back: the
     host transcript still holds the dropped rows, so a content-keyed union would carry them into
     the file again on the next write. The cut is matched by frame identity, not by turn number,
     because the file keeps counting the hidden rows. */

  /* The transcript this layer writes after a deletion: read back from the rows that are still on
     screen, so a hidden (ghost) turn cannot come back, and an assistant turn carries exactly the
     version the person is reading. Rows are hidden by attribute, never removed: a dropped turn is masked
     by the ghost flag, which keeps the frame quiet. */

  /* One save of the chat on screen: the host transcript and the rows this window painted are written
     together, so a deletion never leaves the file holding a turn the screen dropped. */

  /* ---------- a forced save of the chat that is on screen ----------
     The header diskette and Ctrl + S write the active session immediately, without waiting for the
     next turn. The payload is the union `saveActiveSession` in ./src/chat-render.js builds: the host
     transcript plus the rows on screen, never a system frame, never a digest frame, and never
     shorter than what the file already holds. A draft with no turns writes nothing and reports false. */

  /* A diskette is not in the frame's sprite, so it is drawn here: the shell, the shutter slot and
     the label plate, stroked in the current ink with no fill. The glyph is 16px, the size the pencil
     already carries in the header. */

  /* The click answers in two steps: the write, then a 1.5s acknowledgement on the tile - the diskette
     becomes a check mark and the note says "Session saved". A second click while a write is in flight
     is dropped, so a held chord never posts two copies of the same transcript. */

  /* ---------- lazy chat: a draft is not a session ----------
     "New chat" must not write anything. The window clears what it painted, drops the stored open-chat id
     and marks itself a draft; the host holds no row for a chat it never wrote, so the rail shows nothing
     for it. No POST goes out and no file is created:
     the file and the rail row appear only when the first real message is sent, which is
     `rememberSession` - the only writer in this layer. */

  /* the frame owns the textarea, so the value goes through the prototype setter (the same path the send
     watchdog uses) and one `input` event tells the frame the draft changed. */

  /* ---------- editing a sent prompt ----------
     A pencil on the user's bubble puts the prompt back into the composer and cuts everything after
     it. Rows are hidden by attribute, never removed: the frame keeps its children, and the
     outgoing request is cut by `serializeVersions`, so the old turn never travels to the engine. */

  /* ---------- the trash beside the pencil ----------
     One tile per user bubble, appended after the pencil in the bubble's own flow - the same mounting
     rule as the pencil: a node of this layer inside a container this layer anchors, never a frame
     node pulled out. A click rolls the branch back to the turn before: the chosen prompt and every
     row after it are hidden with the ghost flag (the frame keeps them, which is what keeps the error
     boundary quiet), the wire copy is cut, the version history of the dropped turns is pruned, and
     the file on disk is rewritten in one atomic write. */

  /* ---------- inline rename of the chat title ----------
     The pencil swaps the title in place: the heading keeps its own text node and the field takes its
     place while it is being edited. The heading is frame-owned, so only the TEXT of its own nodes is
     written - a text node's value - and no node is ever removed from the container, which is what
     threw in the frame's error plate. The new name goes to the host, to the header held in memory and to the
     rail row, so the header and the sidebar agree without a reload. */

  /* The heading carries the frame's text plus our own box appended into it. Only the frame's text
     nodes are written; anything this layer painted is skipped, so the pencil never erases itself. */

  /* POST is what the rename contract names. The host answers this path with PATCH only
     (`compat.rs:2415`), so an unanswered POST is retried EXACTLY once as PATCH and never again - no
     retry loop on a dead endpoint. A refusal is reported, not swallowed: the reason rides the pencil. */

  /* ---------- inline Ctrl + F search inside the open chat ----------
     A compact bar in the chat header, not a panel: one field with the magnifier, up and down, a
     counter, a cross. The needle is matched against every `.st-msg` row of the ACTIVE chat. Rows
     folded by the virtual window still hold their text, so a hit far above the viewport is found,
     unfolded and scrolled to. Nothing in the transcript is rewritten: the accent is a temporary
     attribute on the row, removed when the bar closes. */

  /* ---------- the needle is searched in the transcript array, not in the painted window ----------
     The virtual window folds rows with `content-visibility`, so searching `querySelectorAll('.st-msg')`
     alone reads only the fifteen rows near the scroll position. The full transcript of the active
     session - the transcript held in memory plus the rows on screen - is the search space instead: a turn is
     matched in memory, then paired with the DOM row that carries it, unfolded and scrolled to. A word
     in the FIRST message of a 500-turn chat is therefore found. */

  /* Icons come from the frame's own sprite (/icons/sprite.svg), the same set the Tauri app renders:
     i-search, i-clock, i-sliders, i-check, i-trash, i-x, i-pencil, i-folder-plus, i-chevron. Our
     tools use those symbols instead of hand-drawn paths, so the overlay matches the rail exactly. */


  /* Console door: a prompt caret `>_` drawn as two strokes. The sprite has no terminal symbol, so
     this is the only hand-drawn glyph in the header cluster - monochrome, `currentColor`, no glyph. */

  /* Run settings door: three slider tracks with one knob each, strokes only (`fill: none`,
     `stroke: currentColor`). The sprite's gear symbol ships a faint filled disc, which is what made
     the door a black blob on a dark plate; this glyph is a contour, so the door is
     transparent at rest and readable on any canvas. */

  /* Subagents door : a robot glyph - head box, two eyes, an antenna, two ears - drawn as
     strokes only. The frame's 4-squares glyph and the word "Subagents" are out of the paint; the
     count rides a small badge pinned to the glyph's bottom-right corner, inside the button itself.
     The glyph itself is built in ./src/dom.js (`robotGlyph`); the dead outline copy here is
     gone. */

  /* Tools go to the right edge of the header in a fixed order: the app mark, Search, Settings. They
     are drawn in the hidden root and pinned to the frame's own Subagents button, which is the
     control that opens the right side panel - so the whole cluster shares that button's vertical
     level instead of floating a pixel above or below it. The frame's button stays where the frame put
     it; no node is ever moved out of the the frame tree. */

  /* ---------- the sidebar's icon axis ----------
     The bottom dock is gone. The nav axis is the only icon column: Models, Monitor, Skills, Tasks,
     App settings and Theme are rows of `.nav__bottom`, painted once by ./src/native.js, and the engine
     status plus the live GPU/RAM plate close the column in `.nav__foot`. The Console door is a header
     door, so no glyph is painted twice. */

  /* The App-settings row is a nav row, and its state is the route: `#/settings` (or
     `#/chat?settings=1`) is what lights it, the run inspector never does. */

  /* R.3: the window controls ask the host for one WM_SYSCOMMAND. A host with no window handle
     answers windowSeen:false; the buttons then go disabled with the reason in the tooltip instead of
     painting controls that do nothing. The OS caption keeps working either way. This release ships
     no caption buttons in the overlay, so the dead caller is gone; the host route stays. */

  /* Composer toolbar order: [+] -> [mic] -> [/] -> cue toggle, then the frame's own Mode and Thinking
     selectors and Send. The slash chip is drawn in the hidden root and placed right after the mic;
     clicking it types "/" into the composer through the field's own input event, which is what the
     chip menu watches for. */

  /* The composer's own toolbar is the anchor. The textarea is NOT an anchor: when the mic button is
     absent (a browser without dictation) anchoring to the field put the slash door over the middle of
     the prompt text, which is the "the slash flew somewhere" defect. A missing toolbar hides the door
     instead of dropping it onto the canvas. The anchor is read through `composerSlot()` in
     ./src/dom.js; the dead wrapper that only picked between mic/add/bar is gone. */

  /* the slash door is its own button, sitting BETWEEN [+] and [mic]. The sprite has no slash
     glyph, so the door draws the character it opens: one diagonal stroke, currentColor, no plate. */

  /* the completion cue is a notification bell, and it lives in the header, not in the composer.
     Muted is the bell with a strike through it - the same shape, one extra stroke. */

  /* The thinking shortcut sits in the right cluster beside the mode select and reads the same value
     the Run settings column shows. It is a native select, so keyboard and screen readers work. */

  /* ---------- New chat: clear the screen, write nothing ----------
     A draft is not a chat: the stored open-chat id is cleared, and the disk stays untouched until a
     real message exists, which is the moment `rememberSession` writes. */
  document.addEventListener('click', (event) => {
    const label = str(event.target && event.target.textContent).trim().toLowerCase();
    if (!/^new chat/.test(label)) return;
    void writeUiPref('sessionOpen', '');
  });

  /* ---------- Task 4.4: the engine log is a drawer, not a console on the screen ----------
     The live view of the loader stays useful, but it no longer sits in the middle of the Models
     screen: it is an on-demand slide-over, opened by the `>_` door in the chat header
     or by the quiet "View error log" door on the engine card. While it is closed nothing is
     polled at all - a request every second for text nobody is reading is pure cost. Clear empties
     the drawer; the log on disk is never touched. */
  /* The log facts are shared state in ./src/state.js (logsSeen, logsStatus, logsSource, logsCleared,
     logsOpen, logsFollow); every write goes through the setters imported from there, so the Logs
     drawer and the engine panel read one set of values. */

  /* The right panel is mounted inside `.app` - the layout container the screen lives in - and the
     stylesheet makes it a real grid track. Nothing is appended to <body>, so a drawer is a child of
     the layout, not a detached plate over the window. */

  /* ---------- the right column is a real, resizable track ----------
     Opening a panel takes a grid column, so the header's icon cluster, the chat column and the
     composer move left together instead of sitting on top of the panel. The width is dragged on the
     panel's own left edge, clamped to 260..520px, and remembered. */
  writeDrawerWidth();

  /* One attribute decides whether `.app` has a third track at all; the drag strip is anchored into
     whichever panel is open, so the handle always belongs to the panel it resizes. */

  /* the console is a right slide-over on the chat screen, exclusive with Run settings. The
     button stays in the header on every route, but opening the drawer moves to `#/chat` first, so a
     log never hovers over someone else's screen. It reads the worker's own log even when the engine
     is stopped; closing it stops the poll. */


  /* ---------- the sidebar's own history sections ----------
     The rail's middle was a void: the frame paints sessions only when they exist on disk. Two
     sections are mounted at the top of the rail's own scroll container - Pinned and Recent - plus a
     toggle that decides whether Recent is painted. Pinned ids and the toggle live in localStorage;
     the rows come from the host's own index (/api/projects), so nothing is invented. */

  /* A timestamp is read as words, not as a clock. The label is short on purpose: it rides at the
     right edge of the row, so a long phrase would push into the chat title.
     - under 2 minutes - "just now"
     - under an hour  - "Xm ago"
     - under a day    - "Xh ago"
     - one or two days - "yesterday"
     - older          - a short date, "10 Nov" */

  /* ---------- the clock: format, seconds, and the stamp the model reads ----------
     Three formats under `unstrata.timeFormat.v1`. Seconds are part of the reading: without them two
     replies a minute apart look identical. The relative words above stay for the rail; a chat row
     carries an absolute clock. The stamp the model reads is written by ./src/chat-render.js
     `stampedWire`, which is the only place that sentence exists - see the clock block there. */

  /* A row's own clock: the moment this layer first saw it. A transcript restored from disk has no
     live clock, so it falls back to the host's `updatedAt` for that session - a real number from the
     file, never an invented one. */

  /* ---------- project folders ----------
     `GET /api/projects` answers the real `Release\data\projects.json` (compat.rs:1485): rows with a
     `folder` go to `folders`, the rest to `unfiled`, and `declared` lists the folder names on disk.
     `POST /api/projects` (compat.rs:1543) writes that file atomically and answers 200 with
     `{"ok": true, "written": true}`; `touch_project` carries an existing folder over when a session
     is saved or renamed, so a binding written here survives both. The browser copy stays as the
     offline fallback for a host that is not reachable. */

  /* The write goes to the host. A 200 with `written: true` means the index on disk changed, so the
     rail re-reads it instead of trusting the browser copy; anything else leaves the local store as
     the fallback and is not retried. */

  /* The rail's chat list comes from the host's own index on disk (`data/sessions/*.jsonl`), not from
     the browser copy. `/api/projects` answers a constant `{folders:[],unfiled:[]}`, so the rail used
     to paint one localStorage row while 33 real sessions sat on disk unread. Each row carries the
     host's id, title and updatedAt, and clicking it opens `#/chat/<id>`. */

  /* ---------- the Subagents door ----------
     The frame ships its own `.chat-agents` button on the chat screen; that button is restored to the
     paint and its label carries the live count. On routes that ship no such button, the header door
     opens this list instead. The panel is mounted inside `.main` - the screen's own container - and
     carries `data-unstrata-ignore`, so the observers skip it. Nothing is appended to <body>. */

  /* The badge is the counter. It reads the host's answer first and falls back to the tool calls this
     layer has in flight, so a tool that is really running lights the door even though this host
     reports no subagents. It is painted without a fetch, so it lights when a call starts and goes back
     to 0 when the answer arrives. The badge is a bare number - the parentheses were the noise. */

  /* The count is the host's answer from /api/agent/pending, never a guess. The native button's label
     is rewritten as a LEAF text node only, so the frame keeps its element and its handlers. */

  /* the three right slide-overs belong to the chat screen only. Leaving `#/chat` closes them
     all, so no drawer ever hovers over Models, Monitor or Skills. */

  /* Hardware numbers belong to the Monitor screen: it reads /api/monitor, which answers real VRAM,
     temperature, power and CPU load from nvml.dll and the Win32 kernel. The overlay strip that used
     to be painted over every screen is gone - it was text lying on top of the charts. */

  /* ---------- retired: the chat-footer telemetry strip ----------
      The Monitor screen once carried a sheet of checkboxes duplicating the composer strip's switches,
      and those switches then moved to App Settings -> Appearance. Block 3 removed the strip, the
      switches and their host key together: the hardware percentages live on the sidebar plate and the
      generation speeds ride the top bar. Nothing is built and nothing is mounted here. The Monitor
      screen is the dashboard: metric cards and charts, nothing below them. */

  /* ---------- the task block: opens on /plan or /goal ----------
       The host has no plan/goal machinery (compat answers {plan:null, goal:null}), so this block is
       honest: it lists what the command asked for, keeps the state in localStorage, and the user
       marks the rows. A plan/goal frame from the stream feeds the same list. */

  /* The frame's Tasks heading carries a `navcount` chip that counts chats needing attention, not the
     task list under it, so it can read "1" while the list says "No tasks yet". The chip is marked from
     the list this layer can actually see: when the panel shows its empty message the chip is hidden by
     CSS, and when tasks are listed the chip is painted in the muted ink instead of the warning tint.
     While the heading is collapsed the list is not in the DOM, so nothing is claimed about the chip. */

  /* ---------- the Storage screen names this release's own folders ----------
     The Storage tab prints where the weights and the conversation files live. A path naming somebody
     else's tree - `Documents\Legacy`, `%LOCALAPPDATA%\Legacy`, `C:\Legacy` - is rewritten in place to
     the folder this host actually answers: the models folder is `disk.modelsDir` from `/api/runtime`,
     which the host prints as `Release\models`, and the data folder is this release's own `Release\data`.
     Only text nodes are rewritten; no node is created, moved or removed, and the word UnStrata is never
     touched, because a legacy path always carries a separator before the folder name. */

  /* The composer command that opens the block. The frame's slash menu runs its own commands; this
     only watches the text, it never edits the composer. */

  /* ---------- Task 1.2: the duplicate sidebar dock is purged ----------
     This layer used to build a second "Tasks" + "Workspaces" block in the hidden root and pin it
     below .nav__scroll, i.e. underneath the model card. The frame already draws exactly one top
     structure (New chat, Tasks, Workspaces) and one footer (model card, Skills, Monitor, Models,
     More, theme toggle), so the second block was a duplicate, not a feature. Nothing here replaces
     it: conversation search stays in the header door, session listing stays in the frame's own
     Workspaces section. relTime() went with it - it had no other reader.
  */


  /* ---------- Task C1.2: slash commands as inline chips ----------
     The old "/" sheet opened the task list for every command, which reads as a wall of prose. Each
     command is now one row carrying the frame's own icon, and it acts instead of explaining.
     Only four commands are offered, because only four do something on this machine:
     - /clear    - drops the hot answer-version context of the open chat;
     - /models   - the Models screen;
     - /monitor  - the hardware dashboard;
     - /settings - Settings (the frame rewrites this route to #/chat?settings=1).
     The old sheet's `/plan` ("Blueprint"), `/research` and `/tune` are gone: they named upstream
     host-app features, and `/tune` opened our own drawer under a name that did not match the screen. */

  /* The hot context is the answer-version history this island carries for the open chat. Dropping it
     never touches the session file on disk: the conversation stays, the alternate answers go. */

  /* A one-line note above the composer. It is the only place a command reports what it did, so a
     click never leaves the person guessing whether anything happened. */




  /* ---------- Task C2.2: a cue when the answer lands ----------
     The person's own sound design lives at Release\ui\sounds\ - four OGG profiles: Pie, Pie_V2,
     Sun, Sun_2. The choice is stored under `unstrata.soundProfile.v1`; `none` is silence. The master
     switch next to the mic (`unstrata.sound.v1`) still decides whether any cue plays at all.
     Decoding goes through Web Audio: the host serves these files as `application/octet-stream`, so
     the bytes are fetched and decoded rather than sniffed by an <audio> element. */
  /* Master volume for the completion cue: 0..200%, step 5, default 80%. It is a percentage, so the
     gain a cue actually gets is `volume / 100` - 200% is gain 2, which Web Audio allows on a GainNode.
     The value is stored under `unstrata.soundVolume.v1`; a stored value outside the range or a
     non-number falls back to the default rather than being trusted. The binding, the key and
     clampVolume all live in ./src/state.js, which composer.js reads from the same place. */
  /* The folder door asks the command runner (the same runner `POST /api/tools/execute` forwards to)
     to open the directory in Explorer. The path is not left relative to Explorer's own guess:
     `cmd.exe /c start "" "%CD%\Release\ui\sounds"` resolves the folder against the runner's working
     directory, which is this release's project root, so the door cannot land on some other folder.
     When the runner is not listening the answer is honest: the path is shown, nothing is pretended. */

  /* ---------- the sound profile selector, inside the Settings pane ----------
     Settings is the frame's own screen; the field is appended into its body stack as a card of the
     same contract, so it lands in the same column as Appearance instead of floating over the window.
     A preview button plays the chosen OGG right there - the choice is checked before it is trusted. */

  /* The dialog's active tab is mirrored onto <html> as `data-active-tab`, so CSS can bind the cards this
     layer paints to the tab they belong to. The value is read from the frame's own selected tab; the
     frame is never modified and no node is removed. A hint - the tab that was just clicked or keyed -
     is read first: the frame flushes `aria-selected` after the handler runs, so the selection the user just
     made is the only trustworthy answer in that frame. */

  /* The three cards this layer paints belong to Appearance and nowhere else. The gate is enforced
     twice on purpose: the stylesheet hides them under any other tab, and this sweep writes
     `display: none` into the inline style of every card, so a card cannot be brought back by a later
     rule or by a re-mount that raced the tab change. Nothing is removed from the tree - the node keeps
     its place and the anchor pass brings it back by clearing the inline display. */



  /* A tab activation is mirrored twice: once in the same frame, read from the tab that was just
     activated, and once on the next frame, read from whatever the frame finally marked as selected. The
     first pass is what stops an Appearance card from surviving under the tab the user just switched to;
     the second pass reconciles the mirror with the frame's own attributes. Only the attribute on
     <html> is written - nothing in the frame is touched and no node is removed. */


  /* A card is mounted once per class. If a node with that class already exists - an earlier pass, or a
     reload that lost the variable holding it - the existing node is reused and repainted, never copied. */

  /* The dialog renders every pane and hides the inactive one with `hidden`, so a plain
     `.settings-body` lookup always returned the first body - the Appearance one - even while Models or
     Tools was selected, and the cards this layer paints were mounted into a pane nobody opened. The
     resolver takes only a body that is displayed and whose pane is displayed. */

  /* Appearance owns these three cards. Any other tab must not see them, so the gate is decided from the
     live selection, not from a cached attribute. */

  /* One card, one place. The node is reused, mounted into the displayed Appearance body, or hidden and
     dropped from the registry. It is never copied and never pulled out of the tree. */


  /* the sound block no longer lives in the centred app-settings dialog - it is built inside
     the Run settings drawer (`buildInspector`). This function only drops the old modal card, so a
     dialog restored from a previous session does not keep a duplicate control that writes the same
     key. Nothing is appended to the dialog anymore. */

  /* ---------- three separate typefaces ----------
     Interface, chat prose and code/terminal text are three choices, three storage keys and three CSS
     variables on `<html>`: `--st-font` (the family the frame draws its chrome with), `--st-font-chat`
     (message bubbles, added by this pass) and `--st-font-mono` (pre/code blocks, the log terminal and
     monospace badges). A generic keyword (`system-ui`, `monospace`) is written unquoted - quoting it
     would turn it into a made-up family name - everything else is quoted and keeps its fallback stack.
     The values are set inline with `!important`: `01-theme.css` pins the same variables with
     `!important` in the stylesheet, and an inline important outranks a stylesheet important, so a
     picked family actually reaches the screen. */
  /* ONE canonical list for all three selects. Any family can be chosen for chrome, for chat prose and
     for code - the three rows read the same array. `stack` is written verbatim for the two multi-family
     entries; a single family keeps its generic fallback, so a face that is not installed still resolves. */


  /* Typography card in the app settings dialog (Appearance pane). Three selects, one row each; a
     change writes the key and repaints the variables in the same frame, so the screen follows the
     choice before the dialog is closed. */


  /* Date and time format: a card in the app settings dialog, mounted into the dialog's own body.
     The sample under the select is the format itself, so the choice is read, not guessed. */


  /* Language and safety card in the app settings dialog. Two switches, both defaulting to Yes:
     Strict English pins an ASCII-only invariant in the prompt, Content safety decides whether the
     plain route or the technical bypass runs. The same state the run drawer shows. */


  /* Both places show one state: the drawer switch and the dialog switch repaint from storage, so a
     change in either is visible in the other on the next paint. */

  /* ---------- Task C2.1: dictation through the framed whisper ----------
     Release\bin\whisper-cli.exe and Release\models\whisper-base.bin are not on this disk yet, so the
     route answers honestly and the mic keeps the browser's own dictation until whisper is installed.
     The capture is 16 kHz mono PCM resampled in the browser and sent as WAV bytes. */

  /* The frame owns the mic button and runs the browser's SpeechRecognition on it. While whisper is
     installed the hidden root takes the click in the capture phase and hands it to the local pipeline;
     while it is not, the frame's own dictation keeps working untouched. */

  /* ---------- Task C1.1: the execution-mode dropdown belongs to the right cluster ----------
     The bar is flex, so the mode selector moves by reordering, never by removing a the frame node.
     The spacer goes before it: [+] [mic] [/] [Mode v] [Thinking v] [Send]. */


  /* ---------- Task 2.3 / C4: the pinned system directive ----------
     The file is created by the backend on first use; the chip reads it and writes it whole. Editing
     the directive is the switch the spec asked for: what frame 0 says is now editable on screen. */

  /* ---------- Task 3.3 / C9: the skills drawer ----------
     /api/skills lists the folders this release owns. V2 spawns no subagents (the jobs route answers
     an empty list), so the drawer says that plainly instead of inventing rows. */

  /* ---------- the telemetry pill under the composer ----------
     The rewrite purges the raw checkboxes from the chat: the footer is a READ-ONLY readout, one compact pill
     in the canon shape ` {tok/s} tok/s \u00b7 last reply   \u2248 {total} total tokens   {pct}% of context`.
     The choice of what to show of what to show into the Monitor tab; the pill reads those preferences from
     localStorage and renders only the enabled parts. A reading that is not available says so - a
     zero would be an invented number. */
  /* The metric list is the Monitor tile list, and every metric carries the glyph the Monitor screen
     draws for that tile - the project's own sprite set, read from /icons/sprite.svg exactly the way
     the frame reads it (`<use href="/icons/sprite.svg#i-gauge">`). No new icon family is invented:
     Speed=gauge, GPU load=gpu, VRAM=layers, GPU temp=thermometer, Power=bolt, PCIe=link, CPU=cpu,
     Disk=disk. The two readings Monitor keeps outside its tile grid (conversation tokens and context
     fill) take chat and memory. */
  /* The stored switch set is merged over the defaults, never the other way round: a cache written by
     an older version carries no `prefillSpeed`, and a key the cache does not mention must mean the
     default (shown), not "off". Object.assign states that order plainly. */

  /* Decode and prefill come from one read of /api/monitor, so the footer line, the two Monitor cards
     and the switches can never disagree about a reading. Decode is the engine's own `outputTps`, or
     `tokensOut / decodeMs` if the host ever carries the millisecond counters; prefill is
     `tokensIn / promptMs`. A number nobody measured stays null and reads `\u2014` - a zero is never
     printed as if it were a measurement. */

  /* One read of /api/monitor turns into the text of every metric. The footer row under the prompt
     and the switch card on Monitor both use it, so a switch always shows the number it is about to
     reveal and the two screens can never disagree about a reading. */

  /* the frame draws one "Speed" card whose two halves share a tile, so a prompt that was
     never timed drags the decode reading down with it, and the two numbers cannot be switched apart.
     The readings become two cards of their own in the same 4-column metric grid. The frame's combined
     card is hidden by attribute, never removed - deleting a frame-owned node is what falls through the
     the error plate. */

  /* The factory paints its own token/speed counter under the composer, so the same reading appears
     twice and the second one rides over `Engine idle`. This layer keeps exactly one telemetry line:
     the factory's counter is MARKED and hidden by CSS, never deleted - the node belongs to the frame, and
     removing it is what puts the frame's error plate on screen. */

  /* ---------- Task 1.7 / C7: what the composer already carries ----------
     V2 stores no uploaded pictures (the upload route refuses honestly), and the frame inlines an
     attachment into the draft as "Attached <name>". The chips show exactly that, so the person sees
     what travels to the model without a second store being invented. */

  /* ---------- attachments are not gated on vision weights ----------
     The frame refuses a file when the loaded model does not read pictures ("Switch to a local model
     with Read pictures enabled, or remove the attachments."). For a TEXT file that gate is wrong: the
     text is read here in the browser with FileReader and rides inside the prompt as a fenced block,
     so no vision weights are involved and the model reads it directly. The (+) button and the
     paperclip are unblocked by attribute and CSS - never removed from the DOM, which is what breaks
     the frame - and a picked or dropped text file becomes a chip above the input plus a fenced
     block in the draft. */

  /* Text goes into the draft the same way whether it came from a .txt or from a document: a fenced
     block plus a chip. The model reads the text; no vision weights are raised. */

  /* A file dragged from the window arrives as bytes with no path on disk, so the extractor script
     cannot read it. .docx and .xlsx are ZIP containers: the same XML the script reads is inflated
     here with the browser's own DecompressionStream. A PDF needs the script, so a dropped PDF is
     reported honestly instead of guessed at. */

  /* A document on disk is extracted by this release's own script through the command runner: the
     command is built here, never passed through from the model, and the reply is the script's JSON. */

  /* The frame's own attach button is disabled by its vision gate. Marking it is enough for CSS to
     bring it back; the click is answered here, so the frame's refusal never wins. */

  /* ---------- files dropped onto the window ----------
     `dragover` marks the composer band, `drop` prevents the browser from opening the file itself and
     hands every text file to the same attach path the picker uses. */

  /* ---------- Task C4.1: the triage directive, pinned at frame 0 ----------
     Local Qwen models stall on hesitation: they ask a clarifying question instead of acting. This
     block is immutable text, sent as the first frame of every chat request, and the backend keeps
     frame 0 through compaction, so the instruction survives a long thread. */

  /* The directive is written into the pinned file, not into every request: the backend pins that
     file as frame 0 and compaction never evicts frame 0, which is exactly what the task demands.
     A directive that already carries the block is left alone, so the text is never doubled. */

  /* ---------- Task 4.3: the chat window is fifteen messages, not the whole thread ----------
     A 150-turn thread puts every bubble in the DOM, so WebView2 repaints all of them while tokens
     stream and typing stutters. The canonical window is exactly 15 messages: at the bottom of a
     thread those are the 15 nearest, and scrolling into old history slides 15 above and 15 below the
     row the scroll is resting on. Rows outside the window are folded by the browser itself through
     `content-visibility: auto` + `contain-intrinsic-size: 140px` (see /unstrata-ui.css), so the
     scrollbar keeps its length without this layer writing a measured height by hand - the old inline
     minHeight is gone, which is what made a folded thread jump when the window moved. Nothing is
     removed: the frame still owns the row, and the whole transcript stays in memory and on disk. */
  /* P0.3: every buffer in this layer is bounded. A Map keyed by DOM nodes is a leak the moment the
     transcript grows - a row that scrolled away keeps its height forever, and the node it points at
     can never be collected. 100 rows is the working window; older entries are dropped. */

  /* ---------- one error reporter ----------
     The frame wraps the whole app in its own error plate, so a render throw shows as a generic
     "Legacy couldn't show this screen" and hides the cause. This listener puts the real cause in
     the console, where a verification run can read it. It changes nothing on screen. */
  window.addEventListener('error', (event) => {
    console.error('[unstrata-v2] render error:', event.message, event.error && event.error.stack ? event.error.stack : '');
  });
  window.addEventListener('unhandledrejection', (event) => {
    console.error('[unstrata-v2] rejected request:', String(event.reason));
  });

  /* ---------- the save flush on leaving ----------
     A turn writes its transcript through an async request. When the window closes - a tray hide, a
     reload, Explorer closing the webview - that request can still be in flight and the file on disk
     would keep the previous turn. pagehide and beforeunload are the last events the webview gives a
     page, so both hand the queue to ./src/sessions.js, which sends whatever is left synchronously.
     Both events may fire for one leave; flushPendingSaves clears the queue, so the second call writes
     nothing. */
  window.addEventListener('pagehide', (event) => {
    if (pendingSaves() > 0) flushPendingSaves();
  });
  window.addEventListener('beforeunload', () => {
    if (pendingSaves() > 0) flushPendingSaves();
  });

  /* Debug probe: the hidden root is the only place these blocks live, so a missing block is answered by
     its real state (mounted? anchored?), not by a guess. */
  window.__unstrataDebug = () => ({
    tasks: taskBlock ? { mounted: !!taskBlock.parentNode, open: taskBlock.dataset.open } : null,
    rail: !!railRoot(),
    brand: (() => {
      // One wordmark, painted by ./src/native.js as `.nav__brand__mark`; a second copy would be a bug,
      // so the probe reports the node it found and how many there are.
      const marks = document.querySelectorAll('.nav__brand__mark');
      return marks.length ? { word: marks[0].textContent, count: marks.length } : null;
    })(),
    inspector: { mounted: !!drawer, open: drawerOpen },
    settings: !!document.querySelector('.unstrata-tool-settings') || !!layer.querySelector('.unstrata-tool-settings'),
    versions: [...versionStore].map(([key, entry]) => ({ key, count: entry.versions.length, active: entry.active })),
    katex: !!katexToString,
    ghosts: [...document.querySelectorAll('.nav-recent__chat[data-unstrata-ghost="1"]')].length,
    // Task C1.2 / C2.1 / C2.2: the three new blocks report their real state, not a guess.
    slash: slashMenu ? { mounted: !!slashMenu.parentNode, open: slashMenu.dataset.open } : null,
    sound: { mounted: !!document.querySelector('.audio-volume'), on: soundOn, profile: soundProfile, volume: soundVolume, cueFile: cueSrc === undefined ? 'unprobed' : cueSrc },
    voice: { available: voiceAvailable === null ? 'unprobed' : voiceAvailable, recording },
    // Block 3: the composer telemetry strip is gone, so the debug snapshot carries no telemetry block.
    panels: {
      // A panel is built on its first open, so an absent node is a closed panel, not a missing one.
      // Skills are the frame's own screen at #/skills, reached by the nav axis. Notes is the one
      // unified store, so no memories or directive panel stands over data\memories any more.
      skills: { route: '#/skills', screenMounted: !!document.querySelector('.skills') }
    },
    virtual: { rows: document.querySelectorAll('.st-msg[data-unstrata-virtual="off"]').length, cached: rowHeights.size },
    draft: document.documentElement.dataset.unstrataDraft || 'false',
    cut: transcriptCut,
    edits: editButtons.size,
    deletes: deleteButtons.size,
    droppedFrames: droppedFrames.size,
    timeFormat: timeFormat,
    strictEnglish: strictEnglishOn(),
    contentSafety: contentSafetyOn(),
    bypassMode: contentSafetyOn() ? inspector.bypassMode : 'stealth_code',
    fonts: { ui: fontChoice().ui, chat: fontChoice().chat, code: fontChoice().code, offered: fontOptions().length },
    transcript: {
      id: currentSessionId() || 'none',
      held: sessionBody(currentSessionId()).length,
      listed: sessionRows().length,
      digestFrames: sessionBody(currentSessionId()).filter(isDigestFrame).length
    },
    find: { open: !!findBar && findBar.dataset.open === 'true', hits: findHits.length, index: findIndex },
    attachments: {
      ours: attachedFiles.map((f) => f.name),
      picker: !!filePicker,
      unblocked: document.documentElement.dataset.unstrataAttach || 'unset'
    },
    agent: { turns: agentTurns, blocked: toolLoopBlocked, loopSig: lastToolSig ? 'set' : 'none' }
  });

  /* ---------- global UI zoom on Ctrl + wheel ----------
     Ctrl + WheelUp / WheelDown scales the whole document between 0.8x and 1.3x in 0.05 steps and
     persists the factor under unstrata_ui_zoom. The zoom is applied to the document root, so the
     frame's own layout and this overlay's anchors stay in the same coordinate space - cards keep
     their structure instead of being stretched by a transform. */
  const ZOOM_STEP = 0.05;

  /* + `zoom` on the root shrinks the layout box, so below 1.0 the app covers less than
     the window and the WebView2 backing - white - shows along the right edge and the bottom. Two
     things fix that: the factor is published as `--ui-zoom` so the shell can size the layout box back
     up (`100% / zoom`, `100vh / zoom` - layout size * zoom = window size), and the window backing
     under `.app` is painted with the theme canvas instead of the browser default. */

  /* Ctrl+wheel arrives in bursts: a trackpad flick is several events inside one frame, and each event
     used to relayout the root, re-measure every anchored block and write the figure through the host
     door. Three stages now absorb that, in the order their cost rises: the FIGURE is taken the instant it
     changes (./src/state.js), so this frame is always honest; the ROOT RELAYOUT is coalesced into one
     frame by `zoomFrame`, so a burst lays out once; and the ANCHOR PASS - the expensive half, it measures
     every anchored block - waits until the wheel has been quiet for 250 ms, with the host write debounced
     at the same pace in ./src/state.js. A flick therefore costs one layout, one anchor pass and one POST. */
  const ZOOM_SETTLE_MS = 250;
  let zoomFrame = 0;
  let zoomSettle = 0;
  document.addEventListener('wheel', (event) => {
    if (!event.ctrlKey) return;
    event.preventDefault();
    const raw = uiZoom + (event.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP);
    setUiZoom(Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, Math.round(raw * 100) / 100)));
    if (!zoomFrame) {
      zoomFrame = requestAnimationFrame(() => {
        zoomFrame = 0;
        applyZoom();
      });
    }
    if (zoomSettle) clearTimeout(zoomSettle);
    zoomSettle = setTimeout(() => {
      zoomSettle = 0;
      scheduleRefresh();
    }, ZOOM_SETTLE_MS);
  }, { passive: false });


  /* ---------- toasts answer an action, never a boot ----------
     The stylesheet keeps `.st-toasts` hidden until this flag is set, and the flag is set by the
     first real pointer or key event. A cold boot that finds a stopped engine is a fact, not an
     error, so nothing shouts at the person before they have done anything. */

  /* The composer band is the height the prompt card plus its telemetry line actually occupies. It is
     published as a CSS variable so the toast layer can sit above it; the toast is never placed from
     a coordinate, only offset by the band the layout itself reports. */

  /* The theme is not this layer's business: ./theme.js reads the theme file the host names,
     paints its tokens on the document root and writes `data-theme` and `data-palette` from that one
     answer. The caption is painted by the same sheet from the tokens it just applied, so this file
     writes neither the scheme nor the bar. */
  /* The page is drawn before anything is painted into it: ./src/native.js owns the rail, the head, the
     six screens, the transcript and the composer, so every island below has a real container to mount
     into. A module script runs before DOMContentLoaded, so the shell exists when `start` fires. */
  mountShell();
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }

/* The setters for shared state are defined once, in ./src/state.js. This file imports them and uses
   them; the domain modules import the same functions from the same module, so there is exactly one
   writer for each binding and no module reaches back into this one for state. */


