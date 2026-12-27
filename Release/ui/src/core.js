import { api } from './api-client.js';
import { loadUiPrefs, uiPref } from './prefs.js';
import { str, findBar, sendWatch, setSendWatch, soundProfile, adoptUiPrefs, loadRunSettings, framesSeen, setFramesSeen, streamLive, attachStrip, setStallWatchApi } from './state.js';
import { createStallWatch } from './stall-watch.js';
import { fromIsland, scheduleRefresh, attachMotionWatch, attachStickWatch, writeRoute, applyComposerRoute, sovereignWords, lockLocale, placeEngine, tameErrorPlates, placeHeaderTools, placeComposerTools, flashComposerNote, applyZoom, armToasts, reserveComposerBand, draftBeforeSend, setDraftBeforeSend } from './dom.js';
import { loadFonts } from './fonts.js';
import { attachEdgeFade, paintEdges } from './edge.js';
import { openFilePicker, attachDropWatch, tauriDragWatch, pasteIntercept, paintAttachments, attachedFiles } from './chat-attachments.js';
import { openFind, closeFind } from './chat-find.js';
import { loadKatex, paintDiffViews, paintUserEdits, paintUserDeletes, virtualizeChat, enableRename } from './chat-render.js';
import { loadVersionStore, foldVersions, cutGhostRail, saveActiveSession, runSave, startFreshChat } from './chat-store.js';
import { installOwnGgufDoor, attachChipDoor, paintChipLabel, pollEngine, pollBusy, pollHardware, paintStatus } from './inspector.js';
import { schedule, startScheduler } from './scheduler.js';
import { claimChord, registerEscapeOwner, installChords, chatScreen, insideComposer } from './shortcuts.js';
import { lockSettings, paintDrawerFlag, placeSensors, placeTasks, watchPlanCommand, profileFile, decodeCue, probeVoice, openPanel, closeEveryDrawer, pollAgents } from './monitor.js';
import { enableSend, setComposerPlaceholder, watchSlashInput, autosizeComposer } from './composer.js';
import { hideChatPopover, placeBrand, placeSidebarHandle } from './sidebar.js';
import { placeTimeField, adoptTimeFormat } from './modals.js';

  /* The paint mode, one attribute on the root: `gpu` is the shipped answer (hardware rendering, the
     glass convolutions on the three plates), `cpu` is the person's own fallback stored by the host as
     `renderMode`, and the sheet's TAIL answers it by dropping exactly those convolutions. This layer
     never guesses a driver's health: the mode is whatever the host says, and a host that never named one
     gets the shipped mode. */
  function paintRenderMode() {
    document.documentElement.dataset.render = uiPref('renderMode', 'gpu') === 'cpu' ? 'cpu' : 'gpu';
  }

  function boot() {
    /* The theme is painted before this module graph loads: ./theme.js paints the one Liquid Glass
       reference, with this window's glass build laid over it, onto the document root, so no boot call has
       to set a scheme and a saved choice never flashes the wrong canvas first. */
    applyZoom();
    paintRenderMode();
    document.addEventListener('unstrata-prefs', paintRenderMode);
    /* The view choices come from the host, not from browser storage: ./src/prefs.js asks
       `/api/ui/settings` once per session. Until that answer lands each painter uses its own default, so
       the window is never left without a value; when it lands, the regions a choice paints repaint from
       it - the zoom, the log follow flag, the pinned rows, and the clocks in the transcript. */
    void loadUiPrefs().then(() => {
      adoptUiPrefs();
      adoptTimeFormat();
      applyZoom();
      placeTimeField();
      document.dispatchEvent(new CustomEvent('unstrata-timeformat'));
    });
    /* The typefaces come from the host, not from browser storage: ./src/fonts.js asks `/api/fonts` and
       paints the stacks the host named. Until that answer lands, the token sheet's own stacks paint the
       document, so the window is never left without a face. */
    void loadFonts();
    /* No island is appended to <body> anymore: every block mounts into the container it belongs to,
       so the window has no fixed overlay over it. */
    placeEngine();
    paintDrawerFlag();
    /* The column is not forced open here: the rail flag and the width are the host's choices, so the
       boot paints them through ./src/sidebar.js when `/api/ui/settings` answers. A boot that expanded
       first would overwrite a rail the person dragged to. */
    placeBrand();
    placeSidebarHandle();
    placeHeaderTools();
    /* The scrollers dissolve their open edge; ./src/edge.js owns the state and the sheet owns the mask. */
    attachEdgeFade();
    writeRoute();
    applyComposerRoute();
    // The draft opens at one line; the card grows only once the field holds what the person typed.
    autosizeComposer();
    placeComposerTools();
    attachMotionWatch();
    attachStickWatch();
    loadKatex();
    loadVersionStore();
    /* The run choices (thinking depth, sampling, stop strings, the safety gates) are the host's, so the
       plates that read them repaint once the door answers - `unstrata-run` is that signal. */
    loadRunSettings();
    foldVersions();
    paintUserEdits();
    paintUserDeletes();
    // The transcript's clock is painted by ./src/native.js inside each row's own `<time>`; this layer
    // has no clock owner and must not add a second one.
    // a diff block that is already on screen at boot folds in the same tick, not on a timer.
    paintDiffViews();
    /* P6: the chords this layer answers are declared once, in ./shortcuts.js, and answered in the
       bubble phase. Ctrl + S writes the chat on screen through the same tile the header diskette
       drives, so the flash is the same; Ctrl + F opens the inline search of that chat, but not while
       the caret sits inside the composer, where Ctrl + F is not a search chord. Neither chord is
       taken when the person assigned it to a host-app shortcut in Settings -> Keyboard shortcuts: that
       table is theirs, and it wins. Escape closes the find bar only while it is open. */
    claimChord('save', { key: 's' }, chatScreen, () => {
      const tile = document.querySelector('.unstrata-save-btn');
      if (tile) { void runSave(tile); } else { void saveActiveSession(); }
    });
    claimChord('find', { key: 'f' }, (event) => chatScreen() && !insideComposer(event), () => openFind());
    registerEscapeOwner('find', () => !!findBar && findBar.dataset.open === 'true', () => {
      // Escape inside the find bar itself is the field's own key; the registry answers it from outside.
      closeFind();
    });
    /* Escape also answers an open panel of ours - the log drawer, the run panel, the robot panel, the
       search plate. They are surfaces this layer mounts, so the key belongs here; with none of them
       open, Escape is left alone. The find bar answers first: it is the smaller surface on top. */
    registerEscapeOwner('panels', () => !!openPanel(), () => closeEveryDrawer());
    installChords();
    /* the (+) button and the paperclip answer this layer, not the frame's vision gate. The
       click is taken in the capture phase so the frame's refusal never runs; the OS picker opens and
       every text file becomes a fenced block in the draft. */
    document.addEventListener('click', (event) => {
      const button = event.target && event.target.closest ? event.target.closest('.st-composer__bar button') : null;
      if (!button || button.dataset.unstrataAttach !== 'open') return;
      event.preventDefault();
      event.stopPropagation();
      openFilePicker();
    }, true);
    attachDropWatch();
    /* Explorer drags answer through Tauri's own events, and a Ctrl+V of a file answers through the
       clipboard: both are mounted once per boot next to the DOM drag pair. */
    tauriDragWatch();
    pasteIntercept();
    /* Lazy chat: "New chat" is answered here, in the capture phase, before the frame's handler runs.
       The frame keeps its own handler (it resets its store and moves to `#/chat`); this layer only
       clears what it painted and drops the active id. Nothing here sends a request - a draft has no
       file, and the file appears with the first real message. */
    document.addEventListener('click', (event) => {
      const trigger = event.target && event.target.closest
        ? event.target.closest('.nav-new, .mobile-bar [aria-label="New chat"], [aria-label="New chat"]')
        : null;
      if (!trigger) return;
      startFreshChat();
    }, true);
    placeSensors();
    placeTasks();
    installOwnGgufDoor();
    /* The bottom-left capsule is a door, not a control: a click there opens the models screen, where
       the engine button and the weight button live. It never starts or stops anything itself. */
    attachChipDoor();
    watchPlanCommand();
    watchSlashInput();
    // Warm the chosen profile once, so the first finished answer does not wait on a decode.
    if (soundProfile !== 'none') void decodeCue(profileFile(soundProfile));
    void probeVoice();
    paintAttachments();
    setComposerPlaceholder();
    tameErrorPlates();
    armToasts();
    reserveComposerBand();
    void pollEngine();
    void pollBusy();
    void pollAgents();
    // Task 5.1: no pack catalog and no download row to poll - the engine state and the launch
    /* One scheduler for every poll this layer runs (./scheduler.js). The five blind intervals this
       replaced fired forever and never stopped: nothing cleared them, a host that refused was asked
       again every 750 ms, and the hardware route was read on screens that never show the bus tile.
       Each task declares its pace and the screens it belongs to; a failing wire gets exactly one
       retry at that pace and then a slow liveness probe, never a hammering loop.
    */
    schedule('engine', () => pollEngine(), 2000, null);
    // The launch view is read once per session by ./inspector.js: the file behind it changes when a
    // tier is applied or the engine is raised, and both repaint from the answer they just got.
    // The subagent count is the host's own answer from /api/agent/pending; the door sits in the
    // header on every screen, so this task is never scoped away.
    schedule('agents', () => pollAgents(), 2000, null);
    // The rail needs no timer: ./src/sessions.js holds the headers the host listed at boot, and a save
    // or a rename repaints it from the answer that just arrived.

    // The busy flag is polled faster than the engine state, because the pill must change the moment
    // a request starts crossing the server.
    schedule('busy', () => pollBusy(), 750, null);
    // The PCIe reading is a Monitor fact. On every other screen it was a request for a number no
    // tile shows, so the hardware route is asked only while that screen is open.
    schedule('hardware', () => pollHardware(), 750, ['monitor']);
    // The composer band reservation keeps the --unstrata-composer-band variable in step with the card
    // as it grows (a typed draft, an attachment strip). It used to ride the telemetry strip's poll; the
    // strip is gone, the reservation stays, on the same two-second pace and the same two screens.
    schedule('composerBand', () => { reserveComposerBand(); }, 2000, ['chat', 'monitor']);
    // One second while weights are loading is the whole point of the block; a closed drawer returns
    // before the request, so the pace costs nothing when nobody is looking at the log.
    startScheduler();
    /* The chrome is mounted once by boot() and never rebuilt: the frame builds every screen at startup
       and a route change only toggles `hidden`, so there is nothing to re-place when a tab is clicked.
       What a mutation does need is the cheap text-level pass below, plus the composer gates - two reads
       that are the thing the person sees change. */
    const placeComposerGates = () => {
      enableSend();
      setComposerPlaceholder();
      /* The attachments strip is a TRACK of the composer grid ("attachments attachments"), not a plate
         above the card, so the gates re-seat it whenever they run: a card that was rebuilt under a route
         change gets its strip back into its own row, and a strip with no chip stays `:empty` and costs no
         gap. The call is skipped while nothing has ever been attached, so the ordinary keystroke pass pays
         for two reads, not for a rebuild of a row that does not exist. */
      if (attachStrip || attachedFiles.length) paintAttachments();
    };
    // a re-paints the composer on every keystroke and re-applies its own disabled gate; the
    // lift has to land in the same frame, not one second later. Task I.1: the work is coalesced into
    // one frame, so a held key does not run the whole calculation once per character.
    let inputQueued = false;
    document.addEventListener('input', (event) => {
      if (!(event.target && event.target.matches && event.target.matches('.st-composer textarea, textarea'))) return;
      if (inputQueued) return;
      inputQueued = true;
      requestAnimationFrame(() => {
        inputQueued = false;
        autosizeComposer();
        enableSend();
        paintAttachments();
      });
    }, true);
    // Task 4.2, Block 2: the canonical watchdog, now a parameter and a proportionate response. The
    // hardcoded eight seconds misfired on healthy cold prefills of a large model - a 35B MoE can
    // prefill for longer than eight seconds before its first token - and its old response stopped
    // the WHOLE engine (releasing the weights) for what is usually one stuck turn. The watch now
    // reads the person's own `stallTimeoutS` (seconds, 0 = off; the settings pane offers 30-600),
    // and on expiry it cuts the turn through `/api/chat/stop` - the engine abort and the stream
    // epoch - leaving the engine up for the next ask. Every frame type re-arms it, so a long
    // reasoning phase or a prefill heartbeat counts as progress, not silence.
    document.addEventListener('click', (event) => {
      /* The Send tile lives in the composer's RIGHT capsule in this build, not in the left tool bar
         the old selector named - so the watch arms on the tile's own `st-send` class wherever it
         sits, and the old bar shape stays accepted for any composer that still parks Send there.
         Without this the configurable stall timeout never armed at all: the click simply never
         matched. Block 4 E2E caught it - the watch fired for no setting value ever. */
      const node = event.target && event.target.closest ? event.target : null;
      if (!node) return;
      const button = node.closest('.st-send') || node.closest('.st-composer__bar .st-btn');
      if (!button) return;
      const label = str(button.textContent).trim().toLowerCase();
      if (!/^send/.test(label)) return;
      const ta = document.querySelector('.st-composer textarea') || document.querySelector('textarea');
      setDraftBeforeSend(ta ? String(ta.value || '') : '');
      setFramesSeen(0);
      document.documentElement.dataset.unstrataTimeout = 'false';
      clearTimeout(sendWatch);
      setSendWatch(0);
      const stallSeconds = Math.max(0, Number(uiPref('stallTimeoutS', 60)) || 0);
      if (stallSeconds <= 0) { setStallWatchApi(null); return; }
      /* The two-phase watch (./src/stall-watch.js): phase 1 cuts a turn that NEVER produced a frame;
         phase 2 re-arms on every frame and cuts a turn whose stream went silent MID-generation. The
         first frame no longer disarms the watch for the whole turn - that was the shape that let a
         mid-generation stall run forever - but a prefill heartbeat still counts as arrival, so a long
         cold prefill is never falsely cut. */
      const cutTurn = (phase) => {
        setSendWatch(0);
        // The turn is cut, not the engine: the host aborts the engine request and raises the stream
        // epoch, so only this live stream dies and the weights stay resident.
        void api.post('/api/chat/stop', {}).then((answer) => {
          if (answer && answer.error) console.warn('[unstrata] stall stop:', answer.error);
        });
        if (ta && draftBeforeSend) {
          const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set;
          if (setter) setter.call(ta, draftBeforeSend);
          else ta.value = draftBeforeSend;
          ta.dispatchEvent(new Event('input', { bubbles: true }));
        }
        enableSend();
        // The spinner is this layer's own paint: `<html data-unstrata-timeout="true">` is the gate the
        // sheets read, so the watch never reaches into another tree to hide a node.
        document.documentElement.dataset.unstrataTimeout = 'true';
        const words = phase === 'stall'
          ? `The stream stayed silent for ${stallSeconds} s mid-answer, so this turn was cut. The engine is still up - ask again, or raise the stall timeout in settings.`
          : `The engine stayed silent for ${stallSeconds} s, so this turn was cut. The engine is still up - ask again, or raise the stall timeout in settings.`;
        flashComposerNote(words);
        paintStatus();
      };
      const watch = createStallWatch({
        seconds: stallSeconds,
        setTimer: (fn, ms) => setTimeout(fn, ms),
        clearTimer: (id) => clearTimeout(id),
        onFire: cutTurn,
      });
      setStallWatchApi(watch);
      watch.arm();
    }, true);
    // the frame adds a red plate the moment a request fails; the flag flips in the same frame. The
    // observer only reads the frame's tree - it never deletes a node from it.
    if (document.body) {
      /* P0.3: the batch is the observer's blind spot. `disconnect()` before the pass, `observe()`
         after it, and records that come from our own island are dropped. Without this the pass
         mutated the DOM, woke itself, mutated again - a cascade that ate the whole UI thread. */
      let batchQueued = false;
      /* Records are COALESCED, never dropped. the frame's start-up mount hands this observer hundreds of
         subtree records in one tick, and a walk that stopped at a fixed count threw that first mount
         away - the rail, the header tools and the composer arrow were never painted. Every record is
         collected and the pass below runs once per frame whatever the burst says. The bound under the
         collector limits the hidden root CHECK only: a batch larger than it is the frame's own work, so
         the pass runs for it rather than being skipped. */
      let pendingTargets = [];
      const ISLAND_SCAN_CAP = 200;
      /* The transcript passes walk every row on screen, so they run only when a mutation actually landed
         inside the transcript. A record's target is the node whose children changed: a row, the list, or
         (for a text edit) the text node, whose parent answers for it. Anything else - a toast, a menu,
         the rail, a settings plate - cannot change what the rows look like, and used to pay for the walk
         anyway. */
      const inTranscript = (node) => {
        if (!node) return false;
        const el = node.nodeType === 1 ? node : node.parentElement;
        return !!(el && el.closest && el.closest('.st-messages'));
      };
      /* The mirror of that rule is the half that actually buys the frames back. A streamed answer mutates
         `.st-messages` on every chunk, and the chrome passes - the word list, the locale lock, the ghost
         rail, the error plates, the anchored blocks - walk the DOCUMENT for labels the stream cannot
         touch. They used to run once per chunk anyway, so a window that was doing nothing but printing
         tokens paid for a full document sweep sixty times a second, and the three glass plates had to
         re-composite behind it. Now a batch asks where it landed: rows only for the transcript, chrome
         only for chrome, and the dissolve at an edge - which both kinds can change - for either. */
      /* Stage 1: the transcript gets its OWN observer. The pass below used to answer every mutation in
         the document and then ask which half had moved; a streamed answer woke it once per chunk and the
         chrome half had to be talked out of its work each time. Now the question is not asked: rows are
         scanned only when something changed inside `.st-messages`, and the document observer keeps the
         chrome passes and refuses the row passes outright. Two observers, two scopes, no shared scan. */
      let rowsQueued = false;
      let rowsPending = 0;
      let rowsNode = null;
      const rowsWatch = new MutationObserver((records) => {
        rowsPending += records.length;
        if (rowsQueued) return;
        rowsQueued = true;
        requestAnimationFrame(() => {
          rowsQueued = false;
          rowsPending = 0;
          /* The same self-wake guard the document pass runs: these passes write into the rows (a fold,
             an edit marker, a delete ghost), so the observer is off while they run and re-armed after. */
          rowsWatch.disconnect();
          if (!streamLive) foldVersions();
          paintUserEdits();
          paintUserDeletes();
          // A draft stops being a draft the moment a real prompt is on screen, whatever wrote it.
          if (document.querySelector('.st-msg--user')) document.documentElement.dataset.unstrataDraft = 'false';
          // A fenced diff that just appeared folds in the same frame; the hidden root it writes is this
          // layer's own node, so the pass cannot wake itself.
          paintDiffViews();
          virtualizeChat();
          // Content that just appeared changes what waits beyond an edge, so the dissolve is re-read.
          paintEdges();
          if (rowsNode) rowsWatch.observe(rowsNode, { childList: true, subtree: true, characterData: true });
        });
      });
      /* The frame builds the transcript once, but a screen swap can hand back a different node, so the
         arm is re-checked from the document pass rather than trusted once and forgotten. */
      const armRowsWatch = () => {
        const node = document.querySelector('.st-messages');
        if (node === rowsNode) return;
        rowsWatch.disconnect();
        rowsNode = node || null;
        if (rowsNode) rowsWatch.observe(rowsNode, { childList: true, subtree: true, characterData: true });
      };
      armRowsWatch();
      const bodyWatch = new MutationObserver((records) => {
        for (const rec of records) pendingTargets.push(rec.target);
        if (batchQueued) return;
        batchQueued = true;
        requestAnimationFrame(() => {
          batchQueued = false;
          const targets = pendingTargets;
          pendingTargets = [];
          if (targets.length <= ISLAND_SCAN_CAP && targets.every((t) => fromIsland(t))) return;
          /* A record inside the transcript is the row observer's business now. The chrome passes are kept
             off a streamed token entirely - a chunk cannot move a header, a rail or an error plate - and
             the dissolve at an edge is cheap enough to re-read either way. */
          const chromeMoved = targets.some((t) => !inTranscript(t));
          bodyWatch.disconnect();
          if (chromeMoved) {
            tameErrorPlates();
            cutGhostRail();
            sovereignWords();
            lockLocale();
            lockSettings();
            // Anchored blocks follow the frame's rectangles. The pass is already inside a frame, so the
            // re-anchor is queued for the next one instead of measuring the whole tree here.
            scheduleRefresh();
            // A re-rendered chip glues its status word onto the door label again; the split is redone
            // in the same frame rather than on the next interval tick.
            paintChipLabel();
            // The composer gates (send arrow, placeholder) are two cheap reads, and they answer the field
            // and the engine - neither of which a streamed row moves - so they follow the chrome half.
            placeComposerGates();
          }
          // A row that just appeared carries its clock in its own markup (./src/native.js), so this pass
          // has nothing to paint here.
          // The transcript may have been replaced under us (a screen swap), so re-check the row scope.
          armRowsWatch();
          // Content that just appeared changes what waits beyond an edge, so the dissolve is re-read in
          // the same frame: eight lookups, four numbers each, and an attribute only when it changed.
          paintEdges();
          bodyWatch.observe(document.body, { childList: true, subtree: true });
        });
      });
      bodyWatch.observe(document.body, { childList: true, subtree: true });
      // the frame is built after this script, so the first pass usually finds nothing; it is here so text
      // that is already on screen at boot (a restored Settings dialog, a cached About panel) is
      // renamed in the same tick rather than on the next mutation.
      sovereignWords();
      lockLocale();
      lockSettings();
    }
    // Anchored blocks follow the frame's rectangles: a scroll, a resize or a screen swap moves them.
    // The click-outside listener that used to live here closed the Memories and Directive panels;
    // both panels are gone with the run drawer's Knowledge doors (Notes is the one unified store),
    // so no second door stands over data\memories and no dead export remains behind a tile.
    window.addEventListener('resize', scheduleRefresh);
    window.addEventListener('scroll', scheduleRefresh, true);
    // Task C3.1: scrolling is what decides which rows are on screen, so the fold follows the scroll,
    // once per frame rather than once per scroll event.
    let scrollQueued = false;
    window.addEventListener('scroll', () => {
      if (scrollQueued) return;
      scrollQueued = true;
      requestAnimationFrame(() => { scrollQueued = false; virtualizeChat(); });
    }, true);
    // A blind repaint of every anchored block is gone: a block moves when something actually moves -
    // a resize, a scroll, a sidebar slide - and each of those wakes `scheduleRefresh()` in its own frame.
    window.addEventListener('hashchange', () => {
      /* A tab click is a visibility toggle, not a rebuild: the screens already exist, so the only work
         here is to re-apply the route attributes, re-anchor the blocks that were hidden with their
         screen, and drop the rail preview. Nothing is fetched and nothing is re-mounted. */
      writeRoute();
      // The rename door belongs to the chat conversation only: re-evaluate it on every navigation so
      // the pencil and save buttons unanchor when leaving chat and re-anchor when returning.
      enableRename();
      applyComposerRoute();
      // A restored draft is written without an input event, so the field is measured again on arrival.
      autosizeComposer();
      scheduleRefresh();
      hideChatPopover();
      // A chat opened from a folder carries its own clocks in its own markup (./src/native.js).
      // the route is answered, so the rail preview is no longer wanted.
      hideChatPopover();
    });
  }

  // boot() reads bindings the domain modules own (the font choices, the time format, the rail state,
  // the slash menu, the cue volume). Those modules are evaluated before this file's body, but boot()
  // is deferred one microtask so nothing is read while a binding is still in its temporal dead zone.
  const start = () => queueMicrotask(boot);

export { start };

