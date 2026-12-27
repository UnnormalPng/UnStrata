/* The native shell. Stage 3A split the screens out of this file without behavior changes: the rail
   lives in ./native-rail.js, the chat screen in ./native-chat.js, the Models screen in
   ./native-models.js, the Monitor screen in ./native-monitor.js, the Settings screen in
   ./native-settings.js, the Skills/Tasks/Notes screens in ./native-tasks.js and the shared paint
   primitives in ./native-frame.js. What stays here is the page's own wiring: the routes and the
   screen factories, the head and the titlebar, the window controls, the frame sync, the captured
   dialog stubs and `mountShell`. Nothing is borrowed from a foreign tree. There is no hidden node
   and no override wall here - a rule that is not ours does not exist on this page.

   The class names below are the contract this layer writes and reads: `.app`, `.nav`, `.main`,
   `.main__head`, `.main__body`, `.chatcol`, `.chat_viewport`, `.st-messages`, `.st-msg`, `.st-bubble`,
   `.st-composer`, `.st-composer__bar`, `.composer-add`, `.composer-shot`, `.composerwrap`, `.monitor-status`, `.monitor-kpis`, `.monitor-kpi`, `.monitor-panel`, `.monitor-chart`,
    `.monitor-arc`, `.monitor-logfilters`, `.monitor-logs__body`, `.monitor-tasks`,
   `.settings-dialog`, `.settings-plate`, `.settings-facts`, `.fact-row`, `.perm-row`, `.settings-actions`, `.skills`, `.enginechip`.
   They are spelled here once; the hidden roots in ./src/*.js anchor into them. */

import { activeSession, bindChat, carryToNewChat, chatMarkup, freshChat, openSession, send, stageQuoteFromRow, stopStream, store } from './native-chat.js';
import { api } from './api-client.js';
import { el, plate, plateCache, sprite } from './native-frame.js';
import { openTuningModal } from './modal.js';
import { createTextInputField } from './primitives.js';
import { mountModelPill } from './model-pill.js';
import { forgetModularTools } from './tool-exec.js';
import { history, monitorMarkup, paintDiagnostics, paintMonitor, paintStorageCard, renderMonitor } from './native-monitor.js';
import { loadSessions } from './sessions.js';
import { modelsMarkup, paintModels, setManageOpen, syncThinkingSelect } from './native-models.js';
import { notesMarkup, paintNotes, paintSkills, setNotesSubtab, skillsMarkup } from './native-tasks.js';
import { obj, str, num, enginePhase, weightsLoaded, streamLive, monitorState, lastTokS, lastPpts, liveTokS, sessionAvgTokS, lifecycleState, setKvFacts, setActiveWorkspaceRoot, getActiveModelOfRecord } from './state.js';
import { uiPref } from './prefs.js';
import { offFrame } from './pacing.js';
import { schedule, bump } from './scheduler.js';
import { paintChatRail, railMarkup } from './native-rail.js';
import { paintDesktopControlSwitch, paintMtpSelect, paintPermissions, paintSettings, paintSkillSwitches, paintSubagentSwitch, settingsMarkup } from './native-settings.js';
import { releaseAudioHardware } from './audio-io.js';

/* Block 3: the composer telemetry strip and its App Settings switches are gone - the hardware
   percentages live on the sidebar plate and the generation speeds ride the top bar - so this module
   keeps no telemetry wiring at all. */
/* The pictures the composer holds and the clock the model reads. ./src/chat-render.js owns the
   attachment list - text, documents and images - and the wire stamp, so this layer asks it for both
   instead of keeping a second copy of either. */
/* The chat loop and this plate read the same answer about the same folder: what `Release\tools` holds.
   The loop needs it to dispatch a name it does not own; the plate needs it to list, switch and test the
   same tools. `forgetModularTools` is how a Reload tells the loop its cache is stale. */
/* ./src/gguf-names.js reads a GGUF file name the way a person does - quant, shards, projector, what it
   costs - so the Models screen lists models instead of dumping a repository's file tree. */
/* ./src/audio-io.js owns both ends of the machine's sound: the microphone a dictation listens through and
   the speaker this window answers on. The ids it reads back are opaque and can be long, so they ride in
   preferences under the same bound the Rust side enforces rather than in a page-wide copy. */
/* Deep-hardening Stage 6: the export and import doors of the chat row menu. The transfer module owns
   the host doors and the download recipe; this layer only names the menu items. */
/* ./src/sessions.js is the only owner of conversations. The host holds the transcript file, this layer
   holds the headers the host answered and the body it pulled; the browser holds no copy of either, and
   the id of the chat that is open rides the host config as `sessionOpen`. */
/* One rate calculator for both screens: ./src/monitor.js reads /api/monitor for the composer line and
   exports the same function this layer uses for the decode and prefill tiles, so a number cannot differ
   between the chat strip and the Monitor screen. */
/* ./src/pacing.js is the one requestAnimationFrame heartbeat: it measures this window's real frame
   delta and carries the panel rate the host read off the display device (EnumDisplaySettingsW).
   Nothing on this page may pace an animation off a hardcoded 60 Hz step again; subscribers move by
   measured milliseconds, so the same motion runs natively on a 60, 120, 144 or 240 Hz panel. */
/* ./src/vault.js is the only reader of the vault doors: the markdown notes the host owns under its
   data folder. This layer builds the plate that module paints into and keeps the route that opens it;
   the note text itself lives in the file, never in a second copy here. */
/* Phase 9, item 1: the runner holds a run's state per chat, away from this view. The composer asks it two
   questions - is this chat already running, and may this chat write to the workspace - and hands it the
   words typed during a run instead of dropping them. */
/* The rail is a scroll strip, so it carries a bounded list; the popover in ./src/sidebar.js is the
   place a long history is read when the rail is collapsed. */
/* Every question uses the in-app tuning modal, so no flow waits on a blocking native return value.
   The page's `alert`, `prompt` and `confirm` remain suppressed as a fallback for any unconverted caller,
   and the unload listener is registered rather than assigned so it never arms a browser leave sheet. */
function hardenModals() {
  window.alert = (message) => { console.info('[unstrata] alert suppressed:', String(message || '')); };
  window.prompt = (message) => { console.info('[unstrata] prompt suppressed:', String(message || '')); return null; };
  window.confirm = (message) => { console.info('[unstrata] confirm answered false:', String(message || '')); return false; };
  window.addEventListener('beforeunload', () => {
    /* Nothing is returned here on purpose. A returned string is what makes Chromium show its own
       blocking sheet on close, and the transcript this window owns is already on disk when a turn
       closes, so there is no unsaved work to warn about. */
    console.info('[unstrata] the window is closing; every closed turn was written to disk as it ended');
  });
}

const ROUTES = [
  { id: 'chat', label: 'Chat', icon: 'i-chat' },
  { id: 'history', label: 'History', icon: 'i-clock' },
  { id: 'models', label: 'Models', icon: 'i-models' },
  { id: 'monitor', label: 'Monitor', icon: 'i-gauge' },
  { id: 'skills', label: 'Skills', icon: 'i-skills' },
  /* UI Overhaul 3: Tasks lives inside Notes now. The route still resolves - a bookmark, a test, a
     programmatic go("tasks") - but the rail no longer names it as a primary item: the five clean
     items are Models, Monitor, Skills, Notes and App settings. */
  { id: 'tasks', label: 'Tasks', icon: 'i-activity', nav: false },
  { id: 'notes', label: 'Notes', icon: 'i-file' },
  { id: 'settings', label: 'App settings', icon: 'i-settings' },
];

/* The name the shared top header shows on each screen (Phase UI-1). Chat is the exception: there the
   header carries the open chat's own title - and the rename/save doors that ride it - because a chat
   is the one screen whose subject changes with the row that is open. Every other screen names itself,
   so the header never shows a chat title over a screen that has nothing to do with that chat. */
const SCREEN_TITLES = {
  models: 'Models',
  monitor: 'System Monitor',
  skills: 'Skills',
  tasks: 'Tasks',
  notes: 'Notes',
  settings: 'App Settings',
  history: 'History',
};

function paintHeadTitle() {
  const head = document.querySelector('.main__head__title');
  if (!head) return;
  const next = route === 'chat'
    ? (str(obj(activeSession()).title) || 'Untitled chat')
    : (SCREEN_TITLES[route] || 'Chat');
  if (head.textContent !== next) head.textContent = next;
}

/* Stage 9.7c-C: the workspace pill. The guarded `/api/workspace` door (Stage 9.7c-backend) has no
   voice without a surface, so this is it: one compact pill in the head's tool cluster naming the
   folder the file and command tools live in, opening the tuning shell built from ./src/modal.js and
   ./src/primitives.js. An empty path resets the choice to the release folder; a refused folder
   stays in the dialog with the host's own reason under the input, never a silent swallow. The pill
   reads the answer and moves its label in place - no rebuild, no listener re-attached. */
let wsPillEl = null;
let wsCurrentRoot = '';

function paintWorkspaceLabel(rootText) {
  wsCurrentRoot = String(rootText || '');
  setActiveWorkspaceRoot(wsCurrentRoot);
  /* Stage 9.11: the pill carries the folder's own name in its face, not only in its tooltip: an
     icon tile that never names what it guards is a question mark, and the person asked to see the
     active folder. The full root stays in the title and in the dialog; the face shows the last
     segment, and an unset root reads as the one ask it exists for. */
  if (wsPillEl) {
    wsPillEl.title = wsCurrentRoot
      ? `Workspace root: ${wsCurrentRoot}`
      : 'Workspace root: not set - the file and command tools work inside the release folder';
    const label = wsPillEl.querySelector('.head-ws-btn__label');
    if (label) {
      /* Stage 9.11: the pill never shows a default folder. Until a root is chosen it reads as the
         ask it exists for; once chosen, the chosen path stays on its face - ellipsed by the sheet
         when it is longer than the head can carry, whole in the tooltip and in the dialog. */
      const text = wsCurrentRoot ? wsCurrentRoot : 'Select workspace...';
      if (label.textContent !== text) label.textContent = text;
    }
  }
}

async function refreshWorkspacePill() {
  const answer = await api.get('/api/workspace');
  if (!answer || answer.ok !== true) return;
  /* Stage 9.11: the pill never shows the default folder. Until a root is stored, its face reads as
     the ask it exists for; the effective root keeps answering on the wire for the tools' own scope
     and the dialog's placeholder, and a stored root stays on the face for the life of the choice. */
  const root = str(answer.source) === 'stored' ? str(answer.root) : '';
  paintWorkspaceLabel(root);
}

function openWorkspaceDialog() {
  const field = createTextInputField({
    key: 'workspace-root',
    label: 'Workspace root folder',
    value: wsCurrentRoot,
    monospace: true,
    placeholder: 'C:\\path\\to\\folder',
  });
  const note = el('p', 'st-ws-note');
  /* Stage 9.11: the native folder browser beside the manual field. The host's pick door opens the
     Explorer folder dialog on its own thread and answers the path; the field takes it and Apply
     writes it through the one door every surface uses. A cancel says so in the note, and the
     manual field stays the fallback for a machine whose shell dialog misbehaves. */
  const browseBtn = el('button', 'st-btn st-ws-browse', { type: 'button', text: 'Browse...' });
  browseBtn.addEventListener('click', async () => {
    browseBtn.disabled = true;
    const answer = await api.post('/api/workspace/pick', {}).catch(() => null);
    browseBtn.disabled = false;
    const path = str(obj(answer).path);
    if (path) {
      field.setValue(path);
      note.textContent = `Picked: ${path} - press Apply to store it.`;
      return;
    }
    note.textContent = 'The browser closed with no pick; the manual field stays available.';
  });
  const browseRow = el('div', 'st-ws-browse-row', {}, [browseBtn]);
  openTuningModal({
    id: 'workspace-root',
    title: 'Workspace root',
    subtitle: 'The folder the @mention search, the file and command tools work inside. Empty resets to the release folder.',
    sections: [browseRow, field.root, note],
    primaryLabel: 'Apply',
    secondaryLabel: 'Cancel',
    onPrimary: async (shell) => {
      const answer = await api.post('/api/workspace', { path: field.getValue() });
      if (answer && answer.ok === true) {
        paintWorkspaceLabel(str(answer.root));
        shell.close('applied');
        return;
      }
      const reason = answer && (answer.error || answer.note);
      note.textContent = str(reason) || 'the host refused the folder';
    },
    onSecondary: (shell) => shell.close('cancelled'),
  });
}

let headTelemetrySig = '';
/* Stage 9.11: the head's engine word is gone - the person said it well: the rail at the left already
   carries every machine fact, and a second "Stopped" at the top is noise repeated in two places. The
   rail's engine chip now names what the model is doing - reading, generating, idle, off - in the
   same tick this painter runs, from the same bindings the whole page reads. */
function paintHeadEngineStatus() {
  const chip = document.querySelector('.enginechip');
  if (chip) {
    const title = chip.querySelector('.enginechip__title');
    const sub = chip.querySelector('.enginechip__sub');
    /* Block 2: the head paints the ONE authoritative lifecycle word the host derives (lifecycleState,
       set from the unified `state` object on /api/engine and /api/health). Block 5: the chip wears
       the seven words themselves - Stopped, Standby, Loading, Ready, Generating, Error, Missing - so every
       surface that names the engine names it the same way; the casual vocabulary ("off", "idle,
       ready") is retired here and nowhere else. A host that has not answered yet (lifecycleState
       empty) falls back to the legacy phase derivation, so a cold first paint
       is never blank. */
    const unified = {
      Generating: 'Generating',
      Ready: 'Ready',
      Loading: 'Loading',
      Standby: 'Standby',
      Error: 'Error',
      Stopped: 'Stopped',
      Missing: 'Missing',
    };
    const activity = unified[lifecycleState]
      || (streamLive === true
        ? 'Generating'
        : enginePhase === 'Loading' || enginePhase === 'Starting'
          ? 'Loading'
          : enginePhase === 'Running'
            ? (weightsLoaded === true ? 'Ready' : 'Standby')
            : enginePhase === 'Failed'
              ? 'Error'
              : 'Stopped');
    if (title && title.textContent !== activity) title.textContent = activity;
    if (sub) {
      /* The active model name comes from the same unified object, so the chip never names a model the
         host is not actually serving. An empty name is the honest "No model". */
      const activeModel = getActiveModelOfRecord();
      const model = String(activeModel.label || activeModel.id || '').trim();
      const text = model || 'No model';
      if (sub.textContent !== text) sub.textContent = text;
    }
  }
  paintHeadTelemetry();
}

/* Stage 9.11: the head's telemetry strip. One compact span on the titlebar band: the live speed
   while a turn is in flight, and behind it the last turn's decode and prompt speeds with the
   session mean. Every figure is the engine's own - timings on the closing frame - never a guess. */
function paintHeadTelemetry() {
  const live = document.querySelector('.head-telemetry__live');
  const last = document.querySelector('.head-telemetry__last');
  if (!live || !last) return;
  const liveText = liveTokS > 0 ? `live ${liveTokS.toFixed(1)} tok/s` : '';
  const bits = [];
  if (lastTokS > 0) bits.push(`${lastTokS.toFixed(1)} tok/s`);
  if (lastPpts > 0) bits.push(`${Math.round(lastPpts)} ppts`);
  if (sessionAvgTokS > 0) bits.push(`avg ${sessionAvgTokS.toFixed(1)}`);
  const lastText = bits.join(' - ');
  const sig = `${liveText}|${lastText}`;
  if (sig === headTelemetrySig) return;
  headTelemetrySig = sig;
  if (live.textContent !== liveText) live.textContent = liveText;
  if (last.textContent !== lastText) last.textContent = lastText;
  const strip = live.parentElement;
  if (strip) strip.dataset.empty = liveText === '' && lastText === '' ? 'true' : 'false';
}
schedule('headstatus', () => paintHeadEngineStatus(), 2000, null);

/* Block 3: the context usage bar. Top-left of the head, beside the title: a slim track and a numeric
   counter ("220K / 1M") showing how much of the model's context window the session fills. The figures
   are the engine's own live counters - /api/engine/metrics answers kv_used_tokens and kv_max_tokens -
   never a client-side guess. A stopped engine or one that does not report the counters leaves the bar
   honestly unmeasured; no fill is ever invented. */
let contextBarSig = '';
function formatTokenCount(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v <= 0) return '0';
  if (v >= 1000000) {
    const m = v / 1000000;
    return `${m >= 10 ? Math.round(m) : Math.round(m * 10) / 10}M`;
  }
  if (v >= 1024) {
    /* A power-of-two context window (32768, 65536, 131072...) is a binary figure and reads as its
       exact binary K - 32K, 64K, 128K - not the decimal rounding that turns 32768 into 33K. Any
       other figure rounds the decimal K. */
    return v % 1024 === 0 ? `${v / 1024}K` : `${Math.round(v / 1000)}K`;
  }
  return String(Math.round(v));
}
async function paintContextBar() {
  const bar = document.querySelector('.head-context');
  if (!bar) return;
  const fill = bar.querySelector('.head-context__fill');
  const value = bar.querySelector('.head-context__value');
  if (!fill || !value) return;
  let data = null;
  try { data = obj(await api.get('/api/engine/metrics')); } catch { data = null; }
  const max = num(obj(data).kv_max_tokens, 0);
  const used = num(obj(data).kv_used_tokens, 0);
  const measured = obj(data).measured === true && max > 0;
  const activeModel = getActiveModelOfRecord();
  const capacity = activeModel.contextLength || num(uiPref('calcContext', 32768), 32768);
  const hasModel = Boolean(activeModel.id || activeModel.path || activeModel.provider);
  /* Standby still carries the open chat: with the engine down there is no kv_used_tokens to read, so
     the counter estimates the transcript this window holds - a char-over-4 figure over every message
     the open session carries - beside the capacity the model serves. The estimate rides the
     signature, so the bar follows the chat as it grows even while nothing is generating. */
  let est = 0;
  if (!measured && hasModel) {
    try {
      const sess = activeSession();
      const msgs = (sess && sess.messages) || [];
      let chars = 0;
      for (const m of msgs) {
        const c = obj(m).content;
        chars += (typeof c === 'string' ? c.length : JSON.stringify(c || '').length);
      }
      est = Math.round(chars / 4);
    } catch { est = 0; }
  }
  const sig = measured ? `${Math.round(used)}|${Math.round(max)}` : (hasModel ? `idle|${Math.round(capacity)}|${est}` : 'unmeasured');
  if (sig === contextBarSig) return;
  contextBarSig = sig;
  setKvFacts(used, max, measured);
  if (!measured) {
    /* The fill tracks the estimate: the bar reads as "this chat fills this much of the window" even
       before an engine is up to confirm it. */
    const estPct = capacity > 0 ? Math.max(0, Math.min(100, (est / capacity) * 100)) : 0;
    fill.style.width = `${Math.round(estPct)}%`;
    /* UI polish: with a model selected the capacity is a known fact even while the engine is idle -
       the configured context window the planner serves. The counter reads the open chat's estimate
       over capacity; only a machine with no model at all stays honest about the unmeasured state. */
    if (hasModel) {
      value.textContent = `${formatTokenCount(est)} / ${formatTokenCount(capacity)}`;
      bar.setAttribute('aria-valuenow', String(Math.round(estPct)));
      bar.dataset.empty = 'false';
    } else {
      value.textContent = 'unmeasured';
      bar.setAttribute('aria-valuenow', '0');
      bar.dataset.empty = 'true';
    }
    return;
  }
  const pct = Math.max(0, Math.min(100, (used / max) * 100));
  fill.style.width = `${Math.round(pct)}%`;
  value.textContent = `${formatTokenCount(used)} / ${formatTokenCount(max)}`;
  bar.setAttribute('aria-valuenow', String(Math.round(pct)));
  bar.dataset.empty = 'false';
}
schedule('context', () => paintContextBar(), 2000, null);


/* The strip the mockups draw above all three plates: the mark and the word at the left, the three
   window tiles at the right, and the whole band draggable except under the tiles. It paints no canvas
   of its own - the smoke field shows through it - so the plates below keep reading as glass on silk. */
function titlebarMarkup() {
  const bar = el('header', 'st-titlebar', { 'data-tauri-drag-region': 'true' });
  /* No brand here. The word lives once, above the New chat capsule, and this band is what its name
     says: a drag strip closing with the three window tiles. UI Overhaul 2 moved the telemetry strip
     down into the head band's tool cluster, beside the model quick-switcher, so the speed of the
     turn in flight reads next to the model that produced it and this band stays one clean drag row. */
  bar.append(windowControls());
  return bar;
}

function headMarkup() {
  /* The header strip drags the window too: the attribute plus `-webkit-app-region: drag` in the sheet.
     It paints no canvas of its own, and every control that lives under it carries no-drag in the sheet
     too, so a click on a tool button can never turn into a grab of the whole window. The three window
     tiles no longer ride here - they live in the full-width titlebar above the plates, where the
     mockups draw them - but the anchor stays for anything another layer hangs on the head. */
  const head = el('header', 'main__head', { 'data-tauri-drag-region': 'true', 'data-testid': 'chat-header' });
  head.append(el('div', 'main__head__title', { text: 'Untitled chat', 'data-testid': 'chat-title' }));
  /* Block 3: the context usage bar rides the head's top-left, beside the title. A slim track and a
     numeric counter ("220K / 1M") - the engine's own live counters, painted by paintContextBar below.
     It is a reading, not a control: no click, no door. An engine that is not reporting leaves it
     honestly unmeasured rather than painting a fill nobody measured. */
  head.append(el('div', 'head-context', {
    'data-testid': 'head-context-bar',
    role: 'meter',
    'aria-label': 'Context window usage',
    'aria-valuemin': '0',
    'aria-valuemax': '100',
    'aria-valuenow': '0',
    title: 'Context window: tokens the session holds of the window this model serves',
  }, [
    el('span', 'head-context__track', {}, [el('span', 'head-context__fill')]),
    el('span', 'head-context__value xs muted', { text: 'unmeasured' }),
  ]));
  /* HOTFIX: the workspace pill and the model pill are ONE group on the right, before the action
     icons - never the workspace stranded on the far left while the model pill sits alone on the
     far right. The pill rides the tool cluster as its first child, the model pill seats beside it,
     and the icon doors (Run settings, Search, Carry, Theme) close the row. The full root lives in
     the pill's title and in the dialog it opens; the face keeps a readable band (min-width plus a
     clamp) at 1920 and at 960 alike, so neither pill ever crushes to a dot. */
  const wsBtn = el('button', 'st-btn head-ws-btn', {
    type: 'button',
    title: 'Workspace root',
    'aria-label': 'Workspace root',
    'data-testid': 'head-workspace-pill',
  }, [sprite('i-folder', 15), el('span', 'head-ws-btn__label', { text: 'Select workspace...' })]);
  wsPillEl = wsBtn;
  wsBtn.addEventListener('click', (event) => {
    event.preventDefault();
    event.stopPropagation();
    openWorkspaceDialog();
  });
  void refreshWorkspacePill();
  /* Stage 9.11: the engine word that used to ride beside the title is gone. The rail's chip at the
     left names the model's activity - reading, generating, idle, off - and the gauge below it
     carries the machine; a second state word at the top repeated the rail in a smaller voice. */
  head.append(el('div', 'chat-toolbar__conversation'));
  const tools = el('div', 'head-tools');
  tools.append(wsBtn);
  /* UI Overhaul 4: the carry door - one click opens a fresh chat pre-seeded with this chat's
     handover card. ./native-chat.js keeps it hidden while the open chat holds no turns, so the
     census never finds a door that mutates an empty session. */
  const carryBtn = el('button', 'st-btn head-carry-btn', {
    type: 'button',
    'data-testid': 'chat-carry',
    title: 'Carry to new chat',
    'aria-label': 'Carry to new chat',
    hidden: 'true',
  }, [sprite('i-new-chat', 16)]);
  carryBtn.addEventListener('click', () => { void carryToNewChat(); });
  tools.append(carryBtn);
  /* Stage 9.7c-C3: the model selector rides the same cluster - the pill the menu module mounts.
     Choosing a model writes the run config only; resident weights move through the menu's own
     confirmation, never through a stray click. */
  mountModelPill(tools);
  /* UI Overhaul 2: the telemetry strip rides this cluster beside the model pill - the generation
     speed of the turn in flight and of the last one, in the frame's own quiet type. It paints
     nothing while nothing has generated, so a fresh window carries no noise. */
  const telemetry = el('span', 'head-telemetry', {
    'data-testid': 'head-telemetry',
    title: 'Generation speed: live, last turn and session mean',
  }, [
    el('span', 'head-telemetry__live', { text: '' }),
    el('span', 'head-telemetry__last', { text: '' }),
  ]);
  telemetry.dataset.empty = 'true';
  tools.append(telemetry);
  /* UI Overhaul 2: the palette sheet's artist-palette door is replaced by one clean sun / moon
     toggle. The glyph mirrors the scheme the button leaves - a moon on the dark window, a sun on
     the light one - and the click flips the family through ./theme.js's smart toggle, which restores
     the exact palette this side left off on. The icon and the label re-sync on the `unstrata-scheme`
     event, so a flip from anywhere repaints this tile. */
  const themeBtn = el('button', 'st-btn head-theme-btn', {
    type: 'button',
    'data-testid': 'head-theme-toggle',
  }, [sprite('i-sun', 16)]);
  const syncThemeToggle = () => {
    const light = document.documentElement.dataset.theme === 'light';
    const use = themeBtn.querySelector('use');
    if (use) use.setAttribute('href', `icons/sprite.svg#${light ? 'i-moon' : 'i-sun'}`);
    const label = light ? 'Switch to dark theme' : 'Switch to light theme';
    /* The sentence rides `data-tip`, not the native `title`: the header's hover card is themed per
       scheme and anchored right against the tile, so it can never clip off the window's right edge. */
    themeBtn.dataset.tip = label;
    themeBtn.setAttribute('aria-label', label);
  };
  themeBtn.addEventListener('click', () => {
    /* The smart toggle: flip the family, and the theme engine restores the exact palette this side
       left off on - OLED Black and Pure White, the two ladders the studio kept. */
    if (typeof window.unstrataThemeToggle === 'function') window.unstrataThemeToggle();
    else if (typeof window.unstrataSchemeSet === 'function') window.unstrataSchemeSet(document.documentElement.dataset.theme === 'light' ? 'dark' : 'light');
    else document.documentElement.dataset.theme = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    syncThemeToggle();
  });
  syncThemeToggle();
  document.addEventListener('unstrata-scheme', syncThemeToggle);
  tools.append(themeBtn);
  head.append(tools);
  return head;
}

/* D8-1: this window is frameless glass, so the three controls the OS used to draw are the page's to
   paint. Each tile is one POST /api/window and one WM_SYSCOMMAND in the host: the kernel moves the
   window, this layer only asks. A tile the kernel refused hides the whole cluster rather than staying
   painted as a door that opens nowhere, and under `--safe-mode` the host says the frame is the OS's,
   so the cluster hides and the caption the system draws stands alone. */
function windowControls() {
  const cluster = el('div', 'st-winctl', { 'aria-label': 'Window controls' });
  for (const [action, label, glyph] of [
    ['minimize', 'Minimize', 'i-win-minimize'],
    ['maximize', 'Maximize', 'i-win-maximize'],
    ['close', 'Close', 'i-x'],
  ]) {
    const tile = el('button', 'st-winctl__btn', {
      type: 'button',
      title: label,
      'aria-label': label,
      'data-action': action,
    }, [sprite(glyph, 14)]);
    tile.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      /* The word is read off the tile at the moment of the click, not remembered from the loop that
         built the cluster. `syncWindowFrame` rewrites `data-action` between maximize and restore every
         time the host says which state the window is in, and a captured word kept asking for "maximize"
         from a tile that had already become Restore: the glyph changed, the ask did not, and the window
         that fills the screen refused to come back down. */
      void moveWindow(str(tile.dataset.action) || action, tile);
    });
    cluster.append(tile);
  }
  /* Whether a frame exists and whether the window fills the screen are the host's facts: the page has
     no honest way to read either from the DOM, and both change what this cluster paints. Asked once at
     boot and again on every resize, which is the event a maximise or a snap actually raises. */
  void syncWindowFrame();
  /* Coalesced, not per event: a dragged border raises WM_SIZE dozens of times a second and the answer
     behind this request is one fact per gesture. See `requestWindowFrameSync`. */
  window.addEventListener('resize', () => { requestWindowFrameSync(); });
  return cluster;
}

/* The window frame is asked about, not measured: `GET /api/window` costs the host a kernel read
   (frameless state, IsZoomed) on every call. WM_SIZE arrives continuously while a border is dragged -
   sixty to a hundred and twenty events a second on this machine, each one of them used to raise one
   request - while the two facts this page paints from that answer change once per gesture, not once
   per pixel. So the asks are coalesced: at most one request in flight at a time, a leading ask whenever
   the last one is older than REFRESH_MS (which is what keeps the restore glyph honest through a long
   drag or a snap), and one trailing ask once the events have been quiet for QUIET_MS. A quiet window
   pays nothing, a dragged one pays about six asks a second instead of a hundred and twenty. */
const FRAME_SYNC_QUIET_MS = 140;
const FRAME_SYNC_REFRESH_MS = 500;
let frameSyncTimer = 0;
let frameSyncBusy = false;
let frameSyncDirty = false;
let frameSyncLastAt = 0;

async function runWindowFrameSync() {
  if (frameSyncBusy) { frameSyncDirty = true; return; }
  frameSyncBusy = true;
  frameSyncLastAt = Date.now();
  try { await syncWindowFrame(); } finally { frameSyncBusy = false; }
  // A resize that landed while this request was on the wire is answered by one more pass, so the page
  // never keeps a frame that is older than the last event it saw.
  if (frameSyncDirty) { frameSyncDirty = false; void runWindowFrameSync(); }
}

function requestWindowFrameSync() {
  if (!frameSyncBusy && Date.now() - frameSyncLastAt >= FRAME_SYNC_REFRESH_MS) { void runWindowFrameSync(); return; }
  frameSyncDirty = true;
  if (frameSyncTimer) return;
  frameSyncTimer = setTimeout(() => {
    frameSyncTimer = 0;
    frameSyncDirty = false;
    void runWindowFrameSync();
  }, FRAME_SYNC_QUIET_MS);
}

async function syncWindowFrame() {
  let facts = null;
  try { facts = await api.get('/api/window'); } catch { facts = null; }
  facts = obj(facts);
  const root = document.documentElement;
  /* `glass` is what the host builds unless the operator asked for safe mode; a host that does not
     answer at all is treated as glass, because that is the frame this release ships with. */
  root.dataset.unstrataFrame = facts.frameless === false ? 'native' : 'glass';
  root.dataset.unstrataMax = facts.maximized === true ? 'true' : 'false';
  const tile = document.querySelector('.st-winctl__btn[data-action="maximize"], .st-winctl__btn[data-action="restore"]');
  if (tile) {
    const maximized = facts.maximized === true;
    const action = maximized ? 'restore' : 'maximize';
    const label = maximized ? 'Restore' : 'Maximize';
    tile.dataset.action = action;
    tile.setAttribute('title', label);
    tile.setAttribute('aria-label', label);
    const use = tile.querySelector('use');
    if (use) use.setAttribute('href', `icons/sprite.svg#${maximized ? 'i-win-restore' : 'i-win-maximize'}`);
  }
}

async function moveWindow(action, tile) {
  let answer = null;
  try { answer = await api.post('/api/window', { action }); } catch { answer = null; }
  /* The cluster only goes away when there is no window to act on at all. A single refused action is
     not that: the host reads the window state back from the kernel, and a control that hid itself the
     first time the kernel answered 0 left the person with a minimized window and no way back. */
  if (answer && answer.windowSeen === false) {
    const cluster = tile.closest('.st-winctl');
    if (cluster) cluster.hidden = true;
    return;
  }
  /* The backend did not answer - unreachable, deadlocked, or refused with 401/403. A transport failure
     always carries an `error` field; a healthy host's body never does, so this never fires for a live
     kernel that simply did not land the action (that keeps the cluster and re-syncs the frame). Fall back
     to the WebView's own control so the person is never trapped in a frozen window: close has a direct
     equivalent (window.close()), and minimize/maximize have no pure-WebView equivalent, but the close
     tile always works, so the window can always be left. */
  if (!answer || (answer.ok === false && answer.error)) {
    if (action === 'close') { window.close(); return; }
    void syncWindowFrame();
    return;
  }
  void syncWindowFrame();
}

function selectTab(name) {
  for (const tab of document.querySelectorAll('.settings-nav [role="tab"]')) {
    tab.setAttribute('aria-selected', tab.id === `settings-tab-${name}` ? 'true' : 'false');
  }
  for (const pane of document.querySelectorAll('.settings-pane')) {
    pane.hidden = pane.id !== `settings-panel-${name}`;
  }
  /* The Audio pane's level meter holds the microphone and an AudioContext while it is open. Leaving the
     tab gives both back at once, so the driver is free for the next capture - a reserved dictation stream
     survives, because releaseAudioHardware only touches what this module opened. */
  if (name !== 'audio') releaseAudioHardware();
}

/* ---- routing ------------------------------------------------------------ */

let route = 'chat';

function currentRoute() { return route; }

/* Stage 5B: keep-alive tab views. Every screen is built ONCE - the first time its route is visited -
   inside the main workspace, and every later switch only toggles the `hidden` flag and the active
   class. Nothing is destroyed and nothing is recreated, so scroll position, form inputs, calculator
   settings and open accordions survive every round trip and a switch costs one visibility flip: no
   "waiting for the host" flash, no remount. The History screen builds and mounts itself
   (./src/history-view.js); the chat screen is built with the shell because it is the boot route. */
const SCREEN_FACTORIES = {
  models: modelsMarkup,
  monitor: monitorMarkup,
  skills: skillsMarkup,
  settings: settingsMarkup,
  notes: notesMarkup,
};
const screensMounted = new Set(['chat']);

function ensureScreen(id) {
  const factory = SCREEN_FACTORIES[id];
  if (!factory || screensMounted.has(id)) return;
  screensMounted.add(id);
  const node = factory();
  const main = document.querySelector('[data-testid="main-workspace"]');
  if (main) main.append(node);
}

function routeFromHash() {
  const hash = str(window.location.hash || '');
  const match = /^#\/([a-z]+)/i.exec(hash);
  const id = match ? match[1].toLowerCase() : 'chat';
  return ROUTES.some((r) => r.id === id) ? id : 'chat';
}

function paintRoute() {
  const prevRoute = route;
  route = routeFromHash();
  /* UI Overhaul 3: Tasks lives inside Notes now. The old route still resolves - a bookmark, a test, a
     programmatic go("tasks") - but it opens the Notes screen with the Tasks surface active, so no
     caller ever lands on a screen the rail no longer names. The mapping happens before the screen is
     ensured so the Notes surface exists before the sub-tab is asked for. */
  const tasksRoute = route === 'tasks';
  if (tasksRoute) route = 'notes';
  ensureScreen(route);
  document.documentElement.dataset.route = route;
  for (const body of document.querySelectorAll('.main__body')) {
    const active = body.dataset.screen === route;
    if (active) {
      body.hidden = false;
      body.classList.remove('st-leaving');
      body.classList.add('is-active');
    } else if (!body.hidden) {
      /* Night Stage C: the leaving screen eases out over 140ms over the incoming fade instead of
         vanishing in one frame. The hide lands after the ease; a reduced-motion reader gets the
         instant cut from the sheet's own media query. No node is re-mounted: same screen, two
         classes. */
      body.classList.remove('is-active');
      body.classList.add('st-leaving');
      const leaving = body;
      window.setTimeout(() => {
        if (leaving.classList.contains('st-leaving')) {
          leaving.hidden = true;
          leaving.classList.remove('st-leaving');
        }
      }, 150);
    } else {
      body.hidden = true;
      body.classList.remove('is-active');
    }
  }
  for (const item of document.querySelectorAll('.nav__item[data-route]')) {
    item.setAttribute('aria-current', item.dataset.route === route ? 'page' : 'false');
  }
  if (tasksRoute) setNotesSubtab('tasks');
  /* The shared header names the screen that just opened: the chat's own title on Chat, the screen's
     name everywhere else. Without this the header kept the last open chat's title over screens that
     have nothing to do with it. */
  paintHeadTitle();
  if (route !== 'monitor') {
    offFrame('monitor-live');
    offFrame('monitor-chart');
  }
  /* Leaving Settings gives the Audio pane's level meter its hardware back, so the microphone and the
     context are not held for a window that is no longer showing them. A reserved dictation stream is left
     alone by releaseAudioHardware. */
  if (prevRoute === 'settings' && route !== 'settings') releaseAudioHardware();
  /* The screen that just opened paints its own data in this frame; the scheduler keeps it fresh after.
     Each manual walk also bumps its screen's scheduled deadline to the natural pace, so the tick that
     lands beside the entry does not walk the same doors a second time in the same instant. */
  if (route === 'skills') { void paintSkills(); bump('skills', 5000); }
  if (route === 'notes') { void paintNotes(); bump('notes', 4000); }
  /* The Storage & Disk Speed card needs the body that renderMonitor builds inside paintMonitor, so it is
     chained to run only after paintMonitor has resolved - never before the DOM exists. The two-second poll
     calls paintMonitor directly and must not re-fetch the drive census, so it stays out of this chain. */
  if (route === 'monitor') { void paintMonitor().finally(() => paintStorageCard()).then(() => paintDiagnostics()); bump('monitor', 2000); }
  if (route === 'models') { void paintModels(); bump('models', 4000); }
  if (route === 'settings') { void paintSettings(); bump('settings', 4000); }
}

function go(next) {
  /* UI Overhaul 3: go("tasks") opens Notes with the Tasks surface active. The route itself stays in
     the table for bookmarks and tests, but a caller asking for Tasks never lands on a standalone
     screen - it lands on the Notes screen's second surface, which is where the work lives now. */
  if (next === 'tasks') {
    window.location.hash = '#/notes';
    paintRoute();
    setNotesSubtab('tasks');
    return;
  }
  window.location.hash = next === 'chat' ? '#/chat' : `#/${next}`;
  paintRoute();
}
function mountShell() {
  /* Before anything is built: the stubs have to be in place before the first plate can ask a question. */
  hardenModals();
  const root = document.getElementById('root') || document.body;
  root.textContent = '';
  const app = el('div', 'app');
  /* Stage 5B keep-alive: only the chat screen is built with the shell, because it is the boot route.
     Every other screen is built the first time its route is visited (ensureScreen in paintRoute) and
     then kept mounted for the life of the window, so a switch is a visibility flip and never a rebuild.
     The History screen builds and mounts itself from ./src/history-view.js. */
  app.append(railMarkup(), el('div', 'main', { 'data-testid': 'main-workspace' }, [headMarkup(), chatMarkup()]));
  root.append(titlebarMarkup(), app);

  for (const item of document.querySelectorAll('.nav__item[data-route]')) {
    item.addEventListener('click', () => go(item.dataset.route));
  }
  /* The rail carries no theme door any more - the appearance controls live in Settings -> Appearance.
     If a frame still ships a door node, ./theme.js owns the sheet and this layer hands it over. */
  const themeDoor = document.querySelector('.nav__theme');
  if (themeDoor && typeof window.unstrataPaletteWireTheme === 'function') {
    window.unstrataPaletteWireTheme(themeDoor);
  }
  document.querySelector('.nav-new')?.addEventListener('click', () => freshChat());
  /* One delegated listener covers every row: the list is rebuilt after each answer, so a listener bound
     to a row would die with the node it was bound to. */
  document.querySelector('.nav__scroll')?.addEventListener('click', (event) => {
    const row = event.target?.closest?.('[data-chat]');
    if (!row) return;
    event.preventDefault();
    openSession(str(row.dataset.chat));
  });
  /* A rename or a save lands in ./src/sessions.js from another layer; the rail repaints from that
     answer instead of polling the door again. */
  document.addEventListener('unstrata-rail', () => paintChatRail());
  /* Block 5: the composer's Web pill and its repaint listener are gone - the RUN SETTINGS drawer
     owns the web switch now and listens to preference writes itself. */
  /* Stage 2: a deliberate click on an external link in a bubble or a search result never navigates
     this window and never hands a foreign scheme to the shell. The click is taken here, the host
     parses the URL and allows http and https only, and the Windows default browser opens it through
     the shell. The background XHR fence and /api/offline stay exactly as they were: this is the one
     door a deliberate click walks through, never a background request. */
  document.addEventListener('click', (event) => {
    const anchor = event.target && event.target.closest ? event.target.closest('a[href]') : null;
    if (!anchor) return;
    const href = anchor.getAttribute('href') || '';
    if (!/^https?:\/\//i.test(href)) return;
    let sameOrigin = false;
    try { sameOrigin = new URL(href, location.href).origin === location.origin; } catch { sameOrigin = false; }
    if (sameOrigin) return;
    event.preventDefault();
    void api.post('/api/web/open_link', { url: href }).catch(() => {});
  }, true);
  /* The Quote door on a bubble stages the quote for the next turn: the words come from the selection
     when one lives inside the row, else from the message's own visible text. The chip above the
     composer shows what is staged, and the send spends it onto the user message. */
  document.addEventListener('unstrata-quote', (event) => {
    stageQuoteFromRow(event && event.detail ? event.detail.row : null);
  });
  /* The vault's own two signals. A checkbox whose line moved under the preview, and a body saved in
     this window, both mean the stage on screen is no longer the file on disk, so the screen is read
     again from the host instead of being left showing what it painted a moment ago. paintNotes answers
     null when the Notes plate is not on screen, so a signal that arrives on another route is cheap.
     The notes plate carries a freshness window, so every vault signal drops the cached answer first:
     the move, the save and the open must read the vault anew, never the window's own past. */
  const rereadNotes = () => { plateCache.delete('notes'); void paintNotes(); };
  document.addEventListener('unstrata-vault-moved', rereadNotes);
  /* UI Overhaul 3: a card click, a backlink jump or any other open-the-note ask repaints the screen,
     because the editor, the outline and the Structure pane all read the note that just opened. */
  document.addEventListener('unstrata-vault-open', rereadNotes);
  document.addEventListener('unstrata-vault-saved', rereadNotes);
  /* The third way the Notes stage goes stale: the global search sheet chose a note (./src/global-search.js
     writes the choice through ./vault.js) while the Notes screen was already the screen on show, so no
     hash change is coming to repaint it. The stage is read again from the host, which is the same answer
     the screen's own note leaf gives. */
  document.addEventListener('unstrata-vault-pick', rereadNotes);
  /* Step 6: the History screen moved a chat's world - pin, name, category, or the file itself -
     and no hash change is coming. The rail lists the same chats, so the signal asks the host for
     the headers again (the in-RAM rows would paint the gone state) and repaints the rows from the
     answer rather than leaving a row the person just renamed. */
  document.addEventListener('unstrata-sessions-changed', () => {
    void loadSessions(str(store.activeId)).catch(() => {}).finally(() => paintChatRail());
  });
  /* The view choices arrive after the plates were built; this repaints the switches with the host's
     answer instead of the default the plate was assembled with. The chat rail is one of those plates:
     its first paint happens before `/api/ui/settings` has answered, so without this line the pins the
     host already holds never reach the Pinned group until some other door repaints the rail. */
  document.addEventListener('unstrata-prefs', () => { paintChatRail(); paintPermissions(); paintSubagentSwitch(); paintDesktopControlSwitch(); paintSkillSwitches(); paintMtpSelect(); syncThinkingSelect(); });
  /* Stage 5B: Escape closes the Manage models sheet when it is open - the same one-binding-at-mount
     shape every other sheet door on this page keeps, so the churn sweep never sees a new bind. */
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    const veil = document.querySelector('.main__body[data-screen="models"] .model-manage');
    if (veil && veil.hidden === false) setManageOpen(false);
  });

  const area = document.querySelector('.st-composer textarea');
  /* The bar carries more than one button now (the attach door sits in it), so Send is found by its own
     class rather than by being the first button in the row. */
  const button = document.querySelector('.st-composer .st-btn--primary');
  /* Draft-undo polish: a blocked send - the "wait" mode while an answer is still streaming - must
     never touch the textarea. The old handler cleared the field and restored it a beat later, and
     that round trip wiped the browser's undo history and jumped the caret: the words came back, but
     Ctrl+Z could not reach them. Now only the send itself clears the field, and only on the paths
     that take the draft, so a refusal leaves the field exactly as typed. The flag is the
     double-press guard the pre-clear used to be, and it only holds while no turn runs: one send at
     a time covers the wait between the press and the dispatch, while a press during a running turn
     must still reach send() - that is exactly the press the wait, live and queue modes answer. */
  let sendBusy = false;
  const fireSend = () => {
    if (!area || (sendBusy && !store.streaming)) return;
    const draft = area.value;
    sendBusy = true;
    void send(draft)
      .then((ok) => {
        sendBusy = false;
        /* A refused send (the blocked "wait" mode, or an empty field) leaves the words in place. A
           taken one already cleared the field inside send(); the guarded clear below only mops up a
           path that took the draft without clearing it, and never overwrites words typed after it. */
        if (ok === true && area.value === draft) {
          area.value = '';
          area.dispatchEvent(new Event('input', { bubbles: true }));
        }
      })
      .catch(() => { sendBusy = false; });
  };
  button?.addEventListener('click', () => {
    if (store.streaming) { stopStream(); return; }
    fireSend();
  });
  area?.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter' || event.shiftKey || event.defaultPrevented) return;
    event.preventDefault();
    fireSend();
  });

  window.addEventListener('hashchange', () => {
    paintRoute();
    const fromHash = /^#\/chat\/([^/?#]+)/i.exec(str(window.location.hash || ''));
    if (fromHash) openSession(fromHash[1]);
  });
  paintRoute();
  void bindChat();
}

export { ROUTES, SCREEN_TITLES, currentRoute, go, mountShell, paintHeadTitle, paintRoute, route, selectTab };
