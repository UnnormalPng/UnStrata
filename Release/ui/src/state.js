/* Shared reactive state for this interface.

   This module imports one leaf - ./src/prefs.js, the single door to the host's view choices - and
   nothing else, so it cannot take part in a cycle: prefs.js imports only ./api-client.js, which
   imports nothing. The entry and the domain modules read the same bindings from here; every write
   goes through one of the setters below, which is what keeps a live binding visible across module
   boundaries (an imported `let` is read-only in the importer, so direct assignment outside this file
   is not possible by design). */

import { api } from './api-client.js';
import { uiPref, writeUiPref } from './prefs.js';
import { normalizeModelRecord } from './model-safety.js';

/* ---------- contract guards ----------
   Every list read by this layer goes through arr()/obj(), so a missing field is an empty list and
   never a TypeError inside the frame. */
export const arr = (v) => (Array.isArray(v) ? v : []);
export const obj = (v) => (v && typeof v === 'object' && !Array.isArray(v) ? v : {});
export const str = (v) => (typeof v === 'string' ? v : v === null || v === undefined ? '' : String(v));
/* Block 4: the guard reads a number, not a type tag. A DOM control's `.value` is ALWAYS a string -
   a slider, a number field, a select - and every one of those reads feeds this guard, so the strict
   number-only form made every control fall back: the sliders snapped to their floor, the context
   fields reset to 32768, the stall field wrote 60 whatever was typed. A numeric string is a number
   as far as this layer is concerned; true garbage (words, empty, null, non-finite) still falls
   back, which is the guard's whole job. Numbers keep their exact previous path. */
export const num = (v, fallback = 0) => {
  if (typeof v === 'number') return Number.isFinite(v) ? v : fallback;
  if (typeof v === 'string' && v.trim() !== '') {
    const n = Number(v);
    if (Number.isFinite(n)) return n;
  }
  return fallback;
};

/* ---------- engine ---------- */
export let enginePhase = 'Stopped';
export let engineNote = 'No weights loaded.';
export let engineModel = '';
let engineRunning = false;
export let engineBackend = 'embedded';
/* UI Overhaul 2: the honest standby flag. The host restores a saved external provider at cold start
   with no local subprocess raised, so the word "Running" beside a provider URL was a contradiction:
   the local engine was in standby the whole time. The host answers it - provider "external" with a
   zero pid on /api/engine - and every engine word reads this flag instead of guessing. */
export let engineProviderOnly = false;
export function setEngineProviderOnly(value) { engineProviderOnly = value === true; }
/* The endpoint an external provider is aimed at. It is a fact the host answers with
   (`externalEndpoint` on /api/engine), never a copy this layer keeps for itself. */
export let engineEndpoint = '';
/* The stored workspace root is local context, not a model fact.  The native workspace pill feeds
   this binding so the cloud privacy snapshot can name the exact root without another host read. */
export let activeWorkspaceRoot = '';
export function setActiveWorkspaceRoot(value) { activeWorkspaceRoot = str(value).trim(); }
/* Whether this release can take pictures at all. The host derives it from the disk: an mmproj .gguf
   beside the weights plus the encoder that reads them. `visionFile` is the file the host found, so the
   Models card can name it; neither fact is a browser-side wish. */
export let engineVision = false;
export let engineVisionFile = '';
/* The port this release's engine service answers on. It is claimed at launch out of a band that starts
   at ENGINE_PORT_BASE_FALLBACK, so this layer never writes a port down as a fact: the host names it
   (`enginePort` on /api/health, `plan.port` on /api/engine) and every endpoint this screen builds comes
   out of that answer. The fallback is the base of the band, used only before the host has answered. */
const ENGINE_PORT_BASE_FALLBACK = 8080;
export let enginePort = 0;
export function setEnginePort(value) {
  const port = Math.round(num(value, 0));
  if (port >= 1 && port <= 65535) enginePort = port;
}
/// The endpoint an external provider is aimed at when the person has typed nothing: this machine's own
/// engine port, as the host named it.
export const engineEndpointDefault = () => `http://127.0.0.1:${enginePort || ENGINE_PORT_BASE_FALLBACK}/v1`;
export let autoStart = true;
/* The weights are a separate fact from the engine: a lazy raise answers on its claimed port while
   nothing is in memory. These three come from the host's own answers (/api/engine, /api/engine/logs),
   never from a guess, and they are what the Load model / Unload model buttons are painted from. */
export let weightsLoaded = false;
export let weightsMode = '';
export let loadingPercent = 0;
/* Block 2: the one authoritative lifecycle word and the active model, read straight off the host's
   unified `state` object (/api/health and /api/engine both answer it). Every surface that used to
   derive its own word from a different subset of fields now paints this one, so the head, the
   sidebar, the composer and the Monitor can never contradict each other. The empty string is the
   honest "the host has not answered yet"; the seven words are Stopped, Standby, Loading, Ready,
   Generating, Error and Missing. */
export let lifecycleState = '';
export let lifecycleModel = '';
export let lifecycleNote = '';

export const engineLive = () => engineRunning === true && enginePhase === 'Running';
/// A Load or Unload action is mid-flight: the engine is up, but the weights are being moved.
export const weightsBusy = () => enginePhase === 'Loading' || enginePhase === 'Unloading';

export function setEnginePhase(value) { enginePhase = value; }
export function setEngineNote(value) { engineNote = value; }
export function setEngineModel(value) {
  engineModel = value;
  setActiveModelSource('engine', value ? {
    kind: engineBackend === 'external' ? 'external' : 'local',
    id: value,
    label: value,
    provider: engineBackend === 'external' ? engineEndpoint : '',
    source: 'engine',
  } : null);
}
export function setEngineRunning(value) { engineRunning = value; }
export function setEngineBackend(value) {
  const next = str(value).trim() || 'embedded';
  const changed = next !== engineBackend;
  engineBackend = next;
  if (changed) setActiveModelSource('switch', null);
}
export function setEngineEndpoint(value) { engineEndpoint = str(value).trim(); }
export function setEngineVision(value) { engineVision = value === true; }
export function setEngineVisionFile(value) { engineVisionFile = str(value).trim(); }
export function setAutoStart(value) { autoStart = value; }
export function setWeightsLoaded(value) { weightsLoaded = value === true; }
export function setWeightsMode(value) { weightsMode = str(value); }
export function setLoadingPercent(value) { loadingPercent = Math.max(0, Math.min(100, Math.round(num(value, 0)))); }
/* Block 2: the setters for the unified lifecycle state. They take the whole object so a screen never
   reads half of it; an absent `state` (a host that has not answered, or an old build) leaves the
   previous values standing rather than painting a word the host never said. */
export function setLifecycleState(state) {
  const obj_ = state && typeof state === 'object' ? state : null;
  if (!obj_) return;
  const value = str(obj_.value).trim();
  if (value) lifecycleState = value;
  if (typeof obj_.model === 'string') {
    lifecycleModel = obj_.model;
    setActiveModelSource('lifecycle', obj_.model ? {
      kind: engineBackend === 'external' ? 'external' : 'local',
      id: obj_.model,
      label: obj_.model,
      provider: engineBackend === 'external' ? engineEndpoint : '',
      source: 'lifecycle',
    } : null);
  }
  if (typeof obj_.note === 'string') lifecycleNote = obj_.note;
}
/// Whether a model is actually resident or generating: the pill and the head use this single fact
/// instead of re-deriving it from phase plus weights plus bus.
export const modelActive = () => lifecycleState === 'Ready' || lifecycleState === 'Generating';

/* ---------- generation speed (Stage 9.11) ----------
   The engine's own counters, never a wall-clock guess: `tokS` is the last turn's decode speed,
   `ppts` its prompt (prefill) speed in prompt tokens per second, `liveTokS` the rough speed of the
   turn in flight, and `sessionAvgTokS` the running mean of the turns this session has answered.
   The head strip and the message footers paint from these four and from nothing else. */
export let lastTokS = 0;
export let lastPpts = 0;
export let liveTokS = 0;
export let sessionAvgTokS = 0;
export let liveTurnTokens = 0;

export function setTurnSpeed(tokS, ppts) {
  lastTokS = Math.max(0, num(tokS, 0));
  lastPpts = Math.max(0, num(ppts, 0));
  if (lastTokS > 0) {
    sessionAvgTokS = sessionAvgTokS > 0 ? (sessionAvgTokS + lastTokS) / 2 : lastTokS;
  }
}
export function setLiveTokS(value) { liveTokS = Math.max(0, num(value, 0)); }
export function setLiveTurnTokens(value) { liveTurnTokens = Math.max(0, num(value, 0)); }

/* ---------- monitor ---------- */
export let monitorState = 'idle';
export let queueDepth = 0;

export function setMonitorState(value) { monitorState = value; }
export function setQueueDepth(value) { queueDepth = value; }

/* ---------- the stream ---------- */
export let streamLive = false;
export let framesSeen = 0;
export let pendingRefusal = '';

export function setStreamLive(value) {
  const next = value === true;
  if (streamLive === next) return;
  streamLive = next;
  // The stream's live state is also a fact the sheet can read: the root carries it as an attribute so
  // the active Thinking fold can breathe a monochrome pulse while tokens are still arriving, without
  // any rule needing to know which row the stream owns. When the stream closes, the live mark comes
  // off every fold at once, so a finished answer never keeps breathing.
  try {
    const root = document.documentElement;
    if (root) {
      root.dataset.streamLive = next ? 'true' : 'false';
      if (!next) {
        for (const node of document.querySelectorAll('[data-stream-live-mark="true"]')) {
          node.dataset.streamLiveMark = 'false';
        }
        // UI Overhaul 2: the tool badges come off too - a finished run leaves no breathing line.
        for (const node of document.querySelectorAll('.unstrata-tool-badge[data-live="true"]')) {
          node.dataset.live = 'false';
        }
      }
    }
  } catch { /* no document yet */ }
}
export function setFramesSeen(value) { framesSeen = value; }
export function setPendingRefusal(value) { pendingRefusal = value; }

/* ---------- the unified active model-of-record (UA08) ----------
 * Precedence is deliberate: a committed transaction override, then the active external profile,
 * then a live engine/lifecycle record, then the selected local model.  The external profile only
 * wins while engineBackend is external; a saved provider must not displace a running local model.
 * `session.model` is separate historical metadata and is never changed by this resolver or by
 * viewing a chat. */
const modelSources = { external: null, engine: null, lifecycle: null, selection: null };
let activeModelOverride = null;

export function setActiveModelSource(source, record) {
  if (source === 'external-profile') source = 'external';
  if (source === 'engineModel') source = 'engine';
  if (source === 'lifecycleModel') source = 'lifecycle';
  if (source === 'selectedModelName') source = 'selection';
  let normalized = record ? normalizeModelRecord(record) : null;
  if (source === 'external' && normalized) normalized = normalizeModelRecord({ ...normalized, kind: 'external' });
  if (source === 'selection' && normalized) normalized = normalizeModelRecord({ ...normalized, kind: 'local' });
  if (source === 'switch') activeModelOverride = normalized;
  else if (Object.prototype.hasOwnProperty.call(modelSources, source)) {
    if (source === 'selection' && normalized && modelSources.selection) {
      modelSources.selection = normalizeModelRecord({ ...modelSources.selection, ...normalized });
    } else {
      modelSources[source] = normalized;
    }
  }
  if (source !== 'selection') {
    try { document.dispatchEvent(new CustomEvent('unstrata-model-record', { detail: { source } })); } catch { /* no document yet */ }
  }
}

export function getActiveModelOfRecord() {
  if (activeModelOverride) return { ...activeModelOverride };
  if (engineBackend === 'external') {
    const live = engineLive() && modelSources.engine && modelSources.engine.kind === 'external' ? modelSources.engine : null;
    const record = modelSources.external || live || normalizeModelRecord({
      kind: 'external', id: engineModel || '', label: engineModel || 'External provider',
      provider: engineEndpoint, source: 'external-profile',
    });
    return { ...record };
  }
  if (engineLive() && modelSources.engine && modelSources.engine.kind === 'local') return { ...modelSources.engine };
  if (modelActive() && modelSources.lifecycle && modelSources.lifecycle.kind === 'local') return { ...modelSources.lifecycle };
  if (modelSources.selection) return { ...modelSources.selection };
  return normalizeModelRecord({ kind: 'local', source: 'none' });
}

export let selectedModelName = '';
export let kvUsedTokens = 0;
export let kvMaxTokens = 0;
export let kvMeasured = false;
export function setSelectedModelName(value) { selectedModelName = String(value || ''); }
export function setKvFacts(used, max, measured) {
  kvUsedTokens = Number(used) || 0;
  kvMaxTokens = Number(max) || 0;
  kvMeasured = measured === true;
}

/* Session Last-Used Model is a read-only view of metadata for the viewed chat.  viewSessionModel
 * only initializes a missing record; recordSessionModel is called by an actual dispatched turn. */
const sessionModelRecords = new Map();
let viewedSessionKey = '';
export function viewSessionModel(sessionKey, model, kind = '') {
  const key = str(sessionKey) || 'draft';
  viewedSessionKey = key;
  if (!sessionModelRecords.has(key)) sessionModelRecords.set(key, { key, model: str(model), kind: str(kind) });
}
export function recordSessionModel(sessionKey, model, kind = '') {
  const key = str(sessionKey) || 'draft';
  viewedSessionKey = key;
  sessionModelRecords.set(key, { key, model: str(model), kind: str(kind) });
}
export function getSessionRecordedModel(sessionKey = viewedSessionKey) {
  const key = str(sessionKey) || 'draft';
  return { ...(sessionModelRecords.get(key) || { key, model: '', kind: '' }) };
}

/* ---------- transcript ---------- */
export let transcriptCut = null;
export const versionStore = new Map();

export function setTranscriptCut(value) { transcriptCut = value; }

/* ---------- logs ---------- */
export let logsSeen = '';
export let logsStatus = '';
export let logsSource = '';
let logsCleared = false;
export let logsOpen = false;

/* `follow logs` decides whether the terminal sticks to the newest line. The choice is the person's, so
   it survives a restart and a second profile; it is read from the host's file, never from browser
   storage, and when it is off, reading history does not get dragged back to the bottom. */
export let logsFollow = uiPref('logsFollow', true);

export function setLogsSeen(value) { logsSeen = value; }
export function setLogsStatus(value) { logsStatus = value; }
export function setLogsSource(value) { logsSource = value; }
export function setLogsCleared(value) { logsCleared = value === true; }
export function setLogsOpen(value) { logsOpen = value === true; }
export function setLogsFollow(value) {
  logsFollow = value === true;
  void writeUiPref('logsFollow', logsFollow);
}

/* ---------- screens ---------- */
export let agentsOpen = false;

export let voiceAvailable = null;

export function setAgentsOpen(value) { agentsOpen = value === true; }

export function setVoiceAvailable(value) { voiceAvailable = value === true; }

/* ---------- sound ---------- */
export const SOUND_VOLUME_DEFAULT = 80;

/* A stored value outside the range or a non-number falls back to the default rather than being
   trusted. The volume is stepped in fives because the slider paints in fives. */
export const clampVolume = (v) => {
  const n = Number(v);
  if (!Number.isFinite(n)) return SOUND_VOLUME_DEFAULT;
  return Math.min(200, Math.max(0, Math.round(n / 5) * 5));
};

export let soundVolume = clampVolume(uiPref('soundVolume', SOUND_VOLUME_DEFAULT));

export function setSoundVolume(value) {
  soundVolume = clampVolume(value);
  void writeUiPref('soundVolume', soundVolume);
}

/* ---------- settings switches ----------
   Two switches with a real default: Strict English is ON, Content safety is ON. A stored "false" is
   the only way to turn either off, so a fresh profile never ships CJK output or a bypass. Both figures
   are the host's, read from data\ui_prefs.json through ./prefs.js. */

export const strictEnglishOn = () => {
  return uiPref('strictEnglishOn', true) !== false;
};
export const contentSafetyOn = () => {
  return uiPref('contentSafetyOn', true) !== false;
};
export const setContentSafety = (on) => {
  void writeUiPref('contentSafetyOn', on !== false);
};

/* ---------- Reply Language (Step 7A) ----------
   The old single switch had one boolean for two different asks, and the host says so itself:
   engine/vocab_mask.rs maps the legacy `strict_english` true to `block_cjk` and waits for this
   three-state control to arm the ASCII ceiling. The three choices are the words that file parses:
   - `block_cjk`     - CJK ideographs banned, everything else answers as written;
   - `strict_english` - ASCII only (the label reads "Strict ASCII", which is what the mask does);
   - `off`           - nothing is banned.
   The choice lives on the host's preference file (`replyLanguage` in data\ui_prefs.json), and the
   legacy `strictEnglishOn` key is kept in step with it (true for either masking mode) so a reader
   that still asks the old question gets the same truth as before the split. */
export const REPLY_LANGUAGES = ['block_cjk', 'strict_english', 'off'];
const readReplyLanguage = () => {
  const named = String(uiPref('replyLanguage', ''));
  if (REPLY_LANGUAGES.indexOf(named) >= 0) return named;
  return strictEnglishOn() ? 'block_cjk' : 'off';
};
export let replyLanguage = readReplyLanguage();
export function setReplyLanguage(value) {
  const next = REPLY_LANGUAGES.indexOf(String(value)) >= 0 ? String(value) : 'off';
  replyLanguage = next;
  void writeUiPref('replyLanguage', replyLanguage);
  void writeUiPref('strictEnglishOn', replyLanguage !== 'off');
}

/* ---------- While an answer is being written (Step 5) ----------
   The three ways a message sent while an answer is streaming is handled:
   - `wait`  - the send is blocked until the current turn finishes;
   - `after` - the message is queued and sent as soon as the turn completes (the shipped default);
   - `live`  - the stream is aborted, the interrupted answer is normalized, and the message goes out.
   The choice lives on the host's preference file (`whileWriting` in data\ui_prefs.json), and the
   host's door accepts only these three spellings (compat/prefs.rs), so a value outside them falls
   back to the shipped default rather than being stored as a promise no runner acts on. */
const WHILE_WRITING_MODES = ['wait', 'after', 'live'];
const readWhileWriting = () => {
  const named = String(uiPref('whileWriting', ''));
  if (WHILE_WRITING_MODES.indexOf(named) >= 0) return named;
  return 'after';
};
export let whileWriting = readWhileWriting();
export function setWhileWriting(value) {
  const next = WHILE_WRITING_MODES.indexOf(String(value)) >= 0 ? String(value) : 'after';
  whileWriting = next;
  void writeUiPref('whileWriting', whileWriting);
}

/* The scheme is not state here: ./theme.js reads the theme file the host names and paints
   `data-theme` and `data-palette` from it, so there is no stored Light/Dark choice and no palette key in
   browser storage to reconcile against. */

/* The cue switches are not state here and not browser storage: the mute switch and the cue profile are
   view choices the host stores in `data\ui_prefs.json`, read through ./src/prefs.js on boot and written
   back through the same door. */

/* How many subagents the host says are running. The poll in ./monitor.js writes it; the robot door
   reads it, so the count is a fact in state rather than a field of a wiring object. */
export let agentsCount = 0;
export function setAgentsCount(value) { agentsCount = Math.max(0, num(value, 0)); }

/* The host's own answer about whether Send may raise the engine. ./inspector.js writes it from
   /api/engine, the composer and the entry read it. */
export let raiseReady = false;
export function setRaiseReady(value) { raiseReady = value === true; }


export function setAgentTurns(value) { agentTurns = value; }
function setLastChatPayload(value) { lastChatPayload = value; }
export function setLastToolSig(value) { lastToolSig = value; }
export function setToolLoopBlocked(value) { toolLoopBlocked = value; }
/* The figure is the truth for this frame; the host copy is a preference. A Ctrl+wheel burst used to POST
   once per tick, so the write is re-armed and flushed on the trailing edge: one request per gesture. A
   window closed inside the window loses at most one step, and the next change carries the live figure. */
const UI_ZOOM_WRITE_MS = 250;
let uiZoomWrite = 0;
function setUiZoom(value) {
  const n = Number(value);
  uiZoom = zoomFigure(n);
  if (uiZoomWrite) clearTimeout(uiZoomWrite);
  uiZoomWrite = setTimeout(() => {
    uiZoomWrite = 0;
    void writeUiPref('uiZoom', uiZoom);
  }, UI_ZOOM_WRITE_MS);
}

  export let enginePanel = null;

  // The host's launch view (`GET /api/engine/config`), read once per session; the Run shutter's tier
  // note prints the figures the host measured from it.
  export let launchCfg = null;

  /* The run choices - thinking depth, sampling and stop strings - are asks the wire carries, so they
     live on the host as `data\run_settings.json` through /api/run/settings. Browser storage holds none
     of them; this module keeps the host's answer as the copy the composer paints. */
  let runStored = {};
  /* One normalizer for every copy of the run choices. The host's answer, the object a plate hands back
     and the copy this module keeps all go through it, so `readInspector()` can never return a field
     spelling the host did not send, and two copies of the same choices always come out identical.
     `bypassMode` is the one field the run file does not carry: it resolves through the view-prefs door,
     so a missing field lands on the same value every read instead of a fresh default. */
  const normalizedObjects = new WeakSet();
  const normalizeInspector = (raw) => {
    const base = obj(raw);
    // Zero is an explicit value, never an absent slider value. Keep it before applying the painted
    // bands so an external override such as topK:0 is not silently changed to the slider minimum.
    const bounded = (value, fallback, min, max, integer = false) => {
      const n = num(value, fallback);
      if (n === 0) return 0;
      const rounded = integer ? Math.round(n) : n;
      return Math.min(max, Math.max(min, rounded));
    };
    const normalized = {
      thinking: LEVELS.includes(str(base.thinking)) ? str(base.thinking) : DEFAULTS.thinking,
      system: str(base.system),
      temperature: bounded(base.temperature, DEFAULTS.temperature, 0, 1),
      minP: bounded(base.minP, DEFAULTS.minP, 0, 0.2),
      topK: bounded(base.topK, DEFAULTS.topK, 1, 100, true),
      // Step 7A: the two sampling asks the sliders in the run column paint. The bands are the ones the
      // host validates its own launch config against (engine/budget.rs: top_p 0.01..1, repetition 0..2),
      // narrowed to what this window draws. Both defaults are the neutral figure - a stored run file
      // from before the split carries neither, and a neutral figure asks the engine nothing new.
      topP: bounded(base.topP, DEFAULTS.topP, 0.01, 1),
      repeatPenalty: bounded(base.repeatPenalty, DEFAULTS.repeatPenalty, 0.5, 2),
      /* Stage 9.7c-C4: the presence penalty joins the sampling asks. The band is the engine's own
         validation (engine/budget.rs accepts presence_penalty -2..2); the neutral figure asks the
         engine nothing new, so a run file from before the field carries it as 0. */
      presencePenalty: bounded(base.presencePenalty, DEFAULTS.presencePenalty, -2, 2),
      output: bounded(base.output, DEFAULTS.output, 1, 65536, true),
      bypassMode: BYPASS.some((b) => b.mode === str(base.bypassMode)) ? str(base.bypassMode) : readBypassMode(),
      mode: ['auto', 'manual', 'plan'].includes(str(base.mode)) ? str(base.mode) : DEFAULTS.mode,
      /* The load profile is not a wire ask: it is how the host schedules the engine it raises, so it
         is read at launch and a change here applies to the NEXT raise. */
      loadProfile: LOAD_PROFILES.includes(str(base.loadProfile)) ? str(base.loadProfile) : DEFAULTS.loadProfile,
      stop: Array.isArray(base.stop) ? base.stop.map(str).filter((s) => s).slice(0, 16) : [],
    };
    normalizedObjects.add(normalized);
    return normalized;
  };
  export const readInspector = () => normalizeInspector(runStored);

  /* Two copies of the run choices are equal when every field of the normalized shape is equal. The
     shape is built by one function, so its key order is fixed and one comparison covers the scalars
     and the stop list. */
  const sameInspector = (a, b) => JSON.stringify(a) === JSON.stringify(b);

  /* The recursion guard. Plates repaint from `unstrata-run`, and a write raises that event, so a write
     that changed nothing must raise nothing at all: no POST to the run door, no POST to the view door,
     no event, no rebuild. While one write is in flight a later one is kept as the newest pending value
     and runs once the first settles, so a dragged slider never loses its final figure and a rebuild
     cannot stack writes behind one another. */
  let writing = false;
  let pendingWrite = null;
  const SAMPLING_KEYS = ['temperature', 'minP', 'topK', 'topP', 'repeatPenalty', 'presencePenalty', 'output'];
  let autoSampling = new Set(SAMPLING_KEYS);
  const syncAutoSampling = (raw) => {
    const base = obj(raw);
    for (const key of SAMPLING_KEYS) {
      if (base[key] === undefined || base[key] === null || base[key] === '') autoSampling.add(key);
      else autoSampling.delete(key);
    }
  };
  export const samplingIsAuto = (key) => autoSampling.has(key);
  export const resetAutoSampling = () => { autoSampling = new Set(SAMPLING_KEYS); };
  const sameAutoSampling = (a, b) => a.size === b.size && [...a].every((key) => b.has(key));

  /* An explicit output budget is checked against the host's active context. Auto/unset stays out of
     the guard so the model and generation_config.json defaults remain authoritative. */
  export function maxTokensContextIssue(settings, promptTokens = null) {
    if (samplingIsAuto('output')) return null;
    const output = num(settings ? settings.output : undefined, NaN);
    if (!Number.isFinite(output) || output <= 0) return null;
    const active = getActiveModelOfRecord();
    const context = kvMaxTokens > 0 ? kvMaxTokens : (active.contextLength || num(uiPref('calcContext', 32768), 32768));
    const reserve = promptTokens === null || promptTokens === undefined
      ? Math.max(0, kvUsedTokens)
      : Math.max(0, num(promptTokens, 0));
    if (output + reserve > context) {
      return `Max tokens ${output} plus prompt reserve ${reserve} exceeds active context ${context}. Lower Max tokens or Conversation context.`;
    }
    return null;
  }

  export async function writeInspector(v, touched = [], force = false, autoReset = false) {
    const autoBefore = new Set(autoSampling);
    if (autoReset) autoSampling = new Set(SAMPLING_KEYS);
    // Partial writes merge with the newest published record. A queued write therefore cannot restore
    // defaults over a sibling edit that arrived while the previous host save was in flight.
    const next = normalizeInspector({ ...runStored, ...obj(v) });
    for (const key of touched) if (SAMPLING_KEYS.includes(key)) autoSampling.delete(key);
    const autoChanged = !sameAutoSampling(autoSampling, autoBefore);
    if (writing) {
      // Publish the newest value synchronously: Send reads runStored, not the host's older answer.
      if (!sameInspector(next, normalizeInspector(runStored)) || autoChanged) {
        runStored = { ...next };
        inspector = normalizeInspector(runStored);
        pendingWrite = next;
      }
      return false;
    }
    if (!force && !autoChanged && sameInspector(next, normalizeInspector(runStored))) return false;
    const before = runStored;
    /* The bypass mode is a run choice the view-prefs door already owns, so only the sampling and stop
       fields travel to the run file. */
    const { bypassMode, ...run } = next;
    // Auto fields are explicit nulls in the host patch: the store removes them instead of turning
    // the painted defaults into permanent per-request overrides on the next load.
    for (const key of SAMPLING_KEYS) if (autoSampling.has(key)) run[key] = null;
    writing = true;
    runStored = { ...next };
    inspector = normalizeInspector(runStored);
    /* The view door is asked only when the figure actually moved: an unchanged bypass never posts
       /api/ui/settings, so a repaint cannot post a choice nobody made. */
    if (readBypassMode() !== bypassMode) void writeUiPref('bypassMode', bypassMode);
    let answer = null;
    try { answer = await api.post('/api/run/settings/save', run); } catch { answer = null; }
    const accepted = !!answer && answer.ok !== false;
    if (!accepted && !pendingWrite) {
      /* With no newer edit waiting, a rejected write rolls back cleanly. If a newer edit is queued,
         keep it published instead of letting the older failure revert that fresh work. */
      runStored = before;
      inspector = normalizeInspector(before);
      autoSampling = autoBefore;
    }
    writing = false;
    if (accepted) document.dispatchEvent(new CustomEvent('unstrata-run', { detail: { source: 'local' } }));
    if (pendingWrite) {
      const queued = pendingWrite;
      pendingWrite = null;
      return writeInspector(queued, [], true);
    }
    return accepted;
  }

  /* The host's answer arrives once per session; plates built before it painted their defaults, so this
     event is the only way the stored choices reach them without a second reader of the door. It is
     raised only when the answer moved a choice: an answer that equals what the plates already paint
     repaints nothing and posts nothing. */
  let runAsked = false;
  export async function loadRunSettings() {
    if (runAsked) return inspector;
    runAsked = true;
    const answer = await api.get('/api/run/settings');
    if (!answer || answer.ok === false) return inspector;
    const previous = normalizeInspector(runStored);
    if (writing || pendingWrite) return inspector;
    runStored = obj(answer.data && answer.data.thinking !== undefined ? answer.data : answer);
    syncAutoSampling(runStored);
    inspector = normalizeInspector(runStored);
    if (!sameInspector(inspector, previous)) document.dispatchEvent(new CustomEvent('unstrata-run', { detail: { source: 'host' } }));
    return inspector;
  }
  export const DEFAULTS = {
    thinking: 'off', system: '', temperature: 0.35, minP: 0.05, topK: 20, output: 65536, bypassMode: 'off',
    topP: 1, repeatPenalty: 1, presencePenalty: 0,
    mode: 'manual', loadProfile: 'max', stop: [],
  };
  /* The two schedules the host can raise the engine under. `max` takes Windows' execution-speed
     throttle off and puts the tree above normal; `background` asks for the throttle and puts the
     tree below normal so the person's own programs stay responsive while weights load. */
  const LOAD_PROFILES = ['max', 'background'];
  export const LEVELS = ['off', 'low', 'medium', 'high', 'max', 'auto'];
  /* The depth the host actually ran the turn at. The reply carries it in `x-unstrata-thinking-level`,
     so an Auto pill can show what happened instead of repeating what was asked for. */
  export let thinkingDepth = '';
  // `off` sends nothing extra. The two bypass modes ask the proxy to prime an open assistant turn
  // and to clamp refusal tokens for the first decode steps only; neither touches the weights.
  export const BYPASS = [
    { mode: 'off', label: 'Direct' },
    { mode: 'stealth_code', label: 'Raw Code' },
    { mode: 'stealth_list', label: 'Strict List' },
  ];
  const readBypassMode = () => {
    const named = String(uiPref('bypassMode', DEFAULTS.bypassMode));
    return BYPASS.some((b) => b.mode === named) ? named : DEFAULTS.bypassMode;
  };
  /* The copy the plates paint: the host's stored choices, or this module's defaults until the door
     answers. It is declared after every name readInspector reads, so a boot never touches one that has
     not been initialized yet. */
  export let inspector = readInspector();


  /* The picture reader has one honest choice. The host validates it again in compat/prefs.rs. */
  const VISION_MODES = ['auto', 'xray', 'mmproj'];
  const readVisionMode = () => {
    const named = String(uiPref('visionFallbackMode', 'auto'));
    return VISION_MODES.some((mode) => mode === named) ? named : 'auto';
  };
  export let visionFallbackMode = readVisionMode();

  export function setVisionFallbackMode(value) {
    const named = String(value || '');
    visionFallbackMode = VISION_MODES.some((mode) => mode === named) ? named : 'auto';
    void writeUiPref('visionFallbackMode', visionFallbackMode);
  }
  export let drawer = null;
  export let drawerOpen = false;

  export let agentTurns = 0;
  export let lastToolSig = '';
  export let toolLoopBlocked = false;

  export let lastChatPayload = null;

  /* ---------- header search: this chat, or the whole catalog ---------- */
  export let searchBox = null;

  export let findBar = null;

  export let headTools = null;
  // Task I.2: the send watchdog lives outside boot() because captureStream() reads it too.
  export let sendWatch = 0;


  export let logsBlock = null;

  /* agentsOpen is shared state in ./src/state.js, written through setAgentsOpen. */
  // Tool requests this layer has in flight right now. The badge reads it between polls, so a running
  // tool lights the door without waiting for the next 2 s poll.
  export let toolCallsInFlight = 0;

  export let soundOn = uiPref('soundOn', true);
  export let soundProfile = uiPref('soundProfile', 'none');
  // Block 3: the composer telemetry strip and its twelve App Settings switches are gone, so the
  // `telemetryShown` leaf and the strip handle are gone with them. The hardware percentages live on
  // the sidebar plate and the generation speeds ride the top bar.

  export let attachStrip = null;

  const ZOOM_MIN = 0.8;
  const ZOOM_MAX = 1.3;

  /* The zoom is a view choice the host stores, so a fresh profile reads the same figure this machine
     last painted. The range is clamped here because the document cannot paint outside it; a stored
     figure outside the range paints at the nearest edge rather than being trusted. */
  const zoomFigure = (raw) => {
    const n = Number(raw);
    return Number.isFinite(n) ? Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, Math.round(n * 100) / 100)) : 1;
  };
  export let uiZoom = zoomFigure(uiPref('uiZoom', 1));

/* The host's answer arrives after this module has been evaluated, so the scalars that were read
   at import time are re-read here once. Without this a stored figure would paint only after the
   next click: the module cannot know the host's choice before the door answers. */
 export function adoptUiPrefs() {
   uiZoom = zoomFigure(uiPref('uiZoom', 1));
   logsFollow = uiPref('logsFollow', true) !== false;
   soundVolume = clampVolume(uiPref('soundVolume', SOUND_VOLUME_DEFAULT));
   soundOn = uiPref('soundOn', true) !== false;
   soundProfile = typeof uiPref('soundProfile', 'none') === 'string' ? uiPref('soundProfile', 'none') : 'none';
  replyLanguage = readReplyLanguage();
  visionFallbackMode = readVisionMode();
  whileWriting = readWhileWriting();
 }

 export function setEnginePanel(value) { enginePanel = value; }
export function setLaunchCfg(value) {
  launchCfg = value;
  const path = str(obj(value).modelPath).trim();
  if (path) {
    const leaf = path.split(/[\\/]/).filter(Boolean).pop() || path;
    setActiveModelSource('selection', { kind: 'local', id: leaf, label: leaf, path, source: 'launch-config' });
  }
  /* UI polish: the selection is a fact every surface reads - the head pill, the context bar, the RUN
     SETTINGS card. One event tells them the config moved instead of each polling the door. */
  try { document.dispatchEvent(new CustomEvent('unstrata-launchcfg')); } catch { /* no document */ }
}
export function setThinkingDepth(value) { thinkingDepth = value; }
export function setDrawer(value) { drawer = value; }
export function setDrawerOpen(value) { drawerOpen = value; }
export function setSearchBox(value) { searchBox = value; }
export function setFindBar(value) { findBar = value; }
export function setHeadTools(value) { headTools = value; }
export function setSendWatch(value) { sendWatch = value; }

/* The stall watch hook. core.js installs the real two-phase machine (./src/stall-watch.js) when a
   Send arms it; the stream readers feed every parsed frame through stallFrame() without importing
   the machine themselves. The hook is nulled when a turn ends, so a late frame can never re-arm a
   watch that no longer guards anything. */
let stallWatchApi = null;
export function setStallWatchApi(api) { stallWatchApi = api || null; }
export function stallFrame(content) { if (stallWatchApi) stallWatchApi.frame(content === true); }
export function stallDisarm() { if (stallWatchApi) stallWatchApi.clear(); }
export function setLogsBlock(value) { logsBlock = value; }
export function setToolCallsInFlight(value) { toolCallsInFlight = value; }
export function setSoundOn(value) {
  soundOn = value !== false;
  void writeUiPref('soundOn', soundOn);
}
export function setSoundProfile(value) {
  soundProfile = typeof value === 'string' && value ? value : 'none';
  void writeUiPref('soundProfile', soundProfile);
}
export function setAttachStrip(value) { attachStrip = value; }

/* One envelope for every chat request. The settings block was written three times - in the fetch
   wrapper and twice in ./chat-render.js - and three copies of one rule can drift apart. Content
   safety is the master: Yes keeps the plain route, No forces the technical mode. stealth_override
   is the boolean spelling of the same fact, kept for a proxy that reads the boolean instead of the
   mode. */
export function chatSettingsEnvelope(settings) {
    const cfg = settings || readInspector();
    const canonical = normalizedObjects.has(cfg);
    const bypassMode = contentSafetyOn() ? cfg.bypassMode : 'stealth_code';
    const envelope = {
      thinking: cfg.thinking,
      temperature: cfg.temperature,
      minP: cfg.minP,
      topK: cfg.topK,
      topP: cfg.topP,
      repeatPenalty: cfg.repeatPenalty,
      presencePenalty: cfg.presencePenalty,
      maxTokens: cfg.output,
      bypass_mode: bypassMode,
      stealth_override: bypassMode !== 'off',
      // Step 7A: the Reply Language word is the explicit ask engine/vocab_mask.rs parses; the legacy
      // boolean now carries only the ASCII ceiling half, so the frame-0 override sentence and the mask
      // agree, and `block_cjk` masks CJK without promising more than it enforces.
      reply_language: replyLanguage,
      strict_english: replyLanguage === 'strict_english',
      // Phase 3.5: structured outputs. The switch and the named schema ride every chat payload so the
      // host can attach the response format and pause the tool grammar while the schema is active.
      structuredOutputs: uiPref('structuredOutputs', false) === true,
      activeSchemaId: uiPref('activeSchemaId', '') || '',
    };
    const envelopeKeys = {
      temperature: 'temperature', minP: 'min_p', topK: 'top_k', topP: 'top_p',
      repeatPenalty: 'repeat_penalty', presencePenalty: 'presence_penalty', output: 'maxTokens',
    };
    for (const key of SAMPLING_KEYS) {
      const explicit = !canonical && Object.hasOwn(cfg, key) && cfg[key] !== undefined && cfg[key] !== null;
      if (autoSampling.has(key) && !explicit) delete envelope[envelopeKeys[key]];
    }
    if (Array.isArray(cfg.stop) && cfg.stop.length) envelope.stop = cfg.stop.slice();
    return envelope;
  }

export { ZOOM_MAX, ZOOM_MIN, setLastChatPayload, setUiZoom };