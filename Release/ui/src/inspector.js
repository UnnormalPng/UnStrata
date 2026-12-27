import { api, watchTransport, toolPermissionOn } from './api-client.js';
import { enableSend, playCue, writeVolume } from './composer.js';
import { currentSessionId } from './chat-store.js';
import { applyDrawerWidth, cueComplete, closeEveryDrawer, openSoundsFolder, paintDrawerFlag, referenceDrawerWidth, SOUND_PROFILES } from './monitor.js';
import { enginePanel, inspector, launchCfg, DEFAULTS, LEVELS, writeInspector, maxTokensContextIssue, drawer, drawerOpen, soundOn, soundProfile, logsBlock, raiseReady } from './state.js';
import { arr, clampVolume, contentSafetyOn, engineLive, enginePhase, engineProviderOnly, num, obj, str, framesSeen, monitorState, pendingRefusal, queueDepth, streamLive, setContentSafety, setAutoStart, setDrawer, setDrawerOpen, setEngineBackend, setEngineEndpoint, setEnginePort, setEngineProviderOnly, setEngineVision, setEngineVisionFile, setEngineModel, setEngineNote, setEnginePanel, setEnginePhase, setEngineRunning, setLaunchCfg, setLoadingPercent, setLifecycleState, setLogsOpen, setMonitorState, setQueueDepth, setRaiseReady, setSoundOn, setSoundProfile, setWeightsLoaded, setWeightsMode } from './state.js';
import { engineEndpointDefault, enginePort, replyLanguage, REPLY_LANGUAGES, setReplyLanguage } from './state.js';
import { engineModel, engineNote, logsOpen, soundVolume, weightsLoaded, weightsMode, loadingPercent, weightsBusy, engineBackend, engineEndpoint, engineVision, engineVisionFile, autoStart, selectedModelName, kvUsedTokens, kvMaxTokens, kvMeasured } from './state.js';
import { uiPref, writeUiPref } from './prefs.js';
import { claimChord, insideComposer } from './shortcuts.js';
import { mount, refreshAnchors, spriteIcon, readoutText, flashComposerNote, SPRITE, caption, anchor, hideIsland, placeEngine, phaseName } from './dom.js';
import { openStructuredModal } from './structured-modal.js';
import { createSliderField } from './primitives.js';
import { foldId, makeFold } from './folds.js';
import { mountEnginePackControls, mountModelProfileControls } from './engine-packs.js';
import { getActiveModelOfRecord, setActiveModelSource } from './state.js';
import { requestChatModelSwitch } from './model-switch.js';


/* ---- Stage 9.7c-C4: the run plate's primitive-field plumbing ----
   One AbortController owns every listener the drawer's primitive fields attach, so a rebuild from
   the host's run answer drops the old plate's listeners in one abort instead of leaving them on
   detached nodes. The model profile (the reasoning ladder and the AUTO sampling figures) is one
   read per build, kept at module level so the repaint hooks and the field map survive between the
   build that asked and the answer that lands. */
let runFieldAbort = null;
let runModelProfile = null;
let reasoningPillsRepaint = null;
let runSamplingFields = null;
let runTruthRepaint = null;
let profileGeneration = 0;
let autoReasonedModel = '';

/* The model's own profile, read from the host: the reasoning ladder the template names and the
   sampling defaults the AUTO badges diff against. A stopped engine, a dead host or a model the
   disk cannot profile all answer quietly - the plate keeps its generic set and its hidden badges.
   The generation counter drops an answer that a newer ask has superseded. */
async function refreshRunSamplingProfile() {
  const generation = ++profileGeneration;
  try {
    const answer = obj(await api.post('/api/engine/model-profile', { model: engineLive() ? (engineModel || '') : '' }));
    if (generation !== profileGeneration) return;
    if (obj(answer).ok !== true) return;
    runModelProfile = answer;
    /* Auto-reasoning: a level-ladder model opens on Auto, not Off, so the reasoning channel is on by
       default without manual setup. It applies once per model and never overrides a level the person
       has since chosen. A `toggle` template (enable_thinking) stays out on purpose: this release's wire
       carries `reasoning_effort`, and a toggle template reads the boolean kwarg instead - an Auto on
       such a model would be a promise the wire cannot keep, so it keeps its plain Off. A non-thinking
       model keeps its plain Off too. */
    const kind = str(obj(answer).thinkingKind);
    const capable = kind && kind !== 'none' && kind !== 'toggle';
    const model = str(engineModel || '');
    if (capable && model && autoReasonedModel !== model && str(inspector.thinking) === 'off') {
      autoReasonedModel = model;
      inspector.thinking = 'auto';
      void writeInspector(inspector);
    }
    if (drawer && reasoningPillsRepaint) reasoningPillsRepaint();
    const fields = runSamplingFields;
    if (fields) {
      const own = obj(answer.profileSampling);
      const auto = obj(answer.autoSampling);
      for (const { spec, field } of fields.values()) {
        if (!spec.wire) continue;
        const figure = own[spec.wire] !== undefined ? own[spec.wire] : auto[spec.wire];
        if (typeof figure === 'number' && Number.isFinite(figure)) field.update({ autoValue: figure });
      }
    }
    syncRangeTracks();
  } catch { /* the generic set stands */ }
}

/* ---------- Wave 9: per-model parameter presets ----------
   The drawer's own controls are the preset's shape one-to-one: the sampling asks, the output
   ceiling and the reasoning level, each under the wire name the host carries. A preset is saved
   only on an explicit user change, and restored silently on a model switch: the controls move,
   the run record follows, the preset file is never rewritten by the restoration itself, and a
   running engine is neither killed nor restarted for it. */
const PRESET_TO_INSPECTOR = {
  temperature: 'temperature',
  min_p: 'minP',
  top_k: 'topK',
  top_p: 'topP',
  repetition_penalty: 'repeatPenalty',
  presence_penalty: 'presencePenalty',
  max_tokens: 'output',
  thinking: 'thinking',
};
let suppressPresetSave = false;
let presetModelId = '';
/* The chain of in-flight preset saves. The shelf is a read-modify-write store on the host, and
   two saves sent together can be processed in any order - the last write could then be the OLDER
   set (the live sprint caught exactly this when two drawer controls moved within a millisecond:
   the temperature save landed over the max-tokens one). Chaining each save onto the previous one
   keeps exactly one save in flight at a time, in call order, so the newest control state is the
   last write. The set is snapshotted at call time, so every queued save carries the values the
   controls held at the moment it moved. */
let presetSaveChain = Promise.resolve();

function currentPresetSet() {
  return {
    temperature: inspector.temperature,
    min_p: inspector.minP,
    top_k: inspector.topK,
    top_p: inspector.topP,
    repetition_penalty: inspector.repeatPenalty,
    presence_penalty: inspector.presencePenalty,
    max_tokens: inspector.output,
    thinking: inspector.thinking,
  };
}

function savePresetForModel() {
  if (suppressPresetSave) return;
  const model = str(presetModelId) || str(engineModel);
  if (!model) return;
  const payload = { model, set: currentPresetSet() };
  presetSaveChain = presetSaveChain
    .then(() => api.post('/api/models/preset/save', payload))
    .catch(() => { /* a dead wire drops this save; the chain carries on with the next one */ });
}

/* Restore one model's preset onto the controls and the run record. Exported because the Models
   screen and the head's selector switch models too, and every switch hydrates the same way. */
export async function hydrateModelPreset(modelId) {
  const id = str(modelId);
  if (!id) return;
  presetModelId = id;
  suppressPresetSave = true;
  try {
    const answer = obj(await api.get(`/api/models/preset/${encodeURIComponent(id)}`));
    const set = answer.set;
    if (set && typeof set === 'object' && !Array.isArray(set)) {
      const touched = [];
      for (const [wire, value] of Object.entries(set)) {
        const key = PRESET_TO_INSPECTOR[wire];
        if (!key) continue;
        touched.push(key);
        if (key === 'thinking') inspector.thinking = str(value);
        else {
          inspector[key] = value;
          const entry = runSamplingFields ? runSamplingFields.get(key) : null;
          if (entry) entry.field.setValue(value);
        }
      }
      /* A saved preset outranks the auto-reasoning default: the model opens on the values the
         person saved for it, not on the ladder's Auto. */
      autoReasonedModel = id;
      void writeInspector(inspector, touched);
      syncRangeTracks();
      if (drawer && reasoningPillsRepaint) reasoningPillsRepaint();
    }
  } catch { /* no preset: the window keeps the values it already holds */ }
  suppressPresetSave = false;
  /* The reasoning verdict repaints from the model's own template, preset or not. */
  void refreshRunSamplingProfile();
}

// The Run shutter's tier note repaints when the host's launch view arrives; buildInspector owns it.
// Step 7A moved the tier itself onto the Models engine card; this repaint handle belongs to the card.
let tierRepaint = null;

// The Reply Language pills repaint when the host's preference answer arrives after the plate was built.
let langRepaint = null;
document.addEventListener('unstrata-prefs', () => {
  if (langRepaint) langRepaint();
});

  /* Every phase is named as itself. Merging Starting / Loading / Unloading into "Running" is what
     made a half-loaded engine look finished: the weights were still being read and the card already
     said Running. A dead engine stays named as a failure for the same reason. */
  const PHASE_WORD = {
    Stopped: 'Ready',
    Starting: 'Starting',
    Loading: 'Loading...',
    Unloading: 'Unloading...',
    Running: 'Running',
    // A dead engine is named as a failure. Rendering `Failed` as `Stopped` is how a crash read as a
    // quiet stop, and the reason then never reached the screen.
    Failed: 'Failed',
  };

  function badgeWord() {
    if (enginePhase === 'Running') return 'Running';
    if (enginePhase === 'Starting') return 'Starting';
    if (enginePhase === 'Loading') return 'Loading...';
    if (enginePhase === 'Unloading') return 'Unloading...';
    if (enginePhase === 'Failed') return 'Failed';
    return raiseReady ? 'Ready' : 'Stopped';
  }

  let runModelTag = null;
  let runModelChip = null;
  /* UI polish: the drawer's model card tells the same story as the head pill - the engine's live
     name when it is serving, the selected model's name when it is only chosen, and the real
     context figures beside it. The old "Model name not reported / NONE" pair is retired. */
  const engineModelName = () => {
    const active = getActiveModelOfRecord();
    return active.label || active.id || 'No model selected';
  };
  const fmtTokens = (n) => {
    const v = Number(n);
    if (!Number.isFinite(v) || v <= 0) return '0';
    if (v >= 1000000) {
      const m = v / 1000000;
      return `${m >= 10 ? Math.round(m) : Math.round(m * 10) / 10}M`;
    }
    if (v >= 1000) return `${Math.round(v / 1000)}K`;
    return String(Math.round(v));
  };
  /* Wave 4: the live KV hit telemetry. The share of the prompt this window's turns did not
     prefill, read from the usage ledger when the drawer opens; the chip appends it beside the
     context figures, and a ledger with no prompt at all stays silent rather than printing a lie. */
  let kvHitPct = null;
  function refreshKvHit() {
    api.get('/api/usage?period=day').then((answer) => {
      const pct = obj(obj(answer).totals).kvHitPercent;
      kvHitPct = typeof pct === 'number' ? pct : null;
    }).catch(() => {});
  }

  const engineArchChip = () => {
    if (kvMeasured && kvMaxTokens > 0) return `${fmtTokens(kvUsedTokens)} / ${fmtTokens(kvMaxTokens)}${kvSuffix}`;
    const kvSuffix = kvHitPct === null ? '' : ` - KV ${Math.round(kvHitPct)}%`;
    const active = getActiveModelOfRecord();
    return `0 / ${fmtTokens(active.contextLength || num(uiPref('calcContext', 32768), 32768))}${kvSuffix}`;
  };

/* The glass track of a slider is painted from `--pct`, which ./theme.js sets from the value. A value
   written by code - a sheet being built, a reset pressed - never fires an `input` event, so the fill
   would stay where the last pointer left it. The theme layer exports one call; it is asked after every
   build and after every programmatic write, never inside a drag. */
function syncRangeTracks() {
  if (typeof window.unstrataThemeSyncRanges === 'function') window.unstrataThemeSyncRanges();
}

function paintRunModel() {
    /* Both tags are written only when their text moves: the engine poll runs on every screen, and a
       same-value textContent write still replaces the text node underneath it. */
    const nextName = engineModelName();
    if (runModelTag && runModelTag.textContent !== nextName) runModelTag.textContent = nextName;
    const nextArch = engineArchChip();
    if (runModelChip && runModelChip.textContent !== nextArch) runModelChip.textContent = nextArch;
    if (runModelTag) runModelTag.dataset.live = (engineLive() || getActiveModelOfRecord().kind === 'external') ? 'true' : 'false';
    /* Stage 4A: the drawer's model selector rides the same repaint, so the option list and the
       chosen row follow the engine's live state - the loaded model is selected when the engine
       raises it, and the neutral "No model loaded" sentence stands when nothing is loaded. */
    if (modelSelectRepaint) modelSelectRepaint();
  }
  /* The drawer's model-select repaint hook. One owner: the drawer build assigns it when the select
     is built; `paintRunModel` above calls it on every engine-state repaint. */
  let modelSelectRepaint = null;
  // Task 5.1: the pack catalog, the preset wall and the download row are gone with the bottom dock -
  // the weights are already on NVMe, so the card carries the engine's own state and nothing else.
  // The auto-start switch is the only saved engine fact this layer reads; it lives in Release\data\,
  // and the binding itself is shared state in ./src/state.js.

  const engineActive = () => /^#\/models/i.test(window.location.hash || '');

  function modelCard() {
    return document.querySelector('.native-choice') || document.querySelector('.native-model-layout');
  }

  function buildEngine() {
    if (enginePanel) return enginePanel;
    const box = document.createElement('section');
    box.className = 'unstrata-modelcard';
    box.dataset.phase = enginePhase;
    box.setAttribute('aria-label', 'Engine controls');
    // One dot and one word: Ready / Running / Stopped. No plate, no ring around the dot.
    const badge = document.createElement('div');
    badge.className = 'unstrata-modelcard__badge';
    badge.dataset.phase = badgeWord();
    badge.setAttribute('role', 'status');
    badge.setAttribute('aria-live', 'polite');
    const dot = document.createElement('span');
    dot.className = 'unstrata-modelcard__dot';
    const word = document.createElement('span');
    word.className = 'unstrata-modelcard__word';
    word.textContent = badgeWord();
    badge.append(dot, word);
    const note = document.createElement('span');
    note.className = 'unstrata-modelcard__note';
    note.textContent = engineNote;
    const row = document.createElement('div');
    row.className = 'unstrata-modelcard__row';
    /* One control for the service process: it raises the engine tree or stops it. The quiet state word
       beside the label names what the process is doing right now, so a single tile replaces the old
       Start/Stop pair without hiding the phase. */
    const start = document.createElement('button');
    // The frame's own button classes plus this app's id, so the raise control is a real button
    // with visible text. There is no Download & load control here: the weights are already on NVMe.
    start.className = 'st-btn unstrata-modelcard__engine';
    start.id = 'btn-engine-toggle';
    start.type = 'button';
    const startGlyph = spriteIcon('i-engine', 14);
    const startWord = document.createElement('span');
    startWord.className = 'unstrata-modelcard__engine__word';
    startWord.textContent = 'Engine';
    const startState = document.createElement('span');
    startState.className = 'unstrata-modelcard__engine__state';
    startState.textContent = 'Start';
    start.append(startGlyph, startWord, startState);
    start.addEventListener('click', () => raiseEngine(null));
    /* Stage 9.10: the weights door lives in exactly ONE place - the setup card's primary button -
       and this card no longer carries a second one. The two doors used to disagree about which
       weights they loaded (this one read the host's config, the setup one read the catalog pick),
       so the same press could mean two different things. `loadWeights` and `unloadWeights` stay
       exported so the single door can drive them: one press raises the service when nothing
       answers, moves the weights in, and moves them out again when they are resident. */
    // Reset is a separate route from Stop: Stop releases the weights, Reset clears the engine's
    // own state through POST /api/engine/reset. One quiet word, no plate.
    const reset = document.createElement('button');
    reset.className = 'unstrata-modelcard__reset';
    reset.type = 'button';
    reset.textContent = 'Reset Engine';
    reset.title = 'Reset the engine state on the host';
    reset.addEventListener('click', () => {
      reset.disabled = true;
      api.post('/api/engine/reset', {}).then((data) => {
        reset.disabled = false;
        setEnginePhase(str(obj(data).status) || 'Stopped');
        setEngineNote(str(obj(data).note) || 'Engine state reset.');
        paintEngine();
      });
    });
    /* Restart is the third door of the engine process (Step 7A moved the trio here from App Settings):
       it releases the tree and raises it again on the saved launch arguments, which is how a tier, a
       load mode, a speculation mode or a port written a moment ago is carried. */
    const restart = document.createElement('button');
    restart.className = 'unstrata-modelcard__reset';
    restart.type = 'button';
    restart.textContent = 'Restart';
    restart.title = 'Release the engine tree and raise it again on the saved launch arguments';
    restart.addEventListener('click', () => {
      restart.disabled = true;
      api.post('/api/engine/restart', {}).then((data) => {
        restart.disabled = false;
        setEnginePhase(str(obj(data).status) || 'Stopped');
        setEngineNote(str(obj(data).note) || 'The host did not report the restart.');
        paintEngine();
      }).catch(() => { restart.disabled = false; });
    });
    row.append(start, reset, restart);
    box.append(badge, note, row);
    /* Stage 5C: the Auto-start switch is gone from this card - dead Legacy-era clutter. The engine
       service's auto-start stays the host's decision in `data\app_settings.json`; this card now
       carries only the real llama-server controls: the service doors above, the channel row, the
       port, and the Restart / Reset actions. */
    /* Engine backend, Stage 4A: the "Engine Backend" radio row (Embedded Core / External Provider)
       is gone from the engine card - it duplicated the External profile card below it, which is the
       one place an external OpenAI-compatible server is configured now. The toggle moved INTO that
       card (the "Use external provider" switch), and the endpoint field and Apply ride with it, so
       every part of the old row survives as one coherent card. `data\engine_backend.json` remains
       the only copy of the decision - the host reads it at cold start, answers it on /api/engine and
       writes it on POST /api/engine/backend - so this card paints the host's answer and never keeps
       a browser-side duplicate that could disagree with it. */
    const endpointInput = document.createElement('input');
    endpointInput.className = 'unstrata-modelcard__backend-url';
    endpointInput.type = 'url';
    endpointInput.spellCheck = false;
    endpointInput.placeholder = engineEndpointDefault();
    endpointInput.setAttribute('aria-label', 'Endpoint URL');
    const backendApply = document.createElement('button');
    backendApply.className = 'unstrata-modelcard__backend-apply';
    backendApply.type = 'button';
    backendApply.textContent = 'Apply';
    /* The switch that replaces the radio row: one button, the card's own state. */
    const externalSwitch = document.createElement('button');
    externalSwitch.className = 'unstrata-modelcard__backend-choice unstrata-modelcard__external-switch';
    externalSwitch.type = 'button';
    externalSwitch.textContent = 'Use external provider';
    externalSwitch.title = 'Answer chat from an external OpenAI-compatible server instead of the embedded core';
    /* One hairline line under the card: whether pictures can be taken, in the host's own words.
       It is a fact about the disk, so it moves when the operator places an mmproj beside the weights -
       no reload, no browser-side copy of the answer. */
    const visionLine = document.createElement('div');
    visionLine.className = 'unstrata-modelcard__vision';
    visionLine.setAttribute('aria-label', 'Image capability');
    /* The endpoint this card offers when the person has typed nothing is the engine port the HOST
       claimed at launch, never a number written into the interface: the service is raised out of a band
       that starts at 8080, so a fixed 8080 here would aim an external provider at a port this release
       may not be holding at all. */
    const defaultEndpoint = () => engineEndpointDefault();
    const paintBackend = () => {
      const mode = engineBackend === 'external' ? 'external' : 'embedded';
      externalSwitch.dataset.on = mode === 'external' ? 'true' : 'false';
      externalSwitch.setAttribute('aria-pressed', mode === 'external' ? 'true' : 'false');
      endpointInput.disabled = mode !== 'external';
      // The placeholder follows the host's claim, so the hint on an empty field names the port this
      // machine actually answers on.
      endpointInput.placeholder = defaultEndpoint();
      if (document.activeElement !== endpointInput) endpointInput.value = engineEndpoint || defaultEndpoint();
    };
    const pushBackend = async (mode, strictOverride = profileState.strictOpenAi) => {
      const endpoint = endpointInput.value.trim() || defaultEndpoint();
      const payload = { backend: mode, externalEndpoint: endpoint, modelId: modelInput.value.trim(), strictOpenAi: strictOverride };
      if (keyInput.value.trim()) payload.apiKey = keyInput.value.trim();
      const previousStrict = profileState.strictOpenAi;
      const previous = getActiveModelOfRecord();
      const target = mode === 'external'
        ? {
            kind: 'external', id: modelInput.value.trim() || profileState.modelId || '',
            label: modelInput.value.trim() || profileState.modelId || 'External provider', path: '',
            provider: endpoint, contextLength: num(uiPref('calcContext', 32768), 32768), source: 'switch',
          }
        : {
            kind: 'local', id: previous.path || previous.id || '', label: previous.label || previous.id || 'Local engine',
            path: previous.path || '', provider: '', contextLength: previous.contextLength || num(uiPref('calcContext', 32768), 32768), source: 'switch',
          };
      const result = await requestChatModelSwitch({
        target,
        previous,
        commit: async () => {
          const answered = obj(await api.post('/api/engine/backend', payload));
          if (!answered || answered.ok === false) throw new Error(str(answered.error || answered.note) || 'the provider profile could not be saved');
          return answered;
        },
        onCommitted: async (record, { committed }) => {
          const answered = obj(committed);
          setEnginePhase(str(answered.status) || (mode === 'external' ? 'Running' : 'Stopped'));
          setEngineNote(str(answered.note) || (mode === 'external' ? 'External provider in use.' : 'Embedded core in use.'));
          setEngineBackend(str(answered.engineBackend) || mode);
          setEngineEndpoint(str(answered.externalEndpoint) || endpoint);
          profileState = {
            apiKeySet: answered.apiKeySet === true,
            apiKeySource: str(answered.apiKeySource) || 'none',
            modelId: str(answered.modelId),
            strictOpenAi: answered.strictOpenAi !== false,
          };
          if (record.kind === 'external') setActiveModelSource('external', record);
          setActiveModelSource('switch', record);
          paintBackend();
          paintProfile();
          paintEngine();
          refreshAnchors();
        },
        rollback: async (previousRecord) => {
          const restore = previousRecord.kind === 'external'
            ? { backend: 'external', externalEndpoint: previousRecord.provider, modelId: previousRecord.id, strictOpenAi: previousStrict }
            : { backend: 'embedded' };
          const restored = obj(await api.post('/api/engine/backend', restore));
          if (!restored || restored.ok === false) throw new Error(str(restored.error || restored.note) || 'the previous provider could not be restored');
          setEngineBackend(str(restored.engineBackend) || (previousRecord.kind === 'external' ? 'external' : 'embedded'));
          setEngineEndpoint(str(restored.externalEndpoint) || previousRecord.provider || '');
          setEngineModel(previousRecord.id || '');
          setActiveModelSource('switch', previousRecord);
          paintBackend();
          paintProfile();
          paintEngine();
          refreshAnchors();
        },
        restoreUI: () => { paintBackend(); paintProfile(); paintEngine(); refreshAnchors(); },
      });
      if (!result.ok && result.reason === 'error') setEngineNote(result.error || 'The provider profile could not be saved.');
      return result;
    };
    externalSwitch.addEventListener('click', () => {
      pushBackend(engineBackend === 'external' ? 'embedded' : 'external');
    });
    backendApply.addEventListener('click', () => pushBackend(engineBackend === 'external' ? 'external' : 'embedded'));
    endpointInput.addEventListener('change', () => {
      /* A typed endpoint is a draft until Apply is pressed; the host's file is the only place a decision
         is stored, so the draft lives in this card's state and nowhere else. */
      /* The endpoint remains a draft until Apply; the saved engineEndpoint is not mutated here. */
      paintBackend();
    });
    paintBackend();
    /* Stage 3B: the external OpenAI-compatible profile card. The base URL is the row above; these
       three fields live in the same file and ride the same Apply. A field left untouched keeps the
       host's stored answer, and the key is never echoed back: the input starts empty and the host
       only says whether a key is set and where it came from (the stored field or the
       UNSTRATA_EXTERNAL_API_KEY environment). The StrictOpenAi switch governs the allow-list
       sanitization pass over bodies sent to the provider - it never touches the local engine,
       which keeps the full llama.cpp surface either way. Everything here is set through
       textContent and input values only; a key or a model id from the wire never becomes markup. */
    const profileRow = document.createElement('div');
    profileRow.className = 'unstrata-modelcard__external';
    profileRow.setAttribute('aria-label', 'External endpoint profile');
    const profileTitle = document.createElement('span');
    profileTitle.className = 'unstrata-modelcard__backend-label';
    profileTitle.textContent = 'External profile';
    const keyInput = document.createElement('input');
    keyInput.className = 'unstrata-modelcard__backend-url unstrata-modelcard__external-key';
    keyInput.type = 'password';
    keyInput.spellCheck = false;
    keyInput.autocomplete = 'off';
    keyInput.setAttribute('aria-label', 'External API key');
    const modelInput = document.createElement('input');
    modelInput.className = 'unstrata-modelcard__backend-url unstrata-modelcard__external-model';
    modelInput.type = 'text';
    modelInput.spellCheck = false;
    modelInput.autocomplete = 'off';
    modelInput.placeholder = 'provider default';
    modelInput.setAttribute('aria-label', 'External model id');
    const strictBtn = document.createElement('button');
    strictBtn.className = 'unstrata-modelcard__backend-choice unstrata-modelcard__external-strict';
    strictBtn.type = 'button';
    strictBtn.textContent = 'StrictOpenAi';
    strictBtn.title = 'Strip every non-OpenAI key from bodies sent to the provider (the local engine is never touched)';
    /* Stage 4A: the profile card is the one place the backend decision lives now. The switch flips
       between the embedded core and this provider; the endpoint field and Apply ride here from the
       retired radio row above, so nothing that used to work is lost. */
    profileRow.append(profileTitle, externalSwitch, endpointInput, keyInput, modelInput, strictBtn);
    let profileState = { apiKeySet: false, apiKeySource: 'none', modelId: '', strictOpenAi: true };
    const paintProfile = () => {
      keyInput.value = '';
      const localEndpoint = /^(https?:\/\/)(127\.0\.0\.1|localhost|\[?::1\]?)(:|\/|$)/i.test(engineEndpoint || '');
      keyInput.placeholder = profileState.apiKeySet
        ? (profileState.apiKeySource === 'env' ? 'key held by UNSTRATA_EXTERNAL_API_KEY' : 'key stored - type to replace')
        : (localEndpoint ? 'optional for a local provider' : 'no key set');
      modelInput.value = profileState.modelId || '';
      strictBtn.dataset.on = profileState.strictOpenAi ? 'true' : 'false';
      strictBtn.setAttribute('aria-pressed', profileState.strictOpenAi ? 'true' : 'false');
      const active = engineBackend === 'external';
      for (const field of [keyInput, modelInput, strictBtn]) field.disabled = !active;
      profileRow.dataset.active = active ? 'true' : 'false';
    };
    const refreshProfile = () => {
      api.get('/api/engine/backend').then((data) => {
        const answered = obj(data);
        profileState = {
          apiKeySet: answered.apiKeySet === true,
          apiKeySource: str(answered.apiKeySource) || 'none',
          modelId: str(answered.modelId),
          strictOpenAi: answered.strictOpenAi !== false,
        };
        setActiveModelSource('external', {
          kind: 'external', id: profileState.modelId, label: profileState.modelId || 'External provider',
          provider: str(answered.externalEndpoint) || engineEndpoint,
          contextLength: num(uiPref('calcContext', 32768), 32768), source: 'external-profile',
        });
        paintProfile();
      }).catch(() => {});
    };
    strictBtn.addEventListener('click', () => {
      void pushBackend('external', !profileState.strictOpenAi);
    });
    /* UI Overhaul 2: the provider presets. One press aims the endpoint at the provider's own
       OpenAI-compatible door with every trailing slash stripped, so /chat/completions can never
       double-slash; the manual model id field stays editable by hand for providers whose compat
       layer never answers /v1/models (Anthropic among them). */
    const PROVIDER_PRESETS = [
      ['OpenAI', 'https://api.openai.com/v1'],
      ['Google Gemini', 'https://generativelanguage.googleapis.com/v1beta/openai'],
      ['OpenRouter', 'https://openrouter.ai/api/v1'],
      ['Anthropic', 'https://api.anthropic.com/v1'],
      ['DeepSeek', 'https://api.deepseek.com/v1'],
      ['Groq', 'https://api.groq.com/openai/v1'],
      ['Ollama', 'http://127.0.0.1:11434/v1'],
      ['vLLM', 'http://127.0.0.1:8000/v1'],
      ['LM Studio', 'http://127.0.0.1:1234/v1'],
      ['Custom OpenAI', ''],
    ];
    const normalizeBase = (value) => String(value || '').trim().replace(/\/+$/, '');
    const presetRow = document.createElement('div');
    presetRow.className = 'unstrata-modelcard__presets';
    for (const [label, url] of PROVIDER_PRESETS) {
      const chip = document.createElement('button');
      chip.type = 'button';
      chip.className = 'st-btn unstrata-modelcard__preset';
      chip.textContent = label;
      chip.title = url || 'Type your own OpenAI-compatible base URL';
      chip.addEventListener('click', () => {
        endpointInput.value = normalizeBase(url);
        setEngineEndpoint(endpointInput.value.trim());
        paintBackend();
      });
      presetRow.appendChild(chip);
    }
    /* The Fetch models door rides the host (/api/engine/fetch_models): the wire fence keeps this
       page on its own ports, so the host walks GET /v1/models with the stored key and fails fast
       locally when the endpoint or the key is missing - a press with nothing configured answers a
       sentence instead of hanging. The ids it lands are chips that fill the manual field. */
    const fetchBtn = document.createElement('button');
    fetchBtn.type = 'button';
    fetchBtn.className = 'st-btn unstrata-modelcard__fetch';
    fetchBtn.textContent = 'Fetch models';
    const fetchNote = document.createElement('div');
    fetchNote.className = 'unstrata-modelcard__fetch-note xs muted';
    fetchNote.setAttribute('role', 'status');
    fetchBtn.addEventListener('click', async () => {
      fetchBtn.disabled = true;
      fetchNote.textContent = 'Reading /v1/models...';
      profileRow.dataset.connected = 'checking';
      let answer = null;
      try {
        answer = obj(await api.post('/api/engine/fetch_models', {
          endpoint: endpointInput.value.trim(),
          apiKey: keyInput.value.trim(),
        }));
      } catch { answer = null; }
      fetchBtn.disabled = false;
      profileRow.dataset.connected = answer && answer.ok === true ? 'true' : 'false';
      const old = profileRow.querySelector('.unstrata-modelcard__fetched');
      if (old) old.remove();
      if (!answer || answer.ok !== true) {
        fetchNote.textContent = str(answer && answer.reason) || 'The provider could not be reached. Check the endpoint and try again.';
        return;
      }
      fetchNote.textContent = `Connected: ${arr(answer.ids).length} model${arr(answer.ids).length === 1 ? '' : 's'} found.`;
      const list = document.createElement('div');
      list.className = 'unstrata-modelcard__fetched';
      for (const id of arr(answer.ids)) {
        const item = document.createElement('button');
        item.type = 'button';
        item.className = 'unstrata-modelcard__fetched-id xs';
        item.textContent = str(id);
        item.title = `Use ${str(id)} as the model id`;
        item.addEventListener('click', () => { modelInput.value = str(id); });
        list.appendChild(item);
      }
      profileRow.appendChild(list);
    });
    /* The presets and the Fetch door join the profile row here - after their declarations, so the
       row reads as one card: fields, presets, the fetch door and its status line, then Apply. */
    profileRow.append(presetRow, fetchBtn, fetchNote, backendApply);
    box.append(profileRow);
    paintProfile();
    refreshProfile();
    /* Stage 2C-3: the engine choice - the upstream llama-server raised directly on a selected .gguf is
       the only engine this release drives now; the retired stack is gone. `data\engine_kind.json` is
       the only copy of this decision: the host answers it on GET /api/engine/kind and writes it on
       POST /api/engine/kind, so this row paints the host's answer and never keeps a browser-side
       duplicate that could disagree with it. The buttons are built from the host's options, not from
       a hard-coded list, so the retired `legacy` button can never come back: a binary that is not on
       this disk is shown disabled with the path it looked for, because the host refuses to store a
       choice it cannot raise. */
    const kindRow = document.createElement('div');
    kindRow.className = 'unstrata-modelcard__backend';
    kindRow.setAttribute('aria-label', 'Engine');
    const kindLabel = document.createElement('span');
    kindLabel.className = 'unstrata-modelcard__backend-label';
    kindLabel.textContent = 'Engine';
    kindRow.append(kindLabel);
    const kindButtons = new Map();
    let kindState = { engine: 'llama-server', chosen: '', options: [] };
    const paintKind = () => {
      for (const [label, btn] of kindButtons) {
        const option = kindState.options.find((row) => row && row.label === label) || { present: false };
        btn.dataset.on = kindState.engine === label ? 'true' : 'false';
        btn.setAttribute('aria-pressed', kindState.engine === label ? 'true' : 'false');
        btn.disabled = option.present !== true;
        btn.title = option.present === true
          ? String(option.path || '')
          : `not on this disk: ${String(option.path || '')}`;
      }
    };
    const buildKindButtons = () => {
      kindButtons.clear();
      for (const stale of kindRow.querySelectorAll('.unstrata-modelcard__backend-choice')) stale.remove();
      for (const option of kindState.options) {
        if (!option || typeof option.label !== 'string') continue;
        const label = option.label;
        const btn = document.createElement('button');
        btn.className = 'unstrata-modelcard__backend-choice';
        btn.type = 'button';
        btn.textContent = label === 'llama-server' ? 'Llama Server' : label;
        btn.addEventListener('click', () => {
          api.post('/api/engine/kind', { engine: label }).then((data) => {
            /* The host answers with the stored state - the same body as the GET - and that answer is
               the truth of this row, not what the click asked for. A refusal (a binary off the disk)
               leaves the row painted as it was. */
            if (data && Array.isArray(data.options)) {
              kindState = data;
              buildKindButtons();
              paintKind();
              refreshAnchors();
            }
          });
        });
        kindButtons.set(label, btn);
        kindRow.append(btn);
      }
    };
    buildKindButtons();
    box.append(kindRow);
    api.get('/api/engine/kind').then((data) => {
      if (data && Array.isArray(data.options)) {
        kindState = data;
        buildKindButtons();
        paintKind();
        refreshAnchors();
      }
    });
    /* Package 4, Stage 5C: the engine channel row. The Legacy-era clutter is gone - the raw
       `upstream-cuda* upstream-vulkan*` status dump and the Auto/Manual toggle pair - and the row
       keeps exactly the two real controls: the channel selector and the one-click install door.
       Choosing a channel writes it on POST /api/engine/route (manual mode, the host's own key);
       the census answer paints the selector and hides the install door whenever the target is
       already installed. The row repaints the moment an install finishes, on the host's own
       `unstrata-channels-changed` event, so "(missing)" never survives a completed install. */
    const routeRow = document.createElement('div');
    routeRow.className = 'unstrata-modelcard__backend';
    routeRow.setAttribute('aria-label', 'Routing');
    const routeLabel = document.createElement('span');
    routeLabel.className = 'unstrata-modelcard__backend-label';
    routeLabel.textContent = 'Channel';
    routeRow.append(routeLabel);
    const routeSelect = document.createElement('select');
    routeSelect.className = 'unstrata-run__select';
    routeSelect.setAttribute('aria-label', 'Engine channel');
    const routeInstall = document.createElement('button');
    routeInstall.className = 'unstrata-modelcard__backend-apply';
    routeInstall.type = 'button';
    routeInstall.textContent = 'Install channel';
    routeInstall.hidden = true;
    /* Stage 8: the custom channel's binary path. The custom slot is for a build the person placed
       themselves, so the row carries one field for the exact binary it should raise. The field only
       shows while `custom` is the chosen channel; the host refuses a path that names no file, and
       the census answer (customPath / customInstalled) is the only copy this row paints from. */
    const routeCustomPath = document.createElement('input');
    // Stage 8: a dedicated class pair, NOT the retired status-dump field's class. The row's
    // ".unstrata-modelcard__backend-url" node is the one every reader checks for absence; the
    // custom path field must not wear it or the "no status dump" law would read false.
    routeCustomPath.className = 'st-field unstrata-run__custom-path';
    routeCustomPath.type = 'text';
    routeCustomPath.spellCheck = false;
    routeCustomPath.autocomplete = 'off';
    routeCustomPath.placeholder = 'C:\\path\\to\\llama-server.exe';
    routeCustomPath.setAttribute('aria-label', 'Custom engine binary path');
    routeCustomPath.hidden = true;
    const routeCustomApply = document.createElement('button');
    // Stage 8: a dedicated class, NOT the install door's. The row's install door is the ONE
    // `.unstrata-modelcard__backend-apply` control every reader (and the UI gate) addresses by that
    // class; a second control wearing it would answer the wrong door.
    routeCustomApply.className = 'st-btn model-scanbar__add unstrata-run__custom-apply';
    routeCustomApply.type = 'button';
    routeCustomApply.textContent = 'Use path';
    routeCustomApply.hidden = true;
    let routeState = { mode: 'auto', channel: '', channels: [], legacyInstalled: false, targetChannel: '', customPath: '', customInstalled: false };
    const paintRoute = () => {
      for (const option of routeSelect.options) {
        const ch = option.value;
        /* The custom slot counts as installed when the stored path names a file, exactly like a
           channel folder does - the row never says "(missing)" over a binary this disk holds. */
        const installed = routeState.channels.some((c) => c.channel === ch && c.installed)
          || (ch === 'custom' && routeState.customInstalled);
        option.textContent = `${ch}${installed ? '' : ' (missing)'}`;
      }
      const target = routeState.targetChannel;
      const installed = routeState.channels.some((c) => c.channel === target && c.installed)
        || (target === 'custom' && routeState.customInstalled);
      /* The sleek engine-missing bar (Models screen) is the one notice this disk gets: while it
         stands, the row's install door stays hidden so the machine never carries two install
         doors for the same missing engine. */
      const bar = document.querySelector('.unstrata-engine-bar');
      const barStands = !!bar && bar.hidden !== true;
      routeInstall.hidden = !target || installed || barStands;
      if (target && !installed) {
        /* Stage 5A: the install door names the build it fetches in the words a person knows - the
           upstream llama.cpp build and the backend it carries - instead of the internal channel id. */
        routeInstall.textContent = target === 'upstream-cuda'
          ? 'Install llama.cpp (CUDA)'
          : target === 'upstream-vulkan'
            ? 'Install llama.cpp (Vulkan)'
            : target === 'upstream-cpu'
              ? 'Install llama.cpp (CPU)'
              : `Install ${target}`;
        routeInstall.disabled = false;
      }
      // The custom path field only exists for the custom channel, and it shows the host's stored
      // answer (or nothing), never a browser-side duplicate.
      const customChosen = routeSelect.value === 'custom' || (routeState.channel === 'custom' && !routeSelect.value);
      routeCustomPath.hidden = !customChosen;
      routeCustomApply.hidden = !customChosen;
      if (customChosen && document.activeElement !== routeCustomPath) {
        routeCustomPath.value = routeState.customPath || '';
      }
      routeCustomApply.title = routeState.customInstalled
        ? 'The stored path names a file on this disk'
        : 'The host refuses a path that names no file';
    };
    const applyCensus = (data) => {
      if (!data || !Array.isArray(data.channels)) return;
      routeState.mode = data.routeMode || 'auto';
      routeState.channel = data.manualChannel || '';
      routeState.channels = data.channels;
      routeState.legacyInstalled = !!data.legacyInstalled;
      routeState.customPath = str(data.customPath) || '';
      routeState.customInstalled = data.customInstalled === true;
      // The install target defaults to the channel the router would pick for a standard model on this
      // machine (the host's hardware answer), so the door is offered before any model is loaded.
      routeState.targetChannel = data.defaultChannel || '';
      routeSelect.textContent = '';
      for (const c of data.channels) {
        const option = document.createElement('option');
        option.value = c.channel;
        routeSelect.appendChild(option);
      }
      paintRoute();
      refreshAnchors();
      // When a model is loaded, the router's answer for that model (its quant type) wins over the
      // hardware default - a PrismML pack points at prism-ml even on a CUDA machine.
      if (engineModel) {
        api.post('/api/engine/model-profile', { model: engineModel }).then((profile) => {
          if (profile && profile.ok && profile.targetChannel) {
            routeState.targetChannel = profile.targetChannel;
            paintRoute();
          }
        });
      }
    };
    const loadCensus = () => api.get('/api/engine/channels').then(applyCensus).catch(() => {});
    routeRow.append(routeSelect);
    routeRow.append(routeCustomPath);
    routeRow.append(routeCustomApply);
    routeRow.append(routeInstall);
    box.append(routeRow);
    void loadCensus();
    // Stage 5C: the Models screen's own install poll announces the finish; this row repaints at once.
    window.addEventListener('unstrata-channels-changed', () => { void loadCensus(); });
    routeSelect.addEventListener('change', () => {
      const body = { mode: 'manual', channel: routeSelect.value };
      // Choosing the custom channel carries the stored path with it, so the switch never leaves the
      // row pointing at a binary the host has never heard of; the empty string simply stores none.
      if (routeSelect.value === 'custom') body.customPath = routeCustomPath.value.trim();
      api.post('/api/engine/route', body).then((data) => {
        if (data && data.ok) {
          routeState.channel = data.channel || '';
          paintRoute();
          refreshAnchors();
          void loadCensus();
        }
      });
    });
    routeCustomApply.addEventListener('click', () => {
      const body = { mode: 'manual', channel: 'custom', customPath: routeCustomPath.value.trim() };
      api.post('/api/engine/route', body).then((data) => {
        if (data && data.ok) {
          routeState.channel = 'custom';
          routeSelect.value = 'custom';
          void loadCensus();
        } else {
          void loadCensus();
        }
      }).catch(() => { void loadCensus(); });
    });
    routeInstall.addEventListener('click', () => {
      const target = routeState.targetChannel;
      if (!target) return;
      routeInstall.disabled = true;
      routeInstall.textContent = 'Installing...';
      /* Stage 5A: the install runs on the host for as long as the archive takes, and this window's
         eight-second watchdog cuts the request long before that. The button therefore reads the
         outcome from the host's own doors - the install progress for the percent, the channel census
         for the finish - on a poll that outlives the request, so a several-hundred-megabyte llama.cpp
         download never looks like a failure just because it outgrew one HTTP request. */
      api.post('/api/engine/updater/install', { channel: target, model: engineModel || '' }).then((answer) => {
        if (!answer || answer.ok !== true) {
          routeInstall.disabled = false;
          routeInstall.textContent = 'Install failed - retry';
          flashComposerNote(`The install was not started: ${answer?.error || answer?.note || 'the host refused this change.'}`);
        }
      }).catch((err) => {
        routeInstall.disabled = false;
        routeInstall.textContent = 'Install failed - retry';
        flashComposerNote(`The install was not started: ${String(err && err.message ? err.message : err)}`);
      });
      const deadline = Date.now() + 20 * 60 * 1000;
      let deadHosts = 0;
      const poll = async () => {
        const progress = obj(obj(await api.get('/api/engine/updater/progress').catch(() => null)).progress);
        const phase = str(progress.phase);
        const census = await api.get('/api/engine/channels').catch(() => null);
        if (!census) {
          deadHosts += 1;
          if (deadHosts >= 10) {
            routeInstall.textContent = 'Install channel';
            routeInstall.disabled = false;
            return;
          }
        } else {
          deadHosts = 0;
          const installed = arr(census.channels).some((c) => obj(c).channel === target && obj(c).installed === true);
          if (installed) {
            routeState.channels = census.channels;
            routeState.legacyInstalled = !!census.legacyInstalled;
            paintRoute();
            refreshAnchors();
            routeInstall.textContent = 'Install channel';
            routeInstall.disabled = false;
            // Stage 5C: the Models screen's primary button hears the finish at once, so it flips
            // from "Install llama.cpp" to "Load model" the moment the channel lands - no stale cache.
            try { window.dispatchEvent(new CustomEvent('unstrata-channels-changed')); } catch { /* courtesy */ }
            return;
          }
        }
        if (phase === 'downloading' && Number.isFinite(Number(progress.percent))) {
          routeInstall.textContent = `Downloading ${Math.round(Number(progress.percent))}%`;
        } else if (phase === 'extracting') {
          routeInstall.textContent = 'Extracting...';
        }
        if (Date.now() < deadline) {
          setTimeout(() => void poll(), 2000);
        } else {
          routeInstall.textContent = 'Install timed out - retry';
          routeInstall.disabled = false;
        }
      };
      setTimeout(() => void poll(), 1500);
    });
    /* The launch shelf (Stage 5C): after the dead Legacy-era rows were purged, the shelf carries
       only the inference port - a real llama-server.exe launch argument - mounted beside the
       Start / Stop / Restart doors that carry it. */
    const packControls = mountEnginePackControls();
    box.append(packControls.element);
    box.append(buildLaunchPlate());
    box.append(visionLine);
    /* A launch error has to be readable without opening the log drawer: the tail the host measured,
       the exit code the child actually returned, and a Retry that raises the tree again. The block is
       opened on demand, so nothing is fetched while nobody is looking. */
    const details = document.createElement('details');
    details.className = 'unstrata-modelcard__details';
    const summary = document.createElement('summary');
    summary.textContent = 'Details';
    const detailBody = document.createElement('div');
    detailBody.className = 'unstrata-modelcard__detail-body';
    details.append(summary, detailBody);
    details.addEventListener('toggle', () => {
      if (details.open) { void paintDetails(detailBody); }
    });
    box.append(details);
    mount(box);
    setEnginePanel( { box, badge, dot, word, note, start, startWord, startState, reset, detailBody, vision: visionLine });
    return enginePanel;
  }

  /* ---------- the launch shelf on the Models screen (Step 7A) ----------
     These are launch arguments, not wire asks: the engine reads them when the tree is raised, so the
     shelf sits on the Models screen next to the Start / Stop / Restart doors and every line says the
     same thing - the choice applies on the next engine start or restart. */
  /* The UI/API host port: the host names its OWN live port as `uiPort` on /api/engine (and
     /api/health), so the collision warning reads that instead of a hardcoded number - an operator
     who moved the UI port with UNSTRATA_V2_UI_PORT is warned against the port that really is.
     47931 (src-tauri main.rs API_PORT) stands in only until the first host answer lands. */
  const UI_HOST_PORT_FALLBACK = 47931;
  let uiHostPort = UI_HOST_PORT_FALLBACK;
  const ENGINE_PORT_MIN = 1024;
  // The claim walks up to 64 loopback ports from the chosen base (engine/mod.rs ENGINE_PORT_BAND_WIDTH),
  // so a base that would push the hunt past the usable range is refused here rather than silently clamped.
  const ENGINE_PORT_MAX = 65535 - 64 + 1;

  /* UI Overhaul 2: the port note's repaint hook. The launch plate owns the sentence, but the phase
     word changes from the poller - so the plate leaves its painter here and paintEngine calls it on
     every state change. One hook, one owner, no per-tick listener. */
  let portNoteRepaint = null;

  function buildLaunchPlate() {
    const plate = document.createElement('div');
    plate.className = 'unstrata-modelcard__launch';
    plate.setAttribute('aria-label', 'Engine start arguments');
    plate.append(caption('Engine start', 'i-engine'));
    const launchHint = document.createElement('div');
    launchHint.className = 'unstrata-modelcard__launch__hint';
    launchHint.textContent = 'These choices apply on the next engine start or restart - the engine reads them when the tree is raised.';
    plate.append(launchHint);

    /* Stage 5C: the dead Legacy-era launch rows are purged - "Engine load mode (Max / Background)",
       "Speculation (MTP)" and its prose, and "Performance tier - load-time MoE experts" with its
       "resident experts at X GiB" note. None of them is a real llama-server.exe control; the launch
       shelf keeps only the port, and the KV, the manual flags and the service actions live beside
       it in the Expert settings accordion. */

    /* Inference Engine Port: the base of the band the engine service is raised on. The choice is
       stored on the host (`enginePort` in data\ui_prefs.json) and read when the tree is raised. The
       one port it may never take is the UnStrata UI/API host's own :47931 - a name collision between
       the two services is a refusal here, in the host's door, and in the claim loop, never a race. */
    const portRow = document.createElement('div');
    portRow.className = 'unstrata-modelcard__launch__row';
    portRow.append(caption('Inference Engine Port', 'i-link'));
    const portBox = document.createElement('div');
    portBox.className = 'unstrata-modelcard__port';
    const portInput = document.createElement('input');
    portInput.className = 'unstrata-run__number unstrata-modelcard__port-input';
    portInput.type = 'number';
    portInput.min = String(ENGINE_PORT_MIN);
    portInput.max = String(ENGINE_PORT_MAX);
    portInput.step = '1';
    portInput.setAttribute('aria-label', 'Inference engine port');
    const storedPort = Number(uiPref('enginePort', 0));
    portInput.value = String(Number.isFinite(storedPort) && storedPort > 0 ? storedPort : 8080);
    const portApply = document.createElement('button');
    portApply.className = 'unstrata-modelcard__backend-apply';
    portApply.type = 'button';
    portApply.textContent = 'Apply';
    const portNote = document.createElement('div');
    portNote.className = 'unstrata-modelcard__launch__note';
    const paintPortNote = () => {
      /* UI Overhaul 2: the port note never claims a live answer while the engine is in standby or a
         provider holds the line. "The engine answers on 0 now" was the contradiction this retires:
         a zero port is the fact that nothing is held, and the sentence says so. */
      const live = enginePhase === 'Running' && !engineProviderOnly;
      if (live && enginePort > 0) {
        portNote.textContent = `The engine answers on ${enginePort} now - a new base applies on the next start or restart.`;
      } else if (engineProviderOnly && enginePhase !== 'Stopped') {
        portNote.textContent = 'No local port is held while the external provider answers chat; the next local start raises the engine from its port band.';
      } else if (engineProviderOnly) {
        // The host says the provider is not answering: say so, instead of describing a standby that
        // no service holds.
        portNote.textContent = 'The external provider is not answering; no local port is held. Check the endpoint on the profile card, or switch the backend back to the local engine.';
      } else {
        portNote.textContent = 'In standby: no port is held now. A new base applies on the next start or restart.';
      }
    };
    portNoteRepaint = paintPortNote;
    portApply.addEventListener('click', async () => {
      const raw = Number(portInput.value);
      if (!Number.isInteger(raw) || raw < ENGINE_PORT_MIN || raw > ENGINE_PORT_MAX) {
        portNote.textContent = `The port must be a whole number between ${ENGINE_PORT_MIN} and ${ENGINE_PORT_MAX}.`;
        return;
      }
      if (raw === uiHostPort) {
        portNote.textContent = `Port ${uiHostPort} is the port the UnStrata UI/API host itself owns - the engine may never collide with it. Choose another.`;
        return;
      }
      const stored = await writeUiPref('enginePort', raw);
      portNote.textContent = stored
        ? `Stored: the engine will be raised from port ${raw} on the next start or restart.`
        : 'The host refused this port; the choice was put back.';
      if (!stored) {
        const back = Number(uiPref('enginePort', 0));
        portInput.value = String(Number.isFinite(back) && back > 0 ? back : 8080);
      }
    });
    paintPortNote();
    portBox.append(portInput, portApply, portNote);
    portRow.append(portBox);
    plate.append(portRow);
    return plate;
  }

  function raiseEngine(modelId) {
    const p = buildEngine();
    p.start.disabled = true;
    paintStart(p);
    // The host resolves the id against its own catalog, so the body names the pack, not a path.
    api.post('/api/engine/start', modelId ? { model: modelId } : {}).then((data) => {
      setEnginePhase(str(obj(data).status) || 'Failed');
      setEngineNote(str(obj(data).note) || 'The engine did not come up.');
      paintEngine();
    }).catch((err) => {
      const note = `The host refused the raise: ${String(err && err.message ? err.message : err)}`;
      setEngineNote(note);
      paintEngine();
      flashComposerNote(note);
    });
  }

  /* The two weight actions, driven by the one button of the card. Both are refused locally while one
     is already running, because the host refuses a second action rather than queueing it - the button
     must not look like it worked. Neither handler touches the Engine control: raising the facade and
     moving the weights are different things, and the host decides whether the tree has to be rebuilt. */
  async function loadWeights() {
    /* Stage 9.10: the engine of the single weights door. The setup card's primary button drives this
       and nothing else loads weights: one press, in order. With no service answering, this raises
       the service and waits for the host's own answer before it asks for a single weight byte. A
       raise that fails or never answers stops here with the host's reason, because sending a load to
       a port nobody holds is how a person gets a timeout instead of the sentence that explains it. */
    if (weightsBusy()) { return; }
    if (!serviceUp()) {
      setEnginePhase('Starting');
      setEngineNote('Starting the engine service first; nothing is resident yet.');
      paintEngine();
      let raised = {};
      try {
        raised = obj(await api.post('/api/engine/start', {}));
      } catch (err) {
        setEngineNote(`The host refused the raise: ${String(err && err.message ? err.message : err)}`);
      }
      if (str(raised.status)) { setEnginePhase(str(raised.status)); }
      if (str(raised.note)) { setEngineNote(str(raised.note)); }
      // The raise is asynchronous in the host, so the wait is the host's answer re-read, not a guessed
      // delay. Thirty seconds is the ceiling a RAM guard can legitimately need on a busy machine.
      let waited = 0;
      while (waited < 30000 && !serviceUp() && enginePhase !== 'Failed') {
        await new Promise((resolve) => setTimeout(resolve, 500));
        waited += 500;
        await pollEngine();
      }
      if (!serviceUp()) {
        setEngineNote(
          enginePhase === 'Failed'
            ? `The service did not come up. ${engineNote || 'The host gave no reason.'} No load was asked for.`
            : 'The service did not answer within 30 s. No load was asked for.'
        );
        await pollEngine();
        paintEngine();
        flashComposerNote(engineNote);
        return;
      }
    }
    setEnginePhase('Loading');
    setLoadingPercent( 0);
    setEngineNote('Loading weights... The host is bringing this model into memory.');
    paintEngine();
    let data;
    try {
      data = obj(await api.post('/api/runtime/load', {}));
    } catch (err) {
      const note = `The host refused the load: ${String(err && err.message ? err.message : err)}`;
      setEngineNote(note);
      await pollEngine();
      paintEngine();
      flashComposerNote(note);
      return;
    }
    const note = str(data.note) || str(data.error) || 'The host did not report the load.';
    setEngineNote(note);
    if (typeof data.weightsLoaded === 'boolean') setWeightsLoaded( data.weightsLoaded === true);
    await pollEngine();
    paintEngine();
    flashComposerNote(note);
  }

  async function unloadWeights() {
    if (weightsBusy()) { return; }
    setEnginePhase('Unloading');
    setLoadingPercent( 0);
    setEngineNote('Unloading weights... The worker is releasing the model.');
    paintEngine();
    let data;
    try {
      data = obj(await api.post('/api/models/unload', {}));
    } catch (err) {
      const note = `The host refused the unload: ${String(err && err.message ? err.message : err)}`;
      setEngineNote(note);
      await pollEngine();
      paintEngine();
      flashComposerNote(note);
      return;
    }
    const note = str(data.note) || str(data.error) || 'The host did not report the unload.';
    setEngineNote(note);
    if (typeof data.weightsLoaded === 'boolean') setWeightsLoaded( data.weightsLoaded === true);
    await pollEngine();
    paintEngine();
    flashComposerNote(note);
  }

  /* The Details block: the tail the host measured, the exit code the child really returned, and a
     Retry when the launch failed. Every line is the host's own answer; nothing here is invented. */
  async function paintDetails(body) {
    const data = obj(await api.get('/api/engine/logs?lines=24&source=worker.out.log'));
    const status = str(data.engineStatus) || enginePhase || 'Stopped';
    body.textContent = '';
    const head = document.createElement('div');
    head.className = 'unstrata-modelcard__detail-head';
    head.textContent = `${status} - port ${num(data.port, 0)} - pid ${num(data.pid, 0)}`
      + `${typeof data.exitCode === 'number' ? ` - exit code ${data.exitCode}` : ''}`
      + `${num(data.weightsGiB, 0) > 0 ? ` - ${num(data.weightsGiB, 0).toFixed(1)} GiB weights` : ''}`
      + `${str(data.weightsMode) ? ` - ${str(data.weightsMode)}` : ''}`;
    body.append(head);
    const tail = arr(data.logTail);
    const pre = document.createElement('pre');
    pre.className = 'unstrata-modelcard__detail-log';
    pre.textContent = tail.length ? tail.join('\n') : '[no lines in the worker log]';
    body.append(pre);
    if (status === 'Failed' || (typeof data.exitCode === 'number' && data.exitCode !== 0)) {
      const retry = document.createElement('button');
      retry.className = 'st-btn unstrata-modelcard__retry';
      retry.type = 'button';
      retry.textContent = 'Retry';
      retry.title = 'Raise the engine tree again on the saved launch arguments';
      retry.addEventListener('click', () => raiseEngine(null));
      body.append(retry);
    }
  }

  let ggufPicker = null;

  function ggufPickerInput() {
    if (ggufPicker) return ggufPicker;
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = '.gguf';
    input.className = 'unstrata-gguf-picker';
    input.setAttribute('aria-hidden', 'true');
    input.tabIndex = -1;
    mount(input);
    input.style.display = 'none';
    input.addEventListener('change', () => {
      const picked = input.files && input.files.length ? input.files[0] : null;
      void chooseOwnGguf(picked);
      input.value = '';
    });
    (document.querySelector('.main') || document.body).appendChild(input);
    ggufPicker = input;
    return input;
  }

  async function chooseOwnGguf(file) {
    const name = str(file && file.name);
    if (!/\.gguf$/i.test(name)) {
      flashComposerNote('Pick a .gguf weights file.');
      return;
    }
    const library = obj(await api.get('/api/models'));
    const variants = arr(library.variants);
    const stem = name.replace(/\.gguf$/i, '');
    const match = variants.find((v) => str(v.name) === stem)
      || variants.find((v) => str(v.absPath).toLowerCase().endsWith(name.toLowerCase()));
    if (!match) {
      flashComposerNote(`The weights file ${name} is not in Release\\models, so this host cannot run on it. `
        + `Move it into that folder and pick it again.`);
      return;
    }
    raiseEngine(str(match.id));
    flashComposerNote(`Starting on ${str(match.name) || name}: ${str(match.path) || str(match.absPath)}`);
  }

  function installOwnGgufDoor() {
    document.addEventListener('click', (event) => {
      const door = event.target instanceof Element ? event.target.closest('.version-own') : null;
      if (!door) return;
      // Capture phase, so the frame's own handler never runs and its dialog-less ask is replaced.
      event.preventDefault();
      event.stopPropagation();
      ggufPickerInput().click();
    }, true);
  }

  /* The Engine control: one tile for the service process. The label names the click (Start / Stop),
     the quiet state word beside it names the phase the host reported, so a single button covers both
     directions without a second tile. */
  function paintStart(p) {
    const glyph = p.start.querySelector('use');
    const running = enginePhase === 'Running';
    const busy = enginePhase === 'Starting' || enginePhase === 'Loading' || enginePhase === 'Unloading';
    /* D7-1 (2026-11-24): this control raises the SERVICE, not a model. The word says Service because the
       thing it brings up answers on the engine port with nothing resident - the state the host calls
       WorkerIdle - and a person who wants weights in RAM presses Load model beside it. Naming this one
       "Engine" while the other one said "Load model" is what made the two steps unclear. */
    if (p.startWord) p.startWord.textContent = 'Service';
    if (p.startState) {
      p.startState.textContent = running ? 'Stop' : enginePhase === 'Starting' ? 'Starting...' : busy ? 'Busy' : 'Start';
    }
    if (glyph) glyph.setAttribute('href', `${SPRITE}#${running ? 'i-stop' : 'i-engine'}`);
    const ask = running
      ? 'Stop the engine service; the weights go with it'
      : 'Start the engine service with no weights resident, for when auto-start was refused or the service was stopped';
    p.start.setAttribute('aria-label', `${ask} - ${PHASE_WORD[enginePhase] || enginePhase}`);
    p.start.title = p.start.getAttribute('aria-label');
    p.start.dataset.action = running ? 'stop' : 'start';
  }

  /* Whether a service is answering at all, from the host's facts and nothing else: a worker is up
     (`engineLive`), the weights are resident (which means something is up), or an external provider
     answers on its own endpoint. */
  function serviceUp() {
    return engineLive() || weightsLoaded === true || engineBackend === 'external';
  }

  /* Stage 9.10: the card keeps the weights state as data, not as a second button. The single door
     (the setup card's primary) carries the word and the percent; this paints the card's own state
     attributes so the card's look follows the weights without duplicating the door. */
  function paintWeights(p) {
    p.box.dataset.weights = weightsLoaded ? 'loaded' : 'unloaded';
    p.box.dataset.state = weightsBusy() ? 'busy' : (weightsLoaded ? 'loaded' : 'ready');
  }

  /* Stage 9.7b: the signature of every fact the engine card paints from. The poll calls paintEngine
     twice a second while the models or tuning screen is open, and a text write replaces the node
     even when the sentence is the same one already on screen. When the signature has not moved the
     card sits still: no node is touched, and the handler swaps below still settle. */
  let enginePaintSig = '';

  function paintEngine() {
    const p = buildEngine();
    /* Stage 5B: the external profile card belongs under "Connect an API model" in the Models
       screen's right column. The node is built once in buildEngine - one owner of the backend
       decision - and moved into the slot the first time the slot exists. Moved, never cloned:
       exactly one profile card lives in the window, and with the slot absent it stays in the
       engine card exactly where it was built. */
    const profileCard = document.querySelector('.unstrata-modelcard__external');
    const apiSlot = document.querySelector('.model-api__body');
    if (profileCard && apiSlot && profileCard.parentElement !== apiSlot) apiSlot.append(profileCard);
    const busy = enginePhase === 'Starting' || enginePhase === 'Loading' || enginePhase === 'Unloading';
    const sig = [enginePhase, engineNote, engineVision, engineVisionFile, weightsLoaded, loadingPercent, serviceUp(), busy, engineModelName(), engineArchChip(), engineProviderOnly, engineBackend].join('|');
    if (sig !== enginePaintSig) {
      enginePaintSig = sig;
      p.box.dataset.phase = enginePhase;
      p.badge.dataset.phase = enginePhase;
      /* UI Overhaul 2: the word tells the truth. A restored external provider keeps the local engine
         in standby - no subprocess was raised - so the badge names that standby while the note names
         the provider answering, instead of reading "Running" beside a URL nothing local holds.
         Liveness gate: a provider that stopped answering reads the host's own Stopped word, never
         Standby - standby promises a service that is up, and a dead endpoint is not up. */
      const nextWord = engineProviderOnly && enginePhase !== 'Stopped' ? 'Standby' : (PHASE_WORD[enginePhase] || enginePhase);
      if (p.word.textContent !== nextWord) p.word.textContent = nextWord;
      if (p.note.textContent !== engineNote) p.note.textContent = engineNote;
      // The shutter's model row follows the same phase: Stop, a refused raise and a failed start all
      // clear the model name, because none of them leaves a model in memory.
      paintRunModel();
      p.start.disabled = busy;
      paintStart(p);
      paintWeights(p);
      if (portNoteRepaint) portNoteRepaint();
      if (p.vision) {
        p.vision.dataset.on = engineVision ? 'yes' : 'no';
        const nextVision = engineVision
          ? `Images: taken${engineVisionFile ? ` - ${engineVisionFile}` : ''}`
          : 'Images: not available - these weights have no vision file beside them';
        if (p.vision.textContent !== nextVision) p.vision.textContent = nextVision;
        p.vision.title = engineVision
          ? 'An attached picture or a captured screen region is embedded and answered.'
          : 'Place the model\'s mmproj .gguf next to its weights and raise the engine again; until then a picture is refused, not dropped.';
      }
      // Reset is a separate route from Stop; it is disabled only while the engine is mid-transition,
      // the same gate the raise button uses.
      p.reset.disabled = busy;
      // A failed launch is worth reading even before the block is opened: the note carries the host's
      // reason, and opening Details shows the tail and offers Retry.
      if (enginePhase === 'Failed' && p.detailBody && !p.detailBody.textContent) { void paintDetails(p.detailBody); }
      paintChipLabel();
    }
    // The handler swap sits outside the gate: it is a function assignment, not a node.
    if (enginePhase === 'Running') {
      p.start.onclick = () => {
        api.post('/api/engine/stop', {}).then((d) => {
          setEnginePhase(str(obj(d).status) || 'Stopped');
          setEngineNote(str(obj(d).note) || 'Weights released.');
          paintEngine();
        });
      };
    } else {
      p.start.onclick = () => raiseEngine(null);
    }
    if (runTruthRepaint) runTruthRepaint();
  }

  function paintChipLabel() {
    const chip = document.querySelector('.enginechip');
    if (!chip) { return; }
    const title = chip.querySelector('.enginechip__title');
    const sub = chip.querySelector('.enginechip__sub');
    if (!title || !sub) { return; }
    /* With no weights loaded the frame's own fallbacks land on the two lines: the title is
       "No model loaded" and the sub is the door label "View model versions". Both spans are inline in
       the frame's sheet, so a narrow card prints them as one string - "No model loadedView model
       versions". The sheet makes each line a block with 4px between them; this drops the door label
       onto its own line when a render glued it onto the status word, and marks the door line so it
       reads as ink rather than as the muted status above it. Only leaf text nodes are rewritten, so
       the element and its the frame handlers stay. */
    const doorWord = /^(.*?)(View model versions|View and switch models)$/;
    const glued = doorWord.exec((title.textContent || '').trim());
    if (glued) {
      const head = glued[1].trim();
      const leaf = title.lastChild;
      if (leaf && leaf.nodeType === 3) { leaf.nodeValue = head || 'No model loaded'; }
      const doorLeaf = sub.lastChild;
      if (doorLeaf && doorLeaf.nodeType === 3) { doorLeaf.nodeValue = glued[2]; }
      sub.dataset.unstrataDoor = 'true';
      return;
    }
    if ((sub.textContent || '').trim() === 'View model versions') { sub.dataset.unstrataDoor = 'true'; }
    const family = (sub.textContent || '').split('-')[0].trim();
    let text = (title.textContent || '').trim();
    if (!family || !text.endsWith(family)) { return; }
    // The frame glues the family onto the name once per render, so a merged badge reads
    // "Qwen3.8-Flash-Next-Gyro-SGyro-S". Every trailing copy of the family is dropped, along with the
    // separator left behind by the last cut; the sub line keeps the single copy.
    while (text.endsWith(family)) {
      const cut = text.slice(0, text.length - family.length).replace(/[\s - -]+$/, '').trim();
      // A badge that is only the family is a badge about the family; cutting it would blank the card.
      if (!cut) { return; }
      text = cut;
    }
    const leaf = title.lastChild;
    if (!leaf || leaf.nodeType !== 3) { return; }
    if (text && leaf.nodeValue !== text) { leaf.nodeValue = text; }
  }

  const slider = (label, iconId, min, max, step, value, oninput) => {
    const row = document.createElement('div');
    row.className = 'unstrata-ins__row';
    const head = caption(label, iconId);
    const readout = document.createElement('span');
    readout.className = 'unstrata-ins__value';
    readout.textContent = readoutText(value, step);
    const input = document.createElement('input');
    input.type = 'range';
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.value = String(value);
    input.setAttribute('aria-label', label);
    input.addEventListener('input', () => {
      readout.textContent = readoutText(Number(input.value), step);
      oninput(Number(input.value));
    });
    /* The number beside the slider is a control, not a caption: a press opens a compact numeric editor
       in its place, and the value typed there lands through the slider's own event. */
    if (typeof window.unstrataNumericEdit === 'function') window.unstrataNumericEdit(readout, input);
    row.append(head, input, readout);
    return row;
  };

/* A yes/no choice is the pill switch, not two capsules wearing the words Yes and No: the knob's place
   inside the track states the choice, and the row's caption is the only word on the row. */
const togglePair = (label, iconId, on, onChange) => {
    const row = document.createElement('div');
    row.className = 'unstrata-ins__row unstrata-ins__switch';
    const head = caption(label, iconId);
    const sw = document.createElement('button');
    sw.className = 'st-switch';
    sw.type = 'button';
    sw.setAttribute('aria-label', label);
    sw.setAttribute('aria-pressed', on ? 'true' : 'false');
    sw.dataset.level = on ? 'yes' : 'no';
    sw.addEventListener('click', (event) => {
      event.preventDefault();
      const next = sw.getAttribute('aria-pressed') !== 'true';
      onChange(next);
      sw.setAttribute('aria-pressed', next ? 'true' : 'false');
      sw.dataset.level = next ? 'yes' : 'no';
    });
    row.append(head, sw);
    return row;
  };

  /* The host answers the managed-role budgets in the Subagents drawer now (Step 7A, ./monitor.js).
     The Windows hooks plate below still reads its facts here, next to the column that owns them. */

  /* The Windows hooks are facts the host reads from the OS: the window in front of the person, the
     clipboard as text, and the working tree's own diff. A door that refuses paints the refusal it
     named - a hook with nothing to report never shows a number invented here. */
  async function paintHookFacts(plate) {
    const [windowAnswer, clipboardAnswer, diffAnswer] = await Promise.all([
      api.get('/api/native/window'),
      api.get('/api/native/clipboard'),
      api.post('/api/native/diff', {}),
    ]);
    for (const stale of Array.from(plate.querySelectorAll('.unstrata-hook, .unstrata-hook-note'))) stale.remove();

    const line = (label, value) => {
      const row = document.createElement('div');
      row.className = 'unstrata-hook';
      row.setAttribute('role', 'listitem');
      const name = document.createElement('b');
      name.textContent = label;
      row.appendChild(name);
      row.appendChild(document.createTextNode(` - ${value}`));
      plate.appendChild(row);
    };
    const refused = (answer) => answer && answer.ok === false;

    if (refused(windowAnswer)) line('Window', String(windowAnswer.error || 'refused'));
    else line('Window', `${windowAnswer.title} - pid ${windowAnswer.pid}`);

    if (refused(clipboardAnswer)) line('Clipboard', String(clipboardAnswer.error || 'refused'));
    else line('Clipboard', `${clipboardAnswer.chars} chars${clipboardAnswer.truncated ? ' - capped' : ''}`);

    if (refused(diffAnswer)) line('Diff', String(diffAnswer.error || 'refused'));
    /* A release folder carries no git tree at all. That is a fact about the folder, not a failure to
       read one, and the host says so with `repository: false` rather than a refusal the page would
       log as a broken load. */
    else if (diffAnswer.repository === false) line('Diff', String(diffAnswer.note || 'no git working tree here'));
    else line('Diff', `${diffAnswer.chars} chars - ${diffAnswer.cwd}`);
  }

  /* UI polish: the Windows hooks plate moved out of RUN SETTINGS - the brief retired its clutter -
     and rides App Settings -> About now. The pane builds it through this exported builder; the facts
     are the same three the host answers, and a hook with nothing to report never shows an invented
     number. */
  function buildHooksPlate() {
    const hooksPlate = document.createElement('div');
    hooksPlate.className = 'unstrata-hooks';
    hooksPlate.setAttribute('role', 'list');
    hooksPlate.setAttribute('aria-label', 'Windows hooks');
    hooksPlate.appendChild(caption('Windows hooks', 'i-computer'));
    void paintHookFacts(hooksPlate);
    return hooksPlate;
  }

  function buildInspector() {
    if (drawer) return drawer;
    /* Stage 9.7c-C4: the drawer's own abort governs every primitive field it builds. A rebuild
       aborts the previous plate's listeners in one move before the old node leaves the document. */
    if (runFieldAbort) runFieldAbort.abort();
    runFieldAbort = new AbortController();
    const fieldSignal = runFieldAbort.signal;
    setDrawer( document.createElement('aside'));
    drawer.className = 'unstrata-runpanel';
    drawer.setAttribute('aria-label', 'Run settings');
    drawer.setAttribute('data-testid', 'run-settings-drawer');
    drawer.dataset.open = drawerOpen ? 'true' : 'false';

    const head = document.createElement('div');
    head.className = 'unstrata-run__head';
    const title = document.createElement('h3');
    title.className = 'unstrata-ins__title';
    title.textContent = 'Run settings';
    const close = document.createElement('button');
    close.className = 'unstrata-run__close';
    close.type = 'button';
    close.setAttribute('aria-label', 'Close run settings');
    close.title = 'Close';
    close.appendChild(spriteIcon('i-x', 16));
    close.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      closeInspector();
    });
    head.append(title, close);
    drawer.appendChild(head);

    // Model info: the active model tag plus one architecture chip. Both are painted from the host's
    // live engine state only; a Stopped engine shows "No model loaded" and a neutral chip.
    const info = document.createElement('div');
    info.className = 'unstrata-run__model';
    const tag = document.createElement('span');
    tag.className = 'unstrata-run__model__tag';
    const chip = document.createElement('span');
    chip.className = 'unstrata-run__model__chip';
    info.append(tag, chip);
    runModelTag = tag;
    runModelChip = chip;
    paintRunModel();
    drawer.appendChild(info);

    /* Model selector (Step 7A): the run column names what the engine answers on above, and picks
       another from the host's own catalog here. The list is GET /api/models - the same answer the
       Models screen rows are built from - and a pick posts the same raise the engine card posts
       (POST /api/engine/start with the pack id), so the drawer never names a file the disk lacks. */
    const modelSelect = document.createElement('select');
    modelSelect.className = 'unstrata-run__select unstrata-run__model-select';
    modelSelect.setAttribute('aria-label', 'Model');
    let modelChoices = [];
    let modelSelectSig = '';
    const paintModelSelect = () => {
      const current = engineLive() ? engineModel : '';
      const signature = JSON.stringify([current, modelChoices.map((v) => [str(v.id), str(v.name) || str(v.id)])]);
      if (signature === modelSelectSig) return;
      modelSelectSig = signature;
      modelSelect.textContent = '';
      if (!modelChoices.length) {
        const option = document.createElement('option');
        option.value = '';
        option.textContent = current || 'No model is listed on this disk yet';
        modelSelect.appendChild(option);
        modelSelect.disabled = true;
        return;
      }
      modelSelect.disabled = false;
      for (const v of modelChoices) {
        const option = document.createElement('option');
        option.value = str(v.id);
        option.textContent = str(v.name) || str(v.id);
        modelSelect.appendChild(option);
      }
      const active = modelChoices.find((v) => str(v.name) === current || str(v.id) === current);
      if (active) modelSelect.value = str(active.id);
    };
    modelSelect.addEventListener('change', () => {
      const id = String(modelSelect.value || '');
      if (id) {
        raiseEngine(id);
        /* Stage 9.7c-C4: the new model's profile answers the ladder and the AUTO figures; the
           profile is read from the disk, so it is asked for right away, not after the raise. */
        void refreshRunSamplingProfile();
        /* Wave 9: the new model's own preset restores silently onto the controls. */
        void hydrateModelPreset(id);
        try { window.dispatchEvent(new CustomEvent('unstrata-engine-packs-changed')); } catch { /* courtesy */ }
      }
    });
    void api.get('/api/models').then((library) => {
      modelChoices = arr(obj(library).variants);
      paintModelSelect();
    });
    /* The Unsloth grouping: four named collapsible groups carry the dense rows, the state on the
       host through ./src/folds.js. The heads are appended here in drawing order - Sampling, Context
       & Limits, Engine & Reasoning, Context Attachments - and every row below lands in its body. */
    const runFolds = {
      sampling: makeFold(foldId('run sampling'), 'Sampling'),
      limits: makeFold(foldId('run context and limits'), 'Context & Limits'),
      engine: makeFold(foldId('run engine and reasoning'), 'Engine & Reasoning'),
      attach: makeFold(foldId('run context attachments'), 'Context Attachments'),
      checkpoints: makeFold(foldId('run turn checkpoints'), 'Turn Checkpoints'),
    };
    for (const fold of Object.values(runFolds)) drawer.appendChild(fold.root);

    /* Wave 4: the CoW turn checkpoints. Every turn that touched a file leaves one beside the
       session data; the fold lists them newest first, restores in three states - files, chat,
       both - and walks one file's two sides line by line. */
    const ckptList = document.createElement('div');
    ckptList.className = 'unstrata-ckpt__list';
    runFolds.checkpoints.body.appendChild(ckptList);
    const ckptDiffBox = document.createElement('pre');
    ckptDiffBox.className = 'unstrata-ckpt__diff xs muted';
    runFolds.checkpoints.body.appendChild(ckptDiffBox);
    const restoreOne = async (id, what) => {
      const answer = obj(await api.post('/api/checkpoints/restore', { id, what }));
      flashComposerNote(answer && answer.ok === true
        ? `Restored ${what}: ${num(answer.restored, 0)} file(s)${answer.chatRestored ? ' and the transcript' : ''}.`
        : `Restore failed: ${str(answer.error || 'the host refused')}`);
      void paintCheckpoints();
    };
    const showDiff = async (id, path) => {
      const answer = obj(await api.post('/api/checkpoints/diff', { id, path }));
      const lines = arr(answer.lines);
      ckptDiffBox.textContent = lines.length
        ? lines.map((l) => `${l.kind === 'del' ? '-' : l.kind === 'add' ? '+' : ' '} ${str(l.text)}`).join('\n')
        : 'No diff for this entry.';
    };
    async function paintCheckpoints() {
      ckptList.textContent = '';
      const answer = obj(await api.get('/api/checkpoints').catch(() => null));
      const rows = arr(answer.checkpoints);
      if (!rows.length) {
        ckptList.appendChild(caption('No checkpoints yet - a turn that edits a file leaves one.', ''));
        return;
      }
      for (const row of rows.slice(0, 10)) {
        const item = document.createElement('div');
        item.className = 'unstrata-ckpt__row';
        const label = document.createElement('span');
        label.className = 'xs muted';
        label.textContent = str(row.id);
        item.appendChild(label);
        for (const what of ['files', 'chat', 'both']) {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'unstrata-ins__preset-action';
          btn.textContent = what === 'files' ? 'Restore Files' : what === 'chat' ? 'Restore Chat' : 'Restore Both';
          btn.addEventListener('click', () => { void restoreOne(str(row.id), what); });
          item.appendChild(btn);
        }
        const files = arr(row.files);
        if (files.length) {
          const diffBtn = document.createElement('button');
          diffBtn.type = 'button';
          diffBtn.className = 'unstrata-ins__preset-action';
          diffBtn.textContent = 'Diff';
          diffBtn.addEventListener('click', () => { void showDiff(str(row.id), str(obj(files[0]).path)); });
          item.appendChild(diffBtn);
        }
        ckptList.appendChild(item);
      }
    }
    void paintCheckpoints();
    /* The truncation doors (edit, delete, regenerate) prune orphaned checkpoints from the host and
       ask this fold to repaint through the bridge; a window that never opened the drawer simply
       leaves the bridge unwritten, and the prune itself still happened. */
    window.unstrataCheckpointsRepaint = () => { void paintCheckpoints(); };
    runFolds.engine.body.appendChild(modelSelect);
    const profileControls = mountModelProfileControls({ model: () => {
      const active = getActiveModelOfRecord();
      return active.kind === 'local' ? (active.path || active.id || '') : '';
    }, signal: fieldSignal });
    runFolds.engine.body.append(profileControls.element);
    paintModelSelect();
    /* Stage 4A: the selector repaints with every engine-state change (see paintRunModel above),
       so it never keeps showing a model the engine stopped serving. */
    modelSelectRepaint = paintModelSelect;

    /* ---------- Reply Language (Step 7A, clarified in Stage 4A) ----------
       Three words the host's mask actually parses (engine/vocab_mask.rs ReplyMode): CJK banned,
       ASCII ceiling, or nothing banned. The row used to read "Reply language" with a "Block CJK"
       pill, which nobody reads as a language filter; it is now named for what it does - "Block
       Chinese (CJK)" - and the mask it drives is the host's own `block_cjk` mode, which bans only
       valid CJK ideographs and keeps Russian, Cyrillic and English answers exactly as written (the
       mask never touches raw byte-fallback pieces, so a byte-level model's Cyrillic is never
       corrupted). The choice rides every request envelope as `reply_language`, and the legacy
       `strict_english` boolean follows it. */
    const langLabel = caption('Block Chinese (CJK)', '');
    const langRow = document.createElement('div');
    langRow.className = 'unstrata-ins__capsules unstrata-run__lang';
    langRow.setAttribute('role', 'group');
    langRow.setAttribute('aria-label', 'Block Chinese (CJK) reply mask');
    const LANG_WORDS = { block_cjk: 'Block Chinese (CJK)', strict_english: 'Strict ASCII', off: 'Off' };
    const paintLangPills = () => {
      for (const el of Array.from(langRow.querySelectorAll('.unstrata-capsule-pill'))) {
        el.dataset.active = el.dataset.lang === replyLanguage ? 'true' : 'false';
      }
    };
    for (const word of REPLY_LANGUAGES) {
      const pill = document.createElement('button');
      pill.className = 'unstrata-capsule-pill';
      pill.textContent = LANG_WORDS[word];
      pill.dataset.lang = word;
      pill.dataset.active = replyLanguage === word ? 'true' : 'false';
      pill.title = word === 'block_cjk'
        ? 'The host vocab_mask block_cjk mode: Chinese and other CJK ideographs are banned from the answer; Russian, Cyrillic and everything else answer exactly as written'
        : word === 'strict_english'
          ? 'Keep the answer pure English/ASCII - every byte above 0x7F is banned'
          : 'No language mask: the answer is not filtered';
      pill.addEventListener('click', () => {
        setReplyLanguage(word);
        paintLangPills();
      });
      langRow.appendChild(pill);
    }
    langRepaint = paintLangPills;
    runFolds.engine.body.append(langLabel, langRow);

    /* ---------- Flash Attention (upstream llama.cpp issue 33871) ----------
       The engine's flash-attention mode rides the run config and the planner hands it to llama-server
       as --flash-attn. A long prefill on some MoE models crashes with the mode left on (issue 33871),
       so the switch is the person's own escape hatch - auto, on or off - and it lives here in RUN
       SETTINGS instead of a hand-edited sidecar JSON. The host validates the word (budget flash_attn
       accepts on, off or auto) and the next raise carries it onto the command line. */
    const faLabel = caption('Flash attention', '');
    const faSelect = document.createElement('select');
    faSelect.className = 'unstrata-run__select';
    faSelect.setAttribute('aria-label', 'Flash attention');
    faSelect.setAttribute('data-testid', 'run-flash-attn');
    const FA_WORDS = ['auto', 'on', 'off'];
    const paintFaSelect = (current) => {
      faSelect.textContent = '';
      for (const word of FA_WORDS) {
        const option = document.createElement('option');
        option.value = word;
        option.textContent = word;
        faSelect.appendChild(option);
      }
      faSelect.value = FA_WORDS.includes(current) ? current : 'auto';
    };
    faSelect.addEventListener('change', () => {
      const word = String(faSelect.value || 'auto');
      api.post('/api/engine/config', { set: { flash_attn: word } }).then((answer) => {
        if (!answer || answer.ok === false) {
          flashComposerNote(`Flash attention was not saved: ${answer?.note || answer?.error || 'the host refused'}`);
          paintFaSelect(str(obj(launchCfg).flashAttn));
        }
      }).catch((err) => {
        flashComposerNote(`Flash attention was not saved: ${String(err && err.message ? err.message : err)}`);
        paintFaSelect(str(obj(launchCfg).flashAttn));
      });
    });
    void api.get('/api/engine/config').then((cfg) => {
      paintFaSelect(str(obj(cfg).flashAttn));
    });
    runFolds.engine.body.append(faLabel, faSelect);

    /* ---------- the accordion is created BEFORE its contents ----------
       The reference plate shows six things in the run column: the model line, the performance tier, the
       thinking level, the mode, the sampling sliders and the alignment bypass at the foot. Everything
       else this panel owns - engine load profile, system instructions, knowledge doors, role budgets,
       Windows hooks, the sound kit and the telemetry switches - is real and wired, but it is not in the
       drawing, so it lives inside this collapsed container instead of pushing the mockup's controls out
       of the plate. Creating it here lets the groups below mount into it as they are built. */
    const advanced = document.createElement('div');
    advanced.className = 'unstrata-run__advanced';
    advanced.dataset.open = 'false';
    const advancedToggle = document.createElement('button');
    advancedToggle.className = 'unstrata-run__advanced__toggle';
    advancedToggle.type = 'button';
    advancedToggle.setAttribute('aria-expanded', 'false');
    const advancedName = document.createElement('span');
    advancedName.textContent = 'Advanced settings';
    advancedToggle.append(advancedName, spriteIcon('i-chevron', 14));
    advancedToggle.addEventListener('click', () => {
      const open = advanced.dataset.open !== 'true';
      advanced.dataset.open = open ? 'true' : 'false';
      advancedToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    });

    /* Step 7A moved the performance tier, the engine load mode, the speculation mode and the engine
       port onto the Models screen (see buildLaunchPlate, mounted into the engine card): every one of
       them is a launch-config write the engine reads when it is raised, so they stand beside the
       Start / Stop / Restart doors that carry them, not in the run column that only asks per turn. */

    const thinking = document.createElement('div');
    /* Stage 9.7c-C4: the ladder is the model's own, never a hardcoded fiction. The host resolves
       exactly the words off/none/low/medium/high/max/auto into reasoning_effort (api/prompt.rs),
       so a template rung outside that set - xhigh, minimal - is never offered as a pill the wire
       could not carry: the plate offers Off, the resolvable rungs the template actually names, and
       Auto. A template with no reasoning support offers Off and Auto alone. While no profile has
       been read the generic six stand, and the profile answer repaints this row once. */
    thinking.className = 'unstrata-ins__capsules unstrata-run__thinking';
    const RESOLVABLE_LEVELS = ['low', 'medium', 'high', 'max'];
    const offeredLevels = () => {
      const profile = obj(runModelProfile);
      const kind = str(profile.thinkingKind);
      const levels = arr(profile.thinkingLevels).map((v) => str(v));
      if (kind === 'none' || kind === 'toggle') return ['off', 'auto'];
      if (!levels.length) {
        /* UI polish: a profile that has been read and names no resolvable rung declares no ladder -
           Off and Auto alone stand. Only BEFORE any profile has been read do the generic six show. */
        return Object.keys(profile).length ? ['off', 'auto'] : LEVELS.slice();
      }
      const offered = ['off'];
      for (const level of RESOLVABLE_LEVELS) {
        if (levels.includes(level)) offered.push(level);
      }
      offered.push('auto');
      return offered;
    };
    /* One source of truth for the thinking level: the pills paint from the stored value and the
       click handler writes it, so the drawer follows the run record without a second reader. */
    const paintThinkingPills = () => {
      thinking.textContent = '';
      const profile = obj(runModelProfile);
      const kind = str(profile.thinkingKind);
      const unsupported = kind === 'none';
      for (const level of offeredLevels()) {
        const pill = document.createElement('button');
        pill.className = 'unstrata-capsule-pill';
        pill.textContent = level[0].toUpperCase() + level.slice(1);
        pill.dataset.level = level;
        pill.dataset.active = inspector.thinking === level ? 'true' : 'false';
        pill.addEventListener('click', () => {
          inspector.thinking = level;
          void writeInspector(inspector);
          for (const node of Array.from(thinking.querySelectorAll('.unstrata-capsule-pill'))) {
            node.dataset.active = node.dataset.level === level ? 'true' : 'false';
          }
          savePresetForModel();
        }, { signal: fieldSignal });
        thinking.appendChild(pill);
      }
      /* The subtle monochrome status the template itself answers: a template that names a reasoning
         channel says Supported, one that names none - or only an enable_thinking toggle this wire
         cannot carry - says Not in template. Before any profile has been read the row stays quiet. */
      if (Object.keys(profile).length) {
        const note = document.createElement('span');
        note.className = 'unstrata-ins__note xs muted';
        note.textContent = unsupported || kind === 'toggle' ? 'Thinking: Not in template' : 'Thinking: Supported';
        thinking.appendChild(note);
      }
    };
    paintThinkingPills();
    reasoningPillsRepaint = paintThinkingPills;
    const thinkingLabel = caption('Reasoning level', '');
    runFolds.engine.body.append(thinkingLabel, thinking);
    /* Stage 4A: the Mode chip row (Auto / Manual / Plan) is gone from this drawer. The chat mode
       rides the host's own session preference - the frame's menu and /api/chat/mode still own it -
       and a second chip row here only duplicated that decision in a second place. The run file's
       stored mode is untouched; only the drawer's copy of the controls is removed. */
    /* The Engine load mode moved to the Models screen with the rest of the launch schedule
       (buildLaunchPlate): it is read when the engine is raised, so it stands with the raise doors. */

    const system = document.createElement('textarea');
    system.className = 'unstrata-ins__system';
    system.setAttribute('aria-label', 'System instructions');
    system.placeholder = 'System instructions';
    system.value = inspector.system;
    system.addEventListener('input', () => { inspector.system = system.value; writeInspector(inspector); });
    const systemLabel = caption('System instructions', '');
    /* The reference drawing shows this box in the primary block, between Mode and the sampling sliders,
       so it stays in the drawer rather than behind the accordion. */
    runFolds.engine.body.append(systemLabel, system);

    /* Phase 3.5: the saved system-instructions library. The preset's text rides the system textarea so
       frame 0 applies it exactly once; the host reads only the include-memories flag through
       activeInstructionId. "Default" is free-form, a saved preset copies its text into the textarea and
       pins its id, so the same preset repeats a byte-stable prefix across sessions. */
    const presetRow = document.createElement('div');
    presetRow.className = 'unstrata-run__field unstrata-run__preset';
    const presetLabel = caption('System instruction preset', '');
    const presetSelect = document.createElement('select');
    presetSelect.className = 'unstrata-ins__preset';
    presetSelect.setAttribute('aria-label', 'System instruction preset');
    const presetSave = document.createElement('button');
    presetSave.className = 'unstrata-ins__preset-action';
    presetSave.type = 'button';
    presetSave.textContent = '+ Save';
    presetSave.setAttribute('aria-label', 'Save current system instructions as a preset');
    const presetDelete = document.createElement('button');
    presetDelete.className = 'unstrata-ins__preset-action';
    presetDelete.type = 'button';
    presetDelete.textContent = 'Delete';
    presetDelete.setAttribute('aria-label', 'Delete the active preset');
    /* UI polish: the preset stack - the label rides on top, the select and its two doors sit beneath
       it on one row, and Delete never clips the drawer's right edge at the narrow width. */
    const presetControls = document.createElement('div');
    presetControls.className = 'unstrata-run__preset-controls';
    presetControls.append(presetSelect, presetSave, presetDelete);
    presetRow.append(presetLabel, presetControls);
    runFolds.engine.body.appendChild(presetRow);

    /* The single persistent-injection switch in Run settings: "Include notes". Notes (the vault) are
       the one unified store for notes, knowledge and project directives, so this replaces the legacy
       "Include saved memory" toggle and reads nothing from data\memories. */
    const notesToggle = togglePair('Include notes', '', uiPref('includeNotes', false) === true, (on) => {
      void writeUiPref('includeNotes', on);
    });
    runFolds.attach.body.appendChild(notesToggle);

    const paintPresets = async () => {
      const list = obj(await api.get('/api/instructions'));
      // Clearing a select is a child-node removal, not markup: textContent does it without handing
      // the innerHTML door to a file this layer never needs it for.
      presetSelect.textContent = '';
      const defaultOption = document.createElement('option');
      defaultOption.value = '';
      defaultOption.textContent = 'Default';
      presetSelect.appendChild(defaultOption);
      for (const item of (Array.isArray(list.instructions) ? list.instructions : [])) {
        const option = document.createElement('option');
        option.value = item.id;
        option.textContent = str(item.name) || item.id;
        presetSelect.appendChild(option);
      }
      presetSelect.value = uiPref('activeInstructionId', '');
    };

    presetSelect.addEventListener('change', async () => {
      const id = presetSelect.value;
      if (!id) {
        void writeUiPref('activeInstructionId', '');
        return;
      }
      const list = obj(await api.get('/api/instructions'));
      const match = (Array.isArray(list.instructions) ? list.instructions : []).find((i) => i.id === id);
      if (!match) return;
      inspector.system = str(match.text);
      system.value = inspector.system;
      void writeInspector(inspector);
      void writeUiPref('activeInstructionId', id);
    });

    presetSave.addEventListener('click', async () => {
      const text = system.value.trim();
      if (!text) { flashComposerNote('There is no system instruction to save yet.'); return; }
      const id = `instruction-${Date.now()}`;
      const name = text.split('\n')[0].slice(0, 48) || 'Instruction';
      const answer = obj(await api.post('/api/instructions/save', { id, name, text, include_memories: false }));
      if (answer.ok !== true) { flashComposerNote(`Preset not saved: ${str(answer.note || answer.error || 'the backend refused')}`); return; }
      void writeUiPref('activeInstructionId', id);
      await paintPresets();
      presetSelect.value = id;
      flashComposerNote(`Preset saved: ${name}`);
    });

    presetDelete.addEventListener('click', async () => {
      const id = uiPref('activeInstructionId', '');
      if (!id) { flashComposerNote('No preset is active to delete.'); return; }
      const answer = obj(await api.post('/api/instructions/delete', { id }));
      if (answer.ok !== true) { flashComposerNote(`Preset not deleted: ${str(answer.note || answer.error || 'the backend refused')}`); return; }
      void writeUiPref('activeInstructionId', '');
      await paintPresets();
      presetSelect.value = '';
    });

    void paintPresets();

    /* Phase 3.5: structured outputs. The switch and the named schema ride every chat payload; while the
       schema is active the host strips the tool grammar, so the hint names that fact here.
       Stage 4A: the row carried the words "Structured outputs" twice - a caption above the switch and
       the switch's own label. The caption is gone; the switch keeps its name, one copy. */
    const structuredRow = document.createElement('div');
    structuredRow.className = 'unstrata-run__field';
    const structuredSwitch = togglePair('Structured outputs', '', uiPref('structuredOutputs', false) === true, (on) => {
      void writeUiPref('structuredOutputs', on);
    });
    const editSchemaBtn = document.createElement('button');
    editSchemaBtn.className = 'unstrata-ins__preset-action';
    editSchemaBtn.type = 'button';
    editSchemaBtn.textContent = 'Edit Schema...';
    editSchemaBtn.setAttribute('aria-label', 'Edit the structured output schema');
    editSchemaBtn.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      openStructuredModal();
    });
    const structuredHint = document.createElement('p');
    structuredHint.className = 'unstrata-ins__note';
    structuredHint.textContent = 'Tools paused while a Structured Output schema is active.';
    structuredRow.append(structuredSwitch, editSchemaBtn, structuredHint);
    runFolds.limits.body.appendChild(structuredRow);

    /* HOTFIX: the Conversation context presets ride the chat's own RUN SETTINGS now, beside the
       Models screen's selector - the same seven window shapes, 1M (1048576 tokens) among them,
       printed the way the head's context bar prints it. The pick writes the one `calcContext`
       pref every surface reads, and keeps the Models screen's selector and calculator field in
       step so the two screens can never disagree about the window. */
    const CTX_PRESETS = [
      [8192, '8K'], [16384, '16K'], [32768, '32K'], [65536, '64K'],
      [131072, '131K'], [262144, '262K'], [1048576, '1M'],
    ];
    const ctxLabel = caption('Conversation context', '');
    const ctxSelect = document.createElement('select');
    ctxSelect.className = 'unstrata-run__select';
    ctxSelect.setAttribute('aria-label', 'Conversation context length');
    for (const [value, word] of CTX_PRESETS) {
      const opt = document.createElement('option');
      opt.value = String(value);
      opt.textContent = word;
      ctxSelect.appendChild(opt);
    }
    const seatCtxPreset = (v) => {
      let seat = CTX_PRESETS[0][0];
      for (const [value] of CTX_PRESETS) if (value <= v) seat = value;
      return seat;
    };
    const storedCtx = Math.max(512, Math.min(1048576, Math.round(num(uiPref('calcContext', 32768), 32768))));
    ctxSelect.value = String(storedCtx === 1048576 ? 1048576 : seatCtxPreset(storedCtx));
    ctxSelect.addEventListener('change', () => {
      const v = Math.max(512, Math.min(1048576, Math.round(num(ctxSelect.value, 32768))));
      void writeUiPref('calcContext', v);
      const calcBox = document.querySelector('.model-calc__context');
      if (calcBox) calcBox.value = String(v);
      const setupSel = document.querySelector('.model-setup__context');
      if (setupSel) setupSel.value = String(v);
      paintMaxTokensGuard();
    });
    runFolds.limits.body.append(ctxLabel, ctxSelect);

    /* Wave 4: the Plan / Build toggle. Plan mode is read-only at every door: the write and exec
       tool schemas leave Frame 0 and the host refuses those doors at its chokepoint. Build mode is
       the shipped default. The choice rides the run store - the same file the run-settings door
       writes - so a reload paints the mode the person left it in. */
    const modeLabel = caption('Run mode', '');
    const modeSelect = document.createElement('select');
    modeSelect.className = 'unstrata-run__select';
    modeSelect.setAttribute('aria-label', 'Plan or Build run mode');
    for (const [value, word] of [['auto', 'Build'], ['plan', 'Plan']]) {
      const opt = document.createElement('option');
      opt.value = value;
      opt.textContent = word;
      modeSelect.appendChild(opt);
    }
    modeSelect.value = 'auto';
    void api.get('/api/run/settings').then((answer) => {
      modeSelect.value = String(obj(answer).mode || 'auto') === 'plan' ? 'plan' : 'auto';
    }).catch(() => {});
    modeSelect.addEventListener('change', () => {
      void api.post('/api/run/settings/save', { mode: modeSelect.value === 'plan' ? 'plan' : 'auto' });
    });
    runFolds.limits.body.append(modeLabel, modeSelect);

    /* Sampling, Stage 9.7c-C4: built from the Light DOM tuning primitives. Every ask the wire
       carries is painted where it is set - Temperature 0.0-1.0, Min-p 0.0-0.2, Top-k 0-100 (zero disables Top-k),
       Top-p 0.01-1.0, Repetition penalty 0.5-2.0, and the presence penalty -2.0..2.0 that joins
       them - plus the output ceiling as Max tokens. The bands are the host's own sampling
       validation (engine/budget.rs and the run store's refusal bounds), narrowed to what these
       sliders draw. Each field is one value with three synced views: the track, a live numeric
       input, and the AUTO badge that appears only while the value differs from the model's own
       default and returns it in one click. The field carries the drawer's row classes so the
       shipped grid sheet places caption, number and track exactly as the legacy rows did. */
    const SAMPLING_SPECS = [
      { key: 'temperature', label: 'Temperature', min: 0, max: 1, step: 0.01, wire: 'temperature' },
      { key: 'minP', label: 'Min-p', min: 0, max: 0.2, step: 0.01, wire: 'min_p' },
      { key: 'topK', label: 'Top-k', min: 0, max: 100, step: 1, wire: 'top_k' },
      { key: 'topP', label: 'Top-p', min: 0.01, max: 1, step: 0.01, wire: 'top_p' },
      { key: 'repeatPenalty', label: 'Repetition penalty', min: 0.5, max: 2, step: 0.01, wire: 'repetition_penalty' },
      { key: 'presencePenalty', label: 'Presence penalty', min: -2, max: 2, step: 0.01, wire: 'presence_penalty' },
      { key: 'output', label: 'Max tokens', min: 1, max: 65536, step: 1, wire: '' },
    ];
    const samplingFields = new Map();
    /* The sampling group folds (Unsloth's collapsible hyperparameters): one fold head over the
       whole band of asks, state on the host, the same widget as the settings plates. The fields
       are built into the fold's body, so the drawer stays one stack and the census sees one
       button per fold. */
    const samplingFold = runFolds.sampling;
    for (const spec of SAMPLING_SPECS) {
      const field = createSliderField({
        key: spec.key,
        label: spec.label,
        min: spec.min,
        max: spec.max,
        step: spec.step,
        value: inspector[spec.key] ?? DEFAULTS[spec.key],
        endLabel: 'max',
        onChange: (v) => {
          inspector[spec.key] = v;
          void writeInspector(inspector, [spec.key]);
          /* A programmatic move writes no input event, so the fill follows the value by hand. */
          syncRangeTracks();
          /* An explicit user change is the one moment a per-model preset is written. */
          savePresetForModel();
          paintMaxTokensGuard();
        },
        signal: fieldSignal,
      });
      field.root.classList.add('unstrata-ins__row');
      field.head.classList.add('unstrata-ins__head');
      samplingFields.set(spec.key, { spec, field });
      samplingFold.body.appendChild(field.root);
    }
    runSamplingFields = samplingFields;
    const maxTokensNote = document.createElement('p');
    maxTokensNote.className = 'unstrata-ins__note';
    const paintMaxTokensGuard = () => {
      const issue = maxTokensContextIssue(inspector);
      maxTokensNote.textContent = issue || 'Auto/unset uses the model default. Explicit Max tokens is checked against active context.';
      maxTokensNote.dataset.invalid = issue ? 'true' : 'false';
      const outputField = samplingFields.get('output');
      if (outputField) outputField.field.root.dataset.contextInvalid = issue ? 'true' : 'false';
    };
    samplingFold.body.appendChild(maxTokensNote);
    paintMaxTokensGuard();

    /* Reset and Save & Apply: the run record persists per change, so the apply door is the honest
       flush-and-confirm one and Reset walks every field back to the window's own defaults in one
       move, then writes them once. UI polish: the two doors carry the design's own vocabulary -
       "Save & Apply" and "Reset" - where they once read "Apply" and "Reset to default", so the RUN
       SETTINGS sheet and the design text tell the story in one set of words. The preset stack's own
       "+ Save" and "Delete" doors name the preset they manage and stay as they are. */
    const actionsRow = document.createElement('div');
    actionsRow.className = 'unstrata-run__field unstrata-run__sampling-actions';
    const resetBtn = document.createElement('button');
    resetBtn.className = 'unstrata-ins__preset-action';
    resetBtn.type = 'button';
    resetBtn.textContent = 'Reset';
    resetBtn.setAttribute('aria-label', 'Reset every sampling ask to the window defaults');
    resetBtn.addEventListener('click', () => {
      for (const { spec, field } of samplingFields.values()) {
        const fallback = DEFAULTS[spec.key];
        field.setValue(fallback === undefined ? field.getValue() : fallback);
        inspector[spec.key] = field.getValue();
      }
      void writeInspector(inspector, [], false, true);
      syncRangeTracks();
      savePresetForModel();
      flashComposerNote('Sampling asks reset to the window defaults (Auto).');
    }, { signal: fieldSignal });
    const applyBtn = document.createElement('button');
    applyBtn.className = 'unstrata-ins__preset-action';
    applyBtn.type = 'button';
    applyBtn.textContent = 'Save & Apply';
    applyBtn.setAttribute('aria-label', 'Save the run settings and write them to the host');
    applyBtn.addEventListener('click', () => {
      void writeInspector(inspector).then((ok) => {
        flashComposerNote(ok === false ? 'The run settings are already saved.' : 'Run settings applied.');
      });
    }, { signal: fieldSignal });
    actionsRow.append(resetBtn, applyBtn);
    drawer.appendChild(actionsRow);

    /* The managed-role budgets are the subagents' own ledger: Step 7A moved the read of the host's
       table into the Subagents drawer (./monitor.js), where the running children are listed. */

    /* UI polish: the Windows hooks plate moved to App Settings -> About (buildHooksPlate above). */

    /* Refusal suppression (Step 7A). The old two-piece prop - a switch captioned "Inference alignment
       bypass" plus a three-chip row named Direct / Raw Code / Strict List - was dead prompt-hack
       clutter: the two controls could disagree with each other, and the two extra chips were the same
       prefill ask under names nothing else read. One honest switch stays. On asks the proxy to prime
       an open assistant turn and clamp refusal tokens for the first decode steps (the `stealth_code`
       ask the wire already carries); Off runs the plain route. The payload shape is unchanged -
       `bypass_mode` / `stealth_override` ride exactly as before - only the clutter is gone. */
    const suppressionSwitch = togglePair('Refusal suppression (local engine only)', '', inspector.bypassMode !== 'off' || !contentSafetyOn(), (v) => {
      setContentSafety(!v);
      inspector.bypassMode = v ? 'stealth_code' : 'off';
      writeInspector(inspector);
    });
    const suppressionNote = document.createElement('p');
    suppressionNote.className = 'unstrata-ins__note';
    const paintSuppression = () => {
      const external = engineBackend === 'external';
      const button = suppressionSwitch.querySelector('button');
      if (button) {
        button.disabled = external;
        button.setAttribute('aria-disabled', String(external));
        const on = !external && (inspector.bypassMode !== 'off' || !contentSafetyOn());
        button.setAttribute('aria-pressed', String(on));
        button.dataset.level = on ? 'yes' : 'no';
      }
      suppressionNote.textContent = external
        ? 'Local engine only — skipped while an external/API backend is active. No prefill priming or logit bias is sent.'
        : 'Local engine only. Runtime refusal suppression (prefill priming & logit bias) does not alter weights.';
    };
    runTruthRepaint = () => { paintMaxTokensGuard(); paintSuppression(); };
    runTruthRepaint();
    runFolds.limits.body.append(suppressionSwitch, suppressionNote);

    /* Block 5: the web search gate now lives here. The composer's right capsule used to carry a
       "Web" pill beside Send - a tile of the narrow composer spent on a run preference - and this
       switch is the same preference through the same door the Tools plate writes: the `web` member
       of `toolPermissions`. Every surface still reads one answer, and a write from App Settings ->
       Tools repaints this switch in the same tick. */
    const webSwitchRow = togglePair('Web search', '', toolPermissionOn('web'), (v) => {
      const stored = uiPref('toolPermissions', null);
      const list = Array.isArray(stored) ? stored.slice() : ['shell', 'web', 'docs'];
      const on = list.includes('web');
      if (on !== v) void writeUiPref('toolPermissions', v ? list.concat(['web']) : list.filter((kind) => kind !== 'web'));
    });
    runFolds.attach.body.append(webSwitchRow);
    const webSwitchBtn = webSwitchRow.querySelector('.st-switch');
    document.addEventListener('unstrata-prefs', () => {
      if (!webSwitchBtn) return;
      const on = toolPermissionOn('web');
      webSwitchBtn.setAttribute('aria-pressed', on ? 'true' : 'false');
      webSwitchBtn.dataset.level = on ? 'yes' : 'no';
    }, { signal: fieldSignal });

    /* UI polish: the sound of a finished answer moved to App Settings -> Audio - the profile, the
       preview, the volume and the folder door live on that pane now, where the audio controls belong. */


    /* Block 3: the composer telemetry switches are gone - with the strip they decorated. The hardware
       percentages live on the sidebar plate and the generation speeds ride the top bar, so this drawer
       carries no telemetry rows. */

    /* Advanced settings: one collapsible accordion inside the column. The old horizontal five-icon
       bar (memories, directive, export, skills, bell) is gone - those doors live in the header and
       the slash menu, where they belong. Everything below expands in place inside this column, so
       nothing floats over the conversation. The container and its toggle are built up top, beside the
       model line, because the groups that do not appear in the reference plate mount into them there. */

    /* UI polish: the media resolution row left RUN SETTINGS - the resolution ask belongs to the run
       record itself, and a dropdown in a 320px column was clutter. */


    /* Stage 4A: the legacy Google Gemini safety sheet is gone from Advanced settings - the four
       category sliders (Harassment, Hate speech, Sexually Explicit, Dangerous Content) were a
       remote-API artifact this local engine never had a use for, and the run file keeps its all-off
       defaults untouched. The refusal-suppression switch above remains the one safety-adjacent
       control, and it writes the host's own content-safety preference. */

    // Stop sequences: a tag input. Enter or comma commits a tag; a tag chip carries its own remove.
    const stopRow = document.createElement('div');
    stopRow.className = 'unstrata-run__field';
    stopRow.append(caption('Add stop sequence', 'i-stop'));
    const stopTags = document.createElement('div');
    stopTags.className = 'unstrata-run__tags';
    const stopInput = document.createElement('input');
    stopInput.className = 'unstrata-run__taginput';
    stopInput.type = 'text';
    stopInput.placeholder = 'Stop sequence';
    stopInput.setAttribute('aria-label', 'Add stop sequence');
    const paintTags = () => {
      stopTags.textContent = '';
      for (const tag of inspector.stop) {
        const chip = document.createElement('span');
        chip.className = 'unstrata-run__tag';
        chip.textContent = tag;
        const drop = document.createElement('button');
        drop.className = 'unstrata-run__tag__drop';
        drop.type = 'button';
        drop.setAttribute('aria-label', `Remove ${tag}`);
        drop.appendChild(spriteIcon('i-x', 12));
        drop.addEventListener('click', (event) => {
          event.preventDefault();
          event.stopPropagation();
          inspector.stop = inspector.stop.filter((s) => s !== tag);
          writeInspector(inspector);
          paintTags();
        });
        chip.append(drop);
        chip.prepend(document.createTextNode(tag));
        stopTags.appendChild(chip);
      }
    };
    const commitStop = () => {
      const value = stopInput.value.trim();
      if (!value) return;
      if (!inspector.stop.includes(value) && inspector.stop.length < 16) inspector.stop.push(value);
      stopInput.value = '';
      writeInspector(inspector);
      paintTags();
    };
    stopInput.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ',') { event.preventDefault(); commitStop(); }
    });
    stopInput.addEventListener('blur', commitStop);
    paintTags();
    stopRow.append(stopTags, stopInput);

    /* Stage 9.7c-C4: the old Output length number box moved up into the sampling block as the
       Max tokens field - one control, one owner, painted beside the asks it belongs to. */

    /* UI polish: the completion cue switch moved to App Settings -> Audio with the rest of the
       answer sound. */


    /* UI polish: the plate's order after the de-bloat - the model line and its selector, the reply
       language, thinking, the person's own instructions and the preset stack, the five sampling
       sliders, the refusal-suppression switch and its one honest line, the web switch, the stop
       sequences, then the accordion. The answer sound lives in App Settings / Audio and the hooks
       diagnostics in App Settings / About. */
    runFolds.limits.body.append(stopRow);

    const note = document.createElement('p');
    note.className = 'unstrata-ins__note';
    note.textContent = 'Values ride in the generation payload; the engine decides what it can honour.';
    advanced.append(note);
    drawer.append(advancedToggle, advanced);
    mount(drawer);
    syncRangeTracks();
    /* Stage 9.7c-C4: one profile read per build - the reasoning ladder repaints this row and the
       AUTO badges take the model's own figures when the answer lands. */
    void refreshRunSamplingProfile();
    return drawer;
  }

  function runColumn() {
    const app = document.querySelector('.app');
    return app && app.getBoundingClientRect().width > 0 ? app : null;
  }

  function chatRoute() { return /^#\/chat/.test(location.hash || ''); }

  function closeLogDrawer() {
    if (!logsOpen) return;
    setLogsOpen(false);
    if (logsBlock) {
      logsBlock.box.dataset.open = 'false';
    }
  }

  /* The run choices arrive from the host after this panel may already have been built from its own
     defaults, so a shutter that is open is rebuilt from the host's values rather than painted field by
     field - one owner, one build, no second reader of the door. A write this panel made itself is not
     rebuilt: the control that moved already paints the new value, and replacing the shutter mid-drag
     would tear out the slider the person is still holding. */
  document.addEventListener('unstrata-run', (event) => {
    if (event && event.detail && event.detail.source === 'local') return;
    if (!drawer || !drawerOpen) return;
    const mounted = drawer;
    setDrawer(null);
    /* Stage 9.7c-C4: the old plate's primitive listeners die with one abort before the node is
       removed, so a host-side rebuild never stacks a second set of field listeners on the page. */
    if (runFieldAbort) { runFieldAbort.abort(); runFieldAbort = null; }
    mounted.remove();
    const fresh = buildInspector();
    anchor(fresh, runColumn);
    fresh.dataset.open = 'true';
    document.documentElement.dataset.unstrataInspector = 'open';
  });

  function toggleInspector() {
    const d = buildInspector();
    anchor(d, runColumn);
    if (!drawerOpen) {
      if (!chatRoute()) location.hash = '#/chat';
      // Run settings and the log drawer are strictly exclusive: opening one closes the other, and
      // the panel takes its own canonical width - Run settings 320px, Logs 380px. 320 is the number
      // the thinking row needs: Off, Low, Medium, High, Max and Auto are six pills with a 6px gap,
      // and at 296 the sixth one fell onto a second line, which reads as a broken control.
      closeEveryDrawer();
      refreshKvHit();
      // The reference mockup puts the run plate at 290px of a 1024px window, so the width is written
      // as that share of the window and floored only at what the controls need to stay on one line.
      applyDrawerWidth(referenceDrawerWidth());
      setDrawerOpen( true);
    } else {
      setDrawerOpen( false);
    }
    // The panel stays mounted while it slides out: unanchoring it mid-transition would cut the
    // animation short, and a closed panel takes no pointer events anyway.
    document.documentElement.dataset.unstrataInspector = drawerOpen ? 'open' : 'closed';
    d.dataset.open = drawerOpen ? 'true' : 'false';
    paintDrawerFlag();
  }

  /* Wave 4: Ctrl+\\ opens or closes the RUN SETTINGS drawer from any screen. The claim is
     exclusive (no frame-era default names this chord) and never fires inside a field. */
  claimChord('inspector', { key: '\\' }, (event) => !insideComposer(event), () => toggleInspector(), true);

  function closeInspector() {
    if (!drawerOpen) return;
    setDrawerOpen( false);
    if (drawer) drawer.dataset.open = 'false';
    document.documentElement.dataset.unstrataInspector = 'closed';
    paintDrawerFlag();
  }

/* The engine facts and the runtime pill are painted here, next to the card they paint, and read
   through the transport in ./api-client.js. The log drawer and the robot door are polled in
   ./monitor.js, which owns those two screens. */
  let savedLoaded = false;
export async function pollEngine() {
    const data = obj(await api.get('/api/engine'));
    const inner = obj(data.engine);
    setEnginePhase( phaseName(data.status) || phaseName(inner.status) || 'Stopped');
    setEngineNote( str(data.note) || str(inner.error) || str(inner.status) || 'No weights loaded.');
    /* UI Overhaul 2: the standby truth. A saved external provider is restored at cold start with no
       local subprocess raised - provider "external" and a zero pid on this same answer - so the local
       engine word reads Standby while the provider answers, instead of claiming a Running engine that
       was never raised. */
    setEngineProviderOnly(str(data.provider) === 'external' && num(data.pid, 0) === 0);
    /* Block 2: the one authoritative lifecycle word and active model, straight off the host's unified
       `state` object. Every surface that paints an engine word reads this binding instead of deriving
       its own, so the head, the sidebar, the composer and the Monitor never contradict each other. */
    setLifecycleState(data.state);
    // The host's own UI port, so the launch plate's collision guard names the port that really
    // is (an operator may move it with UNSTRATA_V2_UI_PORT). The fallback stands until the first answer.
    if (num(data.uiPort, 0) > 0) uiHostPort = num(data.uiPort, 0);
    /* The auto-start switch is read from the field that names it. It used to be read from `autoLoad`,
       which the host printed as a hard false on /api/health and as the auto-start switch on /api/engine:
       one field, two meanings, and a screen that could not tell them apart. The host now answers both
       switches from one reader, and this reads `autoStart`. */
    if (typeof data.autoStart === 'boolean') setAutoStart( data.autoStart === true);
    // The gate for Send: the host can raise the engine only when the run config really names
    // weights and the pieces are on disk. plan.ready is the host's own answer, not a guess.
    const plan = obj(data.plan);
    setRaiseReady( plan.ready === true && str(plan.model).trim().length > 0);
    // The engine port is the host's claim, not a number this layer owns: the service is raised on the
    // first free loopback port of a band, and every endpoint built from it must name THAT port. health
    // answers `enginePort`, /api/engine answers it as `plan.port`; either answer pins the card.
    setEnginePort(num(data.enginePort, 0) || num(plan.port, 0));
    /* The entry module's wire fence allows the engine port; it narrows from the whole band to this one
       number as soon as the host names its claim, so a listener on another port of the band stops being
       reachable from this page. */
    if (typeof window !== 'undefined' && typeof window.__unstrataEnginePort === 'function' && enginePort > 0) {
      window.__unstrataEnginePort(enginePort);
    }
    // The model name is a fact about a running engine. `plan.model` names what the run config WOULD
    // load, so it is never painted while the host says nothing is running; the name comes from the
    // host's own `model_id`, and for an external provider from the provider's own model list.
    setEngineRunning( data.running === true || inner.running === true);
    const backendName = str(data.engineBackend) || str(inner.engineBackend) || 'embedded';
    setEngineBackend(backendName);
    setEngineEndpoint( str(data.externalEndpoint) || str(inner.externalEndpoint));
    if (backendName === 'external') {
      const prior = getActiveModelOfRecord();
      const externalId = str(data.modelId || inner.modelId || data.model_id || inner.model_id || '') || (prior.kind === 'external' ? prior.id : '');
      setActiveModelSource('external', {
        kind: 'external', id: externalId, label: externalId || 'External provider',
        provider: str(data.externalEndpoint) || str(inner.externalEndpoint) || (prior.kind === 'external' ? prior.provider : engineEndpoint),
        contextLength: num(uiPref('calcContext', 32768), 32768), source: 'engine-external',
      });
    }
    // The weights are the host's own fact, not a deduction from the phase: a lazy raise answers on its
    // claimed port with nothing resident, and only the host's `weightsLoaded` says so.
    setWeightsLoaded( data.weightsLoaded === true || inner.weightsLoaded === true);
    setWeightsMode( str(data.weightsMode) || str(inner.weightsMode));
    /* Images are a capability the disk declares: the host answers `vision` when the mmproj beside the
       weights and the encoder that reads them are both present, and names the file it found. A release
       without the pair says false, and the composer then refuses a picture honestly instead of sending
       bytes the engine cannot embed. */
    setEngineVision( data.vision === true || plan.vision === true || inner.vision === true);
    setEngineVisionFile( str(data.visionFile) || str(plan.visionFile) || str(inner.visionFile));
    /* While weights are moving, the Load button needs a number. The host measures it from the bytes
       the engine has read, so this reads the same route the log drawer uses; a phase that is not
       loading has nothing to measure and the number is put back to 0. */
    if (enginePhase === 'Loading' || enginePhase === 'Starting' || enginePhase === 'Unloading') {
      const log = obj(await api.get('/api/engine/logs?lines=24&source=worker.out.log'));
      setLoadingPercent( enginePhase === 'Unloading' ? 0 : num(log.loadingPercent, 0));
      if (typeof log.weightsLoaded === 'boolean') setWeightsLoaded( log.weightsLoaded === true);
    } else {
      setLoadingPercent( 0);
    }
    // The host reports `model_id` only from a live engine: for the embedded core it is the loaded
    // pack, for an external provider it is the provider's own id read from its model list. Nothing
    // here reads the local catalog or localStorage, so a name can never survive a Stop.
    setEngineModel( engineLive() ? (str(data.model_id) || str(inner.model_id) || '') : '');
    paintRunModel();
    // The frame's own gates read this flag: the Send button and the submit guard ask the host
    // whether a message may raise the engine, instead of assuming a ready instance must exist.
    window.__unstrataCanRaise = raiseReady;
    // Task 5.1: the card prints the engine's own phase and note; the model name and the weight tag
    // are the frame's own header facts, so this layer no longer keeps a separate facts object.
    placeEngine();
    enableSend();
    if (!savedLoaded) {
      savedLoaded = true;
      void refreshRunConfig();
    }
  }

  /* The Run shutter's tier note names measured figures, so the host's launch view is read once per
     session - the config file changes when a tier is applied or the engine is raised, never on a timer.
     Nothing here paints a launch form: the arguments live in `data\engine_config.json`, and this layer
     only shows what the host measured. */
async function refreshRunConfig() {
    setLaunchCfg( obj(await api.get('/api/engine/config')));
    if (tierRepaint) tierRepaint();
  }
export async function pollBusy() {
    const m = obj(await api.get('/api/monitor'));
    const live = obj(obj(m.telemetry).live);
    const state = str(live.state) || str(m.phase) || 'idle';
    setMonitorState( state);
    // The queue is read only when the host supplies a real number. A missing or unavailable queue
    // is unknown, not a hard-coded zero; the status pill simply does not claim a queued backlog.
    const queueCandidates = [live.queue, live.queueDepth, m.queueDepth, m.queue, obj(live.queue).waiting, obj(m.queue).waiting];
    const depths = queueCandidates.map((value) => num(value, null)).filter((value) => Number.isFinite(value));
    setQueueDepth(depths.length ? Math.max(...depths) : null);
    paintBus();
    /* The tile's MB/s comes from the engine's sensor and from NVML through the frame's own merge;
       writing a number here by hand is what made the bus tile read 0.0 MB/s while the engine was
       reporting 6 MB/s, so this layer no longer touches the tile's text. */
    paintStatus();
  }
let statusPill = null;
/* The bus reading is a Monitor fact. `/api/hardware` is asked only while that screen is open - on
   every other screen it was a request for a number no tile shows. The last reading the Monitor
   screen produced is kept, so leaving the screen does not invent a cold bus. */
let busHot = false;
export async function pollHardware() {
    try {
      const hw = obj(await api.get('/api/hardware'));
      const gpus = arr(hw.gpus);
      busHot = Number(obj(gpus[0] || {}).busActive) === true
        || Number(obj(hw).busActive) === true
        || Number(obj(gpus[0] || {}).pcieRxMbs) > 0;
    } catch { /* the monitor answer alone is enough */ }
    paintBus();
  }
function paintBus() {
    /* A turn that is actually streaming is the honest fact: the composer sets `streamLive` while the
       engine answers. The monitor's word and a hot PCIe bus are the two secondary signals, so the
       busy flag no longer depends on a screen that is not open. */
    const run = streamLive === true || /reading|generating|thinking|loading/i.test(monitorState) || busHot;
    document.documentElement.dataset.unstrataBusy = run ? 'run' : 'idle';
  }
  /* The wire's last failure, kept live through ./api-client.js. A dead host used to paint "Idle",
     which read as a healthy engine; now the pill names the cause. */
let hostDown = false;
let hostReason = '';
  const STATUS_WORD = {
    idle: 'Idle',
    reading: 'Reading',
    generating: 'Generating',
    queued: 'Queued',
    error: 'Error',
    unreachable: 'No host',
  };
watchTransport((failure) => {
    hostDown = !!failure;
    hostReason = failure ? String(failure.reason || '') : '';
    paintStatus();
  });
function buildStatusPill() {
    if (statusPill) return statusPill;
    statusPill = document.createElement('div');
    statusPill.className = 'unstrata-status';
    statusPill.setAttribute('role', 'status');
    statusPill.setAttribute('aria-live', 'polite');
    statusPill.setAttribute('aria-label', 'Runtime health');
    statusPill.dataset.state = 'idle';
    const dot = document.createElement('span');
    dot.className = 'unstrata-status__dot';
    const word = document.createElement('span');
    word.className = 'unstrata-status__word';
    word.textContent = STATUS_WORD.idle;
    // No bar at all: the capsule carries the dot and the model name. While the engine is moving the
    // dot pulses softly (components.css and components.css, keyed on the phase below), which reads as work without a
    // progress bar in the left rail.
    statusPill.append(dot, word);
    mount(statusPill);
    return statusPill;
  }
function statusState() {
    if (document.documentElement.dataset.unstrataRefusal || pendingRefusal || enginePhase === 'Failed') return 'error';
    if (streamLive) return framesSeen > 0 ? 'generating' : 'reading';
    if (/generating|writing|answer|thinking/i.test(monitorState)) return 'generating';
    if (/reading|prefill|prompt|loading/i.test(monitorState)) return 'reading';
    if (queueDepth > 0) return 'queued';
    /* Nothing is moving and the wire itself is failing: that is a dead host, not an idle engine. */
    if (hostDown) return 'unreachable';
    return 'idle';
  }
export function paintStatus() {
    const pill = buildStatusPill();
    const state = statusState();
    pill.dataset.state = state;
    /* The engine phase rides on the same pill so the dot of the capsule can breathe while the host is
       starting, loading or unloading. The runtime state and the engine phase stay two separate facts:
       this attribute only drives the pulse, it never renames the health word. */
    pill.dataset.phase = enginePhase;
    const word = pill.querySelector('.unstrata-status__word');
    /* The word is written only when it moves: this pill repaints on every screen several times a
       second, and a textContent write replaces the text node even when the sentence already on
       screen is the same one. A settled screen must sit still, node for node. */
    const nextWord = state === 'queued' ? `Queued (${queueDepth})` : STATUS_WORD[state];
    if (word && word.textContent !== nextWord) word.textContent = nextWord;
    /* The reason is carried on the pill itself, so the cause is readable wherever the pill lives -
       including the sidebar capsule, where the word is hidden and only the dot shows. */
    pill.title = state === 'unreachable' ? `Host failure: ${hostReason || 'the host is not answering'}` : '';
    document.documentElement.dataset.unstrataChatStatus = state;
    placeStatusPill();
  }
function placeStatusPill() {
    const resolveChip = () => {
      const chip = document.querySelector('.nav__foot .enginechip') || document.querySelector('.enginechip');
      return chip && chip.getBoundingClientRect().width > 0 ? chip : null;
    };
    if (!resolveChip()) { hideIsland(statusPill); return; }
    statusPill.hidden = false;
    anchor(statusPill, resolveChip, 'prepend');
  }

  /* The bottom-left capsule is a door, not a control: a click there opens the models screen, where the
     Engine button and the weight button live. It is taken in the capture phase so the frame's own
     handler never answers the same click, and a click that lands on the health pill inside the capsule
     is left to the pill. */
  function attachChipDoor() {
    document.addEventListener('click', (event) => {
      try {
        const target = event.target;
        if (!target || typeof target.closest !== 'function') return;
        if (!target.closest('.enginechip')) return;
        if (target.closest('.unstrata-status')) return;
        event.preventDefault();
        event.stopPropagation();
        location.hash = '#/models';
      } catch (e) {
        console.warn('UnStrata: the model capsule could not open the models screen', e);
      }
    }, true);
  }

  /* Stage 5C: the performance-tier writer is gone with the tier row. The tier was a Legacy-era
     launch argument, not a real llama-server.exe control, and the Expert settings accordion keeps
     only the real ones. `tierRepaint` stays null-safe for the one reader in refreshRunConfig. */

/* The tool loop lives in ./tool-exec.js: the endpoints, the guards and the dispatcher are one
   module, and the transport plus the permission keys live in ./api-client.js. The inspector keeps
   only the switches it paints, so it reads the permission answer from the transport. */
export { engineActive, modelCard, buildEngine, installOwnGgufDoor, attachChipDoor, paintEngine, paintChipLabel, raiseEngine, chatRoute, closeLogDrawer, toggleInspector, closeInspector, buildHooksPlate, loadWeights, unloadWeights };


