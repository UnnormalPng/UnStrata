/* native-models.js - Stage 3A: the Models screen - the library, the hardware card, the rate calculator and the remote repository plate. Split out of native.js without behavior changes. */

import { api } from './api-client.js';
import { arr, engineBackend, enginePhase, inspector, launchCfg, loadingPercent, num, obj, setLaunchCfg, str, writeInspector, DEFAULTS } from './state.js';
import { loadWeights, unloadWeights, hydrateModelPreset } from './inspector.js';
import { BIT_GROUPS, bitGroupOf, categoriesFor, familyOf, fitBreakdown, fitFor, groupPacks, humanBytes, recommendQuant } from './gguf-names.js';
import { el, finite, liveLine, offlineLine, plate, screenHead } from './native-frame.js';
import { factRow, kTokens, ONE, paintMonitor } from './native-monitor.js';
import { go, route } from './native.js';
import { paintNotes, paintSkills } from './native-tasks.js';
import { placeEngine } from './dom.js';
import { schedule } from './scheduler.js';
import { store } from './native-chat.js';
import { uiPref, writeUiPref } from './prefs.js';
import { uiIcon } from './icons.js';
import { isEnginePacksBusy, saveModelProfile } from './engine-packs.js';
import { getActiveModelOfRecord, setActiveModelSource } from './state.js';
import { requestChatModelSwitch } from './model-switch.js';

/* The host's refusals spell their sentence two ways: a 200-shaped body carries `reason`, while a
   non-2xx HTTP answer arrives through the transport as `{ ok:false, error: <sentence>, status }`
   (the api-client failure shape), because the transport folds the body's own sentence into `error`.
   Reading only one spelling drops the other and replaces the host's real reason with the fallback,
   so both are read - reason first - and the fallback closes the chain. A gated repository answers
   401/403, and a bare status with no guidance leaves the person pressing Download again on a
   repository their account has not accepted yet, so those two codes carry the repair. */
function errText(v) {
  if (typeof v === 'string') return v.trim();
  if (v && typeof v === 'object' && typeof v.message === 'string') return v.message.trim();
  return '';
}
function hostError(answer, fallback) {
  const a = obj(answer);
  return errText(a.reason) || errText(a.error) || str(fallback);
}
function hostErrorWithGateHint(answer, fallback) {
  const msg = hostError(answer, fallback);
  /* The host's own gated sentence already carries the repair - it names signing in and accepting
     the license - so a second hint would only repeat it word for word. The hint stands for the
     bare codes alone, the shape a screen still meets from a door that names the code and nothing
     else. */
  if (msg.includes('Sign in on huggingface.co')) {
    return msg;
  }
  if (/(^|[^0-9])(401|403)([^0-9]|$)/.test(msg)) {
    return `${msg} - the repository is gated: sign in on huggingface.co and accept its license with the account that will run the download; anonymous fetches of a gated repository are refused.`;
  }
  return msg;
}

/* The Models screen is two plates: the left one says what the engine is serving, the right one lists the
   weight files this release can serve. Both are painted from `/api/models`, the answer the host builds by
   scanning the disk - nothing here invents a catalogue. */
function modelsMarkup() {
  const body = el('div', 'main__body', { 'data-screen': 'models', hidden: 'true', 'data-testid': 'models-screen' });
  body.append(screenHead('Models', 'The weight files this release can serve, what each one costs, and which one the engine holds right now.'));
  /* The engine-missing notice: one sleek dismissible row above the cards. It appears only while
     this disk truly holds no llama-server - no channel folder, no legacy binary, no custom path -
     and hides for good the moment any of them lands. Dismissed means dismissed for this session;
     a completed install re-arms it through the channels-changed event. */
  const engineBar = el('div', 'unstrata-engine-bar', { role: 'status', hidden: 'true' });
  const engineBarText = el('span', 'unstrata-engine-bar__text xs', { text: 'llama.cpp engine is not on this disk - install it to run the models.' });
  const engineBarCta = el('button', 'st-btn unstrata-engine-bar__cta', { type: 'button', text: 'Install llama.cpp' });
  const engineBarClose = el('button', 'st-btn unstrata-engine-bar__close', { type: 'button', 'aria-label': 'Dismiss the engine notice', text: 'Dismiss' });
  engineBar.append(engineBarText, engineBarCta, engineBarClose);
  engineBarClose.addEventListener('click', () => {
    engineBar.dataset.dismissed = 'true';
    engineBar.hidden = true;
  });
  engineBarCta.addEventListener('click', () => {
    void ensureCensus(true).then((c) => { void installPrimaryEngine(engineBarCta, str(obj(c).defaultChannel) || ''); });
  });
  engineBarNode = engineBar;
  engineBarCtaNode = engineBarCta;
  /* The B1 engine management row: the mirror of the engine-missing bar, shown only while the
     engine IS on disk. Update re-fetches the installed channel; Delete needs an explicit second
     press, and both doors stand down (disabled) while either operation runs. */
  const engineManageBar = el('div', 'unstrata-engine-bar unstrata-engine-manage', { role: 'status', hidden: 'true' });
  const engineManageText = el('span', 'unstrata-engine-bar__text xs', { text: 'llama.cpp engine is on this disk - update it from its channel, or delete it from this machine.' });
  const engineManageUpdate = el('button', 'st-btn unstrata-engine-bar__cta', { type: 'button', text: 'Update llama.cpp', 'aria-label': 'Update the installed llama.cpp engine channel' });
  const engineManageDelete = el('button', 'st-btn unstrata-engine-bar__delete', { type: 'button', text: 'Delete llama.cpp', 'aria-label': 'Delete the installed llama.cpp engine channel from this disk' });
  engineManageBar.append(engineManageText, engineManageUpdate, engineManageDelete);
  /* Night Stage B: the bar's own status line. The census painter owns the buttons' words, so a
     refusal or a stall lands here instead - one honest sentence that survives every repaint. */
  const engineManageStatus = el('span', 'unstrata-engine-bar__status xs muted', { role: 'status', 'data-testid': 'engine-update-status' });
  engineManageBar.append(engineManageStatus);
  engineManageUpdate.addEventListener('click', () => { void engineManageUpdateClick(); });
  engineManageDelete.addEventListener('click', () => { engineManageDeleteClick(); });
  engineManageBarNode = engineManageBar;
  engineManageUpdateNode = engineManageUpdate;
  engineManageDeleteNode = engineManageDelete;
  engineManageStatusNode = engineManageStatus;
  /* Stage 5B: the Legacy-grade two-column layout. The left column carries the whole primary flow -
     pick a model, shape the launch, press the one button - and the right column answers "what is this
     computer" beside it. Every card below the head is built once and never rebuilt: switching tabs
     toggles visibility, so a form field or an open accordion survives every round trip. */
  const layout = el('div', 'native-model-layout models-grid');
  const left = el('div', 'models-col models-col--left');
  const right = el('div', 'models-col models-col--right');

  /* ----- left column, card 1: the primary model setup ----- */
  const setup = el('div', 'st-card model-setup', { 'aria-label': 'Primary model setup' });
  setup.append(el('h3', 'model-setup__title', { text: 'Model setup' }));
  const pickRow = el('div', 'model-setup__pickrow');
  const modelSel = el('select', 'unstrata-run__select model-setup__model', { 'aria-label': 'Local model to serve' });
  modelSel.append(el('option', '', { value: '', text: 'no weight files on disk' }));
  modelSel.addEventListener('change', () => {
    void (async () => {
      const calcSel = document.querySelector('.model-calc__model');
      const previousCalcValue = calcSel ? calcSel.value : '';
      const path = selectedModelPath();
      if (!path) return;
      const previous = getActiveModelOfRecord();
      const previousOption = [...modelSel.options].find((option) =>
        (previous.path && option.dataset.path === previous.path) || (previous.id && option.value === previous.id));
      const previousValue = modelSel.dataset.committedValue || (previousOption ? previousOption.value : '');
      const option = modelSel.selectedOptions && modelSel.selectedOptions[0];
      const record = {
        kind: 'local', id: selectedModelId(), label: option ? option.textContent : selectedModelId(), path,
        provider: '', contextLength: num(uiPref('calcContext', 32768), 32768), source: 'switch',
      };
      const result = await requestChatModelSwitch({
        target: record,
        previous,
        persistModel: async () => {
          const view = obj(await api.post('/api/engine/config', { set: { model_path: path } }));
          if (!view || view.ok === false) throw new Error(hostError(view, 'the host refused the model choice'));
          return view;
        },
        onCommitted: async (committedRecord, { persisted }) => {
          setActiveModelSource('switch', committedRecord);
          modelSel.dataset.committedValue = modelSel.value;
          if (persisted && typeof persisted === 'object') setLaunchCfg({ ...(launchCfg || {}), ...persisted, modelPath: committedRecord.path });
          syncCalcFromSetup();
          void hydrateModelPreset(String(committedRecord.id || ''));
          try { window.dispatchEvent(new CustomEvent('unstrata-engine-packs-changed')); } catch { /* courtesy */ }
          void refreshPresetIndicator();
        },
        restoreUI: () => {
          modelSel.value = previousValue;
          if (calcSel) calcSel.value = previousCalcValue;
          modelSel.title = 'Switch cancelled; the previous selection was kept.';
        },
      });
      if (!result.ok) modelSel.title = result.error || 'The model switch was cancelled; the previous selection was kept.';
    })();
  });
  /* The Hugging Face wall lives in the Manage models sheet now, not on the page: the main screen
     carries the door that opens it, and the sheet keeps the downloader, the quick chips and the
     download progress in one place. */
  const manage = el('button', 'st-btn model-setup__manage', { type: 'button', text: 'Manage models', 'aria-label': 'Manage models - download weights and folders' });
  manage.addEventListener('click', () => setManageOpen(true));
  pickRow.append(modelSel, manage);
  setup.append(pickRow);
  setup.append(el('div', 'model-setup__state xs muted', { role: 'status', text: 'waiting for the host' }));
  /* The PLE warning before the click: the census scans every header anyway, and a weights file that
     declares per-layer embeddings but carries no per_layer_token_embd tensor is an incomplete or
     mis-merged export the raise would refuse. The verdict rides the census answer (pleWarning) and
     is painted here, so the person reads it BEFORE pressing Load model instead of after the refusal. */
  setup.append(el('div', 'model-setup__ple-warning xs', { role: 'status', hidden: 'true' }));
  /* The invitation for an empty disk: a welcoming line and the three ways in - the Hugging Face
     sheet, the local GGUF folder bar, and the external API card - so a person who just installed the
     app lands on the next step instead of a dead selector. Every door is an existing door on this
     screen; the invitation only offers them where they already live. */
  const invite = el('div', 'model-setup__invite xs', { role: 'status', hidden: 'true' });
  invite.append(el('span', 'model-setup__invite__words', {
    text: 'No weights on this disk yet. Pick a way in: download one, point at a folder that already holds GGUF files, or connect an external API model.',
  }));
  const inviteGo = el('button', 'st-btn model-setup__invite-go', { type: 'button', text: 'Get a model from Hugging Face' });
  inviteGo.addEventListener('click', () => setManageOpen(true));
  const inviteLocal = el('button', 'st-btn model-setup__invite-go', { type: 'button', text: 'Add a local GGUF folder' });
  inviteLocal.addEventListener('click', () => {
    const toggle = document.querySelector('.model-scanbar__toggle');
    if (toggle) toggle.click();
  });
  const inviteApi = el('button', 'st-btn model-setup__invite-go', { type: 'button', text: 'Connect an API model' });
  inviteApi.addEventListener('click', () => {
    const body = document.querySelector('.model-api__body');
    const toggle = document.querySelector('.model-api__toggle');
    if (toggle && body && body.hidden) toggle.click();
  });
  /* The words sit over the doors, never beside them: a narrow column beside three buttons read as
     a squeezed paragraph, and the line is the welcome the clean-PC state owes the person. */
  const inviteDoors = el('div', 'model-setup__invite__doors');
  inviteDoors.append(inviteGo, inviteLocal, inviteApi);
  invite.append(inviteDoors);
  setup.append(invite);
  setup.append(el('div', 'model-setup__facts', { role: 'group', 'aria-label': 'What the engine holds' }));
  /* Night Stage B: the per-model preset row. The shelf already stores one preset per model - the run
     drawer's silent saves write it - but nothing on this screen named it, so a person could not tell
     whether a model carried asks of its own. The indicator names what the shelf holds for the
     selected model; Save stores the window's current run asks; Reset stores the window defaults.
     Both doors ride /api/models/preset/save, the same door the silent saves ride, so nothing here
     is a fake control and nothing invents an endpoint. */
  /* Night Stage D: the row stacks - title and description on top, the indicator and its two doors
     beneath at full width. Beside a narrow column the control row starved the text column and the
     description wrapped one letter per line at 960px. */
  const presetRow = el('div', 'st-set-row st-set-row--stack model-setup__preset-row');
  const presetText = el('div', 'st-set-row__text');
  presetText.append(
    el('div', 'st-set-row__title', { text: 'Model preset' }),
    el('div', 'st-set-row__desc xs muted', { text: 'The run asks saved for the selected model; raising the model restores them.', 'data-testid': 'model-preset-desc' }),
  );
  const presetIndicator = el('span', 'model-setup__preset-indicator xs muted', {
    text: '', 'data-testid': 'model-preset-indicator', role: 'status',
  });
  const presetSave = el('button', 'st-btn', { type: 'button', text: 'Save', 'aria-label': 'Save the current run asks as this model preset', 'data-testid': 'model-preset-save' });
  const presetReset = el('button', 'st-btn', { type: 'button', text: 'Reset to defaults', 'aria-label': 'Save the window defaults as this model preset', 'data-testid': 'model-preset-reset' });
  const presetControls = el('div', 'model-setup__preset-controls');
  presetControls.append(presetIndicator, presetSave, presetReset);
  presetRow.append(presetText, presetControls);
  setup.append(presetRow);
  const refreshPresetIndicator = async () => {
    const id = selectedModelId();
    if (!id) { presetIndicator.textContent = 'No model selected'; return; }
    const answer = obj(await api.get(`/api/models/preset/${encodeURIComponent(id)}`).catch(() => null));
    const set = obj(answer.set);
    if (Object.keys(set).length > 0) {
      presetIndicator.textContent = `Saved: temp ${num(set.temperature, 0.35)}, top_k ${num(set.top_k, 20)}`;
    } else {
      presetIndicator.textContent = 'No preset saved for this model';
    }
  };
  const writePreset = async (set) => {
    const id = selectedModelId();
    if (!id) { presetIndicator.textContent = 'No model selected'; return; }
    const answer = obj(await api.post('/api/models/preset/save', { model: id, set }).catch(() => null));
    presetIndicator.textContent = !answer || answer.ok !== true
      ? hostError(answer, 'the host refused the preset')
      : 'Saved - the next raise of this model restores it';
    void refreshPresetIndicator();
  };
  presetSave.addEventListener('click', () => { void writePreset(presetWireSet(inspector)); });
  presetReset.addEventListener('click', () => { void writePreset(presetWireSet(DEFAULTS)); });

  const grid = el('div', 'model-setup__grid');
  /* Conversation context: the six window shapes a person actually picks, in the plain words the
     reference draws. The select mirrors the calculator's numeric field, so both always price the
     same window. */
  const ctxField = el('label', 'model-setup__field');
  ctxField.append(el('span', 'model-setup__label xs muted', { text: 'Conversation context' }));
  const ctxRow = el('div', 'model-setup__ctx-row');
  const ctxSel = el('select', 'unstrata-run__select model-setup__context', { 'aria-label': 'Conversation context length' });
  /* HOTFIX: the 1M preset (1048576 tokens, the planner's own ceiling) joins the ladder. The label
     reads `1M` - formatTokenCount prints 1048576 as "1M" everywhere else in the shell, so the
     preset and the context bar never disagree about the same number. */
  for (const [value, label] of [
    [8192, '8K'], [16384, '16K'], [32768, '32K'], [65536, '64K'], [131072, '131K'], [262144, '262K'], [1048576, '1M'],
  ]) {
    ctxSel.append(el('option', '', { value: String(value), text: label }));
  }
  /* Block 2: arbitrary custom context entry alongside the six presets. The number is the person's own
     token count (512 to 1048576, the planner's own band); it lands in the same `calcContext` pref the
     calculator reads, prices through the same dry-run door, and rides the launch argv. A value that is
     not one of the six presets simply leaves the select on its nearest preset while the number stays
     the true window - the two always price the same shape. */
  const ctxNum = el('input', 'st-field model-setup__context-num', {
    type: 'number', min: '512', max: '1048576', step: '512',
    'aria-label': 'Custom context length in tokens',
    title: 'Arbitrary context window in tokens',
  });
  const clampCtx = (v) => Math.max(512, Math.min(1048576, Math.round(num(v, 32768))));
  const CTX_PRESETS = [8192, 16384, 32768, 65536, 131072, 262144, 1048576];
  /* A custom number that is not one of the presets seats the select on the largest preset at or
     below it, so the select always shows a real option while the number keeps the true window. */
  const nearestPreset = (v) => {
    if (CTX_PRESETS.includes(v)) return v;
    let seat = CTX_PRESETS[0];
    for (const preset of CTX_PRESETS) if (preset <= v) seat = preset;
    return seat;
  };
  const initialCtx = clampCtx(uiPref('calcContext', 32768));
  ctxNum.value = String(initialCtx);
  ctxSel.value = String(nearestPreset(initialCtx));
  ctxSel.addEventListener('change', () => {
    const v = num(ctxSel.value, 32768);
    ctxNum.value = String(v);
    const calcContext = document.querySelector('.model-calc__context');
    if (calcContext) calcContext.value = String(v);
    void persistWindowPref('calcContext', v);
    void queryCalc();
    void paintModelSentence();
  });
  ctxNum.addEventListener('change', () => {
    const v = clampCtx(ctxNum.value);
    ctxNum.value = String(v);
    ctxSel.value = String(nearestPreset(v));
    const calcContext = document.querySelector('.model-calc__context');
    if (calcContext) calcContext.value = String(v);
    void persistWindowPref('calcContext', v);
    void queryCalc();
    void paintModelSentence();
  });
  ctxRow.append(ctxSel, ctxNum);
  ctxField.append(ctxRow);
  /* Computer use: one segmented toggle, two words. It rides the same launch budget the calculator
     prices (the mode field the host's dry run reads). */
  const modeField = el('div', 'model-setup__field');
  modeField.append(el('span', 'model-setup__label xs muted', { text: 'Computer use' }));
  const seg = el('div', 'model-setup__seg', { role: 'group', 'aria-label': 'Computer use mode' });
  for (const [value, label, title] of [
    ['save_work', 'Save more for my work', 'Keeps the OS reserve whole in the real launch budget'],
    ['full_performance', 'Full performance', 'Releases the smaller OS reserve in the real launch budget'],
  ]) {
    const pill = el('button', 'model-setup__seg-btn', { type: 'button', text: label, title, 'aria-pressed': uiPref('computerUseMode', 'save_work') === value ? 'true' : 'false' });
    pill.dataset.mode = value;
    pill.addEventListener('click', () => {
      for (const other of seg.querySelectorAll('.model-setup__seg-btn')) {
        other.setAttribute('aria-pressed', other === pill ? 'true' : 'false');
      }
      void persistWindowPref('computerUseMode', value);
      void queryCalc();
      void paintModelSentence();
    });
    seg.append(pill);
  }
  modeField.append(seg);
  /* Reasoning: renamed from "Thinking" in Stage 5C. The levels this select offers are the ones the
     SELECTED model's own header declares (POST /api/engine/model-profile answers thinkingKind and
     thinkingLevels); a model that supports no reasoning shows Off only, and no level the model
     cannot run is ever offered. The stored value stays the run store's single copy, so this select
     and the run drawer can never disagree. */
  const thinkField = el('label', 'model-setup__field');
  thinkField.append(el('span', 'model-setup__label xs muted', { text: 'Reasoning' }));
  const thinkSel = el('select', 'unstrata-run__select model-setup__thinking', { 'aria-label': 'Reasoning level' });
  for (const level of ['off', 'auto']) {
    thinkSel.append(el('option', '', { value: level, text: level === 'off' ? 'Off' : 'Auto' }));
  }
  thinkSel.value = str(inspector.thinking) || 'auto';
  thinkSel.addEventListener('change', () => {
    inspector.thinking = thinkSel.value;
    void writeInspector(inspector);
  });
  thinkField.append(thinkSel);
  thinkField.title = 'The levels this model supports, read from its own header';
  /* Read pictures: one toggle that wires the projector decision. On, the price rides with the
     projector held off the card (--no-mmproj-offload), exactly the shape the vision preset sets.
     UI Overhaul 1: the one .st-switch component every other toggle in the window shares - the
     monochrome track, the knob that travels, and the pressed state carried by aria-pressed. */
  const visionField = el('label', 'model-setup__field model-setup__field--switch');
  const visionBox = el('button', 'st-switch', {
    type: 'button',
    'data-testid': 'model-read-pictures',
    'aria-pressed': uiPref('readPictures', false) === true ? 'true' : 'false',
    'aria-label': 'Read pictures',
  });
  visionBox.addEventListener('click', () => {
    const on = visionBox.getAttribute('aria-pressed') !== 'true';
    visionBox.setAttribute('aria-pressed', on ? 'true' : 'false');
    void persistWindowPref('readPictures', on);
    void queryCalc();
    void paintModelSentence();
  });
  visionField.append(visionBox, el('span', 'xs', { text: 'Read pictures' }));
  /* Stage 5A: the auto-load switch. Off by default, exactly as the law says: the service comes up
     to standby and a person presses Load model. On, the next startup pages the selected weights in
     - but only when the selected file is really on disk; the ghost purge at boot clears any
     reference the disk does not back, so this switch can never ask for a dead path. The switch
     reads and writes the host's own `autoLoad` key through the one config door, and a refused
     write leaves it where it was. */
  const autoField = el('label', 'model-setup__field model-setup__field--switch');
  const autoBox = el('button', 'st-switch', {
    type: 'button',
    'data-testid': 'model-autoload',
    'aria-pressed': 'false',
    'aria-label': 'Auto-load selected model on startup',
  });
  autoBox.addEventListener('click', () => {
    const want = autoBox.getAttribute('aria-pressed') !== 'true';
    autoBox.disabled = true;
    api
      .post('/api/engine/config', { set: { autoLoad: want } })
      .then((view) => {
        // The door answers with the whole launch view: keep this screen's copy of the config in
        // step, so the next repaint paints the switch the person just pressed instead of a stale
        // read of it flipping back under their finger.
        autoBox.setAttribute('aria-pressed', want ? 'true' : 'false');
        if (view && typeof view === 'object') setLaunchCfg(view);
      })
      .catch(() => {
        /* A refusal leaves the switch where it was. */
      })
      .finally(() => { autoBox.disabled = false; });
  });
  autoField.append(autoBox, el('span', 'xs', { text: 'Auto-load selected model on startup' }));
  /* Loop (2 steps): one clean Off/On door over the host's own loop-pass preference. On stores
     preferredLoopPasses = 2, Off stores 0 (the engine default). The smart matcher resolves the
     effective value per model, so the switch never offers passes a model cannot run. */
  const loopField = el('label', 'model-setup__field');
  /* Stage 9: hidden from the first frame. The door only earns its place once the selected model's
     own header declares a loop span (paintLoopDoorVisibility shows it); starting visible made it
     flash on every open before the first profile answer landed. */
  loopField.hidden = true;
  loopField.append(el('span', 'model-setup__label xs muted', { text: 'Loop (2 steps)' }));
  const loopSel = el('select', 'unstrata-run__select model-setup__loop', { 'aria-label': 'Loop passes' });
  loopSel.append(el('option', '', { value: 'off', text: 'Off' }));
  loopSel.append(el('option', '', { value: 'on', text: 'On' }));
  loopSel.value = num(uiPref('preferredLoopPasses', 0)) > 0 ? 'on' : 'off';
  loopSel.addEventListener('change', () => {
    void writeUiPref('preferredLoopPasses', loopSel.value === 'on' ? 2 : 0);
  });
  loopField.append(loopSel);
  loopField.title = 'Ask the engine for two loop passes; Off keeps the engine default';
  grid.append(ctxField, modeField, thinkField, visionField, autoField, loopField);
  setup.append(grid);

  /* The single large primary button: one door whose word changes with the machine's state -
     Install llama.cpp when no engine channel is on disk, Load model when the weights are down,
     Unload when they are in. The progress bar under it carries the install percent. */
  const primary = el('button', 'st-btn st-btn--primary model-primary', { type: 'button', text: 'Load model' });
  primary.dataset.mode = 'load';
  primary.addEventListener('click', () => void onPrimaryAction(primary));
  const pbar = el('div', 'model-primary__bar', { role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': '0', 'aria-label': 'Install progress', hidden: 'true' });
  pbar.append(el('span', 'model-primary__bar__fill'));
  /* The exact error line: a failed install restores the button AND prints the host's own reason
     beneath it, so nothing is ever lost behind a generic "failed" word. */
  const perr = el('div', 'model-primary__error xs', { role: 'status', hidden: 'true' });
  /* Stage 5C: the primary button is a compact right-aligned action at the foot of the card, not a
     full-width slab. The footer row keeps the button, its progress bar and its error line together
     and pins the button to the bottom-right of Model setup at crisp desktop proportions. */
  const primaryFoot = el('div', 'model-primary-foot');
  primaryFoot.append(primary, pbar, perr);
  setup.append(primaryFoot);
  left.append(setup);

  /* Stage 3B: the live budget calculator. Every number below comes from the host's own dry-run door
     (POST /api/engine/moe-plan with a named window shape) priced against this machine's real VRAM
     and free RAM - nothing is estimated in this layer. The four presets are one-click window
     shapes; the numbers they land on adapt to the hardware the host reports, and the readout always
     says which shape produced it. */
  const calc = el('div', 'st-card model-calc');
  calc.append(el('h3', 'model-calc__title', { text: 'Budget Calculator' }));
  const calcControls = el('div', 'model-calc__controls');
  const calcModel = el('select', 'unstrata-run__select model-calc__model', { 'aria-label': 'Model to price' });
  calcModel.addEventListener('change', () => { syncSetupFromCalc(); });
  /* Stage 5C: this calculator picker is the SECOND model picker - it duplicates the Model setup
     card's `.model-setup__model`, and the two are kept in step by syncCalcFromSetup /
     syncSetupFromCalc. Inside the Expert settings drawer it read as a stray duplicate dropdown, so
     it is kept mounted (queryCalc and refreshCalcModels still drive and read it) but hidden from
     the visible surface: the Model setup picker is the one the person sees and uses. */
  calcModel.hidden = true;
  const calcContext = el('input', 'st-field model-calc__context', {
    type: 'number', min: '512', max: '1048576', step: '512', value: String(num(uiPref('calcContext', 32768))),
    'aria-label': 'Context length in tokens',
  });
  /* The window, the KV format and the computer-use mode are the person's own asks: they land in
     data\ui_prefs.json the moment they move, so a restart, a second window or a wiped cache prices
     the same shape this window was left at - no per-chat rules, nothing to re-pick. */
  calcContext.addEventListener('change', () => {
    const window_ = Math.max(512, Math.min(1048576, finite(calcContext.value, 32768)));
    calcContext.value = String(window_);
    const setupCtx = document.querySelector('.model-setup__context');
    if (setupCtx) setupCtx.value = String(window_);
    void persistWindowPref('calcContext', window_);
    void queryCalc();
    void paintModelSentence();
  });
  const calcKv = el('select', 'unstrata-run__select model-calc__kv', { 'aria-label': 'KV cache quantization' });
  for (const [value, label] of [['f16', 'KV f16'], ['q8_0', 'KV q8_0'], ['q4_0', 'KV q4_0']]) {
    calcKv.append(el('option', '', { value, text: label }));
  }
  calcKv.value = ['f16', 'q8_0', 'q4_0'].includes(str(uiPref('calcKv', 'q8_0'))) ? str(uiPref('calcKv', 'q8_0')) : 'q8_0';
  calcKv.addEventListener('change', () => {
    void persistWindowPref('calcKv', calcKv.value);
    void queryCalc();
    void paintModelSentence();
  });
  /* HOTFIX: the Expert accordion carried TWO KV cache rows - the calculator's own select and the
     dedicated "KV cache quant" field below it. The dedicated field is the one clean row (it opens
     with Auto and keeps the calculator's hidden select in step), so the calculator's copy stays
     mounted - queryCalc and Save & Apply still read it - but leaves the visible surface. */
  calcKv.hidden = true;
  /* Block 3: the calculator's Computer-use select and the two Vision toggles are gone - they were the
     second copy of controls the Model setup card above already owns in one place (the computer-use
     segment and the "Read pictures" switch). The dry run reads those choices from the host preference
     file now, so one control decides and the calculator prices from it. What stays in the calculator
     is the window shape it is for: the hidden model picker, the context number and the KV quant. */
  calcControls.append(calcModel, calcContext, calcKv);
  calc.append(calcControls);
  const calcPresets = el('div', 'model-calc__presets');
  for (const [label, title] of [
    ['Auto Optimal', 'The window shape this machine can serve whole, priced by the host'],
    ['Max Context (131K-262K)', 'The longest window the hardware class supports, KV squeezed to q4_0'],
    ['Hybrid VRAM + RAM', 'A wide window with the KV at q4_0 so weights and cache share the machine'],
    ['Vision + Text (--no-mmproj-offload)', 'Picture reading with the projector held in system RAM'],
  ]) {
    const chip = el('button', 'st-btn model-calc__preset', { type: 'button', text: label, title });
    chip.dataset.preset = label;
    chip.addEventListener('click', () => void applyCalcPreset(label));
    calcPresets.append(chip);
  }
  calc.append(calcPresets);
  const calcAsk = el('button', 'st-btn model-calc__ask', { type: 'button', text: 'Price it' });
  calcAsk.addEventListener('click', () => void queryCalc());
  calc.append(calcAsk);
  /* Block 2: the one-click Apply and Reload for the memory-allocation parameters. Context size, the KV
     cache quant and the vision projector are NOT per-request asks - they price the launch itself, so a
     change rides the next raise, not the next message. This button writes them to the launch config and
     restarts the engine in one press, so a person who just moved the window never has to hunt for a
     second door. The per-request asks (temperature, top-k/p, penalties, reasoning level) stay live: they
     ride every chat envelope and need no reload at all. */
  const calcApply = el('button', 'st-btn model-calc__apply', {
    type: 'button',
    text: 'Save & Apply',
    title: 'Write the context, KV cache and vision choices to the launch config and restart the engine on them',
  });
  calcApply.addEventListener('click', async () => {
    calcApply.disabled = true;
    const ctxBox = document.querySelector('.model-calc__context') || document.querySelector('.model-setup__context-num');
    const kvBox = document.querySelector('.model-calc__kv');
    const ctx = Math.max(512, Math.min(1048576, Math.round(num(ctxBox && ctxBox.value, 32768))));
    const kv = str((kvBox && kvBox.value) || 'f16');
    const set = { ctx_size: ctx };
    // The calculator's KV word is a llama.cpp cache type; it prices both sides unless the engine's own
    // page says otherwise, and the host validates it against that page before it writes.
    if (kv === 'f16' || kv === 'q8_0' || kv === 'q4_0') {
      set.cache_type_k = kv;
      set.cache_type_v = kv;
    }
    // Block 3: the vision choice is the Model setup card's "Read pictures" switch now; the calculator's
    // duplicate toggle is gone, so the launch write reads the one preference.
    set.no_mmproj_offload = uiPref('readPictures', false) === true;
    // Perf Tier 1: the speculative, load-mode, fit and MoE choices ride the same press, so one
    // Save & Apply carries the whole launch shape. A field the screen does not carry is simply
    // absent, and the host validates every key before it writes.
    const specSel = document.querySelector('[data-testid="model-expert-spec-mode"]');
    const draftSel = document.querySelector('[data-testid="model-expert-draft-n"]');
    const loadSel = document.querySelector('[data-testid="model-expert-load-mode"]');
    const lazySel = document.querySelector('[data-testid="model-expert-lazy-mode"]');
    const fitSel = document.querySelector('[data-testid="model-expert-fit"]');
    if (specSel) set.spec_mode = str(specSel.value) || 'off';
    if ((set.spec_mode === 'mtp' || set.spec_mode === 'mtp+ngram-mod') && draftSel) {
      const n = Number(draftSel.value);
      if (Number.isFinite(n) && n >= 1 && n <= 6) set.spec_draft_n_max = Math.floor(n);
    }
    if (loadSel) set.load_mode = str(loadSel.value) || 'auto';
    if (lazySel) set.lazy_mode = str(lazySel.value) || 'auto';
    if (fitSel) {
      const f = str(fitSel.value);
      set.fit = f === 'on' ? true : f === 'off' ? false : 'auto';
    }
    const moeCpuBox = document.querySelector('[data-testid="model-expert-n-cpu-moe"]');
    const moeCacheBox = document.querySelector('[data-testid="model-expert-moe-cache-mib"]');
    const moeShareBox = document.querySelector('[data-testid="model-expert-moe-cpu-share"]');
    if (moeCpuBox && str(moeCpuBox.value).trim() !== '') {
      const n = Number(str(moeCpuBox.value).trim());
      if (Number.isFinite(n) && n >= 0 && n <= 1024) set.n_cpu_moe = Math.floor(n);
    }
    if (moeCacheBox && str(moeCacheBox.value).trim() !== '') {
      const n = Number(str(moeCacheBox.value).trim());
      if (Number.isFinite(n) && n >= 0 && n <= 65536) set.moe_cache_mib = Math.floor(n);
    }
    if (moeShareBox && str(moeShareBox.value).trim() !== '') {
      const n = Number(str(moeShareBox.value).trim());
      if (Number.isFinite(n) && n >= 0 && n <= 1) set.moe_cache_cpu_share = n;
    }
    try {
      const wrote = obj(await api.post('/api/engine/config', { set }));
      const readout = calc.querySelector('.model-calc__readout');
      if (wrote && wrote.ok === false) {
        calcApply.disabled = false;
        if (readout) readout.textContent = str(wrote.note) || str(wrote.error) || 'The host refused the launch change.';
        return;
      }
      await api.post('/api/engine/restart', {});
      if (readout) readout.textContent = 'Applied the launch change; the engine is restarting on the new window, KV cache and vision choice.';
    } catch {
      // A host that does not answer simply keeps the old launch; the button is live again either way.
    }
    calcApply.disabled = false;
  });
  calc.append(calcApply);
  calc.append(el('div', 'model-calc__readout', { role: 'status', text: 'pick a model and press Price it - the numbers come from the host dry run' }));
  /* The calculator card is no longer a card of its own on the primary surface: the top two columns
     carry the selection and the live VRAM/RAM calculation (the "This computer" sentence), so the
     duplicate lower card folds into the Expert settings accordion below, beside the KV and manual
     controls it once duplicated. It stays mounted, so every painter and test that reads
     `.model-calc` still finds it - only the visible surface changed. */

  /* ----- left column, last card: the Expert settings accordion, collapsed by default -----
     The engine card (./src/inspector.js) anchors into the slot below it: the channel routing, the
     port, the Restart and Reset doors all live in that card, so the accordion simply folds the
     whole engine shelf away for the people who never open it. The KV quant and the manual flags
     ride above the slot; both write the host's own doors. */
  const expert = el('div', 'st-card model-expert');
  const expertToggle = el('button', 'model-expert__toggle', { type: 'button', 'aria-expanded': 'false' });
  expertToggle.append(el('span', 'model-expert__toggle-label', { text: 'Expert settings' }));
  /* The collapse affordance is a crisp chevron that turns with the accordion, not a + / - glyph. */
  const expertChevron = uiIcon('chevron', 14);
  expertChevron.classList.add('model-expert__caret', 'model-caret-svg');
  expertChevron.setAttribute('aria-hidden', 'true');
  expertToggle.append(expertChevron);
  const expertBody = el('div', 'model-expert__body', { hidden: 'true' });
  expertToggle.addEventListener('click', () => {
    const open = expertBody.hidden === true;
    expertBody.hidden = !open;
    expertToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
  });
  const kvField = el('label', 'model-expert__field');
  kvField.append(el('span', 'model-expert__label xs muted', { text: 'KV cache quant' }));
  const kvSel = el('select', 'unstrata-run__select model-expert__kv', { 'aria-label': 'KV cache quantization (expert)' });
  /* Stage 5C: the expert KV ladder opens with Auto - the host picks the cache format from the card
     and the window - then the three explicit formats. Auto is the honest default; the price preview
     reads it as f16, the same baseline the host's dry run charges when no format is named. */
  for (const [value, label] of [['auto', 'Auto'], ['f16', 'f16'], ['q8_0', 'q8_0'], ['q4_0', 'q4_0']]) {
    kvSel.append(el('option', '', { value, text: label }));
  }
  kvSel.value = 'auto';
  kvSel.addEventListener('change', () => {
    const calcKvBox = document.querySelector('.model-calc__kv');
    // The calculator's preview ladder has no Auto row; Auto prices at the f16 baseline, the same
    // default the host's dry run charges, so the preview never disagrees with the launch.
    if (calcKvBox) calcKvBox.value = kvSel.value === 'auto' ? 'f16' : kvSel.value;
    void queryCalc();
    void paintModelSentence();
  });
  kvField.append(kvSel);
  /* Perf Tier 1: the honest KV sentence. The measured CPU sweep (2026-12-17) shows quantized V
     costing up to 12% decode and quantized K costing prefill - KV quantization is a capacity
     trade, never a speed win - and the hybrid Qwen4 caches KV only on its full-attention layers,
     so f16 stays the honest default at the production window. */
  kvField.append(el('div', 'model-expert__kv-hint xs muted', {
    text: 'f16 maximizes decode speed; quantized KV trades speed for memory. The hybrid Qwen4 keeps minimal KV at 32K, so f16 is the honest default there.',
  }));
  /* Stage 9.9: the prefill scheduling pair and the batch-thread count. The host's safe defaults
     (-b 2048, -ub 1024, -tb scaled to the logical width) ride when these fields stay empty; a
     number the person types rides the next engine start instead, through the same config door the
     manual flags use. Empty means Auto, exactly like the rest of the advanced parameters. */
  /* UI Overhaul 2: the three scheduling numbers each wear their own name on a clean two-column row -
     label and one-line description left, the number field right. Three unlabeled Auto boxes side by
     side read as one mystery field; the old combined label made every box guess which number it was. */
  const prefillField = el('div', 'model-expert__field model-expert__prefill');
  const prefillInputs = {};
  for (const [key, label, desc] of [
    ['batch_size', 'Batch size', 'Tokens submitted in one prefill batch; empty means Auto.'],
    ['ubatch_size', 'Ubatch size', 'Micro-batch the scheduler splits each batch into; empty means Auto.'],
    ['threads_batch', 'Batch threads', 'Threads each batch spreads over; empty means Auto.'],
  ]) {
    const box = el('input', 'st-field model-expert__prefill-input', {
      type: 'number', min: '1', step: '1', spellcheck: 'false',
      'data-testid': `model-prefill-${key.replace('_', '-')}`,
      'aria-label': label,
      placeholder: 'Auto',
    });
    prefillInputs[key] = box;
    const row = el('div', 'st-set-row model-expert__prefill-row');
    const text = el('div', 'st-set-row__text');
    text.append(
      el('div', 'st-set-row__title', { text: label }),
      el('div', 'st-set-row__desc xs muted', { text: desc }),
    );
    const slot = el('div', 'st-set-row__control');
    slot.append(box);
    row.append(text, slot);
    prefillField.append(row);
  }
  const prefillNote = el('div', 'model-expert__note xs muted', { role: 'status', text: '' });
  const prefillApply = el('button', 'st-btn model-expert__apply', { type: 'button', text: 'Apply prefill' });
  prefillApply.addEventListener('click', () => void applyPrefill(prefillInputs, prefillNote));
  /* The stored numbers paint in once the launch view arrives, so the fields never claim a value
     the host did not confirm. */
  for (const key of Object.keys(prefillInputs)) {
    const stored = num(obj(launchCfg)[key === 'batch_size' ? 'batchSize' : key === 'ubatch_size' ? 'ubatchSize' : 'threadsBatch'], NaN);
    if (Number.isFinite(stored)) prefillInputs[key].value = String(stored);
  }
  prefillField.append(prefillApply, prefillNote);
  /* Perf Tier 1 (2026-12-17): the speculative decoding, load-mode, fit and MoE-cache rows. Each
     one writes the clean-shape config key the planner already reads, so the Apply doors below are
     the same config writer every field here uses, and the values persist across cold restarts.
     The capability facts come from the selected model's own header (POST /api/engine/model-profile
     answers has_mtp and moe): the MTP options disable on a headless model and the MoE trio hides
     on a dense one, so no control ever promises what the weights cannot serve. */
  const expertRow = (key, label, desc) => {
    const row = el('div', 'st-set-row model-expert__row');
    row.dataset.expertRow = key;
    const text = el('div', 'st-set-row__text');
    text.append(
      el('div', 'st-set-row__title', { text: label }),
      el('div', 'st-set-row__desc xs muted', { text: desc }),
    );
    const slot = el('div', 'st-set-row__control');
    row.append(text, slot);
    return { row, text, slot };
  };
  // The speculative row: the mode select, the draft-width stepper beside it (shown only while an
  // MTP mode runs, which also pins the single slot), and the capability hint line.
  const spec = expertRow('spec', 'Speculative decoding', 'Draft tokens with the model\'s own MTP heads, the zero-VRAM ngram lookup, or the verified pair. An MTP mode runs the single slot.');
  const specSel = el('select', 'unstrata-run__select', { 'aria-label': 'Speculative decoding mode', 'data-testid': 'model-expert-spec-mode' });
  specSel.dataset.expertSelect = 'spec';
  for (const [value, label] of [
    ['off', 'Off'],
    ['mtp', 'MTP (built-in)'],
    ['ngram-mod', 'ngram-mod (coding)'],
    ['mtp+ngram-mod', 'MTP + ngram-mod'],
  ]) {
    specSel.append(el('option', '', { value, text: label }));
  }
  specSel.value = 'off';
  const draftBox = el('div', 'model-expert__draft');
  const draftSel = el('select', 'unstrata-run__select', { 'aria-label': 'Draft tokens', 'data-testid': 'model-expert-draft-n' });
  for (let n = 1; n <= 6; n += 1) draftSel.append(el('option', '', { value: String(n), text: String(n) }));
  draftSel.value = '2';
  draftBox.append(el('span', 'xs muted', { text: 'Draft tokens' }), draftSel);
  draftBox.hidden = true;
  spec.text.append(el('div', 'model-expert__spec-hint xs muted', { role: 'status', text: '' }));
  spec.slot.append(specSel, draftBox);
  specSel.addEventListener('change', () => {
    draftBox.hidden = !(specSel.value === 'mtp' || specSel.value === 'mtp+ngram-mod');
  });
  // The load-mode and lazy-mode pair: the retired --no-mmap pin's modern successor beside the
  // PLE-table reading word. Lazy reading needs a mapping load; the planner folds an auto `on`
  // under a non-mapping mode, and an explicit `on` rides with the verified note.
  const load = expertRow('load', 'Load mode & lazy tables', 'How the weights are read: mlock pins them in RAM, none reads them whole, mmap maps them. Lazy mode reads big PLE tables from disk on demand and needs a mapping load.');
  const loadSel = el('select', 'unstrata-run__select', { 'aria-label': 'Load mode', 'data-testid': 'model-expert-load-mode' });
  for (const [value, label] of [
    ['auto', 'Auto'],
    ['mmap', 'mmap'],
    ['none', 'none'],
    ['mlock', 'mlock (pin RAM)'],
    ['mmap+mlock', 'mmap+mlock'],
    ['dio', 'dio'],
  ]) {
    loadSel.append(el('option', '', { value, text: label }));
  }
  loadSel.value = 'auto';
  const lazySel = el('select', 'unstrata-run__select', { 'aria-label': 'Lazy mode', 'data-testid': 'model-expert-lazy-mode' });
  for (const [value, label] of [['auto', 'Lazy: Auto'], ['on', 'Lazy: on'], ['off', 'Lazy: off']]) {
    lazySel.append(el('option', '', { value, text: label }));
  }
  lazySel.value = 'auto';
  const loadPair = el('div', 'model-expert__pair');
  loadPair.append(loadSel, lazySel);
  load.slot.append(loadPair);
  // The fit row: Off keeps the context size the person set instead of letting the server shrink it.
  const fit = expertRow('fit', 'Fit mode', 'Off keeps the context size you set; Auto lets the server adjust the split to the card. The planner still leads on evidence when this stays Auto.');
  const fitSel = el('select', 'unstrata-run__select', { 'aria-label': 'Fit mode', 'data-testid': 'model-expert-fit' });
  for (const [value, label] of [['auto', 'Auto'], ['on', 'On'], ['off', 'Off']]) {
    fitSel.append(el('option', '', { value, text: label }));
  }
  fitSel.value = 'auto';
  fit.slot.append(fitSel);
  // The MoE trio: the routed-expert layers kept in RAM, their GPU cache size, and the share of
  // cache misses the CPU computes instead of waiting for an upload.
  const moe = expertRow('moe', 'MoE cache & offload', 'Routed expert layers kept in RAM, their GPU cache in MiB, and the share of misses the CPU computes. Hidden for a dense model.');
  const moeCpuBox = el('input', 'st-field', {
    type: 'number', min: '0', max: '1024', step: '1', spellcheck: 'false',
    placeholder: 'Auto', 'aria-label': 'MoE CPU layers', 'data-testid': 'model-expert-n-cpu-moe',
  });
  const moeCacheBox = el('input', 'st-field', {
    type: 'number', min: '0', max: '65536', step: '64', spellcheck: 'false',
    placeholder: 'Auto', 'aria-label': 'MoE GPU cache MiB', 'data-testid': 'model-expert-moe-cache-mib',
  });
  const moeShareBox = el('input', 'st-field', {
    type: 'number', min: '0', max: '1', step: '0.05', spellcheck: 'false',
    placeholder: 'Auto', 'aria-label': 'MoE CPU share', 'data-testid': 'model-expert-moe-cpu-share',
  });
  const moeTrio = el('div', 'model-expert__trio');
  moeTrio.append(moeCpuBox, moeCacheBox, moeShareBox);
  moe.slot.append(moeTrio);
  const specApply = el('button', 'st-btn model-expert__apply', { type: 'button', text: 'Apply spec & loading', 'data-testid': 'model-expert-apply-spec' });
  const specLoadNote = el('div', 'model-expert__note xs muted', { role: 'status', text: '' });
  specApply.addEventListener('click', () => void applySpecLoading(specSel, draftSel, loadSel, lazySel, fitSel, specLoadNote));
  const moeApply = el('button', 'st-btn model-expert__apply', { type: 'button', text: 'Apply MoE cache', 'data-testid': 'model-expert-apply-moe' });
  const moeNote = el('div', 'model-expert__note xs muted', { role: 'status', text: '' });
  moeApply.addEventListener('click', () => void applyMoeCache(moeCpuBox, moeCacheBox, moeShareBox, moeNote));
  // Every control carries a live listener of its own: a choice that moved but was not yet stored
  // says so in the group's own note, so no control is ever a silent door.
  for (const sel of [specSel, loadSel, lazySel, fitSel]) {
    sel.addEventListener('change', () => {
      if (specLoadNote) specLoadNote.textContent = 'Choice changed - press Apply spec & loading to store it.';
    });
  }
  for (const box of [moeCpuBox, moeCacheBox, moeShareBox]) {
    box.addEventListener('input', () => {
      if (moeNote) moeNote.textContent = 'Figure changed - press Apply MoE cache to store it.';
    });
  }
  // The stored choices paint in once the launch view arrives, so the controls never claim a value
  // the host did not confirm. Empty / unknown stays on Auto, exactly like the prefill fields.
  const cfgInit = obj(launchCfg);
  if ([...specSel.options].some((o) => o.value === str(cfgInit.specMode))) specSel.value = str(cfgInit.specMode);
  draftBox.hidden = !(specSel.value === 'mtp' || specSel.value === 'mtp+ngram-mod');
  const draftInit = num(cfgInit.specDraftNMax, NaN);
  if (Number.isFinite(draftInit) && draftInit >= 1 && draftInit <= 6) draftSel.value = String(Math.floor(draftInit));
  if ([...loadSel.options].some((o) => o.value === str(cfgInit.loadMode))) loadSel.value = str(cfgInit.loadMode);
  if ([...lazySel.options].some((o) => o.value === str(cfgInit.lazyMode))) lazySel.value = str(cfgInit.lazyMode);
  fitSel.value = cfgInit.fit === true ? 'on' : cfgInit.fit === false ? 'off' : 'auto';
  const moeCpuInit = num(cfgInit.nCpuMoe, NaN);
  if (Number.isFinite(moeCpuInit) && moeCpuInit >= 0) moeCpuBox.value = String(Math.floor(moeCpuInit));
  const moeCacheInit = num(cfgInit.moeCacheMiB, NaN);
  if (Number.isFinite(moeCacheInit) && moeCacheInit >= 0) moeCacheBox.value = String(Math.floor(moeCacheInit));
  const moeShareInit = num(cfgInit.moeCacheCpuShare, NaN);
  if (Number.isFinite(moeShareInit) && moeShareInit >= 0 && moeShareInit <= 1) moeShareBox.value = String(moeShareInit);
  const specField = el('div', 'model-expert__field model-expert__spec');
  specField.append(spec.row, load.row, fit.row, specApply, specLoadNote);
  const moeField = el('div', 'model-expert__field model-expert__moe');
  moeField.append(moe.row, moeApply, moeNote);
  /* The memory & serving group: six figures the host's own config door accepts and the next raise
     carries - idle unload, the reasoning budget, the VRAM reserve, the prompt cache checkpoints,
     the resident expert budget and the slot cache disk quota. None of them was surfaced anywhere
     before this card, and none of them is invented: every key is validated at the host door
     (engine/budget.rs launch_apply), so a refused figure prints whole and changes nothing else.
     Empty fields stay Auto, exactly like the prefill trio above. */
  const memoryField = el('div', 'model-expert__field model-expert__memory');
  memoryField.append(el('span', 'model-expert__label xs muted', { text: 'Memory & serving' }));
  const memoryInputs = {};
  for (const [key, wire, label, desc, lo, hi, step] of [
    ['idleUnload', 'idleUnloadS', 'Idle unload', 'Seconds of silence before the weights unload; 0 never unloads; empty leaves the stored choice as it is.', 0, 3600, 30],
    ['thinkingBudget', 'thinkingBudget', 'Reasoning budget', 'Tokens the reasoning channel may spend per turn; empty leaves the stored choice as it is.', 0, 262144, 1],
    ['vramReserve', 'vramReserveMiB', 'VRAM reserve', 'MiB held back from the weights for the card and the desktop; empty leaves the measured rule to lead.', 0, 32768, 64],
    ['promptCache', 'promptCache', 'Prompt cache checkpoints', 'Conversation checkpoints the engine keeps between requests; empty leaves the stored choice as it is.', 0, 8, 1],
    ['residentBudget', 'residentBudgetGiB', 'Resident expert budget', 'GiB of host RAM the planner may page-lock experts into; empty leaves the measured rule to lead.', 0, 64, 0.5],
    ['slotCache', 'slot_cache_quota_mib', 'Slot cache quota', 'MiB the NVMe slot cache may fill; 0 keeps the default quota; empty leaves the stored choice as it is.', 0, 1048576, 1024],
  ]) {
    const box = el('input', 'st-field model-expert__prefill-input', {
      type: 'number', min: String(lo), max: String(hi), step: String(step), spellcheck: 'false',
      'data-testid': `model-memory-${key}`,
      'aria-label': label,
      placeholder: 'Auto',
    });
    memoryInputs[key] = { box, wire, lo, hi, label };
    const row = el('div', 'st-set-row model-expert__row');
    row.dataset.expertRow = key;
    const text = el('div', 'st-set-row__text');
    text.append(
      el('div', 'st-set-row__title', { text: label }),
      el('div', 'st-set-row__desc xs muted', { text: desc }),
    );
    const slot = el('div', 'st-set-row__control');
    slot.append(box);
    row.append(text, slot);
    memoryField.append(row);
  }
  /* The stored figures paint in once the launch view arrives, so a field never claims a number the
     host did not confirm. A key the view does not answer stays on Auto. */
  const memInit = obj(launchCfg);
  for (const [key, cfgKey] of [
    ['idleUnload', 'idleUnloadS'],
    ['thinkingBudget', 'thinkingBudget'],
    ['vramReserve', 'vramReserveMiB'],
    ['promptCache', 'promptCache'],
    ['residentBudget', 'residentBudgetGiB'],
    ['slotCache', 'slotCacheQuotaMiB'],
  ]) {
    const v = num(memInit[cfgKey], NaN);
    if (Number.isFinite(v)) memoryInputs[key].box.value = String(v);
  }
  const memoryNote = el('div', 'model-expert__note xs muted', { role: 'status', text: '' });
  const memoryApply = el('button', 'st-btn model-expert__apply', { type: 'button', text: 'Apply memory & serving', 'data-testid': 'model-expert-apply-memory' });
  memoryApply.addEventListener('click', () => void applyMemoryServing(memoryInputs, memoryNote));
  memoryField.append(memoryApply, memoryNote);
  const flagsField = el('label', 'model-expert__field');
  flagsField.append(el('span', 'model-expert__label xs muted', { text: 'Manual flags' }));
  const flagsInput = el('input', 'st-field model-expert__flags', {
    type: 'text', placeholder: '--flag value --flag ...', spellcheck: 'false',
    'aria-label': 'Extra engine flags',
  });
  const flagsNote = el('div', 'model-expert__note xs muted', { role: 'status', text: '' });
  const flagsApply = el('button', 'st-btn model-expert__apply', { type: 'button', text: 'Apply flags' });
  flagsApply.addEventListener('click', () => void applyExpertFlags(flagsInput, flagsNote));
  flagsField.append(flagsInput, flagsApply, flagsNote);
  /* The engine card anchors into this slot: the routing row, the launch shelf (port and the rest)
     and the Restart / Reset doors are built by ./src/inspector.js and mounted here once. */
  const expertSlot = el('div', 'native-choice model-expert__engine');
  /* The folded Budget Calculator rides at the top of the accordion: its presets, KV select and
     readout stay live for anyone who opens the drawer, while the primary surface keeps one clean
     selection column and one live computer card. */
  expertBody.append(calc, kvField, prefillField, specField, moeField, memoryField, flagsField, expertSlot);
  expert.append(expertToggle, expertBody);
  left.append(expert);

  /* ----- right column, card 1: This computer ----- */
  const hw = el('div', 'st-card model-hw', { 'aria-label': 'This computer' });
  hw.append(el('h3', 'model-hw__title', { text: 'This computer' }));
  hw.append(el('div', 'model-hw__lines', { role: 'group', 'aria-label': 'Detected hardware' }));
  hw.append(hwBarMarkup('vram', 'Graphics memory'));
  hw.append(hwBarMarkup('ram', 'RAM'));
  /* The one plain-English sentence the host's dry run writes: "This model will use about X GB of
     graphics memory and Y GB of RAM." It is the moe-plan's own summary, printed whole. */
  hw.append(el('div', 'model-hw__sentence', { role: 'status', text: '' }));
  right.append(hw);

  /* ----- right column, card 2: Model files (the scan-folder bar, unchanged) ----- */
  const files = el('div', 'st-card model-files', { 'aria-label': 'Model files' });
  files.append(el('h3', 'model-files__title', { text: 'Model files' }));
  /* Stage 3B: the scan-folder bar. The two built-in roots (Release\models and data\models) always
     scan; this bar adds extra folders through POST /api/models/paths, which stores them in
     data\model_paths.json - the host walks them on the next read, so no restart is involved. The
     input takes a plain folder path: this release adds no native picker of its own, and an inline
     field with an honest note is a cleaner contract than a dialog this shell cannot open.
     Stage 4A: the bar's layout is one toggle and one revealed field. The old shape kept the path
     input on screen all the time next to the "+ Add Local Model / Folder..." button - a stray empty
     box that read as a second, unnamed field - while the roots list below repeated the path story a
     second time. Now the button sits in the card's header flow, and pressing it reveals a single
     inline path bar (field plus Add) directly under it; pressing again hides it. The roots list
     stays as the honest record of what the scan walks, but it is no longer a second input row. */
  const scanBar = el('div', 'model-scanbar');
  const scanToggle = el('button', 'st-btn model-scanbar__toggle', {
    type: 'button',
    text: '+ Add Local Model / Folder...',
    'aria-expanded': 'false',
  });
  const scanReveal = el('div', 'model-scanbar__reveal', { hidden: 'true' });
  const scanInput = el('input', 'st-field model-scanbar__input', {
    type: 'text',
    placeholder: 'Folder that holds GGUF weights, for example D:\\weights',
    spellcheck: 'false',
    'aria-label': 'Local model folder to add',
  });
  const scanAdd = el('button', 'st-btn model-scanbar__add', { type: 'button', text: 'Add folder' });
  scanAdd.addEventListener('click', () => void addModelFolder(scanInput));
  scanInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') void addModelFolder(scanInput);
  });
  scanReveal.append(scanInput, scanAdd);
  scanToggle.addEventListener('click', () => {
    const open = scanReveal.hidden === true;
    scanReveal.hidden = !open;
    scanToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    if (open) scanInput.focus();
  });
  const scanNote = el('div', 'model-scanbar__note xs muted', { role: 'status', text: '' });
  const scanRoots = el('div', 'model-scanbar__roots', { role: 'list', 'aria-label': 'Folders this scan walks' });
  scanBar.append(scanToggle, scanReveal, scanNote, scanRoots);
  files.append(scanBar);
  right.append(files);

  /* ----- right column, card 3: Connect an API model (the external profile, tucked away) -----
     The profile card itself is built by ./src/inspector.js (one owner of the backend decision) and
     mounted into the slot below when it is raised; this card only carries the door that folds it
     away until someone asks for it. */
  const apiCard = el('div', 'st-card model-api', { 'aria-label': 'Connect an API model' });
  const apiToggle = el('button', 'model-api__toggle', { type: 'button', 'aria-expanded': 'false' });
  apiToggle.append(el('span', 'model-api__toggle-label', { text: 'Connect an API model' }));
  /* The same crisp chevron the Expert accordion wears - one collapse glyph across the screen. */
  const apiChevron = uiIcon('chevron', 14);
  apiChevron.classList.add('model-api__caret', 'model-caret-svg');
  apiChevron.setAttribute('aria-hidden', 'true');
  apiToggle.append(apiChevron);
  const apiBody = el('div', 'model-api__body', { hidden: 'true' });
  apiBody.append(el('p', 'model-api__note xs muted', { text: 'Point chat at an external OpenAI-compatible server. The profile below is the only copy of this decision - it is stored on the host, never here.' }));
  apiToggle.addEventListener('click', () => {
    const open = apiBody.hidden === true;
    apiBody.hidden = !open;
    apiToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
  });
  apiCard.append(apiToggle, apiBody);
  right.append(apiCard);

  layout.append(left, right);
  body.append(engineBar);
  body.append(engineManageBar);
  body.append(layout);
  /* Night Stage B: the preset row reads the shelf once at mount, then on every pick and every save. */
  void refreshPresetIndicator();
  /* The Manage models sheet rides inside the screen body, so every painter that reads the
     repository plate through this screen finds it without a second query. It is built once and
     toggled with `hidden`, never rebuilt. */
  body.append(manageModal());
  return body;
}

/* One hardware bar of the "This computer" card: a caption, the reading, and the share of the
   ceiling the host reported. The fill is written as a percentage; an unmeasured bar stays empty and
   says "unmeasured" rather than painting a zero that reads as a measurement. */
function hwBarMarkup(kind, label) {
  const row = el('div', 'model-hw__bar-row', { 'data-hwbar': kind });
  const head = el('div', 'model-hw__bar-head');
  head.append(el('span', 'xs muted', { text: label }));
  head.append(el('span', 'model-hw__bar-value xs', { text: 'unmeasured' }));
  row.append(head);
  const bar = el('div', 'model-hw__bar', {
    role: 'progressbar',
    'aria-valuemin': '0',
    'aria-valuemax': '100',
    'aria-valuenow': '0',
    'aria-label': `${label} usage`,
  });
  bar.append(el('span', 'model-hw__bar__fill'));
  row.append(bar);
  return row;
}

/* The Manage models sheet: one dialog, built once, opened by the "Manage models" door. It carries
   the Hugging Face downloader - the repository field, the quick chips (the Qwen4 35B MoE among
   them), the pack wall and the download progress - so the main screen never carries the badge wall
   permanently. Every string inside goes in through textContent: repository names and file names
   from the wire are data here, never markup. */
function manageModal() {
  const veil = el('div', 'model-manage', { hidden: 'true' });
  veil.dataset.unstrataIgnore = 'true';
  const panel = el('div', 'model-manage__panel', { role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Manage models' });
  const head = el('div', 'model-manage__head');
  head.append(el('h3', 'model-manage__title', { text: 'Manage models' }));
  const close = el('button', 'st-btn model-manage__close', { type: 'button', text: 'Close', 'aria-label': 'Close Manage models' });
  close.addEventListener('click', () => setManageOpen(false));
  head.append(close);
  panel.append(head);
  panel.append(el('p', 'model-manage__note xs muted', { text: 'Download weights from Hugging Face into the models folder, or read what a repository ships before you fetch it.' }));
  /* The download progress line: the fetch door answers with the folder the bytes land in, and the
     poller below turns that sentence into a live percent while the bytes cross the wire. */
  panel.append(el('div', 'model-manage__progress', { role: 'status', text: '' }));
  panel.append(remoteCardMarkup());
  veil.append(panel);
  veil.addEventListener('pointerdown', (event) => { if (event.target === veil) setManageOpen(false); });
  return veil;
}

function setManageOpen(open) {
  const veil = document.querySelector('.main__body[data-screen="models"] .model-manage');
  if (!veil) return;
  veil.hidden = !open;
  if (open) {
    /* The repository plate fills itself the first time the sheet opens; after that the cached
       listing answers and no second request to huggingface.co is made. */
    void paintRemote(false);
  }
}

/* The repository plate, moved into the Manage models sheet unchanged: the form, the quick chips,
   the shape line, the engine config reading, the preflight facts, the filters and the pack list. */
function remoteCardMarkup() {
  const remote = el('div', 'st-card model-remote');
  remote.append(el('h3', 'model-remote__title', { text: 'From Hugging Face' }));
  const form = el('div', 'model-remote__form');
  const repoInput = el('input', 'st-field model-remote__repo', {
    type: 'text',
    value: 'unsloth/Qwen4-35B-A3B-GGUF',
    placeholder: 'org/name',
    spellcheck: 'false',
    'aria-label': 'Hugging Face repository',
  });
  const ask = el('button', 'st-btn model-remote__ask', { type: 'button', text: 'Read repository' });
  ask.addEventListener('click', () => void paintRemote(true));
  repoInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') void paintRemote(true);
  });
  form.append(repoInput, ask);
  remote.append(form);
  /* The live search: the hub's own GGUF ladder, ranked by downloads, one bounded question away.
     Every result rides back as textContent only - a repository id from the wire is data here, and
     clicking one fills the field above and asks it the same question the chips ask. */
  const searchRow = el('div', 'model-remote__search');
  const searchInput = el('input', 'st-field model-remote__search-input', {
    type: 'text', placeholder: 'search the hub (e.g. gemma 4)', spellcheck: 'false', 'aria-label': 'Search Hugging Face for GGUF repositories',
  });
  const searchGo = el('button', 'st-btn model-remote__search-go', { type: 'button', text: 'Search' });
  const searchBox = el('div', 'model-remote__search-results', { role: 'group', 'aria-label': 'Search results' });
  const runSearch = async () => {
    const q = str(searchInput.value).trim();
    if (!q) { searchBox.replaceChildren(); return; }
    searchBox.replaceChildren(el('div', 'xs muted', { text: ('searching for ' + q + '...') }));
    const answer = obj(await api.post('/api/models/remote/search', { q }));
    if (str(answer.status) !== 'ok') {
      searchBox.replaceChildren(el('div', 'xs muted', { text: hostError(answer, 'the search did not answer') }));
      return;
    }
    const rows = arr(answer.results);
    if (!rows.length) {
      searchBox.replaceChildren(el('div', 'xs muted', { text: ('no GGUF repository on the hub names ' + q) }));
      return;
    }
    searchBox.replaceChildren(...rows.map((row) => {
      const item = obj(row);
      const repoId = str(item.repo);
      const downloads = finite(item.downloads, 0);
      const line = el('button', 'st-btn model-remote__search-hit', { type: 'button', text: (repoId + '  -  ' + (downloads / 1000000).toFixed(1) + 'M downloads'), title: repoId });
      line.addEventListener('click', () => {
        repoInput.value = repoId;
        void paintRemote(true);
      });
      return line;
    }));
  };
  searchGo.addEventListener('click', () => void runSearch());
  searchInput.addEventListener('keydown', (event) => { if (event.key === 'Enter') void runSearch(); });
  searchRow.append(searchInput, searchGo, searchBox);
  remote.append(searchRow);
  const presets = el('div', 'model-remote__presets');
  for (const preset of REMOTE_PRESETS) {
    const chip = el('button', 'st-btn model-remote__filter', { type: 'button', text: preset.label, title: preset.repo });
    chip.addEventListener('click', () => {
      repoInput.value = preset.repo;
      void paintRemote(true);
    });
    presets.append(chip);
  }
  remote.append(presets);
  remote.append(el('div', 'model-remote__shape', { role: 'status', text: 'press Read repository to ask huggingface.co what this repository ships' }));
  /* The engine's own launch config, read back through the file it names. A config can outlive its
     weights - a pack swapped out of `Release\models`, a rename - and every start after that fails inside
     the worker for a reason nobody can see from the screen. */
  remote.append(el('div', 'model-remote__shape model-remote__config', { role: 'status' }));
  remote.append(el('div', 'model-remote__preflight', { role: 'status' }));
  remote.append(el('div', 'model-remote__filters', { role: 'group', 'aria-label': 'Filter the packs of this repository' }));
  remote.append(el('div', 'model-remote__list', { role: 'list', 'aria-label': 'Model packs in the repository' }));
  return remote;
}

/* Stage 5B: the per-file model rows, the load/unload doors and the Vision plate are gone with the
   "On this disk" list and the vision card. The selector dropdown carries the pick and the single
   large primary button owns the load and the unload - POST /api/models/<id>/load and
   POST /api/models/unload still run through onPrimaryAction, and this layer still never claims a
   model is loaded before the host says so. */

/* Stage 5B: the models answer paints into the two-column screen. The serving state and the engine
   facts ride the setup card; the model list itself became the selector dropdown, fed by
   refreshCalcModels, so there is no second list to keep in step. Every string enters through
   textContent - names and paths from the host are data here, never markup. */
const modelsLib = { loadedId: '', variants: [] };

/* Stage 9: the Model setup facts carry a signature. The models plate re-renders whenever the host's
   answer moves at all, and the disk-free figure moves on nearly every poll - which used to wipe and
   rebuild the fact rows every four seconds even when nothing a person reads had changed. The
   signature names the rows this function would paint; a matching answer touches no node. */
let modelFactsSig = '';
function renderModels(screen, answer) {
  const state = screen.querySelector('.model-setup__state');
  const facts = screen.querySelector('.model-setup__facts');
  if (!answer) {
    if (facts) facts.textContent = '';
    offlineLine(state, 'The host is not answering; the weights list is not readable.');
    void paintModelPrimary();
    return;
  }
  if (answer.ok === false) {
    if (facts) facts.textContent = '';
    liveLine(state, answer.error || 'The host refused this request.');
    void paintModelPrimary();
    return;
  }
  const lib = obj(answer.lib !== undefined ? answer.lib : answer);
  const loadedId = str(lib.loaded);
  modelsLib.loadedId = loadedId;
  const loaded = arr(lib.variants).find((v) => str(obj(v).id) === loadedId);
  const memory = Number(lib.modelMemoryGb);
  const disk = obj(lib.disk);
  const free = Number(disk.freeGb);
  const factsSig = [
    loadedId,
    loaded ? `${str(obj(loaded).name)}` : '',
    Number(obj(loaded ?? {}).contextMax),
    Number(obj(loaded ?? {}).residentTokens),
    lib.enginePortOpen === true && Number.isFinite(memory) && memory > 0 ? ONE(memory) : '',
    Number.isFinite(free) && free > 0 ? ONE(free) : '',
    arr(lib.variants).length > 0,
  ].join('|');
  if (factsSig === modelFactsSig) {
    // Nothing in the fact rows moved: still keep the switch and the invitation honest.
    const inviteBox0 = screen.querySelector('.model-setup__invite');
    if (inviteBox0) inviteBox0.hidden = arr(lib.variants).length > 0;
    void paintModelPrimary();
    return;
  }
  modelFactsSig = factsSig;
  if (facts) facts.textContent = '';
  if (loaded) {
    liveLine(state, `Serving: ${str(obj(loaded).name) || loadedId}`);
    facts.append(factRow('Model', str(obj(loaded).name) || loadedId));
    const windowTokens = Number(obj(loaded).contextMax);
    if (Number.isFinite(windowTokens) && windowTokens > 0) facts.append(factRow('Context window', `${kTokens(windowTokens)} tok`));
    const resident = Number(obj(loaded).residentTokens);
    if (Number.isFinite(resident) && resident > 0) facts.append(factRow('Resident', `${kTokens(resident)} tok`));
  } else {
    liveLine(state, arr(lib.variants).length ? 'No model loaded' : 'No weight files on this disk yet.');
  }
  /* The invitation shows only while the disk holds nothing to load: an empty Model setup offers
     the one door that fills it, and nothing else on the card changes shape. */
  const inviteBox = screen.querySelector('.model-setup__invite');
  if (inviteBox) inviteBox.hidden = arr(lib.variants).length > 0;
  // memory, disk and free were read once at the top for the signature; the rows below use them.
  if (lib.enginePortOpen === true && Number.isFinite(memory) && memory > 0) facts.append(factRow('Weights resident', `${ONE(memory)} GiB`));
  if (Number.isFinite(free) && free > 0) facts.append(factRow('Disk free', `${ONE(free)} GiB`));
  /* Stage 5A: the auto-load switch mirrors the host's own key. The box reads the stored value from
     the launch view the run drawer already refreshes, so the checkbox and the config can never
     disagree; a refused write rolls the box back in its own handler. */
  const autoBox = screen.querySelector('[data-testid="model-autoload"]');
  if (autoBox) {
    const on = obj(launchCfg).autoLoad === true;
    const pressed = autoBox.getAttribute('aria-pressed') === 'true';
    if (pressed !== on) autoBox.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  void paintModelPrimary();
}

/* ---------- Stage 5B: the single large primary button ----------
   One door whose word follows the machine: "Install llama.cpp (CUDA)" while no engine channel is
   on disk, "Load model" while the weights are down, "Unload" while they are in. The install runs
   on the host and outlives this window's request watchdog, so its outcome is read from the host's
   own doors - the updater progress for the percent, the channel census for the finish - on a poll. */
const modelsCensus = { at: 0, data: null };
let primaryBusy = false;
/* The engine-missing bar's two nodes, assigned once when the Models markup builds and read by the
   census painter below. Null until the screen exists, so every reader guards. */
let engineBarNode = null;
let engineBarCtaNode = null;

/* B1 engine management bar (Models screen): shown only while the engine IS on disk, the mirror
   of the engine-missing bar. Update re-fetches the installed channel from GitHub; Delete removes
   the channel folder after an explicit second press. Both buttons and the model launch are
   disabled while either operation runs, and a completed delete re-reads the census so the bar
   swaps back to the single install door. */
let engineManageBarNode = null;
let engineManageUpdateNode = null;
let engineManageStatusNode = null;
let engineManageDeleteNode = null;
let engineBusy = false;
let deleteArmedTimer = 0;

async function ensureCensus(force) {
  const now = Date.now();
  if (!force && modelsCensus.data && now - modelsCensus.at < 8000) return modelsCensus.data;
  modelsCensus.at = now;
  const data = obj(await api.get('/api/engine/channels').catch(() => null));
  if (data && Array.isArray(data.channels)) modelsCensus.data = data;
  return modelsCensus.data;
}

/* Stage 5C: either install door (the primary button or the engine card's channel row) announces the
   finish on this event. The census cache is dropped and the primary button repaints at once, so the
   Models screen never sits on a stale "Install llama.cpp" after the channel has already landed. */
window.addEventListener('unstrata-channels-changed', () => {
  modelsCensus.at = 0;
  /* A landing install re-arms the bar: a dismissal was for the old, empty disk. */
  if (engineBarNode) engineBarNode.dataset.dismissed = '';
  void ensureCensus(true).then(() => paintModelPrimary());
});

function channelLabel(channel) {
  if (channel === 'upstream-cuda') return 'CUDA';
  if (channel === 'upstream-vulkan') return 'Vulkan';
  if (channel === 'upstream-cpu') return 'CPU';
  return channel;
}

/* Night Stage B: the wire shape of one preset - the eight asks the shelf stores, read from any
   source with the window defaults behind it, so the Models row's Save and Reset write exactly the
   shape the run drawer's silent saves write and the restore door reads back. */
function presetWireSet(source) {
  return {
    temperature: num(source.temperature, 0.35),
    min_p: num(source.minP, 0.05),
    top_k: num(source.topK, 20),
    top_p: num(source.topP, 1),
    repetition_penalty: num(source.repeatPenalty, 1),
    presence_penalty: num(source.presencePenalty, 0),
    max_tokens: num(source.output, 65536),
    thinking: str(source.thinking) || 'off',
  };
}

function selectedModelId() {
  const sel = document.querySelector('.model-setup__model');
  return sel ? str(sel.value) : '';
}

function selectedModelPath() {
  const sel = document.querySelector('.model-setup__model');
  if (!sel) return '';
  const opt = sel.selectedOptions && sel.selectedOptions[0];
  return opt ? str(opt.dataset.path) : '';
}

/* The Models screen writes the global default and the selected model's own profile through one
   helper. The profile write is merged by the host, so unrelated sampling and engine bindings stay
   intact when the calculator changes only its window shape. */
async function persistWindowPref(name, value) {
  if (isEnginePacksBusy()) return false;
  const written = await writeUiPref(name, value);
  if (!written) return written;
  const model = selectedModelPath();
  if (!model) return written;
  let set;
  if (name === 'calcContext') {
    set = { calcContext: value };
    if (Number(value) >= 1024) set.ctx_size = value;
  } else if (name === 'calcKv') {
    set = { calcKv: value, cache_type_k: value, cache_type_v: value };
  } else if (name === 'computerUseMode') {
    set = { computerUseMode: value };
  } else if (name === 'readPictures') {
    set = { readPictures: value, no_mmproj_offload: value };
  } else {
    return written;
  }
  await saveModelProfile(model, set);
  return written;
}

/* The PLE warning line: hidden whenever the selected file is sound, and carrying the host's own
   sentence when the census found the metadata-versus-tensor mismatch (the same words the launch
   would refuse with). The census answer already carries pleWarning per variant, so this paints
   without asking the host anything. */
function paintPleWarning() {
  const warn = document.querySelector('.model-setup__ple-warning');
  if (!warn) return;
  const id = selectedModelId();
  const variant = modelsLib.variants.find((v) => str(obj(v).id) === id);
  const text = variant ? str(variant.pleWarning) : '';
  if (text) {
    warn.textContent = text;
    warn.hidden = false;
  } else {
    warn.textContent = '';
    warn.hidden = true;
  }
}

/* The two model selectors stay in step: the setup dropdown prices by id, the calculator dropdown by
   absolute path, and either one driving the other keeps a single decision in two places. */
function syncCalcFromSetup() {
  const calcSel = document.querySelector('.model-calc__model');
  const path = selectedModelPath();
  if (calcSel && path && [...calcSel.options].some((o) => o.value === path)) calcSel.value = path;
  void queryCalc();
  void paintModelSentence();
  void paintModelReasoning();
  paintVisionEnablement();
  paintPleWarning();
}

function syncSetupFromCalc() {
  const setupSel = document.querySelector('.model-setup__model');
  const calcSel = document.querySelector('.model-calc__model');
  if (!setupSel || !calcSel) return;
  const path = str(calcSel.value);
  const opt = [...setupSel.options].find((o) => str(o.dataset.path) === path);
  if (opt) { setupSel.value = opt.value; setupSel.dataset.committedValue = setupSel.value; }
  try { window.dispatchEvent(new CustomEvent('unstrata-engine-packs-changed')); } catch { /* courtesy */ }
  void paintModelSentence();
  paintPleWarning();
}

function writeModelText(node, text) {
  if (node && node.textContent !== text) node.textContent = text;
}

async function paintModelPrimary() {
  const btn = document.querySelector('.model-primary');
  if (!btn) return;
  /* B1: while an engine update or delete runs, the launch stands down - a repaint never re-enables
     the door the busy state disabled. */
  if (engineBusy || isEnginePacksBusy()) {
    btn.disabled = true;
    return;
  }
  /* Stage 9.10: while a weight move is in flight this button IS the readout - the word carries the
     percent the host measured, so the loading state is visible on the one door that started it
     instead of on a second button elsewhere in the card. */
  if (primaryBusy) {
    if (enginePhase === 'Loading') {
      writeModelText(btn, loadingPercent > 0 ? `Loading... ${loadingPercent}%` : 'Loading...');
    } else if (enginePhase === 'Unloading') {
      writeModelText(btn, 'Unloading...');
    }
    return;
  }
  const census = await ensureCensus(false);
  const installed = census ? arr(census.channels).some((c) => obj(c).installed === true) : false;
  const legacy = census ? census.legacyInstalled === true : false;
  /* The custom binary path the person stored counts as an installed engine exactly like a channel
     folder does: the download banner stays hidden whenever ANY real binary is on this disk. */
  const custom = census ? census.customInstalled === true : false;
  /* The broad disk scan counts the same way: a valid llama-server.exe under any engine root this
     release may read is an installed engine, manifest or no manifest. */
  const disk = census ? census.diskInstalled === true : false;
  /* The engine-missing bar: shown only while the census holds no real binary at all, hidden for
     good the moment one lands, and silent again once dismissed for this session. */
  if (engineBarNode) {
    const missing = !!census && !(installed || legacy || custom || disk);
    engineBarNode.hidden = !missing || engineBarNode.dataset.dismissed === 'true';
    /* The routing row's install door and this bar are one notice, not two: while the bar stands
       the row door stays hidden, whichever module painted last. */
    const rowDoor = document.querySelector('.unstrata-modelcard__backend[aria-label="Routing"] .unstrata-modelcard__backend-apply');
    if (rowDoor && !engineBarNode.hidden) rowDoor.hidden = true;
    if (missing && engineBarCtaNode) {
      const target = str(census.defaultChannel);
      writeModelText(engineBarCtaNode, census.cudaAvailable === true
        ? 'Install llama.cpp (CUDA)'
        : (target ? `Install llama.cpp (${channelLabel(target)})` : 'Install llama.cpp'));
    }
  }
  /* The management bar is the exact mirror: shown only while the engine IS on disk, hidden the
     moment the census holds nothing but the single install door. The update button names the
     channel it re-fetches; the delete button keeps its armed word until the operation settles. */
  if (engineManageBarNode) {
    const present = !!census && (installed || legacy || custom || disk);
    engineManageBarNode.hidden = !present;
    /* Night Stage B: while an update runs the button IS the progress readout - the painter must
       not stamp the channel word back over it. The status line below the doors carries the
       refusal or the stall once the busy flag falls. */
    if (present && engineManageUpdateNode && !engineBusy) {
      const target = installedChannelOf(census) || str(census.defaultChannel);
      writeModelText(engineManageUpdateNode, target ? `Update llama.cpp (${channelLabel(target)})` : 'Update llama.cpp');
      if (engineManageDeleteNode && engineManageDeleteNode.dataset.armed !== 'true') {
        writeModelText(engineManageDeleteNode, 'Delete llama.cpp');
        engineManageDeleteNode.disabled = false;
      }
    }
  }
  if (census && !installed && !legacy && !custom && !disk) {
    btn.dataset.mode = 'install';
    const target = str(census.defaultChannel);
    writeModelText(btn, census.cudaAvailable === true
      ? 'Install llama.cpp (CUDA)'
      : (target ? `Install llama.cpp (${channelLabel(target)})` : 'Install llama.cpp'));
    btn.disabled = false;
    btn.title = '';
    return;
  }
  if (modelsLib.loadedId) {
    btn.dataset.mode = 'unload';
    writeModelText(btn, 'Unload');
    btn.disabled = false;
    btn.title = 'Take the loaded model out of memory';
    return;
  }
  btn.dataset.mode = 'load';
  writeModelText(btn, 'Load model');
  /* The door loads what the host's config names, and the dropdown writes that key on change, so a
     pick on screen and the door's ask are the same thing. The config's own model counts too: a
     machine whose catalog has not answered yet still has a weight file to load. */
  const hasModel = Boolean(selectedModelPath()) || Boolean(str(obj(launchCfg).modelPath));
  btn.disabled = !hasModel;
  btn.title = hasModel ? 'Load the selected model into memory' : 'No weight file on disk to load';
}

function onPrimaryAction(btn) {
  const mode = str(btn.dataset.mode);
  if (mode === 'install') {
    const census = modelsCensus.data || {};
    void installPrimaryEngine(btn, str(census.defaultChannel));
    return;
  }
  /* Stage 9.10: ONE door for the weights. Both directions drive the engine layer's own handlers -
     the service-first press, the host's reason on failure, the percent while it runs - so this
     button can never silently do nothing and can never disagree with the rest of the screen about
     which weights it moves. The old second door (a pill inside the engine card) is gone: one press,
     one meaning, one source of truth. */
  const settle = async (text) => {
    primaryBusy = false;
    btn.disabled = false;
    btn.textContent = text;
    /* A load or an unload just moved the engine's weights: drop the configured-model cooldown so the
       row re-reads on the very next paint instead of waiting out the parked refusal window. */
    remoteState.checkedAt = 0;
    await paintModels(true);
  };
  if (mode === 'unload') {
    primaryBusy = true;
    btn.disabled = true;
    btn.textContent = 'Unloading...';
    unloadWeights().catch(() => {}).then(() => settle('Unload'));
    return;
  }
  const hasAsk = Boolean(selectedModelPath()) || Boolean(str(obj(launchCfg).modelPath));
  if (!hasAsk) {
    /* Never a silent no-op: the reason lands where the person's finger is. */
    btn.title = 'No weight file on disk to load: pick a model, or add its folder with the bar above.';
    btn.textContent = 'Load model';
    return;
  }
  primaryBusy = true;
  btn.disabled = true;
  btn.textContent = 'Loading...';
  loadWeights().catch(() => {}).then(() => settle('Load model'));
}

/* The first installed cloud channel of the census, or '' when none is: the channel the Update and
   Delete doors act on. A custom channel is never named here - it is the person's own folder and
   this app never deletes it. */
function installedChannelOf(census) {
  const rows = arr(obj(census).channels);
  const hit = rows.find((c) => obj(c).installed === true);
  return hit ? str(obj(hit).channel) : '';
}

/* While an update or a delete runs, both management doors AND the model launch stand down: the
   buttons disable, the primary button disables, and the census painter below keeps it that way
   until the operation settles. */
function setEngineBusy(busy) {
  engineBusy = busy;
  if (engineManageUpdateNode) engineManageUpdateNode.disabled = busy;
  if (engineManageDeleteNode) engineManageDeleteNode.disabled = busy;
  if (engineBarCtaNode) engineBarCtaNode.disabled = busy;
  const primary = document.querySelector('.model-primary');
  if (primary) primary.disabled = busy;
}

/* Update: re-fetch the installed channel from GitHub. The POST answers immediately (the host runs
   the download detached), so the button carries the live phase until the progress door says done
   or failed, and the census re-reads at the end either way. The busy flag is set SYNCHRONOUSLY,
   before the first await: two clicks inside one census round would otherwise both pass the guard
   and post two installs of the same channel, and the host runs them side by side.
   Night Stage B: the POST answer is READ, not swallowed. A refusal (a non-cloud channel, a host
   that could not start the task) lands on the button in the host's own words and the doors stand
   down together - the old shape hid the refusal behind a twenty-minute "Updating..." hang. The poll
   rides the module's own half-second loop with two guards the old schedule() call lacked: the busy
   flag and a detached-button check, plus a two-minute no-byte stall timeout beside the hard twenty. */
async function engineManageUpdateClick() {
  if (engineBusy || primaryBusy || isEnginePacksBusy()) return;
  const btn = engineManageUpdateNode;
  if (!btn) return;
  setEngineBusy(true);
  btn.textContent = 'Updating...';
  const census = await ensureCensus(true);
  const target = installedChannelOf(census) || str(obj(census).defaultChannel);
  if (!target) {
    setEngineBusy(false);
    btn.textContent = 'Update llama.cpp';
    return;
  }
  const finish = (word, statusText) => {
    setEngineBusy(false);
    btn.textContent = word;
    if (engineManageStatusNode && statusText !== undefined) {
      engineManageStatusNode.textContent = statusText || '';
    }
    modelsCensus.at = 0;
    window.dispatchEvent(new Event('unstrata-channels-changed'));
    void ensureCensus(true).then(() => paintModelPrimary());
  };
  const started = await api.post('/api/engine/updater/install', { channel: target, model: selectedModelPath() || '' }).catch(() => null);
  const setStatus = (text) => { if (engineManageStatusNode) engineManageStatusNode.textContent = text || ''; };
  setStatus('');
  if (!started || started.ok === false) {
    /* The host codes its refusals with a `note` sentence; the transport fold carries `error`. Read
       the host's own words first, the transport fold second, and the bare fallback last - the old
       shape printed neither and left the button on "Updating..." until the deadline. */
    const refusal = obj(started);
    const sentence = str(refusal.reason) || str(refusal.note) || str(refusal.error) || 'the host did not answer';
    finish('Update llama.cpp', sentence);
    return;
  }
  const deadline = Date.now() + 20 * 60 * 1000;
  let lastByteAt = Date.now();
  let lastReceived = -1;
  const mb = (bytes) => (Number(bytes) / (1024 * 1024)).toFixed(1);
  const poll = async () => {
    // The operation ended (a refusal, a finished delete, a rebuild) or the screen went away: the
    // poll ends with it, and the busy flag falls with the screen so a rebuild never inherits a
    // locked door.
    if (!engineBusy) return;
    if (!document.contains(btn)) { setEngineBusy(false); return; }
    if (Date.now() > deadline) { finish('Update llama.cpp - timeout', 'the update did not finish within twenty minutes'); return; }
    if (Date.now() - lastByteAt > 120000) { finish('Update llama.cpp - stalled', 'no bytes arrived for two minutes'); return; }
    const progress = obj(obj(await api.get('/api/engine/updater/progress').catch(() => null)).progress);
    const phase = str(progress.phase);
    const received = Number(progress.received);
    if (Number.isFinite(received) && received !== lastReceived) {
      lastReceived = received;
      lastByteAt = Date.now();
    }
    if (phase === 'done') { finish('Update llama.cpp', ''); return; }
    if (phase === 'failed') { finish('Update failed', str(progress.error) || 'the host reported a failure'); return; }
    if (phase === 'downloading') {
      const total = Number(progress.total);
      btn.textContent = Number.isFinite(total) && total > 0 ? `Downloading ${mb(received)} / ${mb(total)} MB` : 'Downloading...';
    } else if (phase === 'extracting') btn.textContent = 'Extracting...';
    else if (phase === 'resolving') btn.textContent = 'Resolving release...';
    else btn.textContent = 'Updating...';
    setTimeout(() => void poll(), 500);
  };
  setTimeout(() => void poll(), 500);
}

/* Delete: an explicit two-press confirmation. The first press arms the button for five seconds
   ("Confirm delete"); the second press lets the host stop the engine and remove the channel
   folder through its containment-checked door. Any other press, or the timeout, disarms it. */
function engineManageDeleteClick() {
  if (engineBusy || primaryBusy || isEnginePacksBusy()) return;
  const btn = engineManageDeleteNode;
  if (!btn) return;
  if (btn.dataset.armed !== 'true') {
    btn.dataset.armed = 'true';
    btn.textContent = 'Confirm delete';
    btn.title = 'Press again within five seconds to delete the engine channel folder from this disk';
    window.clearTimeout(deleteArmedTimer);
    deleteArmedTimer = window.setTimeout(() => {
      btn.dataset.armed = '';
      btn.textContent = 'Delete llama.cpp';
      btn.title = '';
    }, 5000);
    return;
  }
  window.clearTimeout(deleteArmedTimer);
  btn.dataset.armed = '';
  void engineManageDeleteRun(btn);
}

async function engineManageDeleteRun(btn) {
  /* The busy flag is set SYNCHRONOUSLY, before the first await: a second press inside the census
     round would otherwise start a second delete of the same channel beside the first. */
  setEngineBusy(true);
  const census = await ensureCensus(true);
  const target = installedChannelOf(census);
  if (!target) {
    setEngineBusy(false);
    btn.textContent = 'Delete llama.cpp';
    btn.title = 'No installed cloud channel folder to delete; the custom channel is the person\'s own folder and this app never deletes it';
    return;
  }
  btn.textContent = 'Deleting...';
  btn.title = '';
  const res = obj(await api.post('/api/engine/updater/delete', { channel: target }).catch(() => null));
  setEngineBusy(false);
  if (res.ok === true) {
    /* The census is re-read at once: the management bar gives way to the single install door
       without waiting for the next poll cycle. */
    modelsCensus.at = 0;
    window.dispatchEvent(new Event('unstrata-channels-changed'));
    await ensureCensus(true);
    void paintModelPrimary();
  } else {
    btn.textContent = 'Delete llama.cpp';
    btn.title = str(res.note) || 'the delete was refused';
  }
}

async function installPrimaryEngine(btn, target) {
  if (primaryBusy || engineBusy || isEnginePacksBusy()) return;
  primaryBusy = true;
  const primary = document.querySelector('.model-primary');
  if (primary) primary.disabled = true;
  if (engineBarCtaNode) engineBarCtaNode.disabled = true;
  btn.disabled = true;
  btn.textContent = 'Installing...';
  const bar = document.querySelector('.model-primary__bar');
  const fill = bar ? bar.querySelector('.model-primary__bar__fill') : null;
  const errLine = document.querySelector('.model-primary__error');
  if (errLine) { errLine.textContent = ''; errLine.hidden = true; }
  if (bar) bar.hidden = false;
  /* The install POST answers immediately - the host runs the download detached - and every step
     of it is read back from the progress door on a half-second poll: the phase, the bytes that
     have landed, the declared total and the exact error text when one arrives. */
  api.post('/api/engine/updater/install', { channel: target || '', model: selectedModelPath() || '' }).then((answer) => {
    if (!answer || answer.ok !== true) failWith(answer?.error || answer?.note || 'the host refused the install');
  }).catch((err) => failWith(String(err && err.message ? err.message : err)));
  const deadline = Date.now() + 20 * 60 * 1000;
  let deadHosts = 0;
  const settle = (text, showBar) => {
    primaryBusy = false;
    if (primary) primary.disabled = false;
    if (engineBarCtaNode) engineBarCtaNode.disabled = false;
    btn.disabled = false;
    btn.textContent = text;
    if (bar && !showBar) bar.hidden = true;
  };
  const failWith = (text) => {
    settle('Install llama.cpp - retry', false);
    if (errLine) { errLine.textContent = text; errLine.hidden = false; }
  };
  const mb = (bytes) => (Number(bytes) / (1024 * 1024)).toFixed(1);
  const poll = async () => {
    // The screen is gone (a rebuild or a close): the poll ends with it.
    if (!document.querySelector('.model-primary')) { primaryBusy = false; return; }
    const progress = obj(obj(await api.get('/api/engine/updater/progress').catch(() => null)).progress);
    const phase = str(progress.phase);
    const pct = Number(progress.percent);
    const received = Number(progress.received);
    const total = Number(progress.total);
    if (Number.isFinite(pct) && fill) {
      const clamped = Math.max(0, Math.min(100, pct));
      fill.style.width = `${clamped}%`;
      if (bar) bar.setAttribute('aria-valuenow', String(Math.round(clamped)));
    }
    /* The live word on the button: megabytes landed against the declared total, plus the percent.
       A phase without bytes yet still says what the host is doing. */
    if (phase === 'downloading') {
      if (Number.isFinite(pct) && total > 0) btn.textContent = `Downloading ${mb(received)} / ${mb(total)} MB - ${Math.round(pct)}%`;
      else btn.textContent = 'Downloading...';
    } else if (phase === 'extracting') btn.textContent = 'Extracting...';
    else if (phase === 'resolving') btn.textContent = 'Resolving release...';
    else if (phase === 'starting') btn.textContent = 'Installing...';
    if (phase === 'failed') {
      failWith(str(progress.error) || 'the install failed on the host');
      return;
    }
    const census = obj(await api.get('/api/engine/channels').catch(() => null));
    if (census && Array.isArray(census.channels)) {
      deadHosts = 0;
      modelsCensus.at = Date.now();
      modelsCensus.data = census;
      const installed = arr(census.channels).some((c) => obj(c).installed === true);
      if (installed) {
        settle('Load model', false);
        if (errLine) { errLine.textContent = ''; errLine.hidden = true; }
        // Stage 5C: the engine card's channel row hears the finish at once, so "upstream-cuda
        // (missing)" turns into the installed row and its redundant install door hides the moment
        // the bytes land - no reload, no second poll.
        try { window.dispatchEvent(new CustomEvent('unstrata-channels-changed')); } catch { /* the event is a courtesy */ }
        void paintModels(true);
        return;
      }
    } else {
      deadHosts += 1;
      if (deadHosts >= 10) { failWith('the host stopped answering the progress door'); return; }
    }
    if (Date.now() < deadline) setTimeout(() => void poll(), 500);
    else failWith('the install did not finish within 20 minutes');
  };
  setTimeout(() => void poll(), 500);
}

/* The manual flags door: the words typed into the expert field ride the host's own config writer
   (POST /api/engine/config, `extra_args`), which validates every entry before anything is written.
   The documented short flags (-fit, -lm, -lzm, -fa, -b, -ub, -t, -tb, -np) are flags of their own
   here, so `-fit off` rides instead of being refused. The host's refusal prints whole rather than
   smoothed over. */
async function applyExpertFlags(input, note) {
  const words = str(input.value).trim().split(/\s+/).filter(Boolean);
  const SHORT_FLAGS = ['-fit', '-lm', '-lzm', '-fa', '-b', '-ub', '-t', '-tb', '-np'];
  const args = [];
  for (const word of words) {
    if (word.startsWith('--') || SHORT_FLAGS.includes(word)) args.push(word);
    else if (args.length && !word.startsWith('-')) args.push(word);
    else {
      if (note) note.textContent = 'Every value must follow a --flag or a short flag like -fit.';
      return;
    }
  }
  const answer = obj(await api.post('/api/engine/config', { set: { extra_args: args } }));
  if (note) {
    note.textContent = answer.ok === false
      ? (str(answer.note) || 'The host refused these flags.')
      : 'Flags stored - they ride the next engine start.';
  }
}

/* The prefill scheduling door: the three numbers ride the same config writer, one key at a time,
   so a figure the host refuses never changes the others. An empty field stays empty - Auto - and
   the host's safe defaults ride instead. The host's own refusal prints whole. */
async function applyPrefill(inputs, note) {
  const set = {};
  for (const [key, box] of Object.entries(inputs)) {
    const raw = str(box.value).trim();
    if (raw === '') continue;
    const n = Number(raw);
    if (!Number.isFinite(n) || n < 1) {
      if (note) note.textContent = 'Every prefill figure must be a whole number of 1 or more; the field was left out.';
      continue;
    }
    set[key] = Math.floor(n);
  }
  if (Object.keys(set).length === 0) {
    if (note) note.textContent = 'Nothing to store: empty fields mean Auto, and the safe defaults ride.';
    return;
  }
  const answer = obj(await api.post('/api/engine/config', { set }));
  if (note) {
    note.textContent = answer.ok === false
      ? (str(answer.note) || 'The host refused these figures.')
      : 'Prefill figures stored - they ride the next engine start. Empty fields stay Auto.';
  }
}

/* The memory & serving door: the six clean-shape keys ride the host's own config writer in one
   press, so a refused figure never changes the others and the host's refusal prints whole. An
   empty field stays out of the press - the stored choice rides instead. */
async function applyMemoryServing(inputs, note) {
  const set = {};
  for (const [key, spec] of Object.entries(inputs)) {
    const raw = str(spec.box.value).trim();
    if (raw === '') continue;
    const n = Number(raw);
    if (!Number.isFinite(n) || n < spec.lo || n > spec.hi) {
      if (note) note.textContent = `${spec.label}: the host takes ${spec.lo} to ${spec.hi}; the field was left out.`;
      continue;
    }
    set[spec.wire] = n;
  }
  if (Object.keys(set).length === 0) {
    if (note) note.textContent = 'Nothing to store: empty fields leave the stored choice as it is.';
    return;
  }
  const answer = obj(await api.post('/api/engine/config', { set }));
  if (note) {
    note.textContent = answer.ok === false
      ? (str(answer.note) || 'The host refused these figures.')
      : 'Memory and serving figures stored - they ride the next engine start.';
  }
}

/* Perf Tier 1: the speculative / load-mode / fit door. The five clean-shape keys ride the host's
   own config writer in one press, so a refused word never changes the others, and the host's own
   refusal prints whole. The draft width rides only beside an MTP mode, which is also the mode
   that pins the single slot. */
async function applySpecLoading(specSel, draftSel, loadSel, lazySel, fitSel, note) {
  const set = {
    spec_mode: str(specSel.value) || 'off',
    load_mode: str(loadSel.value) || 'auto',
    lazy_mode: str(lazySel.value) || 'auto',
  };
  if (set.spec_mode === 'mtp' || set.spec_mode === 'mtp+ngram-mod') {
    const n = Number(draftSel.value);
    if (Number.isFinite(n) && n >= 1 && n <= 6) set.spec_draft_n_max = Math.floor(n);
  }
  const fit = str(fitSel.value);
  if (fit === 'on') set.fit = true;
  else if (fit === 'off') set.fit = false;
  else set.fit = 'auto';
  const answer = obj(await api.post('/api/engine/config', { set }));
  if (note) {
    note.textContent = answer.ok === false
      ? (str(answer.note) || 'The host refused these choices.')
      : 'Speculative, load and fit choices stored - they ride the next engine start.';
  }
}

/* Perf Tier 1: the MoE cache door. The three clean-shape keys; an empty field stays empty - the
   planner's own rule rides instead - and the host's refusal prints whole. */
async function applyMoeCache(cpuBox, cacheBox, shareBox, note) {
  const set = {};
  const fields = [
    [cpuBox, 'n_cpu_moe', 'MoE CPU layers', 0, 1024],
    [cacheBox, 'moe_cache_mib', 'MoE GPU cache MiB', 0, 65536],
    [shareBox, 'moe_cache_cpu_share', 'MoE CPU share', 0, 1],
  ];
  for (const [box, key, label, lo, hi] of fields) {
    const raw = str(box.value).trim();
    if (raw === '') continue;
    const n = Number(raw);
    if (!Number.isFinite(n) || n < lo || n > hi) {
      if (note) note.textContent = `${label} must sit in ${lo}..${hi}; the field was left out.`;
      continue;
    }
    set[key] = key === 'moe_cache_cpu_share' ? n : Math.floor(n);
  }
  if (Object.keys(set).length === 0) {
    if (note) note.textContent = 'Nothing to store: empty fields mean Auto, and the planner\'s own rule rides.';
    return;
  }
  const answer = obj(await api.post('/api/engine/config', { set }));
  if (note) {
    note.textContent = answer.ok === false
      ? (str(answer.note) || 'The host refused these figures.')
      : 'MoE cache figures stored - they ride the next engine start. Empty fields stay Auto.';
  }
}

/* ---------- Stage 5B: the "This computer" card ----------
   The detected hardware summary and the two memory bars come from GET /api/hardware; the sentence
   under them is the host's own dry-run summary from POST /api/engine/moe-plan for the selected
   model - "This model will use about X GB of graphics memory and Y GB of RAM." With no model on
   disk the card shows a clean neutral prompt: an empty shelf is a state, not an error. */
let hwCardSig = '';

function paintHwBar(kind, frac, text) {
  const row = document.querySelector(`.model-hw__bar-row[data-hwbar="${kind}"]`);
  if (!row) return;
  const value = row.querySelector('.model-hw__bar-value');
  const fill = row.querySelector('.model-hw__bar__fill');
  const bar = row.querySelector('.model-hw__bar');
  if (value && str(value.textContent) !== text) value.textContent = text;
  const clamped = frac === null || !Number.isFinite(frac) ? 0 : Math.max(0, Math.min(1, frac));
  if (fill) fill.style.width = `${(clamped * 100).toFixed(1)}%`;
  if (bar) bar.setAttribute('aria-valuenow', String(Math.round(clamped * 100)));
}

async function paintHwCard() {
  const box = document.querySelector('.model-hw__lines');
  if (!box) return;
  const hw = obj(await api.get('/api/hardware').catch(() => null));
  // Stage 5C: a transient miss keeps the last honest card on screen; only a real answer repaints it.
  const answered = hw && hw.ok !== false && (Array.isArray(hw.gpus) || obj(hw.cpu).model || (Number(obj(hw.memory).totalGb) > 0));
  if (!answered) return;
  const gpu = obj(arr(hw.gpus)[0] || {});
  const cpu = obj(hw.cpu);
  const mem = obj(hw.memory);
  const gib = (bytes) => Number(bytes) / (1024 * 1024 * 1024);
  const vramTotal = Number(gpu.vram_total_bytes) > 0 ? gib(gpu.vram_total_bytes) : NaN;
  const vramFree = Number(gpu.vram_free_bytes) > 0 ? gib(gpu.vram_free_bytes) : NaN;
  const rows = [];
  const gpuName = str(gpu.name);
  if (gpuName) {
    rows.push(factRow('Graphics', `${gpuName}${Number.isFinite(vramTotal) ? ` - ${ONE(vramTotal)} GiB VRAM` : ''}`));
  }
  const cpuName = str(cpu.model);
  if (cpuName) {
    rows.push(factRow('Processor', `${cpuName}${Number(cpu.cores) > 0 ? ` - ${Number(cpu.cores)} cores` : ''}`));
  }
  const ramTotal = Number(mem.totalGb);
  if (Number.isFinite(ramTotal) && ramTotal > 0) rows.push(factRow('Memory', `${ONE(ramTotal)} GiB`));
  const sig = rows.map((row) => row.textContent).join('|');
  if (sig !== hwCardSig) {
    hwCardSig = sig;
    box.textContent = '';
    if (rows.length) for (const row of rows) box.append(row);
    else box.append(el('div', 'xs muted', { text: 'The host named no hardware for this machine.' }));
  }
  /* Stage 5C: the bar text is unambiguous - free of total, in the machine's own GiB. The fill stays
     the OS usage share, so the bar never jumps between the OS reading and the dry-run projection;
     the projection lives in the sentence under the bars, priced from the plan's own figures. */
  paintHwBar('vram',
    Number.isFinite(vramTotal) && Number.isFinite(vramFree) ? (vramTotal - vramFree) / vramTotal : null,
    // The word "free" names the FREE figure, never the used one: printing total-minus-free under
    // this label read "1 GiB free of 16 GiB" on an idle 16 GiB card - the used share wearing the
    // free word. The bar's fill keeps the usage share; the text carries the free memory itself.
    Number.isFinite(vramTotal) && Number.isFinite(vramFree) ? `${ONE(Math.max(0, vramFree))} GiB free of ${ONE(vramTotal)} GiB` : 'unmeasured');
  const ramUsed = Number(mem.usedGb);
  paintHwBar('ram',
    Number.isFinite(ramTotal) && ramTotal > 0 && Number.isFinite(ramUsed) ? ramUsed / ramTotal : null,
    Number.isFinite(ramTotal) && ramTotal > 0 && Number.isFinite(ramUsed) ? `${ONE(Math.max(0, ramTotal - ramUsed))} GiB free of ${ONE(ramTotal)} GiB` : 'unmeasured');
}

/* The plain-English sentence. Keyed by model + context + kv so a tick that moves nothing re-asks
   nothing; a selection change re-prices at once. The summary is the host's own sentence, printed
   whole; a refusal prints the host's reason, never a raw code. */
let hwSentenceKey = '';

async function paintModelSentence() {
  const line = document.querySelector('.model-hw__sentence');
  if (!line) return;
  const model = selectedModelPath();
  if (!model) {
    hwSentenceKey = '';
    line.textContent = 'No model files on this disk yet. Use Manage models to download weights, or add a folder under Model files.';
    return;
  }
  const context = Math.max(512, Math.min(1048576, Number((document.querySelector('.model-calc__context') || {}).value) || 32768));
  const kv = str((document.querySelector('.model-calc__kv') || {}).value) || 'f16';
  const segOn = document.querySelector('.model-setup__seg .model-setup__seg-btn[aria-pressed="true"]');
  const computerUse = segOn && str(segOn.dataset.mode) === 'full_performance' ? 'full_performance' : 'save_work';
  const visionOn = uiPref('readPictures', false) === true;
  const key = `${model}|${context}|${kv}|${computerUse}|${visionOn}`;
  if (key === hwSentenceKey && str(line.textContent)) return;
  hwSentenceKey = key;
  const answer = obj(await api.post('/api/engine/moe-plan', {
    model, context, kv,
    noMmprojOffload: visionOn,
    vision: visionOn,
    computerUse,
  }));
  if (answer.status === 'error' || answer.ok === false) {
    /* Stage 5C: the cause chain reads the host's reason first, the transport's failure sentence
       second, so a cut or refused price names itself instead of the generic line. */
    line.textContent = str(answer.reason) || str(answer.note) || str(answer.error)
      || (Number(answer.status) === 0 ? 'The host did not answer the price request in time.' : 'The host could not price this plan.');
    return;
  }
  paintPlanPlate(line, answer, computerUse);
}

/* Stage 3B: the structured memory breakdown. The sentence this plate replaces was one long string;
   every figure below comes from the moe-plan's own answer - the weights split by where they ride,
   the KV cache at the window asked for, the card's desktop reserve, the download size, the two
   totals against this machine's measurements, and one comfort verdict. The work mode names its
   cap out loud: "Work mode (80% load cap)". A plan without the breakdown fields falls back to the
   host's summary sentence, never to an empty plate. */
const PLAN_VERDICT_WORDS = {
  comfortable: 'Comfortable / Fast',
  balanced: 'Balanced / Hybrid',
  heavy: 'Heavy / Slow',
  wont_fit: 'Won\'t fit',
};

function paintPlanPlate(line, answer, computerUse) {
  const verdict = str(answer.verdict);
  /* Block 2: the crisp one-line summary the host prices for this exact plan. It leads the plate and
     stands in for the old multi-sentence essay whenever the structured breakdown is unavailable, so
     the "This computer" surface never prints a wall of text. */
  const oneline = str(answer.oneline);
  if (!verdict || !PLAN_VERDICT_WORDS[verdict]) {
    line.textContent = oneline || str(answer.summary) || 'The host named no summary for this plan.';
    return;
  }
  line.textContent = '';
  const plate = el('div', 'model-plan');
  const gib = (value) => (Number.isFinite(Number(value)) ? `${ONE(Number(value))} GiB` : '-');
  if (oneline) plate.append(el('div', 'model-plan__oneline', { text: oneline }));
  const grid = el('div', 'model-plan__grid');
  const chip = (label, value) => el('span', 'model-plan__chip', {}, [
    el('span', null, { text: label }),
    el('b', null, { text: value }),
  ]);
  grid.append(chip('Weights on card', gib(answer.weightsVramGiB)));
  grid.append(chip('Weights in RAM', gib(answer.weightsRamGiB)));
  if (answer.kvGiB !== null && answer.kvGiB !== undefined) grid.append(chip('KV cache', gib(answer.kvGiB)));
  grid.append(chip('System buffers', gib(answer.sysBuffersGiB)));
  grid.append(chip('Disk', gib(answer.diskGiB)));
  plate.append(grid);
  const vramTotalGiB = Number(answer.vramTotalBytes) > 0 ? Number(answer.vramTotalBytes) / (1024 * 1024 * 1024) : NaN;
  const totals = el('div', 'model-plan__totals', {}, [
    el('span', null, { text: `Total VRAM ${gib(answer.vramPlanGiB)}${Number.isFinite(vramTotalGiB) ? ` / ${ONE(vramTotalGiB)} GiB` : ''}` }),
    el('span', null, { text: `Total RAM ${gib(answer.ramPlanGiB)}${Number.isFinite(Number(answer.ramTotalGiB)) ? ` / ${ONE(Number(answer.ramTotalGiB))} GiB` : ''}` }),
  ]);
  plate.append(totals);
  /* HOTFIX: the "Work mode (80% load cap)" chip at the bottom of this plate was the duplicate -
     the Model setup card's Computer use segment is the one control that owns the mode, and the
     plan was priced FROM it, so the plate only reads as a second copy of the same switch. The
     verdict stands alone; the mode never repeats here. */
  const foot = el('div', 'model-plan__foot', {}, [
    el('span', 'model-plan__verdict', { 'data-verdict': verdict }, [el('span', '', { text: PLAN_VERDICT_WORDS[verdict] })]),
  ]);
  void computerUse;
  plate.append(foot);
  line.append(plate);
}

/* The thinking dropdown follows the run store: the drawer's pills and this select write the same
   value, so whenever the stored level changes from either side the other one paints it. */
function syncThinkingSelect() {
  const sel = document.querySelector('.model-setup__thinking');
  const level = str(inspector.thinking);
  if (sel && level && [...sel.options].some((o) => o.value === level)) sel.value = level;
}

/* Stage 5C: the Reasoning levels the SELECTED model actually supports. The host reads the model's
   own chat template and answers thinkingKind plus the exact level words it carries; this select
   repaints to exactly those levels, plus Off and Auto. A model with no reasoning support shows
   Off only - no invented Medium/Max rungs. The Loop (2 steps) door sits beside this select: it is
   the plain Off/On ask over the host's own preferredLoopPasses setting (0 or 2), and the host
   resolves the effective value per model - a model whose header declares no loop span simply
   ignores the ask, so the switch never promises passes a model cannot run. */
let reasoningProfileKey = '';
/* Stage 8: the Loop (2 steps) door only exists for a model whose own header declares a loop span.
   A dense or MoE file that cannot run loop passes never sees the control - the field hides instead
   of sitting on the card as a promise the engine will silently ignore. */
function paintLoopDoorVisibility(profile) {
  const door = document.querySelector('.model-setup__loop');
  if (!door) return;
  const field = door.closest('.model-setup__field');
  if (!field) return;
  const supported = !!profile && profile.ok === true
    && (Number(profile.loopPassesMax) > 0 || (str(profile.loopKind) !== '' && str(profile.loopKind) !== 'none'));
  field.hidden = !supported;
}

/* Perf Tier 1: the Expert-settings rows follow the selected model's own header. The MTP options
   disable with a hint on a headless model; the MoE trio hides on a dense one. No readable profile
   keeps everything offered: the controls are the person's standing choice, and the launch gate is
   the final word - a headless model refuses draft-mtp with a logged note, never a dead launch. */
function paintExpertCapability(profile) {
  const specSel = document.querySelector('.model-expert__select[data-expert-select="spec"], .model-expert__row[data-expert-row="spec"] select');
  if (!specSel) return;
  const readable = !!profile && profile.ok === true;
  const hasMtp = readable && profile.has_mtp === true;
  for (const option of [...specSel.options]) {
    if (option.value === 'mtp' || option.value === 'mtp+ngram-mod') option.disabled = readable && !hasMtp;
  }
  const hint = document.querySelector('.model-expert__spec-hint');
  if (hint) {
    hint.textContent = readable && !hasMtp
      ? 'This model carries no MTP heads: the built-in speculative modes are disabled for it.'
      : '';
  }
  const moeRow = document.querySelector('.model-expert__row[data-expert-row="moe"]');
  if (moeRow && readable) moeRow.hidden = profile.moe !== true;
}
async function paintModelReasoning() {
  const sel = document.querySelector('.model-setup__thinking');
  if (!sel) return;
  const model = selectedModelPath();
  if (!model) {
    paintLoopDoorVisibility(null);
    paintExpertCapability(null);
    return;
  }
  let profile = null;
  try {
    profile = obj(await api.post('/api/engine/model-profile', { model }));
  } catch { profile = null; }
  paintExpertCapability(profile && profile.ok === true ? profile : null);
  paintLoopDoorVisibility(profile && profile.ok === true ? profile : null);
  if (!profile || profile.ok !== true) {
    // An unreadable header offers the honest minimum: Off and Auto. Nothing is invented.
    if (reasoningProfileKey !== `${model}|none`) {
      reasoningProfileKey = `${model}|none`;
      sel.textContent = '';
      sel.append(el('option', '', { value: 'off', text: 'Off' }));
      sel.append(el('option', '', { value: 'auto', text: 'Auto' }));
      sel.value = 'auto';
    }
    return;
  }
  const kind = str(profile.thinkingKind) || 'none';
  const levels = arr(profile.thinkingLevels).map(str).filter(Boolean);
  const offered = [];
  if (kind === 'none' || !levels.length) {
    offered.push('off');
  } else if (kind === 'toggle') {
    offered.push('off', 'auto');
  } else {
    offered.push('off');
    for (const level of levels) {
      if (level !== 'off' && !offered.includes(level)) offered.push(level);
    }
    offered.push('auto');
  }
  const signature = `${model}|${kind}|${offered.join(',')}`;
  if (signature === reasoningProfileKey) {
    syncThinkingSelect();
    return;
  }
  reasoningProfileKey = signature;
  sel.textContent = '';
  for (const level of offered) {
    const word = level === 'auto' ? 'Auto' : level.charAt(0).toUpperCase() + level.slice(1);
    sel.append(el('option', '', { value: level, text: word }));
  }
  syncThinkingSelect();
  if (![...sel.options].some((o) => o.value === str(sel.value))) sel.value = offered[offered.length - 1];
}

/* Stage 5C: "Read pictures" follows the disk. The catalog row carries the projector this model
   auto-matched (mmproj_for: family stem, shard-stripped, or the folder's generic mmproj-BF16);
   with one beside the weights the toggle is enabled, without one it is disabled and says why -
   never the false "no vision file beside them" while a projector sits in that very folder. */
function paintVisionEnablement() {
  const box = document.querySelector('[data-testid="model-read-pictures"]');
  if (!box) return;
  const path = selectedModelPath();
  const variant = modelsLib.variants.find((v) => str(obj(v).absPath) === path || str(obj(v).id) === selectedModelId());
  const projector = str(obj(variant).mmproj);
  const field = box.closest('.model-setup__field--switch');
  const hidden = !projector;
  if (field && field.hidden !== hidden) field.hidden = hidden;
  if (box.disabled === projector) box.disabled = !projector;
  const wanted = !!projector && uiPref('readPictures', false) === true;
  const pressed = wanted ? 'true' : 'false';
  if (box.getAttribute('aria-pressed') !== pressed) box.setAttribute('aria-pressed', pressed);
  const title = projector
    ? `Vision projector beside the weights: ${projector}`
    : (path ? 'No vision projector sits beside this model file.' : 'Pick a model first.');
  if (box.title !== title) box.title = title;
}

/* ---------- the Hugging Face plate ----------
   A repository is asked once per opening, not polled: the listing is kilobytes of JSON but it is still
   somebody else's server, and it does not change while a person is reading the screen. The host caches
   the answer for the window, so pressing the button twice costs one request. */
/* What the plate holds between paints: the parsed packs of one repository, the shape its config.json
   described, and the filter the person last chose. A tick of the scheduler re-paints from here without
   asking huggingface.co again. */
let remoteState = { repo: '', shape: null, head: null, packs: [], projectors: [], extras: [], filter: 'all', open: false, groups: {}, hardware: null, ple: false, checkedAt: 0 };

/* The filter chips, cleaned up: the fit badges use the very words `fitReport` prints (Full GPU /
   Hybrid GPU+RAM / NVMe Lazy PLE / Exceeds Pool), the shape chips say how the weights run (MoE,
   Dense), and the purpose chips say what the person is buying (Coder, Vision, Embedding). "Ships a
   projector" and "Sharded" are gone - a projector shows up on every pack row that has one, and a
   shard count is a fact about the listing, not a reason to filter. */
const REMOTE_FILTERS = [
  { id: 'all', label: 'Everything' },
  { id: 'on-gpu', label: 'Full GPU' },
  { id: 'in-ram', label: 'Hybrid GPU+RAM' },
  { id: 'nvme', label: 'NVMe Lazy PLE' },
  { id: 'offload', label: 'Exceeds Pool' },
  { id: 'moe', label: 'MoE' },
  { id: 'dense', label: 'Dense' },
  { id: 'coder', label: 'Coder' },
  { id: 'vl', label: 'Vision' },
  { id: 'embedding', label: 'Embedding' },
];

/* Quick-pick repositories, refreshed for Stage 2 and each one re-checked against the huggingface.co
   API before it was written here (HTTP 200 and a download count; a repository that answers 401 - a
   gated Qwen3-VL among them - is not offered, because an offer to fail is not a preset). Stage 3B
   added the Qwen4 35B MoE chip, re-checked the same way (HTTP 200 on the model API). They cover
   the families this machine runs: Dense (Qwen3, DeepSeek-R1 distilled), MoE (Qwen3-Next, Qwen4,
   gpt-oss at two sizes), Coder (Qwen3-Coder), and Vision with an mmproj beside the weights
   (Qwen2.5-VL at two sizes, Gemma 3 4B). They are not a whitelist - the field takes any `org/name`
   and the engine is llama.cpp, so any llama.cpp-compatible GGUF is a guest here. */
const REMOTE_PRESETS = [
  { repo: 'unsloth/Qwen4-35B-A3B-GGUF', label: 'MoE Qwen4 35B' },
  { repo: 'unsloth/gemma-4-26B-A4B-it-GGUF', label: 'MoE Gemma 4 26B' },
  { repo: 'unsloth/gemma-4-E4B-it-GGUF', label: 'Vision Gemma 4 E4B' },
  { repo: 'ggml-org/Qwen3-4B-GGUF', label: 'Dense Qwen3 4B' },
  { repo: 'unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF', label: 'Dense DeepSeek-R1 Qwen3 8B' },
  { repo: 'unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF', label: 'MoE Qwen3-Next 80B' },
  { repo: 'unsloth/gpt-oss-20b-GGUF', label: 'MoE gpt-oss 20B' },
  { repo: 'ggml-org/gpt-oss-120b-GGUF', label: 'MoE gpt-oss 120B' },
  { repo: 'unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF', label: 'Coder Qwen3-30B' },
  { repo: 'ggml-org/Qwen2.5-VL-3B-Instruct-GGUF', label: 'Vision Qwen2.5-VL 3B' },
  { repo: 'unsloth/Qwen2.5-VL-7B-Instruct-GGUF', label: 'Vision Qwen2.5-VL 7B' },
  { repo: 'ggml-org/gemma-3-4b-it-GGUF', label: 'Vision Gemma 3 4B' },
];

/* The KV price the pack wall charges: the repository's own GGUF header - read once per repository
   through a bounded Range fetch and cached - declares the bytes per token, and the wall multiplies
   them by the window the calculator holds. When no header came back the answer is null, and the
   badge says "KV not counted" instead of charging zero for a cost that exists. */
function remoteKvGiB() {
  const head = obj(remoteState.head);
  if (str(head.status) !== 'ok') return null;
  const kv = str((document.querySelector('.model-calc__kv') || {}).value) || 'f16';
  const rate = kv === 'q8_0' ? finite(head.bytesPerTokenQ8, 0)
    : kv === 'q4_0' ? finite(head.bytesPerTokenQ4, 0)
    : finite(head.bytesPerTokenF16, 0);
  if (rate <= 0) return null;
  const ctxBox = document.querySelector('.model-calc__context');
  const ctx = Math.max(512, Math.min(1048576, finite(ctxBox && ctxBox.value, 32768) || 32768));
  return (rate * ctx) / (1024 * 1024 * 1024);
}
/* One pack, one line: what it is, what it costs, whether this disk has it, and the door that changes
   that. The quant is the headline because the quant is the decision; the file name is a tooltip for the
   person who wants to know exactly which bytes a button would fetch. */
function remotePackRow(pack) {
  const item = el('div', 'model-remote__row', { role: 'listitem' });
  const tags = categoriesFor(pack, remoteState.shape, remoteState.hardware, { ple: remoteState.ple, kvGiB: remoteKvGiB() });
  const title = el('div', 'model-remote__file', { text: pack.label, title: pack.parts.map((p) => p.file).join('\n') });
  item.append(title);
  const meta = el('div', 'model-remote__meta');
  meta.append(el('span', 'model-remote__size', { text: humanBytes(pack.bytes) }));
  if (pack.shardCount > 1) {
    meta.append(el('span', `model-remote__state${pack.complete ? '' : ' is-diff'}`, {
      text: pack.complete ? `${pack.shardCount} parts` : `incomplete: ${pack.parts.length} of ${pack.shardCount} parts in the repository`,
    }));
  }
  /* The MoE badge: the family claim stands on its own when the repository named no expert count
     (a tag-only claim), so the chip never reads "MoE 0 experts" beside a model that IS one. */
  if (tags.includes('moe')) {
    const experts = finite(remoteState.shape.experts, 0);
    meta.append(el('span', 'model-remote__state is-here', { text: experts > 0 ? `MoE ${experts} experts` : 'MoE' }));
  }
  if (tags.includes('dense')) meta.append(el('span', 'model-remote__state', { text: 'dense' }));
  /* What the pack is for, when its own name says so: a Coder build, an embedding model, a vision (VL)
     build. The architecture answers how the weights run; this answers what the person is downloading. */
  const family = familyOf(`${pack.folder || ''} ${(pack.parts[0] && pack.parts[0].name) || ''} ${pack.label || ''}`);
  if (family) meta.append(el('span', 'model-remote__state', { text: family }));
  /* The vision badge: a pack whose repository ships a projector beside the weights says so on the
     row itself, so the pair decision is visible before the click, not only inside it. */
  if (pack.projector) meta.append(el('span', 'model-remote__state is-here', { text: 'vision pair' }));
  /* One hardware verdict per pack, from this machine's own RAM and VRAM - never a per-file verdict,
     because a sharded pack is one model spread over several files. The report adds the KV shape when
     the repository's own metadata carries one and names the offload rule a MoE pack would run; the
     PLE fact comes from the repository discovery, so a pack that only fits via NVMe lazy loading
     gets its own badge. */
  const fit = fitFor(pack.bytes, remoteState.hardware, { moe: tags.includes('moe'), ple: remoteState.ple, kvGiB: remoteKvGiB() });
  meta.append(el('span', `model-remote__state${fit.id === 'fits' ? ' is-here' : fit.id === 'large' ? ' is-diff' : ''}`, { text: fit.label }));
  meta.append(el('span', `model-remote__state${pack.onDisk ? (pack.sameSize ? ' is-here' : ' is-diff') : ''}`, {
    text: pack.onDisk ? (pack.sameSize ? 'on this disk' : 'here, different size') : 'not on this disk',
  }));
  item.append(meta);
  // The arithmetic behind the badge, spelled once per row: weights + KV vs the card room and the RAM
  // room, in GiB - so "Hybrid GPU+RAM" is never a mystery word.
  const breakdown = fitBreakdown(fit);
  if (breakdown) item.append(el('div', 'model-remote__fit xs muted', { text: breakdown }));

  const actions = el('div', 'model-remote__actions');
  /* The mmproj question, asked where it belongs: on the download card of a repository that ships a
     vision projector. A language half alone answers prose about a picture it never saw, so the card
     offers both halves as one decision and names the projector file, its size, and that it lands
     beside the weights where the next raise reads it. */
  let mmprojBox = null;
  if (pack.complete && !pack.onDisk && pack.projector && !pack.projector.onDisk) {
    mmprojBox = el('button', 'st-switch model-remote__mmproj__box', {
      type: 'button',
      'aria-pressed': 'false',
      'aria-label': 'Download the vision projector too',
    });
    const ask = el('label', 'model-remote__mmproj', {}, [
      mmprojBox,
      el('span', 'xs', { text: `Download the vision projector too - ${pack.projector.name} (${humanBytes(pack.projector.bytes)}), paired beside these weights` }),
    ]);
    item.append(ask);
  }
  if (pack.onDisk && pack.diskPaths.length) {
    const check = el('button', 'st-btn model-remote__check', { type: 'button', text: 'Read header' });
    check.addEventListener('click', () => void remoteCheck(pack.diskPaths[0], check, item));
    actions.append(check);
  } else if (pack.complete) {
    const get = el('button', 'st-btn model-remote__get', { type: 'button', text: pack.shardCount > 1 ? `Download ${pack.shardCount} parts` : 'Download' });
    get.addEventListener('click', () => void remoteFetchParts(pack, get, mmprojBox && mmprojBox.getAttribute('aria-pressed') === 'true'));
    actions.append(get);
  }
  item.append(actions);

  /* The projector that belongs to this pack - but only where there is a projector story to tell. A
     repository that ships none says so once, in its own headline; repeating "no projector here" on all
     twenty-six rows is noise that hides the one fact worth reading. */
  if ((remoteState.projectors || []).length > 0) {
    const pairLine = el('div', 'model-remote__facts');
    if (pack.projector) {
      pairLine.textContent = `projector: ${pack.projector.name} (${humanBytes(pack.projector.bytes)})${pack.projector.onDisk ? ', on this disk' : ''}`;
    } else if (!mmprojBox) {
      pairLine.textContent = 'no projector for this quant';
      const pair = el('button', 'st-btn model-remote__pair', { type: 'button', text: 'Pair a projector' });
      pair.addEventListener('click', () => void remotePair(pack, pairLine));
      actions.append(pair);
    }
    if (pairLine.textContent) item.append(pairLine);
  }
  return item;
}

/* The pairing door: the projectors this repository ships, plus the ones already on this disk. Nothing is
   invented here - if the repository has no projector and the disk has none, the line says exactly that
   instead of offering an empty list. */
async function remotePair(pack, line) {
  /* Everything this repository listed as a projector, on disk or not. Nothing is invented: if the
     repository ships none, the line says so and the pack stays text only. */
  const choices = (remoteState.projectors || []).slice(0, 8);
  if (!choices.length) {
    line.textContent = `${pack.label}: this repository ships no projector and this disk holds none. A vision pair needs both halves; until one is fetched, this pack answers text only.`;
    return;
  }
  const named = choices.map((p) => `${p.name} (${humanBytes(p.bytes)}${p.onDisk ? ', on disk' : ', in the repository'})`);
  line.textContent = `${pack.label} has no projector of its own. Projectors this repository knows: ${named.join('; ')}. Pick the one whose precision matches the pack.`;
}

/* A pack is fetched as the whole pack: every shard it needs, one after another, into this host's own
   models folder. Half a pack is not a model. When the card's vision prompt was checked, the mmproj
   travels with it as the last file of the same decision - a vision pair is not complete without both
   halves, and the projector lands beside the weights where the engine's own scan reads it. */
async function remoteFetchParts(pack, button, alsoProjector) {
  const screen = document.querySelector('.main__body[data-screen="models"]');
  if (!screen) return;
  const repo = str(screen.querySelector('.model-remote__repo').value).trim();
  const shape = screen.querySelector('.model-remote__shape');
  button.disabled = true;
  let started = 0;
  let into = '';
  const files = pack.parts.slice();
  if (alsoProjector && pack.projector && !pack.projector.onDisk) files.push(pack.projector);
  for (const part of files) {
    const answer = obj(await api.post('/api/models/remote/download', { repo, file: part.file }));
    if (str(answer.status) !== 'started' && str(answer.status) !== 'running') {
      button.disabled = false;
      button.textContent = 'Download';
      shape.textContent = hostErrorWithGateHint(answer, `${part.file} could not be started`);
      return;
    }
    started += 1;
    into = str(answer.into) || into;
  }
  button.textContent = `Fetching ${started} file${started === 1 ? '' : 's'}`;
  shape.textContent = `${pack.label}: ${started} file${started === 1 ? '' : 's'} are being fetched into ${into}${alsoProjector ? ' - weights and vision projector together; the next engine raise reads the pair' : ''}. The row turns into a loaded model when the bytes are complete.`;
  /* The 202 above only says the fetch STARTED: a gated repository's 401/403, a dead CDN or a torn
     stream lands after it, and a button frozen on "Fetching..." hides all of it. The status door is
     polled until every file settles, so a failed fetch comes back to the surface with the host's own
     reason and a completed pack turns the row into a loaded model. */
  watchRemoteFetches(pack, repo, button, shape, files.map((p) => str(p.file)).filter(Boolean));
}

/* The fetch watcher: the download door answers 202 "started" and runs the bytes detached, so the
   outcome is read back from the status door instead of being waited for on the wire. One poll per
   settled cycle; the first failure ends the watch with the host's sentence (gated codes carry the
   repair hint), a completed pack re-reads the census so the row turns into a loaded model, and the
   watch stands down when the screen goes away or the deadline (six hours - a 54 GB fetch runs for
   hours on a slow link) is spent. */
function watchRemoteFetches(pack, repo, button, shape, files) {
  if (!files.length) return;
  const deadline = Date.now() + 6 * 60 * 60 * 1000;
  const settle = (word) => {
    button.disabled = false;
    button.textContent = 'Download';
    if (shape && word) shape.textContent = word;
  };
  const poll = async () => {
    if (!document.querySelector('.main__body[data-screen="models"]')) return;
    if (Date.now() > deadline) {
      settle(`${pack.label}: the fetch status stopped answering; the row re-reads on the next census.`);
      return;
    }
    const states = [];
    for (const file of files) {
      const answer = obj(await api.post('/api/models/remote/download/status', { repo, file }));
      states.push({ file, phase: str(answer.status), reason: str(answer.reason) || str(answer.error) });
    }
    const failed = states.find((s) => s.phase === 'failed' || s.phase === 'cancelled');
    if (failed) {
      settle(hostErrorWithGateHint({ reason: failed.reason }, `${failed.file} could not be fetched`));
      return;
    }
    if (states.every((s) => s.phase === 'done')) {
      settle(`${pack.label} landed on this disk; the census re-reads the row below.`);
      void paintRemote(true);
      return;
    }
    setTimeout(() => void poll(), 2500);
  };
  setTimeout(() => void poll(), 2500);
}

async function remoteCheck(path, button, meta) {
  if (!path) return;
  button.disabled = true;
  const answer = obj(await api.post('/api/models/remote/check', { path }));
  button.disabled = false;
  if (str(answer.status) !== 'ok') {
    button.textContent = 'Header unreadable';
    meta.append(el('span', 'model-remote__state is-diff', { text: hostError(answer, 'the file could not be opened') }));
    return;
  }
  const keys = arr(answer.keys).map((k) => `${str(obj(k).key)}=${typeof obj(k).value === 'number' ? obj(k).value : str(obj(k).value)}`);
  const experts = arr(answer.expertKeys).map((k) => `${str(obj(k).key)}=${obj(k).value}`);
  button.textContent = 'Read header';
  meta.append(el('span', 'model-remote__facts', {
    text: keys.join('  ') + (experts.length ? `   MoE: ${experts.join(', ')}` : '   dense: no expert keys in the header'),
  }));
}


/* The machine the packs are judged against. "Fits the GPU" and "needs offload" are different offers, and
   the only honest way to tell them apart is the hardware this host reports - not a guess about what a
   45 GiB pack usually does. */
async function remoteHardware() {
  if (remoteState.hardware) return remoteState.hardware;
  const hw = obj(await api.get('/api/hardware'));
  const mem = obj(hw.memory);
  const gpu = obj(hw.gpu);
  const budget = obj(hw.budget);
  /* The host spells video memory in bytes (`vram_total_bytes`) and system memory in gigabytes
     (`totalGb`, binary GiB), because the two come from different calls underneath. Reading a key
     that is not there answers zero, and zero silently turns "Full GPU" into a filter that never
     matches. The OS reserve rides too: the Hybrid GPU+RAM verdict charges Windows' held-back RAM
     against the installed total, exactly as the launch budget in Rust does. */
  const vramBytes = finite(gpu.vram_total_bytes, 0);
  remoteState.hardware = {
    ramGb: finite(mem.totalGb, 0),
    freeRamGb: finite(mem.freeGb, 0),
    osReserveGiB: finite(budget.osReserveGiB, 0),
    vramGb: vramBytes > 0 ? vramBytes / (1024 * 1024 * 1024) : 0,
  };
  return remoteState.hardware;
}

/* The plate is compact by default in a way that follows the decision: the quants are folded into their
   bit-distribution groups below, and the group holding the largest pack this machine can put on the
   card is the one that opens. */

/* The quant wall, folded. A twenty-six-row ladder of quants is a reference sheet, not a reading list,
   and Stage 1's flat "show eight / show all" cut it at an arbitrary row - it could hide the one quant
   this card fits. The wall is now three collapsible groups by bit distribution (1-2 bit Ultra-Compact,
   3-4 bit Balanced, 5-8 bit High Precision, plus an honest fourth for names that carry no readable
   width): each header states how many quants the group holds and the smallest-to-largest total the
   packs in it weigh, and opening it lays out the quant names with their exact total shard size and the
   Full GPU / Hybrid GPU+RAM / NVMe Lazy PLE / Exceeds Pool badge. The group with the largest pack
    this machine can put fully
   on the card opens itself - the group a person here is actually shopping in; with no hardware figure
   no group is opened over the other. */
function groupQuants(rows) {
  const groups = new Map();
  for (const pack of rows) {
    const id = bitGroupOf(pack.label || pack.quant || '');
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(pack);
  }
  return groups;
}

function defaultOpenGroup(rows) {
  /* Block 2: the group that opens is the one holding the pack the advisor recommends - the largest
     quant this machine can serve, counting the hybrid GPU+RAM placement a MoE really runs. The old
     rule opened only the group holding a FULL-GPU fit, so on a 16 GB card it opened the ultra-compact
     group (an IQ2 that barely fits) and never the balanced group holding the Q4_K_XL hybrid pack the
     machine serves comfortably. The advisor is the one yardstick now. */
  const rec = recommendQuant(rows, remoteState.hardware, { moe: (remoteState.shape || {}).moe === true, ple: remoteState.ple, kvGiB: remoteKvGiB() });
  if (!rec) return '';
  return bitGroupOf(rec.pack.label || rec.pack.quant || '');
}

function paintRemoteList() {
  const screen = document.querySelector('.main__body[data-screen="models"]');
  if (!screen) return;
  const box = screen.querySelector('.model-remote__list');
  const bar = screen.querySelector('.model-remote__filters');
  if (!box || !bar) return;
  bar.replaceChildren(...REMOTE_FILTERS.map((f) => {
    const chip = el('button', `st-btn model-remote__filter${remoteState.filter === f.id ? ' is-on' : ''}`, { type: 'button', text: f.label });
    chip.addEventListener('click', () => { remoteState.filter = f.id; paintRemoteList(); });
    return chip;
  }));
  const rows = remoteState.packs.filter((pack) => remoteState.filter === 'all'
    || categoriesFor(pack, remoteState.shape, remoteState.hardware, { ple: remoteState.ple, kvGiB: remoteKvGiB() }).includes(remoteState.filter));
  if (!rows.length) {
    box.replaceChildren(el('div', 'model-remote__empty', { text: 'no pack of this repository falls in that category' }));
    return;
  }
  const groups = groupQuants(rows);
  const autoOpen = defaultOpenGroup(rows);
  const nodes = [];
  /* Block 3: the quantization advisor's headline under the refined priority - the highest-quality pack
     that fits the card whole, else the Q4/Q5 sweet spot over a massive Q8 spill, else the largest
     hybrid the pool holds - counted over EVERY pack in the repository (not just the filtered rows), so
     the recommendation is stable while the filters move. The alternates ride beside it in one quiet
     line, so the Q8 and IQ2 options stay clearly listed instead of hidden behind the headline. */
  const rec = recommendQuant(remoteState.packs, remoteState.hardware, { moe: (remoteState.shape || {}).moe === true, ple: remoteState.ple, kvGiB: remoteKvGiB() });
  if (rec) {
    const recLabel = str(rec.pack.label || rec.pack.quant || 'this pack');
    const modeWord = rec.mode === 'gpu' ? 'Full GPU' : 'Hybrid GPU+RAM';
    const sweetTag = rec.sweetSpot ? ' - sweet spot' : '';
    const altName = (p) => (p ? str(p.label || p.quant || '') : '');
    const altParts = [];
    if (rec.bestGpu && altName(rec.bestGpu) !== recLabel) altParts.push(`${altName(rec.bestGpu)} full GPU ${humanBytes(rec.bestGpu.bytes)}`);
    if (rec.bestSweet && altName(rec.bestSweet) !== recLabel) altParts.push(`${altName(rec.bestSweet)} sweet spot`);
    if (rec.bestHybrid && altName(rec.bestHybrid) !== recLabel) altParts.push(`${altName(rec.bestHybrid)} max quality ${humanBytes(rec.bestHybrid.bytes)}`);
    const recChildren = [el('div', 'model-remote__rec-main', {}, [
      el('span', 'model-remote__rec-label xs muted', { text: 'Recommended' }),
      el('b', 'model-remote__rec-quant', { text: recLabel }),
      el('span', 'model-remote__rec-fit xs muted', { text: `${humanBytes(rec.pack.bytes)} - ${modeWord}${sweetTag}` }),
    ])];
    if (altParts.length) recChildren.push(el('div', 'model-remote__rec-alts xs muted', { text: `Also: ${altParts.join(' - ')}` }));
    nodes.push(el('div', 'model-remote__rec', { role: 'note' }, recChildren));
  }
  for (const spec of BIT_GROUPS) {
    const inGroup = groups.get(spec.id);
    if (!inGroup || !inGroup.length) continue;
    const opened = remoteState.groups[spec.id] === undefined ? spec.id === autoOpen : remoteState.groups[spec.id] === true;
    const wrap = el('div', 'model-remote__bitgroup');
    const head = el('button', `st-btn model-remote__bitgroup__head${opened ? ' is-open' : ''}`, {
      type: 'button',
      'aria-expanded': opened ? 'true' : 'false',
    });
    const sizes = inGroup.map((pack) => pack.bytes).filter((n) => Number.isFinite(n) && n > 0);
    const smallest = sizes.length ? humanBytes(Math.min(...sizes)) : 'size unknown';
    const largest = sizes.length ? humanBytes(Math.max(...sizes)) : 'size unknown';
    head.append(el('span', 'model-remote__bitgroup__label', { text: spec.label }));
    head.append(el('span', 'model-remote__bitgroup__count xs muted', { text: `${inGroup.length} quant${inGroup.length === 1 ? '' : 's'}` }));
    head.append(el('span', 'model-remote__bitgroup__range xs muted', { text: smallest === largest ? smallest : `${smallest} - ${largest}` }));
    /* The collapse affordance is the same crisp chevron every other collapsible on this page wears -
       it points down while the group is open and turns to the right while it is shut (the head's own
       aria-expanded drives the turn in components.css), never a + / - glyph. */
    const caret = uiIcon('chevron', 14);
    caret.classList.add('model-remote__bitgroup__caret', 'model-caret-svg');
    caret.setAttribute('aria-hidden', 'true');
    head.append(caret);
    const body = el('div', 'model-remote__bitgroup__body', { hidden: opened ? null : 'true' });
    head.addEventListener('click', () => {
      remoteState.groups[spec.id] = !(remoteState.groups[spec.id] === undefined ? spec.id === autoOpen : remoteState.groups[spec.id] === true);
      paintRemoteList();
    });
    if (opened) for (const pack of inGroup) body.append(remotePackRow(pack));
    wrap.append(head, body);
    nodes.push(wrap);
  }
  box.replaceChildren(...nodes);
}

/* The preflight line under the repository shape: the license badge, the shard / mmproj / mtp / ple
   discovery, the commit SHA every download is pinned to, and the chat-template scan. Each fact comes from
   the host's answer; a fact the host did not carry is left out rather than painted as a guess. The Qwen
   Community License carries a Condition 2 that the badge flags as a warning, and a flagged chat template
   names the override the person can use instead of loading the repository's own. */
function paintRemotePreflight(screen, answer) {
  const block = screen.querySelector('.model-remote__preflight');
  if (!block) return;
  block.textContent = '';
  const license = str(answer.license);
  const licenseKind = str(answer.licenseKind);
  if (license) {
    block.append(el('span', `model-remote__license${licenseKind === 'qwen-community' ? ' is-warn' : ''}`, { text: license }));
    if (licenseKind === 'qwen-community') {
      block.append(el('span', 'model-remote__license__note', { text: 'Qwen Community License 1.0 - Condition 2 limits commercial use; read it before shipping' }));
    }
  }
  const discovery = obj(answer.discovery);
  const shards = arr(discovery.shards);
  if (shards.length) {
    const parts = shards.reduce((n, g) => n + (Number(g.total) || 0), 0);
    block.append(el('span', 'model-remote__license', { text: `${shards.length} shard group${shards.length === 1 ? '' : 's'} (${parts} parts)` }));
  }
  if (str(discovery.mmproj)) block.append(el('span', 'model-remote__license', { text: `mmproj ${str(discovery.mmproj)}` }));
  if (str(discovery.mtp)) block.append(el('span', 'model-remote__license', { text: `MTP ${str(discovery.mtp)}` }));
  if (str(discovery.ple)) block.append(el('span', 'model-remote__license', { text: `PLE ${str(discovery.ple)}` }));
  const commitSha = str(answer.commitSha);
  if (commitSha) block.append(el('span', 'model-remote__license', { text: `pinned to ${commitSha}` }));
  const scan = obj(answer.chatTemplate);
  if (scan.status === 'suspicious' && arr(scan.suspicious).length) {
    block.append(el('span', 'model-remote__license is-warn', { text: `chat template flagged: ${arr(scan.suspicious).join(', ')}` }));
    block.append(el('span', 'model-remote__license__note', { text: 'override with --chat-template-file before loading' }));
  }
}

async function paintRemote(force) {
  const screen = document.querySelector('.main__body[data-screen="models"]');
  if (!screen) return;
  const box = screen.querySelector('.model-remote__list');
  const shape = screen.querySelector('.model-remote__shape');
  const input = screen.querySelector('.model-remote__repo');
  if (!box || !shape || !input) return;
  const repo = str(input.value).trim();
  if (!repo) {
    shape.textContent = 'name a repository as org/name first';
    return;
  }
  // Filled already for this repository: a scheduler tick must not re-ask the network.
  if (!force && box.childElementCount > 0 && str(input.dataset.asked) === repo) return;
  shape.textContent = `reading ${repo}...`;
  const answer = obj(await api.post('/api/models/remote', { repo }));
  if (str(answer.status) !== 'ok') {
    shape.textContent = hostErrorWithGateHint(answer, `${repo} did not answer`);
    box.replaceChildren();
    return;
  }
  input.dataset.asked = repo;
  const s = obj(answer.shape);
  const discovery = obj(answer.discovery);
  const grouped = groupPacks(arr(answer.files).map((row) => ({
    file: row.file, bytes: row.bytes, onDisk: row.onDisk, sameSize: row.sameSize, path: row.path, diskBytes: row.diskBytes,
  })));
  remoteState = {
    repo: repo,
    shape: s,
    head: obj(answer.head),
    packs: grouped.packs,
    projectors: grouped.projectors,
    extras: grouped.extras,
    filter: remoteState.filter || 'all',
    groups: {},
    hardware: await remoteHardware(),
    ple: str(discovery.ple) !== '',
    checkedAt: remoteState.checkedAt || 0,
  };
  /* HOTFIX: the architecture string is MoE evidence too - a shape that reads `qwen3moe` or the
     expert family's `qwen4exp` IS a mixture of experts, and the summary must never say
     "dense model - qwen4exp". The architecture is tested on its own: the short suffix only stands
     at the end of the family word. The expert count prints only when the repository actually
     named one. */
  const shapeMoe = s.moe === true
    || /moe/i.test(String(s.architecture || ''))
    || /exp/i.test(String(s.architecture || ''))
    || /moe/i.test(String(s.modelType || ''));
  const kind = shapeMoe
    ? (finite(s.experts, 0) > 0
      ? `mixture of experts, ${finite(s.experts, 0)} routed with ${finite(s.expertsActive, 0)} active`
      : 'mixture of experts (MoE)')
    : 'dense model';
  const sharded = grouped.packs.filter((p) => p.shardCount > 1).length;
  shape.textContent = `${kind} - ${str(s.architecture) || str(s.note) || 'architecture unnamed'} - ${grouped.packs.length} packs from ${arr(answer.files).length} files`
    + `${sharded ? `, ${sharded} sharded` : ''}${grouped.projectors.length ? `, ${grouped.projectors.length} projector file${grouped.projectors.length === 1 ? '' : 's'}` : ', no projector in this repository'} - ${str(answer.note)}`;
  paintRemotePreflight(screen, answer);
  paintRemoteList();
}

/* What the engine is configured to serve, read from the file itself rather than from the name in the
   config. When the file is gone the host's answer says so, and the screen repeats it instead of letting
   the person press Start and read a worker's stderr. */
async function paintConfiguredModel() {
  const screen = document.querySelector('.main__body[data-screen="models"]');
  const line = screen ? screen.querySelector('.model-remote__config') : null;
  if (!line) return;
  // The screen ticks every four seconds; a header read is a megabyte of disk, so this question is asked
  // once every half minute at most. The cooldown latches on EVERY answer, including the honest 200
  // unconfigured payload, so an empty configuration never causes a cold-start console 400 or a tick storm.
  const now = Date.now();
  if (now - remoteState.checkedAt < 30000) return;
  remoteState.checkedAt = now;
  const answer = obj(await api.post('/api/models/remote/check', {}));
  line.classList.remove('is-missing');
  if (str(answer.status) === 'ok') {
    const name = str(answer.path).split(/[\\/]/).pop();
    const arch = arr(answer.keys).find((k) => str(obj(k).key) === 'general.architecture');
    const layers = arr(answer.keys).find((k) => str(obj(k).key).endsWith('.block_count'));
    line.textContent = `the engine is configured to serve ${name} - ${humanBytes(answer.bytes)}`
      + `${arch ? `, ${str(obj(arch).value)}` : ''}${layers ? `, ${finite(obj(layers).value, 0)} layers` : ''}`
      + `${answer.moe === true ? ', a mixture of experts' : ''}`;
    return;
  }
  /* "No local model configured" is a state, not an error banner. The host answers 200 with
     `status: "unconfigured"`; the older 400 spelling is still accepted for a mixed-version window.
     A weights file that EXISTS but cannot be read still warns, with the host's real reason. */
  const hostReason = str(answer.reason) || str(answer.error);
  if (str(answer.status) === 'unconfigured' || (num(answer.status, 0) === 400 && /no model file was named/i.test(hostReason))) {
    line.classList.remove('is-missing');
    line.textContent = '';
    /* The configuration names no weights, and nothing about it changes until a load, an unload or a
       folder add moves it (those doors reset checkedAt to zero). Park the cooldown for five minutes. */
    remoteState.checkedAt = Date.now() + 300000;
    return;
  }
  line.classList.add('is-missing');
  line.textContent = `${hostReason || str(answer.error) || 'the configured weights could not be read'} - pick a file in Model setup and press Load model to point the engine at a file that exists.`;
}

/* The route entry and the scheduler tick can land in the same instant, and a full pass walks nine
   sub-reads (engine card, repository, hardware, configured model, folders, calculator list, hw card,
   primary button, the plate itself). One full pass every 1500 ms serves both callers; a forced call -
   a load, an unload, a folder add or remove, a channel change - always walks, because the person just
   moved the thing this screen describes. */
let modelsPaintStartedAt = 0;

async function paintModels(force = false) {
  const screen = document.querySelector('.main__body[data-screen="models"]');
  if (!screen) return null;
  const now = Date.now();
  if (!force && now - modelsPaintStartedAt < 1500) {
    return plate('models', (answer) => renderModels(screen, answer), async () => api.get('/api/models'), () => screen, 3000);
  }
  modelsPaintStartedAt = now;
  // The engine card is static structure (load mode, MTP, tier, port) that belongs on this screen from the
  // first frame. Mounting it here instead of waiting for the two-second engine poll keeps the launch shelf
  // visible within the render budget; the poll keeps the card's live state fresh afterwards.
  placeEngine();
  // The repository plate fills itself once per opening; `false` means "only if nobody has asked for this
  // repository yet", so the four-second tick of this screen never turns into a request to huggingface.co.
  void paintRemote(false);
  // The disk rows carry the same hardware verdict as the repository rows, and the reading is cached, so
  // asking here costs one request per window and gives both halves of the screen one yardstick.
  void remoteHardware();
  void paintConfiguredModel();
  // Stage 3B: the scan-folder bar and the calculator's model list ride the same tick. The folder
  // read is one small route; the model list refreshes only when the set of files actually changed.
  void paintModelPaths();
  void refreshCalcModels();
  // Stage 5B: the "This computer" card and the primary button follow the same tick; both read the
  // host's own doors and repaint only when the answer actually moved.
  void paintHwCard();
  void paintModelPrimary();
  paintBackendVisibility();
  return plate('models', (answer) => renderModels(screen, answer), async () => api.get('/api/models'), () => screen, 3000);
}

/* Stage 8 + Night Stage B: the local-only controls used to vanish while the external provider
   answered, which locked the person out of the very card that explains the switch. The card now
   stays on screen and carries one honest inline note instead: the external API is active, the local
   controls stay editable, and the next embedded raise returns to them. */
function paintBackendVisibility() {
  const screen = document.querySelector('.main__body[data-screen="models"]');
  if (!screen) return;
  screen.dataset.backend = engineBackend === 'external' ? 'external' : 'local';
  const hw = screen.querySelector('.model-hw');
  if (!hw) return;
  let note = hw.querySelector('.model-hw__external-note');
  if (engineBackend === 'external') {
    if (!note) {
      note = el('div', 'model-hw__external-note xs muted', {
        role: 'status',
        text: 'External API active - the provider answers chat while the local engine rests; these local controls stay editable and the next embedded raise returns to them.',
      });
      hw.append(note);
    }
  } else if (note) {
    note.remove();
  }
}

/* ---- Stage 3B: the scan-folder bar and the live budget calculator --------------------
   Both live on the Models screen and both read the host's own doors: the bar through
   GET/POST /api/models/paths, the calculator through POST /api/engine/moe-plan with a named
   window shape. Every string that reaches this screen goes in through textContent - folder
   paths and file names from the disk are data here, never markup. */

/* Stage 9: the scan-root list carries a signature like every other guarded surface. The four-second
   Models tick used to wipe and rebuild the roots on every call even when the disk had not moved -
   node churn the MutationObserver trap flags as flicker. The signature names exactly what the rows
   would show (path, kind, GGUF count and bytes); a matching tick touches nothing. */
let modelPathsSig = '';
async function paintModelPaths() {
  const screen = document.querySelector('.main__body[data-screen="models"]');
  const host = screen && screen.querySelector('.model-scanbar__roots');
  if (!host) return;
  const answer = await api.get('/api/models/paths');
  if (!answer || answer.ok === false) return;
  const roots = arr(answer.roots);
  const addedPaths = new Set(arr(answer.added).map((row) => str(obj(row).path)));
  const sig = roots.map((root) => {
    const row = obj(root);
    return `${str(row.path)}:${str(row.kind)}:${Number(row.gguf)}:${Number(row.bytes)}`;
  }).join('|') + '#' + [...addedPaths].sort().join(',');
  if (sig === modelPathsSig) return;
  modelPathsSig = sig;
  host.textContent = '';
  for (const root of roots) {
    const row = obj(root);
    const path = str(row.path);
    if (!path) continue;
    const line = el('div', 'model-scanbar__root');
    line.setAttribute('role', 'listitem');
    const kind = str(row.kind);
    const gguf = Number(row.gguf);
    const bytes = Number(row.bytes);
    const gib = Number.isFinite(bytes) && bytes > 0 ? ONE(bytes / (1024 * 1024 * 1024)) : '0';
    /* Stage 8: the path and its facts are two spans, not one string. The old single span let a long
       folder path push "57.1 GiB" past the row's right edge, where the ellipsis ate it - the size
       was the part worth reading and it was the part that vanished. The path truncates; the meta
       stays whole beside the Remove button. */
    line.append(el('span', 'model-scanbar__root-path xs', { text: path, title: path }));
    line.append(el('span', 'model-scanbar__root-meta xs muted', { text: `${kind}, ${Number.isFinite(gguf) ? gguf : 0} GGUF, ${gib} GiB` }));
    if (addedPaths.has(path)) {
      const drop = el('button', 'st-btn model-scanbar__drop xs', { type: 'button', text: 'Remove', title: path });
      drop.addEventListener('click', () => {
        api.post('/api/models/paths', { action: 'remove', path }).then((result) => {
          const note = screen && screen.querySelector('.model-scanbar__note');
          if (note) note.textContent = str(obj(result).note) || (obj(result).ok === false ? 'The host refused this request.' : '');
          void paintModelPaths();
          void paintModels(true);
        });
      });
      line.append(drop);
    }
    host.append(line);
  }
  if (!roots.length) host.append(el('div', 'model-scanbar__root xs muted', { text: 'No weight folders found.' }));
}

async function addModelFolder(input) {
  const path = input.value.trim();
  const note = document.querySelector('.main__body[data-screen="models"] .model-scanbar__note');
  if (!path) {
    if (note) note.textContent = 'Name a folder first.';
    return;
  }
  const answer = await api.post('/api/models/paths', { action: 'add', path });
  if (note) note.textContent = str(obj(answer).note) || (obj(answer).ok === false ? 'The host refused this request.' : '');
  if (obj(answer).ok !== false) input.value = '';
  /* A new scan folder may carry the weights the engine is configured for: drop the configured-model
     cooldown so its row re-reads instead of staying parked on the old refusal. */
  remoteState.checkedAt = 0;
  void paintModelPaths();
  void paintModels(true);
}

/* The calculator's model list. The select repaints only when the set of ids actually changed, so
   the four-second tick never steals a choice mid-reprice. The loaded model wins the default pick;
   with no engine state the first row on disk stands in. Stage 5B: the key starts as null, so the
   very first refresh always runs - even on an empty disk - and the setup card, the sentence and the
   primary button paint from it instead of inheriting an empty state. */
let calcModelKey = null;
async function refreshCalcModels() {
  const select = document.querySelector('.model-calc__model');
  if (!select) return;
  const lib = obj(await api.get('/api/models'));
  const variants = arr(lib.variants).map(obj).filter((v) => str(v.id));
  const key = variants.map((v) => str(v.id)).join('|');
  if (key === calcModelKey) { void paintModelPrimary(); paintVisionEnablement(); paintPleWarning(); return; }
  calcModelKey = key;
  modelsLib.variants = variants;
  const keep = select.value;
  select.textContent = '';
  /* Stage 5B: the setup dropdown is fed from the same answer, one option per file. Its value is the
     file id (the load door's key) and its dataset carries the absolute path (the price door's key),
     so one selection drives both halves of the screen. */
  const setupSel = document.querySelector('.model-setup__model');
  if (setupSel) setupSel.textContent = '';
  for (const v of variants) {
    const label = `${str(v.name) || str(v.id)} (${str(v.quant) || 'unknown'})`;
    select.append(el('option', '', { value: str(v.absPath) || str(v.id), text: label }));
    if (setupSel) {
      const opt = el('option', '', { value: str(v.id), text: label });
      opt.dataset.path = str(v.absPath) || str(v.id);
      setupSel.append(opt);
    }
  }
  if (!variants.length) {
    select.append(el('option', '', { value: '', text: 'no weight files on disk' }));
    if (setupSel) setupSel.append(el('option', '', { value: '', text: 'no weight files on disk' }));
  }
  /* Stage 5B: auto-select. The loaded model wins; with no engine state the person's last pick wins
     when it is still on disk; otherwise the FIRST discovered model is picked, so the memory
     calculator shows real numbers the moment the screen opens instead of an empty state. */
  const loadedId = str(lib.loaded);
  const loaded = variants.find((v) => str(v.id) === loadedId);
  let chosen = '';
  if (loaded) chosen = str(loaded.absPath) || str(loaded.id);
  else if (keep && [...select.options].some((o) => o.value === keep)) chosen = keep;
  else if (variants.length) chosen = str(variants[0].absPath) || str(variants[0].id);
  if (chosen) select.value = chosen;
  if (setupSel) {
    const opt = [...setupSel.options].find((o) => str(o.dataset.path) === chosen);
    if (opt) { setupSel.value = opt.value; setupSel.dataset.committedValue = setupSel.value; }
  }
  void queryCalc();
  void paintModelSentence();
  void paintModelPrimary();
  void paintModelReasoning();
  paintVisionEnablement();
  paintPleWarning();
}

/* One price request. The window shape the controls hold goes to the host's dry-run door, and the
   readout prints exactly what came back - the plain-English summary first, then the figures: weights,
   KV at that window, the machine's own VRAM and free RAM, the block split, the plan's use of each
   memory and the headroom each keeps. The price is computed offline on the host (no engine binary is
   required), so a refusal here is a real one and prints the host's own sentence. */
async function queryCalc() {
  const select = document.querySelector('.model-calc__model');
  const readout = document.querySelector('.model-calc__readout');
  if (!select || !readout) return;
  const model = select.value.trim();
  if (!model) {
    /* Stage 4A: with nothing selected the calculator says what it is for, in one calm sentence.
       The old "No weight file to price." read as an error from the host; an empty selection is
       not a failure, it is the neutral starting state of the card. */
    readout.textContent = 'Select a local GGUF model to preview VRAM and RAM allocation.';
    readout.title = '';
    return;
  }
  const context = Math.max(512, Math.min(1048576, Number(document.querySelector('.model-calc__context').value) || 32768));
  const kv = str(document.querySelector('.model-calc__kv').value) || 'f16';
  /* Block 3: the vision and computer-use asks come from the one host preference the Model setup card
     owns now - the calculator's own duplicate toggles are gone. "Read pictures" on prices the projector
     and holds it off the card (--no-mmproj-offload), the shape the setup switch documents. */
  const readPictures = uiPref('readPictures', false) === true;
  const noMmproj = readPictures;
  const vision = readPictures;
  const computerUse = uiPref('computerUseMode', 'save_work') === 'full_performance' ? 'full_performance' : 'save_work';
  /* UI Overhaul 2: the in-flight state is one calm line in the same box the answer lands in - the
     old stuck "asking the host..." plate read as a hung screen while the dry run was simply working. */
  readout.textContent = 'Pricing against the host dry run...';
  const answer = await api.post('/api/engine/moe-plan', { model, context, kv, noMmprojOffload: noMmproj, vision, computerUse });
  const plan = obj(answer);
  if (plan.status === 'error' || plan.ok === false) {
    /* Stage 4A: a refusal prints the host's own sentence when it has one; the fallback names the
       situation plainly instead of reading like a raw error code. Stage 5A: the host prices offline,
       so a refusal here is a real one - an unreadable file or a missing model - never a stopped
       engine. Stage 5C: the transport's own failure object carries its cause in `error`, and a dead
       wire or a cut request now says so plainly instead of falling through to the generic line. */
    readout.textContent = str(plan.reason) || str(plan.note) || str(plan.error)
      || (Number(plan.status) === 0 ? 'The host did not answer the price request in time.' : 'The host could not price this plan.');
    return;
  }
  const tokens = (x) => (Number.isFinite(Number(x)) ? Number(x).toLocaleString('en-US') : '--');
  readout.textContent = '';
  /* UI Overhaul 2: ONE concise line plus clean breakdown pills - the multi-line essay is gone. The
     formula names the memory the shape needs; the pills carry the split the host priced. Every string
     enters through textContent: each one comes from the host's own dry run. */
  const one = (x) => (Number.isFinite(Number(x)) ? Number(x).toFixed(1) : '--');
  const wGiB = Number(plan.weightsGiB);
  const kvGiB = Number(plan.kvGiB);
  const totalGiB = Number.isFinite(wGiB) && Number.isFinite(kvGiB) ? wGiB + kvGiB : NaN;
  readout.append(el('div', 'model-calc__formula', {
    text: Number.isFinite(totalGiB)
      ? `weights ${one(wGiB)} GiB + KV ${one(kvGiB)} GiB at ${tokens(plan.context)} tok = ${one(totalGiB)} GiB needed`
      : `the ${tokens(plan.context)} tok window priced by the host dry run`,
  }));
  const pills = el('div', 'model-calc__pills');
  for (const text of [
    `Total: ${one(totalGiB)} GiB`,
    `VRAM: ${one(plan.vramPlanGiB)} GiB`,
    `RAM: ${one(plan.ramPlanGiB)} GiB`,
    `KV: ${one(kvGiB)} GiB`,
    `weights: ${one(wGiB)} GiB`,
  ]) {
    pills.append(el('span', 'model-calc__pill xs', { text }));
  }
  readout.append(pills);
  const notes = arr(plan.notes).map(str).filter(Boolean);
  if (notes.length) readout.title = notes.join('\n');
}

/* The four one-click window shapes. They are adaptive on purpose: the hardware the host reports
   decides the context and the KV price, so the same chip lands a 24 GB card and an 8 GB card on
   different - honest - shapes. Each preset only sets the controls and asks; the numbers themselves
   always come from the price request, never from the preset. */
async function applyCalcPreset(label) {
  if (isEnginePacksBusy()) return;
  const hw = await remoteHardware().catch(() => null);
  const vramGb = hw && Number.isFinite(hw.vramGb) ? hw.vramGb : 0;
  const contextBox = document.querySelector('.model-calc__context');
  const kvBox = document.querySelector('.model-calc__kv');
  if (!contextBox || !kvBox) return;
  let readPictures = false;
  if (label === 'Auto Optimal') {
    contextBox.value = String(vramGb >= 20 ? 65536 : vramGb >= 12 ? 32768 : 16384);
    kvBox.value = vramGb >= 8 ? 'q8_0' : 'q4_0';
  } else if (label === 'Max Context (131K-262K)') {
    contextBox.value = String(vramGb >= 24 ? 262144 : 131072);
    kvBox.value = 'q4_0';
  } else if (label === 'Hybrid VRAM + RAM') {
    contextBox.value = '65536';
    kvBox.value = 'q4_0';
  } else if (label === 'Vision + Text (--no-mmproj-offload)') {
    contextBox.value = '32768';
    kvBox.value = 'f16';
    readPictures = true;
  }
  const context = Number(contextBox.value);
  const kv = kvBox.value;
  const contextWritten = await writeUiPref('calcContext', context);
  const kvWritten = await writeUiPref('calcKv', kv);
  const visionWritten = await writeUiPref('readPictures', readPictures);
  const presets = [8192, 16384, 32768, 65536, 131072, 262144, 1048576];
  let seated = presets[0];
  for (const preset of presets) if (preset <= context) seated = preset;
  const setupCtx = document.querySelector('.model-setup__context');
  if (setupCtx) setupCtx.value = String(presets.includes(context) ? context : seated);
  const setupNum = document.querySelector('.model-setup__context-num');
  if (setupNum) setupNum.value = String(context);
  const setupBox = document.querySelector('[data-testid="model-read-pictures"]');
  if (setupBox) setupBox.setAttribute('aria-pressed', readPictures ? 'true' : 'false');
  const model = selectedModelPath();
  if (model && contextWritten && kvWritten && visionWritten) {
    const set = {
      calcContext: context,
      calcKv: kv,
      cache_type_k: kv,
      cache_type_v: kv,
      readPictures,
      no_mmproj_offload: readPictures,
    };
    if (context >= 1024) set.ctx_size = context;
    await saveModelProfile(model, set);
  }
  paintVisionEnablement();
  void queryCalc();
  void paintModelSentence();
}

/* A screen paints the moment it opens, then the scheduler keeps it fresh at its own pace while it is on
   screen. Both painters check the route themselves, so a tick on another screen costs nothing. */
schedule('skills', () => paintSkills(), 5000, ['skills']);
/* UI Overhaul 3: the Tasks board lives inside the Notes screen now, so the Notes tick carries it -
   one screen, one painter, one schedule entry. */
schedule('notes', () => paintNotes(), 4000, ['notes']);
schedule('models', () => paintModels(), 4000, ['models']);
/* The Monitor reads four answers on one tick: the metrics frame, the engine state, the log tail and the
   task list. A tick that costs four requests every two seconds is still one tick, not four timers. */
schedule('monitor', () => paintMonitor(), 2000, ['monitor']);

export { modelsMarkup, paintModels, setManageOpen, syncThinkingSelect };
