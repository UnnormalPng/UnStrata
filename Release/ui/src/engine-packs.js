import { api } from './api-client.js';
import { uiPref } from './prefs.js';

/* Stage 2 engine-pack and per-model profile controls. The module owns no poll timer: it reads on
   mount, after an explicit action, and when the pack/profile change event is emitted. Every listener
   uses the caller's AbortSignal when one is supplied, so a drawer rebuild tears the old controls down. */

function object(value) {
  return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
}

function text(node, value) {
  const next = String(value ?? '');
  if (node.textContent !== next) node.textContent = next;
}

function valueOf(node, value) {
  const next = String(value ?? '');
  if (node.value !== next) node.value = next;
}

function option(value, label) {
  const node = document.createElement('option');
  node.value = String(value);
  node.textContent = String(label);
  return node;
}

function field(labelText, control, className = 'unstrata-run__field') {
  const row = document.createElement('div');
  row.className = className;
  const label = document.createElement('span');
  label.className = 'unstrata-run__label xs muted';
  label.textContent = labelText;
  row.append(label, control);
  return row;
}

function button(label, className) {
  const node = document.createElement('button');
  node.type = 'button';
  node.className = `st-btn ${className}`;
  node.textContent = label;
  return node;
}

function select(label, className = 'unstrata-run__select') {
  const node = document.createElement('select');
  node.className = className;
  node.setAttribute('aria-label', label);
  return node;
}

function input(label, type = 'text') {
  const node = document.createElement('input');
  node.className = 'st-field';
  node.type = type;
  node.setAttribute('aria-label', label);
  return node;
}

function signalFor(signal) {
  const controller = signal ? null : new AbortController();
  return { controller, signal: signal || controller.signal };
}

function changed() {
  try { window.dispatchEvent(new CustomEvent('unstrata-engine-packs-changed')); } catch { /* courtesy only */ }
}

function rowFor(packs, id) {
  return (Array.isArray(packs) ? packs : []).find((row) => object(row).engineId === id) || {};
}

function replaceOptions(node, rows, selected) {
  const signature = rows.map((row) => `${row.value || ''}:${row.label || ''}`).join('|');
  if (node.dataset.signature === signature) {
    valueOf(node, selected);
    return;
  }
  node.textContent = '';
  for (const row of rows) node.append(option(row.value, row.label));
  node.dataset.signature = signature;
  valueOf(node, selected);
}

/* One guard is shared by pack and profile mutations. A second action is refused instead of queuing
   a conflicting install, probe, registration, or profile write behind the first one. */
let sharedBusy = false;
const busyListeners = new Set();

export function isEnginePacksBusy() {
  return sharedBusy;
}

function publishBusy(value) {
  if (sharedBusy === value) return;
  sharedBusy = value;
  for (const listener of [...busyListeners]) {
    try { listener(value); } catch { /* a painter must not block the mutation guard */ }
  }
}

function subscribeBusy(listener, signal) {
  busyListeners.add(listener);
  const off = () => busyListeners.delete(listener);
  if (signal) signal.addEventListener('abort', off, { once: true });
  listener(sharedBusy);
  return off;
}

async function mutate(action, onBusy) {
  if (sharedBusy) return { ok: false, note: 'Another engine pack or profile change is already running.' };
  publishBusy(true);
  if (onBusy) onBusy(true);
  try {
    return object(await action());
  } catch (error) {
    return { ok: false, note: String(error && error.message ? error.message : error) };
  } finally {
    if (onBusy) onBusy(false);
    publishBusy(false);
  }
}

/* Save one model's isolated profile. The Models calculator uses this same door, so a preset cannot
   bypass the shared mutation guard or write another model's values. */
export async function saveModelProfile(model, set) {
  const id = String(model || '').trim();
  if (!id) return { ok: false, note: 'Select a model before saving its profile.' };
  const answer = await mutate(() => api.post('/api/engine/packs/profile', { model: id, set: object(set) }));
  if (answer.ok !== false) changed();
  return answer;
}

export function mountEnginePackControls(options = {}) {
  const { controller, signal } = signalFor(options.signal);
  const root = document.createElement('section');
  root.className = 'unstrata-modelcard__packs';
  root.setAttribute('aria-label', 'Selective engine packs');
  const title = document.createElement('span');
  title.className = 'unstrata-modelcard__backend-label';
  title.textContent = 'Engine packs';
  const status = document.createElement('span');
  status.className = 'unstrata-ins__note xs muted';
  const packSelect = select('Engine pack slot');
  const channelSelect = select('Engine update channel');
  const versionSelect = select('Installed engine version');
  for (const word of ['stable', 'nightly', 'pinned']) channelSelect.append(option(word, word[0].toUpperCase() + word.slice(1)));
  const install = button('Install pack', 'unstrata-pack__install');
  const pin = button('Pin version', 'unstrata-pack__pin');
  const remove = button('Remove version', 'unstrata-pack__remove');
  const probe = button('Probe capabilities', 'unstrata-pack__probe');
  const customPath = input('Custom engine binary path');
  customPath.placeholder = 'C:\\path\\to\\llama-server.exe';
  customPath.spellCheck = false;
  customPath.autocomplete = 'off';
  const register = button('Register custom', 'unstrata-pack__custom-register');
  const removeCustom = button('Remove custom opt-in', 'unstrata-pack__custom-remove');
  const customBadge = document.createElement('span');
  customBadge.className = 'unstrata-ins__note xs';
  const rollback = document.createElement('p');
  rollback.className = 'unstrata-ins__note xs';
  root.append(title, status, field('Pack', packSelect), field('Channel', channelSelect), field('Version', versionSelect));
  const actions = document.createElement('div');
  actions.className = 'unstrata-modelcard__pack-actions';
  actions.append(install, pin, remove, probe);
  root.append(actions, field('Custom binary (opt-in)', customPath), field('Custom provenance', register), customBadge, field('Custom registration', removeCustom), rollback);

  const state = { packs: [], id: 'llama-cpp-cuda', busy: false, signature: '', notice: '' };
  const current = () => rowFor(state.packs, state.id);
  const paint = () => {
    const row = current();
    const versions = Array.isArray(row.versions) ? row.versions : [];
    const rollbackReason = row.rollback_reason || row.rollbackReason || object(row.rollback).reason || '';
    const signature = JSON.stringify({ id: state.id, versions, channel: row.channel, active: row.activeVersion, custom: row.custom, rollbackReason, busy: state.busy, notice: state.notice });
    if (signature === state.signature) return;
    state.signature = signature;
    replaceOptions(packSelect, state.packs.map((pack) => ({
      value: object(pack).engineId,
      label: `${object(pack).engineId}${object(pack).installed ? ' (installed)' : ' (available)'}`,
    })), state.id);
    replaceOptions(versionSelect, versions.length ? versions.map((version) => ({
      value: object(version).version,
      label: `${object(version).version}${object(version).version === row.activeVersion ? ' (active)' : ''}`,
    })) : [{ value: '', label: 'No installed version' }], row.activeVersion || (versions[0] && object(versions[0]).version) || '');
    valueOf(channelSelect, row.channel || 'stable');
    const availability = row.installed ? 'installed' : 'available';
    const active = row.activeVersion ? `active ${row.activeVersion}` : 'no active version';
    text(status, state.notice || `${availability} | ${active} | ${row.channel || 'stable'}`);
    text(rollback, rollbackReason ? `Rollback: ${rollbackReason}` : '');
    rollback.hidden = !rollbackReason;
    const managed = row.engineId === 'llama-cpp-cuda' || row.engineId === 'llama-cpp-vulkan';
    install.hidden = row.engineId === 'custom-binary';
    install.textContent = row.engineId === 'external-openai' ? 'Register external' : row.installed ? 'Update pack' : 'Install pack';
    pin.hidden = !managed || !versions.length;
    remove.hidden = !managed || !versions.length;
    probe.hidden = row.engineId === 'external-openai';
    customPath.hidden = row.engineId !== 'custom-binary';
    register.hidden = row.engineId !== 'custom-binary';
    removeCustom.hidden = row.engineId !== 'custom-binary' || !row.custom;
    customBadge.hidden = row.engineId !== 'custom-binary' || !row.custom;
    if (row.custom) {
      const sha = String(row.custom.sha256 || '');
      text(customBadge, `Verified SHA-256: ${sha.slice(0, 16)}${sha.length > 16 ? '...' : ''} | user-opt-in`);
      customBadge.title = sha;
    } else {
      text(customBadge, '');
      customBadge.removeAttribute('title');
    }
    for (const control of [install, pin, remove, probe, register, removeCustom]) control.disabled = state.busy;
    versionSelect.disabled = state.busy || !versions.length;
    channelSelect.disabled = state.busy;
    packSelect.disabled = state.busy;
    customPath.disabled = state.busy;
  };
  const offBusy = subscribeBusy((busy) => {
    state.busy = busy;
    state.signature = '';
    paint();
  }, signal);
  const refresh = async () => {
    const answer = object(await api.get('/api/engine/packs'));
    if (Array.isArray(answer.packs)) state.packs = answer.packs;
    state.signature = '';
    paint();
  };
  const run = async (action) => {
    state.notice = '';
    const answer = await mutate(action, (busy) => {
      state.busy = busy;
      state.signature = '';
      paint();
    });
    if (answer.ok === false) state.notice = answer.note || answer.error || 'The host refused the pack change.';
    await refresh();
    changed();
  };
  packSelect.addEventListener('change', () => { state.id = packSelect.value; state.signature = ''; state.notice = ''; paint(); }, { signal });
  channelSelect.addEventListener('change', () => {
    const id = state.id;
    void run(() => api.post('/api/engine/packs/channel', { engineId: id, channel: channelSelect.value }));
  }, { signal });
  versionSelect.addEventListener('change', () => {
    const id = state.id;
    const version = versionSelect.value;
    if (version) void run(() => api.post('/api/engine/packs/select', { engineId: id, version }));
  }, { signal });
  install.addEventListener('click', () => {
    const id = state.id;
    const channel = channelSelect.value || 'stable';
    void run(() => api.post('/api/engine/packs/install', { engineId: id, channel }));
  }, { signal });
  pin.addEventListener('click', () => {
    const id = state.id;
    const version = versionSelect.value;
    if (version) void run(() => api.post('/api/engine/packs/pin', { engineId: id, version }));
  }, { signal });
  remove.addEventListener('click', () => {
    const id = state.id;
    const version = versionSelect.value;
    if (version) void run(() => api.del('/api/engine/packs/remove', { engineId: id, version }));
  }, { signal });
  probe.addEventListener('click', () => {
    const id = state.id;
    const version = versionSelect.value || current().activeVersion || undefined;
    void run(() => api.post('/api/engine/packs/probe', { engineId: id, version }));
  }, { signal });
  register.addEventListener('click', () => {
    const path = customPath.value.trim();
    if (!path) { state.notice = 'Enter a local executable path first.'; state.signature = ''; paint(); return; }
    void run(() => api.post('/api/engine/packs/custom/register', { path }));
  }, { signal });
  removeCustom.addEventListener('click', () => { void run(() => api.del('/api/engine/packs/custom')); }, { signal });
  void refresh().catch((error) => { state.notice = String(error && error.message ? error.message : error); state.signature = ''; paint(); });
  return {
    element: root,
    refresh,
    destroy: () => { offBusy(); if (controller) controller.abort(); },
  };
}

function numberOrUndefined(value) {
  if (String(value ?? '').trim() === '') return undefined;
  const number = Number(value);
  return Number.isFinite(number) ? number : undefined;
}

export function mountModelProfileControls(options = {}) {
  const { controller, signal } = signalFor(options.signal);
  const model = typeof options.model === 'function' ? options.model : () => String(options.model || '');
  const root = document.createElement('div');
  root.className = 'unstrata-run__profile';
  root.setAttribute('aria-label', 'Per-model engine profile');
  const status = document.createElement('p');
  status.className = 'unstrata-ins__note xs muted';
  const engine = select('Model engine binding');
  const pinned = select('Pinned engine version');
  const reasoning = select('Profile reasoning level');
  for (const word of ['low', 'auto', 'high']) reasoning.append(option(word, word[0].toUpperCase() + word.slice(1)));
  const computer = select('Computer use mode');
  computer.append(option('save_work', 'Save work'), option('full_performance', 'Full performance'));
  const vision = select('Vision device mode');
  for (const word of ['auto', 'cpu', 'gpu']) vision.append(option(word, word[0].toUpperCase() + word.slice(1)));
  const flash = select('Profile FlashAttention');
  for (const word of ['auto', 'on', 'off']) flash.append(option(word, word[0].toUpperCase() + word.slice(1)));
  const mtp = select('Profile MTP');
  for (const word of ['off', 'auto', 'on']) mtp.append(option(word, word[0].toUpperCase() + word.slice(1)));
  const context = input('Profile context size', 'number');
  context.min = '1024';
  context.step = '1024';
  const maxTokens = input('Profile max tokens', 'number');
  maxTokens.min = '1';
  maxTokens.step = '1';
  const kv = select('Profile KV cache');
  for (const word of ['f16', 'q8_0', 'q4_0']) kv.append(option(word, `KV ${word}`));
  const temperature = input('Temperature', 'number');
  temperature.min = '0'; temperature.max = '2'; temperature.step = '0.05';
  const topP = input('Top P', 'number');
  topP.min = '0.01'; topP.max = '1'; topP.step = '0.05';
  const topK = input('Top K', 'number');
  topK.min = '1'; topK.max = '64'; topK.step = '1';
  const minP = input('Min P', 'number');
  minP.min = '0'; minP.max = '1'; minP.step = '0.01';
  const repeatPenalty = input('Repeat penalty', 'number');
  repeatPenalty.min = '0'; repeatPenalty.max = '2'; repeatPenalty.step = '0.05';
  const save = button('Save profile', 'unstrata-profile__save');
  root.append(
    status,
    field('Engine', engine),
    field('Pinned version', pinned),
    field('Reasoning', reasoning),
    field('Computer use', computer),
    field('Vision', vision),
    field('FlashAttention', flash),
    field('MTP', mtp),
    field('Context', context),
    field('KV cache', kv),
    field('Temperature', temperature),
    field('Top P', topP),
    field('Top K', topK),
    field('Min P', minP),
    field('Repeat penalty', repeatPenalty),
    field('Max tokens', maxTokens),
    field('Profile', save),
  );

  const state = { model: '', profile: {}, packs: [], capabilities: null, modelVision: false, busy: false, signature: '' };
  let refreshGeneration = 0;
  const hideRow = (control, hidden) => {
    const row = control.closest('.unstrata-run__field');
    if (row) row.hidden = hidden;
  };
  const paint = () => {
    const profile = state.profile;
    const selectedId = engine.value || profile.engine_id || 'auto';
    const selectedRow = rowFor(state.packs, selectedId);
    const capabilities = selectedId === 'auto' ? object(state.capabilities) : object(selectedRow.capabilities);
    const signature = JSON.stringify({ model: state.model, profile, capabilities, packs: state.packs, modelVision: state.modelVision, busy: state.busy, selectedId });
    if (signature === state.signature) return;
    state.signature = signature;
    replaceOptions(engine, [{ value: 'auto', label: 'Auto' }].concat(state.packs.map((row) => ({ value: object(row).engineId, label: object(row).engineId }))), profile.engine_id || 'auto');
    const managed = state.packs.filter((row) => ['llama-cpp-cuda', 'llama-cpp-vulkan'].includes(object(row).engineId));
    const versions = managed.flatMap((row) => (Array.isArray(row.versions) ? row.versions : []).map((version) => ({ value: object(version).version, label: `${object(row).engineId}/${object(version).version}` })));
    replaceOptions(pinned, versions.length ? versions : [{ value: '', label: 'Auto version' }], profile.pinned_version || '');
    valueOf(reasoning, profile.reasoning || 'auto');
    valueOf(computer, profile.computerUseMode || uiPref('computerUseMode', 'save_work'));
    valueOf(vision, profile.vision_mode || (uiPref('readPictures', false) === true ? 'cpu' : 'auto'));
    valueOf(flash, profile.flash_attn || 'auto');
    valueOf(mtp, profile.mtp || uiPref('mtpMode', 'off'));
    valueOf(context, profile.ctx_size || uiPref('calcContext', ''));
    valueOf(kv, profile.calcKv || profile.cache_type_k || uiPref('calcKv', 'q8_0'));
    valueOf(temperature, profile.temperature ?? '');
    valueOf(topP, profile.top_p ?? '');
    valueOf(topK, profile.top_k ?? '');
    valueOf(minP, profile.min_p ?? '');
    valueOf(repeatPenalty, profile.repeat_penalty ?? profile.repetition_penalty ?? '');
    valueOf(maxTokens, profile.max_tokens ?? '');
    const hasModel = !!state.model;
    const visionSupported = hasModel && state.modelVision && capabilities.mmproj === true;
    const flashSupported = hasModel && capabilities.flash_attn === true;
    const mtpSupported = hasModel && capabilities.mtp === true;
    if (capabilities.no_mmproj_offload !== true && vision.value === 'cpu') valueOf(vision, 'auto');
    hideRow(vision, !visionSupported);
    hideRow(flash, !flashSupported);
    hideRow(mtp, !mtpSupported);
    const cpu = Array.from(vision.options).find((item) => item.value === 'cpu');
    if (cpu) {
      cpu.disabled = capabilities.no_mmproj_offload !== true;
      cpu.title = cpu.disabled ? 'This engine does not advertise --no-mmproj-offload' : '';
    }
    const controls = [engine, pinned, reasoning, computer, vision, flash, mtp, context, kv, temperature, topP, topK, minP, repeatPenalty, maxTokens, save];
    for (const control of controls) control.disabled = state.busy || !hasModel;
    text(status, hasModel ? 'Settings are stored only for this model and drive the next real launch.' : 'Select a model to edit its isolated profile.');
  };
  const offBusy = subscribeBusy((busy) => {
    state.busy = busy;
    state.signature = '';
    paint();
  }, signal);
  const refresh = async () => {
    const generation = ++refreshGeneration;
    const nextModel = model();
    state.model = nextModel;
    if (!nextModel) {
      state.profile = {};
      state.capabilities = null;
      state.modelVision = false;
      state.signature = '';
      paint();
      return;
    }
    const [answer, packs] = await Promise.all([
      api.post('/api/engine/model-profile', { model: nextModel }),
      api.get('/api/engine/packs'),
    ]);
    if (generation !== refreshGeneration) return;
    const profileAnswer = object(answer);
    const packProfile = object(profileAnswer.packProfile);
    state.profile = object(packProfile.profile || profileAnswer.profile);
    state.capabilities = object(packProfile.capabilities || profileAnswer.capabilities);
    state.modelVision = packProfile.modelVision === true || profileAnswer.vision === true;
    state.packs = Array.isArray(object(packs).packs) ? object(packs).packs : [];
    state.signature = '';
    paint();
  };
  engine.addEventListener('change', () => { state.signature = ''; paint(); }, { signal });
  save.addEventListener('click', async () => {
    if (state.busy || !state.model) return;
    const selectedId = engine.value || 'auto';
    const selectedRow = rowFor(state.packs, selectedId);
    const capabilities = selectedId === 'auto' ? object(state.capabilities) : object(selectedRow.capabilities);
    const visionSupported = state.modelVision && capabilities.mmproj === true;
    const flashSupported = capabilities.flash_attn === true;
    const mtpSupported = capabilities.mtp === true;
    const set = {
      engine_id: selectedId,
      pinned_version: pinned.value || '',
      reasoning: reasoning.value || 'auto',
      computerUseMode: computer.value || 'save_work',
      ctx_size: numberOrUndefined(context.value),
      max_tokens: numberOrUndefined(maxTokens.value),
      temperature: numberOrUndefined(temperature.value),
      top_p: numberOrUndefined(topP.value),
      top_k: numberOrUndefined(topK.value),
      min_p: numberOrUndefined(minP.value),
      repeat_penalty: numberOrUndefined(repeatPenalty.value),
      calcKv: kv.value || undefined,
      cache_type_k: kv.value || undefined,
      cache_type_v: kv.value || undefined,
    };
    if (visionSupported) set.vision_mode = vision.value || 'auto';
    if (flashSupported) set.flash_attn = flash.value || 'auto';
    if (mtpSupported) set.mtp = mtp.value || 'off';
    for (const key of Object.keys(set)) if (set[key] === undefined) delete set[key];
    const answer = await mutate(() => api.post('/api/engine/packs/profile', { model: state.model, set }), (busy) => {
      state.busy = busy;
      state.signature = '';
      paint();
    });
    if (answer.ok === false) text(status, answer.note || answer.error || 'The profile was not saved.');
    changed();
  }, { signal });
  window.addEventListener('unstrata-engine-packs-changed', () => { void refresh().catch(() => {}); }, { signal });
  void refresh().catch(() => {});
  return {
    element: root,
    refresh,
    destroy: () => { offBusy(); if (controller) controller.abort(); },
  };
}
