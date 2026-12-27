/* Stage 9.7c-C3 / W2.2: the head's model selector. One compact pill names the unified active
   target and opens the local catalog. Every choice goes through requestChatModelSwitch: stream and
   queue guards, cloud privacy, context overflow, and confirmation all precede the model_path write.
   A resident model is unloaded and loaded only in that transaction's commit phase; Cancel never
   writes config or moves weights.

   The pill is an icon tile with a bounded text label: the head row's budget is shared with the
   title and the doors, so the label ellipses at a hard width and the full name lives in the
   tooltip and the menu. Data comes from the one door that already answers both questions
   (`GET /api/models`: the variant list, the loaded id), fetched at boot and whenever the menu
   opens - no poll, no extra wire traffic.

   Leak discipline, per 9.7b: the menu owns one AbortController. Outside clicks, Escape, scroll
   and resize are bound to its signal, and close() aborts - the menu leaves no listener, no node
   and no reference behind. The pill itself is built once and its label moves by textContent. */

import { api } from './api-client.js';
import { arr, obj, str, weightsLoaded, setSelectedModelName, launchCfg, setLaunchCfg } from './state.js';
import { hydrateModelPreset } from './inspector.js';
import { getActiveModelOfRecord, setActiveModelSource, setEngineBackend, setEngineEndpoint, setEngineModel } from './state.js';
import { requestChatModelSwitch } from './model-switch.js';

let pill = null;
let pillDot = null;
let label = null;
let menu = null;
let menuController = null;
let loadedId = '';
let noteRow = null;

function variantName(v) {
  return str(obj(v).name) || str(obj(v).id) || 'model';
}

function variantId(v) {
  return str(obj(v).id);
}

/* The label and the tooltip follow the catalog's own answer about what is loaded. The pill stays in
   the head in every state: it names the model while one is resident, current or selected, and reads
   the compact "No model" standby otherwise - the affordance the UX audit asked for, so the head
   never looks empty beside the workspace pill. The standby press walks to the Models screen; a
   known model keeps the menu door. UI polish: the selection the launch config names counts as a
   name worth showing - a selected model never reads "No model" anywhere in the shell. */
function selectedFromConfig() {
  const cfg = launchCfg && typeof launchCfg === 'object' ? launchCfg : null;
  const text = str(cfg ? cfg.modelPath : '');
  if (!text) return '';
  let leaf = '';
  for (const part of text.split(/[\\/]/)) if (part) leaf = part;
  return leaf;
}
function paintPill() {
  const active = getActiveModelOfRecord();
  const known = Boolean(active.id || active.path || active.provider);
  const name = known ? (active.label || active.id || active.path) : 'No model';
  /* The legacy selectedModelName reader remains local-only for Models/API Panel compatibility. */
  if (active.kind === 'local') setSelectedModelName(known ? (active.id || name) : '');
  if (label) label.textContent = name;
  if (pillDot) pillDot.dataset.on = (active.kind === 'external' || weightsLoaded === true) ? 'true' : 'false';
  if (pill) {
    pill.dataset.standby = known ? 'false' : 'true';
    pill.title = known ? `${active.kind === 'external' ? 'Active external target' : 'Active model'}: ${name}` : 'No model selected - open the Models screen';
    pill.setAttribute('aria-label', pill.title);
    pill.hidden = false;
    pill.style.display = '';
  }
}

async function refreshPill() {
  const answer = await api.get('/api/models');
  if (!answer || answer.ok === false) return;
  const variants = arr(answer.variants);
  loadedId = str(answer.loaded) || str(answer.current) || '';
  const current = variants.find((v) => variantId(v) === loadedId);
  const selected = selectedFromConfig();
  if (current) {
    setActiveModelSource('selection', {
      kind: 'local', id: variantId(current), label: variantName(current),
      path: str(obj(current).absPath) || str(obj(current).path), source: 'catalog',
      contextLength: Number(obj(current).contextLength || obj(current).ctx_size || 32768) || 32768,
    });
  } else if (selected) {
    setActiveModelSource('selection', {
      kind: 'local', id: selected, label: selected, path: str(obj(launchCfg).modelPath), source: 'launch-config',
    });
  }
  paintPill();
}

function closeMenu() {
  if (menuController) {
    menuController.abort();
    menuController = null;
  }
  if (menu) {
    menu.remove();
    menu = null;
  }
  noteRow = null;
}

function setNote(text) {
  if (noteRow) noteRow.textContent = text;
}

/* One row of the menu: the model's name, its state word, and the mark on the row that is active. */
function menuRow(variant, onPick) {
  const id = variantId(variant);
  const name = variantName(variant);
  const state = str(obj(variant).state);
  const row = document.createElement('button');
  row.type = 'button';
  row.className = 'st-model-menu__row';
  if (id === loadedId) row.classList.add('st-model-menu__row--on');
  const nameEl = document.createElement('span');
  nameEl.className = 'st-model-menu__name';
  nameEl.textContent = name;
  nameEl.title = `${name}${state ? ` (${state})` : ''}`;
  row.appendChild(nameEl);
  if (state) {
    const stateEl = document.createElement('span');
    stateEl.className = 'st-model-menu__state';
    stateEl.textContent = id === loadedId ? 'loaded' : state;
    row.appendChild(stateEl);
  }
  row.addEventListener('click', () => onPick(variant));
  return row;
}

async function choose(variant) {
  const id = variantId(variant);
  const name = variantName(variant);
  const path = str(obj(variant).absPath) || str(obj(variant).path);
  if (!path) { setNote('The host did not name a weight path for this model.'); return; }
  const previous = getActiveModelOfRecord();
  if (previous.kind === 'local' && previous.path === path) { closeMenu(); return { ok: true, unchanged: true }; }
  const record = {
    kind: 'local', id, label: name, path, provider: '',
    contextLength: Number(obj(variant).contextLength || obj(variant).ctx_size || 32768) || 32768,
    source: 'switch',
  };
  const result = await requestChatModelSwitch({
    target: record,
    previous,
    commitNote: weightsLoaded && loadedId && id !== loadedId
      ? `${name} is not resident. Confirming will unload the current weights, load ${name}, and write the new model_path only after all guards pass.`
      : `Switch the selected local model to ${name}. The model_path is written only after all guards pass.`,
    persistModel: async () => {
      const answer = obj(await api.post('/api/engine/config', { set: { model_path: path } }));
      if (!answer || answer.ok === false) throw new Error(str(answer.error || answer.note) || 'the host refused the choice');
      return answer;
    },
    commit: async () => {
      if (!weightsLoaded || !loadedId || id === loadedId) return { ok: true, standby: true };
      setNote(`Unloading the resident weights, then loading ${name}...`);
      const unloaded = obj(await api.post('/api/models/unload', {}));
      if (!unloaded || unloaded.ok === false) throw new Error(str(unloaded.error || unloaded.note) || 'the host refused the unload');
      const loaded = obj(await api.post('/api/runtime/load', { model: id }));
      if (!loaded || loaded.ok === false) throw new Error(str(loaded.error || loaded.note) || 'the host refused the load');
      return loaded;
    },
    onCommitted: async (committedRecord, { persisted }) => {
      setActiveModelSource('switch', committedRecord);
      setSelectedModelName(committedRecord.id || committedRecord.label);
      if (persisted && typeof persisted === 'object') setLaunchCfg({ ...(launchCfg || {}), ...persisted, modelPath: committedRecord.path });
      void hydrateModelPreset(id);
      closeMenu();
      void refreshPill();
    },
    rollback: async (previousRecord) => {
      if (previousRecord.kind === 'external') {
        await api.post('/api/engine/backend', {
          backend: 'external', externalEndpoint: previousRecord.provider, modelId: previousRecord.id,
        });
      } else if (previousRecord.path) {
        await api.post('/api/engine/config', { set: { model_path: previousRecord.path } });
        if (weightsLoaded && loadedId && previousRecord.id !== id) {
          await api.post('/api/models/unload', {});
          const previousId = previousRecord.id || previousRecord.path;
          if (previousId) await api.post('/api/runtime/load', { model: previousId });
        }
      }
      setEngineBackend(previousRecord.kind === 'external' ? 'external' : 'embedded');
      setEngineEndpoint(previousRecord.provider || '');
      setEngineModel(previousRecord.id || '');
      if (previousRecord.kind === 'local' && previousRecord.path) setLaunchCfg({ ...(launchCfg || {}), modelPath: previousRecord.path });
      setActiveModelSource('switch', previousRecord);
    },
    restoreUI: () => {
      paintPill();
      setNote('Switch cancelled; the previous model and selection were kept.');
    },
  });
  if (!result.ok) setNote(result.reason === 'in-flight' ? 'Another model switch is already running.' : (result.error || 'The model switch was cancelled; no selection was written.'));
  return result;
}

async function openMenu() {
  closeMenu();
  const answer = await api.get('/api/models');
  if (!answer || answer.ok === false || !pill) return;
  const variants = arr(answer.variants);
  const rect = pill.getBoundingClientRect();
  menu = document.createElement('div');
  menu.className = 'st-model-menu';
  menu.setAttribute('role', 'menu');
  menu.style.left = `${Math.max(8, Math.min(rect.left, window.innerWidth - 276))}px`;
  menu.style.top = `${Math.min(rect.bottom + 6, window.innerHeight - 40)}px`;
  if (!variants.length) {
    const empty = document.createElement('span');
    empty.className = 'st-model-menu__empty';
    empty.textContent = 'No models on disk - the Models screen installs them.';
    menu.appendChild(empty);
  }
  for (const variant of variants.slice(0, 12)) {
    menu.appendChild(menuRow(variant, (v) => { void choose(v); }));
  }
  noteRow = document.createElement('span');
  noteRow.className = 'st-model-menu__note';
  menu.appendChild(noteRow);
  document.body.appendChild(menu);
  menuController = new AbortController();
  const signal = menuController.signal;
  document.addEventListener('pointerdown', (event) => {
    if (menu && !menu.contains(event.target) && event.target !== pill && !pill.contains(event.target)) closeMenu();
  }, { signal });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') closeMenu();
  }, { signal });
  window.addEventListener('resize', closeMenu, { signal });
  window.addEventListener('scroll', closeMenu, { signal, capture: true });
}

/* The pill, mounted once into the head's tool cluster. */
export function mountModelPill(host) {
  if (!host || pill) return;
  pill = document.createElement('button');
  pill.type = 'button';
  pill.className = 'st-btn head-model-btn';
  pill.title = 'Active model';
  pill.setAttribute('aria-label', 'Active model');
  pill.setAttribute('data-testid', 'head-model-pill');
  /* UI polish: the brain/chip glyph is gone - the pill carries a minimal status dot beside the
     name: filled with the accent when a model is resident, muted when one is only selected. */
  const dot = document.createElement('span');
  dot.className = 'head-model-btn__dot';
  pill.appendChild(dot);
  pillDot = dot;
  label = document.createElement('span');
  label.className = 'head-model-btn__label';
  label.textContent = 'No model';
  pill.appendChild(label);
  pill.addEventListener('click', (event) => {
    event.preventDefault();
    event.stopPropagation();
    /* Standby: with no model named anywhere the menu would only repeat what the pill already says,
       so the press walks to the Models screen - the door the UX audit named as the standby's way
       out. A known model keeps the menu door exactly as it was. */
    if (pill.dataset.standby === 'true') {
      if (window.location.hash !== '#/models') window.location.hash = '#/models';
      return;
    }
    if (menu) closeMenu();
    else void openMenu();
  });
  host.appendChild(pill);
  /* UI polish: the launch config lands after the boot read; the selection repaints the pill the
     moment it arrives. */
  document.addEventListener('unstrata-launchcfg', () => { void refreshPill(); });
  document.addEventListener('unstrata-model-record', () => paintPill());
  void refreshPill();
}

export { closeMenu as closeModelMenu };