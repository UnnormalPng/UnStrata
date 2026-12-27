/* Stage 9.7c-B: the declarative Light DOM tuning primitives the workstation shells build with.
   Six constructors, one grammar, two invariants held by every one of them:

     1. In-place state diff. Every field is built once; setValue / update move text nodes and
        input values, they never rebuild DOM. A repaint of a settings sheet must not re-attach a
        single listener - the 9.7b leak gates measure exactly this.
     2. AbortSignal teardown. Every addEventListener call in this module passes a signal, so a
        shell that owns an AbortController can drop all of its listeners in one abort() and the
        field becomes garbage with nothing attached to it.

   Styling comes strictly from the shipped token sheets (tokens.css, tokens.css,
   glass-controls.css): no hex is written here, every surface is a token step closed by a hairline,
   every corner names a --st-r-* rung, and every numeric readout sits on the tabular axis. The
   class names live in their own st-prim-* namespace so no existing view class is touched.

   Nothing in this file assigns innerHTML and it is strict ASCII, like every other shipped module. */

import { uiIcon } from './icons.js';

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function num(value, fallback) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

/* The digits a readout shows: derived from the step, the same rule the inspector readouts use. */
function precisionFor(step, explicit) {
  if (explicit !== undefined && explicit !== null) return explicit;
  if (step >= 1) return 0;
  if (step >= 0.1) return 1;
  if (step >= 0.01) return 2;
  return 3;
}

function digits(value, places) {
  return Number(value).toFixed(places);
}

/* The head row every field carries: the label at the left, the readout and the AUTO badge at the
   right. Returned parts are kept by each constructor for its in-place updates. */
function fieldHead(labelText) {
  const root = el('div', 'st-prim-field');
  const head = el('div', 'st-prim-field__head');
  const label = el('span', 'st-prim-field__label', labelText);
  head.appendChild(label);
  root.appendChild(head);
  return { root, head, label };
}

/* ---- section card -------------------------------------------------------------
   A titled block with an optional icon, subtitle, badge and collapse. The header is a real
   button only when the card collapses; a static card keeps its header a plain div so it never
   reads as a control it is not. */
export function createSectionCard(options = {}) {
  const { id, title = '', subtitle = '', icon = '', badge = '', collapsible = false, collapsed = false } = options;
  const root = el('section', 'st-prim-card');
  if (id) root.id = id;
  const head = collapsible ? el('button', 'st-prim-card__head st-prim-card__head--toggle') : el('div', 'st-prim-card__head');
  if (collapsible) {
    head.type = 'button';
    head.setAttribute('aria-expanded', String(!collapsed));
  }
  const titleCol = el('div', 'st-prim-card__titles');
  const titleRow = el('div', 'st-prim-card__title-row');
  if (icon) titleRow.appendChild(uiIcon(icon, 16));
  titleRow.appendChild(el('span', 'st-prim-card__title', title));
  titleCol.appendChild(titleRow);
  if (subtitle) titleCol.appendChild(el('span', 'st-prim-card__subtitle', subtitle));
  head.appendChild(titleCol);
  let badgeEl = null;
  if (badge) {
    badgeEl = el('span', 'st-prim-card__badge', badge);
    head.appendChild(badgeEl);
  }
  let chevron = null;
  if (collapsible) {
    chevron = uiIcon('chevron-down', 14);
    chevron.classList.add('st-prim-card__chevron');
    head.appendChild(chevron);
  }
  const body = el('div', 'st-prim-card__body');
  if (options.body) {
    for (const child of [].concat(options.body)) body.appendChild(child);
  }
  root.appendChild(head);
  root.appendChild(body);
  let isCollapsed = !!collapsed;
  const applyCollapse = () => {
    body.hidden = isCollapsed;
    if (chevron) chevron.classList.toggle('st-prim-card__chevron--up', isCollapsed);
    if (collapsible) head.setAttribute('aria-expanded', String(!isCollapsed));
  };
  applyCollapse();
  return {
    root,
    body,
    setBadge(text) {
      if (!badgeEl) {
        badgeEl = el('span', 'st-prim-card__badge');
        head.appendChild(badgeEl);
      }
      badgeEl.textContent = String(text ?? '');
    },
    setCollapsed(next) {
      isCollapsed = !!next;
      applyCollapse();
    },
    isCollapsed() {
      return isCollapsed;
    },
  };
}

/* ---- slider field -------------------------------------------------------------
   Label, range track, a synced numeric input, a unit readout and the AUTO badge. The three
   views of one value (range, number, badge) are kept in sync by value moves only: no view is
   rebuilt, no listener is re-attached. onChange fires with (value, source) where source is
   'range', 'number' or 'auto'. */
export function createSliderField(options = {}) {
  const {
    key = '', label = '', min = 0, max = 1, step = 0.01, value = 0,
    autoValue: autoValueOpt = null, unit = '', precision = null, endLabel = null, onChange = null, signal = null,
  } = options;
  const controller = new AbortController();
  const listenerSignal = signal || controller.signal;
  const lo = num(min, 0);
  const hi = num(max, 1);
  const inc = num(step, 0.01) || 0.01;
  const places = precisionFor(inc, precision);
  /* Stage 9.7c-C4: the AUTO figure is mutable state, not a build-time constant - the drawer learns
     the model's own defaults after the field exists, and update() moves the figure the badge diffs
     against without a rebuild. */
  let autoValue = autoValueOpt;
  let hasAuto = autoValue !== null && autoValue !== undefined;
  let current = clamp(num(value, lo), lo, hi);

  const { root, head } = fieldHead(label);
  root.dataset.key = key;
  const unitEl = el('span', 'st-prim-field__unit', unit);
  const autoEl = el('button', 'st-prim-field__auto', 'AUTO');
  autoEl.type = 'button';
  autoEl.title = 'Return this value to what Auto would apply';
  autoEl.hidden = !hasAuto;
  const numberEl = el('input', 'st-prim-field__number');
  numberEl.type = 'number';
  numberEl.min = String(lo);
  numberEl.max = String(hi);
  numberEl.step = String(inc);
  /* The end label (Unsloth's "Max" beside the reading): a small muted caption that names the
     track's top edge next to the number, so a person reading the row sees the whole scale.
     It rides the HEAD row, never the track - the track keeps spanning its row to the last
     pixel, which is the geometry the regression gate measures. */
  const endEl = endLabel ? el('span', 'st-prim-field__end', String(endLabel)) : null;
  if (endEl) endEl.title = `This slider tops out at ${digits(hi, places)}`;
  head.appendChild(unitEl);
  head.appendChild(numberEl);
  if (endEl) head.appendChild(endEl);
  if (hasAuto) head.appendChild(autoEl);
  const rangeEl = el('input', 'st-prim-field__range');
  rangeEl.type = 'range';
  rangeEl.min = String(lo);
  rangeEl.max = String(hi);
  rangeEl.step = String(inc);
  /* Stage 9.7c-C4: the track carries the field's name as its accessible label, the same way the
     legacy drawer rows did - a screen reader names the slider it is holding, and the regression
     gate's geometry probe finds the track by that name. */
  if (label) rangeEl.setAttribute('aria-label', String(label));
  root.appendChild(rangeEl);

  const emit = (source) => {
    if (onChange) onChange(current, source);
  };
  const paint = () => {
    /* Value moves only: the two inputs take the number, the badge answers to the diff. */
    if (document.activeElement !== rangeEl) rangeEl.value = String(current);
    if (document.activeElement !== numberEl) numberEl.value = digits(current, places);
    if (hasAuto) autoEl.hidden = Math.abs(current - num(autoValue, current)) < inc / 2;
  };
  rangeEl.addEventListener('input', () => {
    current = clamp(num(rangeEl.value, lo), lo, hi);
    paint();
    emit('range');
  }, { signal: listenerSignal });
  numberEl.addEventListener('change', () => {
    current = clamp(num(numberEl.value, current), lo, hi);
    paint();
    emit('number');
  }, { signal: listenerSignal });
  if (hasAuto) {
    autoEl.addEventListener('click', () => {
      current = clamp(num(autoValue, current), lo, hi);
      paint();
      emit('auto');
    }, { signal: listenerSignal });
  }
  paint();
  return {
    root,
    /* Stage 9.7c-C4: the head node and the track itself are part of the handle, so a shell can add
       its own layout hooks (the run drawer's row classes) without reaching into the field's innards. */
    head,
    range: rangeEl,
    number: numberEl,
    getValue() {
      return current;
    },
    setValue(next) {
      current = clamp(num(next, current), lo, hi);
      paint();
    },
    /* Partial update: any of min, max, step, value, unit, autoValue may move without a rebuild. */
    update(patch = {}) {
      if (patch.unit !== undefined) unitEl.textContent = String(patch.unit);
      if (patch.autoValue !== undefined) {
        autoValue = patch.autoValue;
        hasAuto = autoValue !== null && autoValue !== undefined;
        autoEl.hidden = !hasAuto;
        paint();
      }
      if (patch.value !== undefined) this.setValue(patch.value);
    },
    controller,
  };
}

/* ---- segmented field ----------------------------------------------------------
   A row of radio-role buttons over one value. Selection moves aria-checked and a class; the
   buttons themselves are built once. */
export function createSegmentedField(options = {}) {
  const { key = '', label = '', options: choiceList = [], value = '', onChange = null, signal = null } = options;
  const controller = new AbortController();
  const listenerSignal = signal || controller.signal;
  const { root, head } = fieldHead(label);
  root.dataset.key = key;
  const group = el('div', 'st-prim-seg');
  group.setAttribute('role', 'radiogroup');
  head.appendChild(group);
  root.appendChild(group);
  let current = value;
  const buttons = new Map();
  const paint = () => {
    for (const [optionValue, button] of buttons) {
      const selected = optionValue === current;
      button.setAttribute('aria-checked', String(selected));
      button.classList.toggle('st-prim-seg__option--on', selected);
    }
  };
  for (const option of choiceList) {
    const optionValue = typeof option === 'string' ? option : option.value;
    const optionLabel = typeof option === 'string' ? option : option.label ?? option.value;
    const button = el('button', 'st-prim-seg__option', optionLabel);
    button.type = 'button';
    button.setAttribute('role', 'radio');
    button.dataset.value = String(optionValue);
    button.addEventListener('click', () => {
      if (current === optionValue) return;
      current = optionValue;
      paint();
      if (onChange) onChange(current);
    }, { signal: listenerSignal });
    buttons.set(optionValue, button);
    group.appendChild(button);
  }
  paint();
  return {
    root,
    getValue() {
      return current;
    },
    setValue(next) {
      current = next;
      paint();
    },
    controller,
  };
}

/* ---- select field -------------------------------------------------------------
   The label and a native select. A native select keeps the platform's own keyboard behaviour
   and needs no primitive of its own beyond the state-diff setValue. */
export function createSelectField(options = {}) {
  const { key = '', label = '', options: choiceList = [], value = '', onChange = null, signal = null } = options;
  const controller = new AbortController();
  const listenerSignal = signal || controller.signal;
  const { root, head } = fieldHead(label);
  root.dataset.key = key;
  const select = el('select', 'st-prim-select');
  head.appendChild(select);
  root.appendChild(select);
  const fill = (list) => {
    while (select.firstChild) select.removeChild(select.firstChild);
    for (const option of list) {
      const optionValue = typeof option === 'string' ? option : option.value;
      const optionLabel = typeof option === 'string' ? option : option.label ?? option.value;
      const node = el('option', null, optionLabel);
      node.value = String(optionValue);
      select.appendChild(node);
    }
  };
  fill(choiceList);
  select.value = String(value);
  select.addEventListener('change', () => {
    if (onChange) onChange(select.value);
  }, { signal: listenerSignal });
  return {
    root,
    getValue() {
      return select.value;
    },
    setValue(next) {
      select.value = String(next);
    },
    /* Replacing the option list is the one rebuild this field owns: the choices themselves moved. */
    setOptions(list) {
      fill(list);
    },
    controller,
  };
}

/* ---- text input field ---------------------------------------------------------
   A labelled text input, optionally on the monospace tabular axis. The value move is the input's
   own; onChange fires per keystroke so a shell can keep its own model in step. */
export function createTextInputField(options = {}) {
  const { key = '', label = '', placeholder = '', value = '', monospace = false, onChange = null, signal = null } = options;
  const controller = new AbortController();
  const listenerSignal = signal || controller.signal;
  const { root, head } = fieldHead(label);
  root.dataset.key = key;
  const input = el('input', 'st-prim-text');
  input.type = 'text';
  input.placeholder = placeholder;
  input.value = String(value);
  if (monospace) input.classList.add('st-prim-text--mono');
  head.appendChild(input);
  root.appendChild(head);
  input.addEventListener('input', () => {
    if (onChange) onChange(input.value);
  }, { signal: listenerSignal });
  return {
    root,
    getValue() {
      return input.value;
    },
    setValue(next) {
      const text = String(next ?? '');
      if (input.value !== text) input.value = text;
    },
    controller,
  };
}

export default {
  createSectionCard,
  createSliderField,
  createSegmentedField,
  createSelectField,
  createTextInputField,
};