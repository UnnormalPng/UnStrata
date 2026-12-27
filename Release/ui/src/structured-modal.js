/* Phase 3.5: the structured-outputs schema editor. A modal modeled on the code/visual pair: a monospace
   JSON editor with live validation and a starter example, beside a property builder that syncs with it.
   The host attaches the saved schema as the response format and pauses the tool grammar while it is
   active, so this screen names that fact too. No backdrop-filter is declared anywhere in this file: the
   panel sits on the plate's own glass and adds no blurred layer to the chat screen. */
import { api } from './api-client.js';
import { mount, anchor, flashComposerNote, caption } from './dom.js';
import { str, obj } from './state.js';
import { uiPref, writeUiPref } from './prefs.js';
/* Deep-hardening Stage 7: the modal joins the shared Escape registry, so it closes only when it is
   the topmost open surface and hands the keyboard back to the element it took focus from. */
import { registerEscapeOwner } from './shortcuts.js';

/* The starter the editor offers when it is empty: a small object schema the builder can read back. */
const EXAMPLE = `{
  "type": "object",
  "properties": {
    "name": {
      "type": "string",
      "description": "The name of the item"
    },
    "count": {
      "type": "integer",
      "description": "How many there are"
    }
  },
  "required": ["name"]
}`;

const TYPES = ['string', 'number', 'integer', 'boolean', 'array', 'object'];
/* The constructs the property builder cannot round-trip. When one of these is present, switching to the
   builder shows a notice instead of rewriting the JSON, so a nested schema is never mangled. */
const COMPLEX_MARKERS = ['anyOf', 'oneOf', 'allOf', '$defs', '$ref', 'not'];

let host = null;
let panel = null;
/* Deep-hardening Stage 7: the element the modal took focus from, restored on close. */
let schemaCameFrom = null;
let codeEditor = null;
let builderList = null;
let nameInput = null;
let statusEl = null;
let noticeEl = null;
let activeId = '';
let rows = [];

function genId() {
  return `schema-${Date.now()}`;
}

function parseSchema(text) {
  try {
    const value = JSON.parse(text);
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      return { ok: false, error: 'the schema must be a JSON object' };
    }
    return { ok: true, value };
  } catch (err) {
    return { ok: false, error: String((err && err.message) || 'invalid JSON') };
  }
}

function hasComplexConstructs(value) {
  if (value === null || typeof value !== 'object') return false;
  if (Array.isArray(value)) return value.some((v) => hasComplexConstructs(v));
  for (const key of Object.keys(value)) {
    if (COMPLEX_MARKERS.includes(key)) return true;
    if (hasComplexConstructs(value[key])) return true;
  }
  return false;
}

function buildSchemaFromRows(list) {
  const properties = {};
  const required = [];
  for (const row of list) {
    if (!row.name) continue;
    const prop = { type: row.type };
    if (row.description) prop.description = row.description;
    properties[row.name] = prop;
    if (row.required) required.push(row.name);
  }
  return { type: 'object', properties, required };
}

function rowsFromSchema(schema) {
  const properties = obj(schema.properties);
  const required = Array.isArray(schema.required) ? schema.required : [];
  const list = [];
  for (const [name, prop] of Object.entries(properties)) {
    list.push({
      name,
      type: str(obj(prop).type) || 'string',
      required: required.includes(name),
      description: str(obj(prop).description),
    });
  }
  return list;
}

function syncBuilderToCode() {
  if (programmatic) return;
  codeEditor.value = JSON.stringify(buildSchemaFromRows(rows), null, 2);
  paintStatus();
}

function syncCodeToBuilder() {
  const parsed = parseSchema(codeEditor.value);
  if (!parsed.ok) {
    showNotice(`The schema is not valid JSON yet: ${parsed.error}`);
    return;
  }
  if (hasComplexConstructs(parsed.value)) {
    showNotice('This schema uses advanced constructs (anyOf / oneOf / $defs). The builder cannot edit it safely, so use the Code tab.');
    return;
  }
  hideNotice();
  rows = rowsFromSchema(parsed.value);
  paintBuilder();
}

function paintStatus() {
  const parsed = parseSchema(codeEditor.value);
  if (!statusEl) return;
  if (parsed.ok) {
    statusEl.textContent = 'Valid JSON schema';
    statusEl.className = 'unstrata-schema__status unstrata-schema__status--ok';
  } else {
    statusEl.textContent = parsed.error;
    statusEl.className = 'unstrata-schema__status unstrata-schema__status--bad';
  }
}

function showNotice(text) {
  if (!noticeEl) return;
  noticeEl.textContent = text;
  noticeEl.hidden = false;
}

function hideNotice() {
  if (!noticeEl) return;
  noticeEl.hidden = true;
}

function paintBuilder() {
  if (!builderList) return;
  builderList.textContent = '';
  for (const row of rows) {
    const item = document.createElement('div');
    item.className = 'unstrata-schema__row';
    const name = document.createElement('input');
    name.type = 'text';
    name.className = 'unstrata-schema__name';
    name.value = row.name;
    name.setAttribute('aria-label', 'Property name');
    const type = document.createElement('select');
    type.className = 'unstrata-schema__type';
    type.setAttribute('aria-label', 'Property type');
    for (const t of TYPES) {
      const option = document.createElement('option');
      option.value = t;
      option.textContent = t;
      type.appendChild(option);
    }
    type.value = row.type;
    const required = document.createElement('input');
    required.type = 'checkbox';
    required.className = 'unstrata-schema__required';
    required.checked = row.required;
    required.setAttribute('aria-label', 'Required');
    const description = document.createElement('input');
    description.type = 'text';
    description.className = 'unstrata-schema__description';
    description.value = row.description;
    description.setAttribute('aria-label', 'Property description');
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'unstrata-schema__remove';
    remove.textContent = '\u2715';
    remove.setAttribute('aria-label', 'Remove property');

    name.addEventListener('input', () => {
      const i = rows.findIndex((r) => r.name === row.name);
      if (i >= 0) rows[i].name = name.value;
      syncBuilderToCode();
    });
    type.addEventListener('change', () => {
      const i = rows.findIndex((r) => r.name === row.name);
      if (i >= 0) rows[i].type = type.value;
      syncBuilderToCode();
    });
    required.addEventListener('change', () => {
      const i = rows.findIndex((r) => r.name === row.name);
      if (i >= 0) rows[i].required = required.checked;
      syncBuilderToCode();
    });
    description.addEventListener('input', () => {
      const i = rows.findIndex((r) => r.name === row.name);
      if (i >= 0) rows[i].description = description.value;
      syncBuilderToCode();
    });
    remove.addEventListener('click', () => {
      const i = rows.findIndex((r) => r.name === row.name);
      if (i >= 0) rows.splice(i, 1);
      syncBuilderToCode();
      paintBuilder();
    });

    item.append(name, type, required, description, remove);
    builderList.appendChild(item);
  }
}

function addRow() {
  rows.push({ name: '', type: 'string', required: false, description: '' });
  syncBuilderToCode();
  paintBuilder();
}

function openStructuredModal() {
  if (!host) {
    host = document.createElement('div');
    host.className = 'unstrata-schema__host';
    mount(host);
    panel = document.createElement('div');
    panel.className = 'unstrata-panel unstrata-schema';
    /* Deep-hardening Stage 7: the panel is a dialog to the reader - a modal name, a modal promise -
       and the aria-modal flag tells the screen reader that the rest of the window stands down while
       it is open. */
    panel.setAttribute('role', 'dialog');
    panel.setAttribute('aria-modal', 'true');
    panel.setAttribute('aria-label', 'Structured outputs schema');
    panel.setAttribute('data-testid', 'structured-modal');
    host.appendChild(panel);
  }
  schemaCameFrom = document.activeElement;
  host.dataset.open = 'true';
  panel.dataset.open = 'true';
  anchor(host, () => document.body);
  panel.textContent = '';

  const title = document.createElement('h4');
  title.className = 'unstrata-panel__title';
  title.textContent = 'Structured outputs';
  const note = document.createElement('p');
  note.className = 'unstrata-panel__note';
  note.textContent = 'The answer is constrained to this JSON schema. Tools are paused while a schema is active.';
  panel.append(title, note);

  nameInput = document.createElement('input');
  nameInput.type = 'text';
  nameInput.className = 'unstrata-schema__name-field';
  nameInput.placeholder = 'Schema name';
  nameInput.setAttribute('aria-label', 'Schema name');
  panel.appendChild(nameInput);

  const tabs = document.createElement('div');
  tabs.className = 'unstrata-schema__tabs';
  /* Deep-hardening Stage 7: the two editor doors are a tab pair to the reader - a tablist, two tabs,
     and the selected one marked, the way the settings tabs already are. */
  tabs.setAttribute('role', 'tablist');
  tabs.setAttribute('aria-label', 'Schema editors');
  const codeTab = document.createElement('button');
  codeTab.type = 'button';
  codeTab.className = 'unstrata-schema__tab unstrata-schema__tab--active';
  codeTab.setAttribute('role', 'tab');
  codeTab.setAttribute('aria-selected', 'true');
  /* Phase 4.2: the dialog names its two doors the way the brief draws them - Code Editor and Visual
     Editor - so the segmented pill reads as one control with two halves. */
  codeTab.textContent = 'Code Editor';
  const builderTab = document.createElement('button');
  builderTab.type = 'button';
  builderTab.className = 'unstrata-schema__tab';
  builderTab.setAttribute('role', 'tab');
  builderTab.setAttribute('aria-selected', 'false');
  builderTab.textContent = 'Visual Editor';
  tabs.append(codeTab, builderTab);
  panel.appendChild(tabs);

  /* The code tab: a monospace editor with a live validation line and the starter-example door. */
  const codePane = document.createElement('div');
  codePane.className = 'unstrata-schema__pane unstrata-schema__pane--code';
  codeEditor = document.createElement('textarea');
  codeEditor.className = 'unstrata-schema__code';
  codeEditor.setAttribute('aria-label', 'Schema JSON');
  codeEditor.spellcheck = false;
  const status = document.createElement('p');
  status.className = 'unstrata-schema__status';
  statusEl = status;
  const exampleBtn = document.createElement('button');
  exampleBtn.type = 'button';
  exampleBtn.className = 'unstrata-schema__example';
  exampleBtn.textContent = 'Insert example';
  codePane.append(codeEditor, status, exampleBtn);
  panel.appendChild(codePane);

  /* The builder tab: a list of property rows plus an add button. */
  const builderPane = document.createElement('div');
  builderPane.className = 'unstrata-schema__pane unstrata-schema__pane--builder';
  noticeEl = document.createElement('p');
  noticeEl.className = 'unstrata-schema__notice';
  noticeEl.hidden = true;
  builderList = document.createElement('div');
  builderList.className = 'unstrata-schema__list';
  const addBtn = document.createElement('button');
  addBtn.type = 'button';
  addBtn.className = 'unstrata-schema__add';
  addBtn.textContent = '+ Add property';
  builderPane.append(noticeEl, builderList, addBtn);
  panel.appendChild(builderPane);

  const footer = document.createElement('div');
  footer.className = 'unstrata-schema__footer';
  const resetBtn = document.createElement('button');
  resetBtn.type = 'button';
  resetBtn.className = 'unstrata-schema__reset';
  resetBtn.textContent = 'Reset';
  const saveBtn = document.createElement('button');
  saveBtn.type = 'button';
  saveBtn.className = 'unstrata-schema__save';
  saveBtn.textContent = 'Save';
  footer.append(resetBtn, saveBtn);
  panel.appendChild(footer);

  /* Wire the interactions once the DOM exists. */
  codeTab.addEventListener('click', () => {
    codeTab.className = 'unstrata-schema__tab unstrata-schema__tab--active';
    builderTab.className = 'unstrata-schema__tab';
    codeTab.setAttribute('aria-selected', 'true');
    builderTab.setAttribute('aria-selected', 'false');
    codePane.hidden = false;
    builderPane.hidden = true;
  });
  builderTab.addEventListener('click', () => {
    builderTab.className = 'unstrata-schema__tab unstrata-schema__tab--active';
    codeTab.className = 'unstrata-schema__tab';
    codeTab.setAttribute('aria-selected', 'false');
    builderTab.setAttribute('aria-selected', 'true');
    builderPane.hidden = false;
    codePane.hidden = true;
    syncCodeToBuilder();
  });
  codeEditor.addEventListener('input', () => paintStatus());
  codeEditor.addEventListener('keydown', (event) => {
    if (event.key === 'Tab' && !codeEditor.value.trim()) {
      event.preventDefault();
      codeEditor.value = EXAMPLE;
      paintStatus();
    }
  });
  exampleBtn.addEventListener('click', () => {
    if (!codeEditor.value.trim()) {
      codeEditor.value = EXAMPLE;
      paintStatus();
    }
  });
  resetBtn.addEventListener('click', () => {
    activeId = '';
    nameInput.value = '';
    codeEditor.value = EXAMPLE;
    rows = rowsFromSchema(parseSchema(EXAMPLE).value);
    syncBuilderToCode();
    paintStatus();
  });
  saveBtn.addEventListener('click', async () => {
    const parsed = parseSchema(codeEditor.value);
    if (!parsed.ok) {
      flashComposerNote(`The schema is not valid JSON: ${parsed.error}`);
      return;
    }
    const id = activeId || genId();
    const name = nameInput.value.trim() || id;
    const answer = obj(await api.post('/api/schemas/save', { id, name, schema: parsed.value }));
    if (answer.ok === true) {
      activeId = id;
      void writeUiPref('activeSchemaId', id);
      flashComposerNote(`Schema saved: ${name}`);
    } else {
      flashComposerNote(`Schema not saved: ${str(answer.note || answer.error || 'the backend refused')}`);
    }
  });

  /* Load the active schema, if any, into the editor so "Edit Schema..." opens on the live document. */
  void (async () => {
    let loaded = false;
    try {
      const list = obj(await api.get('/api/schemas'));
      const match = (Array.isArray(list.schemas) ? list.schemas : []).find((s) => s.id === uiPref('activeSchemaId', ''));
      if (match) {
        loaded = true;
        activeId = match.id;
        nameInput.value = str(match.name);
        codeEditor.value = JSON.stringify(match.schema, null, 2);
      }
    } catch {
      /* A silent host leaves the editor empty; the example door is still there. */
    }
    if (!loaded) {
      codeEditor.value = EXAMPLE;
    }
    paintStatus();
  })();
}

function closeStructuredModal() {
  if (host) host.dataset.open = 'false';
  if (panel) panel.dataset.open = 'false';
  /* Deep-hardening Stage 7: the keyboard goes back to the element the modal took it from, so closing
     never leaves the focus stranded on a node that is now display:none. */
  const back = schemaCameFrom;
  schemaCameFrom = null;
  if (back && typeof back.focus === 'function' && document.contains(back)) back.focus();
}

/* Deep-hardening Stage 7: the modal answers Escape only while it is open, and only as the topmost
   surface - the shared registry walks the owners from the last mounted backwards. */
registerEscapeOwner('structured-modal', () => !!host && host.dataset.open === 'true', closeStructuredModal);

export { openStructuredModal };
