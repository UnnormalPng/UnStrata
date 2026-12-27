/* WORKSPACE FOLDER AND NOTES PICKER - the fourth door on the composer's left rail.
   The door opens a short sheet with two lists: the workspace folders the host itself names, and the
   notes the vault walks. What is picked here is CONTEXT for the next message, so it is staged in this
   window only and travels in exactly one place: the copy of the CURRENT user turn that goes on the wire
   (`composerContextBlock`, read by ./src/native.js at send). Two rules that follow from that:
     - the stored session keeps the words the person typed, unwritten;
     - the static system prefix is never touched, so the KV-cache prefix the engine built stays identical
       from turn to turn and a picked note cannot invalidate the cache for every later turn.
   Nothing here invents a folder or a note: the lists are the answers of `GET /api/workspaces`,
   `GET /api/projects` and `POST /api/vault/manifest`, and the note bodies come back from
   `POST /api/vault/read`. A host that does not answer leaves the list saying so rather than painting a
   name it cannot support. */
import { api } from './api-client.js';
import { arr, obj, str } from './state.js';
import { mount, anchor, unanchor, spriteIcon } from './dom.js';
import { mentionsContextLines } from './mentions.js';

const MAX_NOTES = 4;
const NOTE_CHAR_CAP = 1200;

let tool = null;
let menu = null;
let outside = null;
let walk = null;
let walking = false;
const picked = { folder: '', notes: [] };
/* The staged folder/notes are local context even before their bodies are read for a turn. */
export function composerContextSnapshot() { return { folder: picked.folder, notes: [...picked.notes] }; }

const noteId = (category, name) => `${category}/${name}`;
const contextCount = () => (picked.folder ? 1 : 0) + picked.notes.length;
function clearContext() {
  picked.folder = '';
  picked.notes = [];
  paintTool();
  if (menu && menu.dataset.open === 'true') paintMenu();
}

/* ---------- the two lists, read from the host ----------
   Both asks run together: the folder door and the vault door answer independently, and one slow vault
   must not hold up the folders it has nothing to do with. */
async function walkBoth() {
  const [ws, projects, manifest] = await Promise.all([
    api.get('/api/workspaces').catch(() => null),
    api.get('/api/projects').catch(() => null),
    api.post('/api/vault/manifest', {}).catch(() => null),
  ]);
  const folders = [];
  const seen = new Set();
  for (const row of arr(obj(ws).workspaces)) {
    const path = str(obj(row).path);
    if (!path || seen.has(path)) continue;
    seen.add(path);
    folders.push({ id: path, label: str(obj(row).name) || path, detail: path });
  }
  for (const name of arr(obj(projects).declared)) {
    const label = str(name);
    if (!label || seen.has(label)) continue;
    seen.add(label);
    folders.push({ id: label, label, detail: 'a folder this release files chats under' });
  }
  for (const row of arr(obj(projects).folders)) {
    const label = str(obj(row).folder);
    if (!label || seen.has(label)) continue;
    seen.add(label);
    folders.push({ id: label, label, detail: 'a folder this release files chats under' });
  }
  const notes = [];
  for (const group of arr(obj(manifest).categories)) {
    const category = str(obj(group).name);
    if (!category) continue;
    for (const file of arr(obj(group).files)) {
      const name = str(obj(file).name);
      if (!name) continue;
      /* The row paints `label` and nothing else, so a note carries its own name as the label - the
         blank checkmark rows this replaced were notes whose label was never set. The category rides
         as the detail line under the name. */
      notes.push({ id: noteId(category, name), category, name, label: name, detail: category });
    }
  }
  return { folders, notes, asked: Boolean(ws || projects || manifest) };
}

/* ---------- the words that ride the turn ----------
   One block, appended to the current user frame. A note that cannot be read is said as unread rather
   than quietly dropped, so the person is never left wondering why the model ignored the note they
   picked. */
export async function composerContextBlock() {
  /* The @mention chips ride the same block: one staged-context pipeline, one wire frame. A
     window with neither a folder, a note nor a mention sends nothing, and the KV prefix stays. */
  const mentionLines = await mentionsContextLines();
  if (!picked.folder && !picked.notes.length && !mentionLines.length) return '';
  const lines = ['[Attached context]'];
  if (picked.folder) lines.push(`Workspace folder: ${picked.folder}`);
  const noteLines = [];
  for (const id of picked.notes.slice(0, MAX_NOTES)) {
    const at = id.indexOf('/');
    const category = at > 0 ? id.slice(0, at) : '';
    const name = at > 0 ? id.slice(at + 1) : id;
    let found = null;
    try { found = await api.post('/api/vault/read', { category, name }); } catch { found = null; }
    const body = str(obj(found).text).slice(0, NOTE_CHAR_CAP);
    noteLines.push(body
      ? `Note ${id}:\n${body}`
      : `Note ${id}: (the host could not read this note)`);
  }
  if (noteLines.length) lines.push(noteLines.join('\n\n'));
  if (mentionLines.length) lines.push(mentionLines.join('\n\n'));
  return lines.join('\n');
}

/* ---------- the door ---------- */
function paintTool() {
  if (!tool) return;
  const count = contextCount();
  tool.dataset.active = count ? 'true' : 'false';
  tool.dataset.count = String(count);
  const badge = tool.querySelector('.unstrata-context__count');
  if (badge) badge.textContent = count ? String(count) : '';
  const list = [];
  if (picked.folder) list.push(picked.folder);
  for (const note of picked.notes) list.push(note);
  tool.title = list.length
    ? `Context on the next message: ${list.join(', ')}`
    : 'Attach a context folder or a note to the next message';
  tool.setAttribute('aria-label', tool.title);
}

function row(kind, item) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'unstrata-context__row';
  button.dataset.kind = kind;
  button.dataset.id = item.id;
  button.setAttribute('role', 'checkbox');
  const isOn = kind === 'folder' ? picked.folder === item.id : picked.notes.includes(item.id);
  button.dataset.on = isOn ? 'true' : 'false';
  button.setAttribute('aria-checked', isOn ? 'true' : 'false');
  const mark = document.createElement('span');
  mark.className = 'unstrata-context__mark';
  mark.textContent = isOn ? '\u2713' : '';
  const label = document.createElement('span');
  label.className = 'unstrata-context__label';
  label.textContent = item.label;
  button.append(mark, label);
  if (item.detail) {
    const detail = document.createElement('span');
    detail.className = 'unstrata-context__detail';
    detail.textContent = item.detail;
    button.append(detail);
  }
  button.addEventListener('click', (event) => {
    event.preventDefault();
    event.stopPropagation();
    if (kind === 'folder') {
      picked.folder = picked.folder === item.id ? '' : item.id;
    } else if (picked.notes.includes(item.id)) {
      picked.notes = picked.notes.filter((x) => x !== item.id);
    } else {
      if (picked.notes.length >= MAX_NOTES) return;
      picked.notes = picked.notes.concat(item.id);
    }
    paintTool();
    paintMenu();
  });
  return button;
}

function section(name, text) {
  const head = document.createElement('div');
  head.className = 'unstrata-context__head';
  head.textContent = text;
  head.dataset.section = name;
  return head;
}

function paintMenu() {
  if (!menu) return;
  menu.textContent = '';
  if (!walk) {
    const wait = document.createElement('div');
    wait.className = 'unstrata-context__note';
    wait.textContent = 'asking the host what it holds...';
    menu.append(wait);
    return;
  }
  if (!walk.asked) {
    const none = document.createElement('div');
    none.className = 'unstrata-context__note';
    none.textContent = 'the host is not answering, so nothing is offered';
    menu.append(none);
    return;
  }
  /* Scope law: this sheet stages CONTEXT for the next message and nothing else. It is a different
     scope from the head's "Workspace root" pill - that one names the folder the file, command and
     @mention doors work inside for the whole chat - so the two never share a label. The sections
     here read "Context folders" for exactly that reason. */
  menu.append(section('folder', 'Context folders'));
  if (!walk.folders.length) {
    const none = document.createElement('div');
    none.className = 'unstrata-context__note';
    none.textContent = 'the host names no context folder';
    menu.append(none);
  }
  for (const item of walk.folders) menu.append(row('folder', item));
  menu.append(section('notes', 'Notes'));
  if (!walk.notes.length) {
    const none = document.createElement('div');
    none.className = 'unstrata-context__note';
    none.textContent = 'the vault holds no notes yet';
    menu.append(none);
  }
  for (const item of walk.notes) menu.append(row('notes', item));
  if (contextCount()) {
    const clear = document.createElement('button');
    clear.type = 'button';
    clear.className = 'unstrata-context__clear';
    clear.textContent = 'Clear context';
    clear.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      clearContext();
    });
    menu.append(clear);
  }
}

async function openMenu() {
  if (!menu) {
    menu = document.createElement('div');
    menu.className = 'unstrata-context-menu';
    menu.setAttribute('role', 'group');
    menu.setAttribute('aria-label', 'Context for the next message');
    mount(menu);
  }
  menu.dataset.open = 'true';
  /* The sheet opens inside the composer card's own stack - above the attachments row, in flow - so the
     card grows for it the way it grows for a chip menu, and no fixed overlay lands over the transcript. */
  anchor(menu, () => document.querySelector('.st-composer')
    || document.querySelector('.composerwrap')
    || document.querySelector('.chatcol'), 'prepend');
  paintMenu();
  if (!walk && !walking) {
    walking = true;
    try { walk = await walkBoth(); } catch { walk = { folders: [], notes: [], asked: false }; }
    walking = false;
    if (menu.dataset.open === 'true') paintMenu();
  }
  if (!outside) {
    outside = (event) => {
      const node = event.target;
      if (menu && (node === menu || menu.contains(node))) return;
      if (tool && (node === tool || tool.contains(node))) return;
      closeMenu();
    };
    document.addEventListener('pointerdown', outside, true);
  }
}

function closeMenu() {
  if (!menu || menu.dataset.open !== 'true') return;
  menu.dataset.open = 'false';
  unanchor(menu);
  if (outside) {
    document.removeEventListener('pointerdown', outside, true);
    outside = null;
  }
}

/* UI Overhaul 2: the folder/notes door left the composer bar - row 2 carries the tuning sliders and
   the paperclip, and nothing else - but the sheet itself stays a working surface: a staged note or
   folder still rides the next message through ./src/chat-render.js. The toggle below is the one way
   in now; the test harness drives it, and any future door can bind it. */
window.unstrataContextToggle = () => {
  if (menu && menu.dataset.open === 'true') closeMenu();
  else void openMenu();
};
