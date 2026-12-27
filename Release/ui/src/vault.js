/* The Notes screen. The vault is the host's folder of markdown notes under the data folder; this
   module reads what the host answers and never keeps a copy of a note of its own. The one piece of
   state it holds is which note this window asked to open, and that choice stays in memory on purpose:
   the host's preference door owns a fixed list of keys and a note choice is not one of them, so
   inventing a key would ask the host to store a fact another layer owns. The manifest names what is
   on disk, and a fresh window reads it back in the first frame.

   The line numbers this view shows are the numbers the host's toggle door takes, and both sides count
   the same way: a file starts at line 1, the frontmatter block counts as lines, and a checkbox inside
   a fenced code block is quoted code, not a task. That rule is written here once for the preview and
   enforced again on disk by the host; a click that lands on a line that moved is refused with a 409
   and this view repaints from a fresh read instead of guessing where the line went.

   WHY no line hash rides the toggle: the host compares a rolling u64, and a u64 does not fit a JS
   integer without losing digits, so the guard that travels here is the whole text of the line, which
   the door also compares. A line whose text changed is refused; a line that only moved keeps its text
   and is toggled where the preview saw it. */
import { api } from './api-client.js';
import { kTokensExact } from './native-frame.js';
import { arr, num, obj, str } from './state.js';
import { uiPref, writeUiPref } from './prefs.js';
import { openTuningModal } from './modal.js';
import { sessionTitle } from './sessions.js';

const VAULT_DOOR = '/api/vault';

/* The note this window is showing, spelled the way the manifest spells it. */
let chosen = null;

function restoreChoice() {
  if (chosen) return;
  const saved = uiPref('openNote', null);
  if (!saved || typeof saved !== 'object') return;
  const category = str(saved.category);
  const name = str(saved.name);
  if (category && name) chosen = { category, name };
}

/* The body this view painted last, so the change badge compares two answers this window holds. */
let shownText = '';

/* The three shapes every painter below needs: a bare node, a node that carries one sentence, and a
   node that carries a number. Nothing here builds a string of html and hands it to the parser - the
   text of a note is someone's words, and a sentence that looks like markup stays a sentence. */
function make(tag, cls) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  return node;
}

function say(cls, value) {
  const node = make('div', cls);
  node.textContent = str(value);
  return node;
}

export function openNote() {
  restoreChoice();
  return chosen;
}



/* ---------- + New note ----------
   The door the Categories header and the empty vault both carry. It writes through the same host door
   `Save note` uses (`/api/vault/write`), so the file the button makes is the file the screen already
   knows how to read, edit and verify. The name is picked against a FRESH walk of the vault on every
   click - `untitled-note`, then `untitled-note-2`, `untitled-note-3`... - so repeated clicks never
   overwrite the note the previous click made. The host stamps the YAML frontmatter itself, which is
   why the body here is empty and the file still lands valid. */
let focusEditorNext = false;

export async function createNewNote() {
  restoreChoice();
  const walk = await api.post(`${VAULT_DOOR}/manifest`, {});
  if (!walk || walk.ok === false) return walk;
  const cats = arr(obj(walk).categories);
  const category = (chosen && str(chosen.category))
    || (cats.length ? str(obj(cats[0]).name) : 'Notes');
  const group = cats.find((row) => str(obj(row).name) === category);
  const taken = new Set(arr(obj(group).files).map((file) => str(obj(file).name)));
  let name = 'untitled-note';
  let suffix = 2;
  while (taken.has(name)) {
    name = `untitled-note-${suffix}`;
    suffix += 1;
  }
  /* The host's write door refuses an empty body ("expected the text of the note"), so the fresh note
     carries one starter line: a page that reads as a page, with the frontmatter the host stamps. */
  const answer = await api.post(`${VAULT_DOOR}/write`, { category, name, body: 'A new note. Write here.\n', author: 'person' });
  /* The host's write door answers `status: "ok"` on success and an error body on refusal; it carries
     no separate `ok` flag, so both spellings of a yes count here. */
  const written = Boolean(answer) && (answer.ok === true || answer.status === 'ok');
  if (!written) return answer;
  chooseNote(category, name);
  focusEditorNext = true;
  shownText = '';
  document.dispatchEvent(new CustomEvent('unstrata-vault-saved', { detail: 'new note' }));
  return answer;
}

export function chooseNote(category, name) {
  const cat = str(category);
  const nm = str(name);
  if (!cat || !nm) return;
  chosen = { category: cat, name: nm };
  void writeUiPref('openNote', chosen);
}

export function forgetNote() {
  chosen = null;
  shownText = '';
  void writeUiPref('openNote', null);
}

export async function vaultSave(title, body) {
  restoreChoice();
  if (!chosen) return { ok: false, error: 'No note is open.' };
  const answer = obj(await api.post(`${VAULT_DOOR}/write`, {
    category: chosen.category,
    name: chosen.name,
    body: String(body || ''),
    title: String(title || ''),
    author: 'person',
  }));
  const written = answer.ok === true || answer.status === 'ok';
  return { ...answer, ok: written };
}

async function renameNote(newName) {
  restoreChoice();
  if (!chosen) return { ok: false, error: 'No note is open.' };
  const answer = obj(await api.post(`${VAULT_DOOR}/rename`, {
    category: chosen.category,
    name: chosen.name,
    newName: String(newName || '').trim(),
  }));
  const written = answer.ok === true || answer.status === 'ok';
  if (written) {
    chooseNote(chosen.category, str(answer.name) || String(newName).trim());
    document.dispatchEvent(new CustomEvent('unstrata-vault-saved', { detail: 'note renamed' }));
  }
  return { ...answer, ok: written };
}

async function deleteNote() {
  restoreChoice();
  if (!chosen) return { ok: false, error: 'No note is open.' };
  const answer = obj(await api.post(`${VAULT_DOOR}/delete`, {
    category: chosen.category,
    name: chosen.name,
  }));
  const written = answer.ok === true || answer.status === 'ok';
  if (written) {
    forgetNote();
    document.dispatchEvent(new CustomEvent('unstrata-vault-saved', { detail: 'note deleted' }));
  }
  return { ...answer, ok: written };
}

function openRenameDialog() {
  restoreChoice();
  if (!chosen) return;
  const input = make('input', 'notes__rename-input');
  input.type = 'text';
  input.value = chosen.name;
  input.setAttribute('aria-label', 'New note name');
  const note = say('notes__stage__note xs muted', 'The file stays in this category.');
  openTuningModal({
    id: 'note-rename',
    title: 'Rename note',
    sections: [input, note],
    primaryLabel: 'Rename',
    secondaryLabel: 'Cancel',
    onPrimary: (shell) => {
      const name = str(input.value).trim();
      if (!name) { note.textContent = 'A note needs a name.'; return; }
      shell.close('rename');
      void renameNote(name);
    },
    onSecondary: (shell) => shell.close('cancel'),
  });
  input.focus();
}

function openDeleteDialog() {
  restoreChoice();
  if (!chosen) return;
  const note = chosen;
  openTuningModal({
    id: 'note-delete',
    title: 'Delete note?',
    sections: [say('notes__stage__note', `Delete ${note.category}/${note.name}? This cannot be undone.`)],
    primaryLabel: 'Delete note',
    secondaryLabel: 'Cancel',
    onPrimary: (shell) => {
      shell.close('delete');
      void deleteNote();
    },
    onSecondary: (shell) => shell.close('cancel'),
  });
}

/* ---------- the frontmatter split (UI Overhaul 3) ----------
   The note on disk carries its YAML block between the first pair of rules; the editor never shows it.
   The split returns the block's lines and the body under it, so the textarea edits the body alone and
   the host's write door re-stamps the header - the file keeps valid frontmatter while the UI stays a
   clean page. A file without a block is a plain legacy note: the block is empty and the whole text is
   the body, which is exactly how a note the app never wrote should read. */
export function splitFrontmatter(text) {
  const lines = String(text || '').split('\n');
  if (!lines.length || str(lines[0]).trim() !== '---') return { block: [], body: String(text || ''), skip: 0 };
  for (let i = 1; i < lines.length; i += 1) {
    if (str(lines[i]).trim() === '---') {
      let from = i + 1;
      if (str(lines[from]).trim() === '') from += 1;
      return { block: lines.slice(1, i), body: lines.slice(from).join('\n'), skip: from };
    }
  }
  /* A lone opening rule is not a block: the note is plain text from the first line. */
  return { block: [], body: String(text || ''), skip: 0 };
}

/* The note's outgoing and backlink references in one walk of the vault (UI Overhaul 3). */
export async function vaultLinks() {
  return await api.post(`${VAULT_DOOR}/links`, {});
}

/* The lines a checkbox click may land on, spelled the way the host's toggle door counts them: the
   frontmatter block is skipped as lines, and a fence that opened stays open until it closes. */
function taskLines(lines) {
  const rows = [];
  let start = 0;
  if (lines.length && str(lines[0]).trim() === '---') {
    for (let i = 1; i < lines.length; i += 1) {
      if (str(lines[i]).trim() === '---') {
        start = i + 1;
        break;
      }
    }
  }
  let fenced = false;
  for (let i = start; i < lines.length; i += 1) {
    const raw = str(lines[i]);
    if (raw.replace(/\s+$/, '').startsWith('```')) {
      fenced = !fenced;
      continue;
    }
    if (fenced) continue;
    const cut = raw.replace(/^\s+/, '');
    if (cut.startsWith('- [') || cut.startsWith('* [')) rows.push({ line: i + 1, text: raw });
  }
  return rows;
}

/* The same multiset difference the host counts its delta with: a line that sits on both sides is not
   counted, so reordering a list costs nothing while a rewritten line costs one of each. */
function lineChange(previous, current) {
  const before = previous === '' ? [] : previous.split('\n');
  const after = current === '' ? [] : current.split('\n');
  const rest = before.slice();
  let added = 0;
  for (const line of after) {
    const at = rest.indexOf(line);
    if (at >= 0) rest.splice(at, 1);
    else added += 1;
  }
  /* What is left of the previous text after every current line claimed a match is what the note lost;
     the matched count is not a loss, and answering with it would paint -15 for a note that did not move. */
  return { added, removed: rest.length };
}

/* The answer this screen asks for: the walk of the vault, plus the note this window opened. One ask
   covers both because the stage cannot paint a note without knowing the categories that hold it. */
export async function vaultAsk() {
  restoreChoice();
  const walk = await api.post(`${VAULT_DOOR}/manifest`, {});
  if (!walk || walk.ok === false) return walk;
  const note = chosen;
  if (!note) return { manifest: walk, note: null };
  const found = await api.post(`${VAULT_DOOR}/read`, { category: note.category, name: note.name });
  return { manifest: walk, note: found };
}

/* A choice that names a file the walk no longer lists is dropped, so the stage paints the vault
   instead of a note some other editor deleted between two frames. */
export function noteIsThere(answer) {
  if (!chosen) return false;
  const rows = arr(obj(answer).categories);
  for (const group of rows) {
    if (str(obj(group).name) !== chosen.category) continue;
    for (const file of arr(obj(group).files)) {
      if (str(obj(file).name) === chosen.name) return true;
    }
  }
  return false;
}

/* ---------- the categories column ---------- */

/* The heading mark the Structure outline reads. It lives here with its readers: the line-preview
   renderer that used to own it is gone with the Keep redesign. */
const MARK_HEAD = /^(#{1,6})\s+(.*)$/;

/* Night Stage C: card previews are prose, not source. The host's summary can carry the file's own
   markdown - bold stars, inline code, list markers, checkbox ticks - and a card that prints them
   raw reads as a broken note. The strip is display-only: the disk file keeps every byte. */
function stripMarkdownForPreview(text) {
  return String(text || '')
    .replace(/(\*\*|__)(.*?)\1/g, '$2')
    .replace(/`([^`]*)`/g, '$1')
    .replace(/(^|\n)\s{0,3}#{1,6}\s+/g, '$1')
    .replace(/(^|\n)\s*[-*+]\s+\[[ xX]\]\s+/g, '$1')
    .replace(/(^|\n)\s*[-*+]\s+/g, '$1')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();
}

export function paintCards(host, manifest, taskRows, onToggle) {
  restoreChoice();
  host.textContent = '';
  /* The head row keeps the + New note door where the old Categories head carried it, and the column
     below it is the Keep overview: one rounded card per note with its title, the summary sentence the
     file itself carries, a category badge and its open checkboxes as interactive doors. Clicking the
     card opens the note; clicking a checkbox toggles that line in the file without opening anything. */
  const categories = arr(obj(manifest).categories);
  const headRow = make('div', 'notes__cats__head');
  headRow.append(say('notes__cats__label', 'Notes'));
  const add = make('button', 'notes__new');
  add.type = 'button';
  add.textContent = '+ New note';
  add.setAttribute('data-testid', 'notes-new');
  add.addEventListener('click', () => { void createNewNote(); });
  headRow.append(add);
  host.append(headRow);
  if (!categories.length) {
    host.append(say('notes__empty', 'The vault holds no notes yet. A note is a file the host writes under its data folder.'));
    return;
  }
  const rows = arr(taskRows);
  for (const group of categories) {
    const record = obj(group);
    const files = arr(record.files);
    const name = str(record.name) || 'unsorted';
    for (const file of files) {
      const entry = obj(file);
      const noteName = str(entry.name);
      const card = make('button', 'notes__card');
      card.type = 'button';
      card.dataset.cat = name;
      card.dataset.name = noteName;
      card.dataset.selected = chosen && chosen.category === name && chosen.name === noteName ? 'true' : 'false';
      const titleRow = make('div', 'notes__card__row');
      titleRow.append(say('notes__card__title', noteName));
      titleRow.append(say('notes__card__badge xs', name));
      card.append(titleRow);
      const snippet = stripMarkdownForPreview(entry.summary);
      if (snippet) card.append(say('notes__card__snippet xs muted', snippet));
      const mine = rows.filter((row) => str(obj(row).category) === name && str(obj(row).note).replace(/\.md$/, '') === noteName);
      if (mine.length) {
        const checks = make('div', 'notes__card__checks');
        for (const task of mine.slice(0, 3)) {
          const rec = obj(task);
          checks.append(taskCheck({ category: name, name: noteName }, num(rec.line), str(rec.text), str(rec.text), onToggle));
        }
        if (mine.length > 3) checks.append(say('notes__card__more xs muted', `+${mine.length - 3} more`));
        card.append(checks);
      }
      card.addEventListener('click', () => {
        chooseNote(name, noteName);
        document.dispatchEvent(new CustomEvent('unstrata-vault-open', { detail: 'card' }));
      });
      host.append(card);
    }
  }
}

/* One interactive checkbox row: the square, its words, and the door that flips the line in the file.
   The expect text travels with it, the way the host's toggle door compares. */
function taskCheck(note, line, text, expect, onToggle) {
  const done = /^\s*[-*] \[x\]/i.test(String(text || ''));
  const button = make('button', 'notes__check');
  button.type = 'button';
  button.dataset.line = String(line);
  button.dataset.checked = done ? 'true' : 'false';
  button.append(say('notes__check__box', ''));
  button.append(say('notes__check__text xs', String(text || '').replace(/^\s*[-*] \[[ x]\]\s*/, '')));
  button.addEventListener('click', (event) => {
    event.stopPropagation();
    const handler = typeof onToggle === 'function' ? onToggle : vaultToggle;
    void handler(line, String(text), note);
  });
  return button;
}

/* One checkbox, one line, one door. The note travels as a parameter so a card in the overview column
   and a row in the Structure pane can toggle a note that is not the one open in the editor - the
   screen repaints from that answer either way, so the file and the surface never disagree.
   HOTFIX RESTORE: the anti-resonance sweep deleted this door while the click handler above still
   named it, so every checkbox click threw a ReferenceError and the line never flipped on disk -
   a dead door the census could not see because the listener exists. The door is the host's own
   toggle route, verbatim as it shipped. */
export async function vaultToggle(line, expect, note) {
  const target = obj(note) && str(obj(note).category) ? obj(note) : chosen;
  if (!target) return null;
  const answer = await api.post(`${VAULT_DOOR}/toggle`, {
    category: target.category,
    name: target.name,
    line,
    expect,
  });
  if (answer && answer.status === 409) {
    /* The host refused because the line the preview showed is not the line on disk anymore. Nothing is
       guessed here: the stage repaints from a fresh read, and the person clicks the checkbox again at
       the line the new preview names. */
    const fresh = await api.post(`${VAULT_DOOR}/read`, { category: target.category, name: target.name });
    if (fresh && fresh.ok !== false) shownText = str(fresh.text);
    document.dispatchEvent(new CustomEvent('unstrata-vault-moved', { detail: answer.error || 'the line moved' }));
  }
  document.dispatchEvent(new CustomEvent('unstrata-vault-saved', { detail: 'checkbox toggled' }));
  return answer;
}

/* ---------- the stage: the editor, frontmatter-free (UI Overhaul 3) ----------
   The note opens as a page: a dedicated title input, one compact formatting toolbar and the textarea
   that carries the body alone - the YAML block never meets the editor, because the host re-stamps it
   on every write. The textarea is a real textarea: native undo, native selection, no contentEditable
   layer between a keystroke and the file. */
export function paintStage(host, answer) {
  restoreChoice();
  host.textContent = '';
  const record = obj(answer);
  if (str(record.status) === 'gone' || str(record.status) === 'error') {
    host.append(say('notes__stage__note', str(record.reason) || 'that note is not on disk; the list beside names what is.'));
    /* Night Stage C: the missing-note plate carries words only; the one "+ New note" door lives in
       the Notes header row. */
    return;
  }
  const fields = obj(record.fields);
  const title = str(fields.title) || str(record.name) || 'note';
  const head = make('div', 'notes__stage__head');
  const badge = say('notes__stage__badge xs', '');
  head.append(badge);
  if (str(fields.verified) === 'true') head.append(say('notes__stage__flag xs is-verified', 'Verified'));
  else head.append(say('notes__stage__flag xs is-unverified', 'Not verified'));
  const chat = str(uiPref('sessionOpen', ''));
  if (chat && str(fields.chat_id) === chat) {
    head.append(say('notes__stage__capsule xs', `from this chat - ${sessionTitle(chat) || chat}`));
  }
  host.append(head);

  const wrap = make('div', 'notes__editor-wrap');
  const titleInput = document.createElement('input');
  titleInput.className = 'notes__editor-title';
  titleInput.type = 'text';
  titleInput.value = title;
  titleInput.setAttribute('aria-label', 'Note title');
  titleInput.spellcheck = false;
  wrap.append(titleInput);

  const field = document.createElement('textarea');
  field.className = 'notes__editor';
  field.setAttribute('aria-label', 'Note body');
  field.spellcheck = false;
  field.value = splitFrontmatter(str(record.text)).body;
  wrap.append(field);
  wrap.append(makeToolbar(field));

  const doors = make('div', 'notes__stage__doors');
  const save = make('button', 'notes__stage__save');
  save.type = 'button';
  save.textContent = 'Save note';
  const answerTo = (answer2) => {
    if (!badge) return;
    if (answer2 && answer2.ok === true) { badge.textContent = 'saved here'; return; }
    badge.textContent = str((answer2 && (answer2.error || answer2.reason)) || 'the host refused');
  };
  save.addEventListener('click', () => {
    save.disabled = true;
    void vaultSave(titleInput.value, field.value).then((reply) => {
      save.disabled = false;
      answerTo(reply);
      if (reply && reply.ok === true) {
        document.dispatchEvent(new CustomEvent('unstrata-vault-saved', { detail: 'saved here' }));
      }
    });
  });
  const rename = make('button', 'notes__stage__rename');
  rename.type = 'button';
  rename.textContent = 'Rename';
  rename.addEventListener('click', openRenameDialog);
  const drop = make('button', 'notes__stage__delete');
  drop.type = 'button';
  drop.textContent = 'Delete';
  drop.addEventListener('click', openDeleteDialog);
  doors.append(save, rename, drop);
  wrap.append(doors);
  host.append(wrap);

  /* A pending jump from a card, an outline row or a link lands the caret and the fade on the passage
     the moment the editor exists, not a frame later. */
  if (focusEditorNext) {
    focusEditorNext = false;
    field.focus();
  }
  if (pendingJump) {
    const jump = pendingJump;
    pendingJump = null;
    if (jump.category === chosen.category && jump.name === chosen.name) {
      flashHighlight(jump.line || 1, str(record.text));
    }
  }
}

/* The formatting toolbar: six doors that wrap or toggle standard Markdown at the caret, one per mark
   a note leans on. Every write goes through the textarea's own selection APIs so native undo keeps
   the whole history - a programmatic value swap would throw the undo stack away. */
function makeToolbar(field) {
  const bar = make('div', 'notes__toolbar', {});
  bar.setAttribute('role', 'group');
  bar.setAttribute('aria-label', 'Formatting');
  const mark = (label, aria, fn) => {
    const button = make('button', 'notes__toolbar__btn xs');
    button.type = 'button';
    button.textContent = label;
    button.setAttribute('aria-label', aria);
    button.dataset.fmt = fn.key;
    button.addEventListener('click', () => fn.run(field));
    bar.append(button);
  };
  mark('Bold', 'Bold selection', { key: 'bold', run: (f) => wrapSelection(f, '**', '**') });
  mark('Italic', 'Italicize selection', { key: 'italic', run: (f) => wrapSelection(f, '*', '*') });
  mark('Code', 'Wrap selection in code', { key: 'code', run: (f) => wrapSelection(f, '`', '`') });
  mark('Heading', 'Heading on the line', { key: 'heading', run: (f) => toggleLinePrefix(f, '## ') });
  mark('List', 'Bullet list on the line', { key: 'bullet', run: (f) => toggleLinePrefix(f, '- ') });
  mark('Check', 'Checkbox on the line', { key: 'checkbox', run: (f) => toggleCheckLine(f) });
  return bar;
}

/* Wrap the selection in a pair, or unwrap it when the selection already sits inside one: a mark the
   person applies twice is a mark they removed, and that is the whole contract of a toggle. */
function wrapSelection(field, open, close) {
  const start = field.selectionStart || 0;
  const end = field.selectionEnd || 0;
  const value = field.value;
  const before = value.slice(0, start);
  const mid = value.slice(start, end);
  const after = value.slice(end);
  const wrapped = mid.startsWith(open) && mid.endsWith(close) && mid.length >= open.length + close.length;
  const replacement = wrapped ? mid.slice(open.length, mid.length - close.length) : `${open}${mid}${close}`;
  insertText(field, before, replacement, after, start + open.length, replacement.length - (open.length + close.length));
}

/* One line's prefix, toggled: present means removed, absent means added. */
function toggleLinePrefix(field, prefix) {
  const value = field.value;
  const start = field.selectionStart || 0;
  const end = field.selectionEnd || 0;
  const lineStart = value.lastIndexOf('\n', start - 1) + 1;
  let lineEnd = value.indexOf('\n', end);
  if (lineEnd < 0) lineEnd = value.length;
  const line = value.slice(lineStart, lineEnd);
  const bare = line.replace(/^#{1,6}\s+|^[-*+]\s+/, '');
  const has = line.startsWith(prefix);
  const next = has ? bare : `${prefix}${bare}`;
  insertText(field, value.slice(0, lineStart), next, value.slice(lineEnd), lineStart + (has ? 0 : prefix.length), 0);
}

/* The checkbox line: open becomes done, done becomes open, plain becomes open. */
function toggleCheckLine(field) {
  const value = field.value;
  const start = field.selectionStart || 0;
  const lineStart = value.lastIndexOf('\n', start - 1) + 1;
  let lineEnd = value.indexOf('\n', start);
  if (lineEnd < 0) lineEnd = value.length;
  const line = value.slice(lineStart, lineEnd);
  let next;
  if (/^\s*- \[x\]/i.test(line)) next = line.replace(/^(\s*- )\[x\]/i, '$1[ ]');
  else if (/^\s*- \[ \]/.test(line)) next = line.replace(/^(\s*- )\[ \]/, '$1[x]');
  else next = `- [ ] ${line.replace(/^\s*[-*+]\s+/, '')}`;
  insertText(field, value.slice(0, lineStart), next, value.slice(lineEnd), lineStart + next.length, 0);
}

/* The one write door into the textarea: a range replacement that keeps the undo stack, because the
   browser's own insert command is the only write that records history in a textarea. A host without
   the command falls back to the value swap and pays the undo stack for it. */
function insertText(field, prefix, replacement, suffix, caret, caretSpan) {
  const next = `${prefix}${replacement}${suffix}`;
  let done = false;
  try {
    field.focus({ preventScroll: true });
    field.setSelectionRange(prefix.length, prefix.length + replacement.length);
    done = document.execCommand('insertText', false, replacement);
  } catch { /* the fallback below carries it */ }
  if (!done) {
    field.value = next;
    field.setSelectionRange(prefix.length + caret, prefix.length + caret + Math.max(0, caretSpan));
    field.dispatchEvent(new Event('input', { bubbles: true }));
  }
}

/* ---------- the Structure & Links pane (UI Overhaul 3) ----------
   The right column stops being a statistics dump and becomes the note's own map: a live outline of
   its headings and checkboxes, the references it sends out with a Copy and an Insert door each, and
   the notes that link back to it. The Open Local Vault door keeps its seat at the foot. */
export function paintStructure(host, answer, links, folder) {
  host.textContent = '';
  host.dataset.folder = str(folder) || '';
  host.append(say('notes__aside__title', 'Structure & links'));
  const record = obj(answer);
  const text = str(record.text);
  const split = splitFrontmatter(text);
  const lines = split.body.split('\n');
  const skip = split.skip || 0;
  let fenced = false;
  const outline = make('div', 'notes__struct__outline');
  let found = 0;
  lines.forEach((raw, index) => {
    const number = index + 1 + skip;
    if (raw.replace(/\s+$/, '').startsWith('```')) { fenced = !fenced; return; }
    if (fenced) return;
    const cut = raw.replace(/^\s+/, '');
    if (/^\s*[-*] \[[ x]\]/i.test(cut) || /^\s*[-*] \[[ x]\]/.test(cut)) {
      const done = /^\s*[-*] \[x\]/i.test(cut);
      const row = taskCheck(chosen, number, raw, raw, null);
      row.classList.add('notes__struct__check');
      outline.append(row);
      found += 1;
      return;
    }
    const heading = MARK_HEAD.exec(raw);
    if (heading && heading[1].length <= 3) {
      const row = make('button', `notes__struct__head notes__struct__head--h${heading[1].length}`);
      row.type = 'button';
      row.textContent = heading[2];
      row.addEventListener('click', () => flashHighlight(number, text));
      outline.append(row);
      found += 1;
    }
  });
  if (!found) outline.append(say('notes__struct__empty xs muted', 'No headings or checkboxes in this note yet.'));
  host.append(outline);

  const mine = arr(obj(links).links).find((row) => str(obj(row).category) === (chosen && chosen.category) && str(obj(row).name) === (chosen && chosen.name));
  const outgoing = arr(obj(mine).outgoing);
  if (outgoing.length) {
    const block = make('div', 'notes__struct__block');
    block.append(say('notes__struct__label xs muted', 'Outgoing links'));
    for (const link of outgoing) {
      const rec = obj(link);
      const row = make('div', 'notes__struct__link');
      /* The reference itself is the jump door: one click switches to the note it names and scrolls to
         the section it names, the way the handoff asks every [[Note#Section]] to behave. */
      const jump = make('button', 'notes__struct__link__text xs');
      jump.type = 'button';
      jump.textContent = str(rec.raw);
      jump.title = `Open ${str(rec.target)}${str(rec.section) ? ` at ${str(rec.section)}` : ''}`;
      jump.addEventListener('click', () => { void jumpToNote('', str(rec.target), str(rec.section)); });
      row.append(jump);
      const copy = make('button', 'notes__struct__link__btn xs');
      copy.type = 'button';
      copy.textContent = 'Copy link';
      copy.addEventListener('click', () => { void copyLink(str(rec.raw)); });
      const insert = make('button', 'notes__struct__link__btn xs');
      insert.type = 'button';
      insert.textContent = 'Insert link';
      insert.addEventListener('click', () => insertLink(str(rec.raw)));
      row.append(copy, insert);
      block.append(row);
    }
    host.append(block);
  }
  const backKey = chosen ? str(chosen.name).toLowerCase() : '';
  const backlinks = arr(obj(obj(links).backlinks)[backKey]);
  if (backlinks.length) {
    const block = make('div', 'notes__struct__block');
    block.append(say('notes__struct__label xs muted', 'Linked from'));
    for (const link of backlinks) {
      const rec = obj(link);
      const row = make('button', 'notes__struct__back xs');
      row.type = 'button';
      row.textContent = `${str(rec.name)}${str(rec.section) ? ` - ${str(rec.section)}` : ''}`;
      row.addEventListener('click', () => {
        /* The section a backlink names lives in THIS note, not in the one linking to it, so the jump
           carries the source's name alone and lands on the top of it. */
        void jumpToNote(str(rec.category), str(rec.name), '');
      });
      block.append(row);
    }
    host.append(block);
  }

  const door = make('button', 'notes__aside__door');
  door.type = 'button';
  door.textContent = 'Open Local Vault';
  door.addEventListener('click', () => { void openVaultFolder(); });
  host.append(door);
  const foot = say('notes__aside__note xs muted', str(folder) ? 'The local vault folder is ready.' : 'The vault folder the walk reported.');
  host.append(foot);
}

/* The jump door: a heading, a checkbox or a link row asks the screen to move to a passage, in this
   note or in another one. The choice changes, the screen repaints from that choice, and the caret and
   the fade land once the editor for the new note exists. */
let pendingJump = null;

export function requestJump(category, name, line, section, fullText) {
  pendingJump = { category: str(category), name: str(name), line: num(line, 0), section: str(section), fullText: str(fullText) };
}

/* Resolve a [[Note#Section]] reference to the note it names and the line its section opens on, then
   ask the screen to move there. A section that names no heading lands on the top of the note. */
export async function jumpToNote(category, name, section) {
  let target = { category: str(category), name: str(name) };
  const walk = await api.post(`${VAULT_DOOR}/manifest`, {});
  if (walk && walk.ok !== false) {
    const wanted = arr(obj(walk).categories);
    let hit = null;
    for (const group of wanted) {
      for (const file of arr(obj(group).files)) {
        if (str(obj(file).name).toLowerCase() === target.name.toLowerCase()) {
          hit = { category: str(obj(group).name), name: str(obj(file).name) };
        }
      }
    }
    if (hit) target = hit;
  }
  let line = 1;
  const read = await api.post(`${VAULT_DOOR}/read`, { category: target.category, name: target.name });
  const text = str(obj(read).text);
  if (str(section)) {
    const split = splitFrontmatter(text);
    const lines = split.body.split('\n');
    let fenced = false;
    for (let i = 0; i < lines.length; i += 1) {
      const raw = lines[i];
      if (raw.replace(/\s+$/, '').startsWith('```')) { fenced = !fenced; continue; }
      if (fenced) continue;
      const heading = MARK_HEAD.exec(raw);
      if (heading && heading[2].trim().toLowerCase() === str(section).trim().toLowerCase()) {
        line = i + 1 + (split.skip || 0);
        break;
      }
    }
  }
  chooseNote(target.category, target.name);
  requestJump(target.category, target.name, line, '', text);
  document.dispatchEvent(new CustomEvent('unstrata-vault-open', { detail: 'jump' }));
}

/* Copy link: the reference travels to the clipboard through the browser's own door, with a textarea
   fallback for a window the clipboard refuses. Nothing is logged and nothing is stored. */
async function copyLink(raw) {
  const text = str(raw);
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch { /* the fallback below carries it */ }
  try {
    const scratch = document.createElement('textarea');
    scratch.value = text;
    scratch.setAttribute('aria-hidden', 'true');
    document.body.append(scratch);
    scratch.select();
    document.execCommand('copy');
    scratch.remove();
  } catch { /* a refused clipboard is a refused clipboard */ }
  return false;
}

/* Insert link: the reference lands at the caret of the open editor, through the same undo-safe write
   the toolbar uses, so Ctrl+Z takes it straight back out. */
function insertLink(raw) {
  const field = document.querySelector('.notes__editor');
  if (!field) return;
  const start = field.selectionStart || field.value.length;
  const end = field.selectionEnd || start;
  insertText(field, field.value.slice(0, start), str(raw), field.value.slice(end), start + str(raw).length, 0);
  field.focus({ preventScroll: true });
}

export function paintBadge(host, answer) {
  const current = str(obj(answer).text);
  const change = lineChange(shownText, current);
  shownText = current;
  const moved = change.added + change.removed;
  host.textContent = moved ? `+${change.added} / -${change.removed} lines` : 'unchanged since this window opened it';
}

/* ---------- jump and the highlight fade (UI Overhaul 3) ----------
   One timer for the life of the module: a jump replaces the previous fade instead of stacking a
   second one, and every repaint clears it, so no orphaned timeout keeps the editor busy.
   HOTFIX RESTORE: the anti-resonance sweep deleted this painter while the jump door and the
   outline rows still named it, so a backlink jump threw a ReferenceError inside the stage paint
   and the passage fade never landed. The painter is the one that shipped, verbatim. */
let highlightTimer = 0;

export function flashHighlight(lineNo, fullText) {
  const field = document.querySelector('.notes__editor');
  const wrap = field ? field.closest('.notes__editor-wrap') : null;
  if (!field || !wrap || !Number.isFinite(Number(lineNo)) || Number(lineNo) < 1) return;
  if (highlightTimer) { clearTimeout(highlightTimer); highlightTimer = 0; }
  const old = wrap.querySelector('.notes__highlight');
  if (old) old.remove();
  /* The skip comes from the FILE's text, because the editor holds the body alone and a file line
     number means nothing to it until the header's own lines are taken off. */
  const fileSkip = splitFrontmatter(String(fullText || '')).skip || 0;
  const body = field.value.split('\n');
  const at = Math.max(0, Math.min(body.length - 1, Number(lineNo) - 1 - fileSkip));
  /* The mirror carries every line above the target, in the textarea's own face and measure, so its
     height is the target line's offset - wrapping included - without ever touching the live field. */
  const mirror = make('div', 'notes__mirror');
  mirror.setAttribute('aria-hidden', 'true');
  const cs = getComputedStyle(field);
  mirror.style.whiteSpace = cs.whiteSpace;
  mirror.style.wordWrap = cs.overflowWrap;
  mirror.style.overflowWrap = cs.overflowWrap;
  mirror.style.font = cs.font;
  mirror.style.lineHeight = cs.lineHeight;
  mirror.style.letterSpacing = cs.letterSpacing;
  mirror.style.padding = cs.padding;
  mirror.style.width = `${field.clientWidth}px`;
  mirror.textContent = body.slice(0, at).join('\n');
  wrap.append(mirror);
  const top = mirror.getBoundingClientRect().height + (parseFloat(cs.paddingTop) || 0);
  mirror.remove();
  const bar = make('div', 'notes__highlight');
  bar.setAttribute('aria-hidden', 'true');
  bar.style.top = `${Math.round(top - field.scrollTop)}px`;
  wrap.append(bar);
  /* Smooth scroll to the passage: a third of the viewport down reads as "arrived", not "jumped". */
  field.scrollTop = Math.max(0, Math.round(top - field.clientHeight / 3));
  field.focus({ preventScroll: true });
  highlightTimer = setTimeout(() => {
    highlightTimer = 0;
    bar.remove();
  }, 1700);
}

/* ---------- the totals and the open tasks ---------- */

export function paintTotals(host, answer) {
  const record = obj(answer);
  host.textContent = '';
  /* A count is a label and a number in two nodes, not one sentence: the number is what a person reads
     first, and the sheet can lift it without parsing a string back apart. */
  host.append(row('notes__total__files', 'Total files', num(record.notes)));
  host.append(row('notes__total__tokens', 'Tokens inside', kTokensExact(num(record.tokens))));
  host.append(row('notes__total__tasks', 'Unfinished tasks', num(record.openTasks)));
}

function row(cls, label, value) {
  const line = make('div', cls);
  line.append(say('notes__total__label', label));
  line.append(say('notes__total__value', value));
  return line;
}

export async function vaultSearch(term) {
  const query = str(term).trim();
  if (!query) return null;
  return await api.post(`${VAULT_DOOR}/search`, { query, context_lines: 3, max_matches: 12 });
}


