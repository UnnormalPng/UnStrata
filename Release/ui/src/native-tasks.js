/* native-tasks.js - Stage 3A: the Skills, Tasks and Notes screens with the skill editor. Split out of native.js without behavior changes. */

import { api } from './api-client.js';
import { arr, obj, str } from './state.js';
import { el, plate, plateCache, screenEmpty, screenHead, screenOffline } from './native-frame.js';
import { forgetNote, noteIsThere, openNote, paintBadge, paintCards, paintStage, paintStructure, vaultAsk, vaultLinks } from './vault.js';
import { go, route } from './native.js';
import { openTuningModal } from './modal.js';

function skillsMarkup() {
  const body = el('div', 'main__body', { 'data-screen': 'skills', hidden: 'true', 'data-testid': 'skills-screen' });
  const head = screenHead('Skills', 'Skill folders beside this release. A folder carrying SKILL.md is a skill the agent can read.');
  const door = el('button', 'st-btn st-btn--primary skills-new', { type: 'button', text: '+ New skill' });
  door.addEventListener('click', () => openSkillEditor(null));
  head.append(door);
  body.append(head);
  body.append(el('div', 'skills', { role: 'list', 'aria-label': 'Skills' }));
  /* UI Overhaul 2: the editor is a compact centered modal now (./modal.js), built fresh on every
     open - the screen carries the list alone, and the form no longer lives as a full-screen strip
     under it. */
  return body;
}



/* The Notes plate. The containers are built here and the module fills them, so the route owns the
   screen and the vault module owns the doors: one owner each, and the note text never lives in a copy
   of this layer. The reference draws the head as one line - the name of the screen at the left, the
   phrase box at the right - and the three plates below it take the height of the window, so the search
   row belongs to the head rather than to the foot of the screen. */
/* The Notes screen (UI Overhaul 3): one screen, two surfaces. The head carries a centered segmented
   switch - Notes | Tasks - with a live badge on Tasks while background work is running; the Notes
   surface is the Keep column, the editor and the Structure & Links pane; the Tasks surface is the four
   status filters over the centered task board. The old top-right search bar is gone: the global
   Ctrl+K Search in the top bar is the one door that searches notes and chats together. */
function notesMarkup() {
  const body = el('div', 'main__body', { 'data-screen': 'notes', hidden: 'true', 'data-testid': 'notes-screen' });
  const head = screenHead('Notes');
  const switchRow = el('div', 'notes__switch-row');
  const seg = el('div', 'notes__switch', { role: 'tablist', 'aria-label': 'Notes or Tasks' });
  const notesTab = el('button', 'notes__switch__item', { type: 'button', role: 'tab', 'data-sub': 'notes', 'aria-selected': 'true', text: 'Notes' });
  const tasksTab = el('button', 'notes__switch__item', { type: 'button', role: 'tab', 'data-sub': 'tasks', 'aria-selected': 'false' });
  /* Night Stage C: the el() factory takes (tag, class, attrs) - the attrs object landed in the class
     slot and the Tasks label rendered as an empty span, so the switcher read as one option. */
  tasksTab.append(el('span', '', { text: 'Tasks' }));
  const badge = el('span', 'notes__switch__badge xs', { hidden: 'true', 'data-testid': 'notes-tasks-badge' });
  tasksTab.append(badge);
  seg.append(notesTab, tasksTab);
  /* One delegated listener owns both tabs: the segment never grows with the number of surfaces. */
  seg.addEventListener('click', (event) => {
    const item = event.target && event.target.closest ? event.target.closest('.notes__switch__item') : null;
    if (!item) return;
    setNotesSubtab(item.dataset.sub === 'tasks' ? 'tasks' : 'notes');
  });
  switchRow.append(seg);
  head.append(switchRow);
  body.append(head);
  const notesPanel = el('div', 'notes__panel notes__panel--notes');
  const columns = el('div', 'notes__columns');
  columns.append(el('div', 'notes__cats', { role: 'list', 'aria-label': 'Notes', 'data-testid': 'notes-categories' }));
  columns.append(el('div', 'notes__stage', { 'aria-label': 'The note this window opened', 'data-testid': 'notes-content' }));
  columns.append(el('div', 'notes__aside', { 'aria-label': 'Structure and links', 'data-testid': 'notes-aside' }));
  notesPanel.append(columns);
  const tasksPanel = el('div', 'notes__panel notes__panel--tasks', { hidden: 'true' });
  const create = el('div', 'notes__task-create');
  const input = el('input', 'unstrata-run__input notes__task-input', { type: 'text', 'aria-label': 'New task', placeholder: 'New task' });
  const add = el('button', 'st-btn notes__task-add', { type: 'button', text: 'Add task', 'data-task-action': 'create' });
  create.append(input, add);
  tasksPanel.append(create);
  tasksPanel.append(el('div', 'notes__filters', { role: 'group', 'aria-label': 'Task status filters' }));
  tasksPanel.append(el('div', 'notes__board', { role: 'list', 'aria-label': 'Tasks' }));
  tasksPanel.addEventListener('click', (event) => {
    const target = event.target && event.target.closest ? event.target : null;
    if (!target) return;
    const action = target.closest('[data-task-action]');
    if (action) {
      void handleTaskAction(action.dataset.taskAction, action, tasksPanel);
      return;
    }
    const filter = target.closest('[data-filter]');
    if (!filter) return;
    const key = filter.dataset.filter;
    taskFilter = taskFilter === key ? '' : key;
    const known = plateCache.get('notes');
    if (known) renderTaskBoard(tasksPanel, known[2]);
    else void paintNotes();
  });
  body.append(notesPanel, tasksPanel);
  return body;
}

/* Which surface the Notes screen shows, and which task filter its board carries. Both live here for
   the life of the window: a sub-tab is a view state, not a route, and the route door below maps
   go("tasks") onto it so every programmatic caller lands in the same place. */
let notesSub = 'notes';
let taskFilter = '';

export function setNotesSubtab(name) {
  const next = name === 'tasks' ? 'tasks' : 'notes';
  const changed = notesSub !== next;
  notesSub = next;
  const screen = document.querySelector('.main__body[data-screen="notes"]');
  if (screen) {
    for (const item of screen.querySelectorAll('.notes__switch__item')) {
      item.setAttribute('aria-selected', item.dataset.sub === notesSub ? 'true' : 'false');
    }
    const notesPanel = screen.querySelector('.notes__panel--notes');
    const tasksPanel = screen.querySelector('.notes__panel--tasks');
    if (notesPanel) notesPanel.hidden = notesSub !== 'notes';
    if (tasksPanel) tasksPanel.hidden = notesSub !== 'tasks';
  }
  /* Night Stage C: the top bar names the surface the moment it switches, before the vault walk
     repaints the notes side. The Notes plate carries a freshness window, so an explicit surface
     switch drops the cached answer: the board must never paint from a read older than the switch. */
  const head = document.querySelector('.main__head__title');
  if (head && route === 'notes') {
    const next = notesSub === 'tasks' ? 'Tasks' : 'Notes';
    if (head.textContent !== next) head.textContent = next;
  }
  if (changed) plateCache.delete('notes');
  void paintNotes();
}


/* Skills are folders beside the release. The host answers `/api/skills` with a bare array - wrapping it
   into an object here is what made the screen throw - so the painter reads the array as it arrives. A
   refusal paints the host's own sentence; an empty list says "no folders", which is a fact, not a bug.
   Two groups, because a folder the release shipped and a folder the person wrote are not the same
   thing: only the second one can be taken away here. */
const USER_MARKER = 'owner: user';
const isUserSkill = (skill) => str(obj(skill).body).includes(USER_MARKER);

function renderSkills(list, answer) {
  list.textContent = '';
  if (!answer) { list.append(screenOffline('The host is not answering; no skill list arrived.')); return; }
  if (answer.ok === false) { list.append(screenEmpty(answer.error || 'The host refused this request.')); return; }
  const found = arr(answer);
  if (!found.length) { list.append(screenEmpty('No skill folders beside this release.')); return; }
  const shipped = found.filter((skill) => !isUserSkill(skill));
  const written = found.filter(isUserSkill);
  if (shipped.length) list.append(skillGroup('Built in with the release', shipped));
  if (written.length) list.append(skillGroup('Written here', written));
}

function skillGroup(title, skills) {
  const group = el('div', 'skill-group', { role: 'group', 'aria-label': title });
  group.append(el('h3', 'skill-group__title xs muted', { text: title }));
  for (const skill of skills) group.append(skillRow(skill));
  return group;
}

/* The host answers a skill with the whole file, its own header included: the title line, the
   description line and the triggers line are written by the host on every save. The editor edits the
   body the person wrote, so those three lines are dropped here; sending them back would stack a second
   header on the file each time it is saved. */
function bodyOf(record) {
  const lines = str(record.body).split('\n');
  if (lines.length && lines[0].startsWith('#')) lines.shift();
  if (lines.length && str(record.description) && lines[0] === str(record.description)) lines.shift();
  if (lines.length && lines[0].startsWith('triggers:')) lines.shift();
  /* The ownership marker is written by the save below, never typed, so it is dropped from the field
     instead of being copied into the body and stacked on every rewrite. */
  return lines.filter((line) => line.trim() !== USER_MARKER).join('\n').trim();
}

async function paintSkills() {
  const list = document.querySelector('.skills');
  if (!list) return null;
  return plate('skills', (answer) => renderSkills(list, answer), () => api.get('/api/skills'), () => list, 4000);
}

function skillRow(skill) {
  const record = obj(skill);
  const name = str(record.name) || str(record.id) || 'unnamed';
  const enabled = record.enabled !== false;
  const row = el('div', 'skill-row', { role: 'listitem' });
  const nameRow = el('div', 'skill-row__namerow');
  nameRow.append(el('div', 'skill-row__name', { text: name }));
  /* UI Overhaul 2: the protected folders wear their badge - a skill the release shipped is not a
     folder this window can take away, and the row says so before a door is offered. */
  if (!isUserSkill(record)) nameRow.append(el('span', 'skill-row__badge xs muted', { text: 'Built-in' }));
  row.append(nameRow);
  const description = str(record.description);
  if (description) row.append(el('div', 'skill-row__desc xs muted', { text: description }));
  const triggers = arr(record.triggers).map(str).filter(Boolean);
  if (triggers.length) {
    const chips = el('div', 'skill-chips');
    for (const trigger of triggers) chips.append(el('span', 'skill-chip xs', { text: trigger }));
    row.append(chips);
  }
  const size = Number(record.sizeKb);
  const parts = [str(record.source) || 'local'];
  if (Number.isFinite(size)) parts.push(`${size} KB`);
  if (Number.isFinite(Number(record.useCount))) parts.push(`used ${Number(record.useCount)} times`);
  const meta = el('div', 'skill-row__meta xs muted', { text: parts.join(' - ') });
  const controls = el('div', 'skill-row__controls');
  const toggle = el('button', 'st-switch', {
    type: 'button',
    'aria-pressed': enabled ? 'true' : 'false',
    'aria-label': `Use ${name}`,
  });
  toggle.addEventListener('click', async () => {
    toggle.disabled = true;
    const answer = await api.patch(`/api/skills/${encodeURIComponent(name)}`, { enabled: !enabled });
    toggle.disabled = false;
    /* The host answers a PATCH with the whole list it just rewrote, so the screen repaints from that
       answer rather than trusting the click. A refusal leaves the switch where it was. The skills plate
       carries a freshness window, so the switch drops the cached list first: the row must show the
       state the host just answered, never the state a moment ago. */
    if (answer && answer.ok !== false) {
      plateCache.delete('skills');
      void paintSkills();
    }
  });
  const edit = el('button', 'st-btn skill-row__action', { type: 'button', text: 'Edit' });
  edit.addEventListener('click', () => openSkillEditor(record));
  controls.append(toggle, edit);
  /* A folder the release shipped is protected: no door here can take it away, so none is offered. */
  if (isUserSkill(record)) {
    const remove = el('button', 'st-btn skill-row__action', { type: 'button', text: 'Remove' });
    remove.addEventListener('click', async () => {
      /* UI Overhaul 2: the host now answers DELETE /api/skills/{name} for a folder this window wrote;
         the row repaints from that answer, so the folder leaves the list the moment it leaves disk.
         A refusal - a protected folder, a stem the door refuses - prints as it arrived. */
      remove.disabled = true;
      const answer = await api.del(`/api/skills/${encodeURIComponent(name)}`);
      remove.disabled = false;
      if (answer && answer.ok !== false) {
        plateCache.delete('skills');
        void paintSkills();
      } else {
        meta.textContent = str(answer && answer.error) || 'The host refused the removal.';
      }
    });
    controls.append(remove);
  }
  row.append(meta, controls);
  return row;
}

/* The editor is a compact centered modal (UI Overhaul 2): the four fields the host stores in SKILL.md
   ride the shell's own body, and Save / Cancel are its footer pair, so the form is a 640px dialog over
   the list instead of a full-screen strip that pushed the list off the screen. The shell is built by
   ./modal.js, which owns Escape, the backdrop and the teardown - this layer owns the fields only. */
let skillEditing = null;

function buildSkillEditor() {
  const form = el('div', 'skill-editor', { role: 'group', 'aria-label': 'Skill editor' });
  const labelled = (text, control) => {
    const wrap = el('div', 'skill-editor__field');
    wrap.append(el('span', 'skill-editor__label xs muted', { text }), control);
    return wrap;
  };
  const name = el('input', 'skill-editor__name', { type: 'text', 'aria-label': 'Skill name', placeholder: 'rust_win32' });
  const desc = el('input', 'skill-editor__desc', { type: 'text', 'aria-label': 'Description', placeholder: 'What this skill does' });
  const triggers = el('input', 'skill-editor__triggers', { type: 'text', 'aria-label': 'Triggers, comma separated', placeholder: 'words that pull this skill in, comma separated' });
  const bodyField = el('textarea', 'skill-editor__body', { 'aria-label': 'Instructions - the body of SKILL.md', rows: '8', placeholder: 'The instructions the agent reads' });
  const note = el('div', 'skill-editor__note xs muted');
  form.append(
    labelled('Skill Name', name),
    labelled('Description', desc),
    labelled('Triggers (comma separated)', triggers),
    labelled('Instructions', bodyField),
    note,
  );
  return { form, name, desc, triggers, bodyField, note };
}

function openSkillEditor(skill) {
  const record = obj(skill);
  skillEditing = str(record.name) || str(record.id) || '';
  const fields = buildSkillEditor();
  /* A folder is named by its directory, so the name of an existing skill is not editable here; the
     host rewrites the file inside the folder it already has. */
  fields.name.value = skillEditing;
  fields.name.disabled = !!skillEditing;
  fields.desc.value = str(record.description);
  fields.triggers.value = arr(record.triggers).map(str).filter(Boolean).join(', ');
  fields.bodyField.value = bodyOf(record);
  fields.note.textContent = skillEditing
    ? 'The host rewrites SKILL.md inside this folder.'
    : 'The host writes a folder beside its own skills directory.';
  openTuningModal({
    id: 'skill-editor',
    title: skillEditing ? `Editing ${skillEditing}` : 'New skill',
    sections: [fields.form],
    primaryLabel: 'Save',
    secondaryLabel: 'Cancel',
    onPrimary: (shell) => { void saveSkill(shell, fields); },
    onSecondary: (shell) => shell.close('cancel'),
  });
  fields.name.focus();
}

async function saveSkill(shell, fields) {
  const { name: nameField, desc: descField, triggers: triggerField, bodyField, note } = fields;
  const name = str(nameField.value).trim();
  if (!name) { note.textContent = 'A skill needs a name.'; return; }
  const triggers = str(triggerField.value).split(',').map((t) => t.trim()).filter(Boolean);
  const description = str(descField.value).trim() || 'No description yet.';
  /* The marker line is this layer's own note inside the file: it is what tells a folder written here
     apart from a folder the release shipped, and it survives a restart without a browser copy. */
  const body = `${str(bodyField.value).trim() || 'No body yet.'}\n\n${USER_MARKER}\n`;
  note.textContent = 'Writing...';
  /* A new skill is an import: the host refuses one that declares tool access or points at files under
     scripts/ unless the request carries an explicit confirmation. The in-app modal asks for a second
     Save on the unchanged content, so no native dialog return value is involved. */
  const guardPrefix = 'Imported skills never auto-approve tools or auto-execute scripts/:';
  const importSignature = JSON.stringify([name, description, body, triggers]);
  const confirmedImport = !skillEditing && fields.confirmImport === importSignature;
  const payload = { name, description, body, triggers };
  if (confirmedImport) payload.confirm = true;
  let answer = skillEditing
    ? await api.patch(`/api/skills/${encodeURIComponent(skillEditing)}`, { description, body, triggers })
    : await api.post('/api/skills', payload);
  if (!answer || answer.ok === false) {
    const error = answer?.error || 'The host refused this request.';
    if (!skillEditing && !confirmedImport && String(error).startsWith(guardPrefix)) {
      fields.confirmImport = importSignature;
      note.textContent = 'This skill declares tool access or references files under scripts/. Imported skills never auto-approve tools or auto-execute scripts/. Press Save again to import the unchanged content with explicit confirmation.';
      return;
    }
  }
  if (!answer || answer.ok === false) { note.textContent = answer?.error || 'The host refused this request.'; return; }
  note.textContent = skillEditing ? `Rewrote ${skillEditing}.` : `Wrote ${name}.`;
  shell.close('saved');
  plateCache.delete('skills');
  void paintSkills();
}

/* The task board is the host's live answer: four counters and the rows behind them. Nothing is carried
   over from a previous run, and an empty board paints as an empty board. */
const TASK_COLUMNS = [['running', 'Running'], ['waiting', 'Waiting'], ['needs_attention', 'Needs attention'], ['done', 'Done']];

/* The Tasks surface inside Notes: four status filters over the centered board. The filter is a view
   state, so a press repaints the board without touching the route. */
function renderTaskBoard(screen, answer) {
  const filters = screen.querySelector('.notes__filters');
  const board = screen.querySelector('.notes__board');
  if (!filters || !board) return;
  filters.textContent = '';
  board.textContent = '';
  if (!answer) { board.append(screenOffline('The host is not answering; no task list arrived.')); return; }
  if (answer.ok === false) { board.append(screenEmpty(answer.error || 'The host refused this request.')); return; }
  const record = obj(answer);
  for (const [key, label] of TASK_COLUMNS) {
    const pill = el('button', 'notes__pill xs', { type: 'button', text: label });
    pill.dataset.filter = key;
    pill.setAttribute('aria-pressed', taskFilter === key ? 'true' : 'false');
    filters.append(pill);
  }
  let list = arr(record.tasks).map((task, index) => ({ task, index }));
  if (taskFilter) list = list.filter((entry) => str(obj(entry.task).status) === taskFilter);
  if (!list.length) {
    board.append(screenEmpty(taskFilter ? `No ${taskFilter.replace('_', ' ')} tasks right now.` : 'No tasks running on this host.'));
    return;
  }
  for (const entry of list) board.append(taskRow(entry.task, entry.index));
}

function renderNotes(answer, links) {
  const screen = document.querySelector('.main__body[data-screen="notes"]');
  if (!screen) return;
  const cats = screen.querySelector('.notes__cats');
  const stage = screen.querySelector('.notes__stage');
  const aside = screen.querySelector('.notes__aside');
  if (!cats || !stage || !aside) return;
  /* The head row of this screen names the note it is showing, the way the reference sheet writes
     `Notes - <note title>`; with nothing open it names the screen. */
  const head = document.querySelector('.main__head__title');
  const noteTitle = (text) => {
    if (!head || route !== 'notes') return;
    /* Night Stage C: the Tasks surface names itself in the top bar. A stale "Notes - ..." over a
       board of tasks read as a screen that never switched. */
    const next = notesSub === 'tasks' ? 'Tasks' : (text ? `Notes - ${text}` : 'Notes');
    if (head.textContent !== next) head.textContent = next;
  };
  noteTitle('');
  cats.textContent = '';
  stage.textContent = '';
  if (!answer) { cats.append(screenOffline('The host is not answering; no vault walk arrived.')); return; }
  if (answer.ok === false) { cats.append(screenEmpty(answer.error || 'The host refused this request.')); return; }
  const walk = obj(answer.manifest);
  /* A choice that names a file the walk no longer lists is dropped before the stage paints, so a note
     another editor deleted reads as the vault rather than as a file that is gone. */
  if (openNote() && !noteIsThere(walk)) forgetNote();
  paintCards(cats, walk, arr(walk.tasks));
  const note = answer.note;
  if (!note) {
    /* The stage names what it waits for instead of painting nothing: a click on a card opens the note
       it names. When the vault holds no notes at all there is nothing to click, so the plate says what
       is true of the vault rather than sending the reader to a card that does not exist. */
    const words = arr(walk.categories).length
      ? 'Click a card to open the note it names.'
      : 'The vault holds no notes yet. A note is a Markdown file the host writes under its data folder, and the cards beside name where one lands.';
    stage.append(el('div', 'notes__stage__empty', { text: words }));
    /* Night Stage C: the empty stage carries words, not a second door. The one "+ New note" lives
       in the Notes header row, where a person looks for it; a duplicate under the empty plate read
       as two different buttons doing the same thing. */
    paintStructure(aside, null, links, str(walk.folder));
    return;
  }
  paintStage(stage, obj(note));
  noteTitle(str(note.name) || str(obj(note.fields).title));
  const badge = stage.querySelector('.notes__stage__badge');
  if (badge) paintBadge(badge, obj(note));
  paintStructure(aside, obj(note), links, str(walk.folder));
}

async function paintNotes() {
  const screen = document.querySelector('.main__body[data-screen="notes"]');
  if (!screen) return null;
  /* One pass reads the three answers the screen paints from: the vault walk with the open note, the
     links walk for the Structure pane, and the task board for the switch badge and the Tasks surface.
     The plate keeps the last answer, so a route entry inside the freshness window shares the previous
     read instead of walking the vault again, and the four-second tick only repaints when an answer
     actually moved. The vault's own signals and the surface switch drop the cache (./native.js and
     setNotesSubtab above), so a save, a move, an open or a switch is never answered from the past. */
  return plate('notes', (answer) => {
    const [walk, links, tasks] = answer;
    const badge = screen.querySelector('.notes__switch__badge');
    if (badge) {
      const record = obj(tasks);
      const open = (Number(record.running) || 0) + (Number(record.waiting) || 0) + (Number(record.needs_attention) || 0);
      badge.textContent = open ? String(open) : '';
      badge.hidden = !open;
    }
    if (notesSub === 'tasks') renderTaskBoard(screen, tasks);
    renderNotes(walk, links);
  }, async () => Promise.all([
    vaultAsk(),
    vaultLinks().catch(() => null),
    api.get('/api/tasks').catch(() => null),
  ]), () => screen, 3000).then((answer) => {
    /* The shared header names the screen - or the open note - on EVERY route entry. A route change
       resets it to the bare screen name (paintHeadTitle), and a plate entry that answers from its
       freshness window skips the full repaint, so the headline is repainted here from the answer
       either way: the screen never shows a bare "Notes" over an open note. */
    const head = document.querySelector('.main__head__title');
    if (head && route === 'notes') {
      const walk = Array.isArray(answer) ? obj(answer[0]) : null;
      const note = obj(walk && walk.note);
      const named = str(note.name) || str(obj(note.fields).title);
      const next = notesSub === 'tasks' ? 'Tasks' : (named ? `Notes - ${named}` : 'Notes');
      if (head.textContent !== next) head.textContent = next;
    }
    return answer;
  });
}

function taskRow(task, index) {
  const record = obj(task);
  const row = el('div', 'task-row', { role: 'listitem' });
  row.append(el('div', 'task-row__title', { text: str(record.title) || str(record.name) || str(record.text) || str(record.id) || 'task' }));
  const status = str(record.status) || (record.done === true ? 'done' : 'running');
  row.append(el('div', 'task-row__status xs', { text: status }));
  const note = str(record.note) || str(record.detail);
  if (note) row.append(el('div', 'task-row__note xs muted', { text: note }));
  const actions = el('div', 'task-row__actions');
  const toggle = el('button', 'st-btn task-row__action xs', {
    type: 'button', text: status === 'done' ? 'Reopen' : 'Done',
    'data-task-action': 'toggle', 'data-task-index': String(index),
  });
  const drop = el('button', 'st-btn task-row__action xs', {
    type: 'button', text: 'Delete', 'data-task-action': 'delete', 'data-task-index': String(index),
  });
  actions.append(toggle, drop);
  row.append(actions);
  return row;
}

async function handleTaskAction(action, target, panel) {
  const board = panel.querySelector('.notes__board');
  try {
    const known = plateCache.get('notes');
    const current = known && known[2] ? obj(known[2]) : obj(await api.get('/api/tasks'));
    const list = arr(current.tasks).slice();
    if (action === 'create') {
      const input = panel.querySelector('.notes__task-input');
      const title = str(input && input.value).trim();
      if (!title) return;
      list.push({ title, status: 'running', note: '' });
    } else {
      const index = Number(target.dataset.taskIndex);
      if (!Number.isInteger(index) || index < 0 || index >= list.length) return;
      if (action === 'toggle') {
        const task = obj(list[index]);
        const status = str(task.status) || (task.done === true ? 'done' : 'running');
        list[index] = { ...task, status: status === 'done' ? 'running' : 'done', done: status !== 'done' };
      } else if (action === 'delete') {
        list.splice(index, 1);
      } else {
        return;
      }
    }
    const answer = await api.post('/api/tasks/save', { tasks: list });
    if (!answer || answer.ok === false) throw new Error(str(answer && answer.error) || 'The host refused the task change.');
    if (action === 'create') {
      const input = panel.querySelector('.notes__task-input');
      if (input) input.value = '';
    }
    plateCache.delete('notes');
    await paintNotes();
  } catch (error) {
    if (board) board.append(screenEmpty(str(error && error.message) || 'The task change could not be completed.'));
  }
}

export { notesMarkup, paintNotes, paintSkills, skillsMarkup };
