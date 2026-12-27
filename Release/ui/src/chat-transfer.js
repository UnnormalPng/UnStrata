/* Deep-hardening Stage 6: the chat context inspector and the session transfer doors.

   Three surfaces live here, one module:

   1. The context breakdown inspector. The "Context" button in the chat header (and the palette's
      "Inspect Context" action, which announces itself with the `unstrata-open-inspector` event)
      asks the host's `POST /api/chat/context-inspect` door for the canonical breakdown of the
      open chat - system frame, active tool schemas, memory index, history turns, attachments -
      and paints it as a monochrome modal with one segment bar per part, the exact token counts,
      the free headroom left in the model window and the auto-compaction threshold. The window
      never estimates: every figure comes from the door that assembles the prompt itself.

   2. The export doors. `GET /api/sessions/{id}/export?format=md|json|html` answers with the
      body, its MIME type and a file name; this module hands the bytes to the same blob-download
      recipe the bug-report door has always used. The chat row menu carries the three formats.

   3. The import door. `POST /api/sessions/import` takes a validated transcript under a fresh
      collision-safe id. A hidden file input reads a picked JSON file, the body rides the door,
      and a success repaints the session lists through the `unstrata-sessions-changed` event.
      The History toolbar carries this door beside the folder door.

   Every string is written with textContent - session titles, model names and imported text never
   ride innerHTML. The modal reuses the sheet recipe the global search and the palette already
   wear (see the `unstrata-insp` block in ./components.css): monochrome tokens only, no override,
   no blur, dark and light painted by the same cascade. */

import { api } from './api-client.js';
import { arr, obj, str } from './state.js';
import { flashComposerNote } from './dom.js';
import { registerEscapeOwner } from './shortcuts.js';

/* The open chat's id: the coordinator's own record when it is readable, the route as the floor. */
function activeChatId() {
  if (typeof window.unstrataActiveChatId === 'function') {
    const id = str(window.unstrataActiveChatId());
    if (id) return id;
  }
  const match = /^#\/chat\/([^/?#]+)/.exec(window.location.hash || '');
  return match ? decodeURIComponent(match[1]) : '';
}

/* ---------- the context breakdown inspector ---------- */

const SEGMENTS = [
  { key: 'system', label: 'System instructions' },
  { key: 'tools', label: 'Active tool schemas' },
  { key: 'memory', label: 'Memory / summary' },
  { key: 'history', label: 'Conversation history' },
  { key: 'attachments', label: 'Attachments' },
];

let modal = null;
let modalBody = null;
let modalStatus = null;
let modalCameFrom = null;

function modalIsOpen() {
  return !!modal && modal.dataset.open === 'true';
}

function buildModal() {
  if (modal) return modal;
  modal = document.createElement('div');
  modal.className = 'unstrata-insp';
  modal.dataset.open = 'false';
  modal.setAttribute('role', 'dialog');
  modal.setAttribute('aria-modal', 'true');
  modal.setAttribute('aria-label', 'Context breakdown');
  const plate = document.createElement('div');
  plate.className = 'unstrata-insp__plate';
  const bar = document.createElement('div');
  bar.className = 'unstrata-insp__bar';
  const title = document.createElement('span');
  title.className = 'unstrata-insp__title';
  title.textContent = 'Context breakdown';
  const quit = document.createElement('button');
  quit.type = 'button';
  quit.className = 'unstrata-insp__close';
  quit.title = 'Close (Escape)';
  quit.setAttribute('aria-label', 'Close context breakdown');
  quit.textContent = 'Close';
  quit.addEventListener('click', () => closeInspector());
  bar.append(title, quit);
  modalBody = document.createElement('div');
  modalBody.className = 'unstrata-insp__body';
  modalBody.dataset.testid = 'context-inspector-body';
  modalStatus = document.createElement('div');
  modalStatus.className = 'unstrata-insp__status';
  modalStatus.textContent = 'Measuring the open chat...';
  modalBody.append(modalStatus);
  plate.append(bar, modalBody);
  modal.append(plate);
  modal.addEventListener('pointerdown', (event) => {
    if (event.target === modal) closeInspector();
  });
  document.body.append(modal);
  return modal;
}

function closeInspector() {
  if (!modal) return;
  modal.dataset.open = 'false';
  const back = modalCameFrom;
  modalCameFrom = null;
  if (back && typeof back.focus === 'function' && document.contains(back)) back.focus();
}

function line(label, count, window, extra) {
  const seg = document.createElement('div');
  seg.className = 'unstrata-insp__seg';
  const head = document.createElement('div');
  head.className = 'unstrata-insp__segline';
  const name = document.createElement('span');
  name.textContent = label;
  const num = document.createElement('span');
  num.className = 'unstrata-insp__num';
  num.textContent = extra ? `${count} ${extra}` : `${count} tokens`;
  head.append(name, num);
  const track = document.createElement('div');
  track.className = 'unstrata-insp__track';
  const fill = document.createElement('div');
  fill.className = 'unstrata-insp__fill';
  const pct = window > 0 ? Math.max(0, Math.min(100, (count / window) * 100)) : 0;
  fill.style.width = `${Math.round(pct * 10) / 10}%`;
  track.append(fill);
  seg.append(head, track);
  return seg;
}

function renderBreakdown(answer) {
  modalBody.textContent = '';
  const windowTokens = Number(answer.window) || 0;
  for (const segment of SEGMENTS) {
    const count = Number(answer[segment.key]) || 0;
    let extra = '';
    if (segment.key === 'tools') {
      const kept = Number(answer.toolCount) || 0;
      extra = kept ? `tokens, ${kept} schema(s) active` : 'tokens';
    }
    if (segment.key === 'attachments') {
      const held = Number(answer.attachmentCount) || 0;
      extra = held ? `tokens, ${held} pending` : 'tokens';
    }
    modalBody.append(line(segment.label, count, windowTokens, extra));
  }
  const headroom = Number(answer.headroom) || 0;
  const head = line('Remaining context', headroom, windowTokens);
  const fill = head.querySelector('.unstrata-insp__fill');
  if (fill) fill.classList.add('unstrata-insp__fill--free');
  modalBody.append(head);
  const total = document.createElement('div');
  total.className = 'unstrata-insp__total';
  total.dataset.testid = 'context-inspector-total';
  const used = Number(answer.usedPercent) || 0;
  total.textContent = `Total ${answer.total} of ${windowTokens} tokens (${Math.round(used * 10) / 10}% used). `
    + `Auto-compaction fires at ${answer.compactionThresholdPercent}% of the window.`;
  modalBody.append(total);
}

async function openContextInspector() {
  buildModal();
  if (modalIsOpen()) return;
  modalCameFrom = document.activeElement;
  modal.dataset.open = 'true';
  modalStatus.textContent = 'Measuring the open chat...';
  const id = activeChatId();
  if (!id) {
    modalStatus.textContent = 'No open chat to measure. Open a chat and ask again.';
    return;
  }
  try {
    const session = obj(await api.get(`/api/sessions/${encodeURIComponent(id)}`));
    const answer = obj(await api.post('/api/chat/context-inspect', { messages: arr(session.messages) }));
    if (answer.ok === false) {
      modalStatus.textContent = str(answer.error || answer.note) || 'The host refused the measurement.';
      return;
    }
    renderBreakdown(answer);
  } catch {
    modalStatus.textContent = 'The measurement did not arrive; the host may be mid-restart.';
  }
}

registerEscapeOwner('context-inspector', modalIsOpen, closeInspector);

/* ---------- export and import ---------- */

async function exportSessionFile(id, format) {
  const wanted = ['md', 'json', 'html'].includes(format) ? format : 'md';
  try {
    const answer = obj(await api.get(`/api/sessions/${encodeURIComponent(id)}/export?format=${wanted}`));
    if (answer.ok === false || !answer.body) {
      flashComposerNote(str(answer.error || answer.note) || 'The export was refused.');
      return;
    }
    const body = str(answer.body);
    const mime = str(answer.contentType) || 'text/plain;charset=utf-8';
    const name = str(answer.filename) || `chat.${wanted === 'md' ? 'md' : wanted}`;
    const blob = new Blob([body], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = name;
    document.body.append(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    flashComposerNote(`Exported "${name}".`);
  } catch {
    flashComposerNote('The export did not arrive; the host may be mid-restart.');
  }
}

let fileInput = null;
let importDone = null;

async function handlePickedFile() {
  const file = fileInput && fileInput.files && fileInput.files[0];
  if (!file) return;
  if (file.size > 8 * 1024 * 1024) {
    flashComposerNote('The import file is over 8 MB; nothing was read.');
    return;
  }
  try {
    const text = await file.text();
    const parsed = JSON.parse(text);
    const answer = obj(await api.post('/api/sessions/import', parsed));
    if (answer.imported === true) {
      flashComposerNote(`Imported "${str(answer.title)}" as ${str(answer.id)}.`);
      document.dispatchEvent(new CustomEvent('unstrata-sessions-changed'));
      if (typeof importDone === 'function') importDone(str(answer.id));
    } else {
      flashComposerNote(str(answer.error || answer.note) || 'The import was refused.');
    }
  } catch {
    flashComposerNote('The import file is not valid JSON; nothing was written.');
  } finally {
    importDone = null;
  }
}

function importSessionPrompt(onDone) {
  if (!fileInput) {
    fileInput = document.createElement('input');
    fileInput.type = 'file';
    fileInput.accept = '.json,application/json';
    fileInput.className = 'unstrata-import-file';
    fileInput.addEventListener('change', () => { void handlePickedFile(); });
    document.body.append(fileInput);
  }
  importDone = typeof onDone === 'function' ? onDone : null;
  fileInput.value = '';
  fileInput.click();
}

/* ---------- wiring ---------- */

/* The palette announces both doors with events; this module answers them. The export action exports
   the open chat as Markdown, the format a person reaches for first; the other two formats ride the
   chat row menu. */
document.addEventListener('unstrata-open-inspector', () => { void openContextInspector(); });
document.addEventListener('unstrata-export-chat', () => {
  const id = activeChatId();
  if (id) void exportSessionFile(id, 'md');
  else flashComposerNote('No open chat to export.');
});

/* Block 3: the header's "Context" button is gone. It opened the token-breakdown modal, but the
   composer's own sliders open RUN SETTINGS - the run column the context readout belongs beside - and
   a second door to the same breakdown was a duplicate trigger. The modal itself stays: the command
   palette's "Inspect Context" action and the `unstrata-open-inspector` event above still open it, and
   window.unstrataChatTransfer keeps the door for any surface that asks. */

window.unstrataChatTransfer = {
  openContextInspector,
  closeInspector,
  inspectorOpen: modalIsOpen,
  exportSessionFile,
  importSessionPrompt,
  activeChatId,
};

export { closeInspector, exportSessionFile, importSessionPrompt };