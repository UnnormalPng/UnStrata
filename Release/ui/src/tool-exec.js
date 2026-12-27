/* Tool execution - the endpoints this host owns, the loop guards and the dispatcher.
   The imports run one way only: ./api-client.js is the transport and the permission gate,
   ./state.js is the shared state. This module never imports the inspector, the chat renderer
   or the monitor, so the tool loop cannot pull a screen module back into its own graph. */
import { api, toolGateFor, toolPermissionOn } from './api-client.js';
import { obj, str, arr, toolCallsInFlight, setToolCallsInFlight } from './state.js';
import { toolCallStarted, toolCallFinished } from './turn-status.js';

const MAX_AGENT_TURNS = 3;
/* Phase 9, item 5: the inline preview budget. A tool answer that does not fit is cut to head and tail,
   and the host has already spilled the whole stream to a file it named in the same answer - so the cut
   has to leave room for that pointer and for enough of the output to act on. 1500 characters threw away
   both, which is why a model re-ran the command to see the middle. */
const TOOL_RESULT_CAP = 8192;
const TOOL_HEAD = 4096;
const TOOL_TAIL = 4096;
const LOOP_NOTE = 'Repeated command blocked to prevent infinite loop. Provide final answer.';
const toolSig = (name, args) => `${String(name || '')}|${JSON.stringify(args ?? {})}`;
const guardToolResult = (text) => {
  const s = String(text ?? '');
  if (s.length <= TOOL_RESULT_CAP) return s;
  return `${s.slice(0, TOOL_HEAD)}\n...[TRUNCATED]...\n${s.slice(-TOOL_TAIL)}`;
};

const TOOL_ENDPOINTS = {
  desktop_inspect: '/api/desktop/inspect',
  // The same door the settings card reads: the pixel answer now carries the host's own reading of the
  // crop (the Visual X-Ray report and the Windows text reader's words when this machine has it), so a
  // model that asks for visual_inspect gets that one answer rather than a second tool over the same
  // screen. No kind: like the desktop read, it is read-only and never switched off.
  visual_inspect: '/api/vision/inspect',
  desktop_action: '/api/desktop/action',
  execute_command: '/api/tools/execute',
  // These are client aliases for the canonical Rust tools, not separate capabilities.
  run_shell: '/api/tools/execute',
  shell: '/api/tools/execute',
  web_search: '/api/web/search',
  exa_search: '/api/web/search',
  web_read_page: '/api/web/read_page',
  read_slice: '/api/tools/read_slice',
  fast_search: '/api/tools/fast_search',
  read_skill: '/api/tools/read_skill',
  doc_extract: '/api/extract',
  read_document: '/api/extract',
  extract_document: '/api/extract',
  // The names the directive advertises, so a call the model makes by its own name reaches the
  // host instead of answering 'unknown tool' inside the bubble.
  compute_verify: '/api/tools/compute_verify',
  data_probe: '/api/tools/data_probe',
  sys_probe: '/api/tools/sys_probe',
  // The write doors. Without these three names the loop could read a file, run a command and
  // search a tree, but never change one: `finish_task`'s verification gate watched `dirtyFiles`,
  // and on this path nothing could ever fill it. `write_file` creates or replaces a whole file;
  // `edit_file` and `multi_edit` address part of one through the host's span door. Both answers
  // carry `path`, `diff`, `adds` and `dels`, which is what the edit card and the run ledger read.
  write_file: '/api/tools/write_file',
  edit_file: '/api/tools/multi_edit',
  multi_edit: '/api/tools/multi_edit',
  // Package 2: undo_edit puts the previous prompt's writes back from the host's copy-on-write buffer;
  // static_check runs the layered gates (BOM, CJK, delimiters, !important, JSON/HTML, node --check or
  // the pure-Rust JS fallback) over one file and a pass clears it from the finish gate.
  undo_edit: '/api/tools/undo_edit',
  static_check: '/api/tools/static_check',
};

const TOOL_KINDS = {
  execute_command: 'shell', run_shell: 'shell', shell: 'shell', desktop_action: 'shell',
  web_search: 'web', exa_search: 'web', web_read_page: 'web',
  read_document: 'docs', doc_extract: 'docs', extract_document: 'docs',
  read_slice: 'docs', fast_search: 'docs', read_skill: 'docs',
  // The write doors belong to the same family as the file reader (see ./api-client.js): one switch
  // covers "this loop may touch my files", read and write together.
  write_file: 'docs', edit_file: 'docs', multi_edit: 'docs',
  // Package 2: undo_edit writes bytes back, so it shares the file-family switch; static_check only
  // reads a file and runs the gates, so like the verification trio it is never switched off.
  undo_edit: 'docs', static_check: 'verify',
  // 'verify' has no localStorage key on purpose: a read-only tool is never switched off, so a
  // card for it never answers with a refusal.
  compute_verify: 'verify', data_probe: 'verify', sys_probe: 'verify',
};

const toolKindOf = (name) => TOOL_KINDS[String(name || '').toLowerCase()] || null;
const toolRefusal = (name) => ({ error: `Tool execution rejected: ${String(name || 'tool')} is disabled in Settings -> Tools.` });
const toolAllowed = (name) => {
  const kind = toolKindOf(name);
  return !kind || toolPermissionOn(kind);
};

/* ---------- the modular tools (Stage 3) ----------
   `Release\tools\<tool_id>\tool.json` is the whole installation, so this layer cannot know these names at
   build time: it asks the host. The listing is read once and re-read when it is older than
   MODULAR_TTL_MS or after a Reload, because a folder dropped in after boot is a tool frame 0 already told
   the model about and the loop must be able to reach. Nothing is added to the answer:
   `POST /api/tools/modular/run` carries the tool's own stdin, stdout, exit code and duration, and the
   host is what enforces the manifest's timeout_ms and its approval door. A call the person never granted
   comes back `status: "approval_required"` with nothing started, and that is what the model reads - this
   layer does not hand out an approval it was never given. */
const MODULAR_RUN = '/api/tools/modular/run';
const MODULAR_LIST = '/api/tools/modular';
const MODULAR_TTL_MS = 5000;
let modularTools = null;
let modularReadAt = 0;

async function modularToolMap(force) {
  const now = Date.now();
  if (!force && modularTools && now - modularReadAt < MODULAR_TTL_MS) return modularTools;
  let answer = null;
  try {
    answer = obj(await api.get(MODULAR_LIST));
  } catch {
    // A host that is not answering leaves the built-in loop exactly as it was: a name this window cannot
    // see is not a call, and the built-in tools never depended on this read.
    return modularTools || {};
  }
  const map = {};
  for (const tool of arr(obj(answer).tools)) {
    const record = obj(tool);
    const id = str(record.id);
    if (id) map[id] = record;
  }
  modularTools = map;
  modularReadAt = now;
  return map;
}

/* Drop the cache so the next question re-reads the folder. The Tools plate presses this after Reload, and
   a tool folder that appeared in between is in the loop on the very next call. */
function forgetModularTools() {
  modularTools = null;
  modularReadAt = 0;
}

async function runModularTool(id, args) {
  const tools = await modularToolMap(false);
  const record = obj(tools[id]);
  const body = { id, args: obj(args) };
  // The Allow in chat switch on the tool's row is the only gesture in this window that carries an
  // approval, and it is the host's answer about itself - not a local guess about what was clicked.
  if (record.approval_required === true && record.chat_granted === true) body.approval = true;
  return toolRequest(MODULAR_RUN, body);
}

/* No switch observer lives here. The native Permissions plate (./src/native.js) writes the choice
   through ./src/prefs.js to the host, and ./src/api-client.js gates on the answer it was handed -
   matching words in a dialog's labels was the abandoned frame's trick, and the native plate has no
   checkboxes to match. */

async function toolRequest(path, body) {
  // One gate for every caller: the same permission check the fetch wrapper applies on the wire,
  // answered here before the request leaves this machine.
  const gated = toolGateFor(path, { method: 'POST', body: JSON.stringify(body || {}) });
  if (gated) return toolRefusal(gated);
  const answer = obj(await api.post(path, body));
  if (answer && answer.error) return answer;
  return answer;
}

/* Wave 4: the Plan mode courtesy gate. The host refuses the write and exec doors at its own
   chokepoint while the run store holds Plan mode; this check saves the round-trip and hands the
   model the same sentence the window shows. Cached for five seconds so a burst of calls costs
   one read of the run store. */
const PLAN_BANNED_CLIENT = new Set(['execute_command', 'desktop_action', 'write_file', 'edit_file', 'multi_edit', 'undo_edit']);
let planModeCache = false;
let planModeAt = 0;
async function planModeActive() {
  const now = Date.now();
  if (now - planModeAt < 5000) return planModeCache;
  try {
    const answer = obj(await api.get('/api/run/settings'));
    planModeCache = String(obj(answer).mode || '') === 'plan';
  } catch {
    planModeCache = false;
  }
  planModeAt = now;
  return planModeCache;
}

async function dispatchToolCall(name, args) {
  // a tool the person turned off is answered here, before any request leaves this machine.
  if (!toolAllowed(name)) return toolRefusal(name);
  /* Wave 4: Plan mode is read-only at this door too - the same sentence the host's chokepoint
     answers, so the model reads one refusal shape from either side. */
  if (PLAN_BANNED_CLIENT.has(String(name)) && await planModeActive()) {
    return { error: `the run is in Plan mode, which is read-only: ${String(name)} changes something on this machine and the host refuses it. Switch the run to Build mode to run it.` };
  }
  const startedAt = Date.now();
  toolCallStarted(name, args);
  setToolCallsInFlight(toolCallsInFlight + 1);
  try {
    const result = await runToolCall(name, args);
    const ok = !(result && typeof result === 'object' && (result.error || result.ok === false));
    toolCallFinished(name, args, result, ok, Date.now() - startedAt);
    return result;
  } catch (error) {
    toolCallFinished(name, args, null, false, Date.now() - startedAt);
    throw error;
  } finally {
    setToolCallsInFlight(Math.max(0, toolCallsInFlight - 1));
  }
}

async function runToolCall(name, args) {
  const tool = String(name || '');
  const payload = obj(args);
  if (tool === 'web_read_page') {
    const url = str(payload.url) || str(payload.uri);
    if (!url) return { error: 'web_read_page needs a url' };
    // The reader is native: this host fetches the page itself, http or https only, and answers
    // with clean text. No interpreter, no script file, no shell.
    return toolRequest('/api/web/read_page', { url });
  }
  if (tool === 'file_search') {
    const pattern = str(payload.pattern) || str(payload.q) || str(payload.query) || str(payload.regex);
    if (!pattern) return { error: 'file_search needs a pattern' };
    // The seeker is served by this host itself, so the pattern travels as a JSON body on POST
    // rather than as a query string: the GET form was a stub that answered an empty match list.
    return toolRequest('/api/search', { q: pattern, scope: str(payload.scope) || 'workspace' });
  }
  // The write doors get one named shape each before they leave this machine, so a model that spells
  // the body a little differently still reaches the disk through the host's own rules rather than
  // getting 'unknown tool'. The host refuses anything it cannot apply, and says why.
  if (tool === 'write_file') {
    const path = str(payload.path) || str(payload.file_path) || str(payload.file);
    const content = payload.content !== undefined ? payload.content : (payload.text !== undefined ? payload.text : payload.contents);
    if (!path) return { error: 'write_file needs a path' };
    if (typeof content !== 'string') return { error: 'write_file needs content as a string; to change part of a file use edit_file' };
    return toolRequest('/api/tools/write_file', { path, content });
  }
  if (tool === 'edit_file' || tool === 'multi_edit') {
    const body = { ...payload };
    if (!body.path) return { error: `${tool} needs a path` };
    return toolRequest('/api/tools/multi_edit', body);
  }
  // Package 2: undo_edit takes no arguments - it restores exactly what the previous prompt wrote.
  if (tool === 'undo_edit') {
    return toolRequest('/api/tools/undo_edit', {});
  }
  // Package 2: static_check names one file; the host runs its gates over the bytes on disk.
  if (tool === 'static_check') {
    const path = str(payload.path) || str(payload.file_path) || str(payload.file);
    if (!path) return { error: 'static_check needs a path' };
    return toolRequest('/api/tools/static_check', { path });
  }
  const endpoint = TOOL_ENDPOINTS[tool];
  if (endpoint) return toolRequest(endpoint, payload);
  /* A name this layer does not own may still be a tool the person installed. The host is asked, once,
     and answers with the tool's own stdout; a name that is not a folder either answers `unknown tool`
     from here with the folder it looked in beside the host's reason. */
  const tools = await modularToolMap(false);
  if (tools[tool]) return runModularTool(tool, payload);
  return {
    error: `unknown tool: ${tool} is neither a tool of this host nor a folder in Release\\tools. `
      + `App settings -> Tools lists what the folder holds (${Object.keys(tools).length || 'no'} modular tool${Object.keys(tools).length === 1 ? '' : 's'} read).`,
  };
}

/* Whether a name is a tool this host actually offers: a built-in endpoint (or one of the
   named aliases), a hand-shaped ask the runner answers itself (file_search), or a folder
   the host listed under Release\tools. The self-healing rescue in ./native-chat.js asks
   this before it picks a prose JSON object up, so an illustrative snippet in ordinary
   prose - a name no catalog holds - is never mistaken for a call. The modular listing is
   the cached one (a five-second TTL), so the check costs no request in the common case. */
async function isKnownToolName(name) {
  const tool = String(name || '');
  if (!tool) return false;
  if (TOOL_ENDPOINTS[tool] || TOOL_KINDS[tool]) return true;
  if (tool === 'file_search') return true;
  const tools = await modularToolMap(false);
  return Boolean(tools[tool]);
}

export { MAX_AGENT_TURNS, TOOL_RESULT_CAP, LOOP_NOTE, toolSig, guardToolResult, dispatchToolCall, runToolCall, toolRefusal, forgetModularTools, isKnownToolName, toolAllowed };

