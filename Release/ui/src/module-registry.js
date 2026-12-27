import { api } from './api-client.js';
import { openTuningModal } from './modal.js';

/* Stage 3 Part 2: the Settings -> Tools registry surface. This module only reads and writes the
   host's module registry. It never starts a model, a weighted engine, or a runtime during a GET.
   MCP probes are explicit POST actions and use the host's JSON-RPC probe door. */

const ROUTES = {
  list: '/api/modules',
  moduleState: '/api/modules/state',
  runtimeInstall: '/api/modules/runtime/install',
  runtimeVerify: '/api/modules/runtime/verify',
  runtimeRemove: '/api/modules/runtime/remove',
  mcpAdd: '/api/mcp/servers',
  mcpToggle: '/api/mcp/servers/toggle',
  mcpRemove: '/api/mcp/servers/remove',
  mcpProbe: '/api/mcp/servers/probe',
};

const state = {
  modules: [],
  runtimes: [],
  servers: [],
  probes: new Map(),
  busy: false,
  loaded: false,
  notice: '',
  signature: '',
  onChanged: null,
};

let plate = null;
let sharedBusy = false;
let refreshRequest = null;
let refreshGeneration = 0;

function object(value) {
  return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
}

function array(value) {
  return Array.isArray(value) ? value : [];
}

function string(value) {
  return value === null || value === undefined ? '' : String(value);
}

function make(tag, className = '', attrs = {}) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  for (const [name, value] of Object.entries(attrs)) {
    if (value === null || value === undefined) continue;
    if (name === 'text') node.textContent = string(value);
    else if (name === 'hidden') node.hidden = value === true || value === 'true';
    else if (name === 'value') node.value = string(value);
    else node.setAttribute(name, string(value));
  }
  return node;
}

function setText(node, value) {
  if (!node) return;
  const next = string(value);
  if (node.textContent !== next) node.textContent = next;
}

function errorMessage(answer, fallback) {
  const value = object(answer);
  if (typeof value.error === 'string' && value.error.trim()) return value.error.trim();
  if (value.error && typeof value.error.message === 'string' && value.error.message.trim()) return value.error.message.trim();
  if (typeof value.reason === 'string' && value.reason.trim()) return value.reason.trim();
  if (typeof value.note === 'string' && value.note.trim()) return value.note.trim();
  return fallback;
}

function stateLabel(value) {
  const name = string(value) || 'available';
  return name[0].toUpperCase() + name.slice(1);
}

function badge(label, tone = '') {
  return make('span', `modular-tool__badge module-registry__badge${tone ? ` is-${tone}` : ''}`, { text: label });
}

function actionButton(label, action, id, kind, name, extra = {}) {
  const node = make('button', `st-btn module-registry__action${extra.className ? ` ${extra.className}` : ''}`, {
    type: 'button',
    text: label,
    'aria-label': `${label} ${name || id}`,
    'data-action': action,
    'data-id': id,
    'data-kind': kind,
  });
  return node;
}

function mcpKey(row) {
  const id = string(object(row).id);
  return id.startsWith('mcp.') ? id.slice(4) : id;
}

function rowName(row, fallback) {
  return string(object(row).name) || string(object(row).id) || fallback;
}

function moduleRow(row) {
  const record = object(row);
  const id = string(record.id);
  const name = rowName(record, id);
  const stateName = string(record.state) || 'available';
  const item = make('div', 'module-registry__row', {
    role: 'listitem',
    'data-id': id,
    'data-kind': string(record.kind) || 'builtin',
  });
  const head = make('div', 'module-registry__row-head');
  const identity = make('div', 'module-registry__identity');
  identity.append(
    make('span', 'module-registry__name', { text: name }),
    make('span', 'module-registry__id mono xs', { text: id }),
  );
  head.append(identity, badge(stateLabel(stateName), stateName));
  const actions = make('div', 'module-registry__actions', { role: 'group', 'aria-label': `Actions for ${name}` });
  if (stateName === 'removed') {
    actions.append(actionButton('Restore', 'restore', id, 'module', name));
  } else {
    if (stateName === 'disabled') actions.append(actionButton('Enable', 'enable', id, 'module', name));
    else actions.append(actionButton('Disable', 'disable', id, 'module', name));
    actions.append(actionButton('Remove', 'remove', id, 'module', name, { className: 'is-danger' }));
  }
  head.append(actions);
  item.append(head);
  const details = [];
  if (string(record.version)) details.push(`version ${string(record.version)}`);
  if (record.reason) details.push(string(record.reason));
  if (details.length) item.append(make('div', 'module-registry__meta xs muted', { text: details.join(' | ') }));
  return item;
}

function runtimeRow(row) {
  const record = object(row);
  const runtime = object(record.runtime);
  const provenance = object(record.provenance);
  const id = string(runtime.id) || string(record.id);
  const name = rowName(record, id === 'optional.ffmpeg' ? 'FFmpeg' : 'uv-python');
  const version = string(runtime.version) || string(record.version);
  const verified = runtime.verified === true;
  const installed = record.state === 'installed';
  const removed = record.state === 'removed';
  const status = installed ? 'Installed' : removed ? 'Not installed (removed)' : record.state === 'disabled' ? 'Disabled' : 'Not installed';
  const item = make('div', 'module-registry__row module-registry__runtime-row', {
    role: 'listitem',
    'data-id': id,
    'data-kind': 'runtime',
  });
  const head = make('div', 'module-registry__row-head');
  const identity = make('div', 'module-registry__identity');
  identity.append(
    make('span', 'module-registry__name', { text: name }),
    make('span', 'module-registry__id mono xs', { text: id }),
  );
  head.append(identity, badge(status, installed ? 'installed' : removed ? 'removed' : 'available'));
  const hash = string(provenance.binary_sha256);
  if (verified && hash) {
    const proven = badge(`Verified SHA-256 ${hash.slice(0, 12)}${hash.length > 12 ? '...' : ''}`, 'verified');
    proven.title = `Binary SHA-256: ${hash}`;
    head.append(proven);
  } else if (installed) {
    head.append(badge('Verification failed', 'warn'));
  }
  const actions = make('div', 'module-registry__actions', { role: 'group', 'aria-label': `Actions for ${name}` });
  if (!installed || !version) actions.append(actionButton('Install', 'runtime-install', id, 'runtime', name));
  if (version && !removed) actions.append(actionButton('Verify', 'runtime-verify', id, 'runtime', name));
  if (version && !removed) actions.append(actionButton('Remove', 'runtime-remove', id, 'runtime', name, { className: 'is-danger' }));
  head.append(actions);
  item.append(head);
  const details = [];
  if (version) details.push(`version ${version}`);
  if (string(runtime.binary)) details.push(`binary ${string(runtime.binary)}`);
  if (!verified) details.push('No verified managed binary');
  if (details.length) item.append(make('div', 'module-registry__meta xs muted', { text: details.join(' | ') }));
  return item;
}

function probeText(id) {
  const result = state.probes.get(id);
  if (!result) return '';
  if (result.pending) return 'Probe running...';
  const answer = object(result.answer);
  if (answer.ok === true) {
    const transport = string(answer.transport) || 'unknown';
    const http = answer.http_status !== undefined ? `, HTTP ${string(answer.http_status)}` : '';
    return `JSON-RPC probe ok (${transport}${http})`;
  }
  return `Probe failed: ${errorMessage(answer, 'the host refused the probe')}`;
}

function serverRow(row) {
  const record = object(row);
  const id = string(record.id);
  const name = rowName(record, mcpKey(record));
  const stateName = string(record.state) || 'installed';
  const transport = string(record.transport) || 'unknown';
  const item = make('div', 'module-registry__row module-registry__server-row', {
    role: 'listitem',
    'data-id': id,
    'data-kind': 'mcp',
  });
  const head = make('div', 'module-registry__row-head');
  const identity = make('div', 'module-registry__identity');
  identity.append(
    make('span', 'module-registry__name', { text: name }),
    make('span', 'module-registry__id mono xs', { text: id }),
  );
  head.append(identity, badge(stateLabel(stateName), stateName));
  const actions = make('div', 'module-registry__actions', { role: 'group', 'aria-label': `Actions for ${name}` });
  if (stateName === 'removed') {
    actions.append(actionButton('Restore', 'mcp-restore', id, 'mcp', name));
  } else {
    actions.append(actionButton(stateName === 'disabled' ? 'Enable' : 'Disable', stateName === 'disabled' ? 'mcp-enable' : 'mcp-disable', id, 'mcp', name));
    if (stateName !== 'disabled') actions.append(actionButton('Test / Probe', 'mcp-probe', id, 'mcp', name));
    actions.append(actionButton('Remove', 'mcp-remove', id, 'mcp', name, { className: 'is-danger' }));
  }
  head.append(actions);
  item.append(head);
  const target = transport === 'http' ? string(record.url) : string(record.command);
  const details = [`transport ${transport}`];
  if (target) details.push(target);
  const envKeys = array(record.envKeys).map(string).filter(Boolean);
  if (envKeys.length) details.push(`env key names: ${envKeys.join(', ')}`);
  item.append(make('div', 'module-registry__meta xs muted', { text: details.join(' | ') }));
  const probe = make('div', 'module-registry__probe xs', { role: 'status', text: probeText(id) });
  probe.hidden = !state.probes.has(id);
  item.append(probe);
  return item;
}

function emptyRow(message) {
  return make('div', 'module-registry__empty xs muted', { role: 'listitem', text: message });
}

function paintFfmpegNote() {
  const note = document.querySelector('.readers-ffmpeg-note');
  if (!note) return;
  const ffmpeg = state.runtimes.find((row) => string(object(row).id) === 'optional.ffmpeg' || string(object(row).runtime && object(row).runtime.id) === 'optional.ffmpeg');
  let message = 'FFmpeg capability is not read yet; media extraction does not assume a verified runtime.';
  if (state.loaded) {
    const verified = ffmpeg && object(ffmpeg).state === 'installed' && object(object(ffmpeg).runtime).verified === true;
    message = verified
      ? 'FFmpeg: verified managed runtime; media extraction can use the managed binary.'
      : 'FFmpeg: no verified managed runtime. Media extraction can answer capability_missing when no usable FFmpeg is available.';
  }
  setText(note, message);
}

function paint() {
  if (!plate) return;
  const signature = JSON.stringify({
    modules: state.modules,
    runtimes: state.runtimes,
    servers: state.servers,
    probes: [...state.probes.entries()],
    busy: state.busy,
    loaded: state.loaded,
    notice: state.notice,
  });
  if (signature === state.signature) {
    paintFfmpegNote();
    return;
  }
  state.signature = signature;
  const modules = plate.querySelector('.module-registry__modules');
  const runtimes = plate.querySelector('.module-registry__runtimes');
  const servers = plate.querySelector('.module-registry__servers');
  if (modules) modules.replaceChildren(...(state.modules.length ? state.modules.map(moduleRow) : [emptyRow('No built-in modules reported.')]));
  if (runtimes) runtimes.replaceChildren(...(state.runtimes.length ? state.runtimes.map(runtimeRow) : [emptyRow('No managed runtimes reported.')]));
  if (servers) servers.replaceChildren(...(state.servers.length ? state.servers.map(serverRow) : [emptyRow('No outgoing MCP servers configured.')]));
  setText(plate.querySelector('.module-registry__notice'), state.notice);
  for (const control of plate.querySelectorAll('button[data-action]')) {
    const disabled = state.busy;
    if (control.disabled !== disabled) control.disabled = disabled;
  }
  paintFfmpegNote();
}

function publishBusy(value) {
  sharedBusy = value;
  state.busy = value;
  state.signature = '';
  paint();
}

export function isModuleRegistryBusy() {
  return sharedBusy;
}

/* The legacy modular-tool switches use this same door. A second mutation is refused rather than
   queued behind an install, probe, removal, or restore that is already in flight. */
export async function withModuleRegistryBusy(action) {
  if (sharedBusy) return { ok: false, error: 'Another module registry mutation is already running.' };
  publishBusy(true);
  try {
    return await action();
  } catch (error) {
    return { ok: false, error: string(error && error.message ? error.message : error) || 'The host did not answer.' };
  } finally {
    publishBusy(false);
  }
}

function changed() {
  if (typeof state.onChanged !== 'function') return;
  try { state.onChanged(); } catch { /* a view refresh must not block the registry write */ }
}

async function refreshModuleRegistry(force = false) {
  if (!plate) return null;
  if (refreshRequest) {
    if (!force) return refreshRequest;
    try { await refreshRequest; } catch { /* the next read still gets a fresh generation */ }
  }
  const generation = ++refreshGeneration;
  const request = (async () => {
    const answer = object(await api.get(ROUTES.list));
    if (generation !== refreshGeneration || !plate) return answer;
    if (answer.ok === false) {
      state.notice = errorMessage(answer, 'The host refused the module registry read.');
    } else {
      state.modules = array(answer.modules).filter((row) => string(object(row).kind) === 'builtin');
      state.runtimes = array(answer.runtimes);
      state.servers = array(answer.mcp_servers);
      state.loaded = true;
    }
    state.signature = '';
    paint();
    return answer;
  })();
  refreshRequest = request;
  try {
    return await request;
  } finally {
    if (refreshRequest === request) refreshRequest = null;
  }
}

export { refreshModuleRegistry };

async function mutate(path, body, successMessage) {
  state.probes.clear();
  const answer = await withModuleRegistryBusy(() => api.post(path, body));
  if (answer.ok === false) state.notice = errorMessage(answer, 'The host refused the registry change.');
  else state.notice = successMessage || 'The host accepted the registry change.';
  await refreshModuleRegistry(true);
  state.signature = '';
  paint();
  if (answer.ok !== false) changed();
  return answer;
}

function confirmAction(title, message, confirmLabel, onConfirm) {
  openTuningModal({
    id: 'module-registry-confirmation',
    title,
    subtitle: 'This action changes the persistent module registry.',
    sections: [make('p', 'settings-note xs muted', { text: message })],
    primaryLabel: confirmLabel,
    secondaryLabel: 'Cancel',
    onPrimary: (shell) => {
      shell.close('confirmed');
      void onConfirm();
    },
  });
}

function inputField(label, value = '', placeholder = '', type = 'text') {
  return make('input', 'st-prim-text', {
    type,
    value,
    placeholder,
    'aria-label': label,
    autocomplete: 'off',
    spellcheck: 'false',
  });
}

function selectField(label, choices, selected) {
  const node = make('select', 'st-prim-select', { 'aria-label': label });
  for (const [value, text] of choices) {
    const option = make('option', '', { value, text });
    if (value === selected) option.selected = true;
    node.append(option);
  }
  node.value = selected;
  return node;
}

function showForm({ title, subtitle, rows, primaryLabel, validate, submit }) {
  const controller = new AbortController();
  const note = make('p', 'settings-note xs muted module-registry__form-note', { role: 'status' });
  const rowNodes = rows.map((row) => {
    const wrapper = make('div', 'st-prim-field module-registry__form-row');
    wrapper.append(make('span', 'st-prim-field__label', { text: row.label }), row.control);
    return wrapper;
  });
  const shell = openTuningModal({
    id: 'module-registry-form',
    title,
    subtitle,
    sections: [...rowNodes, note],
    primaryLabel,
    secondaryLabel: 'Cancel',
    onPrimary: (current) => {
      const problem = validate();
      if (problem) {
        setText(note, problem);
        return;
      }
      current.close('submitted');
      void submit();
    },
    onClose: () => controller.abort(),
  });
  for (const row of rows) {
    const eventName = row.control.tagName === 'SELECT' ? 'change' : 'input';
    row.control.addEventListener(eventName, () => setText(note, ''), { signal: controller.signal });
  }
  return { shell, note, rows: rowNodes, signal: controller.signal };
}

function validHttpUrl(value) {
  try {
    const parsed = new URL(value);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return 'Use an http or https URL.';
    if (parsed.username || parsed.password) return 'URL credentials are not allowed.';
    return '';
  } catch {
    return 'Enter a valid absolute http or https URL.';
  }
}

function validStdioCommand(value) {
  if (!value) return 'Enter a direct executable path or name.';
  if (value.length > 1024 || /[|&;<>$`]/.test(value)) return 'Use a direct executable path, never a shell command.';
  if (value.split(/[\\/]/).includes('..')) return 'The executable path must not contain a .. segment.';
  if (/[\\/:]/.test(value) && !/^(?:[A-Za-z]:[\\/]|\/|\\\\)/.test(value)) return 'A path containing a separator must be absolute.';
  if (!/[\\/:]/.test(value) && !/^[A-Za-z0-9_.-]+$/.test(value)) return 'Use a bare executable name with only letters, digits, dot, underscore, or dash.';
  return '';
}

function parseStringArray(value, label) {
  if (!value.trim()) return { value: [], error: '' };
  try {
    const parsed = JSON.parse(value);
    if (!Array.isArray(parsed) || parsed.some((item) => typeof item !== 'string')) return { value: [], error: `${label} must be a JSON array of strings.` };
    return { value: parsed, error: '' };
  } catch (error) {
    return { value: [], error: `${label} is not valid JSON: ${string(error && error.message ? error.message : error)}` };
  }
}

function parseEnvKeys(value) {
  const keys = value.split(/[\s,]+/).map((key) => key.trim()).filter(Boolean);
  if (keys.length > 64) return { value: [], error: 'Enter at most 64 environment variable names.' };
  for (const key of keys) {
    if (key.length > 128 || !/^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) return { value: [], error: `Environment key ${key} is not a plain variable name.` };
  }
  return { value: keys, error: '' };
}

function openMcpAdd() {
  const id = inputField('MCP server id', '', 'demo');
  const name = inputField('MCP server name', '', 'Demo server');
  const transport = selectField('MCP transport', [['stdio', 'stdio'], ['http', 'http']], 'http');
  const command = inputField('Stdio executable path or name', '', 'C:\\tools\\mcp-server.exe');
  const args = inputField('Stdio arguments (JSON array)', '[]', '["--flag"]');
  const url = inputField('HTTP MCP URL', '', 'https://example.com/mcp');
  const envKeys = inputField('Environment variable names only', '', 'API_TOKEN, OTHER_NAME');
  const rows = [
    { label: 'Server id (lowercase, no mcp. prefix)', control: id },
    { label: 'Display name', control: name },
    { label: 'Transport', control: transport },
    { label: 'Stdio executable (direct path, never a shell command)', control: command },
    { label: 'Stdio arguments (JSON array; do not put secrets here)', control: args },
    { label: 'HTTP URL (no credentials)', control: url },
    { label: 'Environment key names only; never values', control: envKeys },
  ];
  const form = showForm({
    title: 'Add outgoing MCP server',
    subtitle: 'The host validates and stores the configuration. No probe runs until you press Probe.',
    rows,
    primaryLabel: 'Add Server',
    validate: () => {
      const shortId = id.value.trim();
      if (!/^[a-z0-9_-]{1,64}$/.test(shortId)) return 'Use 1 to 64 lowercase letters, digits, underscores, or dashes for the id.';
      const displayName = name.value.trim();
      if (!displayName || displayName.length > 128 || /[\u0000-\u001f\u007f]/.test(displayName)) return 'Enter a display name of 1 to 128 characters.';
      const env = parseEnvKeys(envKeys.value);
      if (env.error) return env.error;
      if (transport.value === 'http') return validHttpUrl(url.value.trim());
      const commandProblem = validStdioCommand(command.value.trim());
      if (commandProblem) return commandProblem;
      return parseStringArray(args.value, 'Arguments').error;
    },
    submit: () => {
      const env = parseEnvKeys(envKeys.value);
      const payload = {
        id: id.value.trim(),
        name: name.value.trim(),
        transport: transport.value,
        envKeys: env.value,
      };
      if (transport.value === 'http') payload.url = url.value.trim();
      else {
        payload.command = command.value.trim();
        payload.args = parseStringArray(args.value, 'Arguments').value;
      }
      return mutate(ROUTES.mcpAdd, payload, `MCP server ${payload.name} was added.`);
    },
  });
  const syncTransport = () => {
    form.rows[3].hidden = transport.value !== 'stdio';
    form.rows[4].hidden = transport.value !== 'stdio';
    form.rows[5].hidden = transport.value !== 'http';
  };
  transport.addEventListener('change', syncTransport, { signal: form.signal });
  syncTransport();
}

function openRuntimeInstall(id) {
  const record = state.runtimes.find((row) => string(object(row).id) === id || string(object(object(row).runtime).id) === id) || {};
  const runtime = object(record.runtime);
  const name = id === 'optional.ffmpeg' ? 'FFmpeg' : 'uv-python';
  const version = inputField('Runtime version', string(runtime.version) || string(object(record).version) || '1.0.0');
  const url = inputField('Runtime download URL', '', 'https://example.com/runtime.zip');
  const sha256 = inputField('Pinned SHA-256 (64 lowercase hex characters)', '', '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef');
  const size = inputField('Payload size in bytes', '', '12345', 'number');
  const format = selectField('Payload format', [['zip', 'zip'], ['raw', 'raw']], id === 'optional.ffmpeg' ? 'zip' : 'raw');
  showForm({
    title: `Install ${name}`,
    subtitle: 'The host downloads only from the pinned URL, checks size and SHA-256, and verifies the managed binary before promotion.',
    rows: [
      { label: 'Version', control: version },
      { label: 'Download URL (no credentials)', control: url },
      { label: 'Pinned payload SHA-256', control: sha256 },
      { label: 'Payload size in bytes', control: size },
      { label: 'Payload format', control: format },
    ],
    primaryLabel: 'Install Runtime',
    validate: () => {
      const pickedVersion = version.value.trim();
      if (!/^[A-Za-z0-9_.-]+$/.test(pickedVersion) || pickedVersion.length > 128 || pickedVersion.includes('..')) return 'Use a safe version of at most 128 characters.';
      const urlProblem = validHttpUrl(url.value.trim());
      if (urlProblem) return urlProblem;
      if (!/^[0-9a-f]{64}$/.test(sha256.value.trim())) return 'Enter exactly 64 lowercase hexadecimal SHA-256 characters.';
      const bytes = Number(size.value);
      if (!Number.isSafeInteger(bytes) || bytes < 1 || bytes > 512 * 1024 * 1024) return 'Size must be a whole number from 1 to 536870912 bytes.';
      return '';
    },
    submit: () => mutate(ROUTES.runtimeInstall, {
      id,
      version: version.value.trim(),
      url: url.value.trim(),
      sha256: sha256.value.trim(),
      size: Number(size.value),
      format: format.value,
    }, `${name} install was accepted by the host.`),
  });
}

function findModule(id, kind) {
  const rows = kind === 'runtime' ? state.runtimes : kind === 'mcp' ? state.servers : state.modules;
  return object(rows.find((row) => string(object(row).id) === id));
}

async function probeServer(id) {
  const key = mcpKey({ id });
  state.probes.set(id, { pending: true });
  state.notice = `Probing ${id}...`;
  state.signature = '';
  paint();
  const answer = await withModuleRegistryBusy(() => api.post(ROUTES.mcpProbe, { id: key }));
  state.probes.set(id, { pending: false, answer });
  state.notice = answer.ok === true ? `JSON-RPC probe succeeded for ${id}.` : errorMessage(answer, `Probe failed for ${id}.`);
  state.signature = '';
  paint();
  return answer;
}

async function handleAction(control) {
  const action = string(control.dataset.action);
  const id = string(control.dataset.id);
  const kind = string(control.dataset.kind);
  if (action === 'add-mcp') {
    openMcpAdd();
    return;
  }
  if (action === 'runtime-install') {
    openRuntimeInstall(id);
    return;
  }
  if (action === 'runtime-verify') {
    const record = findModule(id, 'runtime');
    const version = string(object(record.runtime).version) || string(record.version);
    await mutate(ROUTES.runtimeVerify, { id, version }, `${id} verification succeeded.`);
    return;
  }
  if (action === 'runtime-remove') {
    const record = findModule(id, 'runtime');
    const version = string(object(record.runtime).version) || string(record.version);
    confirmAction(`Remove ${id}?`, `This writes a removed tombstone and deletes only the registered ${version} runtime folder. The registry entry remains available for an explicit reinstall.`, 'Remove Runtime', () => mutate(ROUTES.runtimeRemove, { id, version }, `${id} was removed.`));
    return;
  }
  if (kind === 'mcp') {
    if (action === 'mcp-probe') {
      await probeServer(id);
      return;
    }
    if (action === 'mcp-remove') {
      const record = findModule(id, 'mcp');
      confirmAction(`Remove ${rowName(record, id)}?`, 'This writes a removed tombstone and retains the server configuration for an explicit restore. No server is probed by this action.', 'Remove Server', () => mutate(ROUTES.mcpRemove, { id: mcpKey({ id }) }, `${id} was removed.`));
      return;
    }
    if (action === 'mcp-restore') {
      await mutate(ROUTES.moduleState, { id, action: 'restore' }, `${id} was restored.`);
      return;
    }
    const enabled = action === 'mcp-enable';
    await mutate(ROUTES.mcpToggle, { id: mcpKey({ id }), enabled }, `${id} was ${enabled ? 'enabled' : 'disabled'}.`);
    return;
  }
  if (action === 'remove') {
    const record = findModule(id, 'module');
    confirmAction(`Remove ${rowName(record, id)}?`, 'The module stays removed across app updates until you explicitly restore it. Its files are not deleted by this registry action.', 'Remove Module', () => mutate(ROUTES.moduleState, { id, action: 'remove' }, `${id} was removed.`));
    return;
  }
  const nextAction = action === 'restore' ? 'restore' : action === 'disable' ? 'disable' : 'enable';
  await mutate(ROUTES.moduleState, { id, action: nextAction }, `${id} was ${nextAction === 'restore' ? 'restored' : nextAction === 'disable' ? 'disabled' : 'enabled'}.`);
}

function handlePlateClick(event) {
  const target = event.target;
  const control = target && target.closest ? target.closest('button[data-action]') : null;
  if (!control || !plate || !plate.contains(control) || state.busy) return;
  void handleAction(control).catch((error) => {
    state.notice = errorMessage(error, 'The registry action failed.');
    state.signature = '';
    paint();
  });
}

export function mountModuleRegistry(section, options = {}) {
  const root = make('div', 'settings-plate module-registry-plate', { 'data-testid': 'module-registry' });
  root.append(
    make('h3', 'settings-plate__title', { text: 'Module registry' }),
    make('p', 'settings-note xs muted module-registry__intro', { text: 'Removed modules stay removed across app updates until explicitly restored. Runtime installs require a pinned SHA-256; MCP probes run only on an explicit Test/Probe action.' }),
    make('div', 'settings-note xs muted module-registry__notice', { role: 'status' }),
  );

  const moduleGroup = make('section', 'module-registry__group', { 'aria-label': 'Built-in modules' });
  moduleGroup.append(make('h4', 'module-registry__group-title', { text: 'Built-in modules' }), make('div', 'module-registry__list module-registry__modules', { role: 'list' }));
  const runtimeGroup = make('section', 'module-registry__group', { 'aria-label': 'Optional managed runtimes' });
  runtimeGroup.append(make('h4', 'module-registry__group-title', { text: 'Optional managed runtimes' }), make('div', 'module-registry__list module-registry__runtimes', { role: 'list' }));
  const serverGroup = make('section', 'module-registry__group', { 'aria-label': 'Outgoing MCP servers' });
  const serverHead = make('div', 'module-registry__group-head');
  serverHead.append(
    make('h4', 'module-registry__group-title', { text: 'Outgoing MCP servers' }),
    actionButton('Add Server', 'add-mcp', '', 'mcp', 'outgoing MCP servers'),
  );
  serverGroup.append(serverHead, make('div', 'module-registry__list module-registry__servers', { role: 'list' }));
  root.append(moduleGroup, runtimeGroup, serverGroup);
  root.addEventListener('click', handlePlateClick);
  refreshGeneration += 1;
  refreshRequest = null;
  plate = root;
  state.onChanged = typeof options.onChanged === 'function' ? options.onChanged : null;
  state.signature = '';
  section.append(root);
  paint();
  void refreshModuleRegistry();
  return root;
}
