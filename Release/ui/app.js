import { UnStrataApi, setAuthToken, clearAuthToken } from './api.js';
import { MockApi } from './mock.js';

const CONTEXT_LADDER = [8192, 32768, 65536, 131072, 204800, 262144, 393216, 524288, 1048576];
const $ = (selector) => document.querySelector(selector);
const mockMode = new URLSearchParams(window.location.search).get('mock') === '1';
const api = mockMode
  ? new MockApi()
  : new UnStrataApi({ apiBase: window.__UNSTRATA_API_BASE__ || '' });
let katex = null;

async function loadKatex() {
  try { katex = (await import('./assets/katex-Dl3zUnAN.js')).default; }
  catch { katex = null; }
}

const state = {
  engine: null, models: null, monitor: null, config: null, run: null, ui: null,
  profile: null, packs: null, sessions: [], activeId: null, messages: [],
  selectedPath: '', loadedModelId: '', phase: 'Stopped', loadingSince: 0,
  generating: false, controller: null, stopRequested: false,
  pollTimer: null, pollSeq: 0, pollStopped: false, refreshSeq: 0,
  settingsTab: 'essentials', diagnosticsLoaded: false, diagnosticsBusy: false,
  customRows: [], customDirty: false, advancedRendered: false,
  attachments: [], sidebarOpen: true, theme: 'dark', busy: false,
  saveChain: Promise.resolve(), noticeTimer: null,
};

function isSafeUrl(raw) {
  const v = String(raw ?? '').trim();
  if (!v || /^(#|\/|\.\/|\.\.\/|\?)/.test(v)) return true;
  const s = v.replace(/[\u0000-\u0020]+/g, '');
  const m = /^([a-zA-Z][a-zA-Z0-9+.-]*):/.exec(s);
  if (!m) return true;
  const p = m[1].toLowerCase();
  if (p === 'http' || p === 'https' || p === 'mailto' || p === 'blob') return true;
  return p === 'data' && /^data:image\/(png|jpe?g|gif|webp|avif|bmp);/i.test(s);
}
function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === undefined || value === null || value === false) continue;
    const lk = key.toLowerCase();
    if (lk.startsWith('on') || lk === 'srcdoc') continue;
    if (/^(href|src|action|formaction)$/.test(lk) && !isSafeUrl(value)) continue;
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else if (key === 'hidden') node.hidden = Boolean(value);
    else if (key === 'dataset') Object.assign(node.dataset, value);
    else node.setAttribute(key, value === true ? '' : String(value));
  }
  const append = (items) => {
    for (const item of items.flat(Infinity)) {
      if (item === undefined || item === null || item === false) continue;
      node.append(item instanceof Node ? item : document.createTextNode(String(item)));
    }
  };
  append(children);
  return node;
}

function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
function setText(selector, value) { const node = $(selector); if (node) node.textContent = value ?? ''; }
function setValue(selector, value) {
  const node = $(selector);
  if (node && document.activeElement !== node) node.value = value ?? '';
}
function setChecked(selector, value) {
  const node = $(selector);
  if (node && document.activeElement !== node) node.checked = Boolean(value);
}
function icon(name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS(ns, 'use');
  use.setAttribute('href', `#i-${name}`);
  svg.append(use);
  return svg;
}
function nodeOf(target) { return typeof target === 'string' ? $(target) : target; }
function segmentValue(target) {
  const node = nodeOf(target);
  if (!node) return '';
  if (node.dataset.value !== undefined) return node.dataset.value;
  const active = node.querySelector?.('button[aria-pressed="true"][data-value]');
  return active?.dataset.value || node.value || '';
}
function setSegmentValue(target, value) {
  const node = nodeOf(target);
  if (!node) return;
  const text = String(value ?? '');
  if (node.matches('select, input, textarea')) { node.value = text; return; }
  node.dataset.value = text;
  node.querySelectorAll('button[data-value]').forEach((button) => {
    button.setAttribute('aria-pressed', String(button.dataset.value === text));
  });
}
function bindSegmented(selector, handler) {
  const node = nodeOf(selector);
  node?.addEventListener('click', (event) => {
    const button = event.target.closest('button[data-value]');
    if (!button || !node.contains(button)) return;
    setSegmentValue(node, button.dataset.value);
    handler(button.dataset.value);
  });
}
function updateRangeFill(input) {
  if (!input) return;
  const min = Number(input.min || 0);
  const max = Number(input.max || 100);
  const value = Number(input.value || 0);
  const percent = max === min ? 0 : Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100));
  input.style.setProperty('--range-progress', `${percent}%`);
}
function finite(value) { return typeof value === 'number' && Number.isFinite(value); }
function number(value, fallback = null) {
  if (value === null || value === undefined || value === '') return fallback;
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}
function formatTokens(value) {
  const n = number(value);
  if (n === null) return '\u2014';
  if (n >= 1048576) return `${(n / 1048576).toFixed(n % 1048576 ? 1 : 0)}M`;
  if (n >= 1024) return `${(n / 1024).toFixed(n % 1024 ? 1 : 0)}k`;
  return String(n);
}
function formatDate(value) {
  if (!value) return '';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}
function fileName(path) { return String(path || '').split(/[\\/]/).pop() || path || ''; }
function newId() {
  return globalThis.crypto?.randomUUID?.() || `chat-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}
function isResident(context) {
  const resident = number(context?.residentTokens);
  const max = number(context?.maxTokens);
  return resident !== null && max !== null && resident > 0 && resident < max;
}
function nextRung() {
  const context = state.monitor?.context || {};
  const max = number(context.maxTokens) || 32768;
  const hard = number(state.engine?.autoLadder?.maxContextCeiling)
    || number(state.config?.maxContextCeiling) || number(context.contextCeilingTokens) || 1048576;
  const tr = number(context.trainedContextTokens);
  const ceiling = tr && tr > 0 ? Math.min(tr, hard) : hard;
  return CONTEXT_LADDER.find((rung) => rung > max && rung <= ceiling) || null;
}
function activeSession() { return state.sessions.find((row) => row.id === state.activeId) || null; }

function openTokenDialog() {
  const dialog = $('#token-dialog');
  if (!dialog) return;
  try {
    if (!dialog.open && typeof dialog.showModal === 'function') dialog.showModal();
    else if (!dialog.open) dialog.setAttribute('open', '');
  } catch {
    // A non-native open attribute is a reliable fallback for embedded WebViews.
    dialog.setAttribute('open', '');
  }
  dialog.classList.add('token-dialog-open');
  setTimeout(() => $('#token-input')?.focus(), 0);
}

function closeTokenDialog() {
  const dialog = $('#token-dialog');
  if (!dialog) return;
  if (dialog.open && typeof dialog.close === 'function') dialog.close();
  else dialog.removeAttribute('open');
  dialog.classList.remove('token-dialog-open');
}

function showNotice(message, kind = '', raw = '', showToken = false) {
  const node = $('#notice');
  if (!node) return;
  clearTimeout(state.noticeTimer);
  clear(node);
  const row = h('div', { class: 'notice-row' }, h('span', { class: 'notice-message', text: String(message || '') }));
  if (showToken) {
    const action = h('button', { class: 'button notice-action', type: 'button', text: 'Set token' });
    action.addEventListener('click', openTokenDialog);
    row.append(action);
  }
  node.append(row);
  if (raw) {
    const details = h('details', { class: 'notice-details' });
    details.append(h('summary', { text: 'Details' }), h('pre', { text: String(raw).slice(0, 12000) }));
    node.append(details);
  }
  node.className = `notice ${kind}`.trim();
  node.hidden = !message;
  if (kind === 'success') state.noticeTimer = setTimeout(() => { node.hidden = true; }, 5000);
}
function showTokenError(message) {
  const node = $('#token-error');
  if (!node) return;
  node.textContent = message || '';
  node.hidden = !message;
}
function showError(error, { auth = false } = {}) {
  const status = error?.status || 0;
  const path = String(error?.path || '');
  const isV1 = path.startsWith('/v1/');
  if (isV1 && status === 401) {
    state.pollStopped = true;
    clearTimeout(state.pollTimer);
    showNotice('V1 API key may be required (UNSTRATA_V2_V1_API_KEY / Authorization: Bearer).', 'error', error?.raw ? String(error.raw) : '', false);
    return;
  }
  const isAuth = auth || ((status === 401 || status === 403) && (!isV1 || status === 403));
  if (isAuth) {
    state.pollStopped = true;
    clearTimeout(state.pollTimer);
    openTokenDialog();
  }
  const message = isAuth
    ? `Authentication required: ${path || 'request'}`
    : error?.message || error || 'Unknown error';
  showNotice(message, 'error', error?.raw ? String(error.raw) : '', isAuth);
}
function showToast(message) {
  const node = $('#toast');
  node.textContent = message;
  node.hidden = false;
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => { node.hidden = true; }, 3500);
}

function confirmAction({ title, body, actions }) {
  return new Promise((resolve) => {
    const dialog = $('#confirm-dialog');
    if (typeof dialog.showModal !== 'function') {
      const ok = window.confirm(`${title}\n\n${body}`);
      resolve(ok ? actions.find((action) => action.kind === 'primary')?.value ?? true : null);
      return;
    }
    setText('#confirm-title', title);
    setText('#confirm-body', body);
    const container = $('#confirm-actions');
    clear(container);
    let finished = false;
    const finish = (value) => {
      if (finished) return;
      finished = true;
      if (dialog.open) dialog.close();
      resolve(value);
    };
    for (const action of actions) {
      const button = h('button', { class: `button ${action.kind || 'secondary'}`, type: 'button', text: action.label });
      button.addEventListener('click', () => finish(action.value));
      container.append(button);
    }
    dialog.oncancel = (event) => { event.preventDefault(); finish(null); };
    dialog.showModal();
  });
}

function contextModeLabel(context) {
  if (isResident(context)) return 'Resident KV';
  const l = state.engine?.autoLadder;
  if (l && l.phase && l.phase !== 'idle') {
    const step = l.fromCtx && l.toCtx ? ` ${formatTokens(l.fromCtx)}->${formatTokens(l.toCtx)}` : '';
    return `Auto-Ladder (${l.phase}${step})`;
  }
  if (l?.ephemeral) return 'Auto-Ladder (ephemeral)';
  if (l && l.enabled === false) return 'Manual';
  const max = number(context?.maxTokens);
  if (l && Array.isArray(l.rungs) && l.rungs.length) {
    const nums = l.rungs.map(Number).filter(Number.isFinite);
    if (max !== null && max >= (nums.length ? Math.min(...nums) : 262144)) return 'Auto-Ladder';
  }
  return max !== null && max > 32768 ? 'Manual' : 'Auto';
}
function applyTheme(theme) {
  state.theme = theme === 'light' ? 'light' : 'dark';
  const pal = state.theme === 'light' ? 'pure-white' : 'oled-black';
  document.documentElement.dataset.theme = state.theme;
  document.documentElement.dataset.palette = pal;
  document.documentElement.style.backgroundColor = state.theme === 'light' ? '#ffffff' : '#09090b';
  const themeButton = $('#theme-toggle');
  const themeUse = themeButton.querySelector('use');
  if (themeUse) themeUse.setAttribute('href', state.theme === 'dark' ? '#i-sun' : '#i-moon');
  else themeButton.append(icon(state.theme === 'dark' ? 'sun' : 'moon'));
  themeButton.setAttribute('aria-label', state.theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
  themeButton.title = state.theme === 'dark' ? 'Light theme' : 'Dark theme';
  try {
    localStorage.setItem('unstrata.theme', state.theme);
    localStorage.setItem('unstrata.theme.v1', pal);
  } catch { /* optional preference */ }
}

function derivePhase(engine) {
  if (!engine) return 'Stopped';
  const raw = String(engine.state?.phase || engine.status || engine.lifecycle || '').toLowerCase();
  if (engine.state?.generating || engine.generating) return 'Generating';
  if (['starting', 'loading', 'unloading'].includes(raw) || engine.status === 'Starting') return 'Loading';
  if (['error', 'failed', 'missing'].includes(raw)) return 'Error';
  if ((raw === 'ready' && engine.running !== false) || (engine.weightsLoaded && engine.running)) return 'Ready';
  if (engine.running && !engine.weightsLoaded) return 'Loading';
  if (raw === 'stopped' || engine.running === false) return 'Stopped';
  return 'Unknown';
}

function renderHeader() {
  const next = derivePhase(state.engine);
  if (next !== state.phase) {
    state.phase = next;
    if (next === 'Loading') state.loadingSince = Date.now();
  }
  const badge = $('#phase-badge');
  badge.dataset.phase = state.phase;
  $('#model-select')?.setAttribute('data-phase', state.phase);
  $('#sidebar-phase-dot')?.setAttribute('data-phase', state.phase);
  const ldr = state.engine?.autoLadder;
  const ldrOn = Boolean(ldr && ldr.phase && ldr.phase !== 'idle');
  const elapsed = state.phase === 'Loading' ? ` | ${Math.max(0, Math.floor((Date.now() - state.loadingSince) / 1000))}s` : '';
  const lSec = ldrOn && ldr.elapsedMs ? ` | ${Math.max(0, Math.floor(ldr.elapsedMs / 1000))}s` : '';
  badge.textContent = ldrOn ? `Auto-Ladder: ${ldr.phase}${lSec}` : `${state.phase}${elapsed}`;
  const toggle = $('#engine-toggle');
  toggle.textContent = state.phase === 'Loading' ? 'Cancel' : ['Ready', 'Generating'].includes(state.phase) ? 'Stop' : 'Start';
  toggle.disabled = state.busy || (!state.selectedPath && !['Loading', 'Ready', 'Generating'].includes(state.phase));
  $('#send-button').disabled = state.generating || state.phase !== 'Ready' || !state.loadedModelId;
  $('#stop-button').hidden = !state.generating;
  $('#send-button').hidden = state.generating;
}

function modelLabel(variant) {
  const path = variant.absPath || variant.id;
  const name = variant.family || variant.arch || fileName(path);
  const size = finite(variant.diskGb) ? ` | ${variant.diskGb} GB` : '';
  const quant = variant.kv?.kvFormat ? ` | ${variant.kv.kvFormat}` : '';
  return `${name}${size}${quant}`;
}
function renderModelList() {
  const list = $('#model-list');
  if (!list) return;
  clear(list);
  const query = ($('#model-search')?.value || '').trim().toLowerCase();
  const variants = (state.models?.variants || []).filter((variant) => modelLabel(variant).toLowerCase().includes(query));
  if (!variants.length) {
    list.append(h('div', { class: 'session-empty', text: 'No matching models.' }));
    return;
  }
  for (const variant of variants) {
    const path = variant.absPath || variant.id;
    const button = h('button', { class: `model-option${path === state.selectedPath ? ' active' : ''}`, type: 'button', dataset: { path } },
      h('strong', { text: variant.family || variant.arch || fileName(path) }),
      h('small', { text: modelLabel(variant) }),
    );
    button.addEventListener('click', () => selectModel(path));
    list.append(button);
  }
}
async function selectModel(path) {
  state.selectedPath = path;
  state.profile = null;
  closeModelPopover();
  renderModelSelect();
  renderEssentials();
  if (!path) return;
  try { state.profile = await api.getModelProfile(path); renderEssentials(); }
  catch (error) { showError(error); }
}
function openModelPopover() {
  const popover = $('#model-popover');
  if (!popover) return;
  popover.hidden = false;
  $('#model-select')?.setAttribute('aria-expanded', 'true');
  renderModelList();
  setTimeout(() => $('#model-search')?.focus(), 0);
}
function closeModelPopover() {
  const popover = $('#model-popover');
  if (!popover) return;
  popover.hidden = true;
  $('#model-select')?.setAttribute('aria-expanded', 'false');
}
function renderModelSelect() {
  const button = $('#model-select');
  const variants = state.models?.variants || [];
  if (!variants.length) {
    setText('#model-label', 'No models found');
    if (button) button.disabled = true;
    state.selectedPath = '';
    renderModelList();
    return;
  }
  if (button) button.disabled = false;
  if (!state.selectedPath || !variants.some((variant) => (variant.absPath || variant.id) === state.selectedPath)) {
    state.selectedPath = variants[0].absPath || variants[0].id;
  }
  const selected = variants.find((variant) => (variant.absPath || variant.id) === state.selectedPath);
  setText('#model-label', selected ? modelLabel(selected) : 'Select model');
  renderModelList();
}

function renderTelemetry() {
  const monitor = state.monitor || {};
  const context = monitor.context || {};
  const decode = number(monitor.decodeTpsMean);
  setText('#tok-s', decode === null ? '--' : `${decode.toFixed(1)} tok/s`);
  const used = number(context.usedTokens);
  const max = number(context.maxTokens);
  const mode = contextModeLabel(context);
  setText('#context-stat', used !== null && max !== null && max ? `${formatTokens(used)} / ${formatTokens(max)} | ${mode}` : '--');
  setText('#sidebar-context', max ? `${formatTokens(max)} ${mode}` : 'Context --');
  const accelerator = monitor.hardware?.accelerator || {};
  const vramTotal = number(accelerator.vramTotalMb ?? monitor.hardware?.vramTotalMb);
  const vramUsed = number(accelerator.vramUsedMb ?? monitor.hardware?.vramUsedMb);
  setText('#vram-stat', vramTotal !== null && vramUsed !== null ? `${(Math.max(0, vramTotal - vramUsed) / 1024).toFixed(1)} GiB free` : '--');
  const plan = state.engine?.plan;
  const budget = monitor.hardware?.budget;
  const totalRam = number(plan?.totalRamGiB ?? budget?.totalGiB);
  const freeRam = plan?.freeRamMb !== undefined && plan?.freeRamMb !== null
    ? number(plan.freeRamMb) / 1024
    : number(budget?.freeGiB);
  setText('#ram-stat', freeRam !== null && totalRam !== null ? `${freeRam.toFixed(1)} / ${totalRam.toFixed(1)} GiB free` : '--');
}

function renderSessions() {
  const list = $('#session-list');
  clear(list);
  const query = $('#session-search').value.trim().toLowerCase();
  const rows = state.sessions.filter((row) => `${row.title || ''} ${row.id || ''}`.toLowerCase().includes(query));
  if (!rows.length) {
    list.append(h('div', { class: 'session-empty', text: state.sessions.length ? 'No matching chats.' : 'No saved chats yet.' }));
    return;
  }
  for (const row of rows) {
    const item = h('div', { class: `session-row${row.id === state.activeId ? ' active' : ''}` });
    const open = h('button', { class: 'session-open', type: 'button' },
      h('span', { text: row.title || 'Untitled chat' }),
      h('small', { text: formatDate(row.updatedAt) }),
    );
    open.addEventListener('click', () => switchSession(row.id));
    const actions = h('div', { class: 'session-actions' });
    const rename = h('button', { class: 'button ghost icon-button session-action', type: 'button', 'aria-label': 'Rename chat', title: 'Rename chat' }, icon('edit'));
    const remove = h('button', { class: 'button ghost icon-button session-action', type: 'button', 'aria-label': 'Delete chat', title: 'Delete chat' }, icon('trash'));
    rename.addEventListener('click', () => renameSession(row));
    remove.addEventListener('click', () => deleteSession(row));
    actions.append(rename, remove);
    item.append(open, actions);
    list.append(item);
  }
}

function normalizeMessage(message = {}) {
  return {
    role: message.role === 'user' ? 'user' : 'assistant',
    content: typeof message.content === 'string' ? message.content : '',
    reasoning: typeof (message.reasoning || message.reasoning_content) === 'string' ? String(message.reasoning || message.reasoning_content) : '',
    toolCalls: Array.isArray(message.tool_calls || message.toolCalls) ? message.tool_calls || message.toolCalls : [],
    finishReason: message.finish_reason || message.finishReason || '',
    error: message.error || '',
    stopped: Boolean(message.stopped),
    at: message.at || new Date().toISOString(),
    reasoningOpen: Boolean(message.reasoningOpen),
  };
}

function serializeForSave(message) {
  const row = { role: message.role, content: message.content, at: message.at };
  if (message.reasoning) row.reasoning = message.reasoning;
  if (message.toolCalls?.length) row.tool_calls = message.toolCalls;
  if (message.finishReason) row.finish_reason = message.finishReason;
  if (message.error) row.error = message.error;
  if (message.stopped) row.stopped = true;
  return row;
}

function serializeForChat(message) {
  const row = { role: message.role, content: message.content };
  if (message.reasoning) row.reasoning_content = message.reasoning;
  if (message.toolCalls?.length) row.tool_calls = message.toolCalls;
  return row;
}

function mathNode(text, display = false) {
  const node = h('span', { class: display ? 'math math-display' : 'math' });
  if (katex) {
    try { katex.render(text, node, { throwOnError: false, trust: false, displayMode: display }); }
    catch { node.textContent = text; }
  } else node.textContent = text;
  return node;
}
function codeBlock(language, code) {
  const block = h('div', { class: 'code-block' });
  const header = h('div', { class: 'code-header' }, h('span', { class: 'code-language', text: language || 'code' }));
  const copy = h('button', { class: 'button ghost copy-button', type: 'button', 'aria-label': 'Copy code' }, icon('copy'), h('span', { text: 'Copy' }));
  copy.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(code); showToast('Copied'); }
    catch { showToast('Copy is unavailable in this window.'); }
  });
  header.append(copy);
  const pre = h('pre');
  pre.append(h('code', { text: code }));
  block.append(header, pre);
  return block;
}
function appendMathText(container, text) {
  const pattern = /(\$\$[\s\S]+?\$\$|\$[^$\n]+?\$)/g;
  let last = 0;
  let match;
  while ((match = pattern.exec(text))) {
    if (match.index > last) container.append(document.createTextNode(text.slice(last, match.index)));
    const raw = match[0];
    const display = raw.startsWith('$$');
    container.append(mathNode(display ? raw.slice(2, -2) : raw.slice(1, -1), display));
    last = pattern.lastIndex;
  }
  if (last < text.length) container.append(document.createTextNode(text.slice(last)));
}
function richContent(message) {
  const container = h('div', { class: message.role === 'user' ? 'user-text' : 'answer-text' });
  const text = message.content || '';
  const fence = /```([^\n`]*)\n([\s\S]*?)```/g;
  let last = 0;
  let match;
  while ((match = fence.exec(text))) {
    if (match.index > last) appendMathText(container, text.slice(last, match.index));
    container.append(codeBlock(match[1].trim() || 'code', match[2]));
    last = fence.lastIndex;
  }
  if (last < text.length) appendMathText(container, text.slice(last));
  return container;
}
async function renameSession(row) {
  const title = window.prompt('Rename chat', row.title || 'Untitled chat');
  if (title === null || !title.trim()) return;
  try {
    if (!mockMode) await api.renameSession(row.id, title.trim());
    row.title = title.trim();
    renderSessions();
  } catch (error) { showError(error); }
}
async function deleteSession(row) {
  const accepted = await confirmAction({
    title: 'Delete chat?',
    body: `Delete ${row.title || 'Untitled chat'}? This cannot be undone.`,
    actions: [{ label: 'Cancel', value: false, kind: 'ghost' }, { label: 'Delete', value: true, kind: 'primary' }],
  });
  if (!accepted) return;
  try {
    if (!mockMode) await api.deleteSession(row.id);
    state.sessions = state.sessions.filter((item) => item.id !== row.id);
    if (state.activeId === row.id) { state.activeId = null; state.messages = []; }
    renderSessions();
    renderMessages();
    if (!mockMode) await refreshAll();
  } catch (error) { showError(error); }
}
function messageNode(message, index) {
  const article = h('article', { class: `message ${message.role}` });
  article.append(h('div', { class: 'message-head' }, h('span', { text: message.role === 'user' ? 'You' : 'UnStrata' }), h('span', { text: formatDate(message.at) })));
  const body = h('div', { class: 'message-body' });
  if (message.reasoning) {
    const details = h('details', { class: 'thinking', open: message.reasoningOpen ? true : false });
    details.append(h('summary', { text: 'Thinking' }), h('div', { class: 'thinking-content', text: message.reasoning }));
    details.addEventListener('toggle', () => { message.reasoningOpen = details.open; });
    body.append(details);
  }
  if (message.content) body.append(richContent(message));
  for (const call of message.toolCalls || []) {
    const fn = call.function || {};
    const rawArguments = typeof fn.arguments === 'string' ? fn.arguments : JSON.stringify(fn.arguments || {});
    let pretty = rawArguments;
    try { pretty = JSON.stringify(JSON.parse(rawArguments), null, 2); } catch { /* Show partial arguments honestly. */ }
    body.append(h('div', { class: 'tool-card' }, h('strong', { text: fn.name || call.name || 'Tool call' }), h('pre', { text: pretty })));
  }
  if (message.error) body.append(h('div', { class: 'message-footer error', text: typeof message.error === 'string' ? message.error : message.error?.message || 'The stream reported an error.' }));
  if (message.stopped) body.append(h('div', { class: 'message-footer', text: 'Stopped by you.' }));
  else if (message.finishReason === 'length') body.append(h('div', { class: 'message-footer warning', text: 'Stopped at the max output token limit.' }));
  else if (message.finishReason === 'tool_calls') body.append(h('div', { class: 'message-footer', text: 'Tool call returned. This minimal UI does not execute it automatically.' }));
  article.append(body);
  return article;
}

function renderMessages() {
  const container = $('#messages');
  clear(container);
  if (!state.messages.length) {
    const welcome = h('div', { class: 'welcome' });
    welcome.append(
      h('img', { class: 'empty-logo', src: './brand/logo.png', alt: 'UnStrata' }),
      h('h1', { text: 'A quieter place to think.' }),
      h('p', { text: 'Pick a model, press Start, then ask your first question.' }),
    );
    const suggestions = h('div', { class: 'suggestions' });
    for (const text of ['Explain a concept', 'Write some code', 'Review my changes']) {
      const button = h('button', { class: 'suggestion', type: 'button', text });
      button.addEventListener('click', () => {
        const input = $('#prompt');
        input.value = text;
        autoGrowPrompt();
        input.focus();
      });
      suggestions.append(button);
    }
    welcome.append(suggestions);
    container.append(welcome);
  } else {
    state.messages.forEach((message, index) => container.append(messageNode(message, index)));
  }
  const view = $('#messages');
  if (state.generating || state.autoScroll) view.scrollTop = view.scrollHeight;
}

function renderContextAlert() {
  const alert = $('#context-alert');
  clear(alert);
  const context = state.monitor?.context || {};
  const used = number(context.usedTokens);
  const max = number(context.maxTokens);
  const next = nextRung();
  const expand = $('#expand-context');
  expand.hidden = !next || isResident(context);
  if (used === null || max === null || !max || used / max <= 0.85 || isResident(context) || !next) {
    alert.hidden = true;
    return;
  }
  alert.hidden = false;
  alert.append(h('span', { text: `Context is ${Math.round((used / max) * 100)}% full. Expand to ${formatTokens(next)}; the engine will restart for about 25 seconds.` }));
  const button = h('button', { class: 'button secondary', type: 'button', text: `Expand to ${formatTokens(next)}` });
  button.addEventListener('click', requestExpand);
  alert.append(button);
}

function renderEssentials() {
  const context = state.monitor?.context || {};
  const max = number(context.maxTokens);
  setText('#context-current', max ? `Current: ${formatTokens(max)} | ${contextModeLabel(context)}` : '');
  if (max && [32768, 131072, 262144, 524288, 1048576].includes(max)) setSegmentValue('#context-preset', String(max));
  const note = isResident(context)
    ? 'Resident KV is active. The reported resident window is smaller than the context ceiling; no restart is needed for that mode.'
    : 'Auto starts standard sessions at 32k. On 16 GiB VRAM, static 1M disables the GPU MoE cache (about 52-55 tok/s at 32k to 26.5-29.6 tok/s at 1M); forcing --no-kv-offload at 1M drops decode to about 1.9 tok/s.';
  setText('#context-note', note);
  const accepted = state.config?.kvFormats || [];
  setText('#kv-note', accepted.length ? `Accepted by this engine: ${accepted.join(', ')}. The host performs any supported alias folding.` : 'The host validates the requested format against the active engine binary.');
  const run = state.run || {};
  setSegmentValue('#thinking-select', run.thinking || 'off');
  const profile = state.profile?.profile || {};
  setSegmentValue('#vision-mode', profile.vision_mode || 'auto');
  setChecked('#read-pictures', state.ui?.readPictures);
  setChecked('#no-mmproj', profile.no_mmproj_offload);
  setText('#vision-note', state.selectedPath ? `Profile target: ${fileName(state.selectedPath)}` : 'Select a model to save per-model vision and projector choices.');
  const sampling = [
    ['#temp', 'temperature', '#temp-out', (v) => Number(v).toFixed(2)],
    ['#top-p', 'topP', '#top-p-out', (v) => Number(v).toFixed(2)],
    ['#top-k', 'topK', '#top-k-out', (v) => String(Math.round(v))],
    ['#min-p', 'minP', '#min-p-out', (v) => Number(v).toFixed(2)],
    ['#max-tokens', 'output', '#max-tokens-out', (v) => String(Math.round(v))],
  ];
  for (const [selector, key, output, format] of sampling) {
    const value = number(run[key], key === 'output' ? 8192 : key === 'topP' ? 1 : key === 'topK' ? 60 : key === 'minP' ? 0.05 : 0.7);
    setValue(selector, value);
    setText(output, format(value));
  }
  renderRam();
}

function parseCacheRamOverride(args) {
  const parseNum = (raw) => {
    if (raw === undefined || raw === null || String(raw).trim() === '') return null;
    const n = number(raw);
    return n !== null && Number.isFinite(n) ? n : null;
  };
  let value = null;
  for (let i = 0; i < args.length; i += 1) {
    const token = String(args[i] ?? '');
    if (token === '--cache-ram' || token === '-cram') {
      if (i + 1 < args.length) {
        const parsed = parseNum(args[i + 1]);
        if (parsed !== null) {
          value = parsed;
          i += 1;
        }
      }
    } else if (token.startsWith('--cache-ram=')) {
      const parsed = parseNum(token.slice('--cache-ram='.length));
      if (parsed !== null) value = parsed;
    } else if (token.startsWith('-cram=')) {
      const parsed = parseNum(token.slice('-cram='.length));
      if (parsed !== null) value = parsed;
    }
  }
  return value;
}

function renderRam() {
  const args = [...(state.config?.args || []), ...(state.config?.extraArgs || [])];
  const override = parseCacheRamOverride(args);
  if (document.activeElement !== $('#ram-preset')) setSegmentValue('#ram-preset', override === null ? 'auto' : override === 8192 ? 'eco' : 'manual');
  if (override !== null && document.activeElement !== $('#ram-slider')) setValue('#ram-slider', override);
  const value = number($('#ram-slider').value, 8192);
  setText('#ram-output', `${value} MiB`);
  updateRangeFill($('#ram-slider'));
  $('#ram-manual').hidden = segmentValue('#ram-preset') !== 'manual';
}

const launchDefinitions = {
  memory: [
    { key: 'load_mode', view: 'loadMode', label: 'Load mode', type: 'select', options: ['auto', 'none', 'mmap', 'mlock', 'mmap+mlock', 'dio'] },
    { key: 'lazy_mode', view: 'lazyMode', label: 'Lazy mode', type: 'select', options: ['auto', 'on', 'off'] },
    { key: 'n_gpu_layers', view: 'nGpuLayers', label: 'GPU layers (\u22121 = auto)', type: 'number', min: -1, max: 1024, step: 1 },
    { key: 'n_cpu_moe', view: 'nCpuMoe', label: 'CPU MoE layers', type: 'number', min: 0, max: 1024, step: 1 },
    { key: 'moe_cache_mib', view: 'moeCacheMiB', label: 'MoE cache MiB', type: 'number', min: 0, max: 65536, step: 1024 },
    { key: 'moe_cache_cpu_share', view: 'moeCacheCpuShare', label: 'MoE CPU share', type: 'number', min: 0, max: 1, step: 0.05 },
    { key: 'fit', view: 'fit', label: 'Fit', type: 'select', options: ['auto', 'on', 'off'] },
    { key: 'kvResident', view: 'kvResident', label: 'Resident KV tokens', type: 'number', min: 0, max: 1048576, step: 1024 },
    { key: 'computerUseMode', scope: 'ui', label: 'Computer-use mode', type: 'select', options: ['save_work', 'full_performance'] },
  ],
  performance: [
    { key: 'batch_size', view: 'batchSize', label: 'Batch size', type: 'number', min: 1, max: 4096, step: 1 },
    { key: 'ubatch_size', view: 'ubatchSize', label: 'UBatch size', type: 'number', min: 1, max: 4096, step: 1 },
    { key: 'threads', view: 'threads', label: 'Threads', type: 'number', min: 1, max: 256, step: 1 },
    { key: 'threads_batch', view: 'threadsBatch', label: 'Batch threads', type: 'number', min: 1, max: 256, step: 1 },
    { key: 'flash_attn', view: 'flashAttn', label: 'Flash attention', type: 'select', options: ['auto', 'on', 'off'] },
  ],
  spec: [
    { key: 'spec_mode', view: 'specMode', label: 'Spec mode', type: 'select', options: ['off', 'mtp', 'ngram-mod', 'mtp+ngram-mod'] },
    { key: 'spec_draft_n_max', view: 'specDraftNMax', label: 'Draft N max', type: 'number', min: 1, max: 6, step: 1 },
    { key: 'spec_draft_p_min', view: 'specDraftPMin', label: 'Draft P min', type: 'number', min: 0, max: 1, step: 0.01 },
    { key: 'mtp_draft', scope: 'profile', label: 'MTP draft', type: 'text' },
  ],
  penalty: [
    { key: 'repeatPenalty', scope: 'run', label: 'Repeat penalty', type: 'number', min: 0.5, max: 2, step: 0.05 },
    { key: 'presencePenalty', scope: 'run', label: 'Presence penalty', type: 'number', min: -2, max: 2, step: 0.05 },
    { key: 'engine_id', scope: 'profile', label: 'Engine ID', type: 'text' },
    { key: 'pinned_version', scope: 'profile', label: 'Pinned version', type: 'text' },
  ],
};
const allDefinitions = Object.values(launchDefinitions).flat();

function definitionValue(definition) {
  const scope = definition.scope || 'launch';
  if (scope === 'ui') return state.ui?.[definition.key];
  if (scope === 'run') return state.run?.[definition.key];
  if (scope === 'profile') return state.profile?.profile?.[definition.key];
  return state.config?.[definition.view || definition.key];
}

function makeAdvancedField(definition) {
  const control = definition.type === 'select'
    ? h('div', { class: 'segmented advanced-segmented', dataset: { wire: definition.key, scope: definition.scope || 'launch', kind: 'select', value: '' }, role: 'group' })
    : h('input', { type: definition.type, dataset: { wire: definition.key, scope: definition.scope || 'launch', kind: definition.type }, min: definition.min, max: definition.max, step: definition.step });
  if (definition.type === 'select') {
    for (const option of definition.options) control.append(h('button', { type: 'button', dataset: { value: option }, text: option, 'aria-pressed': 'false' }));
  }
  const value = definitionValue(definition);
  if (value !== undefined && value !== null) {
    const mapped = definition.key === 'fit' && value === true ? 'on' : definition.key === 'fit' && value === false ? 'off' : String(value);
    setSegmentValue(control, mapped);
  }
  return h('div', { class: 'field' }, h('span', { text: definition.label }), control);
}

function renderAdvancedFields() {
  if (!state.customDirty && state.config && (!state.advancedRendered || !state.customRows.length)) {
    state.customRows = (state.config.customArgs || []).map((row) => ({ flag: row.flag || '', value: row.value ?? '' }));
  }
  if (state.advancedRendered) { renderAdvancedValues(); return; }
  for (const [group, definitions] of Object.entries(launchDefinitions)) {
    const container = $(`#${group === 'penalty' ? 'penalty' : group}-fields`);
    if (!container) continue;
    clear(container);
    for (const definition of definitions) container.append(makeAdvancedField(definition));
  }
  state.advancedRendered = true;
  renderCustomArgs();
  renderAdvancedValues();
}

function renderAdvancedValues() {
  if (!state.advancedRendered) return;
  for (const definition of allDefinitions) {
    const control = document.querySelector(`[data-wire="${definition.key}"][data-scope="${definition.scope || 'launch'}"]`);
    if (!control || document.activeElement === control) continue;
    let value = definitionValue(definition);
    if (definition.key === 'fit') value = value === true ? 'on' : value === false ? 'off' : value || 'auto';
    if (value !== undefined && value !== null) {
      if (definition.type === 'select') setSegmentValue(control, String(value));
      else control.value = String(value);
    }
  }
  renderCustomArgs();
}

function renderCustomArgs() {
  const list = $('#custom-args-list');
  if (!list) return;
  clear(list);
  state.customRows.forEach((row, index) => {
    const flag = h('input', { type: 'text', value: row.flag, placeholder: '--flag', 'aria-label': `Custom flag ${index + 1}` });
    const value = h('input', { type: 'text', value: String(row.value ?? ''), placeholder: 'value or true/false', 'aria-label': `Custom value ${index + 1}` });
    flag.addEventListener('input', () => { row.flag = flag.value; state.customDirty = true; });
    value.addEventListener('input', () => { row.value = value.value; state.customDirty = true; });
    const remove = h('button', { class: 'button ghost', type: 'button', text: '\u00d7', 'aria-label': 'Remove custom flag' });
    remove.addEventListener('click', () => { state.customRows.splice(index, 1); state.customDirty = true; renderCustomArgs(); });
    list.append(h('div', { class: 'custom-row' }, flag, value, remove));
  });
}

function renderAll() {
  renderHeader();
  renderModelSelect();
  renderTelemetry();
  renderSessions();
  renderMessages();
  renderContextAlert();
  renderEssentials();
  renderAdvancedFields();
  renderAdvancedValues();
}

function isBootAuthError(error) {
  const status = error?.status || 0;
  const path = String(error?.path || '');
  return (status === 401 || status === 403) && (!path.startsWith('/v1/') || status === 403);
}
function isV1Unauthorized(error) {
  return error?.status === 401 && String(error?.path || '').startsWith('/v1/');
}
async function refreshAll() {
  const sequence = ++state.refreshSeq;
  const requests = {
    engine: api.getEngine(), models: api.getModels(), monitor: api.getMonitor(),
    config: api.getConfig(), run: api.getRunSettings(), ui: api.getUiSettings(),
    sessions: api.getSessions(), loaded: api.getLoadedModels(),
  };
  const entries = Object.entries(requests);
  const results = await Promise.allSettled(entries.map(([, request]) => request));
  if (sequence !== state.refreshSeq) return { authFailed: true };
  let firstError = null;
  let authFailed = false;
  let v1Unauthorized = false;
  results.forEach((result, index) => {
    const key = entries[index][0];
    if (result.status === 'fulfilled') {
      const value = result.value;
      if (key === 'sessions') state.sessions = Array.isArray(value?.sessions) ? value.sessions : Array.isArray(value) ? value : state.sessions;
      else if (key === 'loaded') state.loadedModelId = typeof value?.data?.[0]?.id === 'string' ? value.data[0].id : '';
      else state[key] = value;
    } else {
      if (!firstError) firstError = result.reason;
      if (isBootAuthError(result.reason)) authFailed = true;
      if (isV1Unauthorized(result.reason)) v1Unauthorized = true;
    }
  });
  if (!state.selectedPath && state.models?.variants?.length) state.selectedPath = state.models.variants[0].absPath || state.models.variants[0].id;
  if (state.selectedPath && !state.profile && !state.generating) {
    try { state.profile = await api.getModelProfile(state.selectedPath); }
    catch (error) {
      if (!firstError) firstError = error;
      if (isBootAuthError(error)) authFailed = true;
      if (isV1Unauthorized(error)) v1Unauthorized = true;
    }
  }
  if (!state.activeId && state.sessions.length) {
    state.activeId = state.sessions[0].id;
    try {
      const full = await api.getSession(state.activeId);
      if (sequence === state.refreshSeq && !state.generating) state.messages = (Array.isArray(full?.messages) ? full.messages : []).map(normalizeMessage);
    } catch (error) {
      if (!firstError) firstError = error;
      if (isBootAuthError(error)) authFailed = true;
      if (isV1Unauthorized(error)) v1Unauthorized = true;
    }
  }
  if (firstError) showError(firstError);
  try { renderAll(); }
  catch (error) { if (!firstError) showError(error); else console.error(error); }
  return { authFailed, v1Unauthorized };
}

async function poll() {
  if (state.pollStopped) return;
  const sequence = ++state.pollSeq;
  try {
    const [engine, monitor, loaded] = await Promise.all([api.getEngine(), api.getMonitor(), api.getLoadedModels()]);
    if (sequence !== state.pollSeq) return;
    state.engine = engine;
    state.monitor = monitor;
    state.loadedModelId = typeof loaded?.data?.[0]?.id === 'string' ? loaded.data[0].id : '';
    renderHeader();
    renderTelemetry();
    renderContextAlert();
    renderMessages();
  } catch (error) {
    showError(error);
    if (error?.status >= 400) state.pollStopped = true;
  } finally {
    if (!state.pollStopped) state.pollTimer = setTimeout(poll, 1500);
  }
}

function schedulePoll(delay = 1500) {
  clearTimeout(state.pollTimer);
  if (!state.pollStopped) state.pollTimer = setTimeout(poll, delay);
}

async function toggleEngine() {
  if (state.busy) return;
  state.busy = true;
  state.pollStopped = false;
  try {
    if (state.phase === 'Loading' || ['Ready', 'Generating'].includes(state.phase)) {
      if (state.generating) await stopGeneration();
      await api.stopEngine();
      showNotice('Engine stopped.', 'success');
    } else {
      if (!state.selectedPath) throw new Error('Select a model before starting.');
      await api.startEngine(state.selectedPath);
      state.loadingSince = Date.now();
      state.phase = 'Loading';
      showNotice('Loading the model. The UI will wait for Ready and a loaded model ID.', 'success');
    }
    renderHeader();
    schedulePoll(0);
  } catch (error) { showError(error); }
  finally { state.busy = false; renderHeader(); }
}

async function persistActiveSession() {
  const session = activeSession();
  if (!session || !state.messages.length) return state.saveChain;
  const firstUser = state.messages.find((message) => message.role === 'user');
  const title = session.title && session.title !== 'Untitled chat'
    ? session.title
    : firstUser?.content.trim().split('\n')[0].slice(0, 80) || session.title || 'Untitled chat';
  const payload = {
    id: session.id,
    title,
    messages: state.messages.map(serializeForSave),
    model: state.loadedModelId || state.selectedPath,
  };
  const messageCount = payload.messages.length;
  state.saveChain = state.saveChain.then(() => api.saveSession(payload)).then(() => {
    session.title = title;
    session.updatedAt = new Date().toISOString();
    session.messages = messageCount;
    renderSessions();
  }).catch((error) => { showError(error); });
  return state.saveChain;
}

async function switchSession(id) {
  if (state.generating) { showNotice('Stop the current answer before changing chats.', 'error'); return; }
  if (id === state.activeId) return;
  await persistActiveSession();
  try {
    const full = await api.getSession(id);
    state.activeId = id;
    state.messages = (Array.isArray(full?.messages) ? full.messages : []).map(normalizeMessage);
    state.autoScroll = true;
    renderSessions();
    renderMessages();
  } catch (error) { showError(error); }
}

async function createChat(resetContext = false) {
  if (state.generating) { showNotice('Stop the current answer before starting a new chat.', 'error'); return; }
  if (resetContext && !(await changeContext(32768, { restart: true, confirm: false }))) return;
  await persistActiveSession();
  const id = newId();
  state.sessions.unshift({ id, title: 'Untitled chat', updatedAt: new Date().toISOString(), messages: 0 });
  state.activeId = id;
  state.messages = [];
  state.attachments = [];
  state.autoScroll = true;
  renderSessions();
  renderMessages();
  renderAttachments();
}

async function requestNewChat() {
  if (state.generating) { showNotice('Stop the current answer before starting a new chat.', 'error'); return; }
  const context = state.monitor?.context || {};
  if (number(context.maxTokens) > 32768 && !isResident(context)) {
    const choice = await confirmAction({
      title: 'Start a new chat?',
      body: `The current context is ${formatTokens(context.maxTokens)}. You can keep it, or return to 32k. Returning requires an engine restart of about 25 seconds.`,
      actions: [
        { label: 'Cancel', value: null, kind: 'ghost' },
        { label: 'New chat \u00b7 keep context', value: 'keep' },
        { label: 'Reset to 32k & restart', value: 'reset', kind: 'primary' },
      ],
    });
    if (choice === null) return;
    await createChat(choice === 'reset');
  } else await createChat(false);
}

function chatSettings() {
  const run = state.run || {};
  const settings = { thinking: run.thinking || 'off' };
  const mapping = { temperature: 'temperature', minP: 'min_p', topK: 'top_k', topP: 'top_p', repeatPenalty: 'repeat_penalty', presencePenalty: 'presence_penalty' };
  for (const [from, to] of Object.entries(mapping)) {
    const value = number(run[from]);
    if (value !== null) settings[to] = value;
  }
  const output = number(run.output);
  if (output !== null) settings.maxTokens = output;
  return settings;
}

function mergeToolCalls(message, fragments) {
  for (const fragment of fragments) {
    const index = Number.isInteger(fragment.index) ? fragment.index : message.toolCalls.length;
    const current = message.toolCalls[index] || { index, function: { name: '', arguments: '' } };
    if (fragment.id) current.id = fragment.id;
    if (fragment.type) current.type = fragment.type;
    if (fragment.function?.name) current.function.name = fragment.function.name;
    if (typeof fragment.function?.arguments === 'string') current.function.arguments = (current.function.arguments || '') + fragment.function.arguments;
    message.toolCalls[index] = current;
  }
}

function autoGrowPrompt() {
  const input = $('#prompt');
  if (!input) return;
  input.style.height = 'auto';
  input.style.height = `${Math.max(48, Math.min(input.scrollHeight, 220))}px`;
}

async function sendMessage(event) {
  event?.preventDefault();
  if (state.generating) return;
  if (state.phase !== 'Ready' || !state.loadedModelId) { showNotice('Start the engine and wait for Ready before sending.', 'error'); return; }
  const input = $('#prompt');
  const text = input.value.trim();
  if (!text) return;
  const session = activeSession();
  if (!session) { showNotice('Create a chat before sending.', 'error'); return; }
  const attachmentText = state.attachments.map((item) => `\n\nAttachment: ${item.path || item.name}`).join('');
  const userMessage = normalizeMessage({ role: 'user', content: text + attachmentText });
  const assistantMessage = normalizeMessage({ role: 'assistant', content: '', reasoningOpen: true });
  state.messages.push(userMessage, assistantMessage);
  input.value = '';
  autoGrowPrompt();
  state.attachments = [];
  state.generating = true;
  state.stopRequested = false;
  state.autoScroll = true;
  state.controller = new AbortController();
  renderAttachments();
  renderMessages();
  renderHeader();
  const assistant = assistantMessage;
  try {
    const result = await api.chatStream({
      model: state.loadedModelId,
      messages: state.messages.slice(0, -1).map(serializeForChat),
      sessionId: session.id,
      settings: chatSettings(),
    }, {
      signal: state.controller.signal,
      onReasoning: (chunk) => { assistant.reasoning += chunk; renderMessages(); },
      onContent: (chunk) => { assistant.content += chunk; renderMessages(); },
      onToolCall: (fragments) => { mergeToolCalls(assistant, fragments); renderMessages(); },
      onError: (frame) => { assistant.error = frame.message || (typeof frame.error === 'string' ? frame.error : frame.error?.message) || 'The stream reported an error.'; renderMessages(); },
    });
    assistant.finishReason = result.finishReason || '';
    assistant.stopped = Boolean(result.stopped || state.stopRequested || state.controller.signal.aborted);
    if (result.error && !assistant.error) assistant.error = result.error.message || (typeof result.error.error === 'string' ? result.error.error : result.error.error?.message) || 'The stream ended with an error.';
  } catch (error) {
    assistant.error = error?.message || String(error);
    showError(error);
  } finally {
    state.generating = false;
    state.controller = null;
    renderHeader();
    renderMessages();
    await persistActiveSession();
    schedulePoll(0);
  }
}

async function stopGeneration() {
  if (!state.generating || !state.controller) return;
  state.stopRequested = true;
  state.controller.abort();
  const session = activeSession();
  try { await api.stopChat(session?.id || ''); }
  catch (error) { showError(error); }
  const assistant = state.messages[state.messages.length - 1];
  if (assistant?.role === 'assistant') assistant.stopped = true;
  renderHeader();
  renderMessages();
}

function renderAttachments() {
  const list = $('#attachment-list');
  clear(list);
  list.hidden = !state.attachments.length;
  for (const item of state.attachments) list.append(h('span', { class: 'attachment-chip', text: item.name || item.path }));
}

async function stageAttachments() {
  const input = $('#attachment-input');
  const files = [...input.files];
  input.value = '';
  for (const file of files) {
    try {
      const staged = await api.stageAttachment(file);
      state.attachments.push(staged);
    } catch (error) { showError(error); }
  }
  renderAttachments();
}

async function changeContext(value, { restart = true, confirm = true } = {}) {
  if (state.generating) { showNotice('Stop the current answer before changing context.', 'error'); return false; }
  if (state.busy) return false;
  const tokens = Number(value);
  if (!Number.isFinite(tokens)) return false;
  const running = state.engine?.running || ['Ready', 'Generating', 'Loading'].includes(state.phase);
  if (confirm && running) {
    const accepted = await confirmAction({
      title: `Change context to ${formatTokens(tokens)}?`,
      body: 'The launch config will be saved and the engine will restart. Standard llama-server reloads take about 25 seconds; prompt re-evaluation follows.',
      actions: [{ label: 'Cancel', value: false, kind: 'ghost' }, { label: 'Save & restart', value: true, kind: 'primary' }],
    });
    if (!accepted) return false;
  }
  state.busy = true;
  try {
    const updated = await api.saveLaunch({ ctx_size: tokens });
    if (updated) state.config = updated;
    if (running && restart) {
      await api.resetEngine();
      state.loadingSince = Date.now();
      state.phase = 'Loading';
    }
    showNotice(`Context saved at ${formatTokens(tokens)}. ${running && restart ? 'Engine restart requested.' : 'It will apply on the next start.'}`, 'success');
    await refreshAll();
    schedulePoll(0);
    return true;
  } catch (error) { showError(error); return false; }
  finally { state.busy = false; renderAll(); }
}

async function requestExpand() {
  const next = nextRung();
  if (!next) { showNotice('There is no higher rung within the trained context ceiling.', 'error'); return; }
  await changeContext(next, { restart: true, confirm: true });
}

async function selectContext(value) {
  if (value === 'auto') {
    if (isResident(state.monitor?.context)) { showNotice('Resident KV is already active; no context change is needed.', 'success'); return; }
    await changeContext(32768, { restart: true, confirm: true });
  } else await changeContext(Number(value), { restart: true, confirm: true });
}

async function saveKvPreset() {
  const requested = segmentValue('#kv-preset');
  const accepted = (state.config?.kvFormats || []).map((item) => String(item).toLowerCase());
  const aliases = requested === 'q8_0' ? ['q8_0', 'int8'] : requested === 'f16' ? ['f16', 'fp16'] : ['q4_0'];
  const resolved = aliases.find((alias) => accepted.includes(alias)) || (!accepted.length ? requested : null);
  if (!resolved) { showNotice(`This engine does not advertise ${requested}. Accepted formats: ${(state.config?.kvFormats || []).join(', ') || 'unknown'}.`, 'error'); return; }
  state.busy = true;
  try {
    const updated = await api.saveLaunch({ kv: requested });
    if (updated) state.config = updated;
    showNotice(`KV preset saved as ${requested}; the host may fold it to a supported alias. Applies on the next start.`, 'success');
  } catch (error) { showError(error); }
  finally { state.busy = false; renderEssentials(); }
}

async function saveRam() {
  const mode = segmentValue('#ram-preset');
  const mib = mode === 'eco' ? 8192 : number($('#ram-slider').value, 8192);
  state.busy = true;
  try {
    const set = mode === 'auto' ? { dropArgs: ['--cache-ram'] } : { extra_args: ['--cache-ram', String(mib)] };
    const updated = await api.saveLaunch(set);
    if (updated) state.config = updated;
    showNotice(mode === 'auto' ? 'Removed the --cache-ram argv override. The planner chooses on the next start.' : `Saved --cache-ram ${mib} MiB for the next start.`, 'success');
  } catch (error) { showError(error); }
  finally { state.busy = false; renderRam(); }
}

async function saveThinking() {
  try {
    state.run = await api.saveRunSettings({ thinking: segmentValue('#thinking-select') });
    showNotice('Reasoning preference saved for the next turn.', 'success');
  } catch (error) { showError(error); }
}

async function saveProfileValue(key, value) {
  if (!state.selectedPath) { showNotice('Select a model before saving its profile.', 'error'); return; }
  try {
    const response = await api.saveProfile(state.selectedPath, { [key]: value });
    state.profile = response;
    showNotice(`${key} saved for ${fileName(state.selectedPath)}.`, 'success');
    renderEssentials();
  } catch (error) { showError(error); }
}

async function saveUiValue(key, value) {
  try {
    const response = await api.saveUiSettings({ [key]: value });
    state.ui = response?.ui || { ...(state.ui || {}), [key]: value };
    showNotice(`${key} saved.`, 'success');
  } catch (error) { showError(error); }
}

const responsePresets = {
  precise: { temperature: 0.2, topP: 0.9, topK: 40, minP: 0.05, output: 4096 },
  balanced: { temperature: 0.7, topP: 0.95, topK: 60, minP: 0.05, output: 8192 },
  creative: { temperature: 1, topP: 1, topK: 80, minP: 0, output: 8192 },
};

async function saveResponsePreset() {
  const preset = responsePresets[segmentValue('#response-preset')] || responsePresets.balanced;
  try {
    state.run = await api.saveRunSettings(preset);
    renderEssentials();
    showNotice('Response preset saved for the next turn.', 'success');
  } catch (error) { showError(error); }
}

const samplerControls = [
  { selector: '#temp', output: '#temp-out', key: 'temperature', format: (v) => Number(v).toFixed(2) },
  { selector: '#top-p', output: '#top-p-out', key: 'topP', format: (v) => Number(v).toFixed(2) },
  { selector: '#top-k', output: '#top-k-out', key: 'topK', format: (v) => String(Math.round(v)) },
  { selector: '#min-p', output: '#min-p-out', key: 'minP', format: (v) => Number(v).toFixed(2) },
  { selector: '#max-tokens', output: '#max-tokens-out', key: 'output', format: (v) => String(Math.round(v)) },
];

function bindSamplers() {
  for (const control of samplerControls) {
    const input = $(control.selector);
    input.addEventListener('input', () => setText(control.output, control.format(input.value)));
    input.addEventListener('change', async () => {
      const value = number(input.value);
      try {
        state.run = await api.saveRunSettings({ [control.key]: value });
        showNotice(`${control.key} saved for the next turn.`, 'success');
      } catch (error) { showError(error); }
    });
  }
}

async function saveAdvancedControl(control) {
  const key = control.dataset.wire;
  const scope = control.dataset.scope || 'launch';
  let value = segmentValue(control);
  if (control.dataset.kind === 'number') {
    if (!String(control.value).trim()) { showNotice('Enter a number; empty fields are not silently zero.', 'error'); return; }
    value = number(control.value);
    if (value === null) { showNotice('Enter a finite number.', 'error'); return; }
  }
  if (key === 'fit') value = value === 'on' ? true : value === 'off' ? false : 'auto';
  state.busy = true;
  try {
    if (scope === 'launch') {
      const updated = await api.saveLaunch({ [key]: value });
      if (updated) state.config = updated;
    } else if (scope === 'run') state.run = await api.saveRunSettings({ [key]: value });
    else if (scope === 'ui') {
      const response = await api.saveUiSettings({ [key]: value });
      state.ui = response?.ui || state.ui;
    } else if (scope === 'profile') {
      if (!state.selectedPath) throw new Error('Select a model before saving its profile.');
      state.profile = await api.saveProfile(state.selectedPath, { [key]: value });
    }
    showNotice(`${key} saved. Launch changes apply on the next engine start.`, 'success');
    renderAdvancedValues();
  } catch (error) { showError(error); }
  finally { state.busy = false; }
}

function customValue(raw) {
  const text = String(raw ?? '').trim();
  if (text === 'true') return true;
  if (text === 'false') return false;
  if (/^-?\d+(\.\d+)?$/.test(text)) return Number(text);
  return text;
}

async function saveCustomArgs() {
  const previous = state.config?.customArgs || [];
  const current = state.customRows.filter((row) => row.flag.trim()).map((row) => ({ flag: row.flag.trim(), value: customValue(row.value) }));
  const currentFlags = new Set(current.map((row) => row.flag));
  const removed = previous.filter((row) => row.flag && !currentFlags.has(row.flag)).map((row) => row.flag);
  const set = {};
  if (current.length) set.customArgs = current;
  if (removed.length) set.dropArgs = removed;
  if (!Object.keys(set).length) { showNotice('There are no custom-flag changes to save.', 'success'); return; }
  state.busy = true;
  try {
    const updated = await api.saveLaunch(set);
    if (updated) state.config = updated;
    state.customDirty = false;
    state.customRows = (updated?.customArgs || current).map((row) => ({ flag: row.flag || '', value: row.value ?? '' }));
    renderCustomArgs();
    showNotice('Custom flags saved. The host validated the complete request.', 'success');
  } catch (error) { showError(error); }
  finally { state.busy = false; }
}

function diagnosticPanel(title, value) {
  const details = h('details', { class: 'diag-panel' });
  details.append(h('summary', { text: title }));
  const text = typeof value === 'string' ? value : JSON.stringify(value, null, 2);
  details.append(h('pre', { text: String(text || '\u2014').slice(0, 20000) }));
  return details;
}

function extensionPanel(title, rows, kind) {
  const details = h('details', { class: 'diag-panel', open: true });
  details.append(h('summary', { text: title }));
  if (!rows.length) details.append(h('p', { class: 'note', text: 'No entries reported.' }));
  for (const row of rows) {
    const enabled = Boolean(row.enabled);
    const button = h('button', { class: `button ${enabled ? 'secondary' : 'ghost'}`, type: 'button', text: enabled ? 'Disable' : 'Enable' });
    button.addEventListener('click', () => toggleExtension(kind, row, button));
    details.append(h('div', { class: 'extension-row' },
      h('span', { text: row.name || row.id || 'Unnamed' }),
      h('small', { text: row.transport || row.runtime_badge || '' }),
      button,
    ));
  }
  return details;
}

async function toggleExtension(kind, row, button) {
  if (state.busy) return;
  state.busy = true;
  button.disabled = true;
  try {
    const enabled = !row.enabled;
    if (kind === 'tools') await api.toggleTool(row.id, enabled);
    else await api.toggleMcp(row.id, enabled);
    row.enabled = enabled;
    showNotice(`${row.name || row.id} ${enabled ? 'enabled' : 'disabled'}.`, 'success');
    await refreshDiagnostics();
  } catch (error) { showError(error); }
  finally { state.busy = false; button.disabled = false; }
}

function populatePackSelect() {
  const select = $('#pack-select');
  if (!select) return;
  clear(select);
  const packs = state.packs?.packs || [];
  for (const pack of packs) {
    const button = h('button', { type: 'button', dataset: { value: pack.engineId }, text: `${pack.engineId} | ${pack.activeVersion || 'no active version'}`, 'aria-pressed': 'false' });
    button.addEventListener('click', () => setSegmentValue(select, pack.engineId));
    select.append(button);
  }
  select.querySelectorAll('button').forEach((button) => { button.disabled = !packs.length; });
}

async function refreshDiagnostics() {
  if (state.diagnosticsBusy) return;
  state.diagnosticsBusy = true;
  try {
    const requests = {
      logs: api.getLogs(80), packs: api.getPacks(), bench: api.getBench(), tools: api.getTools(),
      mcps: api.getMcps(), skills: api.getSkills(), vision: api.getVisionConfig(),
    };
    const entries = Object.entries(requests);
    const results = await Promise.allSettled(entries.map(([, request]) => request));
    const panels = $('#diagnostics-panels');
    clear(panels);
    let firstError = null;
    results.forEach((result, index) => {
      const key = entries[index][0];
      if (result.status === 'fulfilled') {
        const value = result.value;
        if (key === 'logs') setText('#log-view', value?.text || state.engine?.log || 'No log output.');
        else if (key === 'tools') {
          state.tools = value;
          panels.append(extensionPanel('Modular tools', value?.tools || [], 'tools'));
        } else if (key === 'mcps') {
          state.mcps = value;
          panels.append(extensionPanel('MCP servers', value?.servers || [], 'mcps'));
        } else {
          if (key === 'packs') state.packs = value;
          panels.append(diagnosticPanel(key, value));
        }
      } else {
        if (!firstError) firstError = result.reason;
        panels.append(diagnosticPanel(key, result.reason?.message || String(result.reason)));
      }
    });
    if (state.packs) populatePackSelect();
    state.diagnosticsLoaded = true;
    if (firstError) showError(firstError);
  } finally { state.diagnosticsBusy = false; }
}

async function probePack() {
  const id = segmentValue('#pack-select');
  const pack = (state.packs?.packs || []).find((row) => row.engineId === id);
  if (!pack) { showNotice('Load engine packs before probing.', 'error'); return; }
  state.busy = true;
  try {
    const body = { engineId: pack.engineId };
    if (pack.activeVersion) body.version = pack.activeVersion;
    const result = await api.json('/api/engine/packs/probe', { method: 'POST', body });
    $('#diag-output').hidden = false;
    setText('#diag-output', JSON.stringify(result, null, 2));
  } catch (error) { showError(error); }
  finally { state.busy = false; }
}

async function runBench() {
  const binary = $('#bench-binary').value.trim();
  const model = $('#bench-model').value.trim() || state.selectedPath;
  const arch = $('#bench-arch').value.trim();
  if (!binary || !model) { showNotice('A benchmark needs binary and model paths.', 'error'); return; }
  state.busy = true;
  try {
    const body = { binary, model, series_turns: 3, prompt_tokens: 1024 };
    if (arch) body.model_arch = arch;
    const result = await api.json('/api/packs/bench', { method: 'POST', body, timeout: 300000 });
    $('#diag-output').hidden = false;
    setText('#diag-output', JSON.stringify(result, null, 2));
  } catch (error) { showError(error); }
  finally { state.busy = false; }
}

function showSettings(tab = 'essentials') {
  state.settingsTab = tab;
  $('#chat-view').hidden = false;
  $('#settings-view').hidden = false;
  $('#app').classList.add('settings-open');
  $('#essentials-panel').hidden = tab !== 'essentials';
  $('#advanced-panel').hidden = tab !== 'advanced';
  $('#tab-essentials').classList.toggle('active', tab === 'essentials');
  $('#tab-advanced').classList.toggle('active', tab === 'advanced');
  $('#tab-essentials').setAttribute('aria-selected', String(tab === 'essentials'));
  $('#tab-advanced').setAttribute('aria-selected', String(tab === 'advanced'));
  if (tab === 'advanced') {
    renderAdvancedFields();
    if (!state.diagnosticsLoaded) refreshDiagnostics();
  } else renderEssentials();
}

function showChat() {
  $('#settings-view').hidden = true;
  $('#chat-view').hidden = false;
  $('#app').classList.remove('settings-open');
  closeModelPopover();
}

function toggleSidebar(open) {
  state.sidebarOpen = open;
  $('#app').classList.toggle('sidebar-collapsed', !open);
  $('#sidebar-open')?.setAttribute('aria-label', open ? 'Hide sidebar' : 'Show sidebar');
}

function bindEvents() {
  $('#theme-toggle').addEventListener('click', () => applyTheme(state.theme === 'dark' ? 'light' : 'dark'));
  $('#sidebar-collapse').addEventListener('click', () => toggleSidebar(false));
  $('#sidebar-open').addEventListener('click', () => toggleSidebar(true));
  $('#new-chat').addEventListener('click', requestNewChat);
  $('#session-search').addEventListener('input', renderSessions);
  $('#model-select').addEventListener('click', () => {
    if ($('#model-popover')?.hidden) openModelPopover();
    else closeModelPopover();
  });
  $('#model-search')?.addEventListener('input', renderModelList);
  document.addEventListener('click', (event) => {
    if (!event.target.closest('.model-picker')) closeModelPopover();
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') closeModelPopover();
  });
  $('#engine-toggle').addEventListener('click', toggleEngine);
  $('#settings-open').addEventListener('click', () => showSettings('essentials'));
  $('#settings-close').addEventListener('click', showChat);
  $('#tab-essentials').addEventListener('click', () => showSettings('essentials'));
  $('#tab-advanced').addEventListener('click', () => showSettings('advanced'));
  $('#composer').addEventListener('submit', sendMessage);
  $('#prompt').addEventListener('input', autoGrowPrompt);
  $('#prompt').addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); sendMessage(event); }
  });
  $('#stop-button').addEventListener('click', stopGeneration);
  $('#attach-button').addEventListener('click', () => $('#attachment-input').click());
  $('#attachment-input').addEventListener('change', stageAttachments);
  bindSegmented('#context-preset', selectContext);
  $('#expand-context').addEventListener('click', requestExpand);
  bindSegmented('#kv-preset', saveKvPreset);
  bindSegmented('#ram-preset', () => { renderRam(); if (segmentValue('#ram-preset') !== 'manual') saveRam(); });
  $('#ram-slider').addEventListener('input', renderRam);
  $('#ram-apply').addEventListener('click', saveRam);
  bindSegmented('#thinking-select', saveThinking);
  bindSegmented('#vision-mode', (value) => saveProfileValue('vision_mode', value));
  $('#read-pictures').addEventListener('change', (event) => saveUiValue('readPictures', event.target.checked));
  $('#no-mmproj').addEventListener('change', (event) => saveProfileValue('no_mmproj_offload', event.target.checked));
  bindSegmented('#response-preset', saveResponsePreset);
  $('#sampling-toggle').addEventListener('click', () => {
    const controls = $('#sampling-controls');
    controls.hidden = !controls.hidden;
    $('#sampling-toggle').setAttribute('aria-expanded', String(!controls.hidden));
    $('#sampling-toggle').textContent = controls.hidden ? 'Show sampling controls' : 'Hide sampling controls';
  });
  bindSamplers();
  $('#advanced-panel').addEventListener('change', (event) => {
    const control = event.target.closest('[data-wire]');
    if (control) saveAdvancedControl(control);
  });
  $('#advanced-panel').addEventListener('click', (event) => {
    const button = event.target.closest('button[data-value]');
    const control = button?.closest('[data-wire][data-kind="select"]');
    if (!control) return;
    setSegmentValue(control, button.dataset.value);
    saveAdvancedControl(control);
  });
  document.addEventListener('input', (event) => {
    if (event.target.matches('input[type="range"]')) updateRangeFill(event.target);
  });
  $('#add-custom').addEventListener('click', () => { state.customRows.push({ flag: '', value: '' }); state.customDirty = true; renderCustomArgs(); });
  $('#save-custom').addEventListener('click', saveCustomArgs);
  $('#refresh-diagnostics').addEventListener('click', refreshDiagnostics);
  $('#probe-pack').addEventListener('click', probePack);
  $('#bench-pack').addEventListener('click', runBench);
  $('#token-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    const token = $('#token-input').value.trim();
    if (!token) { showTokenError('Enter a boot token to connect.'); return; }
    setAuthToken(token);
    clearTimeout(state.pollTimer);
    state.pollStopped = false;
    showTokenError('');
    const result = await refreshAll();
    if (result?.authFailed) {
      state.pollStopped = true;
      showTokenError('The daemon rejected this token. Check it and try again.');
      return;
    }
    closeTokenDialog();
    if (!result?.v1Unauthorized) showNotice('Connected to UnStrata. Polling resumed.', 'success');
    schedulePoll(0);
  });
  $('#token-input').addEventListener('input', () => showTokenError(''));
  $('#clear-token').addEventListener('click', () => { clearAuthToken(); $('#token-input').value = ''; showTokenError('Saved token cleared. Host hooks remain available.'); });
  $('#token-cancel').addEventListener('click', closeTokenDialog);
  $('#disconnect-token')?.addEventListener('click', () => {
    clearAuthToken();
    state.pollStopped = true;
    clearTimeout(state.pollTimer);
    openTokenDialog();
  });
  $('#token-dialog').addEventListener('close', () => $('#token-dialog').classList.remove('token-dialog-open'));
  window.addEventListener('unstrata:auth', (event) => {
    state.pollStopped = true;
    clearTimeout(state.pollTimer);
    const authError = new Error(`HTTP ${event.detail?.status || 403} ${event.detail?.path || ''}: authentication required`);
    authError.status = event.detail?.status || 403;
    authError.path = event.detail?.path || '';
    authError.raw = event.detail?.raw || '';
    showError(authError, { auth: true });
  });
  window.addEventListener('unstrata:v1-auth', (event) => {
    state.pollStopped = true;
    clearTimeout(state.pollTimer);
    const authError = new Error(`HTTP ${event.detail?.status || 403} ${event.detail?.path || ''}: V1 authentication required`);
    authError.status = event.detail?.status || 403;
    authError.path = event.detail?.path || '';
    authError.raw = event.detail?.raw || '';
    showError(authError);
  });
}

async function init() {
  let theme = document.documentElement.dataset.theme || '';
  if (theme !== 'light' && theme !== 'dark') {
    try { theme = localStorage.getItem('unstrata.theme') || 'dark'; } catch { theme = 'dark'; }
  }
  applyTheme(theme);
  $('#mock-badge').hidden = !mockMode;
  $('#bench-model').value = state.selectedPath || '';
  bindEvents();
  await loadKatex();
  document.querySelectorAll('input[type="range"]').forEach(updateRangeFill);
  autoGrowPrompt();
  await refreshAll();
  $('#bench-model').value = state.selectedPath || '';
  if (!mockMode) schedulePoll();
  setInterval(() => {
    const lp = state.engine?.autoLadder?.phase;
    if (state.phase === 'Loading' || (lp && lp !== 'idle')) renderHeader();
  }, 1000);
}

init().catch((error) => showError(error));
export { richContent };
