/* Pure model/privacy guards for W2.2.
 *
 * This module deliberately has no DOM, transport, or state imports.  The UI supplies snapshots and
 * confirmation callbacks; offline tests can supply the same callbacks without opening a window.
 * A model record describes the NEXT turn.  It is not a claim that a historical chat is resident.
 */

const text = (value) => value === null || value === undefined ? '' : String(value).trim();
const list = (value) => Array.isArray(value) ? value : (value === null || value === undefined ? [] : [value]);
const finite = (value) => {
  const n = Number(value);
  return Number.isFinite(n) && n > 0 ? n : 0;
};

export function normalizeModelRecord(record = {}) {
  const source = record && typeof record === 'object' ? record : {};
  const kind = source.kind === 'external' ? 'external' : 'local';
  const path = text(source.path || source.modelPath).trim();
  const id = text(source.id || source.model || path).trim();
  return {
    kind,
    id,
    label: text(source.label || source.name || id || (kind === 'external' ? 'External provider' : 'No model selected')).trim(),
    path,
    provider: text(source.provider || source.endpoint).trim(),
    contextLength: finite(source.contextLength ?? source.ctx_size ?? source.calcContext),
    source: text(source.source || 'unknown').trim(),
  };
}

export function externalTargetKey(target) {
  const record = normalizeModelRecord(target);
  return `external:${record.provider}|${record.id}`;
}

function safeProvider(value) {
  const raw = text(value).trim();
  if (!raw) return 'not named';
  try {
    const url = new URL(raw);
    url.username = '';
    url.password = '';
    url.search = '';
    url.hash = '';
    return url.toString().replace(/\/$/, '');
  } catch {
    return raw.replace(/([?&](?:api_?key|token|secret|key)=)[^&\s]*/gi, '$1[redacted]');
  }
}

export function externalTargetDescription(target) {
  const record = normalizeModelRecord(target);
  const model = record.id || 'provider default';
  return `${record.label || model} — provider/URL: ${safeProvider(record.provider)} — model: ${model}`;
}

function itemLabel(value) {
  if (value && typeof value === 'object') return text(value.label || value.name || value.path || value.ref || value.id);
  return text(value);
}

/* Return the exact local items which could cross the wire, plus a stable signature for consent
 * scoping.  Empty snapshots intentionally produce required:false and signature:'none'. */
export function assessCloudPrivacyRisk(snapshot = {}) {
  const input = snapshot && typeof snapshot === 'object' ? snapshot : {};
  const items = [];
  const seen = new Set();
  const add = (kind, value) => {
    const label = itemLabel(value).trim();
    if (!label) return;
    const key = `${kind}:${label}`;
    if (seen.has(key)) return;
    seen.add(key);
    items.push({ kind, label });
  };

  for (const value of [...list(input.attachments), ...list(input.composerAttachments), ...list(input.composerFiles), ...list(input.attachedFiles)]) add('attachment', value);
  for (const value of [...list(input.images), ...list(input.composerImages), ...list(input.attachedImages)]) add('image', value);
  for (const value of [...list(input.sessionAttachments), ...list(input.sessionFiles)]) add('attachment', value);
  for (const value of [...list(input.sessionImages)]) add('image', value);
  for (const value of list(input.attachedWorkspaces)) add('workspace', value);
  if (input.workspaceAttached) add('workspace', input.workspaceAttached === true ? 'Attached workspace/project root' : input.workspaceAttached);
  for (const value of [input.workspaceRoot, input.projectRoot]) if (text(value).trim()) add('workspace', `Active workspace root: ${text(value).trim()}`);
  if (input.includeNotes === true) add('notes', 'Include notes is enabled');
  for (const value of [...list(input.notes), ...list(input.localNotes)]) add('note', value);
  for (const value of [...list(input.mentions), ...list(input.localFiles)]) add('mention', value);

  const messages = list(input.sessionMessages);
  for (const raw of messages) {
    const message = raw && typeof raw === 'object' ? raw : {};
    for (const value of list(message.attachments)) add('attachment', value);
    for (const value of list(message.images)) add('image', value);
    for (const value of list(message.mentions)) add('mention', value);
    for (const value of list(message.notes)) add('note', value);
    const structured = typeof message.modelKind === 'string' && message.modelKind !== '';
    const content = message.content;
    if (Array.isArray(content)) {
      for (const part of content) {
        if (part && typeof part === 'object' && part.type === 'image_url') add('image', part.name || 'image');
        if (part && typeof part === 'object' && part.type === 'file') add('attachment', part);
      }
    } else if (!structured && typeof content === 'string') {
      if (/Attached(?:\s+path)?\s+|ATTACHED|\[Attached context\]/i.test(content)) add('attachment', 'path-backed attachment marker');
      const mention = /(^|\s)@([A-Za-z0-9_][A-Za-z0-9_./\\:-]*)/g;
      let match;
      while ((match = mention.exec(content))) add('mention', `@${match[2]}`);
    }
  }

  const localHistory = input.localHistory === true || input.localEngineHistory === true
    || messages.some((raw) => raw && typeof raw === 'object' && raw.modelKind === 'local')
    || (input.sessionModelKind === 'local' && messages.length > 0);
  if (localHistory) add('history', 'Existing local-engine chat history');

  items.sort((a, b) => `${a.kind}:${a.label}`.localeCompare(`${b.kind}:${b.label}`));
  const required = items.length > 0;
  return {
    required,
    risk: required,
    hasLocalContext: required,
    items,
    signature: items.length ? JSON.stringify(items) : 'none',
    localHistory,
  };
}

export function cloudAcknowledgmentKey(sessionKey, target, risk) {
  return JSON.stringify({
    sessionKey: text(sessionKey) || 'draft',
    target: externalTargetKey(target),
    context: risk.signature,
  });
}

export function privacyPrompt(target, risk) {
  const lines = risk.items.map((item) => `- ${item.kind}: ${item.label}`);
  return `Local context would be sent to ${externalTargetDescription(target)}.\n${lines.join('\n')}\nCancel sends nothing and changes no model or saved selection.`;
}

/* Consent is deliberately scoped to session + exact external target + exact context signature.
 * A new file, note, workspace, target, or session therefore fails closed and asks again. */
export function createCloudPrivacyGuard(confirmHandler = async () => false) {
  const confirm = typeof confirmHandler === 'function'
    ? confirmHandler
    : (confirmHandler && (confirmHandler.confirm || confirmHandler.handler)) || (async () => false);
  const acknowledged = new Map();
  const authorize = async (options = {}, targetArgument, snapshotArgument) => {
    const config = typeof options === 'string'
      ? { sessionKey: options, target: targetArgument, snapshot: snapshotArgument }
      : (options && typeof options === 'object' ? options : {});
    const { sessionKey = 'draft', target, snapshot = {} } = config;
    const record = normalizeModelRecord(target);
    const risk = assessCloudPrivacyRisk(snapshot);
    if (record.kind !== 'external' || !risk.required) return { allowed: true, risk };
    const key = cloudAcknowledgmentKey(sessionKey, record, risk);
    if (acknowledged.has(key)) return { allowed: true, risk, acknowledged: true };
    let confirmed = false;
    try {
      confirmed = await confirm({
        title: 'Allow local context to an external model?',
        note: privacyPrompt(record, risk),
        confirmLabel: 'Allow context',
      });
    } catch {
      confirmed = false;
    }
    if (confirmed !== true) return { allowed: false, reason: 'cancelled', risk };
    acknowledged.set(key, { sessionKey: text(sessionKey) || 'draft', target: record, signature: risk.signature });
    return { allowed: true, risk, acknowledged: false };
  };
  return {
    authorize,
    reset(sessionKey = null) {
      if (sessionKey === null) acknowledged.clear();
      else for (const [key, value] of acknowledged) if (value.sessionKey === text(sessionKey)) acknowledged.delete(key);
    },
    remap(from, to) {
      const oldKey = text(from) || 'draft';
      const newKey = text(to) || 'draft';
      if (oldKey === newKey) return;
      for (const [key, value] of [...acknowledged]) {
        if (value.sessionKey !== oldKey) continue;
        acknowledged.delete(key);
        const next = { ...value, sessionKey: newKey };
        acknowledged.set(cloudAcknowledgmentKey(newKey, value.target, { signature: value.signature }), next);
      }
    },
  };
}

export function contextOverflowIssue(target, footprint) {
  const record = normalizeModelRecord(target);
  const context = record.contextLength;
  const used = finite(footprint);
  if (!context || !used || context >= used) return '';
  return `Target ${record.label || record.id || 'model'} has a known context window of ${context} tokens, smaller than the active session footprint of ${used} tokens. Cancel to keep the current model.`;
}

export let switchInFlight = false;
let switchWaiters = [];

export function isSwitchInFlight() { return switchInFlight === true; }
export function waitForSwitchIdle() {
  if (!switchInFlight) return Promise.resolve();
  return new Promise((resolve) => switchWaiters.push(resolve));
}
function releaseSwitch() {
  switchInFlight = false;
  const waiting = switchWaiters;
  switchWaiters = [];
  for (const resolve of waiting) resolve();
}

/* One transaction for every model entrypoint.  Confirmations are collected before stop/clear,
 * persistence, or engine mutation.  Cancel therefore leaves the stream, queue, config, and UI intact. */
export async function requestModelSwitch(options = {}) {
  const target = normalizeModelRecord(options.target);
  const previous = normalizeModelRecord(options.previous || {});
  const restoreUI = options.restoreUI || (() => {});
  if (switchInFlight) {
    try { await restoreUI(previous); } catch { /* best effort */ }
    return { ok: false, reason: 'in-flight' };
  }
  const confirm = options.confirm || (async () => false);
  const privacyGuard = options.privacyGuard || createCloudPrivacyGuard(confirm);
  const cancel = async (reason) => {
    try { await restoreUI(previous); } catch { /* UI restoration is best effort */ }
    return { ok: false, reason };
  };
  if (target.kind === 'local' && !target.id && !target.path) return cancel('invalid-target');
  switchInFlight = true;
  let commitStarted = false;
  try {
    const streaming = options.streaming === true;
    const queueDepth = Math.max(0, Number(options.queueDepth) || 0);
    let stopApproved = false;
    if (streaming || queueDepth > 0) {
      const approved = await confirm({
        title: 'Stop the active turn before switching?',
        note: `${streaming ? 'A response is streaming. ' : ''}${queueDepth ? `${queueDepth} follow-up message(s) are queued. ` : ''}Continuing stops and clears that work; Cancel keeps the stream, queue, and current model intact.`,
        confirmLabel: 'Stop and clear queue',
      });
      if (!approved) return await cancel('cancelled-active-work');
      stopApproved = true;
    }

    if (target.kind === 'external' && (!previous.kind || previous.kind !== 'external' || externalTargetKey(previous) !== externalTargetKey(target))) {
      const decision = await privacyGuard.authorize({
        sessionKey: options.sessionKey || 'current',
        target,
        snapshot: options.snapshot || {},
      });
      if (!decision.allowed) return await cancel(decision.reason || 'privacy-cancelled');
    }

    const overflow = contextOverflowIssue(target, options.contextTokens || 0);
    if (overflow) {
      const approved = await confirm({
        title: 'Target context window is too small?',
        note: overflow,
        confirmLabel: 'Switch anyway',
      });
      if (!approved) return await cancel('context-overflow-cancelled');
    }

    if (options.confirmCommit !== false) {
      const approved = await confirm({
        title: 'Switch active model?',
        note: options.commitNote || `Switch from ${previous.label || previous.id || 'no selected model'} to ${target.label || target.id || 'the requested model'}. The selection is written only after every guard passes.`,
        confirmLabel: 'Switch model',
      });
      if (!approved) return await cancel('cancelled-commit');
    }

    /* stop/clear is a commit action, not a guard-side effect: a later Cancel above leaves it untouched. */
    if (stopApproved && options.stopAndClear) await options.stopAndClear();
    commitStarted = true;
    const persisted = await (options.persistModel || (async () => true))(target);
    if (persisted === false || (persisted && persisted.ok === false)) throw new Error('the model selection could not be persisted');
    const committed = await (options.commit || (async () => true))(target);
    if (committed === false || (committed && committed.ok === false)) throw new Error('the engine/model switch was refused');
    if (options.onCommitted) await options.onCommitted(target, { persisted, committed });
    return { ok: true, target };
  } catch (error) {
    if (commitStarted && options.rollback) {
      try { await options.rollback(previous, target); } catch { /* fail closed: UI still returns to previous */ }
    }
    try { await restoreUI(previous); } catch { /* best effort */ }
    return { ok: false, reason: 'error', error: text(error && error.message ? error.message : error) || 'switch failed' };
  } finally {
    releaseSwitch();
  }
}
