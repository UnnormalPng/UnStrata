/* Production adapters for the pure W2.2 guards.
 * Chat supplies a small window bridge so this module never imports native-chat (which would create
 * a cycle); Models and the API panel use the same bridge and the same transaction. */

import { api } from './api-client.js';
import { confirmTuningModal } from './modal.js';
import { getActiveModelOfRecord, setActiveModelSource, setEngineBackend, setEngineEndpoint, setEngineModel, launchCfg, setLaunchCfg } from './state.js';
import {
  createCloudPrivacyGuard,
  normalizeModelRecord,
  requestModelSwitch,
} from './model-safety.js';

export const chatPrivacyGuard = createCloudPrivacyGuard((prompt) => confirmTuningModal(prompt));

function bridge() {
  return typeof window !== 'undefined' && window.unstrataChatSwitchBridge
    ? window.unstrataChatSwitchBridge
    : {};
}

/* Best-effort restoration after a commit/reload error.  Cancel never calls this function. */
export async function rollbackPreviousModel(previous) {
  const record = normalizeModelRecord(previous);
  if (record.kind === 'external') {
    await api.post('/api/engine/backend', {
      backend: 'external',
      externalEndpoint: record.provider,
      modelId: record.id,
    });
  } else if (record.path) {
    await api.post('/api/engine/config', { set: { model_path: record.path } });
  }
  setEngineBackend(record.kind === 'external' ? 'external' : 'embedded');
  setEngineEndpoint(record.provider || '');
  setEngineModel(record.id || '');
  if (record.kind === 'local' && record.path) setLaunchCfg({ ...(launchCfg || {}), modelPath: record.path });
  setActiveModelSource('switch', record);
}

export async function requestChatModelSwitch(options = {}) {
  const chat = bridge();
  const previous = normalizeModelRecord(options.previous || getActiveModelOfRecord());
  const target = normalizeModelRecord(options.target);
  const persistModel = async (record) => {
    if (chat.persist) {
      const saved = await chat.persist();
      if (saved === false) throw new Error('the current chat could not be persisted');
    }
    return options.persistModel ? options.persistModel(record) : true;
  };
  return requestModelSwitch({
    ...options,
    previous,
    target,
    snapshot: options.snapshot || (chat.snapshot ? chat.snapshot() : {}),
    sessionKey: options.sessionKey || (chat.sessionKey ? chat.sessionKey() : 'current'),
    streaming: options.streaming !== undefined ? options.streaming : (chat.streaming ? chat.streaming() : false),
    queueDepth: options.queueDepth !== undefined ? options.queueDepth : (chat.queueDepth ? chat.queueDepth() : 0),
    contextTokens: options.contextTokens !== undefined ? options.contextTokens : (chat.contextTokens ? chat.contextTokens() : 0),
    confirm: options.confirm || ((prompt) => confirmTuningModal(prompt)),
    privacyGuard: options.privacyGuard || chatPrivacyGuard,
    stopAndClear: options.stopAndClear || chat.stopAndClear,
    persistModel,
    rollback: options.rollback || rollbackPreviousModel,
    restoreUI: options.restoreUI || (chat.restoreUI ? chat.restoreUI : () => {}),
    onCommitted: options.onCommitted || (async (record) => {
      setActiveModelSource('switch', record);
      if (chat.committed) await chat.committed(record);
    }),
  });
}
