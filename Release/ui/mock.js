/* Offline preview adapter. Every payload mirrors a verified response shape;
 * these are sample values, never live hardware measurements. */

const clone = (value) => JSON.parse(JSON.stringify(value));
const wait = (ms, signal) => new Promise((resolve, reject) => {
  if (signal?.aborted) {
    reject(Object.assign(new Error('aborted'), { name: 'AbortError' }));
    return;
  }
  const timer = setTimeout(resolve, ms);
  signal?.addEventListener('abort', () => {
    clearTimeout(timer);
    reject(Object.assign(new Error('aborted'), { name: 'AbortError' }));
  }, { once: true });
});

const expertIds = [
  'ctx.length', 'ctx.kvMode', 'mem.mode', 'mem.expertCache', 'mem.mmap', 'mem.lock',
  'perf.draft', 'perf.draftDepth', 'perf.batch', 'perf.threads', 'perf.flashAttn',
  'sample.temp', 'sample.topP', 'sample.topK', 'sample.repeat', 'sample.seed',
  'server.host', 'server.port', 'server.parallel', 'server.queue', 'server.timeout',
];

function expertRows() {
  return expertIds.map((id, index) => ({
    id,
    label: id,
    recommended: index % 3 === 0,
    value: id === 'ctx.length' ? '32k' : id === 'mem.mmap' ? true : id === 'mem.lock' ? false : 'auto',
  }));
}

export class MockApi {
  constructor() {
    this.models = {
      status: 'ok', loaded: false, current: '',
      disk: { freeGb: 184.2, totalGb: 237.5, usedGb: 53.3, modelsDir: 'C:\\UnStrataV2.1\\Release\\models' },
      variants: [
        {
          id: 'qwen4-35b', absPath: 'C:\\UnStrataV2.1\\Release\\models\\qwen4-35b.gguf',
          arch: 'qwen4', family: 'Qwen4 35B', bytes: 21474836480, diskGb: 20.0,
          contextMax: 1048576, error: null,
          kv: { known: true, kvBytesPerToken: 128, kvFormat: 'q4_0', kvFullGiB: 120.5, kvLayers: 80, kvPinnedGiB: 24.0, kvResidentGiB: 4.0, ropeScale: 1, tokensFull: 1048576 },
        },
        {
          id: 'qwen3-14b', absPath: 'C:\\UnStrataV2.1\\Release\\models\\qwen3-14b.gguf',
          arch: 'qwen3', family: 'Qwen3 14B', bytes: 9663676416, diskGb: 9.0,
          contextMax: 131072, error: null,
          kv: { known: true, kvBytesPerToken: 64, kvFormat: 'q4_0', kvFullGiB: 8.0, kvLayers: 48, kvPinnedGiB: 2.0, kvResidentGiB: 1.0, ropeScale: 1, tokensFull: 131072 },
        },
      ],
    };
    this.engine = {
      status: 'Stopped', lifecycle: 'Stopped', running: false, weightsLoaded: false,
      model_id: '', port: 8080, pid: 0, note: 'Press Start to load a local model.',
      log: 'UnStrata engine is stopped.\n',
      plan: { ready: true, freeRamMb: 24576, totalRamGiB: 64, osReserveGiB: 4, physicalCores: 12, logicalThreads: 24, model: '', engine: 'llama-server' },
      beginner: { contextLength: '32k', goal: 'balanced', useCoding: true },
      state: { phase: 'Stopped', value: 'stopped', loading: false, generating: false, weightsLoaded: false, note: '', states: [] },
      expert: expertRows(),
    };
    this.loaded = [];
    this.monitor = {
      engineStatus: 'Stopped', decodeTpsMean: null,
      cache: { requests: 0, requestsReused: 0 },
      context: { ladder: [8192, 32768], maxTokens: 32768, residentTokens: 32768, ropeScale: 1, trainedContextTokens: 1048576, usedTokens: 0 },
      hardware: {
        accelerator: { name: 'Mock GPU', backend: 'mock', vendor: 'Offline', kind: 'gpu', unified: false },
        budget: { totalGiB: 16, freeGiB: 12.5, osReserveGiB: 1.5, expertBudgetGiB: 8, kvCacheGiB: 4, requiredFreeGiB: 2 },
      },
    };
    this.config = {
      ready: true, config: 'C:\\UnStrataV2.1\\Release\\data\\engine_config.json', engineMode: 'mock',
      ctxSize: 32768, maxContext: 32768, maxContextCeiling: 1048576,
      contextLadder: [8192, 32768, 65536, 131072, 204800, 262144, 393216, 524288, 1048576],
      kv: 'q4_0', cacheTypeK: 'q4_0', cacheTypeV: 'q4_0', kvFormats: ['q4_0', 'q8_0', 'fp16'],
      kvResident: 32768, modelPath: this.models.variants[0].absPath,
      nGpuLayers: -1, nCpuMoe: 0, moeCacheMiB: 8192, moeCacheCpuShare: 0.25,
      threads: 8, batchSize: 4096, ubatchSize: 2048, threadsBatch: 4, flashAttn: 'auto',
      loadMode: 'auto', lazyMode: 'auto', fit: 'auto', specMode: 'off', specDraftNMax: 4,
      specDraftPMin: 0.1, extraArgs: [], customArgs: [], args: ['--max-context', '32768'],
      sampling: { temperature: 0.7, top_p: 0.95, top_k: 60, min_p: 0.05 },
      noMmprojOffload: false, autoStart: true, autoLoad: true, lazyLoad: false,
    };
    this.run = { thinking: 'off', temperature: 0.7, minP: 0.05, topK: 60, topP: 0.95, repeatPenalty: 1, presencePenalty: 0, output: 8192 };
    this.ui = { readPictures: true, computerUseMode: 'save_work' };
    this.profiles = {};
    this.sessions = [{
      id: 'chat-welcome', title: 'Welcome to UnStrata', updatedAt: new Date().toISOString(),
      messages: 1, category: null, pinned: false, customTitle: '', model: this.models.variants[0].absPath, tokenCount: 24,
    }];
    this.documents = {
      'chat-welcome': {
        header: { id: 'chat-welcome', title: 'Welcome to UnStrata' }, meta: {},
        messages: [
          { role: 'user', content: 'Welcome to the offline preview.' },
          { role: 'assistant', content: 'Choose a model, press Start, or open Settings to inspect the controls.' },
        ],
      },
    };
    this.packs = {
      ok: true, storage: 'C:\\UnStrataV2.1\\Release\\data\\engines',
      packs: [{ engineId: 'llama-cpp', kind: 'llama-server', available: true, installed: true, channel: 'stable', activeVersion: '13727', pinnedVersion: '', versions: [{ version: '13727', channel: 'stable' }], capabilities: { flash_attn: true, mmproj: true } }],
    };
    this.bench = { ok: true, schemaVersion: 1, records: [], diskRestore: {} };
    this.tools = { ok: true, tools: [{ id: 'read_file', name: 'Read file', enabled: true, runtime_badge: 'Native CLI', note: 'Offline sample' }], rejected: [], root: 'C:\\UnStrataV2.1\\Release\\tools' };
    this.mcps = { ok: true, servers: [{ id: 'local-docs', name: 'Local documents', transport: 'http', enabled: true, state: 'installed' }] };
    this.skills = { skills: [{ id: 'review', name: 'review', description: 'Review a change carefully.', enabled: true, triggers: ['review'] }] };
    this.vision = { ok: true, providers: [], note: 'Offline sample; no credentials stored.' };
    this.timer = null;
    this.stopRequested = false;
  }

  getEngine() { return Promise.resolve(clone(this.engine)); }
  getModels() { return Promise.resolve(clone(this.models)); }
  getLoadedModels() { return Promise.resolve({ data: this.loaded.map((id) => ({ id })) }); }
  getMonitor() { return Promise.resolve(clone(this.monitor)); }
  getHardware() { return Promise.resolve(clone(this.monitor.hardware)); }
  getConfig() { return Promise.resolve(clone(this.config)); }
  getRunSettings() { return Promise.resolve(clone(this.run)); }
  getUiSettings() { return Promise.resolve(clone(this.ui)); }
  getSessions() { return Promise.resolve({ sessions: clone(this.sessions), directory: 'C:\\UnStrataV2.1\\Release\\data\\sessions' }); }
  getSession(id) {
    const row = this.sessions.find((item) => item.id === id);
    const document = this.documents[id] || { header: { id, title: row?.title || 'Untitled chat' }, meta: {}, messages: [] };
    return Promise.resolve(clone(document));
  }
  getLogs() { return Promise.resolve({ source: 'runtime', lines: ['UnStrata offline preview', 'engine: stopped'], text: 'UnStrata offline preview\nengine: stopped\n', engineStatus: 'Stopped' }); }
  getPacks() { return Promise.resolve(clone(this.packs)); }
  getBench() { return Promise.resolve(clone(this.bench)); }
  getTools() { return Promise.resolve(clone(this.tools)); }
  getMcps() { return Promise.resolve(clone(this.mcps)); }
  getSkills() { return Promise.resolve(clone(this.skills)); }
  getVisionConfig() { return Promise.resolve(clone(this.vision)); }
  toggleTool(id, enabled) {
    const row = this.tools.tools.find((item) => item.id === id);
    if (row) row.enabled = enabled;
    return Promise.resolve({ ok: true, id, enabled });
  }
  toggleMcp(id, enabled) {
    const row = this.mcps.servers.find((item) => item.id === id);
    if (row) row.enabled = enabled;
    return Promise.resolve({ ok: true, id, enabled });
  }

  startEngine(model) {
    clearTimeout(this.timer);
    this.loaded = [];
    this.engine = { ...this.engine, status: 'Starting', lifecycle: 'Starting', running: false, weightsLoaded: false, model_id: '', note: 'Loading weights…', state: { ...this.engine.state, phase: 'Starting', loading: true } };
    this.monitor.engineStatus = 'Starting';
    this.timer = setTimeout(() => this.finishStart(model), 900);
    return Promise.resolve({ status: 'Starting', running: false });
  }

  finishStart(model) {
    const path = model || this.models.variants[0].absPath;
    this.loaded = [path];
    this.models.loaded = true;
    this.models.current = path;
    this.engine = { ...this.engine, status: 'Ready', lifecycle: 'Ready', running: true, weightsLoaded: true, model_id: path, pid: 4242, note: 'Ready', state: { ...this.engine.state, phase: 'Ready', loading: false, weightsLoaded: true } };
    this.monitor.engineStatus = 'Ready';
    this.monitor.decodeTpsMean = 52.4;
    this.monitor.context.usedTokens = 12000;
  }

  stopEngine() {
    clearTimeout(this.timer);
    this.loaded = [];
    this.models.loaded = false;
    this.models.current = '';
    this.engine = { ...this.engine, status: 'Stopped', lifecycle: 'Stopped', running: false, weightsLoaded: false, model_id: '', pid: 0, note: 'Stopped', state: { ...this.engine.state, phase: 'Stopped', loading: false, generating: false, weightsLoaded: false } };
    this.monitor.engineStatus = 'Stopped';
    this.monitor.decodeTpsMean = null;
    return Promise.resolve({ status: 'Stopped', running: false });
  }

  resetEngine() { return this.startEngine(this.config.modelPath || this.models.variants[0].absPath); }
  shutdown() { return Promise.resolve({ ok: true }); }

  saveLaunch(set) {
    const viewKeys = {
      ctx_size: 'ctxSize', n_gpu_layers: 'nGpuLayers', n_cpu_moe: 'nCpuMoe',
      moe_cache_mib: 'moeCacheMiB', moe_cache_cpu_share: 'moeCacheCpuShare',
      threads: 'threads', flash_attn: 'flashAttn', ubatch_size: 'ubatchSize',
      batch_size: 'batchSize', threads_batch: 'threadsBatch', load_mode: 'loadMode',
      lazy_mode: 'lazyMode', spec_mode: 'specMode', spec_draft_n_max: 'specDraftNMax',
      spec_draft_p_min: 'specDraftPMin', kvResident: 'kvResident', fit: 'fit',
    };
    for (const [key, value] of Object.entries(set || {})) {
      if (viewKeys[key]) this.config[viewKeys[key]] = value;
      if (key === 'ctx_size') {
        this.config.ctxSize = value;
        this.config.maxContext = value;
        this.monitor.context.maxTokens = value;
        this.monitor.context.ladder = this.config.contextLadder.filter((rung) => rung <= value);
      }
      if (key === 'kv') {
        this.config.kv = value;
        const pair = value === 'q8_0' || value === 'int8' ? ['q8_0', 'q8_0'] : value === 'f16' || value === 'fp16' ? ['f16', 'f16'] : value === 'k8v4' ? ['q8_0', 'q4_0'] : ['q4_0', 'q4_0'];
        [this.config.cacheTypeK, this.config.cacheTypeV] = pair;
      }
      if (key === 'cache_type_k') this.config.cacheTypeK = value;
      if (key === 'cache_type_v') this.config.cacheTypeV = value;
      if (key === 'customArgs') this.config.customArgs = clone(value);
      if (key === 'extra_args') this.config.extraArgs = clone(value);
      if (key === 'dropArgs') {
        const dropped = new Set(value);
        const isFlag = (t) => typeof t === 'string' && (t.startsWith('--') || (t.length > 1 && t.startsWith('-') && /[A-Za-z]/.test(t[1])));
        const strip = (list) => {
          const out = [];
          for (let i = 0; i < (list || []).length; i += 1) {
            const tok = list[i];
            const name = typeof tok === 'string' ? tok.split('=')[0] : tok;
            if (dropped.has(name)) {
              if (typeof tok === 'string' && !tok.includes('=') && i + 1 < list.length && !isFlag(list[i + 1])) i += 1;
              continue;
            }
            out.push(tok);
          }
          return out;
        };
        this.config.args = strip(this.config.args);
        this.config.extraArgs = strip(this.config.extraArgs);
      }
    }
    return Promise.resolve(clone(this.config));
  }

  saveProfile(model, set) {
    this.profiles[model] = { ...(this.profiles[model] || {}), ...clone(set) };
    return Promise.resolve({ ok: true, model, profile: clone(this.profiles[model]) });
  }
  getModelProfile(model) { return Promise.resolve({ ok: true, model, profile: clone(this.profiles[model] || {}), engineId: 'auto', pinnedVersion: '' }); }
  saveRunSettings(patch) { this.run = { ...this.run, ...clone(patch) }; return Promise.resolve(clone(this.run)); }
  saveUiSettings(patch) { this.ui = { ...this.ui, ...clone(patch) }; return Promise.resolve({ ok: true, ui: clone(this.ui) }); }

  saveSession(session) {
    if (!session.messages?.length) return Promise.resolve({ ok: false, written: false, note: 'Nothing to save' });
    const row = { id: session.id, title: session.title || 'Untitled chat', updatedAt: new Date().toISOString(), messages: session.messages.length, model: session.model || '', tokenCount: session.messages.length * 12, category: null, pinned: false, customTitle: '' };
    this.documents[session.id] = { header: { id: session.id, title: row.title }, meta: {}, messages: clone(session.messages) };
    const index = this.sessions.findIndex((item) => item.id === row.id);
    if (index >= 0) this.sessions[index] = row; else this.sessions.unshift(row);
    return Promise.resolve({ ok: true, written: true });
  }

  stopChat() {
    this.stopRequested = true;
    return Promise.resolve({ stopped: true, streaming: false, engineCancelled: 0, epoch: 1 });
  }

  async stageAttachment(file) {
    return { ok: true, path: `C:\\Temp\\unstrata-${file.name}`, name: file.name, size: file.size, kind: 'file', evictedOverQuota: false };
  }

  async chatStream({ messages }, handlers = {}) {
    const signal = handlers.signal;
    this.stopRequested = false;
    try {
      await wait(180, signal);
      handlers.onReasoning?.('I’ll keep the answer concise and separate the reasoning from the result.');
      await wait(140, signal);
      handlers.onContent?.('Here is a calm, offline preview response. ');
      await wait(140, signal);
      handlers.onContent?.('The live adapter uses the same semantic events.');
      handlers.onToolCall?.([{ index: 0, id: 'call_preview', type: 'function', function: { name: 'read_file', arguments: '{"path":"' } }]);
      await wait(120, signal);
      handlers.onToolCall?.([{ index: 0, function: { arguments: 'notes.txt"}' } }]);
      await wait(120, signal);
      handlers.onContent?.(' A structured tool call is shown as a card; this preview does not execute it.');
      return { stopped: this.stopRequested, finishReason: 'stop', tokensOut: 48, durationMs: 724 };
    } catch (error) {
      if (error?.name === 'AbortError') return { stopped: true, finishReason: null };
      throw error;
    }
  }
}
