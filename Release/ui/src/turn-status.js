/* One live turn status surface. The controller exists only while a turn is active. */
let current = null;

const TEXT = (node, value) => {
  const next = String(value || '');
  if (node && node.textContent !== next) node.textContent = next;
};

const seconds = (ms) => `${(Math.max(0, ms) / 1000).toFixed(1)}s`;

function cleanName(name) {
  const clean = String(name || '').replace(/[^A-Za-z0-9_-]/g, '').slice(0, 80);
  return clean || 'unknown';
}

function cleanTarget(name, args) {
  let value = args;
  if (typeof value === 'string') {
    try { value = JSON.parse(value || '{}'); } catch { return 'arguments unavailable'; }
  }
  if (!value || typeof value !== 'object' || Array.isArray(value)) return 'arguments unavailable';
  for (const key of ['path', 'file', 'file_path']) {
    const raw = String(value[key] || '').trim();
    if (!raw) continue;
    if (/key|token|secret|password|credential/i.test(raw)) return 'sensitive file';
    const base = raw.replace(/\\/g, '/').split('/').pop() || 'file';
    const clean = base.replace(/[^A-Za-z0-9._ -]/g, '').slice(0, 100) || 'file';
    const start = Number(value.start_line) || 0;
    const end = Number(value.end_line) || 0;
    const range = start && end >= start ? `:${start}-${end}` : start ? `:${start}` : '';
    return `${clean}${range}`;
  }
  const command = String(value.command || value.cmd || '').trim();
  if (command) {
    const verb = command.split(/\s+/)[0].toLowerCase();
    const allowed = ['git', 'cargo', 'node', 'npm', 'python', 'python3', 'powershell', 'pwsh', 'dir', 'ls', 'cat', 'type', 'test'];
    return allowed.includes(verb) ? `command: ${verb}` : 'command';
  }
  if (['query', 'pattern', 'q', 'regex'].some((key) => value[key] !== undefined)) return 'search';
  if (value.url || value.uri) return 'web request';
  return cleanName(name) === 'unknown' ? 'target unavailable' : 'target unavailable';
}

function toolPhase(name, target) {
  const tool = cleanName(name).toLowerCase();
  if (/read|outline|skill/.test(tool)) return `Reading ${target}`;
  if (/edit|write|patch|apply/.test(tool)) return `Editing ${target}`;
  if (/search|grep|find|web/.test(tool)) return `Searching ${target}`;
  return `Running ${cleanName(name)}`;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function destroyTurnStatus() {
  if (!current) return;
  const old = current;
  current = null;
  if (old.timer) clearInterval(old.timer);
  old.timer = 0;
  old.active = false;
  window.removeEventListener('hashchange', old.onRoute);
  old.stop.removeEventListener('click', old.onStopClick);
  old.root.remove();
}

function paint(controller) {
  if (!controller.active || !controller.root.isConnected) return;
  TEXT(controller.phase, controller.phaseText);
  TEXT(controller.step, `step ${seconds(Date.now() - controller.stepAt)}`);
  TEXT(controller.turn, `turn ${seconds(Date.now() - controller.startedAt)}`);
  const speed = Number(controller.speed) || 0;
  TEXT(controller.speedNode, speed > 0 ? `${speed.toFixed(1)} tok/s` : '');
  const speedHidden = speed <= 0;
  if (controller.speedNode.hidden !== speedHidden) controller.speedNode.hidden = speedHidden;
  if (controller.root.dataset.phase !== controller.phaseText) controller.root.dataset.phase = controller.phaseText;
}

function setPhase(controller, phrase) {
  if (!controller.active) return;
  if (controller.phaseText !== phrase) {
    controller.phaseText = phrase;
    controller.stepAt = Date.now();
  }
  paint(controller);
}

function finishTurnStatus() {
  const controller = current;
  if (!controller) return;
  current = null;
  if (controller.timer) clearInterval(controller.timer);
  controller.timer = 0;
  controller.active = false;
  window.removeEventListener('hashchange', controller.onRoute);
  controller.stop.removeEventListener('click', controller.onStopClick);
  controller.root.remove();
}

function beginTurnStatus(onStop) {
  destroyTurnStatus();
  const host = document.querySelector('.composerwrap');
  if (!host) return null;
  const root = element('div', 'unstrata-turn-hud');
  root.hidden = true;
  root.setAttribute('role', 'status');
  root.setAttribute('aria-live', 'polite');
  root.dataset.testid = 'turn-status-hud';
  const phase = element('span', 'unstrata-turn-hud__phase', 'Reading context');
  phase.dataset.testid = 'turn-status-phase';
  const step = element('span', 'unstrata-turn-hud__step');
  const turn = element('span', 'unstrata-turn-hud__turn');
  const speed = element('span', 'unstrata-turn-hud__speed');
  speed.hidden = true;
  const stop = element('button', 'st-btn xs unstrata-turn-hud__stop', 'Stop');
  stop.type = 'button';
  stop.setAttribute('aria-label', 'Stop the active turn');
  stop.dataset.testid = 'turn-status-stop';
  root.append(phase, step, turn, speed, stop);
  host.insertBefore(root, host.firstChild);
  const controller = {
    root, phase, step, turn, speedNode: speed, stop,
    active: true, timer: 0, startedAt: Date.now(), stepAt: Date.now(),
    phaseText: 'Reading context', speed: 0, steps: [], onStop: onStop,
    onRoute: null, onStopClick: null,
  };
  controller.onRoute = () => destroyTurnStatus();
  controller.onStopClick = () => {
    if (!current || !current.active) return;
    const active = current;
    if (typeof active.onStop === 'function') active.onStop();
    finishTurnStatus({ type: 'aborted', durationMs: Date.now() - active.startedAt });
  };
  window.addEventListener('hashchange', controller.onRoute);
  stop.addEventListener('click', controller.onStopClick);
  current = controller;
  root.hidden = false;
  controller.timer = window.setInterval(() => paint(controller), 250);
  paint(controller);
  return controller;
}

function findStep(controller, name, target) {
  for (let i = controller.steps.length - 1; i >= 0; i -= 1) {
    const step = controller.steps[i];
    if (!step.finished && step.name === cleanName(name) && (!target || step.target === target)) return step;
  }
  return null;
}

function toolCallStarted(name, args) {
  const controller = current;
  if (!controller || !controller.active) return;
  const clean = cleanName(name);
  const target = cleanTarget(name, args);
  let step = findStep(controller, clean, target);
  if (!step) {
    step = { name: clean, target, state: 'called', ok: null, durationMs: 0 };
    controller.steps.push(step);
  }
  step.state = 'running';
  setPhase(controller, toolPhase(clean, target));
}

function toolCallFinished(name, args, result, ok, durationMs) {
  const controller = current;
  if (!controller || !controller.active) return;
  const clean = cleanName(name);
  const target = cleanTarget(name, args);
  const step = findStep(controller, clean, target) || { name: clean, target, state: 'called' };
  if (!controller.steps.includes(step)) controller.steps.push(step);
  step.state = 'finished';
  step.finished = true;
  step.ok = ok !== false && !(result && typeof result === 'object' && (result.error || result.ok === false));
  step.durationMs = Math.max(0, Number(durationMs) || 0);
  step.summary = step.ok ? 'completed' : 'failed';
}

function setTurnStatusSpeed(value) {
  if (!current || !current.active) return;
  const speed = Number(value) || 0;
  if (current.speed === speed) return;
  current.speed = speed;
  paint(current);
}

function consumeTurnStatusFrame(frame) {
  const controller = current;
  if (!controller || !controller.active || !frame || typeof frame !== 'object') return;
  const kind = String(frame.type || '');
  if (kind === 'done' && frame.stopped !== true && frame.finish_reason === 'tool_calls') {
    setPhase(controller, 'Reading context');
    return;
  }
  if (kind === 'prefill' || kind === 'start' || frame.prefill === true) { setPhase(controller, 'Reading context'); return; }
  if (kind === 'thinking' || kind === 'reasoning') { setPhase(controller, 'Thinking'); return; }
  if (kind === 'generating' || kind === 'delta') { setPhase(controller, 'Generating'); return; }
  if (kind === 'tool_call') {
    const name = cleanName(frame.name);
    const target = String(frame.target || cleanTarget(name, frame.arguments || {}));
    let step = findStep(controller, name, target);
    if (!step) {
      step = { name, target, state: 'called', ok: null, durationMs: 0 };
      controller.steps.push(step);
    }
    setPhase(controller, toolPhase(name, target));
    return;
  }
  if (kind === 'tool_running') {
    const name = cleanName(frame.name);
    const target = String(frame.target || 'target unavailable');
    let step = findStep(controller, name, target);
    if (!step) {
      step = { name, target, state: 'called', ok: null, durationMs: 0 };
      controller.steps.push(step);
    }
    step.state = 'running';
    setPhase(controller, toolPhase(name, target));
    return;
  }
  if (kind === 'tool_result') {
    const name = cleanName(frame.name);
    const step = findStep(controller, name, String(frame.target || ''));
    if (step) {
      step.state = 'finished';
      step.finished = true;
      step.ok = frame.ok !== false;
      step.durationMs = Number(frame.durationMs) || 0;
      step.summary = String(frame.summary || (step.ok ? 'completed' : 'failed')).slice(0, 120);
    }
    return;
  }
  if (kind === 'done' || kind === 'aborted' || kind === 'error' || frame.stop === true || (kind === 'done' && frame.stopped === true)) {
    finishTurnStatus(frame);
    return;
  }
  const choice = frame.choices && frame.choices[0] && frame.choices[0].delta;
  if (choice && choice.reasoning_content) setPhase(controller, 'Thinking');
  else if (choice && choice.content) setPhase(controller, 'Generating');
  else if (frame.reasoning || frame.thinking) setPhase(controller, 'Thinking');
  else if (frame.content) setPhase(controller, 'Generating');
}

export { beginTurnStatus, consumeTurnStatusFrame, destroyTurnStatus, finishTurnStatus, setTurnStatusSpeed, toolCallStarted, toolCallFinished };
