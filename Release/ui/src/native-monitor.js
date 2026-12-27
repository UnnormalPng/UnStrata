/* native-monitor.js - Stage 3A: the Monitor screen - tiles, charts, logs, storage, diagnostics and the tasks column. Split out of native.js without behavior changes. */

import { api } from './api-client.js';
import { arr, obj, str } from './state.js';
import { currentRoute } from './native.js';
import { ONE, el, finite, kTokens, plate, screenHead, sprite, svgNode } from './native-frame.js';
import { frameStats, offFrame, onFrame, setPanelHz } from './pacing.js';
import { speedNumbers } from './monitor.js';
import { uiPref, writeUiPref } from './prefs.js';

/* The Monitor carries one view: the Detailed screen this release has always carried - the machine
   census, the storage card, the throughput curve, the request table, the diagnostics and the live
   logs. The old Overview half (one model-state card, four mini tiles, a context bar) was a second
   window on the very same answer; it is gone, and with it the Overview / Detailed switch. */

function monitorMarkup() {
  const body = el('div', 'main__body', { 'data-screen': 'monitor', hidden: 'true' });
  /* The screen says what it is on one line, the way the reference draws it: the name of the screen, and
     beside it the phase the host is in and how long it has been up. The host's own sentence belongs to
     that pill as its tooltip rather than as a second band under the head, because the four cards under it
     already say in their own words what the phase means. */
  const head = screenHead('System Monitor');
  const status = el('div', 'monitor-status', { role: 'status', 'aria-label': 'Engine status' });
  status.append(el('span', 'monitor-status__phase', { text: 'Stopped' }));
  status.append(el('span', 'monitor-status__uptime xs muted', { text: 'no engine raised on this port' }));
  /* Stage 4B: one honest line about WHERE the engine lives and which port it answers on - the
     resolved paths the host reports, printed once. The old screen carried a stale backend-file
     sentence and a hardcoded development path from an earlier build; the host's own fields are
     the whole story now, and the port is named exactly once, here. */
  status.append(el('span', 'monitor-status__place xs muted', { text: '' }));
  head.append(status);
  body.append(head);

  const stack = el('div', 'monitor-stack monitor-detailed');

  /* Four glass KPI cards. ./src/monitor.js reads the same /api/monitor answer for the composer line and
     exports the rate calculator, so the tiles and that line can never disagree about a number. */
  const kpis = el('div', 'monitor-kpis', { role: 'group', 'aria-label': 'Engine and hardware readings', 'data-testid': 'monitor-kpis' });
  kpis.append(kpiMarkup('decode', 'DECODE SPEED', 'gauge', true));
  kpis.append(kpiMarkup('prefill', 'PREFILL SPEED', 'memory', true));
  /* The two memory cards are bars, not numbers alone: a reading of 12 GiB means nothing without the
     ceiling it is measured against, so the bar shows the share of the total the host reported. */
  kpis.append(kpiMarkup('ram', 'SYSTEM RAM', 'memory', false, true));
  kpis.append(kpiMarkup('vram', 'GPU VRAM', 'gpu', false, true));
  stack.append(kpis);

  /* Part 4 of the Stage 6H list: the reference monitor carries a dozen live tiles and this screen carried
     four. Every tile below names the door its number came from, and a tile whose sensor never answered
     says so in words rather than painting a zero that reads as a measurement. Nothing here asks the host
     for a field it does not already answer. */
  const tiles = el('div', 'monitor-tiles', { role: 'group', 'aria-label': 'Machine census' });
  for (const [key, label] of MONITOR_TILES) tiles.append(tileMarkup(key, label));
  /* The Storage & Disk Speed card fills the empty gap in the machine-census grid above the Throughput
     History: a census of the fixed drives with their free space, and an unbuffered read benchmark that
     runs only when a person presses the button for one drive. The fastest measured drive is marked as
     the recommendation for large weights. It is not part of the two-second poll - the census is fetched
     once when this screen opens, so the writability probe never runs on every drive every tick. */
  const storage = el('section', 'monitor-storage', { 'aria-label': 'Storage and disk speed', 'data-testid': 'monitor-storage' });
  storage.append(el('h3', 'monitor-sec__title', { text: 'Storage & Disk Speed' }));
  const storageTable = el('table', 'monitor-storage__table');
  const storageHead = el('tr', '', {}, [
    'Drive', 'Free', 'Status', '',
  ].map((label) => el('th', 'xs muted', { scope: 'col', text: label.toUpperCase() })));
  storageTable.append(el('thead', '', {}, [storageHead]));
  storageTable.append(el('tbody', 'monitor-storage__body'));
  storage.append(storageTable);
  storage.append(el('p', 'monitor-storage__note xs muted', { text: 'Unbuffered sequential read of a 32 MiB temp file. The fastest drive is recommended for large weights.' }));
  tiles.append(storage);
  stack.append(tiles);

  /* The two middle plates are one row: the curve needs room to breathe, and the arc reads beside it while
     there is width for both. On a narrow screen the row collapses to a column rather than squeezing the
     curve into a sliver. */
  const mid = el('div', 'monitor-mid');
  const throughput = el('section', 'monitor-panel', { 'data-panel': 'throughput', 'aria-label': 'Throughput history', 'data-testid': 'monitor-throughput' });
  const throughputHead = el('div', 'monitor-sec__head');
  throughputHead.append(el('h3', 'monitor-sec__title', { text: 'Throughput History' }));
  throughputHead.append(chartGearMenu());
  throughput.append(throughputHead);
  /* The panel carries no sentence about itself: the axis of the drawing names the scale and the line under
     it says what the poller has, which is the same information in the form the reference draws. */
  throughput.append(chartMarkup());
  mid.append(throughput);

  const pipeline = el('section', 'monitor-panel', { 'data-panel': 'context', 'aria-label': 'Context and pipeline' });
  pipeline.append(el('h3', 'monitor-sec__title', { text: 'Context & Pipeline' }));
  const row = el('div', 'monitor-pipeline');
  row.append(arcMarkup());
  const tasks = el('div', 'monitor-tasks');
  tasks.append(el('div', 'monitor-tasks__head xs muted', { text: 'Tasks on this host' }));
  tasks.append(el('div', 'monitor-tasks__body', { role: 'list', 'aria-label': 'Tasks on this host' }));
  row.append(tasks);
  pipeline.append(row);
  /* The expert cache counter, painted under the arc: how many of the model's experts the engine says
     are sitting in VRAM right now. A dense model has no expert cache and the line says so; a stopped
     engine has no cache and says that too. The numbers are the engine's own INFO lines. */
  pipeline.append(el('div', 'monitor-experts xs muted', { text: 'expert cache: no engine on this port' }));
  mid.append(pipeline);
  stack.append(mid);

  /* One row per finished request, newest first, exactly as the engine's history answers them. The last
     column is the request's own VRAM hit rate: of the experts this request's routing looked up, the
     share the cache served from VRAM, plus the share that crossed PCIe. The two numbers are the
     worker's own per-request accounting, not a chart average. */
  const requestsPlate = el('section', 'monitor-panel', { 'data-panel': 'requests', 'aria-label': 'Recent requests' });
  requestsPlate.append(el('h3', 'monitor-sec__title', { text: 'Recent Requests' }));
  const table = el('table', 'monitor-req');
  const reqHead = el('tr', '', {}, [
    'Time', 'Prompt', 'Generated', 'Decode', 'Duration', 'VRAM hit rate',
  ].map((label) => el('th', 'xs muted', { scope: 'col', text: label.toUpperCase() })));
  table.append(el('thead', '', {}, [reqHead]));
  table.append(el('tbody', 'monitor-req__body'));
  requestsPlate.append(table);
  stack.append(requestsPlate);

  const logs = el('section', 'monitor-panel', { 'data-panel': 'logs', 'aria-label': 'Live worker logs', 'data-testid': 'monitor-logs' });
  logs.append(el('h3', 'monitor-sec__title', { text: 'Live Worker Logs' }));
  logs.append(logFilterMarkup());
  logs.append(el('pre', 'monitor-logs__body', { 'aria-label': 'Recent log lines' }));
  stack.append(logs);

  /* Environment & Hardware Diagnostics: the read-only census the bug report is built from - the PCIe
     link, the SMBIOS memory channels (no admin rights), the binary preflight with one-click bootstrap,
     the WebView2 Evergreen version, and the sysmem-fallback guidance. It is fetched once when the screen
     opens, not on the two-second poll, so the firmware table is not re-read every tick. */
  const diagnostics = el('section', 'monitor-panel', { 'data-panel': 'diagnostics', 'aria-label': 'Environment and hardware diagnostics' });
  diagnostics.append(el('h3', 'monitor-sec__title', { text: 'Environment & Hardware Diagnostics' }));
  diagnostics.append(el('div', 'monitor-diagnostics__body', { role: 'status' }));
  diagnostics.append(el('div', 'monitor-diagnostics__actions'));
  stack.append(diagnostics);
  body.append(stack);
  return body;
}

/* One glass KPI card: a caption, the reading, the sentence that says where it came from, and - for the
   decode tile - a sparkline of the same samples the history panel draws. A memory card carries a bar
   instead of a sparkline: the share of the ceiling the host named, painted from `--fill`. *//* The machine census under the four KPI cards. Each tile is three lines: what it measures, the reading,
   and the door or sensor the reading came from. A tile never invents a number - when the host answered
   nothing for that field the value line says `None` and the source line says why. */
const MONITOR_TILES = [
  ['adapter', 'GPU'],
  ['vramfree', 'VRAM FREE'],
  ['gpupower', 'GPU POWER'],
  ['gputemp', 'GPU TEMP'],
  ['display', 'DISPLAY'],
  ['processor', 'PROCESSOR'],
  ['cpuload', 'CPU LOAD'],
  ['commit', 'COMMIT HEADROOM'],
  ['totals', 'SINCE START'],
];
function tileMarkup(key, label) {
  const tile = el('div', 'monitor-tile', { 'data-tile': key, 'data-measured': 'false', 'aria-label': label });
  tile.append(el('span', 'monitor-tile__label xs muted', { text: label }));
  tile.append(el('span', 'monitor-tile__value', { text: 'None' }));
  tile.append(el('span', 'monitor-tile__source xs muted', { text: 'waiting for the host' }));
  return tile;
}
/* A tile paints only when its text actually changed, so a two-second poll that moves nothing writes
   nothing to the DOM on a window this host rasterizes on the processor. */
const tilePaint = new Map();
function writeTile(key, value, source) {
  const tile = document.querySelector(`.monitor-tile[data-tile="${key}"]`);
  if (!tile) return;
  const text = String(value || 'None');
  const from = String(source || '');
  const stamp = `${text}|${from}`;
  const valueEl = tile.querySelector('.monitor-tile__value');
  const sourceEl = tile.querySelector('.monitor-tile__source');
  const shownFrom = from || 'no source named';
  if (tilePaint.get(key) === stamp && valueEl.textContent === text && sourceEl.textContent === shownFrom) return;
  tilePaint.set(key, stamp);
  tile.dataset.measured = text === 'None' ? 'false' : 'true';
  if (valueEl.textContent !== text) valueEl.textContent = text;
  if (sourceEl.textContent !== shownFrom) sourceEl.textContent = shownFrom;
}

function kpiMarkup(key, label, icon, withSpark, withBar) {
  const card = el('div', 'monitor-kpi', { 'data-kpi': key, 'data-measured': 'false', 'aria-label': label });
  const head = el('div', 'monitor-kpi__head');
  head.append(sprite(`i-${icon}`, 15));
  head.append(el('span', 'monitor-kpi__label', { text: label }));
  card.append(head);
  card.append(el('div', 'monitor-kpi__value', { text: 'None' }));
  card.append(el('div', 'monitor-kpi__sub xs muted', { text: 'waiting for the host' }));
  if (withBar) {
    const bar = el('div', 'monitor-kpi__bar', { role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100' });
    bar.append(el('span', 'monitor-kpi__bar__fill'));
    card.append(bar);
  }
  if (withSpark) {
    const spark = el('div', 'monitor-kpi__spark');
    const svg = svgNode('svg', { class: 'monitor-kpi__spark__svg', viewBox: '0 0 120 34', preserveAspectRatio: 'none', 'aria-hidden': 'true' });
    svg.append(svgNode('path', { class: 'monitor-kpi__spark__line', d: '', 'vector-effect': 'non-scaling-stroke' }));
    spark.append(svg);
    spark.append(el('span', 'monitor-kpi__spark__note xs muted', { text: 'no samples yet' }));
    card.append(spark);
  }
  return card;
}

/* ---------- the chart gear menu (Unsloth's chart settings, this release's own) ----------
   Three asks, one menu: smoothing (the monotone curve or the plain polyline), the series the chart
   draws (decode / prefill), and the time window the curve spans. The state is one object on the
   host's preference file (`chartOptions`), so a second window or a restart reopens the chart with
   the person's own view. Every control is a real button with a direct listener - the census
   attributes each one, and the menu opens with a gear press, never a hover. */
const CHART_DEFAULTS = { smooth: true, window: 60, series: { decode: true, prefill: true } };

function chartOptions() {
  const stored = uiPref('chartOptions', null);
  if (!stored || typeof stored !== 'object') return { ...CHART_DEFAULTS, series: { ...CHART_DEFAULTS.series } };
  const series = stored.series && typeof stored.series === 'object' ? stored.series : {};
  return {
    smooth: stored.smooth !== false,
    window: finite(stored.window, 60),
    series: {
      decode: series.decode !== false,
      prefill: series.prefill !== false,
    },
  };
}

function writeChartOptions(patch) {
  const next = { ...chartOptions(), ...patch };
  if (patch.series) next.series = { ...chartOptions().series, ...patch.series };
  void writeUiPref('chartOptions', next);
  /* The repaint gate keys on the buffer version and the panel width; a menu press must force a
     repaint even when neither moved, so the gate is cleared here. */
  throughputGate = '';
}

/* The gear button and its menu. Built once with the chart; the menu is a hidden column under the
   title row, opened by the gear and closed by the same press or an outside click. */
function chartGearMenu() {
  const wrap = el('div', 'monitor-chart__gearwrap');
  const gear = el('button', 'monitor-chart__gear', { type: 'button', 'aria-label': 'Chart settings', 'data-testid': 'monitor-chart-gear' });
  gear.append(sprite('i-settings', 14));
  const menu = el('div', 'monitor-chart__menu', { hidden: 'true', role: 'group', 'aria-label': 'Chart settings' });
  const opts = chartOptions();
  /* One row of pill toggles per ask: smoothing, the two series, the window. */
  const row = (labelText) => {
    const rowEl = el('div', 'monitor-chart__optrow');
    rowEl.append(el('span', 'monitor-chart__optlabel xs muted', { text: labelText }));
    return rowEl;
  };
  const pill = (parent, text, on, onPress, titleText) => {
    const b = el('button', 'monitor-chart__pill', { type: 'button', text });
    b.setAttribute('aria-pressed', String(on));
    if (titleText) b.title = titleText;
    b.addEventListener('click', () => onPress(b));
    parent.append(b);
    return b;
  };
  const smoothRow = row('Smoothing');
  pill(smoothRow, opts.smooth ? 'Smooth' : 'Raw', opts.smooth, (b) => {
    const next = b.getAttribute('aria-pressed') !== 'true';
    writeChartOptions({ smooth: next });
    b.textContent = next ? 'Smooth' : 'Raw';
    b.setAttribute('aria-pressed', String(next));
  }, 'Monotone cubic interpolation, or the plain polyline through the samples.');
  const seriesRow = row('Series');
  for (const key of ['decode', 'prefill']) {
    pill(seriesRow, key, opts.series[key], (b) => {
      const next = b.getAttribute('aria-pressed') !== 'true';
      const series = { ...chartOptions().series, [key]: next };
      writeChartOptions({ series });
      b.setAttribute('aria-pressed', String(next));
    }, `Show or hide the ${key} curve.`);
  }
  const windowRow = row('Window');
  for (const seconds of [15, 30, 60]) {
    pill(windowRow, `${seconds}s`, opts.window === seconds, (b) => {
      writeChartOptions({ window: seconds });
      for (const sib of windowRow.querySelectorAll('.monitor-chart__pill')) {
        sib.setAttribute('aria-pressed', String(sib === b));
      }
    }, 'How far back the curve spans.');
  }
  menu.append(smoothRow, seriesRow, windowRow);
  const setOpen = (open) => {
    menu.hidden = !open;
    gear.setAttribute('aria-expanded', String(open));
  };
  gear.setAttribute('aria-expanded', 'false');
  gear.addEventListener('click', () => setOpen(menu.hidden));
  document.addEventListener('click', (event) => {
    if (menu.hidden) return;
    if (menu.contains(event.target) || gear.contains(event.target)) return;
    setOpen(false);
  });
  wrap.append(gear, menu);
  return wrap;
}

/* The history chart. One svg, three paths: the soft fill under the decode curve, the decode curve, and
   the prefill curve beside it. The viewBox is the measured box, so the stroke never stretches. */
function chartMarkup() {
  const box = el('div', 'monitor-chart');
  /* The drawing names its own scale: three labels down its left edge, at the top of the plot, its middle
     and its baseline. ./src/native.js writes the numbers from the same peak the curve is scaled by, so a
     label can never disagree with the line it stands next to. */
  const axis = el('div', 'monitor-chart__axis xs muted', { 'aria-hidden': 'true' });
  axis.append(el('span', 'monitor-chart__tick', { text: '', 'data-tick': 'top' }));
  axis.append(el('span', 'monitor-chart__tick', { text: '', 'data-tick': 'mid' }));
  axis.append(el('span', 'monitor-chart__tick', { text: '0 tok/s', 'data-tick': 'base' }));
  box.append(axis);
  const svg = svgNode('svg', { class: 'monitor-chart__svg', viewBox: '0 0 640 150', 'aria-hidden': 'true', 'data-state': 'waiting' });
  const defs = svgNode('defs');
  const grad = svgNode('linearGradient', { id: 'st-throughput-fill', x1: '0', y1: '0', x2: '0', y2: '1' });
  const top = svgNode('stop', { offset: '0' });
  top.setAttribute('style', 'stop-color: var(--st-accent-tint); stop-opacity: 0.55');
  const bottom = svgNode('stop', { offset: '1' });
  bottom.setAttribute('style', 'stop-color: var(--st-accent-tint); stop-opacity: 0');
  grad.append(top, bottom);
  defs.append(grad);
  svg.append(defs);
  /* 8D: the plot carries its gridlines whether or not it has anything to draw yet. The reference draws
     the frame of the chart - a dotted line at the top of the scale, one at its middle, and a solid
     baseline - so a plate with no structure reads as a broken card rather than as an engine at rest.
     The lines sit under the curves, and the numbers beside them still come only from a real peak. */
  for (const [gy, base] of [[2, false], [75, false], [148, true]]) {
    svg.append(svgNode('line', {
      class: base ? 'monitor-chart__grid monitor-chart__grid--base' : 'monitor-chart__grid',
      x1: '0', y1: String(gy), x2: '640', y2: String(gy),
    }));
  }
  svg.append(svgNode('path', { class: 'monitor-chart__area', d: '', fill: 'url(#st-throughput-fill)' }));
  svg.append(svgNode('path', { class: 'monitor-chart__line monitor-chart__line--prefill', d: '' }));
  svg.append(svgNode('path', { class: 'monitor-chart__line', d: '' }));
  box.append(svg);
  box.append(el('div', 'monitor-chart__legend xs muted', { text: 'decode / prefill - waiting for samples' }));
  return box;
}

/* The context arc: one ring, one arc. `pathLength` is 100, so the fill is the percentage itself and no
   radius arithmetic can produce a NaN. */
function arcMarkup() {
  const plate = el('div', 'monitor-arc', { 'data-testid': 'monitor-context-arc' });
  const svg = svgNode('svg', { class: 'monitor-arc__svg', viewBox: '0 0 120 120', 'aria-hidden': 'true' });
  svg.append(svgNode('circle', { class: 'monitor-arc__track', cx: '60', cy: '60', r: '46', 'stroke-width': '8', fill: 'none' }));
  const arc = svgNode('circle', { class: 'monitor-arc__fill', cx: '60', cy: '60', r: '46', 'stroke-width': '8', fill: 'none', pathLength: '100', 'stroke-dasharray': '0 100', 'stroke-linecap': 'round', transform: 'rotate(-90 60 60)' });
  svg.append(arc);
  svg.append(svgNode('circle', { class: 'monitor-arc__pip', cx: '60', cy: '14', r: '3', fill: 'none' }));
  plate.append(svg);
  plate.append(el('div', 'monitor-arc__value', { text: '0%' }));
  plate.append(el('div', 'monitor-arc__sub xs muted', { text: 'no window raised' }));
  return plate;
}

/* The log filters are real filters over the lines the host sent: a line is classified by its own text,
   never by a category the interface invented. The reference names the four tabs All / Engine / Sandbox /
   Hooks, so those are the four chips. Engine lines are the worker and the llama process; Sandbox lines
   are the tools the sandbox ran (exec, shell, patch, file reads); Hooks lines are the load hooks and
   tool interceptors (before_load, after_load, hook, interceptor). Lines matching none are `system`: they
   are not given a chip, so they show under All only - the count never claims a line it did not read. */
const LOG_FILTERS = [
  { key: 'all', label: 'All' },
  { key: 'engine', label: 'Engine' },
  { key: 'sandbox', label: 'Sandbox' },
  { key: 'hooks', label: 'Hooks' },
];
let logFilter = 'all';

function logFilterMarkup() {
  const row = el('div', 'monitor-logfilters', { role: 'group', 'aria-label': 'Log filters' });
  for (const filter of LOG_FILTERS) {
    const pill = el('button', 'monitor-logfilter', { type: 'button', 'data-filter': filter.key, 'aria-pressed': filter.key === logFilter ? 'true' : 'false' });
    pill.append(el('span', 'monitor-logfilter__label', { text: filter.label }));
    pill.append(el('span', 'monitor-logfilter__count xs muted', { text: '0' }));
    pill.addEventListener('click', (event) => {
      event.preventDefault();
      logFilter = filter.key;
      for (const other of row.querySelectorAll('.monitor-logfilter')) {
        other.setAttribute('aria-pressed', other.dataset.filter === logFilter ? 'true' : 'false');
      }
      repaintLogs();
    });
    row.append(pill);
  }
  return row;
}

/* A line is classified by its own words. Load hooks and interceptors are named first, because a hook
   line that also names the engine still belongs under Hooks - the hook is what the line reports. Tool
   lines are the sandbox's work. Engine words catch the worker and llama. A line none of these describe
   is `system`, counted but chipless. */
function logKind(line) {
  const text = String(line).toLowerCase();
  if (/hook|interceptor|before_load|after_load/.test(text)) return 'hooks';
  if (/tool|exec|shell|apply_patch|grep|read_file|write_file|patch/.test(text)) return 'sandbox';
  if (/engine|worker|llama|decode|prefill|token|ctx|kv|model|weights|server|slot|arena/.test(text)) return 'engine';
  return 'system';
}

/* ---- the Monitor screen --------------------------------------------------- */

/* A KPI card carries one reading and the sentence that says where it came from. `None` is the honest
   answer when the host measured nothing; a dash would read as a number, and a remembered default would
   read as a measurement the host never made. A memory card also takes `fill`, the share of its ceiling,
   which the bar paints from `--fill` and the progressbar role publishes as a percentage. */
const kpiPaint = new Map();
function writeKpi(key, value, sub, fill) {
  const card = document.querySelector(`.monitor-kpi[data-kpi="${key}"]`);
  if (!card) return;
  const share = Number.isFinite(Number(fill)) ? Math.min(1, Math.max(0, Number(fill))) : 0;
  const stamp = `${value}|${sub}|${share.toFixed(4)}`;
  const valueEl = card.querySelector('.monitor-kpi__value');
  const subEl = card.querySelector('.monitor-kpi__sub');
  if (kpiPaint.get(key) === stamp && valueEl.textContent === value && subEl.textContent === sub) return;
  kpiPaint.set(key, stamp);
  if (valueEl.textContent !== value) valueEl.textContent = value;
  if (subEl.textContent !== sub) subEl.textContent = sub;
  card.dataset.measured = value === 'None' ? 'false' : 'true';
  const bar = card.querySelector('.monitor-kpi__bar');
  if (bar) {
    bar.style.setProperty('--fill', share.toFixed(4));
    bar.setAttribute('aria-valuenow', String(Math.round(share * 100)));
  }
}

/* ONE and kTokens live in ./native-frame.js, the one home every screen shares, and are
   re-exported below so the existing import sites keep reading them from this module. */

function uptimeText(ms) {
  const seconds = Math.floor(Number(ms) / 1000);
  if (!Number.isFinite(seconds) || seconds < 0) return '';
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  if (hours) return `${hours}h ${minutes}m`;
  if (minutes) return `${minutes}m ${seconds % 60}s`;
  return `${seconds}s`;
}

const round1 = (n) => String(Math.round(finite(n) * 10) / 10);

/* The ring buffer. `plate()` repaints only when the host's answer changed, so the sample is taken here,
   outside the plate, on every poller tick: a tick that measured 0 tok/s is still a tick, and a flat line
   at zero is a real measurement, not a gap. Samples older than the window fall off, and a tick that
   landed in the same millisecond as the last one (`dt <= 0`) is dropped so x never runs backwards. */
const HISTORY_WINDOW_MS = 60000;
const history = [];
let lastTickAt = 0;
/* Stage 9.7b: the version counter moves every time the buffer moves - a new sample, or a trim that
   drops an old one. The chart paints ride the frame heartbeat, and a frame between two samples
   carries the same buffer and the same box to draw: the gates turn sixty redraws a second into one
   repaint per sample, so a settled Monitor screen sits still node for node. */
let historyVersion = 0;
let throughputGate = '';
let sparklineGate = -1;

function trimHistory(now) {
  let trimmed = false;
  while (history.length && now - history[0].t > HISTORY_WINDOW_MS) { history.shift(); trimmed = true; }
  if (trimmed) historyVersion += 1;
}

function recordThroughput(monitor) {
  const now = Date.now();
  if (!lastTickAt) { lastTickAt = now; trimHistory(now); return; }
  if (now - lastTickAt <= 0) { trimHistory(now); return; }
  lastTickAt = now;
  const speed = speedNumbers(obj(monitor));
  // An unmeasured rate is stored as 0, not skipped: the engine decoded nothing during this tick, and
  // that is what the curve should show.
  history.push({ t: now, decode: finite(speed.decode, 0), prefill: finite(speed.prefill, 0) });
  historyVersion += 1;
  trimHistory(now);
}

/* The plain polyline: straight segments through the samples, the raw view the gear menu offers
   beside the smooth curve. Same contract as monotonePath - empty when there is nothing to draw. */
function polylinePath(xs, ys, baselineY) {
  const n = xs.length;
  if (n < 2) return '';
  const point = (x, y) => `${round1(x)} ${round1(y)}`;
  let d = `M ${point(xs[0], ys[0])}`;
  for (let i = 1; i < n; i++) d += ` L ${point(xs[i], ys[i])}`;
  if (Number.isFinite(baselineY)) {
    d += ` L ${round1(xs[n - 1])} ${round1(baselineY)} L ${round1(xs[0])} ${round1(baselineY)} Z`;
  }
  return d;
}

/* Monotone cubic interpolation (Fritsch-Carlson). A plain cubic through the samples can overshoot and
   draw a peak the engine never hit; this form zeroes a tangent at a turn and clamps the rest to three
   times the neighbouring slope, so the curve stays between its two neighbours. It returns '' when there
   is nothing to draw, so no NaN ever reaches `d`. */
function monotonePath(xs, ys, baselineY) {
  const n = xs.length;
  if (n < 2) return '';
  const dx = [];
  const slope = [];
  for (let i = 0; i < n - 1; i++) {
    const step = xs[i + 1] - xs[i];
    dx.push(step > 0 ? step : 1);
    slope.push((ys[i + 1] - ys[i]) / (step > 0 ? step : 1));
  }
  const tangent = new Array(n);
  tangent[0] = slope[0];
  tangent[n - 1] = slope[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (slope[i - 1] * slope[i] <= 0) { tangent[i] = 0; continue; }
    const left = dx[i - 1];
    const right = dx[i];
    tangent[i] = (3 * left * right * slope[i - 1] * slope[i]) / (right * slope[i - 1] + left * slope[i]);
  }
  for (let i = 0; i < n; i++) {
    const cap = 3 * Math.min(Math.abs(i > 0 ? slope[i - 1] : slope[0]), Math.abs(i < n - 1 ? slope[i] : slope[n - 2]));
    if (tangent[i] > cap) tangent[i] = cap;
    else if (tangent[i] < -cap) tangent[i] = -cap;
  }
  const point = (x, y) => `${round1(x)} ${round1(y)}`;
  let d = `M ${point(xs[0], ys[0])}`;
  for (let i = 0; i < n - 1; i++) {
    const step = dx[i];
    d += ` C ${point(xs[i] + step / 3, ys[i] + tangent[i] * step / 3)} ${point(xs[i + 1] - step / 3, ys[i + 1] - tangent[i + 1] * step / 3)} ${point(xs[i + 1], ys[i + 1])}`;
  }
  if (Number.isFinite(baselineY)) {
    d += ` L ${round1(xs[n - 1])} ${round1(baselineY)} L ${round1(xs[0])} ${round1(baselineY)} Z`;
  }
  return d;
}

/* The history panel. The viewBox is the measured box rather than a stretched one, so the stroke keeps
   its width; fewer than two samples draw a flat baseline instead of a curve nobody measured. */
function paintThroughput() {
  const svg = document.querySelector('.monitor-chart__svg');
  if (!svg) return;
  const legend = document.querySelector('.monitor-chart__legend');
  const width = Math.max(240, finite(svg.getBoundingClientRect().width, finite(svg.parentElement?.clientWidth, 640)));
  /* Stage 9.7b: the gate keys on the buffer's version and the panel's width, so a resize still
      repaints and a frame between two samples repaints nothing at all. The gear menu's own state
      rides the gate too (`chartGate`), so a smoothing, series or window press repaints even when
      the buffer has not moved. */
  const opts = chartOptions();
  const chartGate = `${opts.smooth}|${opts.window}|${opts.series.decode}|${opts.series.prefill}`;
  const gate = `${historyVersion}|${width}|${chartGate}`;
  if (throughputGate === gate) return;
  throughputGate = gate;
  const height = 150;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  const pad = { top: 12, bottom: 16, left: 12, right: 12 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const baseline = pad.top + innerH;
  const area = svg.querySelector('.monitor-chart__area');
  const line = svg.querySelector('.monitor-chart__line:not(.monitor-chart__line--prefill)');
  const prefill = svg.querySelector('.monitor-chart__line--prefill');
  // A buffer of zeros is a record of an idle engine, not a measurement. The panel stays in its waiting
  // state, exactly like the cards above it, instead of claiming a rate the engine never produced.
  /* The window ask: the buffer always holds the full minute, but the person may ask the curve to
     span only the last 15 or 30 seconds. The drawn slice is the buffer's tail inside that span. */
  const nowT = history.length ? history[history.length - 1].t : Date.now();
  const cutT = nowT - Math.max(1, finite(opts.window, 60)) * 1000;
  const drawn = history.filter((sample) => sample.t >= cutT);
  let peak = 0;
  for (const sample of drawn) peak = Math.max(peak, sample.decode, sample.prefill);
  const measured = peak > 0;
  svg.dataset.state = drawn.length >= 2 && measured ? 'live' : 'waiting';
  /* The three labels down the left edge carry the same peak the curve is scaled by, so the axis and the
     line can never disagree. With nothing measured there is no scale to name, and they stay quiet. */
  const tick = (name, text) => {
    const cell = svg.parentElement ? svg.parentElement.querySelector(`.monitor-chart__tick[data-tick="${name}"]`) : null;
    if (cell && cell.textContent !== text) cell.textContent = text;
  };
  if (measured) { tick('top', `${round1(peak)} tok/s`); tick('mid', `${round1(peak / 2)} tok/s`); }
  else { tick('top', ''); tick('mid', ''); }
  tick('base', '0 tok/s');
  if (drawn.length < 2 || !measured) {
    // One sample or none, or nothing measured: a flat line on the axis is the truth. An empty `d` on
    // the fill keeps the gradient from painting a plate over an empty panel.
    const flat = `M ${round1(pad.left)} ${round1(baseline)} L ${round1(width - pad.right)} ${round1(baseline)}`;
    area.setAttribute('d', '');
    prefill.setAttribute('d', '');
    line.setAttribute('d', flat);
    if (legend) {
      legend.textContent = drawn.length
        ? `${drawn.length} samples / engine idle - two measured samples draw a curve`
        : 'waiting for the poller';
    }
    return;
  }
  const first = drawn[0].t;
  const span = Math.max(1, drawn[drawn.length - 1].t - first);
  const scale = peak;
  const xs = drawn.map((sample) => pad.left + ((sample.t - first) / span) * innerW);
  const decodeY = drawn.map((sample) => baseline - (sample.decode / scale) * innerH);
  const prefillY = drawn.map((sample) => baseline - (sample.prefill / scale) * innerH);
  /* The curve builder follows the gear menu: the smooth ask is the monotone interpolation, the raw
     ask is the plain polyline through the samples - the same points, the honest edges. */
  const curve = opts.smooth ? monotonePath : polylinePath;
  /* The series asks hide a line by emptying its path; the fill belongs to decode alone. */
  area.setAttribute('d', opts.series.decode ? curve(xs, decodeY, baseline) : '');
  line.setAttribute('d', opts.series.decode ? curve(xs, decodeY, null) : '');
  prefill.setAttribute('d', opts.series.prefill ? curve(xs, prefillY, null) : '');
  if (legend) {
    legend.textContent = `decode ${round1(drawn[drawn.length - 1].decode)} tok/s / peak ${round1(scale)} tok/s over ${Math.round(span / 1000)}s / ${drawn.length} samples`;
  }
}

/* The two speed cards' sparklines come from the same buffer the panel draws: the decode curve under
   DECODE SPEED, the prefill curve under PREFILL SPEED, each scaled by its own measured peak - the
   reference sheet carries both squiggles, and one history already holds both series. A buffer of
   zeros is an idle engine: the card says so in words and draws nothing. */
function paintSparkline() {
  /* Stage 9.7b: the same gate as the panel - the sparklines live in a fixed 120-unit coordinate
     space, so the buffer's version is the only thing that can change what they draw. */
  if (sparklineGate === historyVersion) return;
  sparklineGate = historyVersion;
  for (const key of ['decode', 'prefill']) {
    const card = document.querySelector(`.monitor-kpi[data-kpi="${key}"]`);
    if (!card) continue;
    const path = card.querySelector('.monitor-kpi__spark__line');
    const note = card.querySelector('.monitor-kpi__spark__note');
    if (!path) continue;
    if (history.length < 2) {
      path.setAttribute('d', '');
      if (note) note.textContent = history.length ? '1 sample' : 'no samples yet';
      continue;
    }
    const first = history[0].t;
    const span = Math.max(1, history[history.length - 1].t - first);
    let peak = 0;
    for (const sample of history) peak = Math.max(peak, sample[key]);
    if (peak <= 0) {
      path.setAttribute('d', '');
      if (note) note.textContent = `${history.length} samples / engine idle`;
      continue;
    }
    const scale = peak;
    const xs = history.map((sample) => ((sample.t - first) / span) * 120);
    const ys = history.map((sample) => 32 - (sample[key] / scale) * 28);
    path.setAttribute('d', monotonePath(xs, ys, null));
    if (note) note.textContent = `${history.length} samples / ${Math.round(span / 1000)}s`;
  }
}

/* The context ring: `pathLength` is 100, so the arc is the percentage itself and no radius arithmetic
   can hand a NaN to the renderer. A window nobody raised reads 0% with the reason beside it: the
   lifecycle word when a service is up but holds no weights, the bare "no engine" line only when
   nothing was ever raised on the port. */
function paintContextArc(context, word) {
  const svg = document.querySelector('.monitor-arc__svg');
  if (!svg) return;
  const fill = svg.querySelector('.monitor-arc__fill');
  const value = document.querySelector('.monitor-arc__value');
  const sub = document.querySelector('.monitor-arc__sub');
  const max = finite(context.maxTokens, 0);
  const used = Math.max(0, finite(context.usedTokens, 0));
  const pct = max > 0 ? Math.min(100, Math.round((used / max) * 100)) : 0;
  if (fill) fill.setAttribute('stroke-dasharray', `${pct} 100`);
  svg.dataset.state = max > 0 ? 'live' : 'waiting';
  const nextValue = `${pct}%`;
  if (value && value.textContent !== nextValue) value.textContent = nextValue;
  const nextSub = max > 0
    ? `${kTokens(used)} of ${kTokens(max)} tok, engine ${word}`
    : (word && word !== 'Stopped' ? `${word} - the engine holds no context window yet` : 'no engine raised on this port');
  if (sub && sub.textContent !== nextSub) sub.textContent = nextSub;
}

/* The status line is the screen's own answer: the lifecycle word the host answers and how long the
   service has been up, both on the head's line beside the name of the screen. The host's sentence
   rides with them as the row's tooltip. Nothing here is inferred from a hash or a timer. */
function paintMonitorStatus(word, engine, note) {
  const status = document.querySelector('.monitor-status');
  if (!status) return;
  const pill = status.querySelector('.monitor-status__phase');
  const up = status.querySelector('.monitor-status__uptime');
  if (pill) {
    if (pill.textContent !== word) pill.textContent = word;
    const phase = str(word).toLowerCase();
    if (status.dataset.phase !== phase) status.dataset.phase = phase;
  }
  const started = Number(obj(engine).startedAtMs) || 0;
  const running = !!word && word !== 'Stopped';
  const nextUp = running
    ? (started > 0 ? `Uptime: ${uptimeText(Date.now() - started)}` : 'Uptime: not reported')
    : (word === 'Stopped' ? 'no engine raised on this port' : `${word} - no weights loaded`);
  if (up && up.textContent !== nextUp) up.textContent = nextUp;
  /* The engine's own location, in the host's words: the resolved binary path and the port it
     answers on. One copy of each; when the host names no engine yet, the line says that plainly
     instead of printing a path from a build that is not on this disk. */
  const place = status.querySelector('.monitor-status__place');
  if (place) {
    const body = obj(engine);
    const parts = [];
    const exe = str(body.engine) || str(body.launcher) || '';
    if (exe) parts.push(exe);
    const port = Number(body.port);
    if (Number.isFinite(port) && port > 0) parts.push(`port ${port}`);
    const nextPlace = parts.length ? parts.join(' - ') : 'no engine binary resolved on this disk';
    if (place.textContent !== nextPlace) place.textContent = nextPlace;
  }
  const nextTitle = str(note) || 'waiting for the host';
  if (status.title !== nextTitle) status.title = nextTitle;
}

/* The one lifecycle word the Monitor paints: the unified state the host derives (Stopped, Standby,
   Loading, Ready, Generating, Error, Missing) from the engine's own state object, with the monitor answer's
   engineStatus and the weights fact as the fallback - the same derivation the sidebar chip wears.
   The old line read the monitor's lowercase phase word ("idle") and called everything but "Running"
   down, so a service up in Standby painted "engine not running" on four cards while the sidebar read
   Standby and the log read "Engine service up". */
function lifecycleWord(monitor, engine, failed) {
  if (failed) return 'Stopped';
  const unified = str(obj(obj(engine).state).value);
  if (unified) return unified;
  const statusWord = str(obj(monitor).engineStatus);
  const weights = obj(engine).weightsLoaded === true;
  if (statusWord === 'Running' || statusWord === 'running') return weights ? 'Ready' : 'Standby';
  if (statusWord === 'Starting' || statusWord === 'Loading' || statusWord === 'loading') return 'Loading';
  if (statusWord === 'Failed' || statusWord === 'failed') return 'Error';
  if (statusWord === 'Missing' || statusWord === 'missing') return 'Missing';
  return 'Stopped';
}

function renderMonitor(screen, readings) {
  const [monitor, engine] = readings;
  const record = obj(monitor);
  const failed = monitor && monitor.ok === false;
  const phase = lifecycleWord(record, engine, failed);
  const up = !failed && phase !== 'Stopped';
  /* The sub-line a card carries while the engine holds no weights: the lifecycle word itself, in the
     same seven words the sidebar and the status pill wear. */
  const downWord = phase === 'Stopped' ? 'engine not running' : `${phase} - no weights loaded`;
  paintMonitorStatus(phase, engine, failed ? str(monitor.error) : str(record.note));

  if (failed) {
    const reason = str(monitor.error) || 'The host refused this request.';
    for (const key of ['decode', 'prefill', 'ram', 'vram']) writeKpi(key, 'None', reason);
    for (const [key] of MONITOR_TILES) writeTile(key, 'None', reason);
    paintContextArc(obj(record), phase);
    paintThroughput();
    paintSparkline();
    paintRecentRequests({});
    paintExpertsInVram([], false);
    paintMonitorLogs(monitor);
    paintMonitorTasks();
    return;
  }

  // Both rates come from ./src/monitor.js `speedNumbers`, which reads the host's own fields - the
  // measured decode time, `outputTps`, and `prefillTps`/`promptTps`. A rate nobody measured stays None.
  const speed = speedNumbers(record);
  writeKpi('decode', up && speed.decode !== null ? `${speed.decode} tok/s` : 'None',
    up ? (speed.decode === null ? 'no decode measured yet' : 'tokens out over decode time') : downWord);
  writeKpi('prefill', up && speed.prefill !== null ? `${speed.prefill} tok/s` : 'None',
    up ? (speed.prefill === null ? 'no prompt timed yet' : 'tokens in over prompt time') : downWord);

  const hardware = obj(record.hardware);
  const memory = obj(record.memory);
  const gpu = arr(hardware.gpus)[0] || obj(hardware.gpu);
  const vramTotal = Number(gpu.memoryTotalGb ?? gpu.vramGb);
  if (Number.isFinite(vramTotal) && vramTotal > 0) {
    const used = Number(gpu.memoryUsedGb ?? 0);
    writeKpi('vram', `${ONE(used)} / ${ONE(vramTotal)} GiB`, `${str(gpu.name) || 'adapter'} / ${str(gpu.source) || 'dxgi'}`, used / vramTotal);
  } else {
    writeKpi('vram', 'None', 'no adapter answered', 0);
  }

  const ramTotal = Number(hardware.memory?.totalGb ?? memory.ramTotalGb);
  if (Number.isFinite(ramTotal) && ramTotal > 0) {
    const used = Number(hardware.memory?.usedGb) || 0;
    const weights = Number(memory.weightsGb);
    const weightsWord = up && Number.isFinite(weights)
      ? `${ONE(weights)} GiB of weights resident`
      : (phase === 'Stopped' ? 'engine stopped, nothing resident' : downWord);
    writeKpi('ram', `${ONE(used)} / ${ONE(ramTotal)} GiB`, weightsWord, used / ramTotal);
  } else {
    writeKpi('ram', 'None', 'the kernel answered no memory reading', 0);
  }

  paintMachineTiles(record, hardware, gpu);
  paintContextArc(obj(record), phase);
  paintThroughput();
  paintSparkline();
  paintRecentRequests(record);
  paintExpertsInVram(record.expert, up);
  paintMonitorLogs(monitor);
  paintMonitorTasks();
}

/* The request table. One row per finished request, newest first, capped at the twelve the engine's
   own history keeps. The hit rate cell reads the request's own accounting: `hit_rate` is the share of
   the experts this request's routing looked up that the VRAM cache served, and `pcie_share` the share
   that had to cross the bus. A dense model has no expert cache: its lookups are answered from VRAM at
   100 percent with nothing over PCIe, which the cell says in words rather than as a bare 100. A row
   with no lookup numbers (an older engine) gets no invented figure. */
function paintRecentRequests(record) {
  const body = document.querySelector('.monitor-req__body');
  if (!body) return;
  const rows = arr(record.requests).slice(0, 12);
  const signature = JSON.stringify(rows);
  if (body.dataset.requestSig === signature) return;
  body.dataset.requestSig = signature;
  if (!rows.length) {
    body.replaceChildren(el('tr', '', {}, [
      el('td', 'monitor-req__empty', { colspan: '6', text: 'No request has finished on this engine yet.' }),
    ]));
    return;
  }
  const dense = !arr(record.expert).some((r) => str(obj(r).kind).includes('expert'));
  const cells = rows.map((request) => {
    const r = obj(request);
    const when = Number(r.time);
    const clock = Number.isFinite(when) && when > 0
      ? new Date(when * 1000).toLocaleTimeString('en-GB', { hour12: false })
      : '';
    const hit = Number(r.hit_rate);
    const pcie = Number(r.pcie_share);
    let hitText;
    if (Number.isFinite(hit)) {
      hitText = `${(hit * 100).toFixed(1)}%` + (Number.isFinite(pcie) && pcie > 0 ? ` (+${(pcie * 100).toFixed(1)}% PCIe)` : ' (all VRAM)');
    } else if (dense) {
      hitText = '100% VRAM (no expert cache)';
    } else {
      hitText = 'no cache figures';
    }
    const decode = Number(r.decode_tok_s);
    return el('tr', '', {}, [
      el('td', 'monitor-req__time', { text: clock }),
      el('td', 'monitor-req__num', { text: finite(r.prompt_tokens, 0).toLocaleString('en-US') }),
      el('td', 'monitor-req__num', { text: finite(r.output_tokens, 0).toLocaleString('en-US') }),
      el('td', 'monitor-req__num', { text: Number.isFinite(decode) ? `${decode.toFixed(1)}` : '-' }),
      el('td', 'monitor-req__num', { text: Number.isFinite(Number(r.duration_s)) ? `${Number(r.duration_s).toFixed(1)} s` : '-' }),
      el('td', 'monitor-req__hit', { text: hitText }),
    ]);
  });
  body.replaceChildren(...cells);
}

/* The expert cache counter under the arc. The engine's INFO line answers the two numbers this needs -
   `resident_experts` sitting in VRAM and `expert_slots` the launch opened - and the counter reads them
   from the same `expert` rows the census builds. A dense model has neither: the line says dense, not
   zero experts, because zero would claim an empty cache on a model that has none. */
function paintExpertsInVram(experts, up) {
  const line = document.querySelector('.monitor-experts');
  if (!line) return;
  const rows = arr(experts);
  const resident = rows.find((r) => str(obj(r).id) === 'resident');
  const slots = rows.find((r) => str(obj(r).id) === 'slots');
  const writeLine = (text) => { if (line.textContent !== text) line.textContent = text; };
  if (!up) {
    writeLine('expert cache: no engine on this port');
    return;
  }
  if (resident && slots && Number.isFinite(Number(obj(slots).count))) {
    writeLine(`${finite(resident.count, 0)} / ${finite(slots.count, 0)} experts in VRAM`);
    return;
  }
  writeLine('dense model - no expert cache to fill');
}

/* The census under the four cards. Every line is a field the host already answers on this same door; a
   field it did not answer is named as missing rather than drawn as zero. */
function paintMachineTiles(record, hardware, gpu) {
  const acc = obj(hardware.accelerator);
  const adapter = str(gpu.name) || str(acc.name);
  const gen = Number(gpu.pcieGen);
  const lanes = Number(gpu.pcieWidth);
  const bus = Number.isFinite(gen) && Number.isFinite(lanes) ? `pci-e gen${Math.round(gen)} x${Math.round(lanes)}` : '';
  writeTile('adapter', adapter || 'None',
    adapter ? `${str(gpu.source) || 'dxgi'}${bus ? ' / ' + bus : ''}` : 'no adapter answered');

  const free = Number(gpu.memoryFreeGb);
  writeTile('vramfree', Number.isFinite(free) ? `${ONE(free)} GiB` : 'None',
    Number.isFinite(free) ? `${str(gpu.source) || 'dxgi'}, this instant` : 'no adapter answered');

  const watts = Number(gpu.powerW);
  const limit = Number(gpu.powerLimitW);
  writeTile('gpupower', Number.isFinite(watts) ? `${ONE(watts)} W` : 'None',
    Number.isFinite(watts)
      ? (Number.isFinite(limit) ? `of a ${ONE(limit)} W limit` : 'the card named no limit')
      : 'no power sensor answered');

  const temp = Number(gpu.temperatureC ?? gpu.tempC);
  writeTile('gputemp', Number.isFinite(temp) ? `${Math.round(temp)} C` : 'None',
    Number.isFinite(temp) ? (str(gpu.source) || 'nvml') : 'this card reports no temperature');

  const cpu = obj(hardware.cpu);
  const model = str(cpu.model);
  writeTile('processor', model || 'None',
    model ? `${Number(cpu.cores) || '?'} cores / ${Number(cpu.threads) || '?'} threads, ${str(cpu.vendor) || 'vendor not named'}`
      : 'the kernel named no processor');

  const load = Number(hardware.cpuLoad ?? cpu.utilizationPct);
  const mine = Number(hardware.cpuProcessPct);
  writeTile('cpuload', Number.isFinite(load) ? `${Math.round(load)}%` : 'None',
    Number.isFinite(load) && Number.isFinite(mine) ? `this process ${ONE(mine)}%`
      : (Number.isFinite(load) ? 'all processes, this instant' : 'no kernel reading'));

  const mem = obj(record.memory);
  const commitFree = Number(mem.commitFreeGiB);
  const commitLimit = Number(mem.commitLimitGiB);
  writeTile('commit', Number.isFinite(commitFree) ? `${ONE(commitFree)} GiB free` : 'None',
    Number.isFinite(commitLimit) ? `of a ${ONE(commitLimit)} GiB commit limit` : 'the kernel named no commit limit');

  const totals = obj(record.totals);
  const out = Number(totals.tokensOut);
  const requests = Number(totals.requests);
  writeTile('totals', Number.isFinite(out) ? `${out} tokens out` : 'None',
    Number.isFinite(requests) ? `over ${requests} request(s), engine counters` : 'engine counters have nothing yet');

  paintDisplayTile(hardware);
}

/* The panel tile. The Hz comes from the kernel's own current display mode (`EnumDisplaySettingsW`
   with `ENUM_CURRENT_SETTINGS`, read in the host process and delivered on the monitor payload as
   `hardware.display`); the tile prints the rate rounded the way a person names a panel - a 119.88 Hz
   mode is the panel sold as 120 - while the caption keeps the exact reading. `known:false` is the
   honest unknown and is never rounded up to a borrowed 60. */
function paintDisplayTile(hardware) {
  const display = obj(hardware.display);
  const exact = Number(display.refreshHzExact);
  setPanelHz(exact);
  if (display.known !== true || !Number.isFinite(exact) || exact <= 0) {
    writeTile('display', 'None', 'the desktop answered no display mode');
    return;
  }
  const w = Number(display.pelsWidth);
  const h = Number(display.pelsHeight);
  const mode = Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0 ? `${w}x${h} / ` : '';
  writeTile('display', `${Math.round(exact)} Hz`,
    `${mode}exactly ${round1(exact)} Hz, EnumDisplaySettingsW`);
}

/* The live measured frame pace, printed by the heartbeat in ./src/pacing.js. While the Monitor is on
   screen one subscription refreshes the DISPLAY caption once a second with the rAF-measured fps;
   it also opens or closes a second, every-frame subscription that redraws the throughput curve and
   the sparkline at the panel's own cadence while fresh samples are arriving. A curve with no fresh
   sample is a photograph - panning it every frame would animate a lie - so the frame subscription
   closes five seconds after the last sample, and any subscription closes when the screen goes away.
   The measurement is this window's own rAF delta: a 144 Hz panel behind a compositor that gives up
   frames reads lower here, and that is the truth of it. */
function monitorFramePace() {
  onFrame('monitor-live', () => {
    const screen = document.querySelector('.main__body[data-screen="monitor"]');
    if (!screen || screen.hidden || currentRoute() !== 'monitor') { offFrame('monitor-live'); offFrame('monitor-chart'); return; }
    const fresh = lastTickAt > 0 && Date.now() - lastTickAt <= 5000;
    if (fresh) onFrame('monitor-chart', () => { paintThroughput(); paintSparkline(); }, 0);
    else offFrame('monitor-chart');
    if (!fresh) return;
    const st = frameStats();
    const tile = document.querySelector('.monitor-tile[data-tile="display"]');
    if (tile && st.measuredHz > 0) {
      const note = tile.querySelector('.monitor-tile__source');
      const base = note ? str(note.textContent).split(' / rAF')[0] : '';
      const next = `${base} / rAF ${round1(st.measuredHz)} fps on a ${st.panelHz > 0 ? round1(st.panelHz) : 'unknown'} Hz panel`;
      if (note && note.textContent !== next) note.textContent = next;
    }
  }, 1000);
}

/* Stage 8 - the Monitor flicker fix. The host's monitor answer carries two fields that move on every
   tick no matter what the engine does: the sample clock (`time`) and the streaming telemetry history.
   Comparing the WHOLE answer meant the plate cache never matched, so every tick wiped and rebuilt the
   task rows, the request table and the log body - the visible flash and the closed dropdowns. The
   signature below strips exactly those two stream fields: when everything else is identical the
   containers are left exactly as they stand, and the throughput buffer and sparkline - which are
   clocks, painted from their own local buffers right after the plate - keep moving. */
function monitorContentSig(readings) {
  try {
    const clone = JSON.parse(JSON.stringify(readings));
    const monitor = obj(clone[0]);
    delete monitor.time;
    const telemetry = obj(monitor.telemetry);
    const sample = obj(telemetry.sample);
    if (sample) delete sample.history;
    return JSON.stringify(clone);
  } catch {
    return '';
  }
}
let monitorContentKey = '';

async function paintMonitor() {
  const screen = document.querySelector('.main__body[data-screen="monitor"]');
  if (!screen) return null;
  const readings = await plate(
    'monitor',
    (answer) => {
      const sig = monitorContentSig(answer);
      if (sig !== '' && sig === monitorContentKey) return;
      monitorContentKey = sig;
      renderMonitor(screen, answer);
    },
    () => Promise.all([api.get('/api/monitor'), api.get('/api/engine')]),
  );
  // Sampled after the paint, once per tick, whatever the plate chose to redraw: the buffer is a clock,
  // not a log of repaints, so an identical idle answer still leaves a point behind.
  recordThroughput(arr(readings)[0]);
  paintThroughput();
  paintSparkline();
  // Open the rAF heartbeat for this screen: the fps caption and the frame-paced curve.
  if (!screen.hidden && currentRoute() === 'monitor') monitorFramePace();
  return readings;
}

/* The Storage & Disk Speed card. It fetches the fixed-drive census once when the monitor screen opens
   (never on the two-second poll, so the writability probe does not run on every drive every tick), renders
   one row per drive, and lets a person press the benchmark button for a single drive. The benchmark is
   never run automatically. After a result lands, the fastest measured drive is marked as the recommendation
   for large weights. */
const storageResults = {};
const storageHandlers = new WeakMap();

/* Stage 9.7b: the card is rebuilt only when the drives it would show actually moved - the letter,
   the total, the writable flag, and the free figure at the granularity the card prints. Every
   Monitor visit refreshes through here, and an ungated rebuild re-attached a Benchmark listener to
   every row on top of the ones already on screen. */
let storageSig = '';

async function paintStorageCard() {
  const body = document.querySelector('.monitor-storage__body');
  if (!body) return;
  let drives = [];
  try {
    const answer = await api.get('/api/disk/drives');
    if (Array.isArray(answer && answer.drives)) drives = answer.drives;
  } catch {
    drives = [];
  }
  /* The free figure enters the signature at whole GiB: the card prints one decimal, but a rebuild
     for a drift below that granularity would re-attach the Benchmark listeners for a number nobody
     can see move. */
  const sig = drives.map((d) => {
    const record = obj(d);
    const free = Number(record.free_bytes);
    return `${str(record.drive)}:${Number.isFinite(free) ? String(Math.round(Math.max(0, free) / 1073741824)) : 'x'}:${Number(record.total_bytes)}:${record.writable === true ? 1 : 0}`;
  }).join('|');
  if (sig === storageSig) return;
  storageSig = sig;
  for (const old of body.querySelectorAll('button')) {
    const handler = storageHandlers.get(old);
    if (handler) old.removeEventListener('click', handler);
  }
  body.textContent = '';
  if (!drives.length) {
    const row = el('tr', '', {});
    row.append(el('td', 'monitor-storage__status', { colspan: 4, text: 'No fixed drives found on this machine.' }));
    body.append(row);
    return;
  }
  for (const drive of drives) {
    const letter = String(drive.drive || '');
    const freeGiB = Number(drive.free_bytes);
    const totalGiB = Number(drive.total_bytes);
    const writable = drive.writable === true;
    const row = el('tr', 'monitor-storage__row');
    row.append(el('td', 'monitor-storage__drive', { text: letter }));
    let freeText = 'None';
    if (Number.isFinite(freeGiB) && Number.isFinite(totalGiB) && totalGiB > 0) {
      freeText = `${ONE(freeGiB / 1073741824)} / ${ONE(totalGiB / 1073741824)} GiB`;
    } else if (Number.isFinite(freeGiB)) {
      freeText = `${ONE(freeGiB / 1073741824)} GiB`;
    }
    row.append(el('td', 'monitor-storage__free', { text: freeText }));
    row.append(el('td', 'monitor-storage__status', { text: writable ? 'writable' : 'read-only or inaccessible' }));
    const action = el('td', '', {});
    const btn = el('button', 'monitor-storage__bench', { type: 'button' });
    btn.textContent = writable ? 'Benchmark' : 'n/a';
    btn.disabled = !writable;
    const result = el('span', 'monitor-storage__result', { text: '' });
    action.append(btn, result);
    row.append(action);
    body.append(row);
    if (writable) {
      const handler = () => runDiskBenchmark(letter, btn, result);
      storageHandlers.set(btn, handler);
      btn.addEventListener('click', handler);
    }
  }
}

/* The Environment & Hardware Diagnostics card. It fetches the diagnostics bundle once when the monitor
   screen opens (never on the poll), renders one row per fact - CPU, GPU, RAM, PCIe link, the SMBIOS memory
   summary, the binary preflight, the WebView2 Evergreen version, and the sysmem-fallback guidance - and
   offers a one-click export of the sanitized bug report. A missing binary is shown as missing, never
   hidden; the report strips local paths and the account name before it leaves the machine. */
/* Stage 9.7b: the diagnostics card is a snapshot of the machine. Its hardware facts - the CPU, the
   card, the totals, the link, the binaries - do not move during a session, so the card is painted
   once and a later visit rebuilds nothing: it refreshes the one drifting figure (free RAM) in place
   and leaves every node and listener exactly as they stand. A rebuild happens only when the person
   asked for one - a binary install - or when the first paint never landed. */
let diagPainted = false;
/* The RAM row's value span, held so the one continuously drifting figure on this card - free RAM -
   can update in place between rebuilds instead of forcing one. */
let diagRamCell = null;

async function paintDiagnostics(force = false) {
  const body = document.querySelector('.monitor-diagnostics__body');
  const actions = document.querySelector('.monitor-diagnostics__actions');
  if (!body || !actions) return;
  let bundle = null;
  try {
    bundle = await api.get('/api/diagnostics');
  } catch {
    bundle = null;
  }
  const valid = bundle && typeof bundle === 'object';
  if (diagPainted && !force) {
    /* The card is a snapshot and this visit rebuilds nothing. The one figure that drifts - free RAM -
       updates in place, through the text node's own content, so the drift costs no replaced node and
       re-attaches no listener, and the census stays flat however the machine's readings move. */
    if (valid && diagRamCell) {
      const ram = obj(bundle.ram);
      if (ram.totalMb) {
        const next = `${ONE(ram.totalMb / 1024)} GiB total, ${ONE(ram.freeMb / 1024)} GiB free`;
        if (diagRamCell.firstChild && diagRamCell.firstChild.nodeType === 3) {
          if (diagRamCell.firstChild.nodeValue !== next) diagRamCell.firstChild.nodeValue = next;
        } else {
          diagRamCell.textContent = next;
        }
      }
    }
    return;
  }
  /* A first paint that could not read the bundle is not "painted": the next visit tries again. */
  if (!valid) return;
  diagRamCell = null;
  body.textContent = '';
  actions.textContent = '';
  let missing = [];
  if (!bundle || typeof bundle !== 'object') {
    body.append(el('div', 'monitor-diagnostics__status', { text: 'the diagnostics could not be read' }));
  } else {
    const cpu = obj(bundle.cpu);
    if (cpu.name) body.append(diagRow('CPU', `${str(cpu.name)} - ${Number(cpu.cores || 0)} cores / ${Number(cpu.threads || 0)} threads`));
    const gpu = obj(bundle.gpu);
    if (gpu.name) {
      const vram = Number(gpu.vramTotalMb);
      body.append(diagRow('GPU', `${str(gpu.name)} - ${vram ? `${ONE(vram / 1024)} GiB VRAM` : 'VRAM unknown'}`));
    }
    const ram = obj(bundle.ram);
    if (ram.totalMb) {
      const ramRow = diagRow('RAM', `${ONE(ram.totalMb / 1024)} GiB total, ${ONE(ram.freeMb / 1024)} GiB free`);
      body.append(ramRow);
      diagRamCell = ramRow.querySelector('.monitor-diagnostics__value');
    }
    const pcie = obj(bundle.pcie);
    if (pcie.gen || pcie.width) body.append(diagRow('PCIe', `gen ${Number(pcie.gen)} / x${Number(pcie.width)}`));
    const smbios = obj(bundle.smbios);
    if (smbios.status === 'ok') {
      body.append(diagRow('Memory (SMBIOS)', `${smbios.dimmCount} DIMM${smbios.dimmCount === 1 ? '' : 's'} - ${ONE(smbios.totalGiB)} GiB`));
    } else if (smbios.note) {
      body.append(diagRow('Memory (SMBIOS)', str(smbios.note)));
    }
    const binaries = arr(bundle.binaries);
    missing = binaries.filter((b) => b.found !== true);
    if (binaries.length) {
      const present = binaries.length - missing.length;
      body.append(diagRow('Binaries', `${present}/${binaries.length} present${missing.length ? ` - missing: ${missing.map((b) => str(b.name)).join(', ')}` : ''}`));
    }
    const webview2 = str(bundle.webview2);
    if (webview2) body.append(diagRow('WebView2', `Evergreen ${webview2}`));
    const sysmem = obj(bundle.sysmemFallback);
    if (sysmem.status) body.append(diagRow('Sysmem fallback', `${sysmem.status}${sysmem.note ? ` - ${str(sysmem.note)}` : ''}`));
  }
  const btn = el('button', 'monitor-diagnostics__export', { type: 'button' });
  btn.textContent = 'Export bug report';
  btn.addEventListener('click', () => exportBugReport(btn));
  actions.append(btn);
  // One-click install for each missing binary: llama-server goes through the engine channel installer,
  // the rest through the verified bootstrap download; every POST is behind the X-UnStrata-Token gate.
  for (const b of missing) {
    const tool = str(b.name).replace(/\.exe$/i, '');
    const installBtn = el('button', 'monitor-diagnostics__install', { type: 'button' });
    installBtn.textContent = `Install ${str(b.name)}`;
    installBtn.addEventListener('click', () => installMissingBinary(installBtn, tool));
    actions.append(installBtn);
  }
  diagPainted = true;
}

function diagRow(label, value) {
  const row = el('div', 'monitor-diagnostics__row');
  row.append(el('span', 'monitor-diagnostics__label', { text: label }));
  row.append(el('span', 'monitor-diagnostics__value', { text: value }));
  return row;
}

/* Install one missing binary through the bootstrap endpoint, then repaint the diagnostics card so the
   row reflects the fresh state. The button is disabled while the request is in flight and restored on
   any failure so the user can retry. */
async function installMissingBinary(btn, tool) {
  btn.disabled = true;
  const label = btn.textContent;
  btn.textContent = 'Installing...';
  try {
    const data = await api.post('/api/tools/bootstrap', { tool });
    if (data && data.ok) {
      paintDiagnostics(true);
    } else {
      btn.textContent = label;
      btn.disabled = false;
    }
  } catch {
    btn.textContent = label;
    btn.disabled = false;
  }
}

async function exportBugReport(btn) {
  btn.disabled = true;
  btn.textContent = 'exporting...';
  try {
    const answer = await api.get('/api/bug-report');
    const markdown = str(answer && answer.markdown);
    if (!markdown) throw new Error('empty report');
    const blob = new Blob([markdown], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'unstrata-v2-bug-report.md';
    document.body.append(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  } catch {
    btn.textContent = 'export failed';
  } finally {
    btn.disabled = false;
  }
}

async function runDiskBenchmark(letter, btn, result) {
  btn.disabled = true;
  btn.textContent = 'measuring...';
  result.textContent = '';
  try {
    const answer = await api.post('/api/disk/benchmark', { drive: letter });
    if (answer && answer.ok === false) {
      result.textContent = answer.error || 'benchmark failed';
      return;
    }
    const mibps = Number(answer && answer.read_mibps);
    if (!Number.isFinite(mibps)) {
      result.textContent = 'benchmark failed';
      return;
    }
    result.textContent = `${ONE(mibps)} MiB/s`;
    storageResults[letter] = mibps;
    refreshStorageRecommendation();
  } catch {
    result.textContent = 'benchmark failed';
  } finally {
    btn.disabled = false;
    btn.textContent = 'Benchmark';
  }
}

function refreshStorageRecommendation() {
  const body = document.querySelector('.monitor-storage__body');
  if (!body) return;
  let best = null;
  let bestMbps = -1;
  for (const [drive, mibps] of Object.entries(storageResults)) {
    if (Number.isFinite(mibps) && mibps > bestMbps) {
      bestMbps = mibps;
      best = drive;
    }
  }
  for (const row of body.querySelectorAll('.monitor-storage__row')) {
    const driveCell = row.querySelector('.monitor-storage__drive');
    row.classList.toggle('is-recommended', driveCell && driveCell.textContent === best);
  }
}

/* The engine's own tail. It is a wall of text on purpose: a log line is not a card, and the newest line
   sits at the bottom where a person reads from. The filter pills sort these lines by their own words. */
let logLines = [];

function renderLogs(body, answer, monitor) {
  body.textContent = '';
  if (!answer || answer.ok === false) {
    logLines = [];
    body.append(el('div', 'monitor-logs__line', { text: (answer && answer.error) || 'The host gave no log answer.' }));
    paintLogCounts();
    paintLogLines(body);
    return;
  }
  const text = str(obj(answer).log) || str(obj(monitor).note);
  if (!text.trim()) {
    logLines = [];
    body.append(el('div', 'monitor-logs__line', { text: 'The engine has written nothing yet.' }));
    paintLogCounts();
    paintLogLines(body);
    return;
  }
  /* The tail ends with a newline, so the last split is empty: a blank line would paint a plate of
     nothing under the real text. */
  logLines = text.split('\n').filter((line) => line.trim()).slice(-120);
  paintLogCounts();
  paintLogLines(body);
}

function paintLogCounts() {
  const counts = { all: logLines.length, engine: 0, sandbox: 0, hooks: 0, system: 0 };
  for (const line of logLines) counts[logKind(line)] += 1;
  for (const pill of document.querySelectorAll('.monitor-logfilter')) {
    const slot = pill.querySelector('.monitor-logfilter__count');
    const next = String(counts[pill.dataset.filter] ?? 0);
    if (slot && slot.textContent !== next) slot.textContent = next;
  }
}

function paintLogLines(body) {
  /* Autoscroll with a manual release: the tail follows the newest line only while the reader was
     already at the bottom. Someone who scrolled up to finish a line keeps their place through every
     repaint, and returning to the bottom resumes the follow. The decision is taken BEFORE the
     repaint, because replacing the children resets the scroll box. */
  const following = body.scrollHeight - body.scrollTop - body.clientHeight < 40;
  body.textContent = '';
  const shown = logLines.filter((line) => logFilter === 'all' || logKind(line) === logFilter);
  if (!shown.length) {
    body.append(el('div', 'monitor-logs__line', { text: logFilter === 'all' ? 'The engine has written nothing yet.' : `No ${logFilter} lines in the tail the host sent.` }));
    return;
  }
  for (const line of shown.slice(-40)) {
    body.append(el('div', 'monitor-logs__line', { 'data-kind': logKind(line), text: line }));
  }
  if (following) body.scrollTop = body.scrollHeight;
}

/* A pill switch repaints the tail from the lines already held; it never asks the host again, because
   the tail is the host's answer and the filter is a view of it. */
function repaintLogs() {
  const body = document.querySelector('.monitor-logs__body');
  if (body) paintLogLines(body);
}

async function paintMonitorLogs(monitor) {
  const body = document.querySelector('.monitor-logs__body');
  if (!body) return;
  return plate('logs', (answer) => renderLogs(body, answer, monitor), () => api.get('/api/native/logs'), () => body);
}


function renderMonitorTasks(body, answer) {
  body.textContent = '';
  if (!answer || answer.ok === false) {
    body.append(el('div', 'monitor-tasks__line xs muted', { text: (answer && answer.error) || 'The host gave no task answer.' }));
    return;
  }
  const list = arr(obj(answer).tasks);
  if (!list.length) {
    body.append(el('div', 'monitor-tasks__line xs muted', { text: 'Nothing is running on this host.' }));
    return;
  }
  for (const task of list.slice(0, 12)) {
    const record = obj(task);
    const line = el('div', 'monitor-tasks__line');
    line.append(el('span', 'monitor-tasks__title', { text: str(record.title) || str(record.name) || str(record.text) || str(record.id) || 'task' }));
    const status = str(record.status) || (record.done === true ? 'done' : 'running');
    if (status) line.append(el('span', 'monitor-tasks__status xs', { text: status }));
    body.append(line);
  }
}

/* The Monitor shows what is running in the same answer the Tasks board reads, as one quiet line per task.
   The board itself belongs to the Tasks screen; this is the short view, not a second owner of the rows. */
async function paintMonitorTasks() {
  const body = document.querySelector('.monitor-tasks__body');
  if (!body) return;
  return plate('monitor-tasks', (answer) => renderMonitorTasks(body, answer), () => api.get('/api/tasks'), () => body);
}

/* ---- the Models screen ---------------------------------------------------- */

/* One fact row: a caption and the value the host measured. The same row shape serves the Models plate
   and every Settings plate, so it carries a neutral class rather than a screen's name. A fact the host
   did not answer is left out rather than printed as zero - a zero would read as a measurement. */
function factRow(label, value) {
  const row = el('div', 'fact-row');
  row.append(el('span', 'fact-row__label xs muted', { text: label }));
  row.append(el('span', 'fact-row__value', { text: value }));
  return row;
}

export { ONE, factRow, history, kTokens, monitorMarkup, paintDiagnostics, paintMonitor, paintStorageCard, renderMonitor };
