import { api, authorizedFetch, nativeFetch } from './api-client.js';

/* Block 3: the composer-footer telemetry strip and its SSE feeder are gone. The twelve per-reading
   switches in App Settings were removed with the strip: the hardware percentages live on the sidebar
   plate now, the generation speeds ride the top bar, and the "Engine idle" label under the composer
   went with the row. The Monitor screen keeps its own tiles and reads its own answers. */
import { uiPref, writeUiPref } from './prefs.js';
import { chime, playCue } from './composer.js';
import { openInput, closeStream, scanWithMic, attachChangeListener, audioSummary, startPcmCapture } from './audio-io.js';
import { chatRoute, closeInspector, closeLogDrawer, paintEngine } from './inspector.js';
import { paintSettingsTab, timeFormat } from './modals.js';
import { logsBlock, drawer, headTools, searchBox, soundOn, soundProfile, agentsCount, setAgentsCount, logsSeen, logsStatus, logsSource } from './state.js';
import { arr, num, obj, str, setAgentsOpen, setLogsBlock, setLogsCleared, setLogsFollow, setLogsOpen, setLogsSeen, setLogsSource, setLogsStatus, setVoiceAvailable } from './state.js';
import { agentsOpen, enginePhase, logsFollow, logsOpen, voiceAvailable } from './state.js';
import { mount, anchor, unanchor, spriteIcon, flashComposerNote, grabEdge, caption } from './dom.js';

  function lockSettings() {
    for (const section of document.querySelectorAll('.settings-section, .native-engine-settings > .st-card')) {
      const head = section.querySelector('h2');
      if (!head) continue;
      const text = str(head.textContent).trim().toLowerCase();
      if (text === 'update' || text === 'update component') {
        if (section.dataset.unstrataUpdate !== 'hidden') section.dataset.unstrataUpdate = 'hidden';
        continue;
      }
      if (text !== 'diagnostics') continue;
      if (section.dataset.unstrataDiagnostics === 'logs') continue;
      section.dataset.unstrataDiagnostics = 'logs';
      for (const btn of section.querySelectorAll('button')) {
        const label = str(btn.textContent).trim().toLowerCase();
        if (label !== 'view logs' && label !== 'diagnostics' && label !== 'open diagnostics') continue;
        btn.addEventListener('click', (event) => {
          event.preventDefault();
          event.stopPropagation();
          /* The console drawer is gone: the Monitor screen's own log plate is the log surface, so
             the door moves to it instead of opening a second window over the same lines. */
          window.location.hash = '#/monitor';
        }, true);
      }
    }
  }


  /* The terminal is the engine panel's own block; it is mounted only while that panel is on screen. */

function overlayHost() {
    return document.querySelector('.app') || document.querySelector('.main') || null;
  }

  const DRAWER_MIN = 260;
  const DRAWER_MAX = 520;
  /* The drawer width is a view choice the host stores (`drawerWidth` in data\ui_prefs.json). The host
     only accepts a width inside the band this column can paint, so the reader trusts the answer and
     falls back to the reference share when nobody has dragged the handle yet. The share is the
     mockup's own: the RUN SETTINGS plate is 290px of a 1024px window, 28.3%. The floor of the band is
     260px, which is what that plate holds inside its padding - the thinking row's six pills fit there
     once their padding follows the mockup's compact scale (see the run capsule rules), so the panel no
     longer needs 320px and the centre column keeps the width the reference drawing gives it. */
  function referenceDrawerWidth() {
    /* The workstation drawing fixes the inspector at 320px: one figure, not a share of the window.
       The band above still clamps a width a person dragged on the divider. */
    return 320;
  }
  const storedDrawerWidth = () => {
    const raw = Number(uiPref('drawerWidth'));
    return Number.isFinite(raw) && raw >= DRAWER_MIN && raw <= DRAWER_MAX ? Math.round(raw) : 0;
  };
  /* A width the person chose is a different thing from the share the reference drawing means, and the
     two must not be confused: the first stays where it was put, the second follows the window. The
     stored pref is only ever written by a drag or an arrow key (persistDrawerWidth), so holding one is
     the proof that a person chose it. */
  let drawerPersonal = storedDrawerWidth() > 0;
  let drawerWidth = drawerPersonal ? storedDrawerWidth() : referenceDrawerWidth();
  let drawerFrame = 0;
  function writeDrawerWidth() {
    drawerFrame = 0;
    document.documentElement.style.setProperty('--unstrata-drawer-w', `${drawerWidth}px`);
  }
  function applyDrawerWidth(w) {
    drawerWidth = Math.round(Math.min(DRAWER_MAX, Math.max(DRAWER_MIN, w)));
    if (!drawerFrame) drawerFrame = requestAnimationFrame(writeDrawerWidth);
  }
  function persistDrawerWidth() {
    drawerPersonal = true;
    void writeUiPref('drawerWidth', drawerWidth);
  }

  /* The width hydrates when the door answers, so a boot never posts its default over a width the host
     already holds. A stored width is the person's own choice and wins; when nobody has dragged the
     handle yet the plate opens at the reference share, not at the floor of the band. */
  document.addEventListener('unstrata-prefs', () => {
    const stored = storedDrawerWidth();
    drawerPersonal = stored > 0;
    applyDrawerWidth(stored > 0 ? stored : referenceDrawerWidth());
    writeDrawerWidth();
  });

  /* A window that changes size changes the share the reference means. ./sidebar.js re-snaps the rail on
     the same fact; this is the run panel's half of item 3.2: while nobody has chosen a width the plate
     keeps the mockup's share of the window it is standing in, and a width a person dragged or nudged
     with the arrows stays exactly where they left it. applyDrawerWidth coalesces through one animation
     frame, so a burst of resize events writes the variable once rather than once per pixel. */
  window.addEventListener('resize', () => {
    if (drawerPersonal) return;
    applyDrawerWidth(referenceDrawerWidth());
  });


  let drawerHandle = null;
  function makeDrawerHandle() {
    if (drawerHandle) return drawerHandle;
    drawerHandle = document.createElement('div');
    drawerHandle.className = 'unstrata-drawer-resize';
    drawerHandle.setAttribute('role', 'separator');
    drawerHandle.setAttribute('aria-label', 'Panel width');
    drawerHandle.setAttribute('aria-orientation', 'vertical');
    drawerHandle.setAttribute('tabindex', '0');
    drawerHandle.addEventListener('pointerdown', (event) => {
      event.preventDefault();
      /* The width is the distance from the pointer to the frame's right edge. The grab, the flags and
         the listener pair are the shared part in ./src/dom.js, so this drawer and the rail edge drag
         the same way and cannot leak a listener. */
      const app = document.querySelector('.app');
      const right = app ? app.getBoundingClientRect().right : window.innerWidth;
      grabEdge(drawerHandle, event, (e) => applyDrawerWidth(right - e.clientX), persistDrawerWidth);
    });
    drawerHandle.addEventListener('keydown', (event) => {
      if (event.key === 'ArrowLeft') { applyDrawerWidth(drawerWidth - 16); persistDrawerWidth(); }
      if (event.key === 'ArrowRight') { applyDrawerWidth(drawerWidth + 16); persistDrawerWidth(); }
    });
    mount(drawerHandle);
    return drawerHandle;
  }

  function openPanel() {
    return document.querySelector(
      '.unstrata-runpanel[data-open="true"], .unstrata-logdrawer[data-open="true"], .unstrata-agents[data-open="true"], .unstrata-search[data-open="true"]'
    );
  }

  function paintDrawerFlag() {
    const panel = openPanel();
    document.documentElement.dataset.unstrataDrawer = panel ? 'open' : 'closed';
    if (!panel) {
      if (drawerHandle) unanchor(drawerHandle);
      return;
    }
    anchor(makeDrawerHandle(), () => openPanel());
  }

  /* The Recent toggle is a view choice the host stores in `data\ui_prefs.json`: it survives a restart,
     a second profile and a wiped cache, and browser storage holds neither. */
  const recentShown = () => uiPref('recentShown', true) !== false;

  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
function agoLabel(value) {
    const ms = num(value, 0);
    if (!ms) return '';
    const minutes = Math.floor((Date.now() - ms) / 60000);
    if (minutes < 2) return 'just now';
    if (minutes < 60) return `${minutes}m ago`;
    const hours = Math.floor(minutes / 60);
    if (hours < 24) return `${hours}h ago`;
    if (Math.floor(hours / 24) < 2) return 'yesterday';
    const d = new Date(ms);
    return `${d.getDate()} ${MONTHS[d.getMonth()]}`;
  }


  const pad2 = (n) => String(n).padStart(2, '0');
  const clockOf = (ms) => {
    const d = new Date(ms);
    return `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
  };


function formatStamp(ms) {
    const t = num(ms, 0);
    if (!t) return '';
    const d = new Date(t);
    if (timeFormat === 'full_iso') return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${clockOf(t)}`;
    if (timeFormat === 'time_sec') return clockOf(t);
    return `${clockOf(t)} - ${d.getDate()} ${MONTHS[d.getMonth()]}`;
  }

  /* The message clock is not painted here anymore. ./src/native.js owns the transcript and writes the
     stamp inside each row's own `<time>`, so this file no longer mounts a floating label over someone
     else's bubble - that second owner is what left an empty, zero-height label under every message. */

  /* The chat list is not this file's job. ./src/native.js paints the rail's rows from the headers
     ./src/sessions.js holds, so the old host lookup, row builder and block builder are gone rather than
     kept as inert stubs that only a re-export list could reach. */

  /* Project folders are not this file's job either. The workspace controls the host ships own the
     folder, so this layer never kept a folder list: the stubs that only a re-export list could reach
     (`readFolders`, `assignFolder`, the folder menus and `FOLDERS_KEY`) are deleted, not left inert. */

  /* The chat list is no longer this file's job. ./src/native.js paints the rail from the headers
     ./src/sessions.js holds, and ./src/sidebar.js reads the same headers for its popover, so the old
     history block, its loader and its 5-second poll are gone: the door is asked once per boot. */
  let agentsBlock = null;
  let agentsAvailable = false;

function buildAgents() {
    if (agentsBlock) return agentsBlock;
    const box = document.createElement('div');
    box.className = 'unstrata-agents';
    box.dataset.unstrataIgnore = 'true';
    box.dataset.open = 'false';
    const head = document.createElement('div');
    head.className = 'unstrata-agents__head';
    const title = document.createElement('span');
    title.className = 'unstrata-agents__title';
    title.textContent = 'Subagents';
    const state = document.createElement('span');
    state.className = 'unstrata-agents__state';
    state.textContent = 'Unavailable';
    const close = document.createElement('button');
    close.className = 'unstrata-agents__close';
    close.type = 'button';
    close.setAttribute('aria-label', 'Close');
    close.textContent = '\u00D7';
    close.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      toggleAgents(false);
    });
    head.append(title, state, close);
    const list = document.createElement('div');
    list.className = 'unstrata-agents__list';
    /* Role budgets moved here (Step 7A) from the RUN SETTINGS drawer: the managed roles spend their
       budgets on the children this drawer lists, so the read of the host's table stands with them.
       Nothing here can change a budget - the budgets belong to the pipeline, not to a drawer. */
    const roles = document.createElement('div');
    roles.className = 'unstrata-roles unstrata-agents__roles';
    roles.setAttribute('role', 'list');
    roles.setAttribute('aria-label', 'Role budgets');
    roles.appendChild(caption('Role budgets', 'i-sliders'));
    box.append(head, list, roles);
    mount(box);
    agentsBlock = { box, state, list, roles };
    return agentsBlock;
  }

  /* The host answers the budgets; a refusal or an empty table paints one honest line rather than
     inventing numbers. The table repaints every time the drawer opens, so a budget the host moved
     while the drawer stood shut cannot show stale figures. */
  async function paintRoleBudgets(plate) {
    const answer = await api.get('/api/roles');
    const rows = Array.isArray(answer) ? answer : [];
    for (const stale of Array.from(plate.querySelectorAll('.unstrata-role, .unstrata-role-note'))) stale.remove();
    if (!rows.length) {
      const note = document.createElement('p');
      note.className = 'unstrata-role-note';
      note.textContent = 'The host offers no role budgets.';
      plate.appendChild(note);
      return;
    }
    for (const row of rows) {
      const line = document.createElement('div');
      line.className = 'unstrata-role';
      line.setAttribute('role', 'listitem');
      const name = document.createElement('b');
      name.textContent = String(row.role || '');
      line.appendChild(name);
      line.appendChild(document.createTextNode(
        ` - temp ${row.temperature} - top-k ${row.topK} - ${row.maxNew} tokens - thinking ${row.thinking}`
      ));
      plate.appendChild(line);
    }
  }

function paintAgentBadge() {
    /* A local tool call is not a subagent. Without an explicit host capability answer the drawer
       and badge stay unavailable instead of turning an empty compatibility payload into a zero. */
    const door = headTools ? headTools.querySelector('.unstrata-tool-agents') : null;
    if (!agentsAvailable) {
      if (door) {
        door.dataset.visible = 'false';
        const badge = door.querySelector('.unstrata-tool-agents__badge');
        if (badge) {
          badge.textContent = '-';
          badge.dataset.count = 'unavailable';
        }
      }
      if (agentsOpen && agentsBlock) agentsBlock.state.textContent = 'Unavailable';
      return;
    }
    const hostRaw = Number(agentsCount);
    const host = Number.isFinite(hostRaw) && hostRaw > 0 ? Math.round(hostRaw) : 0;
    const live = host;
    if (door) {
      door.dataset.visible = 'true';
      const badge = door.querySelector('.unstrata-tool-agents__badge');
      if (badge) {
        badge.textContent = String(live);
        // The seal paints only when something is running; a zero is not information. CSS reads this.
        badge.dataset.count = String(live);
      }
    }
    if (agentsOpen && agentsBlock) {
      agentsBlock.state.textContent = live ? `${live} running` : 'None running';
    }
  }


  function toggleAgents(force) {
    // the robot door is the single control. The frame's own Subagents button is hidden by
    // style, so the click never forwards to it - our panel is the one that opens.
    if (typeof force === 'boolean') {
      setAgentsOpen(force);
    } else {
      setAgentsOpen(!agentsOpen);
    }
    const b = buildAgents();
    anchor(b.box, overlayHost);
    if (agentsOpen) {
      closeInspector();
      closeLogDrawer();
      if (searchBox && searchBox.dataset.open === 'true') searchBox.dataset.open = 'false';
      b.box.dataset.open = 'true';
      void pollAgents();
      void paintRoleBudgets(b.roles);
    } else {
      b.box.dataset.open = 'false';
    }
    if (headTools) {
      const door = headTools.querySelector('.unstrata-tool-agents');
      if (door) door.dataset.open = agentsOpen ? 'true' : 'false';
    }
    paintDrawerFlag();
  }

  function closeAgents() {
    if (!agentsOpen) return;
    setAgentsOpen(false);
    if (agentsBlock) agentsBlock.box.dataset.open = 'false';
    if (headTools) {
      const door = headTools.querySelector('.unstrata-tool-agents');
      if (door) door.dataset.open = 'false';
    }
  }

  function closeEveryDrawer() {
    closeInspector();
    closeLogDrawer();
    closeAgents();
    if (searchBox && searchBox.dataset.open === 'true') searchBox.dataset.open = 'false';
    paintDrawerFlag();
  }


  function placeSensors() {
    /* The docked cards need space reserved in their own containers; nothing is painted over a screen.
       Every step reads markup the frame owns, so each one is guarded: a throw here would reach the
       error plate and blank the screen. A failure only warns. */
    const safe = (label, fn) => {
      try { fn(); } catch (e) { console.warn(`UnStrata: placement step failed (${label})`, e); }
    };
    // the Storage paths are read from the dialog while it is open. The tool switches are not
    // read here at all - the Permissions plate writes them to the host, and the gate gets the answer.
    safe('askHostDirs', () => { void askHostDirs(); });
    // The task list is read once per boot from the host; the board repaints when the answer lands.
    safe('loadTasks', () => { void loadTasks(); });
    safe('sanitizeStoragePaths', sanitizeStoragePaths);
    safe('paintSettingsTab', paintSettingsTab);
  }

  let taskBlock = null;
  /* The task list is the host's file, not this window's storage. The mirror below is what the last
     answer carried; a write posts the list and repaints from the answer, so the board never shows rows
     the host did not accept. */
  let tasks = [];
  let tasksAsked = false;

  const readTasks = () => tasks;

  async function writeTasks(list) {
    const answer = await api.post('/api/tasks/save', { tasks: list });
    if (!answer || answer.ok === false) return false;
    tasks = arr(obj(answer).tasks);
    paintTaskDrawer();
    return true;
  }

  async function loadTasks() {
    if (tasksAsked) return;
    tasksAsked = true;
    const answer = await api.get('/api/tasks');
    if (!answer || answer.ok === false) return;
    tasks = arr(obj(answer).tasks);
    paintTaskDrawer();
  }

  const taskLines = (text) => String(text || '').split('\n')
    .map((l) => l.replace(/^\s*(?:[-*\u2022]|\d+[.)])\s*/, '').trim())
    .filter((l) => l && l.length < 400);

  const LEGACY_PATH = /(?:Documents|%LOCALAPPDATA%|LOCALAPPDATA|APPDATA|C:)\s*\\+\s*Legacy\b(?:\\[^\s"]*)?/i;
  const LEGACY_PATH_G = /(?:Documents|%LOCALAPPDATA%|LOCALAPPDATA|APPDATA|C:)\s*\\+\s*Legacy\b(?:\\[^\s"]*)?/gi;
  const hostDirs = { models: 'Release\\models\\', data: 'Release\\data\\' };
  let hostDirsAsked = false;
  async function askHostDirs() {
    if (hostDirsAsked) return;
    hostDirsAsked = true;
    try {
      const res = await authorizedFetch('/api/runtime', { headers: { accept: 'application/json' }, cache: 'no-store' });
      if (!res.ok) return;
      const models = str(obj(obj(await res.json()).disk).modelsDir);
      if (models) hostDirs.models = models.endsWith('\\') ? models : `${models}\\`;
    } catch { /* the static folders stay */ }
  }
  function sanitizeStoragePaths() {
    const dialog = document.querySelector('.settings-dialog') || document.querySelector('.settings-section');
    if (!dialog) return;
    const walker = document.createTreeWalker(dialog, NodeFilter.SHOW_TEXT, {
      acceptNode: (node) => {
        const text = node.nodeValue || '';
        if (!text || !LEGACY_PATH.test(text)) return NodeFilter.FILTER_REJECT;
        const owner = node.parentElement;
        if (owner && owner.closest('[data-unstrata-ignore="true"]')) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      },
    });
    let node = walker.nextNode();
    while (node) {
      const text = node.nodeValue || '';
      const weights = /model|weight|gguf|download|checkpoint/i.test(text);
      node.nodeValue = text.replace(LEGACY_PATH_G, weights ? hostDirs.models : hostDirs.data);
      node = walker.nextNode();
    }
  }

  function buildTasks() {
    if (taskBlock) return taskBlock;
    const box = document.createElement('section');
    box.className = 'unstrata-tasks';
    box.setAttribute('aria-label', 'Task list');
    const head = document.createElement('div');
    head.className = 'unstrata-tasks__head';
    const title = document.createElement('span');
    title.className = 'unstrata-tasks__title';
    title.textContent = 'Tasks';
    const tally = document.createElement('span');
    tally.className = 'unstrata-tasks__tally';
    const close = document.createElement('button');
    close.className = 'unstrata-tasks__close';
    close.appendChild(spriteIcon('i-x', 13));
    close.addEventListener('click', () => { taskBlock.dataset.open = 'false'; });
    head.append(title, tally, close);
    const list = document.createElement('div');
    list.className = 'unstrata-tasks__list';
    box.append(head, list);
    box.dataset.open = 'false';
    mount(box);
    taskBlock = box;
    return box;
  }

  /* The task drawer beside the rail reads the tasks this layer holds. The Tasks screen is a different
     job - it paints the host's live board - and lives in ./src/native.js. */
  function paintTaskDrawer() {
    const box = taskBlock;
    if (!box) return;
    const list = box.querySelector('.unstrata-tasks__list');
    const tasks = readTasks();
    const done = tasks.filter((t) => t.done).length;
    box.querySelector('.unstrata-tasks__tally').textContent = tasks.length ? `${done}/${tasks.length}` : 'empty';
    list.textContent = '';
    if (!tasks.length) {
      const empty = document.createElement('p');
      empty.className = 'unstrata-tasks__empty';
      empty.textContent = 'Type /plan or /goal in the composer to open a task list.';
      list.appendChild(empty);
      return;
    }
    tasks.forEach((t, i) => {
      const row = document.createElement('div');
      row.className = 'unstrata-tasks__row';
      row.dataset.done = t.done ? 'true' : 'false';
      const mark = document.createElement('button');
      mark.className = 'unstrata-tasks__mark';
      if (t.done) mark.appendChild(spriteIcon('i-check', 13));
      mark.title = t.done ? 'Mark as not done' : 'Mark as done';
      mark.addEventListener('click', () => {
        const all = readTasks();
        if (all[i]) all[i].done = !all[i].done;
        void writeTasks(all);
      });
      const text = document.createElement('span');
      text.className = 'unstrata-tasks__text';
      text.textContent = t.text;
      const drop = document.createElement('button');
      drop.className = 'unstrata-tasks__drop';
      drop.appendChild(spriteIcon('i-trash', 13));
      drop.title = 'Remove this task';
      drop.addEventListener('click', () => {
        const all = readTasks();
        all.splice(i, 1);
        void writeTasks(all);
      });
      row.append(mark, text, drop);
      list.appendChild(row);
    });
  }

  function addTasks(lines) {
    const all = readTasks();
    for (const line of lines) {
      if (!all.some((t) => t.text === line)) all.push({ text: line, done: false });
    }
    tasks = all.slice(0, 40);
    paintTaskDrawer();
    void writeTasks(tasks);
  }

  function openTasks(source) {
    const box = buildTasks();
    box.dataset.open = 'true';
    box.dataset.source = source || 'command';
    placeTasks();
    paintTaskDrawer();
    /* Opening the board is the moment the person wants the host's list, so the door is asked here too;
       loadTasks asks once and repaints when the answer lands. */
    void loadTasks();
  }

  function placeTasks() {
    if (!taskBlock || taskBlock.dataset.open !== 'true') {
      if (taskBlock) unanchor(taskBlock);
      return;
    }
    /* The block is prepended into the composer wrapper, so it sits above the prompt in flow and the
       wrapper grows to carry it. Nothing is clamped against the viewport. */
    anchor(taskBlock, () => document.querySelector('.composerwrap')
      || document.querySelector('.composer')
      || document.querySelector('.chatcol'), 'prepend');
  }

  function watchPlanCommand() {
    document.addEventListener('input', (ev) => {
      const el = ev.target;
      if (!el || el.tagName !== 'TEXTAREA') return;
      const value = String(el.value || '');
      if (!/^\/(plan|goal)\b/i.test(value)) return;
      const rest = value.replace(/^\/(plan|goal)\s*/i, '');
      if (rest.trim()) addTasks(taskLines(rest));
      openTasks('command');
    }, true);
  }
  const SOUND_PROFILES = [
    { id: 'none', label: 'None', file: null },
    { id: 'pie', label: 'Pie', file: '/sounds/Pie.ogg' },
    { id: 'pie_v2', label: 'Pie V2', file: '/sounds/Pie_V2.ogg' },
    { id: 'sun', label: 'Sun', file: '/sounds/Sun.ogg' },
    { id: 'sun_2', label: 'Sun 2', file: '/sounds/Sun_2.ogg' },
  ];
const profileFile = (id) => (SOUND_PROFILES.find((p) => p.id === id) || SOUND_PROFILES[0]).file;

  const SOUNDS_DIR = 'Release\\ui\\sounds';

  async function openSoundsFolder() {
    const answer = obj(await api.post('/api/tools/execute', {
      command: `cmd.exe /c start "" "%CD%\\${SOUNDS_DIR}"`,
      cwd: '.',
      timeout_sec: 5,
    }));
    if (answer && answer.error) {
      flashComposerNote(`Sounds folder: ${SOUNDS_DIR} (the command runner is not answering).`);
      return;
    }
    flashComposerNote(`Sounds folder opened: ${SOUNDS_DIR}`);
  }
  const decodedCues = new Map();
  // The file the last cue was decoded from. The debug probe reads it; an empty string means no cue
  // has been decoded in this session, which the probe reports as 'unprobed'.
  let cueSrc = '';

async function decodeCue(file) {
    if (!file) return null;
    if (decodedCues.has(file)) return decodedCues.get(file);
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return null;
    try {
      const res = await nativeFetch(file, { cache: 'no-store' });
      if (!res.ok) return null;
      const bytes = await res.arrayBuffer();
      const ctx = new Ctx();
      const decoded = await ctx.decodeAudioData(bytes);
      decodedCues.set(file, decoded);
      cueSrc = file;
      setTimeout(() => { try { ctx.close(); } catch { /* already closed */ } }, 500);
      return decoded;
    } catch { return null; }
  }



  async function cueComplete() {
    if (!soundOn || soundProfile === 'none') return;
    const played = await playCue(soundProfile);
    // A profile that cannot be decoded is reported honestly and falls back to the synthetic chime;
    // silence would read as "the answer never landed".
    if (!played) {
      console.warn('[unstrata] sound profile could not be decoded:', profileFile(soundProfile));
      chime();
    }
  }

  /* voiceAvailable is shared state in ./src/state.js, written through setVoiceAvailable. */
  async function probeVoice() {
    if (voiceAvailable !== null) return voiceAvailable;
    try {
      const res = await authorizedFetch('/api/voice/availability', { cache: 'no-store' });
      const data = obj(await res.json());
      setVoiceAvailable(data.available === true);
    } catch { setVoiceAvailable(false); }
    return voiceAvailable;
  }


  /* The recording this window posts is a 16 kHz mono WAV, written by ./audio-io.js out of the
     microphone's PCM. The page used to capture `audio/webm;codecs=opus` with a MediaRecorder and
     decode that blob back into PCM before posting it: a container the host never asked for, a decoder
     this webview does not have to ship, and two conversions between what the microphone heard and the
     bytes Release\bin\whisper-cli.exe is handed. */

  let recording = false;
  let capture = null;
  let silenceTimer = 0;
  /* The stream a capture is holding right now, so a stop that never reaches the capture's own teardown
     can still close its tracks. */
  let liveStream = null;
  /* One devicechange listener for the whole session (audio-io guards against a second one), so a microphone
     plugged in or unplugged refreshes the list the settings pane and the mic button both read. */
  attachChangeListener();
async function startDictation(mic) {
    if (recording) { await stopDictation(mic); return; }
    const opened = await openInput();
    if (!opened.stream) { flashComposerNote(opened.reason); return; }
    const stream = opened.stream;
    liveStream = stream;
    const started = startPcmCapture(stream);
    /* A webview that cannot open an audio context says so in the same place a refused microphone
       says so. The microphone is closed again here, because a capture that never started must not
       leave a live input behind. */
    if (!started.capture) {
      closeStream(stream);
      liveStream = null;
      flashComposerNote(started.reason || 'Dictation cannot capture the microphone on this machine.');
      return;
    }
    capture = started.capture;
    recording = true;
    if (mic) mic.dataset.unstrataRecording = 'true';
    // 30 s of silence closes the capture on its own; the second click closes it immediately.
    silenceTimer = setTimeout(() => { if (recording) void stopDictation(mic); }, 30000);
  }

  /* Stop, encode, post, paste. The four steps live in one function because a recording that ends
     without reaching the host is exactly the silent mic this path exists to remove: the old code
     handed the work to the recorder's own onstop, where a failure could be swallowed by the promise
     chain and never painted. */
  async function stopDictation(mic) {
    if (!recording || !capture) return;
    const running = capture;
    capture = null;
    recording = false;
    clearTimeout(silenceTimer);
    if (mic) mic.dataset.unstrataRecording = 'false';
    closeStream(liveStream);
    liveStream = null;
    let wav = null;
    try {
      wav = await running.stop();
    } catch (err) {
      flashComposerNote(`Dictation could not finish: ${String(err && err.message ? err.message : err)}`);
      return;
    }
    try {
      /* authorizedFetch, not the JSON helper: the body is the WAV itself, and the host's door reads
         the bytes. The token rides along, so the door never has to guess from the Origin header
         whether this came out of its own window. */
      const res = await authorizedFetch('/api/voice/transcribe', {
        method: 'POST',
        headers: { 'content-type': 'audio/wav' },
        body: wav,
      });
      const data = obj(await res.json());
      const text = str(data.text).trim();
      if (!text) {
        flashComposerNote(str(data.reason || 'whisper returned nothing for this recording.'));
        return;
      }
      const field = document.querySelector('.st-composer textarea') || document.querySelector('textarea');
      if (!field) return;
      const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set;
      const next = `${field.value}${field.value && !/\s$/.test(field.value) ? ' ' : ''}${text}`;
      if (setter) setter.call(field, next);
      else field.value = next;
      field.dispatchEvent(new Event('input', { bubbles: true }));
      field.focus();
    } catch (err) {
      flashComposerNote(`Transcription failed: ${String(err && err.message ? err.message : err)}`);
    }
  }

  /* The memories and directive panels are gone with the run drawer's Knowledge doors: Notes is the one
     unified store for notes, knowledge and project directives, so no second slide-out editor stands
     over data\memories and no dead export remains behind a tile that was removed. */

  /* Skills are the frame's own screen at #/skills, which the sidebar dock tile navigates to; this
     layer keeps no second skills panel, so there is no dead export and no placeholder behind a tile. */

  /* Block 3: the composer strip's METRICS table, its twelve switches' state (readTelemetry /
     writeTelemetry / telemetryShown), buildTelemetry and the SSE frame painter are gone with the strip.
     speedNumbers stays: the Monitor screen's rate tiles read it, one calculator, two readers. */

  function speedNumbers(data) {
    const totals = obj(data.totals);
    const hardware = obj(data.hardware);
    const tps = num(data.outputTps ?? hardware.outputTps, null);
    const decodeMs = num(totals.decodeMs, null);
    const promptMs = num(totals.promptMs, null);
    const tokensOut = num(totals.tokensOut, null);
    const tokensIn = num(totals.tokensIn, null);
    const decode = decodeMs && decodeMs > 0 && tokensOut
      ? Math.round(tokensOut / (decodeMs / 1000))
      : (tps && tps > 0 ? Math.round(tps) : null);
    const prefill = promptMs && promptMs > 0 && tokensIn
      ? Math.round(tokensIn / (promptMs / 1000))
      : (() => {
        // The host answers the prompt rate directly as `prefillTps`/`promptTps`; a prompt nobody timed
        // stays null rather than becoming a rate the screen invented.
        const direct = num(data.prefillTps ?? data.promptTps ?? hardware.prefillTps, null);
        return direct && direct > 0 ? Math.round(direct) : null;
      })();
    return { decode, prefill };
  }

  /* The poll that belongs to this file: the robot door. It reads the transport in
     ./api-client.js and paints the badge this file owns. */
export async function pollAgents() {
    const data = obj(await api.get('/api/agent/pending'));
    // The host owns availability and the pending list. There is no second `agents` key to repair
    // in the browser: an unavailable answer is rendered as unavailable, never as an empty success.
    agentsAvailable = data.available === true;
    const pending = agentsAvailable ? arr(data.pending) : [];
    setAgentsCount(pending.length);
    paintAgentBadge();
    if (!agentsOpen) return;
    const b = buildAgents();
    b.state.textContent = !agentsAvailable ? 'Unavailable' : (pending.length ? `${pending.length} running` : 'None running');
    b.list.textContent = '';
    if (!agentsAvailable) {
      const empty = document.createElement('div');
      empty.className = 'unstrata-agents__empty';
      empty.textContent = 'Subagent status is unavailable in this build.';
      b.list.appendChild(empty);
      return;
    }
    if (!pending.length) {
      const empty = document.createElement('div');
      empty.className = 'unstrata-agents__empty';
      empty.textContent = 'No subagents are running in this chat.';
      b.list.appendChild(empty);
      return;
    }
    for (const a of pending) {
      const row = document.createElement('div');
      row.className = 'unstrata-agents__row';
      const name = document.createElement('span');
      name.className = 'unstrata-agents__name';
      name.textContent = str(a.name || a.title || a.id || 'Subagent');
      const status = document.createElement('span');
      status.className = 'unstrata-agents__status';
      status.textContent = str(a.status || a.state || 'running');
      row.append(name, status);
      b.list.appendChild(row);
    }
  }
export { lockSettings, overlayHost, applyDrawerWidth, referenceDrawerWidth, openPanel, paintDrawerFlag, agoLabel, pad2, clockOf, formatStamp, toggleAgents, closeEveryDrawer, placeSensors, taskLines, addTasks, openTasks, placeTasks, watchPlanCommand, SOUND_PROFILES, profileFile, openSoundsFolder, decodeCue, cueComplete, probeVoice, startDictation, writeDrawerWidth, taskBlock, cueSrc, recording, speedNumbers };

/* UI polish: the Console and Subagents tiles left the top bar, so the two drawers answer through
   window hooks. The harness and any future door drive the same toggle the tiles used; the state,
   the exclusivity and the locked-close law all stay in this module. */
window.unstrataToggleAgents = () => { toggleAgents(); };


