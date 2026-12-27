/* The theme engine (Workstation Theme Studio on top of the Phase UI-1 monochrome pivot). A classic
   script, mounted in <head> before the sheets, so the theme is on the root before the first frame is
   painted.

    The studio keeps the two canonical pure-achromatic presets - OLED Black (#000000 canvas) and Pure
    White (#ffffff canvas); the five curated palettes of an earlier studio (Graphite, Warm Paper,
     Amber, Nordic Ice) are retired and migrate to the side they lived in. ./tokens.css declares
     every ladder under `html[data-theme]`; this script moves the root between the two presets and
    frame in step, remembers where each family (dark or light) left off so the header's quick toggle is
    deterministic, and owns the view choices that ride browser storage and the host's `ui_prefs.json`:
    the palette, the scheme it belongs to, and the two family memories. */
(() => {
  'use strict';

  const SCHEME_CACHE = 'unstrata.scheme.v1';
  const THEME_CACHE = 'unstrata.theme.v1';
  const LAST_DARK_CACHE = 'unstrata.last_dark.v1';
  const LAST_LIGHT_CACHE = 'unstrata.last_light.v1';
  const FONT_CACHE = 'unstrata.font_family';
  const FONT_FAMILIES = ['Inter', 'Open Sans'];
  /* Faces registered from `fonts/` at boot, plus any installed family the person typed. The two shipped
     faces above stay first in the list, so the band always offers the author's own type. */
  let localFamilies = [];
  const root = document.documentElement;

  /* ---------- the seven curated presets ----------
     Each entry carries the palette id the token ladder names, the family the root's `data-theme`
     lands on (the native frame and the form controls follow it), the canvas for the first paint and
     the titlebar, the body ink the titlebar rides, and the accent the swatch dot rings itself with.
     The two canonical presets are strictly achromatic: OLED Black is #000000 canvas with white ink,
     Pure White is #ffffff canvas with black ink. */
  const THEMES = {
    'oled-black': { family: 'dark', bg: '#000000', ink: '#ffffff', accent: '#ffffff', label: 'OLED Black' },
    'pure-white': { family: 'light', bg: '#ffffff', ink: '#000000', accent: '#000000', label: 'Pure White' },
  };
  /* Night Stage C: the studio retired five palettes (Graphite, Warm Paper, Emerald, Amber, Nordic
     Ice). A window that stored one of them lands cleanly on the side it lived in - warm-paper on
     the light side, the four dark accents on the dark side - so no stored preference is ever
     dropped and no first frame ever paints a colour the ladder no longer declares. */
  const RETIRED_TO_FAMILY = {
    'graphite': 'dark',
    'warm-paper': 'light',
    'emerald': 'dark',
    'amber': 'dark',
    'nordic-ice': 'dark',
  };
  function migrateThemeId(id) {
    if (THEMES[id]) return id;
    const family = RETIRED_TO_FAMILY[id];
    if (family === 'light') return 'pure-white';
    if (family === 'dark') return 'oled-black';
    return '';
  }
  /* The two scheme families the quick toggle and the rail sheet name, each a fact about the ladder the
     root lands on: the canvas colour for the native frame and the titlebar. */
  const SCHEMES = {
    dark: { id: 'oled-black', bg: '#000000', ink: '#ffffff' },
    light: { id: 'pure-white', bg: '#ffffff', ink: '#000000' },
  };

  function readScheme() {
    try {
      const raw = localStorage.getItem(SCHEME_CACHE);
      if (raw === 'light' || raw === 'dark') return raw;
    } catch { /* storage is off */ }
    const declared = (document.querySelector('meta[name="color-scheme"]') || {}).content || '';
    return declared.includes('light') ? 'light' : 'dark';
  }

  /* The palette this window left. A stored id lands only when the ladder knows it; a window that
     predates the studio derives its palette from the scheme record it already carried. */
  function readTheme() {
    try {
      const raw = localStorage.getItem(THEME_CACHE);
      const migrated = raw ? migrateThemeId(raw) : '';
      if (migrated) return migrated;
    } catch { /* storage is off */ }
    return readScheme() === 'light' ? 'pure-white' : 'oled-black';
  }

  /* A family memory lands only when the ladder knows it AND it belongs to that family, so a stale or
     crossed id can never move the quick toggle onto the wrong side of the canvas. */
  function readFamilyEnd(cache, family, fallback) {
    try {
      const raw = localStorage.getItem(cache);
      if (raw && THEMES[raw] && THEMES[raw].family === family) return raw;
    } catch { /* storage is off */ }
    return fallback;
  }

  let palette = readTheme();
  let scheme = THEMES[palette].family;
  let lastDarkTheme = readFamilyEnd(LAST_DARK_CACHE, 'dark', 'oled-black');
  let lastLightTheme = readFamilyEnd(LAST_LIGHT_CACHE, 'light', 'pure-white');
  let fontFamily = 'Inter';

  /* ---------- the switch: one timer, never during a drag ---------- */

  let themeSwitchTimer = null;
  let dragging = false;

  // A scheme move opens a short window in which colour transitions are on (`html.theme-switching` in
  // ./unstrata-tokens.css). One timer owns the window; a second move inside it re-arms the same timer
  // instead of stacking another.
  function markSwitching() {
    if (dragging) return;
    root.classList.add('theme-switching');
    clearTimeout(themeSwitchTimer);
    themeSwitchTimer = setTimeout(() => {
      root.classList.remove('theme-switching');
      themeSwitchTimer = null;
    }, 260);
  }

  // A live drag must paint instantly: while a control is being moved, the transition window stays
  // closed and the value lands in the same frame as the pointer.
  function holdDrag(on) {
    dragging = !!on;
    if (dragging) {
      clearTimeout(themeSwitchTimer);
      themeSwitchTimer = null;
      root.classList.remove('theme-switching');
    }
  }

  /* ---------- range tracks: one helper for every slider ---------- */

  function clamp(v, lo, hi) {
    if (!Number.isFinite(v)) return lo;
    return Math.min(hi, Math.max(lo, v));
  }

  function syncRangeTrack(input) {
    if (!input || input.type !== 'range') return;
    const lo = Number.isFinite(Number(input.min)) ? Number(input.min) : 0;
    const hi = Number.isFinite(Number(input.max)) ? Number(input.max) : 100;
    const span = hi - lo;
    const value = Number.isFinite(Number(input.value)) ? Number(input.value) : lo;
    const pct = span > 0 ? clamp((value - lo) / span, 0, 1) : 0;
    input.style.setProperty('--pct', pct.toFixed(4));
  }

  function syncAllRanges() {
    if (!document.body) return;
    for (const input of document.querySelectorAll('input[type="range"]')) syncRangeTrack(input);
  }

  /* HOTFIX: a slider built AFTER the boot paint (the Audio pane's Cue volume, a late drawer row)
     carried no `--pct` until its first input event, so the track's fill layer fell back to its
     zero width and a stray accent block stayed parked at the left edge of the track while the
     thumb sat elsewhere. One document observer seats the variable the moment any range input
     enters the tree, in the same frame the pane paints it. The fast path keeps the callback cheap:
     added nodes that are not elements, and subtrees without a range input, cost one matches call. */
  function watchLateRanges() {
    if (!document.body || typeof MutationObserver !== 'function') return;
    const observer = new MutationObserver((records) => {
      for (const record of records) {
        for (const node of Array.from(record.addedNodes)) {
          if (!node || node.nodeType !== 1) continue;
          const el = node;
          if (el.matches && el.matches('input[type="range"]')) {
            syncRangeTrack(el);
          } else if (el.querySelector && el.querySelector('input[type="range"]')) {
            for (const input of el.querySelectorAll('input[type="range"]')) syncRangeTrack(input);
          }
        }
      }
    });
    observer.observe(document.body, { childList: true, subtree: true });
  }
  if (document.body) watchLateRanges();
  else document.addEventListener('DOMContentLoaded', watchLateRanges, { once: true });

  // The fill follows the thumb on an `input` event, and on a value a scheme set programmatically:
  // `syncAllRanges` runs after every paint, so a slider the engine moved reads filled too.
  document.addEventListener('input', (event) => {
    const target = event.target;
    if (target && target.type === 'range') syncRangeTrack(target);
  }, true);

  /* ---------- the clickable number beside every slider ----------
     A slider's readout is a door, not a caption: it reads interactive, and a press replaces the number
     with a small numeric field in the same box. Enter or a blur commits the value - clamped to the
     slider's own range and snapped to its step - and the slider answers the change through its own
     `input` event, so the handler that owns the row, the fill and the CSS variable all move together.
     Escape puts the number back and touches nothing; the key is stopped here so it never reaches the
     Escape owners in ./src/shortcuts.js and never closes the sheet the edit is living in. */
  function numericEdit(readout, input) {
    if (!readout || !input || input.type !== 'range') return readout;
    readout.classList.add('st-num');
    if (readout.dataset.stNumWire === '1') return readout;
    readout.dataset.stNumWire = '1';
    readout.setAttribute('tabindex', '0');
    readout.setAttribute('role', 'button');
    if (!readout.getAttribute('aria-label')) {
      readout.setAttribute('aria-label', `Edit ${input.getAttribute('aria-label') || 'value'}`);
    }

    function open() {
      if (readout.dataset.editing === '1') return;
      const lo = Number.isFinite(Number(input.min)) ? Number(input.min) : 0;
      const hi = Number.isFinite(Number(input.max)) ? Number(input.max) : 100;
      const step = Number.isFinite(Number(input.step)) && Number(input.step) > 0 ? Number(input.step) : 1;
      const original = readout.textContent;
      // The unit the readout carries (`%`, ` px`, ` s`) is kept, so a committed number reads the same
      // shape it had before the press rather than as a bare digit.
      const unit = original.replace(/[-\d.]+/, '');
      const editor = document.createElement('input');
      editor.type = 'number';
      editor.className = 'st-num__edit';
      editor.min = String(lo);
      editor.max = String(hi);
      editor.step = String(step);
      editor.value = String(Number(input.value));
      editor.setAttribute('aria-label', input.getAttribute('aria-label') || 'Value');
      readout.dataset.editing = '1';
      readout.textContent = '';
      readout.appendChild(editor);
      editor.focus();
      editor.select();

      let settled = false;
      function finish(apply) {
        if (settled) return;
        settled = true;
        let value = Number(input.value);
        if (apply) {
          const raw = Number(editor.value);
          value = Number.isFinite(raw) ? clamp(raw, lo, hi) : Number(input.value);
          if (!Number.isFinite(value)) value = lo;
          value = Number((Math.round(value / step) * step).toFixed(6));
          input.value = String(value);
          // The row's own handler answers this event: it writes the readout, the state and the CSS var.
          input.dispatchEvent(new Event('input', { bubbles: true }));
        }
        if (editor.parentNode === readout) readout.removeChild(editor);
        delete readout.dataset.editing;
        if (apply) {
          // A handler that already rewrote the readout wins; an empty one gets the number back.
          if (readout.textContent === '') readout.textContent = String(value) + unit;
        } else {
          readout.textContent = original;
        }
      }

      editor.addEventListener('keydown', (event) => {
        if (event.key === 'Enter') {
          event.preventDefault();
          event.stopPropagation();
          finish(true);
        } else if (event.key === 'Escape') {
          event.preventDefault();
          event.stopPropagation();
          finish(false);
        }
      });
      editor.addEventListener('blur', () => finish(true));
    }

    readout.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      open();
    });
    readout.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        event.stopPropagation();
        open();
      }
    });
    return readout;
  }

  /* ---------- the typeface choice ----------
     Two local faces ship in `fonts/`: Inter is the interface, Open Sans is the alternative. Anything else
     the person drops into that folder (.ttf, .otf, .woff2) is registered as an @font-face by
     ./src/fonts.js and offered here by name, and a family already installed on Windows can be typed into
     the Appearance field - the root's inline stack is what makes it live, no rebuild and no reload.
     The same stack paints the transcript: `--st-font-chat` is written from this choice, so the chat text
     is never left on a host-named generic the person never picked. */

  /* A family name is painted into an inline CSS value, so it is a word, not a declaration: no quotes,
     semicolons, braces or parentheses can reach the root's style through this door. */
  const FAMILY_SAFE = /^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$/;

  function familyList() {
    const seen = new Set();
    const out = [];
    /* One family is one pill. A face registered from a file spells itself the way the FILE is spelled, so
       `OpenSans.ttf` once arrived as a second pill beside the shipped `Open Sans`: the same ink under two
       words, and no way to tell from the pane which one the window was painting. The key therefore ignores
       case AND spacing, and the first spelling always wins - which is the author's own, because the two
       shipped faces are concatenated before the folder's. */
    const keyOf = (name) => String(name || '').trim().toLowerCase().replace(/\s+/g, '');
    for (const family of FONT_FAMILIES.concat(localFamilies)) {
      const name = String(family || '').trim();
      const key = keyOf(name);
      if (!name || !FAMILY_SAFE.test(name) || seen.has(key)) continue;
      seen.add(key);
      out.push(name);
    }
    const chosen = keyOf(fontFamily);
    if (chosen && !seen.has(chosen)) out.push(fontFamily);
    return out;
  }

  function cleanFamily(name) {
    const value = String(name || '').trim().replace(/["'`;(){}]/g, '');
    return FAMILY_SAFE.test(value) ? value : '';
  }

  function readFontChoice() {
    try {
      const raw = localStorage.getItem(FONT_CACHE);
      if (!raw) return 'Inter';
      return cleanFamily(JSON.parse(raw)) || 'Inter';
    } catch { return 'Inter'; }
  }

  function paintFont(family) {
    const name = cleanFamily(family);
    fontFamily = name || 'Inter';
    /* The chosen face leads, the two shipped faces back it up: a typed name this machine does not have
       still lands on Inter rather than on the browser's default serif. The transcript reads the same
       stack, which is what removes the old "chat text system" split between the interface and the chat. */
    const stack = `"${fontFamily}", "Inter", "Open Sans", -apple-system, BlinkMacSystemFont, sans-serif`;
    root.style.setProperty('--st-font-sans', stack);
    root.style.setProperty('--st-font', stack);
    root.style.setProperty('--st-font-chat', stack);
    /* Stage 4B: the unprefixed alias too. Every screen reads the chosen face through the prefixed
       roles above; `--font-sans` on the documentElement is the plain-name door the task contract
       names, so anything reading either spelling lands on the same stack in the same frame. */
    root.style.setProperty('--font-sans', stack);
    return fontFamily;
  }

  function chooseFontFamily(family) {
    const name = paintFont(family);
    try { localStorage.setItem(FONT_CACHE, JSON.stringify(name)); } catch { /* storage is off */ }
    /* The cache makes the first paint fast; the host record makes it survive a wiped profile. */
    void apiFetch('/api/fonts', 'POST', { family: name });
    document.dispatchEvent(new CustomEvent('unstrata-font', { detail: { family: name } }));
    return name;
  }

  /* The faces ./src/fonts.js registered from `fonts/`. The list re-paints the root stack so a face that
     only exists as a file becomes usable the moment the folder answer lands. */
  function acceptLocalFamilies(list) {
    /* The same spelling rule as the list below: a file named after a face this release already declares
       adds no family, so it never reaches the band as a second pill of ink the person already has. */
    const shipped = new Set(FONT_FAMILIES.map((name) => name.toLowerCase().replace(/\s+/g, '')));
    localFamilies = (Array.isArray(list) ? list : [])
      .map(cleanFamily)
      .filter((name) => name && !shipped.has(name.toLowerCase().replace(/\s+/g, '')));
    paintFont(fontFamily);
    document.dispatchEvent(new CustomEvent('unstrata-font-faces', { detail: { faces: familyList() } }));
    return familyList();
  }

  /* ---------- the wire ----------
     This sheet paints the canvas before the module graph loads, so it carries its own thin transport
     rather than importing ./src/api-client.js: a canvas colour must not wait on a module fetch. */
  async function apiFetch(path, method, body) {
    try {
      const token = typeof window.__UNSTRATA_BOOT_TOKEN__ === 'string' ? window.__UNSTRATA_BOOT_TOKEN__ : '';
      const headers = { 'content-type': 'application/json' };
      if (token) headers['x-unstrata-token'] = token;
      const res = await fetch(path, method === 'GET'
        ? { method: 'GET', headers }
        : { method, headers, body: JSON.stringify(body || {}) });
      const answer = await res.json().catch(() => null);
      if (!res.ok) {
        return { ok: false, status: res.status, error: (answer && answer.error) || 'the host refused' };
      }
      if (!answer || typeof answer !== 'object') return { ok: false, status: res.status, error: 'the host answered without a body' };
      return answer;
    } catch {
      return { ok: false, status: 0, error: 'the host is not answering' };
    }
  }

  let lastCaption = '';

  // The window's own caption follows the canvas. One POST per distinct theme, so a repaint of the
  // same theme does not ask the host again.
  async function paintTitlebar(name, t) {
    const key = `${palette}|${name}`;
    if (key === lastCaption) return;
    lastCaption = key;
    await apiFetch('/api/titlebar', 'POST', { color: t.bg, text: t.ink, scheme: name, palette });
  }

  /* The native frame, when this page runs inside one. Tauri hands the webview a small window API; the
     real window's title bar is the same fact the meta tag carries, so the seam under it follows the
     canvas instead of staying whatever the window was created with. Every call is inside a try: a plain
     browser tab, an older host, or a window API that is not exposed must never cost a paint. */
  let nativeFrame = '';
  let nativeWin = null;
  let nativeCaption = false;

  function syncNativeFrame(name, bg) {
    if (name === nativeFrame) return;
    nativeFrame = name;
    try {
      const tauri = typeof window === 'undefined' ? null : window.__TAURI__;
      if (!tauri) return;
      const ns = tauri.window || (tauri.core && tauri.core.window);
      if (!ns || typeof ns.getCurrentWindow !== 'function') return;
      if (!nativeWin) nativeWin = ns.getCurrentWindow();
      const win = nativeWin;
      if (!win) return;
      if (!nativeCaption && typeof win.setTitle === 'function') {
        nativeCaption = true;
        void win.setTitle('UnStrata_V2');
      }
      if (typeof win.setTheme === 'function') void win.setTheme(name === 'light' ? 'Light' : 'Dark');
      if (typeof win.setBackgroundColor === 'function') void win.setBackgroundColor(bg);
    } catch {
      nativeFrame = '';
      nativeWin = null;
      /* the native frame is a bonus; the page paints without it */
    }
  }

  /* The single paint. The ladders themselves are the cascade's: ./tokens.css declares every palette
     under `html[data-theme]` and `html[data-palette]`, so this function only moves the root between
     them and syncs the facts that live outside the document - the meta tags, the native frame and the
     titlebar caption. */
  function paint(opts = {}) {
    const t = THEMES[palette];
    markSwitching();
    root.dataset.theme = scheme;
    root.dataset.palette = palette;
    root.style.setProperty('color-scheme', scheme);
    /* The boot script paints a canvas inline so the first frame is never white; once the theme is
       known, the inline value follows the theme rather than the request. */
    root.style.backgroundColor = t.bg;
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', t.bg);
    const canvas = document.querySelector('meta[name="color-scheme"]');
    if (canvas) canvas.setAttribute('content', scheme);
    syncNativeFrame(scheme, t.bg);
    syncAllRanges();
    if (opts.host !== false) void paintTitlebar(scheme, t);
    return true;
  }

  /* Where this family left off: the palette the root is painting now is remembered under its own
     family, so the quick toggle can restore the exact theme the person last chose on that side. */
  function rememberFamilyEnd() {
    const t = THEMES[palette];
    if (!t) return;
    if (t.family === 'dark') lastDarkTheme = palette;
    else lastLightTheme = palette;
  }

  function writeCaches() {
    try {
      localStorage.setItem(SCHEME_CACHE, scheme);
      localStorage.setItem(THEME_CACHE, palette);
      localStorage.setItem(LAST_DARK_CACHE, lastDarkTheme);
      localStorage.setItem(LAST_LIGHT_CACHE, lastLightTheme);
    } catch { /* storage is off */ }
  }

  /* One palette move: the root carries the palette id and the family it belongs to, the caches and
     the host's record take all four facts, and both events announce - `unstrata-theme` for the
     panes that read the palette, `unstrata-scheme` for the ones that read the family. */
  function setPalette(id, opts = {}) {
    /* Night Stage C: an unknown or retired id lands on the side it lived in, and only an id the
       ladder never knew at all falls back to the scheme the window already carries. */
    const next = migrateThemeId(id) || (scheme === 'light' ? 'pure-white' : 'oled-black');
    const t = THEMES[next];
    const changed = next !== palette || t.family !== scheme;
    rememberFamilyEnd();
    palette = next;
    scheme = t.family;
    if (changed || opts.force) {
      writeCaches();
      paint(opts);
      document.dispatchEvent(new CustomEvent('unstrata-theme', { detail: { theme: palette, family: scheme } }));
      document.dispatchEvent(new CustomEvent('unstrata-scheme', { detail: { scheme } }));
      /* The host's record: the palette, its family and the two family memories land in
         `ui_prefs.json` behind /api/ui/settings, so a cold restart boots into the exact theme this
         window left. A silent host is not an error here - the caches still hold the choice. */
      void apiFetch('/api/ui/settings', 'POST', { scheme, theme: palette, lastDarkTheme, lastLightTheme });
    }
    return palette;
  }

  /* The scheme door, now a family door: moving to `light` lands on the last palette this window chose
     on the light side (Pure White by default), moving to `dark` restores the exact last dark palette.
     The header's quick toggle and the rail sheet both read this door, so one press is one decision. */
  function setScheme(name, opts = {}) {
    const family = name === 'light' ? 'light' : 'dark';
    if (family === scheme && THEMES[palette] && THEMES[palette].family === family && !opts.force) {
      return palette;
    }
    rememberFamilyEnd();
    const target = family === 'dark' ? lastDarkTheme : lastLightTheme;
    return setPalette(THEMES[target] && THEMES[target].family === family ? target : (family === 'dark' ? 'oled-black' : 'pure-white'), opts);
  }

  /* The header's sun/moon tile: flip the family, and the family door restores the exact palette this
     side left off on - OLED Black or Pure White, the two ladders the studio kept. */
  function themeToggle() {
    return setScheme(scheme === 'light' ? 'dark' : 'light');
  }

  /* ---------- the Appearance sheet on the rail door ----------
     One compact plate of quick controls over the monochrome design: the scheme and the interface face.
     It never closes on a press inside it - a scheme move or a font choice lands while the sheet stays
     open and stays where it was. */

  let menu = null;
  let button = null;

  function themeControl() {
    /* The door is the nav axis's own row. `#theme-toggle` is kept as a fallback for a frame that still
       ships one. */
    return document.querySelector('.nav__theme') || document.querySelector('#theme-toggle');
  }

  // The popover mounts on `document.body`, never inside the rail: on the body it is one plate over the
  // whole page, and it is placed by the button's real rectangle.
  function menuHost() {
    return document.body;
  }

  /* The anchored layer lives inside `documentElement.style.zoom`, so a visual rectangle divided by the
     zoom is the coordinate space a fixed plate is placed in. Same arithmetic ./src/dom.js uses. */
  function zoomFactor() {
    const raw = Number(document.documentElement.style.zoom);
    return Number.isFinite(raw) && raw > 0 ? raw : 1;
  }

  function placeMenu(pop) {
    if (!button || !pop) return;
    const zoom = zoomFactor();
    const rect = button.getBoundingClientRect();
    const viewW = window.innerWidth / zoom;
    const viewH = window.innerHeight / zoom;
    const gap = 8;
    const left = rect.left / zoom;
    const top = rect.top / zoom;
    const width = pop.offsetWidth || 236;
    const height = pop.offsetHeight || 200;
    pop.style.left = Math.max(gap, Math.min(viewW - width - gap, left)) + 'px';
    // The door sits at the bottom of the rail, so the plate opens upward from the button's top edge.
    // A plate taller than the room above the button sits on the bottom edge instead of being cut off.
    const room = top - gap - 8;
    pop.style.bottom = height <= room ? (viewH - top + gap) + 'px' : gap + 'px';
  }

  /* One scheme item: a swatch of the canvas, the scheme's name, and the pressed state. The swatch is
     the scheme's own bg, so the plate reads as a picture of the two canvases it can move between. */
  function schemeItem(name, label) {
    const s = SCHEMES[name];
    const item = document.createElement('button');
    item.type = 'button';
    item.className = 'unstrata-palette-pop__item';
    item.dataset.scheme = name;
    item.setAttribute('aria-pressed', scheme === name ? 'true' : 'false');
    const swatch = document.createElement('span');
    swatch.className = 'unstrata-palette-pop__swatch';
    swatch.style.background = s.bg;
    swatch.style.borderColor = s.ink;
    const text = document.createElement('span');
    text.textContent = label;
    item.append(swatch, text);
    item.addEventListener('click', () => {
      setScheme(name);
      syncSheet();
    });
    return item;
  }

  /* The sheet is re-read from the live choice after every control, because it stays open while the
     person walks through it: the pressed scheme and the pressed face read the same facts the
     Appearance cards read. Nothing is rebuilt, so the plate never re-arrives and never moves. */
  function syncSheet() {
    if (!menu) return;
    for (const item of menu.querySelectorAll('.unstrata-palette-pop__item[data-scheme]')) {
      item.setAttribute('aria-pressed', item.dataset.scheme === scheme ? 'true' : 'false');
    }
    for (const pill of menu.querySelectorAll('.unstrata-palette-pop__font')) {
      pill.setAttribute('aria-pressed', pill.dataset.font === fontFamily ? 'true' : 'false');
    }
  }

  function paintMenu(btn) {
    closeMenu();
    const host = menuHost();
    if (!host) return;
    const pop = document.createElement('div');
    pop.className = 'unstrata-palette-pop fade-in';
    pop.setAttribute('role', 'menu');
    pop.setAttribute('aria-label', 'Appearance');

    const title = document.createElement('div');
    title.className = 'unstrata-palette-pop__title';
    title.textContent = 'Appearance';
    pop.appendChild(title);

    pop.appendChild(schemeItem('dark', 'Dark'));
    pop.appendChild(schemeItem('light', 'Light'));

    const fonts = document.createElement('div');
    fonts.className = 'unstrata-pop__fonts';
    fonts.setAttribute('role', 'group');
    fonts.setAttribute('aria-label', 'Font family');
    for (const family of familyList()) {
      const pill = document.createElement('button');
      pill.type = 'button';
      /* A face pill is a segment of the band, not a toggle: the word IS the choice, and the pressed
         segment is the face the root is painting. */
      pill.className = 'unstrata-palette-pop__font';
      pill.dataset.font = family;
      pill.textContent = family;
      pill.setAttribute('aria-pressed', family === fontFamily ? 'true' : 'false');
      /* A font press paints the stack in this frame and the sheet stays open, exactly like a scheme
         move: the plate is a control surface, not a menu that dismisses itself. */
      pill.addEventListener('click', () => {
        chooseFontFamily(family);
        syncSheet();
      });
      fonts.appendChild(pill);
    }
    pop.appendChild(fonts);

    const line = document.createElement('div');
    line.className = 'unstrata-palette-pop__note';
    line.textContent = 'Seven workstation themes. The full swatch band lives in App Settings / Appearance; the family and the face ride this window.';
    pop.appendChild(line);

    host.appendChild(pop);
    menu = pop;
    button = btn;
    if (btn) btn.setAttribute('aria-expanded', 'true');
    placeMenu(pop);
  }

  function closeMenu() {
    if (menu) {
      menu.classList.add('fade-out');
      const dying = menu;
      menu = null;
      setTimeout(() => { if (dying.parentNode) dying.parentNode.removeChild(dying); }, 140);
    }
    if (button) button.setAttribute('aria-expanded', 'false');
  }

  function openMenu(btn) {
    if (!btn) return;
    registerEscape();
    btn.dataset.unstrataPalette = '1';
    btn.setAttribute('aria-haspopup', 'menu');
    paintMenu(btn);
  }

  function wireThemeButton(el) {
    if (!el || el.dataset.unstrataPaletteWire === '1') return;
    el.dataset.unstrataPaletteWire = '1';
    el.setAttribute('aria-haspopup', 'menu');
    el.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      if (menu) closeMenu();
      else openMenu(el);
    });
  }

  let escapeOwner = false;

  /* `registerEscapeOwner(name, isOpen, close)` takes the two halves separately: the sheet is asked
     whether it is open, and only then told to close. The chord table arrives with the module graph,
     which is later than this script, so the owner is registered on the first open as well. */
  function registerEscape() {
    if (escapeOwner) return;
    if (!window.unstrataChords || typeof window.unstrataChords.registerEscapeOwner !== 'function') return;
    escapeOwner = true;
    window.unstrataChords.registerEscapeOwner('palette-menu', () => !!menu, closeMenu);
  }

  function mountChrome() {
    registerEscape();
    const control = themeControl();
    if (control) {
      window.unstrataPaletteWireTheme(control);
      control.setAttribute('aria-expanded', 'false');
    }
    document.addEventListener('click', (event) => {
      if (!menu) return;
      if (menu.contains(event.target)) return;
      if (button && button.contains(event.target)) return;
      closeMenu();
    }, true);
    /* A resize or a route switch moves the button the plate is anchored to, so the plate follows the
       button instead of closing. Only a click outside the plate and the door, a second press of the
       door, or Escape ends the sheet - a control inside it never dismisses it. */
    window.addEventListener('resize', () => { if (menu) placeMenu(menu); });
    window.addEventListener('hashchange', () => {
      if (!menu) return;
      if (button && document.contains(button)) placeMenu(menu);
      else closeMenu();
    });
    syncAllRanges();
  }

  if (document.body) mountChrome();
  else document.addEventListener('DOMContentLoaded', mountChrome, { once: true });

  /* ---------- the boot paint: before the first frame ----------
     The two view choices are read before the first frame: the scheme this window left and the typeface
     it last chose. The first paint is therefore already the window the person left, and no request is
     needed to know what colour the canvas is. */
  paintFont(readFontChoice());
  paint({ host: true });

  /* ---------- the host's record: `ui_prefs.json` behind /api/ui/settings ----------
     The boot paint above reads the localStorage cache, so the first frame never waits on the host and
     the canvas is already the scheme this window left. This is the other half of the contract: the
     host's file is the RECORD and the cache is only the speed. One GET brings back the scheme this
     window last chose; when it differs from what the cache painted, the window moves to the host's
     answer and rewrites the cache, so the next boot is already right before any answer lands. A host
     that does not answer changes nothing: the cache keeps painting what it holds. */
  async function syncThemeFromHost() {
    const answer = await apiFetch('/api/ui/settings', 'GET');
    if (!answer || answer.ok === false) return;
    const body = answer.data && typeof answer.data === 'object' ? answer.data : answer;
    /* The family memories land first: the quick toggle restores them, and a window whose caches forgot
       must not restore the wrong side of the canvas. */
    if (body && typeof body.lastDarkTheme === 'string' && THEMES[body.lastDarkTheme] && THEMES[body.lastDarkTheme].family === 'dark') {
      lastDarkTheme = body.lastDarkTheme;
    }
    if (body && typeof body.lastLightTheme === 'string' && THEMES[body.lastLightTheme] && THEMES[body.lastLightTheme].family === 'light') {
      lastLightTheme = body.lastLightTheme;
    }
    const stored = body && typeof body.theme === 'string' && THEMES[body.theme] ? body.theme : null;
    if (stored) {
      if (stored !== palette) setPalette(stored);
      return;
    }
    const schemeStored = body && (body.scheme === 'dark' || body.scheme === 'light') ? body.scheme : null;
    if (schemeStored && schemeStored !== scheme) setScheme(schemeStored);
  }
  void syncThemeFromHost();

  async function syncFontFromHost() {
    const answer = await apiFetch('/api/fonts', 'GET');
    if (!answer || answer.ok === false) return;
    const family = typeof answer.family === 'string' ? cleanFamily(answer.family) : '';
    if (!family) return;
    paintFont(family);
    try { localStorage.setItem(FONT_CACHE, JSON.stringify(family)); } catch { /* storage is off */ }
  }
  void syncFontFromHost();

  /* ---------- the hooks the modules read ----------
     The Appearance sheet on the rail door and the Appearance cards in settings are two views of one
     choice: every door here writes the same fact, so a press in the rail and a press in Settings are
     one decision, not two. */

  window.unstrataPaletteWireTheme = (el) => wireThemeButton(el);

  // The scheme: read it, move it, and hear about it.
  window.unstrataScheme = () => scheme;
  window.unstrataSchemeValue = () => scheme;
  window.unstrataSchemeSet = (name) => setScheme(name);

  /* The palette: read it, move it, list the studio, flip the family - and hear about it. The list is
     the swatch band's own source, so the Appearance pane never keeps a second copy of the names. */
  window.unstrataTheme = () => palette;
  window.unstrataThemeValue = () => palette;
  window.unstrataThemeSet = (id) => setPalette(id);
  window.unstrataThemeList = () => Object.keys(THEMES).map((id) => ({ id, label: THEMES[id].label, family: THEMES[id].family, bg: THEMES[id].bg, accent: THEMES[id].accent }));
  window.unstrataThemeToggle = () => themeToggle();

  // The typeface dial is shared: the Appearance sheet and the Appearance card read and write one choice.
  window.unstrataFontFamily = () => fontFamily;
  window.unstrataFontFamilies = () => familyList();
  /* The faces ./src/fonts.js registered from `fonts/`. The names go through the same clean door as a
     typed family, so a file called `weird";body{display:none` cannot reach the sheet. */
  window.unstrataFontFaces = (list) => acceptLocalFamilies(list);
  window.unstrataFontChoose = (family) => chooseFontFamily(String(family || ''));

  // The two helpers every slider on the page uses: the fill, and the number beside it.
  window.unstrataThemeSyncRanges = syncAllRanges;
  window.unstrataNumericEdit = numericEdit;

})();
