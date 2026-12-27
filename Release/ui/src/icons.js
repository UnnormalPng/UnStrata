/* Stage 9.7c-B: the icon registry for the workstation shells. The release already carries an
   external symbol sheet at /icons/sprite.svg (the `i-*` ids) and dom.js draws from it with a
   nested use element; this module does not duplicate that work. It adds two things:

     1. A canonical NAME the shells can ask for - "chat", "paperclip", "history" - mapped onto
        the existing sheet's ids where they already carry the glyph, so one icon never has two
        path strings in the release.
     2. The few glyphs the external sheet does not carry (eye, terminal, file-code, the two
        chevrons, tasks, notes), injected once at boot as a hidden inline sheet of rounded
        1.75-stroke symbols. The inline sheet is created with createElementNS only - never
        innerHTML - and is idempotent: a second import adds no second sprite.

   `uiIcon(name, size)` answers a compact svg carrying a single use element, in the same
   `st-icon` grammar the shipped sheets already style. It is exported as a module and published
   on window so a classic script can draw an icon before any module graph exists. */

const SVG_NS = 'http://www.w3.org/2000/svg';
const SPRITE = '/icons/sprite.svg';
const INLINE_SHEET_ID = 'unstrata-icon-sprite';

/* The canonical names that already have a glyph on the external sheet. The value is the sheet's
   own symbol id, so no path is written twice in the release. */
const SPRITE_IDS = {
  chat: 'i-chat',
  plus: 'i-plus',
  history: 'i-clock',
  folder: 'i-folder',
  models: 'i-models',
  monitor: 'i-activity',
  skills: 'i-skills',
  settings: 'i-settings',
  sliders: 'i-sliders',
  paperclip: 'i-attach',
  mic: 'i-mic',
  send: 'i-send',
  stop: 'i-stop',
  check: 'i-check',
  close: 'i-x',
  search: 'i-search',
  edit: 'i-pencil',
  cpu: 'i-cpu',
  memory: 'i-memory',
  spark: 'i-bolt',
  shield: 'i-shield',
  refresh: 'i-refresh',
  'external-link': 'i-link',
  trash: 'i-trash',
  copy: 'i-copy',
  clock: 'i-clock',
  disk: 'i-disk',
  download: 'i-download',
  engine: 'i-engine',
  gpu: 'i-gpu',
  image: 'i-image',
  info: 'i-info',
  layers: 'i-layers',
  moon: 'i-moon',
  sun: 'i-sun',
  'new-chat': 'i-new-chat',
  pause: 'i-pause',
  play: 'i-play',
  pin: 'i-pin',
  tool: 'i-tool',
  warning: 'i-warning',
  error: 'i-error',
  gauge: 'i-gauge',
  thermometer: 'i-thermometer',
  thinking: 'i-thinking',
  computer: 'i-computer',
  /* UI Overhaul 1: the fold and card carets point at the external sheet's chevron - the same
     down-pointing glyph the thinking fold's head already rides, rotated by the sheet's own rule
     when a fold opens. Keeping the carets on the external sheet keeps every href on the page
     resolvable from the file the audit fetches. */
  chevron: 'i-chevron',
};

/* The glyphs the external sheet does not carry, drawn here once. Every shape is a list of element
   descriptors on a 24x24 grid; the sheet itself declares the shared stroke grammar (fill none,
   currentColor stroke, 1.75 width, round caps and joins), so a descriptor names geometry only. */
const INLINE_SYMBOLS = {
  'chevron-down': [{ t: 'path', d: 'M6 9.5l6 6 6-6' }],
  'chevron-right': [{ t: 'path', d: 'M9.5 6l6 6-6 6' }],
  eye: [
    { t: 'path', d: 'M2.5 12C5 7.5 8.5 5.5 12 5.5s7 2 9.5 6.5c-2.5 4.5-6 6.5-9.5 6.5S5 16.5 2.5 12z' },
    { t: 'circle', cx: 12, cy: 12, r: 3 },
  ],
  terminal: [
    { t: 'path', d: 'M4 17l6-5-6-5' },
    { t: 'line', x1: 12, y1: 19, x2: 20, y2: 19 },
  ],
  'file-code': [
    { t: 'path', d: 'M13.5 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8.5L13.5 3z' },
    { t: 'path', d: 'M13.5 3v5.5H19' },
    { t: 'path', d: 'M10 12.5l-2 2 2 2' },
    { t: 'path', d: 'M14 12.5l2 2-2 2' },
  ],
  tasks: [
    { t: 'rect', x: 4.5, y: 4.5, width: 15, height: 15, rx: 3 },
    { t: 'path', d: 'M8.5 12.5l2.5 2.5 4.5-5' },
  ],
  notes: [
    { t: 'path', d: 'M5.5 5A1.5 1.5 0 0 1 7 3.5h7L18.5 8v11a1.5 1.5 0 0 1-1.5 1.5H7A1.5 1.5 0 0 1 5.5 19V5z' },
    { t: 'path', d: 'M14 3.5V8h4.5' },
    { t: 'line', x1: 9, y1: 12.5, x2: 15, y2: 12.5 },
    { t: 'line', x1: 9, y1: 16, x2: 13, y2: 16 },
  ],
};

function appendDescriptor(symbol, descriptor) {
  const node = document.createElementNS(SVG_NS, descriptor.t);
  if (descriptor.d) node.setAttribute('d', descriptor.d);
  for (const key of ['cx', 'cy', 'r', 'x', 'y', 'x1', 'y1', 'x2', 'y2', 'width', 'height', 'rx']) {
    if (descriptor[key] !== undefined) node.setAttribute(key, String(descriptor[key]));
  }
  symbol.appendChild(node);
}

/* The hidden inline sheet, built once. The svg is 0x0 and aria-hidden: it carries definitions,
   it paints nothing itself. */
export function ensureIconSprite() {
  if (document.getElementById(INLINE_SHEET_ID)) return document.getElementById(INLINE_SHEET_ID);
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.id = INLINE_SHEET_ID;
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  svg.setAttribute('width', '0');
  svg.setAttribute('height', '0');
  svg.style.position = 'absolute';
  const defs = document.createElementNS(SVG_NS, 'defs');
  for (const [name, shapes] of Object.entries(INLINE_SYMBOLS)) {
    const symbol = document.createElementNS(SVG_NS, 'symbol');
    symbol.id = `ico-${name}`;
    symbol.setAttribute('viewBox', '0 0 24 24');
    symbol.setAttribute('fill', 'none');
    symbol.setAttribute('stroke', 'currentColor');
    symbol.setAttribute('stroke-width', '1.75');
    symbol.setAttribute('stroke-linecap', 'round');
    symbol.setAttribute('stroke-linejoin', 'round');
    for (const descriptor of shapes) appendDescriptor(symbol, descriptor);
    defs.appendChild(symbol);
  }
  svg.appendChild(defs);
  document.body.appendChild(svg);
  return svg;
}

/* One icon: a compact svg with a single use element, in the st-icon grammar the sheets style.
   A canonical name backed by the external sheet points at that sheet's id; a name drawn here
   points at the inline sheet's symbol. An unknown name answers an empty st-icon rather than a
   broken glyph, so a typo never paints a red box into a shell. */
export function uiIcon(name, size = 15) {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('class', 'st-icon');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  svg.style.width = `${size}px`;
  svg.style.height = `${size}px`;
  const use = document.createElementNS(SVG_NS, 'use');
  const spriteId = SPRITE_IDS[name];
  if (spriteId) {
    use.setAttribute('href', `${SPRITE}#${spriteId}`);
  } else if (INLINE_SYMBOLS[name]) {
    ensureIconSprite();
    use.setAttribute('href', `#${'ico-' + name}`);
  } else {
    return svg;
  }
  svg.appendChild(use);
  return svg;
}

/* The published handle: a classic script can draw an icon with window.uiIcon before the module
   graph has run, and the module export above is the same function. */
window.uiIcon = uiIcon;
window.ensureUnstrataIconSprite = ensureIconSprite;

/* The sprite is definitions only, so it is built the moment the body exists rather than on first
   draw: a shell that asks for an icon never pays the injection mid-paint. */
if (document.body) {
  ensureIconSprite();
} else {
  document.addEventListener('DOMContentLoaded', ensureIconSprite, { once: true });
}

export default uiIcon;