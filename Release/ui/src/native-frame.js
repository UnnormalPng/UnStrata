/* native-frame.js - Stage 3A: the shared paint primitives every screen was built on (the element factory, the sprite sheet, the screen chrome helpers and the plate cache). Split out of native.js without behavior changes. */


function el(tag, cls, attrs = {}, children = []) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  for (const [name, value] of Object.entries(attrs)) {
    if (value === null || value === undefined) continue;
    if (name === 'text') node.textContent = String(value);
    else node.setAttribute(name, String(value));
  }
  for (const child of children) node.append(child);
  return node;
}

/* A sprite stroke, the same glyph shape the hidden roots draw, so an icon here follows the theme split like
   every other glyph on this page. */
function sprite(name, size = 16) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', String(size));
  svg.setAttribute('height', String(size));
  svg.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  use.setAttribute('href', `icons/sprite.svg#${name}`);
  svg.append(use);
  return svg;
}

/* An SVG node with attributes written as strings. Every number that reaches an attribute goes through
   `finite()` first, so a path can never carry `NaN` into `d` and blank the drawing. */
function svgNode(tag, attrs = {}) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (value === null || value === undefined) continue;
    node.setAttribute(name, String(value));
  }
  return node;
}

const finite = (n, fallback = 0) => (Number.isFinite(Number(n)) ? Number(n) : fallback);


/* A screen says what it is before it says what it holds. The caption is the screen's own line, not a
   hint borrowed from a control, and an empty screen states the fact instead of showing a blank plate. */
function screenHead(title, sub) {
  /* Stage 4A: one title per screen, in one place. The shared header bar (`.main__head__title`)
     already names every screen from SCREEN_TITLES, so the inner h2 that repeated it - "Models"
     over "Models", "Skills" over "Skills" - is gone. The description line under a title is not a
     duplicate and stays. The `title` argument remains in the signature because the screens still
     declare their own name; the header is the only place it is painted. */
  const head = el('div', 'screen-head');
  head.dataset.screenName = title;
  if (sub) head.append(el('p', 'screen-head__sub xs muted', { text: sub }));
  return head;
}

function screenEmpty(text) {
  return el('div', 'screen-empty xs muted', { text: text });
}

/* A screen that is empty because the host is silent says so as a state, not as loose text. */
function screenOffline(text) {
  const plate = screenEmpty(text);
  plate.dataset.state = 'offline';
  plate.setAttribute('role', 'status');
  return plate;
}

/* The offline state is a plate, not a sentence lying in the pane. One marker rides on the note line and
   the same marker on the pane that holds it, so the words sit on the shelf step behind a soft hairline
   and every door of that pane is taken away: a pane whose host is silent has no door that can succeed. */
function offlineLine(line, text) {
  if (!line) return;
  line.textContent = text;
  line.dataset.state = 'offline';
  const pane = line.closest('.settings-pane') || line.closest('.main__body');
  if (!pane) return;
  pane.dataset.state = 'offline';
  for (const door of pane.querySelectorAll('.settings-door, .settings-action, .model-primary')) {
    door.disabled = true;
  }
}

/* The host answered, so the pane is live again: the marker leaves and the doors are offered once more. */
function liveLine(line, text) {
  if (!line) return;
  line.textContent = text || '';
  delete line.dataset.state;
  const pane = line.closest('.settings-pane') || line.closest('.main__body');
  if (!pane) return;
  delete pane.dataset.state;
  for (const door of pane.querySelectorAll('.settings-door, .settings-action, .model-primary')) {
    door.disabled = false;
  }
}


/* ---- screen content ----------------------------------------------------- */

/* The plate cache. Every screen keeps the last answer it painted, so switching to a screen paints that
   answer in the frame of the click and never blanks while a fresh answer crosses the wire. The fetch
   still runs behind the paint, and a repaint happens only when the answer actually changed. Without
   this, a tab switch cleared the plate first and waited on the host, which is what made every screen
   feel like it was loading. */
const plateCache = new Map();
const plateAt = new Map();
const platePending = new Map();
const sameAnswer = (a, b) => JSON.stringify(a) === JSON.stringify(b);

/* Paint what is known, then ask. `ask` is the route read; `render` draws an answer into the plate.
   A screen that is not on screen anymore keeps its cache but is not repainted.

   Stage 9.7b: `home` names the plate's own container when the caller has one. The cached answer is
   repainted only when that container is gone or empty - the shell rebuilt, or the screen re-mounted
   and lost its rows. A plate that still holds its rows is not repainted on every poll: the answer is
   asked, and only a changed answer repaints. That is the difference between a screen that sits still
   while idle and one that rebuilds its list every few seconds for nobody. A caller without `home` -
   an on-demand plate, or one whose tab click repaints from cache - keeps the always-repaint behavior.

   The freshness window: `freshMs` lets the route entry and the scheduler tick that lands beside it
   share ONE read instead of two. While the cached answer is younger than freshMs the call returns
   the cache without asking. Zero keeps the old law - every call asks - so the two-second Monitor
   poll never changes pace. Callers that move the data under the plate (a note saved, a skill
   toggled) drop the cache key, which drops the window with it. */
async function plate(key, render, ask, home, freshMs = 0) {
  const pending = platePending.get(key);
  if (pending) return pending;
  const request = (async () => {
    const known = plateCache.get(key);
    const host = typeof home === 'function' ? home() : null;
    if (known !== undefined && (!host || host.childElementCount === 0)) render(known);
    if (freshMs > 0 && known !== undefined && Date.now() - (plateAt.get(key) || 0) < freshMs) return known;
    const answer = await ask();
    plateAt.set(key, Date.now());
    if (known === undefined || !sameAnswer(known, answer)) {
      plateCache.set(key, answer);
      render(answer);
    }
    return answer;
  })();
  platePending.set(key, request);
  try {
    return await request;
  } finally {
    platePending.delete(key);
  }
}

/* ---- the number formatters, one home --------------------------------------
   Two formatters every screen shares, moved here from ./native-monitor.js and
   ./vault.js so a digit reads the same way on every surface: ONE prints one
   decimal for a memory figure, kTokens prints whole thousands for a context
   window ("32k"), kTokensExact prints one decimal of thousands for the vault's
   token totals ("19.4k"). A non-finite value answers empty (or zero, for the
   vault's totals, where an empty cell reads as a broken plate), never NaN. */
const ONE = (n) => (Number.isFinite(n) ? String(Math.round(n * 10) / 10) : '');

function kTokens(n) {
  const value = Number(n);
  if (!Number.isFinite(value)) return '';
  return value >= 1000 ? `${Math.round(value / 1000)}k` : String(value);
}

function kTokensExact(n) {
  const value = Number(n);
  if (!Number.isFinite(value)) return '0';
  return value >= 1000 ? `${Math.round(value / 100) / 10}k` : String(value);
}

export { ONE, el, finite, kTokens, kTokensExact, liveLine, offlineLine, plate, plateCache, screenEmpty, screenHead, screenOffline, sprite, svgNode };
