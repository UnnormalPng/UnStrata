/* folds.js - the collapsible section, one honest widget for every dense parameter group.
   A fold is a section with a real button head: the press toggles the body, the button carries
   aria-expanded, and the state is written to the host's preference file (`foldedSections`)
   through ./src/prefs.js - so a second window, a restart or a wiped cache all reopen the screen
   with the folds the person left. The listener is attached directly to the button (the button
   census attributes it, no document-level delegation), and the motion is the sheet's own
   grid-rows step - no height is ever measured or animated in script.
   Nothing here assigns innerHTML, every string is strict ASCII, and the Light DOM is the only
   DOM: the same laws as every shipped module. */

import { uiPref, writeUiPref } from './prefs.js';
import { uiIcon } from './icons.js';

const PREF = 'foldedSections';

/* The fold table as the host holds it. An absent or malformed answer reads as "everything open":
   a fold never hides itself on a bad day. */
function foldedMap() {
  const value = uiPref(PREF, {});
  return value && typeof value === 'object' && !Array.isArray(value) ? value : {};
}

/* A section name made safe for the host's shape guard: bounded, lowercase, free of the path and
   separator characters the door refuses. Two plates with the same title share one fold on
   purpose - the person folded "the tools list", not one instance of it. */
export function foldId(title) {
  const slug = String(title ?? '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
  return slug || 'section';
}

/* Build one fold. Returns the root (append it to the pane), the head button and the body node
   (fill it after the build - the body is never rebuilt by a fold, so a plate that repaints its
   facts keeps them). `defaultOpen` is only the first-visit answer: once the person folds or
   unfolds, the host's table is the answer. */
export function makeFold(id, titleText, opts = {}) {
  const table = foldedMap();
  const known = Object.prototype.hasOwnProperty.call(table, id);
  const open = known ? table[id] !== true : opts.defaultOpen !== false;
  const root = document.createElement('section');
  root.className = 'st-fold';
  root.dataset.fold = id;
  const head = document.createElement('button');
  head.type = 'button';
  head.className = 'st-fold__head';
  head.setAttribute('aria-expanded', String(open));
  const label = document.createElement('span');
  label.className = 'st-fold__title';
  label.textContent = String(titleText ?? '');
  /* The collapse affordance is a crisp chevron, not a hyphen: it points down while the fold is open
     and turns to the right while it is shut, the one glyph every collapsible on this page now wears.
     The turn is the sheet's own transform (CSS reads the root's data-open), so no glyph is swapped. */
  const chevron = uiIcon('chevron', 14);
  chevron.classList.add('st-fold__chevron');
  chevron.setAttribute('aria-hidden', 'true');
  head.append(label, chevron);
  /* The body rides the shipped `.st-collapse` ladder: a row of 0fr folded, 1fr open, eased by the
     sheet's own duration. No height is ever measured in script, so the fold cannot desync. */
  const body = document.createElement('div');
  body.className = 'st-fold__body st-collapse';
  body.dataset.open = String(open);
  const inner = document.createElement('div');
  inner.className = 'st-fold__inner';
  body.append(inner);
  root.dataset.open = String(open);
  root.append(head, body);
  head.addEventListener('click', () => {
    const nowOpen = root.dataset.open !== 'true';
    root.dataset.open = String(nowOpen);
    body.dataset.open = String(nowOpen);
    head.setAttribute('aria-expanded', String(nowOpen));
    const map = { ...foldedMap() };
    if (nowOpen) delete map[id];
    else map[id] = true;
    void writeUiPref(PREF, map);
  });
  return { root, head, body: inner };
}