/* EDGE DIM - who owns the scroll state.
   The sheets paint the veil (./unstrata-ui-screens.css, the EDGE DIM block); this module decides which
   edge is open. A list that has nothing above it does not dim at the top, and a list that has nothing
   below it does not dim at the bottom: only the edge where more content waits darkens, and the veil
   stops at 60 percent alpha so the last rows stay readable. A scroller that is not scrolled at all
   carries no mask, so a short screen is never dimmed.
   The state is one attribute, `data-edge-fade`, with four values: none, top, bottom, both. */

const EDGE_HOSTS = [
  '.nav__scroll',
  '.st-chat__scroll',
  '.settings-panes',
  '.native-model-layout',
  '.skills',
  '.monitor-stack',
  '.monitor-logs__body'
];

/* One read of the scroller's own geometry: `scrollHeight` and `clientHeight` are the two numbers that
   say whether anything waits beyond the edge, and `scrollTop` says which side. A screen that is hidden
   measures zero, so it is left whole rather than faded. */
function paintEdge(node) {
  if (!node) return;
  if (!node.offsetHeight) {
    if (node.dataset.edgeFade !== 'none') node.dataset.edgeFade = 'none';
    return;
  }
  const room = node.scrollHeight - node.clientHeight;
  if (room <= 1) {
    if (node.dataset.edgeFade !== 'none') node.dataset.edgeFade = 'none';
    return;
  }
  const above = node.scrollTop > 2;
  const below = node.scrollTop + node.clientHeight < node.scrollHeight - 2;
  const state = above && below ? 'both' : above ? 'top' : below ? 'bottom' : 'none';
  if (node.dataset.edgeFade !== state) node.dataset.edgeFade = state;
}

/* Every host in one pass. Cheap: eight lookups and four numbers each, and the attribute is only written
   when the state actually changed. A host that left the DOM is dropped rather than measured. */
export function paintEdges() {
  for (const selector of EDGE_HOSTS) {
    const node = document.querySelector(selector);
    if (node && document.contains(node)) paintEdge(node);
  }
}

/* ---------- one listener set, one frame ----------
   A scroll burst, a resize and a route change all land inside the same animation frame: the events
   queue a repaint, and the frame runs it once. Nothing here measures the DOM per event, so a fast
   scroll cannot turn into a per-event layout read.
   `attached` is the guard: this module is imported once and `attachEdgeFade` may be called again by a
   re-mount, which would otherwise stack a second scroll listener on the same document. */
let attached = false;
let frame = 0;
let wholeSet = false;
const queued = new Set();

function flush() {
  frame = 0;
  const full = wholeSet;
  const list = [...queued];
  wholeSet = false;
  queued.clear();
  if (full) paintEdges();
  else for (const node of list) if (document.contains(node)) paintEdge(node);
  prune();
}

function queue(node) {
  if (!window.requestAnimationFrame) {
    if (node) paintEdge(node);
    else paintEdges();
    return;
  }
  if (node) queued.add(node);
  else wholeSet = true;
  if (frame) return;
  frame = requestAnimationFrame(flush);
}

/* The hosts this layer currently watches. A node that leaves the DOM is unobserved and forgotten in the
   same pass, so a screen that was swapped out never keeps a live observer entry or a strong reference. */
const watched = new Set();
let resizeObserver = null;
let domObserver = null;

function prune() {
  if (!watched.size) return;
  for (const node of [...watched]) {
    if (document.contains(node)) continue;
    watched.delete(node);
    queued.delete(node);
    if (resizeObserver) resizeObserver.unobserve(node);
  }
}

function adoptHosts() {
  if (!resizeObserver) return;
  for (const selector of EDGE_HOSTS) {
    const node = document.querySelector(selector);
    if (!node || watched.has(node)) continue;
    watched.add(node);
    resizeObserver.observe(node);
    paintEdge(node);
  }
  prune();
}

/* A structural change matters here only when it moves a host itself. Text growing inside a bubble is a
   mutation of the bubble's children, not of the scroller, so it is not a reason to measure eight
   scrollers again - a streaming answer never wakes this observer. */
function isHost(node) {
  if (!node || node.nodeType !== 1) return false;
  for (const selector of EDGE_HOSTS) if (node.matches(selector)) return true;
  return false;
}

function touchesHosts(records) {
  for (const record of records) {
    for (const node of record.removedNodes) if (isHost(node)) return true;
    for (const node of record.addedNodes) if (isHost(node)) return true;
  }
  return false;
}

/* The fade is a mask, never a size: `mask-image` changes no box, so a ResizeObserver cannot be woken by
   the layer's own paint. The DOM observer watches structure only - no attribute filter at all - so a
   mutation of `style` or of `data-edge-fade` by this very module wakes nothing. */
function watchHosts() {
  if (!window.ResizeObserver) return;
  resizeObserver = new ResizeObserver(() => queue(null));
  if (window.MutationObserver) {
    domObserver = new MutationObserver((records) => {
      if (!touchesHosts(records)) return;
      adoptHosts();
      queue(null);
    });
    domObserver.observe(document.documentElement, { childList: true, subtree: true });
  }
  adoptHosts();
}

/* The scroll is caught in the capture phase, so a scroller inside the frame's own tree is answered too;
   only the hosts this module owns are written. A resize and a route change move a viewport without
   scrolling it, so both repaint the whole set. */
export function attachEdgeFade() {
  if (attached) return;
  attached = true;
  document.addEventListener('scroll', (event) => {
    const node = event.target;
    if (!node || !node.matches) return;
    for (const selector of EDGE_HOSTS) {
      if (node.matches(selector)) {
        queue(node);
        return;
      }
    }
  }, true);
  window.addEventListener('resize', () => queue(null));
  document.addEventListener('unstrata-prefs', () => queue(null));
  watchHosts();
}
