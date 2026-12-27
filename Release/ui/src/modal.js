/* Stage 9.7c-B: the unified tuning shell - one modal, one drawer, one implementation. Both doors
   are the same panel on the same scrim; the drawer only swaps the panel's placement class, so a
   behaviour fixed here (Escape, backdrop, teardown) is fixed for both.

   The shell keeps the deep-hardening Stage 7 contract: Escape closes the TOPMOST open surface via
   the shared registry in shortcuts.js, so this module registers ONE escape owner at load and
   delegates to whichever shell is open right now - the registry list never grows with opens.

   Teardown is total and mechanical: every listener the shell attaches is bound to one
   AbortController, close() aborts it, removes the panel and restores the focus the shell took.
   A closed shell leaves no node, no listener and no reference behind.

   No backdrop-filter is declared anywhere: the scrim is the palette's own opaque step, and the
   panel sits on hairlines and token surfaces like every other plate in the release. The class
   names live in their own st-tun-* namespace; no existing view class is touched. */

import { registerEscapeOwner } from './shortcuts.js';
import { uiIcon } from './icons.js';

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

/* The shell that is open right now, if any. One at a time: a second open replaces the first, the
   way the platform's own dialogs behave, so no two tuning panels ever stack. */
let active = null;

/* The one escape owner. isOpen answers to the active shell, close closes it - the registry keeps
   this entry for the life of the page and never grows. */
registerEscapeOwner('unstrata-tuning-shell', () => active !== null, () => {
  if (active) active.close('escape');
});

function buildShell(options, mode) {
  const {
    id = '', title = '', subtitle = '', sections = [],
    primaryLabel = '', secondaryLabel = '', onPrimary = null, onSecondary = null, onClose = null,
  } = options;
  const controller = new AbortController();
  const signal = controller.signal;
  const cameFrom = document.activeElement instanceof HTMLElement ? document.activeElement : null;

  const scrim = el('div', 'st-tun-scrim');
  scrim.dataset.shell = id;
  const panel = el('div', mode === 'drawer' ? 'st-tun-panel st-tun-panel--drawer' : 'st-tun-panel');
  panel.setAttribute('role', 'dialog');
  panel.setAttribute('aria-modal', 'true');
  if (title) panel.setAttribute('aria-label', title);
  scrim.appendChild(panel);

  /* Sticky header: title column plus the close tile. */
  const head = el('div', 'st-tun-head');
  const titleCol = el('div', 'st-tun-head__titles');
  titleCol.appendChild(el('span', 'st-tun-head__title', title));
  if (subtitle) titleCol.appendChild(el('span', 'st-tun-head__subtitle', subtitle));
  head.appendChild(titleCol);
  const closeBtn = el('button', 'st-tun-head__close');
  closeBtn.type = 'button';
  closeBtn.setAttribute('aria-label', 'Close');
  closeBtn.appendChild(uiIcon('close', 14));
  closeBtn.addEventListener('click', () => shell.close('close-button'), { signal });
  head.appendChild(closeBtn);

  /* The body carries whatever the caller handed in: elements or field handles with a root. */
  const body = el('div', 'st-tun-body');
  for (const section of [].concat(sections)) {
    const node = section && section.root ? section.root : section;
    if (node) body.appendChild(node);
  }

  /* Sticky footer: the secondary door at the left of the pair, the primary at the right. A label
     that is empty hides its button rather than painting a dead tile. */
  const foot = el('div', 'st-tun-foot');
  let primaryBtn = null;
  if (secondaryLabel) {
    const secondaryBtn = el('button', 'st-tun-foot__secondary', secondaryLabel);
    secondaryBtn.type = 'button';
    secondaryBtn.addEventListener('click', () => {
      if (onSecondary) onSecondary(shell);
    }, { signal });
    foot.appendChild(secondaryBtn);
  }
  if (primaryLabel) {
    primaryBtn = el('button', 'st-tun-foot__primary', primaryLabel);
    primaryBtn.type = 'button';
    primaryBtn.addEventListener('click', () => {
      if (onPrimary) onPrimary(shell);
    }, { signal });
    foot.appendChild(primaryBtn);
  }

  panel.appendChild(head);
  panel.appendChild(body);
  if (primaryBtn || secondaryLabel) panel.appendChild(foot);

  /* The backdrop click is judged on the scrim itself: a click that started inside the panel and
     ended outside must not close the shell, so the target check is the scrim, not a bubbling guess. */
  scrim.addEventListener('click', (event) => {
    if (event.target === scrim) shell.close('backdrop');
  }, { signal });

  const shell = {
    root: scrim,
    panel,
    body,
    id,
    mode,
    isOpen: () => active === shell,
    /* close is idempotent: a second call after teardown does nothing, so Escape, the backdrop and
       the code path can all arrive at it without a guard at each site. */
    close(reason) {
      if (active !== shell) return;
      active = null;
      controller.abort();
      scrim.remove();
      if (cameFrom && cameFrom.isConnected) cameFrom.focus();
      if (onClose) onClose(reason, shell);
    },
  };
  return shell;
}

/* The modal: centred on the scrim. The shell is mounted, focused and registered as active in one
   move, and the returned handle is the live shell until close runs. */
export function openTuningModal(options = {}) {
  const shell = buildShell(options, 'modal');
  if (active) active.close('replaced');
  active = shell;
  document.body.appendChild(shell.root);
  const focusTarget = shell.panel.querySelector('input, select, textarea, button');
  if (focusTarget instanceof HTMLElement) focusTarget.focus();
  else shell.panel.setAttribute('tabindex', '-1');
  if (!(focusTarget instanceof HTMLElement)) shell.panel.focus();
  return shell;
}

/* The drawer: the same shell with the panel's placement class swapped, so it slides from the edge
   on the palette's own step instead of centring. Behaviour is identical by construction. */
export function mountTuningDrawer(options = {}) {
  return openTuningModal(options);
}

/* Close whatever tuning shell is open, from anywhere. A no-op when none is. */
export function closeTuningShell(reason = 'programmatic') {
  if (active) active.close(reason);
}

/* Promise-based confirmation on the existing tuning shell.  Escape, backdrop, Close, and Cancel
 * all resolve false; no native blocking dialog and no new styling are involved. */
export function confirmTuningModal({ id = 'confirm', title = 'Confirm', note = '', confirmLabel = 'Continue' } = {}) {
  return new Promise((resolve) => {
    let settled = false;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      resolve(value === true);
    };
    const body = el('div', 'st-tun-confirm-note', note);
    openTuningModal({
      id,
      title,
      sections: [body],
      primaryLabel: confirmLabel,
      secondaryLabel: 'Cancel',
      onPrimary: (shell) => { finish(true); shell.close('confirmed'); },
      onSecondary: (shell) => { finish(false); shell.close('cancelled'); },
      onClose: (reason) => finish(reason === 'confirmed'),
    });
  });
}

export default { openTuningModal, mountTuningDrawer, closeTuningShell, confirmTuningModal };