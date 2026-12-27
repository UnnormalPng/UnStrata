/* One chord registry for this layer.

   Before this module, keys were answered in three places: a capture-phase listener in core.js that
   took Ctrl + S and Ctrl + F with `stopPropagation`, a window listener in sidebar.js for Escape, and a
   document listener in ./theme.js for Escape. Capture + stopPropagation meant this layer won
   every race by position, not by contract: a chord the person assigned to a host-app shortcut in
   Settings -> Keyboard shortcuts was swallowed before the host app ever saw it, and Escape was answered even
   when nothing of ours was open.

   The frame keeps its own registry: an id list with a default chord per entry, user overrides in
   localStorage under `unstrata.shortcuts.v1`, and one window listener that answers the match. That
   table is the person's own, so it is read here and it wins. This layer claims only the chords it
   actually paints, answers them in the bubble phase, and marks the event handled with
   `preventDefault()` - which is what the frame's own listener checks before it acts. Nothing here
   calls `stopPropagation()`, so a chord this layer does not claim still reaches the host app.

   Escape is not a chord of its own: it closes whatever of ours is open. The owners answer in the order
   they registered - the composer's popover, then the inline find bar, then the drawer doors (log drawer,
   run panel, inspector, agents, search, settings), then the palette menu - and the first owner reporting
   something open answers the key. When nothing of ours is open the event is left completely alone: no
   `preventDefault()`, so a key the person bound to the host app still reaches the host app. */

import { uiPref } from './prefs.js';

/* Block 2: the Escape fallback. Escape answers the topmost open surface first; when nothing of ours is
   open it used to be left completely alone. A stream that is in flight now claims it: the entry layer
   registers a fallback here that stops the live generation, so Escape cuts a turn the same way the Stop
   button does. The fallback is a plain callback, never an import, so this low-level registry keeps no
   dependency on the chat layer that provides it. */
let escapeFallback = null;
export function setEscapeFallback(fn) {
  escapeFallback = typeof fn === 'function' ? fn : null;
}

/* The person's chord table is a view choice the host stores (`shortcuts` in data\ui_prefs.json), so this
   file reads the door's answer through ./src/prefs.js and never keeps a browser-side copy. */

/* the host app's defaults, read from its own registry (`v_i` + the route list + the chat slots). Kept here so
   a chord that belongs to the host app by default is left alone even when the person never touched the table.
   `mod` is Ctrl on Windows and Cmd on macOS; the host app treats the two as one. */
const LEGACY_DEFAULTS = [
  { id: 'new', key: 'n', mod: true },
  /* No `palette` entry here. the host app's own registry defaults name one, but nothing in /ui mounts a command
     palette - there is no such surface in this build - so keeping the line meant Ctrl + K was refused to
     the one thing that does answer it: the global search sheet (./src/global-search.js). Every other id in
     this list is untouched, and a person's override of `palette` is still read from the host's table. */
  { id: 'sidebar', key: 'b', mod: true },
  { id: 'settings', key: ',', mod: true },
  { id: 'shortcuts', key: '/', mod: true },
  { id: 'chat:slot:1', key: '1', mod: true },
  { id: 'chat:slot:2', key: '2', mod: true },
  { id: 'chat:slot:3', key: '3', mod: true },
  { id: 'chat:slot:4', key: '4', mod: true },
  { id: 'chat:slot:5', key: '5', mod: true },
  { id: 'chat:slot:6', key: '6', mod: true },
];

/* The person's own table, read from the same key the host app writes. An entry that is `null` is a chord
   the host app unassigned, so it claims nothing; anything else replaces that id's default. */
let overrides = {};

function readOverrides() {
    const table = uiPref('shortcuts');
    overrides = {};
    if (table && typeof table === 'object' && !Array.isArray(table)) {
      for (const [id, value] of Object.entries(table)) {
        if (value === null) {
          overrides[id] = null;
          continue;
        }
        if (value && typeof value === 'object' && typeof value.key === 'string'
          && ['mod', 'shift', 'alt'].every((flag) => typeof value[flag] === 'boolean')) {
          overrides[id] = value;
        }
      }
    }
    return overrides;
}

/* the host app's own normalisation: the key is lower-cased, Ctrl and Cmd are one modifier, and an Alt + digit
   reports the digit from `code` because the bare key is what Alt + number produces. */
function chordOf(event) {
    const alt = !!event.altKey;
    const code = String(event.code || '');
    const raw = alt && /^Digit[0-9]$/.test(code) ? code.slice(5) : String(event.key || '');
    return { key: raw.toLowerCase(), mod: !!event.metaKey || !!event.ctrlKey, shift: !!event.shiftKey, alt };
  }

function same(a, b) {
    return !!a && !!b && a.key === b.key && !!a.mod === !!b.mod && !!a.shift === !!b.shift && !!a.alt === !!b.alt;
  }

/** A chord the host app owns - by default or by the person's override. `null` is an unassigned id. */
function legacyClaims(chord) {
    readOverrides();
    /* The defaults are a list keyed by id, so merging them with the person's table has to go through
       the ids: assigning an array onto an object copies its indexes, and an override then lands next
       to the default it was meant to replace - both chords would be claimed at once. */
    const table = {};
    for (const binding of LEGACY_DEFAULTS) table[binding.id] = binding;
    Object.assign(table, overrides);
    for (const binding of Object.values(table)) {
      if (same(binding, chord)) return true;
    }
    return false;
  }

/* Chords this layer claims. `when` is the screen the chord belongs to; a chord that is not on screen
   is left for the host app rather than answered with a no-op. */
const ours = [];

/* Deep-hardening Stage 5: a chord may be claimed EXCLUSIVE. This standalone layer paints the only
   surface that answers some frame-era default chords (New chat, App settings, the view slots, the
   cheat sheet), so an exclusive claim steps aside the LEGACY_DEFAULTS check - but it never steps
   aside the person's own table: a chord they assigned in Settings -> Keyboard shortcuts still wins. */
export function claimChord(name, binding, when, run, exclusive) {
    ours.push({ name, binding: { mod: true, shift: false, alt: false, ...binding }, when: when || null, run, exclusive: !!exclusive });
  }

/* True when the person's own chord table names this exact chord. Only overrides count - the frame-era
   defaults are what an exclusive claim is allowed to step over. */
function userAssigns(chord) {
    readOverrides();
    return Object.values(overrides).some((binding) => same(binding, chord));
  }

/* Surfaces Escape closes, in the order they were mounted. A surface answers only while it is open, so
   an Escape with nothing of ours open stays the host's. The native shell has no foreign overlay: the
   frame's `.dialog-layer` / `.modal` never exist on this page, so there is no overlay to defer to -
   every surface that answers Escape registers here, and nothing else steals the key. */
const escapers = [];

export function registerEscapeOwner(name, isOpen, close) {
    if (escapers.some((entry) => entry.name === name)) return;
    escapers.push({ name, isOpen, close });
  }

function chatScreen() {
    return /^#\/chat/i.test(window.location.hash || '');
  }

function insideComposer(event) {
    const node = event.target;
    return !!(node && node.closest && node.closest('.st-composer textarea, .composer textarea, input, [contenteditable="true"]'));
  }

function onKeyDown(event) {
    if (event.defaultPrevented || event.isComposing) return;
    const chord = chordOf(event);
    if (chord.key === 'escape') {
      /* Deep-hardening Stage 7: Escape answers the TOPMOST open surface. Surfaces register as their
         module loads, and a surface registered later is the one painted on top, so the list is
         walked backwards: the last-registered OPEN surface is the one on screen last, and it is the
         one that closes first. Every owner restores the focus its surface took, so closing topmost
         hands the keyboard back cleanly, and with nothing of ours open the event stays the host's. */
      for (let at = escapers.length - 1; at >= 0; at -= 1) {
        const entry = escapers[at];
        if (!entry.isOpen()) continue;
        entry.close();
        event.preventDefault();
        return;
      }
      /* Block 2: nothing of ours is open. If a generation is in flight the registered fallback stops
         it - Escape cuts the turn the way the Stop button does. With no fallback (or no live stream)
         the event stays the host's, exactly as before. */
      if (escapeFallback) {
        if (escapeFallback()) {
          event.preventDefault();
        }
      }
      return;
    }
    if (!chord.mod) return;
    const claimed = ours.find((entry) => same(entry.binding, chord));
    if (!claimed) return;
    if (claimed.exclusive) {
      if (userAssigns(chord)) return;
    } else if (legacyClaims(chord)) return;
    if (claimed.when && !claimed.when(event)) return;
    event.preventDefault();
    claimed.run();
  }

let installed = false;

export function installChords() {
    if (installed) return;
    installed = true;
    /* Bubble phase, no capture, no stopPropagation: this listener sits before the host app's window listener
       in the same phase and marks the event handled only for a chord it actually answers. */
    document.addEventListener('keydown', onKeyDown);
    /* The chord table arrives with the door's answer; a chord the host app unassigned (`null`) claims
       nothing, so the table has to be re-read whenever the host's choices land. */
    document.addEventListener('unstrata-prefs', () => readOverrides());
  }

/** The chord table, for the audit and for anything that has to print what this layer answers. */
function chordTable() {
    return ours.map((entry) => ({
      name: entry.name,
      chord: describe(entry.binding),
      screen: entry.when ? 'only while its screen is open' : 'every screen',
    }));
  }

function describe(binding) {
    const mod = /Mac|iPhone|iPad/.test(navigator.platform) ? 'Cmd' : 'Ctrl';
    return [binding.mod ? mod : '', binding.alt ? 'Alt' : '', binding.shift ? 'Shift' : '',
      binding.key === ' ' ? 'Space' : binding.key.length === 1 ? binding.key.toUpperCase() : binding.key]
      .filter(Boolean).join('+');
  }

export { chatScreen, insideComposer };

/** The surfaces Escape closes, for the audit: a name that is not listed here never answers Escape. */
function escapeOwners() {
    return escapers.map((entry) => ({ name: entry.name, open: entry.isOpen() }));
  }

/* The palette menu is a classic script that loads before this module graph, so it registers through
   this bridge instead of importing it. */
window.unstrataChords = { claimChord, registerEscapeOwner, installChords, chordTable, escapeOwners, describe };
