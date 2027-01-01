/* The choices this window remembers - how it paints and how it asks - live on the host, not in this
   browser. One file - `data\ui_prefs.json` - holds them
   next to the theme id and the typefaces, and every writer merges into it, so a zoom never erases a
   clock format and a clock format never erases a pin list. Browser storage keeps none of these keys: a
   second profile or a wiped cache forgets nothing, and there is no second copy of a choice to reconcile.
   This module is the only reader and the only writer of that door. */
import { api, setToolPermissions } from './api-client.js';

/* The keys the host's door owns: how this window paints, how it asks, which chat it last opened, and the
   engine choices it reads (compat/prefs.rs): `mtpMode` is one of auto/on/off and `allowSubagents` is a
   boolean that stays off until someone switches it. The last four keys are the type dials of the Appearance pane - the weight on the face's
   axis, the upright or sloped cut, the body size the type ladder is built around and the leading it
   breathes with - and they are remembered here rather than in browser storage for the same reason as every
   other key: a wiped cache must not quietly return a window to a weight its person turned off. Which FACE
   the window paints is not one of them; that answer belongs to ./fonts.js and the host's font roles. A
   name outside this list is refused by the host, so nothing here asks it to store a fact another layer
   owns. */
/* `scheme` is the monochrome dark/light choice (Phase UI-1). ./theme.js reads and writes it through
   its own thin transport before the module graph loads; the key is listed here too so every other
   reader of this door sees the same fact the host stores. */
const UI_PREF_KEYS = ['scheme', 'uiZoom', 'logsFollow', 'timeFormat', 'pins', 'recentShown', 'includeNotes', 'soundOn', 'soundProfile', 'soundVolume', 'bypassMode', 'strictEnglishOn', 'replyLanguage', 'contentSafetyOn', 'renderMode', 'sessionOpen', 'openNote', 'toolPermissions', 'drawerWidth', 'sidebarWidth', 'railMode', 'shortcuts', 'diffOpen', 'audioInputId', 'audioOutputId', 'audioInputLabel', 'audioOutputLabel', 'visionFallbackMode', 'mtpMode', 'allowSubagents', 'desktopControlEnabled', 'fontWeight', 'fontStyle', 'fontSize', 'lineHeight', 'enginePort', 'whileWriting', 'stallTimeoutS', 'responseTimeoutSec', 'streamIdleTimeoutSec', 'activeInstructionId', 'structuredOutputs', 'activeSchemaId', 'calcContext', 'calcKv', 'computerUseMode', 'readPictures', 'foldedSections', 'chartOptions', 'chatReadingWidth'];

/* The host's answer, as it arrived. A key nobody has chosen yet is absent - the reader paints its own
   default, so this map never carries an invented value. */
const stored = new Map();
let asked = false;

export function uiPref(name, fallback) {
  return stored.has(name) ? stored.get(name) : fallback;
}

/* One ask per session. The file behind this door changes only when a choice is made, and every painter
   that makes one repaints from the answer it just got, so a timer re-reading an unchanged file is
   traffic with nothing to show. */
export async function loadUiPrefs() {
  if (asked) return stored;
  asked = true;
  const answer = await api.get('/api/ui/settings');
  if (!answer || answer.ok === false) {
    /* A silent host leaves every key absent, so each painter paints its own default. */
    return stored;
  }
  /* The door answers with the choices themselves; a body wrapped in `data` is read the same way, so one
     reader handles both shapes. */
  const body = answer.data && typeof answer.data === 'object' ? answer.data : answer;
  for (const key of UI_PREF_KEYS) {
    if (body && Object.prototype.hasOwnProperty.call(body, key)) stored.set(key, body[key]);
  }
  /* The tool switches gate the wire synchronously, so the answer has to reach ./src/api-client.js
     before any request is assembled; this is the one place that hands it over. */
  setToolPermissions(stored.get('toolPermissions'));
  /* Plates built before this answer arrived painted their defaults; this event is the only way the
     host's choices reach them without a second reader of the door. */
  document.dispatchEvent(new CustomEvent('unstrata-prefs'));
  return stored;
}

/* A choice that already matches the host's copy is not a choice: posting it would ask the host to
   rewrite a file nobody changed. Scalars and stored objects - the telemetry switches, the tool gates -
   are compared by content, so a repaint that moved nothing sends no request and raises no event. */
const samePref = (a, b) => {
  if (a === b) return true;
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false;
  try { return JSON.stringify(a) === JSON.stringify(b); } catch { return false; }
};

/* A choice paints in the click's own frame: the local copy takes the new value first, so the control
   shows what the person just picked while the host writes its file behind the frame. A refusal puts the
   host's value back in the same breath - a rejected value left on screen would show a choice the next
   ask does not confirm. Either way the `unstrata-prefs` event is the one signal every painter follows,
   so a switch never paints alone while a plate that reads the same key stays on the old value. */
export async function writeUiPref(name, value) {
  if (stored.has(name) && samePref(stored.get(name), value)) return true;
  const before = stored.has(name) ? stored.get(name) : undefined;
  stored.set(name, value);
  if (name === 'toolPermissions') setToolPermissions(value);
  document.dispatchEvent(new CustomEvent('unstrata-prefs'));
  const answer = await api.post('/api/ui/settings', { [name]: value });
  if (!answer || answer.ok !== true) {
    if (before === undefined) stored.delete(name); else stored.set(name, before);
    if (name === 'toolPermissions') setToolPermissions(before);
    document.dispatchEvent(new CustomEvent('unstrata-prefs'));
    return false;
  }
  return true;
}
