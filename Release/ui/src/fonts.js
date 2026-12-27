/* The document's typefaces. One owner: ./src/fonts.js asks the host what it offers, registers every face
   the release carries as a FILE under `fonts/`, paints the stacks the host named, and writes a choice back
   to the host's own config. No sheet and no component names a family; the root's variables are the only
   place a stack is written.
   Two roles are painted from the answer: the CODE role stays the host's stack, and the CHAT role follows
   the face this window chose - ./theme.js writes `--st-font-sans` and `--st-font-chat` together, so the
   transcript is never left on a generic the person never picked. That is also why the host's `chat` stack
   is no longer painted here: it answered a generic ("system"), which is the split the Appearance pane
   printed as "chat text system".
   Two more jobs sit here, because they are the same question - what this window's type is:
   `importFont()` hands one file the person picked to the host's import door, which keeps it in
   `Release\data\fonts\` and serves it at `/api/fonts/{file}`; and `applyTypography()` writes the four
   dials of the Appearance pane (weight, cut, size, leading) onto the root as the tokens the sheets
   already read, so a dial moves the whole ladder instead of one card. Both answers come from the host -
   `compat/fonts.rs` for the faces, `compat/prefs.rs` for the four numbers - so a wiped browser cache
   forgets neither the file nor the setting. */
import { api, authorizedFetch } from './api-client.js';
import { uiPref } from './prefs.js';

let options = [];
let chosen = { ui: '', chat: '', code: '' };
// The families registered from files, in the order they were read.
let localFamilies = [];
// How many font files this release registered, so the Appearance note can state a fact.
let localFiles = 0;

/* A family name is written into a CSS value, so it is a word: letters, digits, spaces, dot, dash,
   underscore, at most 64 characters. Anything else is dropped rather than pasted into the sheet. */
const FAMILY_SAFE = /^[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}$/;

const STYLE_WORDS = /(regular|bold|italic|oblique|medium|black|light|semibold|demibold|extrabold|ultrabold|thin|hairline|heavy|variable|variablefont|variableupright|roman)/i;

/* A name written without spaces is still two words: `OpenSans`, `JetBrainsMono`. The split is the one a
   typographer would make - a small letter meeting a capital starts a word, and a run of capitals hands the
   last one to the word after it (`OpenSans` -> "Open Sans", where the run of one capital in `Sans` is kept
   with the word that follows) - so the pill reads "Open Sans" and lands on the SAME family as the built-in
   face the sheet declares. That is the dedupe: two spellings of one family used to put two pills in
   Appearance, and the person could not tell which one the window was painting. */
function wordsOf(run) {
  return String(run)
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2')
    .replace(/\s+/g, ' ')
    .trim();
}

/* `Inter-VariableFont_opsz,wght.ttf` -> `Inter`, `OpenSans.ttf` -> `Open Sans`,
   `JetBrainsMono.ttf` -> `JetBrains Mono`. The name we register is the name the stack uses, so the derivation
   only has to be stable and readable - it is this release's own spelling, not a claim about the face's internal
   name table. The style words are dropped BEFORE the split, because `Variable Font` would no longer read
   as the word it is. */
function familyOf(file) {
  const stem = String(file || '').replace(/\.[A-Za-z0-9]+$/, '');
  const parts = stem.split(/[-_]/).filter(Boolean);
  while (parts.length > 1 && STYLE_WORDS.test(parts[parts.length - 1])) parts.pop();
  const name = wordsOf(parts[0] || stem);
  return FAMILY_SAFE.test(name) ? name : '';
}

/* The weight a file carries. A variable axis is written as the range the face actually spans, so a
   variable Inter still paints bold text instead of flattening every weight to 400. */
function weightOf(file) {
  const stem = String(file || '').toLowerCase();
  if (stem.includes('variable')) return '100 900';
  if (/(extrabold|ultrabold)/.test(stem)) return '800';
  if (stem.includes('black')) return '900';
  if (stem.includes('heavy')) return '900';
  if (stem.includes('semibold') || stem.includes('demibold')) return '600';
  if (stem.includes('bold')) return '700';
  if (stem.includes('medium')) return '500';
  if (stem.includes('light')) return '300';
  if (/(thin|hairline)/.test(stem)) return '100';
  return '400';
}

function styleOf(file) {
  const stem = String(file || '').toLowerCase();
  return (stem.includes('italic') || stem.includes('oblique')) ? 'italic' : 'normal';
}

/* A face loads from one of two doors, and the entry has to name its OWN file in the URL: the static
   server's `fonts/` folder for a face the release ships, the API's `/api/fonts/` door for one the person
   imported (the data folder sits outside the document root, so the static server must not and cannot reach
   it). A URL that walks, points at another name or belongs to neither door registers nothing. */
function faceUrl(entry, file) {
  const url = String(entry && entry.url || '');
  for (const root of ['/fonts/', '/api/fonts/']) {
    if (!url.startsWith(root)) continue;
    const tail = url.slice(root.length);
    let spelled = tail;
    try { spelled = decodeURIComponent(tail); } catch { spelled = tail; }
    if (spelled === file && !spelled.includes('/') && !spelled.includes('\\') && !spelled.includes('..')) return url;
  }
  return '';
}

function formatFaces(files) {
  const rules = [];
  const seen = new Set();
  for (const entry of files) {
    const file = String(entry && entry.file || '');
    const family = familyOf(file);
    const url = faceUrl(entry, file);
    if (!family || !url) continue;
    const key = `${family}|${weightOf(file)}|${styleOf(file)}`;
    if (seen.has(key)) continue;
    seen.add(key);
    /* The URL is one of the release's own doors; it is quoted so a name with a space stays one family, and
       the format is left to the engine, which reads the file's own signature (.ttf, .otf, .woff2). */
    rules.push(`@font-face{font-family:"${family}";font-style:${styleOf(file)};font-weight:${weightOf(file)};`
      + `font-display:swap;src:url("${url}");}`);
    if (!localFamilies.includes(family)) localFamilies.push(family);
  }
  return rules.join('\n');
}

/* One style element holds every registered face, so a rescan replaces the whole sheet instead of piling
   rule on rule. The element is this layer's own node - it is written into <head>, never into the frame. */
function mountFaces(css) {
  let sheet = document.getElementById('unstrata-font-faces');
  if (!css) {
    if (sheet) sheet.textContent = '';
    return;
  }
  if (!sheet) {
    sheet = document.createElement('style');
    sheet.id = 'unstrata-font-faces';
    document.head.append(sheet);
  }
  sheet.textContent = css;
}

function paintStacks(stacks) {
  const style = document.documentElement.style;
  // Code keeps the host's stack. Chat is deliberately absent: the interface face paints it (./theme.js).
  const code = stacks && stacks.code;
  if (code) style.setProperty('--st-font-mono', code);
}

export function fontOptions() { return options; }
export function fontChoice() { return chosen; }
export function localFontCount() { return localFiles; }

/* Hand the registered names to the theme engine, which owns the root's stacks and the Appearance band.
   A boot without that door (the theme engine did not load) still leaves the faces registered. */
function publishFaces() {
  if (typeof window.unstrataFontFaces === 'function') window.unstrataFontFaces(localFamilies);
}

/* `GET /api/fonts`. A host that does not answer still gets its files registered: the folder listing is
   only useful to the host's switcher, while the faces themselves are files two doors serve - the static
   server's `fonts/` folder and, for an imported face, `/api/fonts/`. */
export async function loadFonts() {
  const answer = await api.get('/api/fonts');
  const local = answer && Array.isArray(answer.local) ? answer.local : [];
  localFiles = local.length;
  localFamilies = [];
  mountFaces(formatFaces(local));
  publishFaces();
  if (!answer || answer.ok === false) return answer;
  options = Array.isArray(answer.fonts) ? answer.fonts : [];
  if (answer.ui) chosen = { ui: answer.ui.ui || '', chat: answer.ui.chat || '', code: answer.ui.code || '' };
  paintStacks(answer.stacks);
  return answer;
}

/* The face the person handed the pane. The bytes go up as the request body - a `File` already IS the byte
   string the host wants, and this release carries no base64 helper to pay for - with the name in the
   query, because a file name is not a path segment this window should build. `authorizedFetch` is the door
   that carries this boot's token, so the write is answered as this window's own and never has to lean on
   the browser's Origin header to be trusted.
   The answer is then re-read through `loadFonts()` rather than pasted into the sheet here: the host's
   listing is the one truth about which faces exist, so a file the host refused - a renamed document, a
   name that walked out of the folder, a file over the ceiling - never becomes a pill that paints nothing. */
export async function importFont(file) {
  const name = String((file && file.name) || '');
  if (!name) return { ok: false, error: 'no file was chosen' };
  const door = `/api/fonts/import?name=${encodeURIComponent(name)}`;
  let answer;
  try {
    const reply = await authorizedFetch(door, { method: 'POST', body: file });
    answer = await reply.json().catch(() => ({ ok: false, error: 'the host answered without a body' }));
    if (answer && typeof answer === 'object') answer.status = reply.status;
  } catch {
    return { ok: false, error: 'the host did not answer the import' };
  }
  if (answer && answer.ok) await loadFonts();
  return answer || { ok: false, error: 'the host answered without a body' };
}

/* ---------- the four dials of Appearance ----------
   The weight, the cut, the body size and the leading: read from what the host stores (compat/prefs.rs,
   through ./prefs.js) and written onto the root as the tokens the sheets already read. Each dial moves a
   RUNG of the ladder rather than one rule.
   The size rewrites the five type tokens around its own number and keeps the gaps the ladder was cut with
   (11/12/13/15/18 at the shipped 13); the leading does the same to the three leading rungs (1.25/1.45/1.7
   at the shipped 1.45); the weight moves the three weight rungs as a set (400/500/600 at 400), so a
   heading stays heavier than the sentence under it at every setting. At the shipped numbers every write
   below is the value unstrata-tokens.css already declares, so a window that touched nothing paints exactly
   what it painted before this block existed. */
const TYPE_EDGES = { fontWeight: [300, 700], fontSize: [11, 20], lineHeight: [1.1, 2.2] };

/* The value a dial answers: the host's number when it is a number, inside the band the host itself
   accepts, folded onto the step the dial moves in. A value written by a newer build is read, not trusted. */
function dialed(name, fallback, edges, step) {
  const raw = Number(uiPref(name, fallback));
  const held = Number.isFinite(raw) ? raw : fallback;
  const inside = Math.min(edges[1], Math.max(edges[0], held));
  const stepped = step ? Math.round(inside / step) * step : inside;
  return Math.round(stepped * 100) / 100;
}

export function typographyNow() {
  return {
    weight: dialed('fontWeight', 400, TYPE_EDGES.fontWeight, 50),
    style: uiPref('fontStyle', 'normal') === 'italic' ? 'italic' : 'normal',
    size: dialed('fontSize', 13, TYPE_EDGES.fontSize, 1),
    leading: dialed('lineHeight', 1.45, TYPE_EDGES.lineHeight, 0.05),
  };
}

/* Paint the four numbers. The cut lands on `--st-ui-style`, which the body's own rule reads; a component
   that must stay upright - a code block, a column of numbers - still names its own style and wins there,
   exactly as it wins on its own weight. */
function applyTypography() {
  const type = typographyNow();
  const root = document.documentElement.style;
  root.setProperty('--st-text-xs', `${type.size - 2}px`);
  root.setProperty('--st-text-note', `${type.size - 1}px`);
  root.setProperty('--st-text-sm', `${type.size}px`);
  root.setProperty('--st-text-md', `${type.size + 2}px`);
  root.setProperty('--st-text-lg', `${type.size + 5}px`);
  root.setProperty('--st-leading-tight', String(Math.round((type.leading - 0.2) * 100) / 100));
  root.setProperty('--st-leading-base', String(type.leading));
  root.setProperty('--st-leading-loose', String(Math.round((type.leading + 0.25) * 100) / 100));
  root.setProperty('--st-weight-regular', String(type.weight));
  root.setProperty('--st-weight-medium', String(Math.min(900, type.weight + 100)));
  root.setProperty('--st-weight-semibold', String(Math.min(900, type.weight + 200)));
  root.setProperty('--st-ui-style', type.style);
  return type;
}

/* The four numbers live on the host's file, and that file answers after this module was imported: the same
   event every other painter follows re-lays the ladder the moment the host's values are known, so a window
   told to sit at 600 and 1.6 does not spend its first frames at 400 and 1.45. */
document.addEventListener('unstrata-prefs', () => applyTypography());
applyTypography();
