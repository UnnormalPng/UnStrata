/* native-settings.js - Stage 3A: the Settings screen - appearance, fonts, tools, the modular tool plate, the web tools plate, audio and about. Split out of native.js without behavior changes. */

import { api, toolPermissionOn } from './api-client.js';
import { arr, inspector, num, obj, setVisionFallbackMode, setWhileWriting, str, visionFallbackMode, whileWriting } from './state.js';
import { attachChangeListener, audioInputs, audioOutputs, audioSummary, chosenInputId, chosenOutputId, refreshDeviceList, releaseAudioHardware, scanWithMic, startInputMeter, storeInputChoice, storeOutputChoice } from './audio-io.js';
import { currentRoute, go, route, selectTab } from './native.js';
import { el, liveLine, offlineLine, plate, sprite } from './native-frame.js';
import { factRow, ONE } from './native-monitor.js';
import { fontChoice, fontOptions, importFont, loadFonts, localFontCount, typographyNow } from './fonts.js';
import { forgetModularTools } from './tool-exec.js';
import { SOUND_PROFILES, openSoundsFolder } from './monitor.js';
import { playCue, writeVolume } from './composer.js';
import { clampVolume, setSoundOn, setSoundProfile, soundOn, soundProfile, soundVolume, SOUND_VOLUME_DEFAULT } from './state.js';
import { buildHooksPlate } from './inspector.js';
import { schedule } from './scheduler.js';
import { send, store } from './native-chat.js';
import { uiPref, writeUiPref } from './prefs.js';
import { foldId, makeFold } from './folds.js';
import { isModuleRegistryBusy, mountModuleRegistry, refreshModuleRegistry, withModuleRegistryBusy } from './module-registry.js';

const SETTINGS_TABS = ['appearance', 'tools', 'updates', 'audio', 'about'];

/* ---------- the Appearance cards: the Liquid Glass constructor ----------
   Four compact cards over the one reference theme. There is no theme to switch to, so nothing here asks
   the host: every control writes one fact on the glass build in browser storage through the theme
   engine's doors, and the rail sheet, these cards and the CSS variables are the same decision. */

/* A slider with its number beside it. The number is clickable: a typed value lands through the slider's
   own event, so the fill, the readout and the CSS variable move in one frame. */
function glassField(label, opts) {
  const input = el('input', 'glass-range', {
    type: 'range', min: String(opts.min), max: String(opts.max), step: String(opts.step), value: String(opts.get())
  });
  input.setAttribute('aria-label', label);
  const field = el('div', 'glass-field');
  const head = el('div', 'glass-field__head');
  /* UI Overhaul 2: a field riding a two-column row carries the readout only - the row's own title is
     the label, so a second one beside it would name the same control twice. */
  if (!opts.bare) head.append(el('span', 'glass-field__label', { text: label }));
  const readout = el('span', 'glass-field__value');
  head.append(readout);
  /* The one-click way home: a dial that drifts needs a door that carries it back. The pill appears
     only when the field was handed a reset, and it lands the default through the same apply the drag
     uses, so the fill, the readout and the host's record move in one frame. */
  if (typeof opts.reset === 'function') {
    const reset = el('button', 'glass-field__reset', { type: 'button', text: 'Reset' });
    reset.setAttribute('aria-label', `Reset ${label} to its default`);
    reset.addEventListener('click', () => {
      opts.reset();
      input.value = String(opts.get());
      show();
    });
    head.append(reset);
  }
  const show = () => {
    const next = opts.format ? opts.format(input.value) : `${input.value}${opts.unit}`;
    if (readout.textContent !== next) readout.textContent = next;
  };
  show();
  input.addEventListener('input', () => {
    show();
    opts.apply(Number(input.value));
  });
  field.append(head, input);
  if (typeof window.unstrataNumericEdit === 'function') window.unstrataNumericEdit(readout, input);
  /* A sync re-reads the fact the theme engine holds. A number being typed is never overwritten, so a
     value in the editor is not fought by a tick from the scheduler. */
  field.sync = () => {
    if (readout.dataset.editing === '1') return;
    const next = String(opts.get());
    if (input.value !== next) input.value = next;
    show();
  };
  return field;
}

/* A colour picker: a 38x26 chip and the hex it holds, read back at the right edge. */
function glassSwatch(label, opts) {
  const row = el('div', 'glass-swatch');
  row.setAttribute('role', 'group');
  row.setAttribute('aria-label', label);
  row.append(el('span', 'glass-swatch__label', { text: label }));
  const input = el('input', 'glass-color', { type: 'color', value: opts.get() });
  input.setAttribute('aria-label', label);
  const code = el('span', 'glass-swatch__hex');
  const show = () => { code.textContent = String(opts.get() || '').toUpperCase(); };
  show();
  input.addEventListener('input', () => {
    opts.apply(input.value);
    show();
  });
  row.append(input, code);
  row.sync = () => {
    input.value = opts.get();
    show();
  };
  return row;
}

/* A segmented band: one pressed face. A press paints the fact and the card stays exactly where it was. */
function glassDial(label, names, opts) {
  const dial = el('div', 'glass-dial', { role: 'group', 'aria-label': label });
  for (const name of names) {
    const item = el('button', 'glass-dial__item', { type: 'button', 'data-band': name });
    item.textContent = name[0].toUpperCase() + name.slice(1);
    item.addEventListener('click', () => {
      opts.apply(name);
      paintAppearance();
    });
    dial.append(item);
  }
  dial.sync = () => {
    const pressed = opts.get();
    for (const item of dial.querySelectorAll('.glass-dial__item')) {
      item.setAttribute('aria-pressed', String(item.dataset.band === pressed));
    }
  };
  return dial;
}

/* The interface face is a band of pills plus one field. The pills carry Inter, Open Sans, and every face
   ./src/fonts.js registered from a file in `fonts/`; the field carries any family installed on this
   machine that no file ships. A press or a typed name writes the choice through the theme engine's door,
   which paints the root's `--st-font-sans` AND `--st-font-chat` in the same frame - the interface and the
   transcript change together, and the card itself never moves. */
function glassFonts() {
  const dial = el('div', 'glass-dial glass-dial--fonts', { role: 'group', 'aria-label': 'Font family' });
  const families = () => (typeof window.unstrataFontFamilies === 'function'
    ? window.unstrataFontFamilies() : ['Inter', 'Open Sans']);
  const chosen = () => (typeof window.unstrataFontFamily === 'function' ? window.unstrataFontFamily() : '');
  /* The band is rebuilt only when the LIST changed - a font scan that found the same folder leaves the
     same pills and the same focus in place. */
  const render = () => {
    const names = families();
    const painted = [...dial.querySelectorAll('.glass-dial__item')].map((pill) => pill.dataset.font).join('|');
    if (painted !== names.join('|')) {
      dial.textContent = '';
      for (const family of names) {
        const pill = el('button', 'glass-dial__item', { type: 'button', 'data-font': family });
        pill.textContent = family;
        pill.title = `Paint the interface and the transcript in ${family}.`;
        /* A font press paints the stack in this frame and the card keeps its place: a control surface, not
           a menu that dismisses itself. */
        pill.addEventListener('click', () => {
          if (typeof window.unstrataFontChoose === 'function') window.unstrataFontChoose(family);
          paintAppearance();
        });
        dial.append(pill);
      }
    }
    const face = chosen();
    for (const pill of dial.querySelectorAll('.glass-dial__item')) {
      pill.setAttribute('aria-pressed', String(pill.dataset.font === face));
    }
  };
  render();
  dial.sync = render;
  return dial;
}

/* One field for a face no pill carries: a family installed on this machine. Enter or Apply writes it;
   the theme engine validates the name, so a string that is not a family simply falls back to Inter. */
function glassFontField() {
  const row = el('div', 'glass-font');
  const input = el('input', 'glass-font__input', {
    type: 'text',
    placeholder: 'Type an installed font family (Segoe UI, Arial, ...)',
    maxlength: '64',
    autocomplete: 'off',
    spellcheck: 'false'
  });
  input.setAttribute('aria-label', 'Custom font family');
  const apply = el('button', 'glass-font__apply', { type: 'button', text: 'Apply face' });
  const take = () => {
    const name = String(input.value || '').trim();
    if (!name) return;
    if (typeof window.unstrataFontChoose === 'function') window.unstrataFontChoose(name);
    paintAppearance();
  };
  apply.addEventListener('click', take);
  input.addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') return;
    event.preventDefault();
    take();
  });
  row.append(input, apply);
  row.sync = () => {
    if (document.activeElement === input) return;
    input.value = (typeof window.unstrataFontFamily === 'function' ? window.unstrataFontFamily() : '') || '';
  };
  row.sync();
  return row;
}

/* One clean two-column row (UI Overhaul 2): the title and its one-line description sit on the left,
   the control aligned on the right, and a narrow window stacks the pair instead of crushing either.
   Every settings control in this pane rides this row, so no tab carries a centered vertical pile
   again - the same grammar the permission rows and the audio rows already used. */
function setRow(title, description, control) {
  const row = el('div', 'st-set-row');
  const text = el('div', 'st-set-row__text');
  text.append(el('div', 'st-set-row__title', { text: title }));
  if (description) text.append(el('div', 'st-set-row__desc xs muted', { text: description }));
  const slot = el('div', 'st-set-row__control');
  if (control) slot.append(control);
  row.append(text, slot);
  return row;
}

function glassCard(title, groupLabel) {
  const card = el('section', 'glass-card');
  card.append(el('h3', 'glass-card__title', { text: title }));
  const body = el('div', 'glass-card__body', { role: 'group', 'aria-label': groupLabel });
  card.append(body);
  return { card, body };
}

/* Every control the pane owns, so one sync re-reads the whole build from the theme engine. */
let appearanceControls = [];

/* A face can join while this pane stands open: the import door registers one, or the host's folder scan
   lands after the card was built. ./src/fonts.js publishes every list it registers on
   `unstrata-font-faces`, so the pane follows that event instead of waiting for a click somewhere else in
   the card - and it follows it ONCE, from one listener for the life of this module, because a pane rebuilt
   twenty times would otherwise carry twenty listeners syncing a card that no longer exists. */
let faceListWatched = false;
let schemeWatched = false;
function watchFaceList() {
  if (faceListWatched) return;
  faceListWatched = true;
  document.addEventListener('unstrata-font-faces', () => paintAppearance());
  /* The rail door can move the scheme while this pane stands open, so the pane follows the scheme
     event the engine announces instead of keeping its own answer. One listener for the life of the
     module, the same contract as the face list above. */
  if (!schemeWatched) {
    schemeWatched = true;
    document.addEventListener('unstrata-scheme', () => paintAppearance());
  }
}

/* The two gradient nodes the person may move are gone with the silk field: Phase UI-1 paints no
   ambient layer, so there is no weave left to place a light over. */

function buildAppearanceCards(section) {
  appearanceControls = [];
  watchFaceList();
  const call = (name, value) => { if (typeof window[name] === 'function') window[name](value); };

  /* 1. Appearance: the scheme, the face, and the four numbers of the face. One monochrome design, two
     schemes - Dark is a deep matte black canvas with crisp white ink, Light is a clean off-white canvas
     with crisp black ink - and the glass, glow, button shadow and ambient silk cards are gone with the
     design they used to edit: there is no lens, no halo and no field left to dial. */
  const glass = glassCard('Theme and type', 'Theme and type');
  /* The Workstation Theme Studio: one pill per curated preset - a small circular preview dot in the
     theme's own canvas with its accent as the ring, and the theme's name beside it. The list comes
     from the theme engine's own registry, so the band never keeps a second copy of the names; the
     pressed pill reads the live palette, and every move - this band, the rail sheet, the header
     toggle - re-syncs it through the engine's own `unstrata-scheme` event. */
  const THEME_FALLBACK = [
    { id: 'oled-black', label: 'OLED Black', family: 'dark', bg: '#000000', accent: '#ffffff' },
    { id: 'pure-white', label: 'Pure White', family: 'light', bg: '#ffffff', accent: '#000000' },
  ];
  function themeSwatches() {
    const row = el('div', 'theme-swatch-row', { role: 'group', 'aria-label': 'Theme' });
    const list = (typeof window.unstrataThemeList === 'function' ? window.unstrataThemeList() : null) || THEME_FALLBACK;
    const pills = [];
    for (const theme of list) {
      const pill = el('button', 'theme-swatch-pill', { type: 'button', 'data-theme-swatch': theme.id });
      const dot = el('span', 'theme-swatch-pill__dot');
      dot.style.background = theme.bg;
      dot.style.borderColor = theme.accent;
      pill.append(dot, el('span', '', { text: theme.label }));
      pill.setAttribute('aria-pressed', 'false');
      pill.addEventListener('click', () => {
        if (typeof window.unstrataThemeSet === 'function') window.unstrataThemeSet(theme.id);
        sync();
      });
      row.append(pill);
      pills.push(pill);
    }
    const sync = () => {
      const live = typeof window.unstrataTheme === 'function' ? window.unstrataTheme() : '';
      for (const pill of pills) {
        pill.setAttribute('aria-pressed', pill.dataset.themeSwatch === live ? 'true' : 'false');
      }
    };
    sync();
    return { element: row, sync };
  }
  const swatches = themeSwatches();
  /* The band owns the row's full width (the stacked-row rule in components.css): the words above,
     the seven pills below at their natural size - never squeezed into a dial's narrow slot. */
  const themeRow = setRow('Theme', 'Two strictly achromatic workstation presets: OLED Black on a #000000 canvas and Pure White on a #ffffff canvas, R == G == B end to end. The quick toggle in the top bar flips the family.', swatches.element);
  themeRow.classList.add('st-set-row--stack');
  glass.body.append(themeRow);
  const fonts = glassFonts();
  const customFace = glassFontField();
  glass.body.append(setRow('Interface typeface', 'The face this window paints; the transcript follows the same choice.', fonts));
  /* A family installed on this machine but not shipped with the release joins through this field:
     type its name and apply, and the band above gains it. */
  glass.body.append(setRow('Custom family', 'A face installed on this machine that no file ships; type its name and apply.', customFace));
  /* The four numbers of the face chosen above. Which FAMILY paints is the band's business; how that family
     is set down - the weight on its axis, the upright or sloped cut, the body size the ladder is built
     around, the leading it breathes with - is these four dials. Each is a key of the host's own preference
     file (compat/prefs.rs), and ./src/fonts.js re-lays the type, leading and weight tokens around the
     number the moment the key moves: the whole window follows, the next window opens on the same numbers,
     and a browser cache that forgets everything still cannot undo a choice. */
  const weight = glassField('Font weight', {
    /* 300 to 700 is Light through Bold: the span the shipped variable faces actually carry a cut for, so a
       value on this track is real ink rather than a request for the engine to smudge a synthetic bold. */
    min: 300, max: 700, step: 50, unit: '', bare: true,
    format: (v) => String(Math.round(Number(v))),
    get: () => typographyNow().weight,
    apply: (v) => chooseType('fontWeight', Math.round(v)),
    reset: () => chooseType('fontWeight', 400)
  });
  const style = glassDial('Font style', ['normal', 'italic'], {
    get: () => typographyNow().style,
    apply: (name) => chooseType('fontStyle', name)
  });
  const size = glassField('Font size', {
    /* The body rung. 11 px is where this release's own caption already sits, so a dial below it would put
       the smallest text under the floor the sheets were cut for; 20 px is as large a body as a settings
       card can hold a row at without the window outgrowing the screen. */
    min: 11, max: 20, step: 1, unit: ' px', bare: true,
    format: (v) => `${Math.round(Number(v))} px`,
    get: () => typographyNow().size,
    apply: (v) => chooseType('fontSize', Math.round(v)),
    reset: () => chooseType('fontSize', 13)
  });
  const leading = glassField('Line height', {
    /* A multiple of the size, so one number answers both. Under 1.10 the lines of a paragraph touch; over
       2.20 a long answer costs more scrolling than it is worth. */
    min: 1.1, max: 2.2, step: 0.05, unit: '', bare: true,
    format: (v) => Number(v).toFixed(2),
    get: () => typographyNow().leading,
    apply: (v) => chooseType('lineHeight', Number(v)),
    reset: () => chooseType('lineHeight', 1.45)
  });
  glass.body.append(
    setRow('Font weight', 'Light through Bold on the variable axis the shipped faces carry.', weight),
    setRow('Font style', 'Upright or sloped cut for the chosen face.', style),
    setRow('Font size', 'The body rung the type ladder is built around.', size),
    setRow('Line height', 'A multiple of the size: tighter rows, or airier ones.', leading),
  );
  /* The reading width the chat answers in (UI Overhaul 1): Standard keeps the measure the layout
     audit pins; Wide opens the bubble caps for people who read across the full column. One press
     moves the root and the host's own preference file in the same frame - the key is a validated
     pair at the host's door (compat/prefs.rs), so a restart keeps the choice. */
  const reading = glassDial('Chat reading layout', ['standard', 'wide'], {
    get: () => (uiPref('chatReadingWidth', 'standard') === 'wide' ? 'wide' : 'standard'),
    apply: (name) => { void writeUiPref('chatReadingWidth', name); }
  });
  glass.body.append(setRow('Chat reading layout', 'Standard keeps the measure every gate pins; Wide opens the column for long reads.', reading));
  /* The import door, and the one line that answers it. The picker is the browser's own, because this is the
     only control in the pane that reaches outside the window, and a native dialog is what names a file
     honestly - it hands over a real name and real bytes with nothing for this pane to type into. The bytes
     go to the host's door (api/fonts.rs), which sanitises the name, checks the file's own signature against
     the extension it claims, holds the 16 MiB ceiling and writes the face into `Release\data\fonts` - never
     into the tracked `Release\ui\fonts` folder the shipped faces live in. The answer is then read back
     through the host's listing, so a face joins the band only once the host has agreed it is one, and the
     refusal - if there was one - is printed in the host's own words rather than guessed at here. */
  const picker = el('input', 'glass-file', { type: 'file', accept: '.ttf,.otf,.woff2' });
  picker.hidden = true;
  picker.setAttribute('aria-label', 'Import font file');
  const importDoor = el('button', 'glass-button', { type: 'button', text: 'Import font file...' });
  importDoor.title = 'Add a .ttf, .otf or .woff2 to this release. It is kept in Release\\data\\fonts, beside the chats, and never in the shipped ui\\fonts folder.';
  const importNote = el('div', 'glass-card__note xs muted', { 'data-font-import': '1' });
  importDoor.addEventListener('click', () => picker.click());
  picker.addEventListener('change', async () => {
    const file = picker.files && picker.files[0];
    picker.value = '';
    if (!file) return;
    importNote.textContent = `Importing ${file.name}...`;
    const answer = await importFont(file);
    importNote.textContent = answer && answer.ok
      ? `Imported ${answer.file}, ${answer.bytes} bytes, into ${answer.folder}. It is in the band above.`
      : `Not imported: ${(answer && answer.error) || 'the host answered without a reason'}.`;
    /* The band and the state line both read the host's answer, which the import already re-asked for; a
       sync is all the repaint needs, and the card never jumps. */
    paintAppearance();
    paintFontsPane();
  });
  const reset = el('button', 'glass-button', { type: 'button', text: 'Reset defaults' });
  reset.title = 'Restore the dark scheme and the Inter face.';
  reset.addEventListener('click', () => {
    call('unstrataSchemeSet', 'dark');
    call('unstrataFontChoose', 'Inter');
    paintAppearance();
  });
  /* One clean row for the custom-face doors: the two buttons aligned right, the picker hidden beside
     them (the browser's own file dialog is the door), and the two answer lines under the row. */
  const customRow = setRow('Custom fonts', 'Import a face from disk, or restore the shipped defaults.', null);
  const customSlot = customRow.querySelector('.st-set-row__control');
  customSlot.append(importDoor, reset);
  glass.body.append(customRow, picker, importNote);
  /* One line naming what this dial owns and what the host owns: the interface face is this window's
     choice, chat and code stay the stacks the host named. */
  glass.body.append(el('div', 'glass-card__note xs muted', { 'data-font-note': '1' }));
  appearanceControls.push(swatches, fonts, customFace, weight, style, size, leading, reading);
  /* Block 3: the "Frame counter in the header" toggle is gone with the composer-telemetry shelf. The
     frame-cost pill was a diagnostic nobody asked for, its sampler sat behind a switch in the middle of
     the typeface controls, and the Monitor screen already carries the measured frame rate. ./src/fps.js
     stays dormant: with no switch it never activates, and the pacing heartbeat it subscribes to stops
     with its last subscriber. */
  section.append(glass.card);
}

/* Re-read the four cards from the build the theme engine holds. The rail sheet can move the same facts
   without touching this pane, so the cards follow the build rather than keeping their own answer. */
function paintAppearance() {
  const pane = document.querySelector('#settings-panel-appearance');
  if (!pane || pane.hidden || !appearanceControls.length) return null;
  for (const control of appearanceControls) {
    if (typeof control.sync === 'function') control.sync();
  }
  return null;
}

/* The reading width the root paints (UI Overhaul 1). The host's preference file is the single
   source: the root follows the key on every load and on every write, so a wide measure survives a
   restart and a second window opens on the same choice. Standard is the fallback the layout audit
   pins, so an absent key is exactly the measure every gate expects. */
function applyReadingWidth() {
  document.documentElement.dataset.reading = uiPref('chatReadingWidth', 'standard') === 'wide' ? 'wide' : 'standard';
}
document.addEventListener('unstrata-prefs', applyReadingWidth);
applyReadingWidth();

/* One line under a pane title: what this pane is for, in the pane's own words. */
const SETTINGS_COPY = {
  appearance: 'How this window is painted: the two strictly achromatic workstation presets - OLED Black and Pure White - plus the typeface and the four numbers of the face.',
  tools: 'What the assistant may touch. The permission switches gate every tool request; delegation and skills answer with their own policy.',
  updates: 'What the GitHub side holds right now: the newest engine release per channel, and the hash diff between this disk and the tracked release tree. Data, models and the engine are never in any diff.',
  audio: 'The microphone this window listens through and the speaker it answers on, as the browser names them. The live level meter reads the chosen microphone while it is open.',
  about: 'What this build is, and what this machine is, as the host reports both.',
};

/* A plate that holds facts. Its note line is where the host's own sentence lands - a refusal, a
   defaults note, an answer to the folder door. Nothing here invents a value: a fact the host did not
   answer is left out, and the sentence that came back is printed instead. */
function settingsPlate(title, groupLabel) {
  const plate = el('div', 'settings-plate');
  plate.append(el('h3', 'settings-plate__title', { text: title }));
  plate.append(el('div', 'settings-facts', { role: 'group', 'aria-label': groupLabel }));
  plate.append(el('div', 'settings-note xs muted'));
  return plate;
}

/* One type dial moved. The number goes straight to the host's preference file through ./src/prefs.js, the
   only writer that door has; that module dispatches the one event every painter follows, and ./src/fonts.js
   listens on it - so the ladder is re-laid inside this same frame, and a value the host refuses is painted
   back from the copy the host kept. This pane holds no second answer to reconcile. */
function chooseType(name, value) {
  void writeUiPref(name, value);
}

/* The state line of the type dial. One face now paints two surfaces - the interface and the transcript -
   so the line says that plainly instead of printing the host's generic chat role, which read as
   "chat text system" while the person had chosen Inter. The faces that came from files in `fonts/` are
   counted, because that is the answer to "why is my dropped font not in the list?". */
function fontLine() {
  const c = fontChoice();
  const face = typeof window.unstrataFontFamily === 'function' ? window.unstrataFontFamily() : 'Inter';
  const parts = [`Interface and chat face: ${face}`];
  if (c.code) parts.push(`code ${c.code}`);
  /* UI Overhaul 2: the internal face census is gone from the note - "(0 faces beyond Inter and Open
     Sans)" read as a debug counter, not as an answer to anything the person asked. The file count is
     the fact worth keeping: it says whether an imported face has a home. */
  const files = typeof localFontCount === 'function' ? localFontCount() : 0;
  if (files) {
    parts.push(`${files} font file${files === 1 ? '' : 's'} registered - imported faces live in Release\\data\\fonts`);
  } else {
    parts.push('use Import font file... above, or drop a .ttf, .otf or .woff2 into Release\\ui\\fonts, and it appears here');
  }
  return parts.join('; ') + '.';
}

/* Sync the face dial to the face the theme engine is painting, and print what the host owns for chat and
   code. The host's list is asked for once, for chat and code only: a tick that refilled it every frame
   would fight a choice being made. */
async function paintFontsPane() {
  const pane = document.querySelector('#settings-panel-appearance');
  if (!pane || pane.hidden) return null;
  const line = pane.querySelector('[data-font-note]');
  if (!line) return null;
  const face = typeof window.unstrataFontFamily === 'function' ? window.unstrataFontFamily() : 'Inter';
  if (!fontOptions().length) {
    const answer = await loadFonts();
    if (!answer || answer.ok === false) {
      const next = fontLine();
      if (line.textContent !== next) line.textContent = next;
      paintAppearance();
      return face;
    }
  }
  const next = fontLine();
  if (line.textContent !== next) line.textContent = next;
  /* The band re-reads the family list here: ./src/fonts.js registers the faces found in `fonts/` on its
     own clock, and a pane that opened before that answer would otherwise keep the two shipped pills. */
  paintAppearance();
  return face;
}

/* The three switches the transport actually gates on (./src/api-client.js `toolPermissionOn`). The host
   holds the fact: the choice is one preference - the list of families this window allows - written
   through ./src/prefs.js, which hands the answer to the gate. Browser storage keeps no copy, so a
   second profile or a wiped cache cannot allow a tool this host never allowed. */
const PERMISSIONS = [
  { kind: 'shell', label: 'Shell and console' },
  { kind: 'web', label: 'Web search' },
  { kind: 'docs', label: 'Documents and files' },
];

/* The delegation gate and the skill toggles. The delegation fact lives on the host's preference file
   exactly as compat/prefs.rs stores it, and the UI offers only values that door accepts: `allowSubagents`
   is a boolean whose default is off - an unset key reads as false in api/tools.rs (a delegation call
   answers 403 Disabled by policy) and in api/prompt.rs (the tools are stripped from the system prompt),
   so the switch here starts off rather than showing a permission the host never granted. Skill enablement
   lives in one place - data/skills.json, which api/prompt.rs reads so a disabled skill stays out of every
   prompt - and these toggles write it through the same door the Skills screen uses (PATCH /api/skills/{name}),
   so both screens and the agent context can never disagree. A switch therefore asks the host to flip one
   name, then repaints from the host's answer rather than trusting the click. */
/* The speculation mode this window asks the engine for. The three faces are exactly compat/prefs.rs's
   MTP_MODES; an unset key is auto, which is what api/prompt.rs assumes when it writes a downgrade and
   what the launch site plans with. */
function mtpModeNow() {
  const stored = uiPref('mtpMode', 'auto');
  return stored === 'on' || stored === 'off' ? String(stored) : 'auto';
}

function paintSubagentSwitch(root = document) {
  const on = uiPref('allowSubagents', false) === true;
  for (const row of root.querySelectorAll('.perm-row[data-policy]')) {
    const sw = row.querySelector('.perm-row__switch');
    if (!sw) continue;
    sw.setAttribute('aria-pressed', on ? 'true' : 'false');
    row.dataset.on = on ? 'true' : 'false';
  }
}

function paintDesktopControlSwitch(root = document) {
  const on = uiPref('desktopControlEnabled', false) === true;
  for (const row of root.querySelectorAll('.perm-row[data-desktop-control]')) {
    const sw = row.querySelector('.perm-row__switch');
    if (!sw) continue;
    sw.setAttribute('aria-pressed', on ? 'true' : 'false');
    row.dataset.on = on ? 'true' : 'false';
  }
}

/* The skill switches read their state from the host (data/skills.json), not from a local preference, so
   the Settings page and the Skills screen always agree with what the agent context actually sees. A dead
   wire leaves the switches where they were; a refusal does the same. */
async function paintSkillSwitches(root = document) {
  const answer = await api.get('/api/skills');
  if (!answer || answer.ok === false) return;
  const list = root.querySelector('.perm-list[aria-label="Skill toggles"]')
    || document.querySelector('.perm-list[aria-label="Skill toggles"]');
  if (!list) return;
  /* One delegated listener owns every row. Rebuilding the list therefore cannot accumulate
     click handlers, and every installed skill gets a real row from the host's answer. */
  list.textContent = '';
  for (const skill of arr(answer)) {
    const record = obj(skill);
    const name = str(record.name) || str(record.id);
    if (!name) continue;
    const enabled = record.enabled !== false;
    const row = el('div', 'perm-row', { 'data-skill': name });
    row.append(el('div', 'perm-row__label', { text: str(record.description) || name }));
    const sw = el('button', 'perm-row__switch st-switch', {
      type: 'button', 'aria-pressed': enabled ? 'true' : 'false', 'aria-label': `Enable ${name}`,
    });
    row.append(sw);
    list.append(row);
  }
}

function paintMtpSelect(root = document) {
  const chosen = mtpModeNow();
  for (const select of root.querySelectorAll('.mtp-select')) {
    if (hasOption(select, chosen)) select.value = chosen;
  }
}

function paintPermissions(root = document) {
  /* A detached plate is painted too: the settings panes are assembled before they are attached, so a
     document-wide search would find nothing while the rows are still being built. Only the rows the
     transport gates on carry `data-kind`; a switch that gates nothing is left alone. */
  for (const row of root.querySelectorAll('.perm-row[data-kind]')) {
    const on = toolPermissionOn(row.dataset.kind);
    const sw = row.querySelector('.perm-row__switch');
    sw.setAttribute('aria-pressed', on ? 'true' : 'false');
    row.dataset.on = on ? 'true' : 'false';
  }
}

/* Step 7A: the Reply Language switch left this file with the Appearance shelf it sat on. The choice
   is now the three-word pill row in the run column (./inspector.js), and its repaint rides the
   `unstrata-prefs` listener that lives there. */

function buildSettingsTools(section) {
  const gate = el('div', 'settings-plate');
  gate.append(el('h3', 'settings-plate__title', { text: 'Permissions' }));
  const list = el('div', 'perm-list', { role: 'group', 'aria-label': 'Tool permissions' });
  for (const p of PERMISSIONS) {
    const row = el('div', 'perm-row', { 'data-kind': p.kind });
    row.append(el('div', 'perm-row__label', { text: p.label }));
    const sw = el('button', 'perm-row__switch st-switch', { type: 'button', 'aria-pressed': 'true', 'aria-label': `Allow ${p.label}` });
    sw.addEventListener('click', () => {
      const allowed = PERMISSIONS.filter((p) => toolPermissionOn(p.kind)).map((p) => p.kind);
      const next = toolPermissionOn(p.kind) ? allowed.filter((k) => k !== p.kind) : [...allowed, p.kind];
      void writeUiPref('toolPermissions', next);
      paintPermissions();
    });
    row.append(sw);
    list.append(row);
  }
  /* The plate paints the host's answer, not a guess: until the door has answered, every family reads as
     allowed, which is what a host with no stored choice means. */
  paintPermissions(list);
  gate.append(list);
  gate.append(el('div', 'settings-note xs muted'));
  section.append(gate);
  section.append(settingsPlate('Tools this host answers', 'Tools this host answers'));

  /* The delegation switch. Off is the shipped answer, and the switch starts off to match it: api/tools.rs
     refuses a subagent tool call with `Disabled by policy` (403) and api/prompt.rs keeps those tools out of
     the system prompt until `allowSubagents` says otherwise, so a control nobody touched never shows a
     permission this host would not grant. */
  const delegation = el('div', 'settings-plate');
  delegation.append(el('h3', 'settings-plate__title', { text: 'Delegation' }));
  const subRow = el('div', 'perm-row', { 'data-policy': 'subagents' });
  subRow.append(el('div', 'perm-row__label', { text: 'Allow subagents' }));
  const subSwitch = el('button', 'perm-row__switch st-switch', { type: 'button', 'aria-pressed': 'false', 'aria-label': 'Allow subagents' });
  subSwitch.addEventListener('click', async () => {
    const next = uiPref('allowSubagents', false) !== true;
    await writeUiPref('allowSubagents', next);
    paintSubagentSwitch();
  });
  subRow.append(subSwitch);
  delegation.append(subRow);
  delegation.append(el('div', 'settings-note xs muted', { text: 'Off: a delegation call answers Disabled by policy and the tools stay out of the prompt. On: this host may hand one step to another agent.' }));
  paintSubagentSwitch(delegation);
  section.append(delegation);

  /* The desktop control switch. Off is the shipped answer, and the switch starts off to match it: with it
     off, api/prompt.rs keeps the desktop tools out of the prompt, api/tools.rs refuses a desktop call with
     403, and the SendInput surface (/api/desktop/action) answers a refusal before any event is sent. It is
     off by default because synthetic mouse and keyboard input is exactly what Defender and SmartScreen flag
     on a fresh install, so a person who never asked for it never has to explain it. */
  const desktop = el('div', 'settings-plate');
  desktop.append(el('h3', 'settings-plate__title', { text: 'Desktop control' }));
  const deskRow = el('div', 'perm-row', { 'data-desktop-control': 'true' });
  deskRow.append(el('div', 'perm-row__label', { text: 'Desktop automation' }));
  const deskSwitch = el('button', 'perm-row__switch st-switch', { type: 'button', 'aria-pressed': 'false', 'aria-label': 'Allow desktop control' });
  deskSwitch.addEventListener('click', async () => {
    const next = uiPref('desktopControlEnabled', false) !== true;
    await writeUiPref('desktopControlEnabled', next);
    paintDesktopControlSwitch(desktop);
  });
  deskRow.append(deskSwitch);
  desktop.append(deskRow);
  desktop.append(el('div', 'settings-note xs muted', { text: 'Off: the desktop tools stay out of the prompt and a click or keystream is refused. On: this host may read the screen and drive the mouse and keyboard. Off by default so fresh installs do not trip Defender or SmartScreen.' }));
  paintDesktopControlSwitch(desktop);
  section.append(desktop);

  /* The skill toggles. A press asks the host to flip one name (PATCH /api/skills/{name}), which writes
     data/skills.json - the same file api/prompt.rs reads for the agent context - so a disabled skill
     stays out of every prompt from the next turn on, and both the Settings page and the Skills screen
     read the same answer. */
  const skills = el('div', 'settings-plate');
  skills.append(el('h3', 'settings-plate__title', { text: 'Skills' }));
  const skillList = el('div', 'perm-list', { role: 'group', 'aria-label': 'Skill toggles' });
  skillList.addEventListener('click', async (event) => {
    const sw = event.target && event.target.closest ? event.target.closest('.perm-row__switch') : null;
    const row = sw && sw.closest ? sw.closest('[data-skill]') : null;
    if (!sw || !row) return;
    const name = row.dataset.skill;
    const enabled = sw.getAttribute('aria-pressed') === 'true';
    sw.disabled = true;
    try {
      const answer = await api.patch(`/api/skills/${encodeURIComponent(name)}`, { enabled: !enabled });
      if (answer && answer.ok !== false) await paintSkillSwitches();
    } finally {
      sw.disabled = false;
    }
  });
  skills.append(skillList);
  skills.append(el('div', 'settings-note xs muted', { text: 'On: the rule set stays indexed in every prompt and its full text is injected when a turn matches it. Off: loadable by name only.' }));
  void paintSkillSwitches(skills);
  section.append(skills);
}

/* Stage 3B: the Models tab is gone from App Settings. Its two plates moved, not vanished: the launch
   defaults and the weights folder already live on the Models screen (the launch shelf and the folder
   bar), so the tab only painted a second copy - and the Attachment readers plate moved here into the
   Tools pane, below the permission switches, because readers are about what the assistant ingests. */

/* Step 7A: the Engine pane is gone from App Settings. Its doors - Start / Stop / Restart - and its
   speculation select now stand on the Models screen inside the engine card (./inspector.js,
   buildLaunchPlate), beside the load mode, the performance tier and the inference port, all of them
   labeled as applying on engine start/restart. The engine's state facts are already printed on the
   card's badge, note line and Details block, so the tab only painted a second copy. */

function buildSettingsAbout(section) {
  section.append(settingsPlate('This build', 'This build'));
  section.append(settingsPlate('This machine', 'This machine'));
  /* UI polish: the Windows hooks diagnostics moved here from RUN SETTINGS - the same three facts the
     host answers, painted through the inspector's own builder. */
  section.append(buildHooksPlate());
}

/* A smoked-glass dropdown: a trigger button that opens a list of option buttons, built over the same law
   as every other control in ./components.css (translucent plate, hairline edge, no backdrop
   blur). The options come from the browser's own device list through ./src/audio-io.js and are rebuilt
   every time a scan lands, so a device that went away cannot be picked off a stale sheet. An empty value
   is always offered and means the machine's own choice; a pick fires `onChange` with the value, which the
   pane writes through preferences. The dropdown only names a device - it holds no stream of its own, so
   there is nothing for it to release. */
function glassDropdown(options, initialValue, onChange) {
  const root = el('div', 'glass-dropdown');
  const trigger = el('button', 'glass-dropdown__trigger', { type: 'button' });
  const valueEl = el('span', 'glass-dropdown__value');
  const chevron = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  chevron.setAttribute('class', 'glass-dropdown__chevron');
  chevron.setAttribute('viewBox', '0 0 24 24');
  chevron.setAttribute('width', '14');
  chevron.setAttribute('height', '14');
  chevron.setAttribute('aria-hidden', 'true');
  const chevronPath = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  chevronPath.setAttribute('d', 'M6 9l6 6 6-6');
  chevronPath.setAttribute('fill', 'none');
  chevronPath.setAttribute('stroke', 'currentColor');
  chevronPath.setAttribute('stroke-width', '2');
  chevronPath.setAttribute('stroke-linecap', 'round');
  chevronPath.setAttribute('stroke-linejoin', 'round');
  chevron.append(chevronPath);
  trigger.append(valueEl, chevron);
  const list = el('ul', 'glass-dropdown__list');
  root.append(trigger, list);

  let value = String(initialValue || '');
  let open = false;
  /* Stage 9.7b: the signature of the options the shelf last drew. A settings visit that re-asks the
     machine for the same device list must not rebuild the shelf: every rebuild re-attached a click
     listener to every option on top of the ones already in the list. */
  let optionsSig = '';

  function optionLabel(opt) {
    /* Stage 4B: the empty value is the machine's own pick, named plainly - "System Default". */
    return opt.value === '' ? 'System Default' : (opt.label || opt.value);
  }

  function render() {
    list.textContent = '';
    for (const opt of options) {
      const btn = el('button', 'glass-dropdown__option', { type: 'button' });
      btn.textContent = optionLabel(opt);
      btn.dataset.value = String(opt.value);
      if (String(opt.value) === value) btn.classList.add('is-selected');
      btn.addEventListener('click', () => {
        value = String(opt.value);
        close();
        render();
        onChange(value);
      });
      list.append(btn);
    }
    const shown = options.find((o) => String(o.value) === value) || { value: '', label: '' };
    valueEl.textContent = optionLabel(shown);
  }

  function open_() {
    open = true;
    root.classList.add('is-open');
    list.setAttribute('aria-hidden', 'false');
  }
  function close() {
    if (!open) return;
    open = false;
    root.classList.remove('is-open');
    list.setAttribute('aria-hidden', 'true');
  }

  trigger.addEventListener('click', () => { if (open) close(); else open_(); });
  trigger.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') close();
    else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); open_(); }
  });
  document.addEventListener('click', (e) => { if (!root.contains(e.target)) close(); });

  return {
    root,
    setValue(v) { value = String(v || ''); render(); },
    getValue() { return value; },
    setOptions(opts) {
      const sig = opts.map((o) => `${o.value}:${o.label}`).join('|');
      if (sig === optionsSig) return;
      optionsSig = sig;
      options = opts;
      if (!options.some((o) => String(o.value) === value)) value = '';
      render();
    },
  };
}

/* The browser's device list as dropdown options: System Default first, then each named device.
   Night Stage C: the browser names USB endpoints with raw hardware IDs that wrap into a four-line
   slab inside a dropdown; the shelf shows the short name and the full string lives on the option's
   `full` field for the row's Device details line. */
function shortDeviceLabel(full) {
  const text = String(full || '').trim();
  if (text.length <= 48) return text;
  const cut = text.slice(0, 48);
  const space = cut.lastIndexOf(' ');
  return `${space > 16 ? cut.slice(0, space) : cut}...`;
}
function deviceOptions(devices) {
  const opts = [{ value: '', label: 'System Default', full: 'System Default' }];
  for (const device of devices) {
    const full = String(device.label || `${device.kind} ${device.deviceId}`);
    opts.push({ value: String(device.deviceId), label: shortDeviceLabel(full), full });
  }
  return opts;
}

/* A select answers indexed reads only, so membership is walked instead of assuming an array. */
function hasOption(select, value) {
  const options = select.options;
  for (let index = 0; index < options.length; index += 1) {
    if (String(options[index].value) === String(value)) return true;
  }
  return false;
}

/* Stage 4B: one session listener for devicechange, attached the first time the Audio pane is built.
   ./src/audio-io.js debounces the burst and re-reads the list; the pane below follows the
   `unstrata-audio-devices` event the refresh announces, so the dropdowns never keep a stale device. */
let audioChangeWatched = false;
let audioPaneWatched = false;

function buildSettingsAudio(section) {
  if (!audioChangeWatched) {
    audioChangeWatched = true;
    attachChangeListener();
  }
  /* The pane repaints its dropdowns from the machine's own answer whenever the device list changes:
     after the permission grant below, after a devicechange event, after a manual scan. One listener
     for the life of the module, the same contract as the font-face watch in the Appearance pane. */
  if (!audioPaneWatched) {
    audioPaneWatched = true;
    document.addEventListener('unstrata-audio-devices', () => {
      const screen = document.querySelector('.main__body[data-screen="settings"]');
      if (!screen) return;
      const inputDrop = screen.querySelector('.audio-row[data-end="input"] .glass-dropdown');
      const outputDrop = screen.querySelector('.audio-row[data-end="output"] .glass-dropdown');
      if (inputDrop && inputDrop.__setDevices) inputDrop.__setDevices(deviceOptions(audioInputs()));
      if (outputDrop && outputDrop.__setDevices) outputDrop.__setDevices(deviceOptions(audioOutputs()));
      const note = screen.querySelector('.audio-note');
      if (note) note.textContent = audioSummary();
    });
  }
  const plate = settingsPlate('Audio input and output', 'Audio devices');
  const facts = plate.querySelector('.settings-facts');
  const dropdowns = {};
  for (const end of [['input', audioInputs, storeInputChoice, 'Audio input (Microphone)', 'Choose the microphone'], ['output', audioOutputs, storeOutputChoice, 'Audio output (Speaker)', 'Choose the speaker']]) {
    const name = String(end[0]);
    const lister = end[1];
    const store = end[2];
    const row = el('div', 'audio-row');
    row.dataset.end = name;
    const endText = el('div', 'perm-row__text');
    endText.append(
      el('div', 'perm-row__label', { text: end[3] }),
      el('div', 'perm-row__desc xs muted', { text: name === 'input' ? 'The microphone the pane dictates through.' : 'The speaker the window routes to.' }),
    );
    row.append(endText);
    const dropdown = glassDropdown(
      deviceOptions(lister()),
      String(name === 'input' ? chosenInputId() : chosenOutputId()),
      (picked) => {
        /* Switching devices frees the microphone and the context this pane may be holding for the level
           meter, so the driver is not kept busy by the old endpoint while the new one is named. A dictation
           capture in flight is reserved and survives. */
        releaseAudioHardware();
        const found = lister().find((device) => String(device.deviceId) === picked);
        void store(picked || 'default', found ? String(found.label || '') : '');
        if (name === 'output') {
          /* The pick is remembered; whether this webview can actually route to the named sink is a
             fact about the machine, and the note below says it plainly instead of the control lying. */
          const note = plate.querySelector('.audio-note');
          if (note) note.textContent = audioSummary();
        }
      },
    );
    /* The pane's repaint door: the device-event listener above reaches the dropdown through this. */
    dropdown.root.__setDevices = (opts) => dropdown.setOptions(opts);
    row.append(dropdown.root);
    /* Night Stage C: the raw hardware ID behind a device name lives behind one quiet disclosure, not
       in the face of the row. The line prints the full string of whatever the shelf is set to. */
    const detailsBtn = el('button', 'glass-field__reset', { type: 'button', text: 'Device details' });
    detailsBtn.setAttribute('aria-label', `Show the full hardware identifier of the selected ${name === 'input' ? 'microphone' : 'speaker'}`);
    const detailsLine = el('div', 'audio-device-details xs muted', { hidden: 'true', role: 'status' });
    detailsBtn.addEventListener('click', () => {
      const shown = deviceOptions(lister()).find((o) => o.value === dropdown.getValue());
      detailsLine.textContent = shown && shown.full
        ? shown.full
        : 'No device is selected; the System Default answers.';
      detailsLine.hidden = !detailsLine.hidden;
    });
    row.append(detailsBtn, detailsLine);
    facts.append(row);
    dropdowns[name] = dropdown;
  }
  const scanRow = el('div', 'audio-scan-row');
  const scanText = el('div', 'perm-row__text');
  scanText.append(
    el('div', 'perm-row__label', { text: 'Microphone access' }),
    el('div', 'perm-row__desc xs muted', { text: 'The grant is what gives the browser the device labels.' }),
  );
  scanRow.append(scanText);
  const scanButton = el('button', 'audio-scan-btn', { type: 'button', text: 'Scan / Allow Mic' });
  scanButton.addEventListener('click', async () => {
    /* The permission grant is what gives the browser the device LABELS; the refresh that follows
       announces itself, and the pane listener above repaints both dropdowns from the new list. */
    await scanWithMic();
    dropdowns.input.setOptions(deviceOptions(audioInputs()));
    dropdowns.output.setOptions(deviceOptions(audioOutputs()));
    const note = plate.querySelector('.audio-note');
    if (note) note.textContent = audioSummary();
  });
  scanRow.append(scanButton);
  facts.append(scanRow);

  /* The live input level: it reads the microphone the pane is about to dictate through, so a person can
     see that the picker named the microphone they are actually speaking into. It is opened only by this
     button (a capture needs a user gesture), and it gives the hardware back the moment the pane stops
     wanting it - on a device switch above, on leaving the Audio tab, or on the way out of Settings. */
  const meterRow = el('div', 'audio-meter-row');
  const meterText = el('div', 'perm-row__text');
  meterText.append(
    el('div', 'perm-row__label', { text: 'Live input level' }),
    el('div', 'perm-row__desc xs muted', { text: 'See the mic you are actually speaking into.' }),
  );
  meterRow.append(meterText);
  const meter = el('div', 'audio-meter');
  const track = el('div', 'audio-meter__track');
  const fill = el('div', 'audio-meter__fill');
  const peak = el('div', 'audio-meter__peak');
  track.append(fill, peak);
  const db = el('span', 'audio-meter__db', { text: '--' });
  meter.append(track, db);
  const toggle = el('button', 'audio-meter__toggle', { type: 'button', text: 'Start level meter' });
  let meterState = null;
  const note = plate.querySelector('.settings-note');
  const paintMeter = (sample) => {
    fill.style.width = `${Math.round(sample.level * 100)}%`;
    peak.style.left = `${Math.round(sample.peak * 100)}%`;
    db.textContent = `${Math.round(sample.db)} dB`;
  };
  toggle.addEventListener('click', async () => {
    if (meterState && meterState.active) {
      meterState.stop();
      meterState = null;
      fill.style.width = '0%';
      peak.style.left = '0%';
      db.textContent = '--';
      toggle.textContent = 'Start level meter';
      return;
    }
    const result = await startInputMeter(paintMeter);
    if (result.meter) {
      meterState = result.meter;
      toggle.textContent = 'Stop level meter';
    } else {
      note.textContent = result.reason || audioSummary();
    }
  });
  meterRow.append(meter, toggle);
  facts.append(meterRow);

  /* The honest note: what both ends are right now, and - when this webview cannot route audio to a
     named sink - that the output choice is remembered but the machine default is what plays. The
     pane never shows a control that lies about what it does. (`note` is the pane's settings note
     declared above beside the meter; one name, one element, one owner.) */
  note.classList.add('audio-note');
  const sinkCapable = typeof HTMLMediaElement !== 'undefined'
    && typeof HTMLMediaElement.prototype.setSinkId === 'function';
  note.textContent = audioSummary();
  if (sinkCapable === false && audioOutputs().length) {
    note.textContent += ' This webview cannot route audio to a named speaker, so the output choice is remembered but the machine default plays.';
  }
  /* The list is re-read once per pane build so the labels land without a scan; the announcement
     repaints both dropdowns through the listener above. */
  void refreshDeviceList();
  section.append(plate);

  /* UI polish: the answer sound moved here from RUN SETTINGS - the cue profile, its preview, the
     volume, the folder door and the mute switch, one plate under the devices. Every control writes
     through the same host doors the drawer used, so no second owner exists. */
  const soundPlate = settingsPlate('Sound of a finished answer', 'Answer sound');
  const soundFacts = soundPlate.querySelector('.settings-facts');
  const profileRow = el('div', 'audio-row');
  const profileText = el('div', 'perm-row__text');
  profileText.append(
    el('div', 'perm-row__label', { text: 'Cue profile' }),
    el('div', 'perm-row__desc xs muted', { text: 'The sound a finished answer makes, and the doors beside it.' }),
  );
  profileRow.append(profileText);
  const profileSelect = el('select', 'unstrata-run__select', { 'aria-label': 'Sound profile' });
  for (const p of SOUND_PROFILES) {
    const option = el('option', '', { value: p.id, text: p.label });
    if (p.id === soundProfile) option.selected = true;
    profileSelect.append(option);
  }
  profileSelect.addEventListener('change', () => {
    setSoundProfile(SOUND_PROFILES.some((p) => p.id === profileSelect.value) ? profileSelect.value : 'none');
  });
  const previewBtn = el('button', 'audio-scan-btn', { type: 'button', text: 'Preview' });
  previewBtn.addEventListener('click', async () => {
    if (soundProfile === 'none') {
      const n = soundPlate.querySelector('.settings-note');
      if (n) n.textContent = 'No sound profile selected.';
      return;
    }
    const ok = await playCue(soundProfile);
    if (!ok) {
      const n = soundPlate.querySelector('.settings-note');
      if (n) n.textContent = 'This profile could not be decoded from disk.';
    }
  });
  const folderBtn = el('button', 'audio-scan-btn', { type: 'button', text: 'Open sounds folder' });
  folderBtn.addEventListener('click', () => { void openSoundsFolder(); });
  /* HOTFIX: the three doors ride one controls group on the right of the row, so the title and its
     description hold the left column and the select, Preview and Open sounds folder seat together
     on the right - the same two-column grammar as Appearance, Tools and Updates. */
  const profileControls = el('div', 'audio-row__controls');
  profileControls.append(profileSelect, previewBtn, folderBtn);
  profileRow.append(profileControls);
  soundFacts.append(profileRow);

  const volumeRow = el('div', 'audio-row');
  const volumeText = el('div', 'perm-row__text');
  volumeText.append(
    el('div', 'perm-row__label', { text: 'Cue volume' }),
    el('div', 'perm-row__desc xs muted', { text: 'A percentage of the decoded file: 0% is silence, 200% doubles it.' }),
  );
  volumeRow.append(volumeText);
  const volumeInput = el('input', 'audio-volume', {
    type: 'range', min: '0', max: '200', step: '5',
    value: String(clampVolume(soundVolume)), 'aria-label': 'Cue volume',
  });
  const volumeOut = el('span', 'xs muted', { text: `${clampVolume(soundVolume)}%` });
  volumeInput.addEventListener('input', () => {
    const shown = clampVolume(Number(volumeInput.value));
    writeVolume(shown);
    volumeOut.textContent = `${shown}%`;
  });
  const volumeControls = el('div', 'audio-row__controls');
  /* The same one-click way home the Appearance dials carry: the cue volume rides back to the
     release default through the slider's own input event, so the fill, the readout and the host's
     record move in one frame. */
  const volumeReset = el('button', 'glass-field__reset', { type: 'button', text: 'Reset' });
  volumeReset.setAttribute('aria-label', 'Reset cue volume to its default');
  volumeReset.addEventListener('click', () => {
    volumeInput.value = String(SOUND_VOLUME_DEFAULT);
    volumeInput.dispatchEvent(new Event('input', { bubbles: true }));
  });
  volumeControls.append(volumeInput, volumeOut, volumeReset);
  volumeRow.append(volumeControls);
  soundFacts.append(volumeRow);

  const cueRow = el('div', 'audio-row');
  const cueText = el('div', 'perm-row__text');
  cueText.append(
    el('div', 'perm-row__label', { text: 'Completion cue' }),
    el('div', 'perm-row__desc xs muted', { text: 'Play the chosen sound when a turn closes.' }),
  );
  cueRow.append(cueText);
  const cueSwitch = el('button', 'st-switch', {
    type: 'button', 'aria-pressed': soundOn ? 'true' : 'false', 'aria-label': 'Completion cue',
  });
  cueSwitch.dataset.level = soundOn ? 'yes' : 'no';
  cueSwitch.addEventListener('click', () => {
    setSoundOn(!soundOn);
    cueSwitch.setAttribute('aria-pressed', soundOn ? 'true' : 'false');
    cueSwitch.dataset.level = soundOn ? 'yes' : 'no';
  });
  cueRow.append(cueSwitch);
  soundFacts.append(cueRow);
  const soundNoteEl = soundPlate.querySelector('.settings-note');
  if (soundNoteEl) soundNoteEl.textContent = 'Cue volume is a percentage of the decoded file: 0% is silence, 200% doubles it.';
  section.append(soundPlate);
}

/* The picture-reading choice lives on the host's preference file, so the next window starts with the
   same mode. Video frame sampling is deferred until the Stage 4 FFmpeg pack. */
function buildSettingsReaders(section) {
  const card = settingsPlate('Attachment readers', 'Attachment readers');
  const facts = card.querySelector('.settings-facts');

  const modeRow = el('div', 'readers-row');
  const modeText = el('div', 'perm-row__text');
  modeText.append(
    el('div', 'perm-row__label', { text: 'Image understanding' }),
    el('div', 'perm-row__desc xs muted', { text: 'How a dragged picture is read while no vision encoder is loaded.' }),
  );
  modeRow.append(modeText);
  const modeSelect = el('select', 'readers-select', { 'aria-label': 'How a dragged picture is read' });
  /* Stage 4B: the option texts used to carry their whole explanation inside the closed select, which
     the 320px measure truncated mid-sentence. The select now carries the short name; the note under
     the plate spells out what each mode does, in full. */
  for (const mode of [['auto', 'Auto'], ['xray', 'X-Ray only'], ['mmproj', 'Vision encoder']]) {
    const option = el('option', '', { text: mode[1] });
    option.value = mode[0];
    modeSelect.appendChild(option);
  }
  const modeChosen = String(visionFallbackMode || 'auto');
  if (hasOption(modeSelect, modeChosen)) modeSelect.value = modeChosen;
  modeSelect.addEventListener('change', () => {
    setVisionFallbackMode(String(modeSelect.value));
  });
  modeRow.append(modeSelect);
  facts.append(modeRow);

  card.querySelector('.settings-note').textContent =
    `Image understanding: Auto reads a picture here with X-Ray until a vision encoder is loaded; X-Ray only reads here and never by a model; Vision encoder needs mmproj weights loaded. Currently: ${String(visionFallbackMode || 'auto')}.`;
  card.append(el('div', 'readers-ffmpeg-note settings-note xs muted', { role: 'status', 'data-testid': 'ffmpeg-capability-note' }));
  section.append(card);
}

/* Step 5: the "While an answer is being written" choice. It decides what a send does while an answer
   is still streaming - block it, queue it, or interrupt and fire it live. The three options are the
   exact spellings the host's door accepts (compat/prefs.rs) and the ones the runner acts on, so a pick
   that would be refused there never leaves this pane showing it. The plate is frosted glass like its
   siblings and takes no backdrop-filter of its own. */
function buildSettingsWhileWriting(section) {
  const card = settingsPlate('While an answer is being written', 'While an answer is being written');
  const facts = card.querySelector('.settings-facts');
  const row = el('div', 'readers-row');
  const rowText = el('div', 'perm-row__text');
  rowText.append(
    el('div', 'perm-row__label', { text: 'While an answer is being written' }),
    el('div', 'perm-row__desc xs muted', { text: 'What a send does while an answer is still streaming.' }),
  );
  row.append(rowText);
  const select = el('select', 'readers-select', { 'aria-label': 'While an answer is being written' });
  for (const mode of [['wait', 'Wait for the answer'], ['after', 'Send after the answer'], ['live', 'Send a live message']]) {
    const option = el('option', '', { text: mode[1] });
    option.value = mode[0];
    select.appendChild(option);
  }
  const chosen = String(whileWriting || 'after');
  if (hasOption(select, chosen)) select.value = chosen;
  select.addEventListener('change', () => {
    setWhileWriting(String(select.value));
  });
  row.append(select);
  facts.append(row);
  const addTimeoutRow = (label, description, key, fallback) => {
    const row = el('div', 'readers-row');
    const text = el('div', 'perm-row__text');
    text.append(
      el('div', 'perm-row__label', { text: label }),
      el('div', 'perm-row__desc xs muted', { text: description }),
    );
    const input = el('input', 'readers-select', {
      type: 'number', min: '0', max: '3600', step: '5',
      'aria-label': `${label} in seconds`,
    });
    const stored = num(uiPref(key, fallback), fallback);
    const valid = Number.isInteger(stored) && (stored === 0 || (stored >= 5 && stored <= 3600));
    let current = valid ? stored : fallback;
    input.value = String(current);
    input.addEventListener('change', () => {
      const value = Number(input.value);
      if (!Number.isInteger(value) || !(value === 0 || (value >= 5 && value <= 3600))) {
        input.value = String(current);
        return;
      }
      current = value;
      input.value = String(value);
      void writeUiPref(key, value);
    });
    row.append(text);
    row.append(input);
    facts.append(row);
  };
  addTimeoutRow(
    'Agent Response Timeout',
    'Upstream headers and buffered replies in seconds; 0 = off.',
    'responseTimeoutSec',
    300,
  );
  addTimeoutRow(
    'Stream Idle Timeout',
    'Per-chunk silence after streaming starts in seconds; 0 = off.',
    'streamIdleTimeoutSec',
    120,
  );
  card.querySelector('.settings-note').textContent =
    'What a sent message does while an answer is still streaming: wait blocks it until the turn ends, after queues it and sends it when the turn completes, live interrupts the stream and sends immediately. Agent Response Timeout covers upstream headers and buffered replies; Stream Idle Timeout covers silence after streaming starts. 0 turns either wall-clock budget off.';
  section.append(card);
}

/* Stage 3B: the Engine & Updates pane. Two plates, both honest readers of the host's own doors:
   the engine channels read what GitHub serves as their newest release (GET /api/engine/updater/latest),
   and the application reads the hash diff between this disk and the tracked release tree
   (GET /api/updates/check). The sync itself runs detached on the host (POST /api/updates/apply) and
   the pane polls its progress until it settles. Nothing here writes a file: the buttons only read and
   start. */
function buildSettingsUpdates(section) {
  /* The plates own their facts and note containers: the builder reads them back out of the plate
     instead of appending a second copy beside them, so every door paints into the one container the
     plate was built with. */
  const enginePlate = settingsPlate('Engine channels', 'Engine channels');
  const engineFacts = enginePlate.querySelector('.settings-facts');
  engineFacts.setAttribute('data-testid', 'updates-engine-facts');
  const engineNote = enginePlate.querySelector('.settings-note');
  engineNote.textContent = 'The newest release each cloud channel serves on GitHub. Installing stays on the Models screen.';
  const engineBtn = el('button', 'st-btn', { type: 'button', text: 'Check latest releases', 'data-testid': 'updates-engine-check' });
  enginePlate.insertBefore(engineBtn, engineNote);
  engineBtn.addEventListener('click', async () => {
    engineBtn.disabled = true;
    engineNote.textContent = 'Reading the GitHub releases...';
    const answer = obj(await api.get('/api/engine/updater/latest').catch(() => null));
    engineBtn.disabled = false;
    if (answer.ok === false) {
      engineNote.textContent = str(answer.reason) || str(answer.error) || 'The host could not read the releases.';
      return;
    }
    const rows = [];
    for (const row of arr(answer.channels)) {
      const channel = str(obj(row).channel);
      if (!channel) continue;
      const latest = str(obj(row).latest);
      const error = str(obj(row).error);
      /* UI Overhaul 2: a transport failure ("the host answered 502", a timeout, a refusal) is not an
         answer about releases - the clean sentence says what the person needs to know. The PrismML
         channel publishes through a door this release never answers, so its row names that plainly. */
      const transport = error && /the host answered|could not|refused|timed out/i.test(error);
      const value = transport
        ? (channel === 'prism-ml' ? 'No upstream release' : 'No release served')
        : (error || (latest && latest !== 'none' ? `latest ${latest}` : 'no release served'));
      rows.push([channel, value]);
    }
    engineFacts.replaceChildren(...rows.map(([label, value]) => factRow(label, value)));
    engineNote.textContent = rows.length ? 'Read from the GitHub API just now.' : 'The host named no channel.';
  });

  const appPlate = settingsPlate('This application', 'Application updates');
  const appSummary = appPlate.querySelector('.settings-facts');
  appSummary.setAttribute('data-testid', 'updates-app-summary');
  const appNote = appPlate.querySelector('.settings-note');
  appNote.textContent = 'The diff is decided by hash, file by file: only new and changed files are downloaded, and data, models and the engine are never touched.';
  const appFiles = el('div', 'settings-note xs muted', { 'data-testid': 'updates-app-files' });
  appPlate.insertBefore(appFiles, appNote);
  const appBtnRow = el('div', 'settings-actions');
  const checkBtn = el('button', 'st-btn', { type: 'button', text: 'Check for updates', 'data-testid': 'updates-app-check' });
  const applyBtn = el('button', 'st-btn', { type: 'button', text: 'Install updates', 'data-testid': 'updates-app-apply', disabled: 'true' });
  appBtnRow.append(checkBtn, applyBtn);
  appPlate.insertBefore(appBtnRow, appNote);

  let lastPlan = null;
  let polling = 0;
  const stopPolling = () => { if (polling) { clearInterval(polling); polling = 0; } };
  const pollProgress = () => {
    stopPolling();
    polling = setInterval(async () => {
      const answer = obj(await api.get('/api/updates/progress').catch(() => null));
      const progress = obj(answer.progress);
      const phase = str(progress.phase);
      if (phase === 'done') {
        stopPolling();
        applyBtn.disabled = true;
        appNote.textContent = str(progress.error) || 'The sync finished; the list below is re-read now.';
        void runCheck();
        return;
      }
      if (phase === 'failed') {
        stopPolling();
        applyBtn.disabled = false;
        appNote.textContent = str(progress.error) || 'The sync failed.';
        return;
      }
      if (phase === 'handoff') {
        appNote.textContent = 'The new binary is staged; this window restarts into it when it closes.';
        return;
      }
      const where = str(progress.path);
      const percent = progress.percent;
      appNote.textContent = [phase, where, Number.isFinite(Number(percent)) ? `${Number(percent).toFixed(1)}%` : '']
        .filter(Boolean).join(' - ');
    }, 800);
  };
  const runCheck = async () => {
    checkBtn.disabled = true;
    appNote.textContent = 'Reading the manifest and hashing the tracked files...';
    const answer = obj(await api.get('/api/updates/check').catch(() => null));
    checkBtn.disabled = false;
    if (answer.ok === false || answer.ok === undefined) {
      lastPlan = null;
      applyBtn.disabled = true;
      appSummary.replaceChildren();
      /* UI Overhaul 2: a 502 from a manifest door that has never been published is not a mystery to
         hand the person - the clean sentence says what it is, and a real refusal still prints as it
         arrived. */
      const raw = str(answer.reason) || str(answer.error) || '';
      appNote.textContent = /the host answered|could not|refused|timed out/i.test(raw)
        ? 'No published app releases yet.'
        : (raw || 'The manifest could not be read.');
      return;
    }
    lastPlan = answer;
    const added = Number(answer.added) || 0;
    const updated = Number(answer.updated) || 0;
    const removed = Number(answer.removed) || 0;
    appSummary.replaceChildren(
      factRow('Manifest version', str(answer.version) || 'unknown'),
      factRow('To add', String(added)),
      factRow('To update', String(updated)),
      factRow('To remove', String(removed)),
    );
    const files = arr(answer.files);
    const shown = files.slice(0, 20).map((row) => {
      const item = obj(row);
      return `${str(item.action)} ${str(item.path)}`;
    });
    if (files.length > shown.length) shown.push(`... and ${files.length - shown.length} more`);
    appFiles.textContent = shown.join('\n');
    if (answer.exeNeedsPublishedAsset === true) {
      appNote.textContent = 'The release binary differs, but no published asset carries it: the UI sync can run, the binary swap needs a release build.';
    } else if (added + updated + removed === 0) {
      appNote.textContent = 'Every tracked file already matches the manifest.';
      applyBtn.disabled = true;
    } else {
      appNote.textContent = `${added + updated + removed} file(s) differ. Installing downloads only those.`;
      applyBtn.disabled = false;
    }
  };
  checkBtn.addEventListener('click', () => { void runCheck(); });
  applyBtn.addEventListener('click', async () => {
    if (!lastPlan) return;
    applyBtn.disabled = true;
    const answer = obj(await api.post('/api/updates/apply', {}).catch(() => null));
    if (answer.started === true) pollProgress();
    else {
      applyBtn.disabled = false;
      appNote.textContent = str(answer.note) || str(answer.reason) || 'The sync could not start.';
    }
  });
  section.append(enginePlate, appPlate);
}

/* Every plate and card in a pane becomes one fold (Unsloth's collapsible settings, this release's
   own widget): the plate's title is the fold head, and everything under it rides the collapse
   ladder. The post-pass runs once per pane build, so a plate the painters refill keeps its
   children - only their wrapper moves. The fold state lives on the host (foldedSections), and
   the head is a real button with a direct listener, so the button census attributes it. */
/* UI Overhaul 2: `closedByDefault` names the plates a pane should arrive shut - the tools plate
   carries twenty-eight rows nobody asked for on a first look, so it opens on the count, not the wall.
   A person who opens one keeps it open: the host's fold state outranks the default either way. */
function installPlateFolds(pane, closedByDefault = []) {
  for (const plate of [...pane.querySelectorAll('.settings-plate, .glass-card')]) {
    if (plate.dataset.foldReady === '1') continue;
    const title = plate.querySelector(':scope > .settings-plate__title, :scope > .glass-card__title');
    if (!title) continue;
    const rest = [...plate.children].filter((child) => child !== title);
    if (!rest.length) continue;
    plate.dataset.foldReady = '1';
    const fold = makeFold(foldId(title.textContent), title.textContent, {
      defaultOpen: !closedByDefault.includes(String(title.textContent)),
    });
    for (const child of rest) fold.body.append(child);
    plate.textContent = '';
    plate.append(fold.root);
  }
}

function settingsMarkup() {
  const body = el('div', 'main__body', { 'data-screen': 'settings', hidden: 'true', 'data-testid': 'settings-screen' });
  /* Deep-hardening Stage 7: the settings container is a named region to the reader - the tablist and
     the panes inside it carry their own roles, and this is the one label that ties them together. */
  const dialog = el('div', 'settings-dialog', { role: 'region', 'aria-label': 'App settings' });
  const nav = el('div', 'settings-nav', { role: 'tablist' });
  const panes = el('div', 'settings-panes');
  for (const name of SETTINGS_TABS) {
    const tab = el('button', 'settings-tab', {
      role: 'tab',
      id: `settings-tab-${name}`,
      'aria-controls': `settings-panel-${name}`,
      'aria-selected': name === 'appearance' ? 'true' : 'false',
      text: name[0].toUpperCase() + name.slice(1),
    });
    tab.addEventListener('click', () => {
      selectTab(name);
      void paintSettings();
    });
    nav.append(tab);
    const pane = el('div', 'settings-pane', { role: 'tabpanel', id: `settings-panel-${name}`, 'aria-labelledby': `settings-tab-${name}` });
    if (name !== 'appearance') pane.hidden = true;
    const section = el('div', 'settings-section');
    section.append(el('h2', 'settings-section__title', { text: tab.textContent }));
    section.append(el('p', 'settings-section__about xs muted', { text: SETTINGS_COPY[name] }));
    if (name === 'appearance') {
      /* The appearance pane is the Liquid Glass constructor: four compact cards over the one reference
         theme, each holding its own controls. Every control writes through the theme engine's doors, so
         the rail sheet and these cards are one decision - there is no theme list here and no second copy
         of the glass. */
      buildAppearanceCards(section);
      /* Block 3: the "Composer telemetry" toggle shelf is gone. The twelve per-reading switches it
         carried were view clutter over a strip the rest of the overhaul also simplifies - the hardware
         percentages live on the sidebar plate, the speed telemetry rides the top bar, and a reading
         nobody configured is noise. The Reply Language switch that used to sit on this shelf moved to
         the run column as the three-word control the host's mask actually parses. */
    }
    if (name === 'tools') {
      buildSettingsTools(section);
      buildSettingsWhileWriting(section);
      /* The modular plate goes last: the built-in list above it reads its note line by position, and a
         folder-installed tool is a different thing from a permission switch, so it gets its own plate. */
      buildModularTools(section);
      mountModuleRegistry(section, {
        onChanged: () => {
          forgetModularTools();
          if (activeSettingsTab() === 'tools') void paintModularTools(false);
        },
      });
      /* Stage 2: the web search and reader plate sits beside the modular tools: same pane, same
         habit of reading the host's own file rather than a guess painted here. */
      buildWebToolsPlate(section);
      /* Stage 3B: the Attachment readers plate lives here now - the Models tab that used to hold it
         is gone, and readers are about what the assistant ingests, which is the Tools pane's subject. */
      buildSettingsReaders(section);
    }
    if (name === 'audio') buildSettingsAudio(section);
    if (name === 'updates') buildSettingsUpdates(section);
    if (name === 'about') buildSettingsAbout(section);
    installPlateFolds(section, name === 'tools' ? ['Tools this host answers'] : []);
    pane.append(section);
    panes.append(pane);
  }
  dialog.append(nav, panes);
  body.append(dialog);
  return body;
}

function activeSettingsTab() {
  const pane = SETTINGS_TABS.find((name) => {
    const node = document.querySelector(`#settings-panel-${name}`);
    return node && !node.hidden;
  });
  return pane || 'appearance';
}

/* A pane paints only while it is the one on screen, so a tick never reads routes nobody is looking at.
   The facts a host did not answer are absent; the sentence it did answer is printed. */
function fillFacts(pane, rows, note) {
  const facts = pane.querySelector('.settings-facts');
  facts.textContent = '';
  for (const row of rows) facts.append(factRow(row[0], row[1]));
  const line = pane.querySelector('.settings-note');
  liveLine(line, note);
}

function renderSettingsTools(pane, answer) {
  paintPermissions();
  /* The permissions plate holds no facts, so the tools plate is the first `.settings-facts` in this
     pane and its note is the second note line in the pane. */
  const facts = pane.querySelectorAll('.settings-facts')[0];
  const note = pane.querySelectorAll('.settings-note')[1];
  facts.textContent = '';
  if (!answer) { offlineLine(note, 'The host is not answering; the tool list is not readable.'); return; }
  if (answer.ok === false) {
    liveLine(note, answer.error || 'The host refused this request.');
    return;
  }
  const tools = arr(obj(answer).tools);
  if (!tools.length) {
    liveLine(note, str(obj(answer).note) || 'This host answers no tools right now.');
    return;
  }
  for (const t of tools) {
    const record = obj(t);
    facts.append(factRow(str(record.name) || str(record.id) || 'tool', record.enabled === false ? 'off' : 'ready'));
  }
  liveLine(note, `${tools.length} tools, each served by this host.`);
}

async function paintSettingsTools() {
  const pane = document.querySelector('#settings-panel-tools');
  if (!pane || pane.hidden) return null;
  void refreshModuleRegistry();
  void paintModularTools(false);
  paintWebToolsPlate();
  return plate('settings-tools', (answer) => renderSettingsTools(pane, answer), () => api.get('/api/agent/tools'), () => pane);
}

/* ---------- the modular tools plate (Stage 3) ----------
   One row per folder in `Release\tools`. The host answers this list by reading the folder, so a tool the
   person dropped in after boot appears here without a restart, and a folder whose manifest cannot be read
   appears in the refused list with the parser's own sentence rather than vanishing.

   The row is built once per tool and then only re-stated: the arguments field and the last run's answer
   belong to the person who is reading them, and rebuilding the row on every tick would throw both away
   while someone was halfway through a call. Test Run is the real door - the host starts the tool, writes
   the arguments on its stdin and answers with the bytes it really wrote back - and the plate prints those
   bytes, not a summary of them. */
const MODULAR_ROUTES = {
  list: '/api/tools/modular',
  reload: '/api/tools/modular/reload',
  run: '/api/tools/modular/run',
  toggle: '/api/tools/modular/toggle',
  grant: '/api/tools/modular/grant',
};
const modularRows = new Map();
let modularityPainted = '';

/* The smallest arguments object the manifest's schema implies. A tool is tested by a person typing into
   a real field, so the field starts as the shape the schema asks for instead of `{}` they have to
   reconstruct from the description. */
function seedArgs(schema) {
  const props = obj(obj(schema).properties);
  const names = Object.keys(props);
  if (!names.length) return '{}';
  const seed = {};
  for (const name of names) {
    const field = obj(props[name]);
    const choices = arr(field.enum);
    if (choices.length) { seed[name] = choices[0]; continue; }
    if (field.type === 'integer' || field.type === 'number') seed[name] = 1;
    else if (field.type === 'boolean') seed[name] = false;
    else if (field.type === 'array') seed[name] = [];
    else if (field.type === 'object') seed[name] = {};
    else seed[name] = '';
  }
  return JSON.stringify(seed, null, 2);
}

function modularBadge(text, tone) {
  return el('span', `modular-tool__badge${tone ? ` is-${tone}` : ''}`, { text });
}

function modularRow(tool) {
  const id = str(tool.id);
  const row = el('div', 'modular-tool', { 'data-id': id });
  const head = el('div', 'modular-tool__head');
  head.append(el('div', 'modular-tool__name', { text: str(tool.name) || id }));
  head.append(modularBadge(str(tool.runtime_badge) || str(tool.runtime)));
  const flags = el('div', 'modular-tool__flags');
  head.append(flags);
  const sw = el('button', 'perm-row__switch st-switch', { type: 'button', 'aria-label': `Enable ${str(tool.name) || id}` });
  sw.addEventListener('click', async () => {
    const next = !row.classList.contains('is-on');
    sw.disabled = true;
    const answer = await withModuleRegistryBusy(() => api.post(MODULAR_ROUTES.toggle, { id, enabled: next }));
    if (!answer || answer.ok !== true) {
      showRunResult(row, { ok: false, error: answer?.error || 'the host refused this change.' });
      sw.disabled = false;
      return;
    }
    forgetModularTools();
    void refreshModuleRegistry();
    void paintModularTools(true);
    void paintSettings();
  });
  head.append(sw);
  row.append(head);
  row.append(el('div', 'modular-tool__desc xs muted', { text: str(tool.description) || 'The manifest named no description.' }));
  row.append(el('div', 'modular-tool__cmd mono xs', { text: str(tool.command) || id, title: str(tool.dir) }));
  const how = el('div', 'modular-tool__how xs muted');
  row.append(how);
  if (tool.approval_required === true) {
    const door = el('div', 'perm-row modular-tool__grant', { 'data-policy': `grant-${id}` });
    door.append(el('div', 'perm-row__label', { text: 'Allow in chat' }));
    const grant = el('button', 'perm-row__switch st-switch', { type: 'button', 'aria-label': `Allow ${str(tool.name) || id} in chat` });
    grant.addEventListener('click', async () => {
      const next = !door.classList.contains('is-on');
      grant.disabled = true;
      const answer = await withModuleRegistryBusy(() => api.post(MODULAR_ROUTES.grant, { id, allowed: next }));
      if (!answer || answer.ok !== true) {
        showRunResult(row, { ok: false, error: answer?.error || 'the host refused this grant.' });
        grant.disabled = false;
        return;
      }
      forgetModularTools();
      void refreshModuleRegistry();
      void paintModularTools(true);
    });
    door.append(grant);
    row.append(door);
  }
  const schema = el('details', 'modular-tool__schema');
  schema.append(el('summary', 'xs', { text: 'Parameter schema' }));
  schema.append(el('pre', 'mono xs modular-tool__pre', { text: JSON.stringify(obj(tool.parameters), null, 2) }));
  row.append(schema);

  const run = el('div', 'modular-tool__run');
  /* A textarea takes its starting text from its own content, not from a `value` attribute - setting the
     attribute left the box empty on screen while the DOM "had" a value. The seed therefore goes in as the
     node's text, so the first thing a person sees in the box is the shape the manifest asked for. */
  const field = el('textarea', 'mono xs modular-tool__args', {
    rows: '3',
    spellcheck: 'false',
    'aria-label': `Arguments for ${str(tool.name) || id}`,
    text: seedArgs(tool.parameters),
  });
  run.append(field);
  const go = el('button', 'st-btn modular-tool__go', { type: 'button', text: 'Test Run' });
  run.append(go);
  row.append(run);
  row.append(el('pre', 'mono xs modular-tool__out', { text: '', hidden: 'true' }));
  go.addEventListener('click', async () => {
    let args = null;
    try {
      args = JSON.parse(field.value || '{}');
    } catch (err) {
      showRunResult(row, { ok: false, error: `the arguments in the box are not JSON: ${err.message}` });
      return;
    }
    if (!args || typeof args !== 'object' || Array.isArray(args)) {
      showRunResult(row, { ok: false, error: 'the arguments must be one JSON object' });
      return;
    }
    const wasGranted = tool.chat_granted === true;
    go.disabled = true;
    go.textContent = 'Running...';
    try {
      if (tool.approval_required === true && !wasGranted) {
        const granted = obj(await api.post(MODULAR_ROUTES.grant, { id, allowed: true }));
        if (!granted || granted.ok !== true) {
          showRunResult(row, { ok: false, error: granted?.error || 'the host refused this grant.' });
          return;
        }
      }
      const answer = obj(await api.post(MODULAR_ROUTES.run, { id, args }));
      showRunResult(row, answer);
    } catch (err) {
      showRunResult(row, { ok: false, error: `the host did not answer: ${err && err.message ? err.message : err}` });
    } finally {
      if (tool.approval_required === true && !wasGranted) {
        try {
          await api.post(MODULAR_ROUTES.grant, { id, allowed: false });
        } catch (_) {
          // The run result is more useful than a cleanup failure.
        }
      }
      go.disabled = false;
      go.textContent = 'Test Run';
    }
  });
  modularRows.set(id, row);
  stateModularRow(row, tool);
  return row;
}

/* The last run's answer, as the host produced it: the bytes written on stdin, the bytes that came back,
   the exit code and how long the child ran. A plate that summarised this would be telling the person what
   the tool was supposed to do rather than what it did. */
function showRunResult(row, answer) {
  const out = row.querySelector('.modular-tool__out');
  if (!out) return;
  const a = obj(answer);
  const lines = [];
  lines.push(`-> stdin\n${str(a.stdin)}`);
  if (a.stdout !== undefined || a.result !== undefined) lines.push(`<- stdout\n${str(a.stdout)}`);
  if (str(a.stderr)) lines.push(`<- stderr\n${str(a.stderr)}`);
  const facts = [];
  if (a.exit_code !== undefined) facts.push(`exit ${num(a.exit_code, -1)}`);
  if (a.duration_ms !== undefined) facts.push(`${num(a.duration_ms, 0)} ms`);
  if (a.http_status !== undefined) facts.push(`HTTP ${num(a.http_status, 0)}`);
  if (str(a.program)) facts.push(str(a.program));
  if (facts.length) lines.push(facts.join(' | '));
  if (a.ok === false) lines.push(str(a.error) || 'the host refused this call.');
  out.textContent = lines.join('\n\n') || 'The host answered without a body.';
  out.hidden = false;
  out.classList.toggle('is-bad', a.ok !== true);
}

function stateModularRow(row, tool) {
  const on = tool.enabled === true;
  row.classList.toggle('is-on', on);
  row.classList.toggle('is-off', !on);
  const sw = row.querySelector('.modular-tool__head .st-switch');
  if (sw) {
    sw.setAttribute('aria-pressed', on ? 'true' : 'false');
    sw.classList.toggle('is-on', on);
    sw.disabled = isModuleRegistryBusy();
  }
  const flags = row.querySelector('.modular-tool__flags');
  if (flags) {
    flags.textContent = '';
    if (tool.approval_required === true) flags.append(modularBadge('asks approval', tool.chat_granted === true ? 'ok' : 'warn'));
    if (!on) flags.append(modularBadge(str(tool.note) || 'off', 'muted'));
  }
  const how = row.querySelector('.modular-tool__how');
  if (how) {
    const parts = [];
    if (str(tool.runtime_how)) parts.push(str(tool.runtime_how));
    parts.push(`timeout ${num(tool.timeout_ms, 0)} ms`);
    parts.push(`folder ${str(tool.dir) || '.'}`);
    how.textContent = parts.join(' | ');
  }
  const grant = row.querySelector('.modular-tool__grant');
  if (grant) {
    const granted = tool.chat_granted === true;
    grant.classList.toggle('is-on', granted);
    const button = grant.querySelector('.st-switch');
    if (button) {
      button.setAttribute('aria-pressed', granted ? 'true' : 'false');
      button.classList.toggle('is-on', granted);
      button.disabled = isModuleRegistryBusy();
    }
  }
}

async function paintModularTools(force) {
  const plate = document.querySelector('.modular-plate');
  if (!plate || plate.hidden) return null;
  const list = plate.querySelector('.modular-list');
  const note = plate.querySelector('.modular-note');
  let answer = null;
  try {
    answer = obj(force ? await api.post(MODULAR_ROUTES.reload, {}) : await api.get(MODULAR_ROUTES.list));
  } catch {
    if (note) offlineLine(note, 'The host is not answering; the tool folder was not read.');
    return null;
  }
  if (answer.ok === false) {
    if (note) liveLine(note, str(answer.error) || 'The host refused this request.');
    return answer;
  }
  const tools = arr(answer.tools);
  const rejected = arr(answer.rejected);
  const stamp = JSON.stringify([tools, rejected]);
  if (!force && stamp === modularityPainted) return answer;
  modularityPainted = stamp;
  const seen = new Set();
  for (const tool of tools) {
    const id = str(obj(tool).id);
    if (!id) continue;
    seen.add(id);
    const row = modularRows.get(id);
    if (row && row.parentNode === list) stateModularRow(row, tool);
    else list.append(modularRow(tool));
  }
  for (const [id, row] of modularRows) {
    if (!seen.has(id)) {
      row.remove();
      modularRows.delete(id);
    }
  }
  if (!tools.length && !rejected.length) {
    note.textContent = `No tool folder beside this release. Drop a folder with a tool.json into ${str(answer.root) || 'Release\\tools'} and press Reload tools.`;
    return answer;
  }
  const refused = rejected.length
    ? ` Refused: ${rejected.map((item) => `${str(obj(item).folder)} - ${str(obj(item).reason)}`).join(' | ')}`
    : '';
  if (note) liveLine(note, `${str(answer.note) || ''}${refused}`);
  return answer;
}

function buildModularTools(section) {
  const plate = el('div', 'settings-plate modular-plate');
  plate.append(el('h3', 'settings-plate__title', { text: 'Modular tools' }));
  const actions = el('div', 'settings-actions', { role: 'group', 'aria-label': 'Modular tool doors' });
  const reload = el('button', 'st-btn settings-door modular-reload', { type: 'button', text: 'Reload tools' });
  reload.addEventListener('click', () => {
    forgetModularTools();
    void paintModularTools(true);
    void paintSettings();
  });
  actions.append(reload);
  plate.append(actions);
  /* Stage 4B: the two folders that ship with this release (Host clock, Word counter) are developer
     demos, and their rows used to wall the Tools pane with raw CLI paths, timeouts and JSON schema
     text. The whole list now lives inside one collapsed "Developer / Legacy Modular Tools"
     disclosure: the rows keep every door they had (switch, schema preview, test-run, output), and
     the raw paths and schemas sit tucked inside the disclosure until a developer opens it. A folder
     installed later lands in the same list and the same disclosure. */
  const disclosure = el('div', 'modular-disclosure');
  disclosure.dataset.open = 'false';
  const toggle = el('button', 'modular-disclosure__toggle', { type: 'button', 'aria-expanded': 'false' });
  toggle.append(el('span', 'modular-disclosure__name', { text: 'Developer / Legacy Modular Tools' }), sprite('i-chevron', 14));
  toggle.addEventListener('click', () => {
    const open = disclosure.dataset.open !== 'true';
    disclosure.dataset.open = open ? 'true' : 'false';
    toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
  });
  const body = el('div', 'modular-disclosure__body');
  body.append(el('div', 'modular-list', { role: 'group', 'aria-label': 'Installed modular tools' }));
  body.append(el('div', 'settings-note xs muted modular-note'));
  disclosure.append(toggle, body);
  plate.append(disclosure);
  section.append(plate);
}

/* Stage 2 + the dynamic form: the web settings plate. One "Search engine" dropdown and one field
   area: only the selected provider's inputs ever render, so the screen never dumps every key box at
   once. Saved keys stay stored when the selection changes - the save patch carries the selection and
   only the fields that are on screen and actually typed, and the host keeps every key it was never
   told to change. The keys themselves stay masked by law: the host answers booleans only, and the
   placeholder is the whole truth the screen may show about a stored key. */
const WEB_PROVIDER_CHOICES = [
  ['auto', 'Auto Cascade'],
  ['ddg', 'DuckDuckGo Keyless'],
  ['exa', 'Exa'],
  ['brave', 'Brave Search'],
  ['searxng', 'Local SearXNG'],
  ['tavily', 'Tavily'],
];

/* The live references of the plate that exists right now, so the paint pass reads the same nodes the
   build pass created instead of walking the DOM by selector. Null between pane builds. */
let webPlateState = null;

/* A comma-separated field as the list the host stores: trimmed words, empties dropped. The host
   normalizes each entry again on write, so a stray space here is never a problem. */
function splitDomainList(text) {
  return String(text || '').split(',').map((word) => word.trim()).filter((word) => word.length > 0);
}

function buildWebToolsPlate(section) {
  const plate = el('div', 'settings-plate web-plate');
  plate.append(el('h3', 'settings-plate__title', { text: 'Web search and reader' }));
  const note = el('div', 'settings-note xs muted', { role: 'status', text: 'reading the host' });

  const providerRow = el('div', 'web-row');
  providerRow.append(el('span', 'web-row__label', { text: 'Search engine' }));
  const providerSel = el('select', 'unstrata-run__select web-provider', { 'aria-label': 'Search engine' });
  for (const [value, label] of WEB_PROVIDER_CHOICES) {
    providerSel.append(el('option', '', { value, text: label }));
  }
  providerRow.append(providerSel);

  /* One field area, one block per provider, only the selected block visible. */
  const fields = el('div', 'web-fields');
  const blocks = {};

  /* DuckDuckGo: one honest line and no controls at all. */
  blocks.ddg = el('div', 'web-provider-block', {}, [
    el('span', 'web-row__desc xs muted', { text: 'No API key required; works out of the box.' }),
  ]);

  /* The three keyed engines: one masked input each. The input never holds a stored key: an empty
     field means keep what is stored, a typed key rides the one Save patch. */
  const keyBlock = (cls, aria) => {
    const input = el('input', `unstrata-run__input ${cls}`, {
      type: 'password', placeholder: 'paste your key', autocomplete: 'off', 'aria-label': aria,
    });
    return { input };
  };
  const exa = keyBlock('web-exa-key', 'Exa API key');
  const brave = keyBlock('web-brave-key', 'Brave Search API key');
  const tavily = keyBlock('web-tavily-key', 'Tavily API key');
  blocks.exa = el('div', 'web-provider-block', {}, [
    el('span', 'web-row__desc xs muted', { text: 'Neural search through api.exa.ai. Stored on the host beside the chats; never echoed back. An empty field keeps the stored key.' }),
    exa.input,
  ]);
  blocks.brave = el('div', 'web-provider-block', {}, [
    el('span', 'web-row__desc xs muted', { text: 'Brave Search API. A stored key joins the walk; keyless installs never reach it. An empty field keeps the stored key.' }),
    brave.input,
  ]);
  blocks.tavily = el('div', 'web-provider-block', {}, [
    el('span', 'web-row__desc xs muted', { text: 'Tavily API, bearer key at basic depth on the bundled client. An empty field keeps the stored key.' }),
    tavily.input,
  ]);

  /* Local SearXNG: the base URL and the switch that lets it join the automatic walk. */
  const searxngOn = el('button', 'st-switch web-searxng-on', { type: 'button', 'aria-pressed': 'false', 'aria-label': 'Allow the local SearXNG for search' });
  searxngOn.addEventListener('click', () => {
    searxngOn.setAttribute('aria-pressed', searxngOn.getAttribute('aria-pressed') === 'true' ? 'false' : 'true');
  });
  const searxngUrl = el('input', 'unstrata-run__input web-searxng-url', { type: 'text', placeholder: 'SearXNG base URL, e.g. http://127.0.0.1:8089', 'aria-label': 'SearXNG base URL' });
  blocks.searxng = el('div', 'web-provider-block', {}, [
    el('span', 'web-row__desc xs muted', { text: 'Self-hosted meta search. The instance must serve format=json.' }),
    searxngUrl,
    el('div', 'web-row', [searxngOn, el('span', 'web-row__label', { text: 'Let it join the automatic walk' })]),
  ]);

  /* Auto Cascade: the order the host really walks, plus one status pill per keyed provider. A pill
     jumps to that provider so its key can be edited; the pill text is the only state it shows. */
  const autoOrder = el('div', 'xs muted web-protocol', { role: 'status' });
  const pillLabels = { exa: 'Exa', brave: 'Brave', tavily: 'Tavily', searxng: 'SearXNG' };
  const pills = el('div', 'web-pills');
  const pillBtns = {};
  const showProviderBlock = (name) => {
    for (const [key, block] of Object.entries(blocks)) {
      block.style.display = key === name ? '' : 'none';
    }
  };
  for (const [name, label] of Object.entries(pillLabels)) {
    const btn = el('button', 'web-pill', { type: 'button', text: `${label}: not set` });
    btn.addEventListener('click', () => {
      providerSel.value = name;
      showProviderBlock(name);
    });
    pillBtns[name] = btn;
    pills.append(btn);
  }
  blocks.auto = el('div', 'web-provider-block', {}, [
    autoOrder,
    el('span', 'web-row__desc xs muted', { text: 'The configured providers walk first, keyless DuckDuckGo last. A pill jumps to that provider.' }),
    pills,
  ]);
  for (const block of Object.values(blocks)) fields.append(block);
  providerSel.addEventListener('change', () => showProviderBlock(providerSel.value));

  /* The shared controls: page reader, result count, domain rules. */
  const readerRow = el('div', 'web-row');
  readerRow.append(el('span', 'web-row__label', { text: 'Page reader' }));
  const readerSel = el('select', 'unstrata-run__select web-reader', { 'aria-label': 'Page reader' });
  readerSel.append(el('option', '', { value: 'direct', text: 'Direct HTTP' }));
  readerSel.append(el('option', '', { value: 'jina', text: 'Jina Reader' }));
  readerRow.append(readerSel);

  const countRow = el('div', 'web-row');
  countRow.append(el('span', 'web-row__label', { text: 'Results' }));
  const countInput = el('input', 'unstrata-run__input web-count', { type: 'number', min: '1', max: '10', step: '1', value: '5', 'aria-label': 'Results per search' });
  countRow.append(countInput);

  const allowRow = el('div', 'web-row');
  allowRow.append(el('span', 'web-row__label', { text: 'Allowed domains' }));
  const allowInput = el('input', 'unstrata-run__input web-domain-allow', { type: 'text', placeholder: 'comma separated, e.g. example.com, wikipedia.org', 'aria-label': 'Allowed domains' });
  allowRow.append(allowInput);

  const denyRow = el('div', 'web-row');
  denyRow.append(el('span', 'web-row__label', { text: 'Excluded domains' }));
  const denyInput = el('input', 'unstrata-run__input web-domain-deny', { type: 'text', placeholder: 'comma separated, e.g. pinterest.com', 'aria-label': 'Excluded domains' });
  denyRow.append(denyInput);

  /* Network / Proxy: one collapsed disclosure, so the default pane stays about search. */
  const proxy = el('input', 'unstrata-run__input web-proxy', { type: 'text', placeholder: 'HTTP or SOCKS5H proxy for the host, optional', 'aria-label': 'Proxy for host fetches' });
  const network = el('details', 'web-network');
  network.append(el('summary', 'web-network__summary', { text: 'Network / Proxy' }), proxy);

  const save = el('button', 'st-btn web-save', { type: 'button', text: 'Save' });
  save.addEventListener('click', () => {
    const patch = {
      provider: providerSel.value,
      readerMode: readerSel.value,
      resultCount: Math.min(10, Math.max(1, Math.round(Number(countInput.value) || 5))),
      domainAllow: splitDomainList(allowInput.value),
      domainDeny: splitDomainList(denyInput.value),
    };
    /* Only a typed key rides the patch, and only the keys on screen: switching providers never wipes
       keys stored for another provider, because the host keeps every key it was never told to
       change. The SearXNG fields ride only while that provider is on screen. */
    const visible = { exa: [exa.input, 'apiKey'], brave: [brave.input, 'braveApiKey'], tavily: [tavily.input, 'tavilyApiKey'] };
    for (const [name, [input, patchKey]] of Object.entries(visible)) {
      if (blocks[name].style.display === 'none') continue;
      if (input.value.trim()) patch[patchKey] = input.value.trim();
    }
    if (blocks.searxng.style.display !== 'none') {
      patch.searxngUrl = searxngUrl.value.trim();
      patch.searxngEnabled = searxngOn.getAttribute('aria-pressed') === 'true';
    }
    if (proxy.value.trim()) patch.proxy = proxy.value.trim();
    save.disabled = true;
    void api.post('/api/web/settings', patch)
      .then(() => paintWebToolsPlate())
      .finally(() => { save.disabled = false; });
  });

  plate.append(note, providerRow, fields, readerRow, countRow, allowRow, denyRow, network, save);
  section.append(plate);
  webPlateState = {
    note, providerSel, readerSel, countInput, allowInput, denyInput, proxy,
    searxngOn, searxngUrl, exa, brave, tavily, blocks, pills: pillBtns, pillLabels, autoOrder,
    showProviderBlock,
  };
  showProviderBlock('auto');
}

function paintWebToolsPlate() {
  const plate = document.querySelector('.web-plate');
  const state = webPlateState;
  if (!plate || !state) return;
  void api.get('/api/web/settings').then((answer) => {
    if (!answer || answer.ok === false) return;
    state.providerSel.value = str(answer.provider) || 'auto';
    state.showProviderBlock(state.providerSel.value);
    state.searxngOn.setAttribute('aria-pressed', answer.searxngEnabled === true ? 'true' : 'false');
    state.searxngUrl.value = str(answer.searxngUrl);
    state.readerSel.value = str(answer.readerMode) === 'jina' ? 'jina' : 'direct';
    const count = Math.round(Number(answer.resultCount) || 5);
    state.countInput.value = String(Math.min(10, Math.max(1, count)));
    state.allowInput.value = Array.isArray(answer.domainAllow) ? answer.domainAllow.join(', ') : '';
    state.denyInput.value = Array.isArray(answer.domainDeny) ? answer.domainDeny.join(', ') : '';
    state.proxy.value = str(answer.proxy);
    /* The masked fields stay empty by law: the placeholder is the whole truth the screen may show
       about a stored key, and a repaint never seeds one back into an input. */
    const keyState = [
      [state.brave.input, answer.hasBraveKey === true, 'Brave key stored - type to replace'],
      [state.exa.input, answer.hasExaKey === true, 'Exa key stored - type to replace'],
      [state.tavily.input, answer.hasTavilyKey === true, 'Tavily key stored - type to replace'],
    ];
    for (const [input, stored, hint] of keyState) {
      input.value = '';
      input.placeholder = stored ? hint : 'paste your key';
    }
    /* The auto view's pills: one per keyed provider, saved or not set. SearXNG counts as saved only
       when it is both allowed and named, which is exactly what the automatic walk reads. */
    const pillState = {
      exa: answer.hasExaKey === true,
      brave: answer.hasBraveKey === true,
      tavily: answer.hasTavilyKey === true,
      searxng: answer.searxngEnabled === true && str(answer.searxngUrl).length > 0,
    };
    for (const [name, btn] of Object.entries(state.pills)) {
      btn.textContent = `${state.pillLabels[name]}: ${pillState[name] ? 'saved' : 'not set'}`;
    }
    const order = Array.isArray(answer.searchProtocols) ? answer.searchProtocols.join(' -> ') : '';
    state.autoOrder.textContent = `Search order: ${order}`;
    state.note.textContent = str(answer.readerMode) === 'jina'
      ? 'The Markdown Reader is ON: an empty or script-only page is handed to the external reader after the SSRF guard has refused every private hop.'
      : 'The Markdown Reader is OFF: empty pages stay empty rather than leaving this process.';
  });
}

/* About reads five routes once, when the pane opens. Nothing about a build or a machine changes while
   the pane is open, so the scheduler does not re-read them; a tab click does. */
function renderSettingsAbout(pane, answers) {
  const [version, titlebar, mode, serving, hardware] = answers;
  const build = pane.querySelectorAll('.settings-facts')[0];
  const machine = pane.querySelectorAll('.settings-facts')[1];
  const buildNote = pane.querySelectorAll('.settings-note')[0];
  const machineNote = pane.querySelectorAll('.settings-note')[1];
  build.textContent = '';
  machine.textContent = '';
  const rows = [];
  const v = obj(version);
  if (str(v.current)) rows.push(['Release', str(v.current)]);
  if (str(obj(titlebar).app)) rows.push(['Application', str(obj(titlebar).app)]);
  const m = obj(mode);
  if (str(m.mode)) {
    const external = str(m.backend) === 'external' || m.remote === true;
    const label = external ? 'External backend' : 'Local backend';
    rows.push(['Mode', `${label}${external ? ', remote' : ', nothing leaves this machine'}`]);
  }
  const s = obj(serving);
  if (Number.isFinite(Number(s.port)) && Number(s.port) > 0) rows.push(['Engine port', String(Number(s.port))]);
  if (str(s.baseUrl)) rows.push(['Local endpoint', str(s.baseUrl)]);
  if (str(s.access)) rows.push(['Access', str(s.access)]);
  build.replaceChildren(...rows.map(([label, value]) => factRow(label, value)));
  if (version && version.ok === false) buildNote.textContent = version.error;

  const hw = obj(hardware);
  const cpu = obj(hw.cpu);
  const gpu = obj(hw.gpus && hw.gpus[0]);
  const memory = obj(hw.memory);
  const machineRows = [];
  if (str(cpu.model)) machineRows.push(['Processor', `${str(cpu.model)} - ${cpu.cores || '?'} cores / ${cpu.threads || '?'} threads`]);
  if (str(gpu.name)) machineRows.push(['Graphics', `${str(gpu.name)} - ${ONE(Number(gpu.vramGb))} GiB - ${str(gpu.backend) || str(gpu.source) || 'unknown'}`]);
  const ramTotal = Number(memory.totalGb);
  if (Number.isFinite(ramTotal) && ramTotal > 0) machineRows.push(['Memory', `${ONE(ramTotal)} GiB`]);
  machine.replaceChildren(...machineRows.map(([label, value]) => factRow(label, value)));
  if (hardware && hardware.ok === false) machineNote.textContent = hardware.error;
  else if (str(obj(hw.telemetry).collector)) machineNote.textContent = `Measured by ${str(obj(hw.telemetry).collector)}.`;
}

/* The update check is the one read here that leaves the machine: a host that cannot reach the update
   feed answers 502, and the pane must say so once, quietly, instead of retrying into a loop. One
   attempt only - the transport fold carries the status, the pane paints its own sentence - and the
   plate's sixty-second window keeps a fast tab switch from turning one 502 into a stream of them. */
async function updatesCheckOnce() {
  try {
    return await api.get('/api/updates/check');
  } catch {
    return { ok: false, error: 'the update check could not reach the update feed; the build line stands down until the next read.' };
  }
}

/* About reads five routes once, when the pane opens. Nothing about a build or a machine changes while
   the pane is open, so the scheduler does not re-read them; a tab click repaints from the cached
   answers and only re-reads when something actually changed. */
async function paintSettingsAbout() {
  const pane = document.querySelector('#settings-panel-about');
  if (!pane || pane.hidden) return null;
  return plate(
    'settings-about',
    (answers) => renderSettingsAbout(pane, answers),
    () => Promise.all([
      updatesCheckOnce(),
      api.get('/api/titlebar'),
      api.get('/api/app/mode'),
      api.get('/api/serving'),
      api.get('/api/hardware'),
    ]),
    () => pane,
    60000,
  );
}

async function paintSettings() {
  const screen = document.querySelector('.main__body[data-screen="settings"]');
  if (!screen || currentRoute() !== 'settings') return null;
  const tab = activeSettingsTab();
  if (tab === 'appearance') {
    /* The cards read the build the theme engine holds; the face line reads what the host owns for chat
       and code. Neither asks for a theme list, because there is no theme list. */
    paintAppearance();
    return paintFontsPane();
  }
  if (tab === 'tools') return paintSettingsTools();
  if (tab === 'about') return paintSettingsAbout();
  return null;
}

/* The panes that hold live state keep their own pace while they are on screen; About does not poll. */
schedule('settings', () => {
  if (activeSettingsTab() === 'about') return null;
  return paintSettings();
}, 4000, ['settings']);

export { paintDesktopControlSwitch, paintMtpSelect, paintPermissions, paintSettings, paintSkillSwitches, paintSubagentSwitch, settingsMarkup };
