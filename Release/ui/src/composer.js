import { anchor, frameIcon, composerSlot, mount, svgIcon, fadeThenUnanchor, flashComposerNote } from './dom.js';
import { api } from './api-client.js';
import { SLASH, TOOL_SLASH, refreshToolSlash } from './chat-attachments.js';
import { paintUserDeletes, paintUserEdits } from './chat-render.js';
import { foldVersions, persistTranscript, pruneCheckpointsAfter, pruneStoredSession, pruneVersionStore, rememberDropped, saveVersionStore, turnOfUserRow, userMessageAt } from './chat-store.js';
import { decodeCue, profileFile, startDictation } from './monitor.js';
import { prepareCueOutput } from './audio-io.js';
import { str, soundVolume, setSoundVolume, setTranscriptCut, transcriptCut, versionStore, voiceAvailable, clampVolume } from './state.js';

function sendGlyph(size = 15) {
    const svg = svgIcon(['M12 19V5.5', 'M6.5 11L12 5.5L17.5 11'], '0 0 24 24');
    svg.setAttribute('width', String(size));
    svg.setAttribute('height', String(size));
    svg.setAttribute('class', 'unstrata-send-glyph');
    return svg;
  }
export function enableSend() {
    const ta = document.querySelector('.st-composer textarea');
    /* The pill holds two capsules now: the doors on the left, dictation and Send on the right. The tile
       is read from the whole card, so it is found whichever side the sheet puts it on. */
    const scope = document.querySelector('.st-composer');
    if (!ta || !scope) return;
    // The frame's Send tile carries no text - the word lives in its `title`. Matching on text alone
    // used to miss the button, so the tile stayed an empty plate with no arrow inside.
    const button = Array.from(scope.querySelectorAll('button')).find((b) => {
      const label = str(b.textContent).trim() || str(b.getAttribute('title')).trim();
      return /^(send|stop)$/i.test(label);
    });
    if (!button) return;
    const isStop = str(button.textContent).trim().toLowerCase() === 'stop';
    button.dataset.stop = isStop ? 'true' : 'false';
    if (isStop) { button.dataset.sendable = 'false'; return; }
    if (!button.querySelector('.unstrata-send-glyph')) button.appendChild(sendGlyph(15));
    const draft = str(ta.value).trim();
    /* `/api/chat/stream` starts the run, so a typed draft is the whole precondition. Engine readiness
       still labels the engine chip; it does not block Send. */
    const sendable = draft.length > 0 && draft !== '/';
    button.disabled = !sendable;
    // The tile is filled only when the message can actually be served: weights that exist are named
    // in the run config, and a draft is typed. Filled means the theme's inversion (white on black in
    // dark, black on white in light); an empty field stays quiet at 0.45 with no contour at all.
    button.dataset.sendable = sendable ? 'true' : 'false';
    button.title = sendable
      ? 'Send - the engine raises itself if it is stopped'
      : 'Send';
  }
  /* The draft grows with what is typed instead of scrolling inside a fixed slot: one line at rest, up to
     the 132px cap the sheet carries. The height is released to `auto` before the measure so a shortened
     draft can come back down, and the write happens inside the frame the input handler already runs in
     (./src/core.js), never once per keystroke outside it. */
  const COMPOSER_MIN_H = 38;
  const COMPOSER_MAX_H = 132;

  /* The measure is taken on a mirror, not on the field.
     The obvious auto-grow - `height = 'auto'`, read `scrollHeight`, write the number back - forces a
     style recalculation while the field is collapsed to one line. With a height transition on the field
     that collapsed value becomes the start value of the next transition, so every keystroke flashed the
     card down to one line and grew it again: the jitter people read as lag. A mirror measures the same
     text at the same width with the same type metrics and never touches the field's own box, so the
     field only ever moves between two real heights and the travel animates.
     The mirror is absolutely positioned inside the composer card, so it costs the grid no track, and it
     is copied - not guessed - from the field's computed metrics, so a changed chat face or zoom cannot
     make the two disagree. */
  let mirror = null;
  const MIRROR_METRICS = ['fontFamily', 'fontSize', 'fontWeight', 'fontStyle', 'letterSpacing', 'lineHeight',
    'paddingTop', 'paddingRight', 'paddingBottom', 'paddingLeft', 'borderTopWidth', 'borderRightWidth',
    'borderBottomWidth', 'borderLeftWidth', 'boxSizing', 'textIndent', 'textTransform', 'tabSize'];

  function measureDraft(ta) {
    const host = ta.parentElement;
    if (!host) return 0;
    if (!mirror) {
      mirror = document.createElement('div');
      mirror.className = 'st-input-mirror';
      mirror.setAttribute('aria-hidden', 'true');
      /* This layer's own node: marked so the text-level pass that renames the frame's English strings
         never walks into a draft it has no business rewriting. */
      mirror.dataset.unstrataIgnore = 'true';
    }
    if (mirror.parentElement !== host) host.appendChild(mirror);
    const computed = window.getComputedStyle(ta);
    for (const key of MIRROR_METRICS) mirror.style[key] = computed[key];
    mirror.style.position = 'absolute';
    mirror.style.top = '0';
    mirror.style.left = '0';
    mirror.style.right = 'auto';
    mirror.style.visibility = 'hidden';
    mirror.style.pointerEvents = 'none';
    mirror.style.maxHeight = 'none';
    mirror.style.overflowY = 'hidden';
    mirror.style.whiteSpace = 'pre-wrap';
    mirror.style.overflowWrap = 'break-word';
    mirror.style.wordBreak = computed.wordBreak;
    mirror.style.width = `${ta.offsetWidth}px`;
    mirror.style.height = 'auto';
    // A trailing newline is what the field is holding when the caret sits on an empty last line.
    mirror.textContent = `${String(ta.value || '')}\n`;
    return mirror.offsetHeight;
  }

  export function autosizeComposer() {
    const ta = document.querySelector('.st-composer textarea') || document.querySelector('textarea.st-input');
    if (!ta) return;
    const measured = measureDraft(ta);
    const grown = measured ? Math.min(COMPOSER_MAX_H, Math.max(COMPOSER_MIN_H, measured)) : COMPOSER_MIN_H;
    // A write that changes nothing is not a write: skipping it keeps a held key from restarting the
    // transition every 30 ms and lets the card hold the height it already has.
    if (Math.abs((parseFloat(ta.style.height) || 0) - grown) > 0.5) ta.style.height = `${grown}px`;
    // Past the cap the field scrolls; below it a scrollbar would be a stray mark on the card.
    const scrolls = grown >= COMPOSER_MAX_H ? 'auto' : 'hidden';
    if (ta.style.overflowY !== scrolls) ta.style.overflowY = scrolls;
  }
export function setComposerPlaceholder() {
    const ta = document.querySelector('.st-composer textarea') || document.querySelector('textarea');
    if (!ta) return;
    /* Block 3 retired the banner; Block 5 retires the sentence too. The placeholder is the plain
       invitation at every engine state: the sidebar chip already names the state in the unified
       vocabulary (Stopped, Standby, Loading, Ready, Generating, Error, Missing), and a second spelling of the
       same fact inside the empty field read as a banner that ate a row of the narrow composer. */
    ta.placeholder = 'Write a message';
  }
export async function deleteVersion(key) {
    const entry = versionStore.get(key);
    if (!entry || entry.versions.length < 2) return false;
    const gone = entry.active;
    entry.versions.splice(gone, 1);
    if (!entry.versions.length) {
      versionStore.delete(key);
    } else {
      entry.active = Math.max(0, gone - 1);
    }
    saveVersionStore();
    foldVersions();
    return persistTranscript();
  }
export async function deleteTurn(row) {
    const turn = turnOfUserRow(row);
    let cut = false;
    for (const r of document.querySelectorAll('.st-msg')) {
      if (r === row) cut = true;
      if (cut) {
        r.dataset.unstrataGhost = '1';
        rememberDropped(r);
      }
    }
    /* Wave 9: the deleted turn's checkpoint and every later one are orphaned; the host prunes
       them from the cutoff of the deleted message's own birth. The cutoff is read BEFORE the
       store cut - the truncation drops the very message that carries the stamp, and a cutoff
       read afterwards is always zero, which prunes nothing. `turn` counts user rows from one,
       so the zero-based reader of that birth is userMessageAt(turn - 1). */
    const cutoffAt = userMessageAt(turn - 1);
    setTranscriptCut(turn > 0 ? turn - 1 : 0);
    pruneVersionStore(turn);
    pruneStoredSession(transcriptCut);
    void pruneCheckpointsAfter(cutoffAt);
    foldVersions();
    await persistTranscript();
    paintUserEdits();
    paintUserDeletes();
  }
export function slashGlyph() {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('width', '18');
    svg.setAttribute('height', '18');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '2');
    svg.setAttribute('stroke-linecap', 'round');
    svg.setAttribute('aria-hidden', 'true');
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('x1', '14');
    line.setAttribute('y1', '5');
    line.setAttribute('x2', '10');
    line.setAttribute('y2', '19');
    svg.appendChild(line);
    return svg;
  }
export let slashMenu = null;
/* Stage 4: the commands the menu answers are the built-ins plus every enabled modular tool - one
   list, read fresh from the host's own scan on every menu open, so a tool dropped onto the disk
   becomes a /command without a rebuild and a disabled tool leaves the list on its own. */
const slashEntries = () => SLASH.concat(TOOL_SLASH);
function slashRow(c) {
    const row = document.createElement('button');
    row.className = 'unstrata-slash-chip';
    row.type = 'button';
    row.setAttribute('role', 'menuitem');
    row.dataset.cmd = c.cmd;
    row.appendChild(frameIcon(c.icon));
    const cmd = document.createElement('span');
    cmd.className = 'unstrata-slash-chip__cmd';
    cmd.textContent = c.cmd;
    /* The label repeats the command word for the navigation commands - "/models Models" and
       "/monitor Monitor" read as one word painted twice. The hint already names what the row does,
       so the label only rides when it adds a word the command does not carry. */
    const label = document.createElement('span');
    label.className = 'unstrata-slash-chip__label';
    const word = String(c.cmd || '').replace(/^\//, '').toLowerCase();
    const name = String(c.label || '').trim();
    if (!name || name.toLowerCase() === word) {
      /* no second copy of the command word */
    } else {
      label.textContent = name;
    }
    const hint = document.createElement('span');
    hint.className = 'unstrata-slash-chip__hint';
    hint.textContent = c.hint;
    row.append(cmd, label, hint);
    row.addEventListener('click', () => {
      const field = document.querySelector('.st-composer textarea') || document.querySelector('textarea');
      const text = field ? String(field.value || '').replace(/^\/[a-z0-9_-]+\s*/i, '') : '';
      closeSlashMenu();
      c.run(text);
      if (field) {
        const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set;
        if (setter) setter.call(field, '');
        else field.value = '';
        field.dispatchEvent(new Event('input', { bubbles: true }));
      }
    });
    return row;
  }
function paintSlashRows() {
    if (!slashMenu) return;
    slashMenu.textContent = '';
    for (const c of slashEntries()) slashMenu.appendChild(slashRow(c));
  }
function buildSlashMenu() {
    if (slashMenu) return slashMenu;
    slashMenu = document.createElement('div');
    slashMenu.className = 'unstrata-slash-menu';
    slashMenu.setAttribute('role', 'menu');
    slashMenu.setAttribute('aria-label', 'Slash commands');
    paintSlashRows();
    /* The tool list refreshes on the host's answer; when it lands, the rows repaint in place - the
       menu keeps its open state and the person keeps what they were typing. */
    document.addEventListener('unstrata-tool-slash', () => { if (slashMenu) paintSlashRows(); });
    mount(slashMenu);
    return slashMenu;
  }
function openSlashMenu() {
    const el = buildSlashMenu();
    el.dataset.open = 'true';
    /* Every open reads the tool list again: a tool added or switched since the last open is in the
       menu by the next keystroke, and the refresh event repaints the rows when the answer lands. */
    void refreshToolSlash();
    /* The chip menu is prepended into the composer wrapper, so it opens above the prompt in flow -
       the wrapper grows, and a wrapped or narrow window moves the menu with the composer. */
    anchor(el, () => document.querySelector('.composerwrap')
      || document.querySelector('.composer')
      || document.querySelector('.chatcol'), 'prepend');
  }
function closeSlashMenu() {
    if (!slashMenu) return;
    slashMenu.dataset.open = 'false';
    /* The menu leaves on the same gesture it arrived on: the sheet closes first and this layer takes the
       node out when its own fade has finished. Detaching on the click frame is what made a chip menu
       vanish mid-move while every other sheet eased out. */
    fadeThenUnanchor(slashMenu);
  }
  /* The cue switches are no longer keys: the mute switch and the cue profile are view choices the host
     stores, written through ./src/prefs.js by the setters in ./src/state.js. */
  /* SOUND_VOLUME_DEFAULT and clampVolume are shared state in ./state.js; this module reads them from
     there so the slider and the entry agree on one definition. The volume rides the same host door, so
     this writer only calls the setter - a second copy of the value in browser storage would be a second
     owner of one choice. */
export const writeVolume = (v) => {
    setSoundVolume( clampVolume(v));
  };
export async function playCue(profileId) {
    const file = profileFile(profileId);
    if (!file) return false;
    const decoded = await decodeCue(file);
    if (!decoded) return false;
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return false;
    let ctx = null;
    let output = null;
    try {
      ctx = new Ctx();
      if (ctx.state === 'suspended') { await ctx.resume(); }
      output = await prepareCueOutput(ctx);
      const source = ctx.createBufferSource();
      source.buffer = decoded;
      const gain = ctx.createGain();
      gain.gain.value = soundVolume / 100;
      source.connect(gain);
      gain.connect(output.mediaDestination || ctx.destination);
      source.start();
      if (output.audio) {
        try { await output.audio.play(); } catch {
          // The named sink was refused: keep the same cue on the default device.
          output.audio.srcObject = null;
          try { gain.disconnect(); } catch { /* already disconnected */ }
          gain.connect(ctx.destination);
        }
      }
      source.onended = () => {
        if (output.audio) {
          try { output.audio.pause(); output.audio.srcObject = null; } catch { /* already stopped */ }
        }
        setTimeout(() => {
          try {
            const pending = ctx.close();
            if (pending && typeof pending.catch === 'function') pending.catch(() => {});
          } catch { /* already closed */ }
        }, 200);
      };
      return true;
    } catch {
      if (output && output.audio) { try { output.audio.pause(); output.audio.srcObject = null; } catch { /* gone */ } }
      if (ctx) {
        try {
          const pending = ctx.close();
          if (pending && typeof pending.catch === 'function') pending.catch(() => {});
        } catch { /* already closed */ }
      }
      return false;
    }
  }
export async function chime() {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    let ctx = null;
    let output = null;
    try {
      ctx = new Ctx();
      if (ctx.state === 'suspended') { await ctx.resume(); }
      output = await prepareCueOutput(ctx);
      if (output.audio) {
        try { await output.audio.play(); } catch {
          output.audio.srcObject = null;
          output = null;
        }
      }
      const destination = output && output.mediaDestination ? output.mediaDestination : ctx.destination;
      const now = ctx.currentTime;
      for (const [hz, at] of [[660, 0], [880, 0.06]]) {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(hz, now + at);
        gain.gain.setValueAtTime(0.0001, now + at);
        gain.gain.exponentialRampToValueAtTime(0.18, now + at + 0.012);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + at + 0.05);
        osc.connect(gain);
        gain.connect(destination);
        osc.start(now + at);
        osc.stop(now + at + 0.06);
      }
      setTimeout(() => {
        if (output && output.audio) { try { output.audio.pause(); output.audio.srcObject = null; } catch { /* gone */ } }
        try {
          const pending = ctx.close();
          if (pending && typeof pending.catch === 'function') pending.catch(() => {});
        } catch { /* already closed */ }
      }, 500);
    } catch {
      if (output && output.audio) { try { output.audio.pause(); output.audio.srcObject = null; } catch { /* gone */ } }
      if (ctx) {
        try {
          const pending = ctx.close();
          if (pending && typeof pending.catch === 'function') pending.catch(() => {});
        } catch { /* already closed */ }
      }
    }
  }
/* The WAV writer is part of the audio contract, and that contract lives in ./audio-io.js: the same
   file that captures the microphone now writes the 16 kHz mono PCM16 the host's whisper-cli is told
   to open, so the sample rate, the channel count and the header are decided in exactly one place.
   Re-exported under the name ./monitor.js has always imported it by. */
export { encodeWav } from './audio-io.js';
export function bindMic() {
    const slot = composerSlot();
    if (!slot.mic || slot.mic.dataset.unstrataVoiceBound === '1') return;
    slot.mic.dataset.unstrataVoiceBound = '1';
    slot.mic.addEventListener('click', (ev) => {
      if (!voiceAvailable) {
        /* Package 3: a mic that silently refuses is a broken promise - the person pressed it and
           nothing happened, twice, until they gave up. The host's availability answer names exactly
           what is missing (whisper-cli.exe in Release\bin, or a ggml-base/whisper-base model in
           Release\models), so the click asks the host fresh - the boot snapshot may be stale if the
           file arrived since - and paints the reason above the prompt. Dictation still does not
           start: the reason is the answer, not a retry loop. */
        ev.stopPropagation();
        ev.preventDefault();
        void api.get('/api/voice/availability').then((answer) => {
          const reason = String((answer && answer.reason) || 'dictation is not available on this machine');
          flashComposerNote(`Dictation is off: ${reason}`);
        });
        return;
      }
      ev.stopPropagation();
      ev.preventDefault();
      void startDictation(slot.mic);
    }, true);
  }
export function watchSlashInput() {
    document.addEventListener('input', (ev) => {
      const el = ev.target;
      if (!el || el.tagName !== 'TEXTAREA') return;
      /* The Send tile used to refresh only on the 2 s engine poll, so a freshly typed draft
         left the tile empty for up to two seconds. The draft changed here, so the tile is
         refreshed here too. */
      enableSend();
      const value = String(el.value || '');
      if (!value.startsWith('/')) { closeSlashMenu(); return; }
      const space = value.indexOf(' ');
      const head = value.slice(0, space >= 0 ? space : value.length).toLowerCase();
      const matches = slashEntries().filter((c) => c.cmd.startsWith(head));
      if (!matches.length) { closeSlashMenu(); return; }
      openSlashMenu();
      for (const row of slashMenu.querySelectorAll('.unstrata-slash-chip')) {
        row.dataset.dim = matches.some((c) => c.cmd === row.dataset.cmd) ? 'false' : 'true';
      }
    }, true);
    /* The slash menu answers Enter while a command is typed. This one stays in the capture phase on
       purpose: the frame's own send handler sits on the root container, so a bubble-phase listener at
       document runs after it and the command would already have gone out as a message. It is not a
       chord race - the answer depends on the text in the field, not on a key combination, and a
       re-bound `chat:send` in Settings does not change what "/model" means. */
    document.addEventListener('keydown', (ev) => {
      const el = ev.target;
      /* `isComposing` is a property of the KeyboardEvent itself. Reading it through `nativeEvent`
         crashed on a keyboard event that carries no native wrapper, which killed every Enter press. */
      if (!el || el.tagName !== 'TEXTAREA' || ev.key !== 'Enter' || ev.isComposing === true) return;
      const value = String(el.value || '').trim().toLowerCase();
      const hit = slashEntries().find((c) => c.cmd === value);
      if (!hit) return;
      ev.preventDefault();
      ev.stopPropagation();
      closeSlashMenu();
      hit.run('');
      const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set;
      if (setter) setter.call(el, '');
      else el.value = '';
      el.dispatchEvent(new Event('input', { bubbles: true }));
    }, true);
  }


