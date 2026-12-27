/* native-chat.js - Stage 3A: the chat screen - transcript, quoting, the composer plate, the send loop and session open/fresh. Split out of native.js without behavior changes. */

import { aborted, abortRun, clearSteering, isRunning, queueSteering, runnerFor, takeNextSteering, takeSteering } from './agent-runner.js';
import { api, authorizedFetch } from './api-client.js';
import { arr, chatSettingsEnvelope, framesSeen, inspector, maxTokensContextIssue, num, obj, raiseReady, readInspector, sendWatch, setFramesSeen, setLiveTokS, setSendWatch, setStreamLive, setTurnSpeed, stallDisarm, stallFrame, str, toolCallsInFlight, transcriptCut, whileWriting, weightsLoaded } from './state.js';
import { activeWorkspaceRoot, getActiveModelOfRecord, getSessionRecordedModel, recordSessionModel, viewSessionModel } from './state.js';
import { attachedContextSnapshot, clearImages, imageParts, uploadsFinished } from './chat-attachments.js';
import { turnActivityBar, activityKindOf, collectMessageWebSources, pushWebSource, webSourcesOfToolResult, webSourceChipRow } from './chat-file-drawer.js';
import { LOOP_NOTE, dispatchToolCall, guardToolResult, isKnownToolName, toolAllowed, toolSig } from './tool-exec.js';
import { parseRescuedToolCall, stuckLoop } from './tool-rescue.js';
import { stampedWire } from './chat-store.js';
import { composerContextBlock, composerContextSnapshot } from './context-picker.js';
import { installMentions, stagedMentionSnapshot } from './mentions.js';
import { flashComposerNote } from './dom.js';
import { el, plate, sprite } from './native-frame.js';
import { freezePoint, renderMarkdown } from './markdown.js';
import { loadWeights } from './inspector.js';
import { chatPrivacyGuard } from './model-switch.js';
import { isSwitchInFlight, waitForSwitchIdle } from './model-safety.js';
import { hasSessionBody, loadSessionBody, loadSessions, rememberSession, saveSession, sessionBody, sessionRows, sessionTitle } from './sessions.js';
import { history } from './native-monitor.js';
import { pad2 } from './monitor.js';
import { paintChatRail } from './native-rail.js';
import { timeFormat } from './modals.js';
import { uiPref, writeUiPref } from './prefs.js';
import { setEscapeFallback } from './shortcuts.js';
import { beginTurnStatus, consumeTurnStatusFrame, destroyTurnStatus, finishTurnStatus, setTurnStatusSpeed } from './turn-status.js';

/* The composer's model chip: one node, painted by the session's own model field. The chip is built
   once by chatMarkup and repainted by paintComposerModel on every chat switch; a null guard keeps a
   paint that arrives before the mount harmless. */
let composerModelChip = null;

function paintComposerModel() {
  if (!composerModelChip) return;
  const model = modelForRequest();
  const recorded = getSessionRecordedModel(str(store.activeId) || 'draft');
  const word = model && model !== 'unstrata' ? model : 'default';
  if (composerModelChip.textContent !== word) composerModelChip.textContent = word;
  composerModelChip.dataset.sessionModel = recorded.model || '';
  composerModelChip.title = `Active target: ${word}; session last-used: ${recorded.model || 'none'}`;
}

function chatMarkup() {
  destroyTurnStatus();
  const body = el('div', 'main__body chat', { 'data-screen': 'chat' });
  const col = el('div', 'chatcol');
  const viewport = el('div', 'chat_viewport');
  const scroll = el('div', 'st-chat__scroll');
  const messages = el('div', 'st-messages', { 'data-testid': 'chat-messages' });
  scroll.append(messages);
  viewport.append(scroll);
  /* UI Overhaul 4: the jump-to-bottom pill. One monochrome door pinned over the transcript's foot,
     shown only while the view is held away from the bottom during a live stream; one click returns
     the view to the newest line and releases the hold. The glyph is the sheet's own chevron, turned
     down by the rule below - no second arrow is drawn for it. */
  const scrollPill = el('button', 'st-scroll-pill', {
    type: 'button', hidden: 'true', 'data-testid': 'scroll-to-bottom',
    'aria-label': 'Jump to the bottom of the chat',
  }, [sprite('i-chevron', 14)]);
  viewport.append(scrollPill);
  scrollPillEl = scrollPill;
  /* One scroll listener for the life of the screen: a hold raised while the stream runs, released
     the moment the view reaches the bottom again. No per-message or per-bubble listener exists. */
  scroll.addEventListener('scroll', () => {
    const atBottom = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 14;
    if (atBottom) {
      scrollHold = false;
      scrollPill.hidden = true;
      return;
    }
    if (store.streaming) {
      scrollHold = true;
      scrollPill.hidden = false;
    }
  });
  scrollPill.addEventListener('click', () => {
    scrollHold = false;
    scrollPill.hidden = true;
    scroll.scrollTo({ top: scroll.scrollHeight, behavior: 'smooth' });
  });
  const parent = el('div', 'composer-parent');
  const wrap = el('div', 'composerwrap');
  /* Block 3: the non-actionable "Engine stopped - a message will raise it" band that used to sit above
     the pill is gone. A stopped engine needs no banner the person cannot act on - the sidebar chip
     names the state and the next message raises the engine on its own. The actionable banner above the
     composer is ./src/dom.js flashComposerNote, which stays for warnings that do ask something. */
  /* One glass pill: the doors on the left, the draft in the middle, dictation and the round send tile on
     the right. ./src/dom.js anchors the slash and web doors into `.st-composer__bar`, so the left row
     keeps that name; the sheet carries their order. */
  const composer = el('div', 'st-composer', { 'data-testid': 'chat-composer' });
  const area = el('textarea', 'st-input', {
    rows: '1',
    placeholder: 'Write a message',
    'aria-label': 'Message',
    spellcheck: 'false',
  });
  const left = el('div', 'st-composer__bar st-composer__side');
  /* The attach door lives in the toolbar, not in a hidden island: a file is part of the draft, so the
     button that opens the OS picker belongs to the composer. ./src/chat-render.js `unblockAttachments()`
     marks it open and ./src/core.js answers its click in the capture phase; the glyph is a sprite stroke,
     so it follows the theme split like every other glyph on this bar. */
  const glyph = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  glyph.setAttribute('viewBox', '0 0 24 24');
  glyph.setAttribute('width', '16');
  glyph.setAttribute('height', '16');
  glyph.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS('http://www.w3.org/2000/svg', 'use');
  use.setAttribute('href', 'icons/sprite.svg#i-attach');
  glyph.append(use);
  const add = el('button', 'composer-add', {
    type: 'button',
    title: 'Attach a file',
    'aria-label': 'Add or open a file',
  }, [glyph]);
  /* The screen-capture door is gone from the composer by request: a picture arrives by drag, by paste or
     through the attach door, and a fifth icon on the tool row only crowded it. `captureScreen()` stays
     reachable for whoever binds it later; nothing in the card paints it. */
  /* The tuning door left the composer for the top-right header (the head's run-settings tile): the
     bottom bar keeps only the attach tile on the left, and the sliders ride beside Search where the
     whole window's doors live. The button's own attributes travel with it to the header. */
  left.append(add);
  /* The right capsule: dictation and the round send tile. ./src/composer.js binds dictation to the button
     whose label says speech to text and paints the arrow glyph into the Send tile. */
  const right = el('div', 'st-composer__side st-composer__right');
  const mic = el('button', 'composer-mic', {
    type: 'button',
    title: 'Speech to text',
    'aria-label': 'Speech to text',
  }, [sprite('i-mic', 16)]);
  const send = el('button', 'st-btn st-btn--primary st-send', { title: 'Send', text: 'Send', 'data-testid': 'composer-send' });
  /* Block 5: the "Web" pill that used to ride here is gone. A run preference spent a tile of the
     narrow composer beside Send; the switch now lives in the RUN SETTINGS column, where every other
     run ask lives, and writes the same `toolPermissions.web` preference through the same door. */
  right.append(mic, send);
  composer.append(left, area, right);
  /* The quote chip: a thin plate above the pill, shown only while a message is staged for the next
     turn. ./src/chat-render.js raises `unstrata-quote` on a bubble's Quote door, this layer stages
     the words and paints the chip, and the send spends it onto the user message. */
  const quoteChip = el('div', 'quote-chip', { hidden: 'true', role: 'status', 'data-testid': 'quote-chip' });
  /* UI Overhaul 4: the queue bar and the paste strip ride above the pill. The queue bar names the
     first steering message waiting for the turn with its three doors - Send now, Edit, Cancel - and
     the strip carries one chip per collapsed paste; both stay hidden while nothing waits. */
  const queueBar = el('div', 'st-queue-bar', { hidden: 'true', role: 'status', 'data-testid': 'queue-bar' });
  const queueText = el('span', 'st-queue-bar__text xs');
  const queueSend = el('button', 'st-btn st-queue-bar__btn xs', { type: 'button', 'data-testid': 'queue-send', text: 'Send now' });
  const queueEdit = el('button', 'st-btn st-queue-bar__btn xs', { type: 'button', 'data-testid': 'queue-edit', text: 'Edit' });
  const queueCancel = el('button', 'st-btn st-queue-bar__btn xs', { type: 'button', 'data-testid': 'queue-cancel', text: 'Cancel' });
  queueBar.append(queueText, queueSend, queueEdit, queueCancel);
  queueBarEls = { bar: queueBar, text: queueText, send: queueSend, edit: queueEdit, cancel: queueCancel };
  queueSend.addEventListener('click', () => void queueSendNow());
  queueEdit.addEventListener('click', () => queueEditFirst());
  queueCancel.addEventListener('click', () => queueCancelFirst());
  const pasteStrip = el('div', 'st-paste-strip', { hidden: 'true', 'data-testid': 'paste-strip' });
  pasteStripEl = pasteStrip;
  /* A paste over thirty lines collapses into a chip instead of flooding the pill: the words wait in
     memory, the chip says how many, and the send spends them onto the message. */
  area.addEventListener('paste', (event) => {
    const clip = event.clipboardData;
    const pasted = clip ? String(clip.getData('text/plain') || '') : '';
    const count = pasted.split('\n').length;
    if (count <= 30) return;
    event.preventDefault();
    pendingPastes.push({ lines: count, text: pasted });
    paintPasteStrip();
  });
  wrap.append(pasteStrip, queueBar, quoteChip, composer);
  parent.append(wrap);
  col.append(viewport, parent);
  body.append(col);
  return body;
}

/* ---- transcript --------------------------------------------------------- */

const store = { activeId: null, streaming: false, controller: null };

/* Entropy watchdog: when the host proves a degenerate loop and cuts the stream, the reason and the
   retry's gentle frequency penalty ride here until the next request spends them. The stopped badge
   reads the reason so the turn never wears an unexplained "stopped", and the following ask carries
   the penalty so the sampler cannot fall into the same loop (the same contract ./chat-render.js
   keeps through streamFacts.loopRetry). */
let loopCut = null;

/* ---- UI Overhaul 4: the smart scroll hold, the queue bar and the paste chips ----
   Four pieces of state and the nodes the markup hands them. The hold is the smart scroll lock: a
   stream that arrives while the view is held away from the bottom never yanks it back; the pill and
   the two strips are painted by their own painters and stay hidden while nothing waits. */
let scrollHold = false;
let scrollPillEl = null;
let queueBarEls = null;
let pasteStripEl = null;
const pendingPastes = [];

/* Deep-hardening Stage 6: the transfer module (./src/chat-transfer.js) reads the open chat's id
   through this bridge instead of importing this layer, so the two modules never import each other
   for one fact. The coordinator's own record is the source; the route hash is the floor. */
window.unstrataActiveChatId = () => str(store.activeId);

function activeSession() {
  const id = str(store.activeId);
  if (!id) return null;
  const row = sessionRows().find((s) => str(obj(s).id) === id);
  return {
    id, title: str(obj(row).title) || sessionTitle(id), updatedAt: str(obj(row).updatedAt),
    model: str(obj(row).model), modelKind: str(obj(row).modelKind), messages: sessionBody(id),
  };
}

function messagesOf(session) {
  return arr(obj(session).messages).filter((m) => obj(m).role !== 'system');
}

/* The word-fade contract for one live turn. Deltas land in `pending`; at most one repaint happens per
   animation frame, blocks the writer has already closed stay frozen in the bubble and are never touched
   again, and only words this turn has never put on screen get the fade. Phase 4.2 wired the reasoning
   half into send(): `reasoning_content` deltas open and feed the `Thinking (Ns)` fold above the answer,
   so the painter still owns one revealed-word counter for the answer container - the fold is written
   outside it and never re-faded. */
function createStreamPainter(host) {
  const painter = {};
  let done = false;
  let rafId = 0;
  let frozenChars = 0;
  let revealedWords = 0;
  let tail = null;

  const flushNow = () => {
    if (done) return;
    const text = painter.pending;
    const cut = freezePoint(text);
    if (cut > frozenChars) {
      /* The block the writer just closed is painted once, with no fade, and moved out of a scratch
         holder so it sits in the bubble before the growing tail. */
      const holder = document.createElement('div');
      const painted = { n: 0 };
      renderMarkdown(holder, text.slice(frozenChars, cut), Infinity, painted);
      while (holder.firstChild) {
        if (tail) host.insertBefore(holder.firstChild, tail);
        else host.append(holder.firstChild);
      }
      revealedWords = Math.max(0, revealedWords - painted.n);
      frozenChars = cut;
    }
    if (!tail) {
      tail = el('div', 'st-md__stream');
      host.append(tail);
    } else {
      tail.textContent = '';
    }
    const counter = { n: 0 };
    renderMarkdown(tail, text.slice(frozenChars), revealedWords, counter);
    /* A word that is still being spelled out at the end waits for its completion, so it fades once when
       it arrives whole instead of fading twice as its tail letters land. */
    const trailing = /\S+$/.test(text) ? 1 : 0;
    revealedWords = Math.max(0, counter.n - trailing);
  };

  painter.pending = '';
  painter.schedule = () => {
    if (done || rafId) return;
    rafId = requestAnimationFrame(() => { rafId = 0; flushNow(); });
  };
  painter.finish = () => {
    done = true;
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    /* The finished turn is repainted clean by the caller's final renderMarkdown, which wipes the bubble;
       dropping the tail container here keeps a half-written block from surviving that wipe as an orphan. */
    if (tail && host.contains(tail)) host.removeChild(tail);
    tail = null;
  };
  return painter;
}

/* The transcript's clock has one owner: this file, and the row's own `<time>`. The format is the one
   Settings > Appearance writes into `unstrata.timeFormat.v1`; the live binding is read at paint time,
   and a change repaints the labels already on screen in place, so a stream that is mid-flight is never
   rebuilt by a format switch. The old second owner (./src/monitor.js) painted a floating label over the
   row and is gone. */
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
/* The two-digit pad is the same helper the rail clocks use, so it is imported rather than written twice. */

function stampText(iso) {
  const at = new Date(iso);
  if (!Number.isFinite(at.getTime())) return '';
  const clock = `${pad2(at.getHours())}:${pad2(at.getMinutes())}:${pad2(at.getSeconds())}`;
  if (timeFormat === 'full_iso') return `${at.getFullYear()}-${pad2(at.getMonth() + 1)}-${pad2(at.getDate())} ${clock}`;
  if (timeFormat === 'time_sec') return clock;
  return `${clock} - ${at.getDate()} ${MONTHS[at.getMonth()]}`;
}

/* Phase 4.2: the regular chat's Thinking fold, the same recipe the tool loop paints in
   ./chat-render.js - a hairline head that reads `Thinking (Ns)` and a body that opens through
   `.st-collapse`, so a closed block costs no height and an open one never jumps the bubble. The
   head carries the thinking glyph, the caption and the chevron; the body holds the reasoning text
   verbatim. A stored message carries the text and the elapsed milliseconds, so a chat reopened
   after a restart shows the same fold the live stream painted. */
function thinkingFold(text, seconds) {
  const outer = el('div', 'unstrata-answer__thinking');
  const head = el('button', 'unstrata-answer__thinking-head', { type: 'button', 'aria-expanded': 'false' });
  head.append(sprite('i-thinking', 13));
  /* Three caption shapes: a settled fold carries its elapsed seconds, the live fold still streaming
     reads "Thinking...", and a stored fold with no seconds on record (a transcript written before
     the time rode on the message) reads the plain past tense - never a made-up 0.0s and never NaN. */
  head.append(el('span', 'unstrata-answer__thinking-caption', {
    text: seconds > 0 ? `Thought for ${seconds.toFixed(1)}s` : (seconds === 0 ? 'Thinking...' : 'Thought'),
  }));
  head.append(sprite('i-chevron', 12));
  const fold = el('div', 'unstrata-answer__thinking-fold st-collapse');
  fold.dataset.open = 'false';
  const body = el('div', 'unstrata-answer__thinking-body');
  body.textContent = String(text || '');
  fold.append(body);
  head.addEventListener('click', () => {
    const open = fold.dataset.open !== 'true';
    fold.dataset.open = open ? 'true' : 'false';
    head.setAttribute('aria-expanded', open ? 'true' : 'false');
  });
  outer.append(head, fold);
  return outer;
}

function messageRow(message) {
  const role = str(obj(message).role) === 'user' ? 'user' : 'assistant';
  const row = el('div', `st-msg st-msg--${role}`, { 'data-error': obj(message).error ? 'true' : null });
  const bubble = el('div', 'st-bubble');
  /* Stage 4A: the stored words keep their shape, but the paint trims the trailing whitespace a model
     likes to leave - an untrimmed tail renders as an empty paragraph and opens a dead band between
     the last line and the timestamp bar below it. */
  renderMarkdown(bubble, str(obj(message).content).replace(/\s+$/, ''));
  /* The reasoning half of a stored answer rides on the message itself. The fold sits above the
     answer text, closed at rest, with the elapsed seconds the turn spent thinking in its caption. */
  const thought = str(obj(message).thinking);
  if (thought) {
    const thinkMs = num(obj(message).thinkingMs, 0);
    /* A stored fold keeps the seconds it recorded; a transcript older than that record carries the
       words alone, and the fold then reads the plain "Thought" caption - no invented figure. The row
       stamp below keeps the missing time missing through a DOM round trip (chat-render writes the
       stamp only for a positive figure). */
    bubble.insertBefore(thinkingFold(thought, thinkMs > 0 ? Math.max(1, Math.round(thinkMs / 1000)) : null), bubble.firstChild);
  }
  const meta = el('div', 'st-msg__meta');
  const at = str(obj(message).at);
  if (at) meta.append(el('time', null, { datetime: at, text: stampText(at) }));
  /* The row carries its own identity and its own numbers. A transcript saved from the DOM is rebuilt
     from these rows (transcriptFromRows in ./chat-render.js), and a row that wore nothing lost the
     minute the answer was given and the tokens it cost. The stamps are written here, once, from the
     message object this row was painted from. */
  const mid = str(obj(message).id);
  if (mid) row.dataset.msgId = mid;
  if (at) row.dataset.at = at;
  /* Phase 4.2: the fold travels with the row, so a transcript rebuilt from the DOM keeps the
     reasoning text and its elapsed time instead of dropping them on the next save. */
  if (thought) {
    row.dataset.thinking = thought;
    row.dataset.thinkingMs = String(num(obj(message).thinkingMs, 0));
  }
  for (const [key, value] of [['tokensOut', 'tokensOut'], ['durationMs', 'durationMs'], ['contextMax', 'contextMax'], ['tokS', 'tokS'], ['ppts', 'ppts']]) {
    const n = num(obj(message)[value], 0);
    if (n > 0) row.dataset[key] = String(n);
  }
  /* AUDIT2-T02: the file edits this answer produced ride on the row, and are painted below after the
     bubble and the meta line are in place. They are rebuilt from the message the host stored, so a chat
     reopened after a restart shows the same cards, in the same order, with the same counts. */
  const edits = Array.isArray(obj(message).edits) ? obj(message).edits : [];
  if (edits.length) row.dataset.edits = JSON.stringify(edits);
  /* The answer's own numbers, on the answer. The host reports tokensOut and durationMs on the frame that
     closes a stream, the UI carries them onto the message, and the host writes the message line back with
     whatever fields it carries - so a chat reloaded from disk prints the same figures it printed live.
     A message with neither number prints nothing extra: no invented speed, no placeholder dash. */
  const tokens = num(obj(message).tokensOut, 0);
  const millis = num(obj(message).durationMs, 0);
  /* Stage 9.11: the footer's speed line, in the shape the person asked for - `87t - 61.4 tok/s` -
     with the prompt speed and the elapsed seconds behind it. A message with no numbers prints
     nothing extra: no invented speed, no placeholder dash. */
  const tokS = num(obj(message).tokS, 0);
  const ppts = num(obj(message).ppts, 0);
  /* Block 5: a stored message that carries its counters but no derived rate - written before the
     speed line existed - recomputes the rate here from the message's OWN two figures, tokens over
     the seconds the turn took. Nothing is invented: both inputs are the message's, and a message
     that carries no duration has no rate to give and prints its tokens alone. */
  const rateTokS = tokS > 0 ? tokS : (tokens > 0 && millis > 0 ? tokens / (millis / 1000) : 0);
  /* Night Stage A: an empty or failed turn never carries a bare "0.0 s". With no tokens out, a
     duration under one second is the residue of a turn that died before it decoded anything - the
     footer stays silent instead of printing the stub. A real duration (one second or more, or tokens
     that actually landed) prints exactly as before. */
  const durationShown = tokens > 0 || millis >= 1000 ? millis : 0;
  if (tokens > 0 || durationShown > 0 || rateTokS > 0) {
    const parts = [];
    if (tokens > 0 && rateTokS > 0) parts.push(`${Math.round(tokens)}t - ${rateTokS.toFixed(1)} tok/s`);
    else if (tokens > 0) parts.push(`${Math.round(tokens)}t`);
    if (ppts > 0) parts.push(`${ppts} ppts`);
    if (durationShown > 0) {
      const seconds = durationShown / 1000;
      parts.push(seconds < 60 ? `${seconds.toFixed(1)} s` : `${Math.floor(seconds / 60)} m ${pad2(Math.round(seconds % 60))} s`);
    }
    meta.append(el('span', 'st-msg__speed', { text: parts.join(' - ') }));
  }
  /* The quote this turn carries: the message it answers, in the window's own compact preview. A
     quote from the summarized zone says so, because the model answering this turn no longer holds
     the words it quotes. The block rides above the bubble and enters through textContent only.
     The row's children are appended first, then the block is inserted above the bubble: a node can
     only be placed against a sibling that is already its child, and the bubble joins the row below. */
  row.append(bubble, meta);
  const quote = obj(obj(message).quote);
  if (str(quote.author) || str(quote.text)) {
    const block = el('div', 'st-msg__quote', { 'data-testid': 'msg-quote' });
    const zone = isSummarized(str(quote.sourceId)) ? ' - from the summarized zone' : '';
    block.append(el('span', 'st-msg__quote-author', { text: `Quoting ${str(quote.author) || 'the message'}${zone}` }));
    block.append(el('span', 'st-msg__quote-text', { text: quotePreview(str(quote.text)) }));
    row.insertBefore(block, bubble);
  }
  /* The turn's activity bar stands ABOVE the bubble: a file edit is a first-class event of the turn,
     and closing the Thinking fold has no power over it because it was never inside that fold. The
     record carries the whole ledger the tool loop wrote - edits, reads, commands, searches - so a
     transcript reloaded from disk paints the same bar the live turn ended with. Every file it lists
     opens the right-side drawer. */
  const activity = arr(obj(message).activity);
  const bar = turnActivityBar(activity, edits, num(obj(message).durationMs, 0));
  if (bar) row.insertBefore(bar, bubble);
  /* The sources this turn really read wear their chips above the bubble, and they ride the row's
     dataset so a transcript rebuilt from the DOM keeps them (withStamps in ./chat-render.js reads
     the same stamp back). */
  const webSources = collectMessageWebSources(message);
  if (webSources.length) {
    row.dataset.webSources = JSON.stringify(webSources);
    const chipRow = webSourceChipRow(webSources);
    if (chipRow) row.insertBefore(chipRow, bubble);
  }
  return row;
}

/* ---- quoting ----------------------------------------------------------------
   One message, its author and the words to quote, staged for the next turn. The chip above the
   composer shows a compact preview; the send spends the quote onto the user message, and the host
   renders the full words - never the reasoning - behind the person's own text. Everything here
   enters the DOM through textContent: a quoted message is data, never markup. */
let quoteDraft = null;

const QUOTE_PREVIEW_CHARS = 160;
const QUOTE_TEXT_CAP = 4000;

/* A selection that lives wholly inside one row is what the person meant; anything else - a stray
   click, a selection spanning two bubbles - falls back to the message's own text. */
function quoteSelectionText(row) {
  const sel = window.getSelection ? window.getSelection() : null;
  if (!sel || sel.isCollapsed || !row) return '';
  if (!sel.anchorNode || !sel.focusNode) return '';
  if (!row.contains(sel.anchorNode) || !row.contains(sel.focusNode)) return '';
  return String(sel.toString());
}

/* The message's own visible text with every reasoning block taken out: the quote carries what the
   person reads, never the plan behind it. */
function visibleTextOf(message) {
  const text = String(str(obj(message).content))
    .replace(/<reasoning>[\s\S]*?<\/reasoning>/gi, '')
    .replace(/<think>[\s\S]*?<\/think>/gi, '');
  return text.trim();
}

function quotePreview(text) {
  const flat = String(text).replace(/\s+/g, ' ').trim();
  return flat.length > QUOTE_PREVIEW_CHARS ? `${flat.slice(0, QUOTE_PREVIEW_CHARS)}...` : flat;
}

/* The current summarize boundary: the newest digest fact this chat carries, and the id of the first
   message the engine still saw when it was written. A quote whose source sits before that id comes
   from the zone the model no longer holds, and the chip and the block both say so. */
function currentDigestFact() {
  const session = activeSession();
  if (!session) return null;
  const messages = messagesOf(session);
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const fact = obj(obj(messages[i]).digest);
    if (num(fact.count, 0) > 0 && str(fact.firstKeptTid)) return fact;
  }
  return null;
}

function isSummarized(sourceId) {
  const fact = currentDigestFact();
  const id = str(sourceId);
  if (!fact || !id) return false;
  const session = activeSession();
  if (!session) return false;
  const messages = messagesOf(session);
  const cutAt = messages.findIndex((m) => str(obj(m).id) === str(fact.firstKeptTid));
  const srcAt = messages.findIndex((m) => str(obj(m).id) === id);
  return cutAt > 0 && srcAt >= 0 && srcAt < cutAt;
}

function paintQuoteChip() {
  const chip = document.querySelector('.quote-chip');
  if (!chip) return;
  if (!quoteDraft) {
    chip.hidden = true;
    chip.replaceChildren();
    return;
  }
  chip.hidden = false;
  const zone = isSummarized(quoteDraft.sourceId) ? ' - from the summarized zone' : '';
  const label = el('span', 'quote-chip__label', { text: `Quoting ${str(quoteDraft.author) || 'the message'}${zone}: ` });
  const preview = el('span', 'quote-chip__text', { text: quotePreview(str(quoteDraft.text)) });
  const clear = el('button', 'quote-chip__clear', { type: 'button', text: 'Cancel quote', 'aria-label': 'Cancel the quote' });
  clear.addEventListener('click', () => { quoteDraft = null; paintQuoteChip(); });
  chip.replaceChildren(label, preview, clear);
}

/* The Quote door on a bubble raises this event; the row carries the message id in its dataset, and
   the staged words come from the selection when one lives inside the row, else from the message. */
function stageQuoteFromRow(row) {
  if (!row) return;
  const mid = str(row.dataset.msgId);
  const session = activeSession();
  if (!session || !mid) return;
  const message = messagesOf(session).find((m) => str(obj(m).id) === mid);
  if (!message) return;
  const role = str(obj(message).role) === 'user' ? 'You' : 'Model';
  const picked = quoteSelectionText(row).trim();
  const full = (picked || visibleTextOf(message)).trim();
  if (!full) return;
  quoteDraft = {
    sourceId: mid,
    role: str(obj(message).role) || 'assistant',
    author: role,
    text: full.slice(0, QUOTE_TEXT_CAP),
  };
  paintQuoteChip();
}

/* The opening plate of an empty chat. It says what this window does and what happens on the first
   send - the engine is raised by the host when a message arrives, so the copy never promises a
   number the host has not reported. It is a plate on the canvas, not a banner: one hairline, one
   translucent surface, no glow. */
function startPlate() {
  const plate = el('div', 'chat-start');
  const title = el('div', 'chat-start__title', { text: 'A new chat opens empty' });
  const lines = el('div', 'chat-start__lines');
  for (const line of [
    'Write a message below. The first send raises the engine on this port and the answer streams into this column.',
    'Attachments and the desktop capture ride on the same send; the Run settings column on the right tunes the answer.',
    'Monitor shows what the engine is doing, Models shows what is loaded, Tasks shows what is queued.',
  ]) {
    lines.append(el('div', 'chat-start__line', { text: line }));
  }
  /* The token usage ledger rides the empty screen. It was dropped by an edit that left the function
     dead behind it - a shipped, styled feature with its own doors is not removed by accident: the call
     stands here, and the ledger keeps reading `GET /api/usage`. */
  plate.append(title, lines, usageBlock());
  return plate;
}

/* Stage 2: the token usage ledger on the empty New Chat screen. One collapsible block: period
   pills, a custom day pair, a model filter and one row per model plus the totals, read back from
   `GET /api/usage`. An empty ledger answers a quiet zero row, never an error and never a spinner,
   and every cell enters the DOM through textContent like the rest of the window. */
function usageBlock() {
  const block = el('div', 'chat-usage', { 'data-testid': 'usage-block' });
  const head = el('div', 'chat-usage__head');
  const toggle = el('button', 'chat-usage__toggle', { type: 'button', 'aria-expanded': 'false', 'data-testid': 'usage-toggle', text: 'Token usage' });
  head.append(toggle);
  const bodyEl = el('div', 'chat-usage__body', { hidden: 'true' });
  const pills = el('div', 'chat-usage__pills');
  const pillButtons = [];
  let period = 'all';
  for (const name of ['Day', 'Week', 'Month', 'Year', 'All']) {
    const pill = el('button', 'chat-usage__pill', { type: 'button', text: name, 'data-testid': `usage-period-${name.toLowerCase()}` });
    pill.addEventListener('click', () => {
      period = name.toLowerCase();
      paintUsage();
    });
    pillButtons.push(pill);
    pills.append(pill);
  }
  const from = el('input', 'unstrata-run__input chat-usage__from', { type: 'text', placeholder: 'from YYYY-MM-DD', 'aria-label': 'Usage from day' });
  const to = el('input', 'unstrata-run__input chat-usage__to', { type: 'text', placeholder: 'to YYYY-MM-DD', 'aria-label': 'Usage to day' });
  const modelSel = el('select', 'unstrata-run__select chat-usage__model', { 'aria-label': 'Usage model filter' });
  modelSel.append(el('option', '', { value: '', text: 'all models' }));
  pills.append(from, to, modelSel);
  const table = el('div', 'chat-usage__table', { 'data-testid': 'usage-table' });
  bodyEl.append(pills, table);
  toggle.addEventListener('click', () => {
    const open = bodyEl.hidden;
    bodyEl.hidden = !open;
    toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    if (open) paintUsage();
  });
  block.append(head, bodyEl);
  function paintUsage() {
    const fromDay = from.value.trim();
    const toDay = to.value.trim();
    const custom = Boolean(fromDay || toDay);
    const queryPeriod = custom ? 'custom' : period;
    for (const pill of pillButtons) pill.classList.toggle('is-on', pill.textContent.toLowerCase() === queryPeriod);
    const query = `period=${queryPeriod}`
      + (modelSel.value ? `&model=${encodeURIComponent(modelSel.value)}` : '')
      + (fromDay ? `&from=${encodeURIComponent(fromDay)}` : '')
      + (toDay ? `&to=${encodeURIComponent(toDay)}` : '');
    void api.get(`/api/usage?${query}`).then((answer) => {
      table.textContent = '';
      const rows = Array.isArray(answer.models) ? answer.models : [];
      const headRow = el('div', 'chat-usage__row chat-usage__row--head');
      for (const label of ['Model', 'Requests', 'Fresh Input', 'KV Cached', 'Generated', 'Total']) {
        headRow.append(el('span', '', { text: label }));
      }
      table.append(headRow);
      for (const row of rows) {
        const line = el('div', 'chat-usage__row');
        for (const value of [
          str(row.model),
          String(row.requests ?? 0),
          String(row.freshInputTokens ?? 0),
          String(row.kvCachedTokens ?? 0),
          String(row.generatedTokens ?? 0),
          String(row.totalTokens ?? 0),
        ]) {
          line.append(el('span', '', { text: value }));
        }
        table.append(line);
      }
      const totals = obj(answer.totals);
      const totalRow = el('div', 'chat-usage__row chat-usage__row--total');
      for (const value of [
        'Total',
        String(totals.requests ?? 0),
        String(totals.freshInputTokens ?? 0),
        String(totals.kvCachedTokens ?? 0),
        String(totals.generatedTokens ?? 0),
        String(totals.totalTokens ?? 0),
      ]) {
        totalRow.append(el('span', '', { text: value }));
      }
      table.append(totalRow);
      if (!rows.length) {
        table.append(el('div', 'chat-usage__empty xs muted', { text: 'No turns recorded yet: the ledger writes one record per completed chat turn.' }));
      }
      const kept = modelSel.value;
      modelSel.textContent = '';
      modelSel.append(el('option', '', { value: '', text: 'all models' }));
      for (const row of rows) modelSel.append(el('option', '', { value: str(row.model), text: str(row.model) }));
      if (kept) modelSel.value = kept;
    });
  }
  from.addEventListener('change', paintUsage);
  to.addEventListener('change', paintUsage);
  modelSel.addEventListener('change', paintUsage);
  return block;
}

function paintTranscript() {
  const host = document.querySelector('.st-messages');
  if (!host) return;
  const session = activeSession();
  /* The shield against the switch flash: a chat whose transcript has not crossed the wire yet keeps
     the column it has. Clearing the feed here painted the empty-chat plate - "A new chat opens
     empty" - for the frames between the click and the host's answer, which is the dark blink and the
     stray caption a person switching chats never asked for. The plate is for a chat that is truly
     empty, and the swap when the body lands is one synchronous pass, so the column changes whole. */
  if (session && !hasSessionBody(session.id)) return;
  host.textContent = '';
  const messages = messagesOf(session);
  if (!messages.length) host.append(startPlate());
  for (const message of messages) {
    /* Phase 9, item 2: an internal frame - the nudge this host wrote to keep its own loop from stalling -
       is part of what the engine saw and stays in the transcript so a reload replays the same bytes, but
       it is not a message the person wrote or received, so it is never painted. */
    if (obj(message).internal === true) continue;
    host.append(messageRow(message));
  }
  /* The user bubbles shrink-wrap to their widest rendered line once the whole transcript is on the
     page - one measurement pass after every row is appended, so no per-row listener or observer is
     ever attached. */
  for (const row of host.querySelectorAll('.st-msg--user')) {
    shrinkWrapUserBubble(row.querySelector('.st-bubble'));
  }
  /* UI Overhaul 4: the carry door follows the transcript - a chat with turns carries, a fresh draft
     has nothing to hand over and keeps the door hidden. */
  updateCarryDoor();
  /* One current summarize boundary: the newest digest fact this chat carries, drawn above the first
     message the engine still saw when it was written. The boundary is anchored to a message id and
     never to an array position, so a delete, a branch or a regenerated reply moves it with the
     transcript instead of stranding it; a fact whose anchor message is gone is not painted rather
     than painted in the wrong place. */
  const fact = currentDigestFact();
  if (fact && num(fact.count, 0) > 0 && str(fact.firstKeptTid)) {
    const anchor = host.querySelector(`.st-msg[data-msg-id="${str(fact.firstKeptTid)}"]`);
    if (anchor) {
      const divider = el('div', 'chat-digest', { role: 'note', 'data-testid': 'chat-digest' });
      divider.append(el('span', 'chat-digest__line', { text: `${num(fact.count, 0)} earlier turns were summarized out of this window's memory.` }));
      const summary = str(fact.summary);
      if (summary) {
        const fold = el('details', 'chat-digest__fold');
        fold.append(el('summary', null, { text: 'What the model kept of them' }));
        fold.append(el('div', 'chat-digest__text', { text: summary }));
        divider.append(fold);
      }
      host.insertBefore(divider, anchor);
    }
  }
  /* The chat's title rides the shared header only while Chat is the open screen; on every other
     screen the header names that screen (paintHeadTitle), and a transcript repaint must not drag the
     chat title back over it. */
  const title = str(obj(session).title) || 'Untitled chat';
  const head = document.querySelector('.main__head__title');
  if (head && document.documentElement.dataset.route === 'chat' && head.textContent !== title) head.textContent = title;
}

/* A format switch repaints the clocks already on screen in place. Nothing is rebuilt, so a row whose
   answer is still arriving keeps its node and its scroll position. */
document.addEventListener('unstrata-timeformat', () => {
  for (const t of document.querySelectorAll('.st-msg__meta time')) {
    const at = t.getAttribute('datetime');
    if (at) t.textContent = stampText(at);
  }
});

/* The user bubble shrink-wraps to its widest rendered line. A block bubble at a percentage cap
   stretches to that cap even when its text is shorter, so a wrapped short message carries a blank
   right-edge gutter; fit-content alone does not shrink a wrapped multi-line box. The widest line is
   therefore measured after render - Range.getClientRects over the bubble's content - and the bubble
   is clamped to that width plus its own horizontal padding and border. The CSS max-width still caps
   it, so a narrow window wraps the bubble as before. This is one read after paint: no listener, no
   observer, nothing to accumulate per message. */
function shrinkWrapUserBubble(bubble) {
  if (!bubble) return;
  try {
    const range = document.createRange();
    range.selectNodeContents(bubble);
    const rects = range.getClientRects();
    let maxW = 0;
    for (let i = 0; i < rects.length; i += 1) {
      if (rects[i].width > maxW) maxW = rects[i].width;
    }
    if (maxW <= 0) return;
    const cs = getComputedStyle(bubble);
    const pad = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.paddingRight) || 0);
    const border = (parseFloat(cs.borderLeftWidth) || 0) + (parseFloat(cs.borderRightWidth) || 0);
    /* The +2px is a safety margin against subpixel re-wrapping: the widest measured line can sit a
       fraction of a pixel under the clamp, and a box a hair too narrow re-wraps its last word onto
       a new line - the gutter this function exists to remove would return. Two pixels never show. */
    bubble.style.width = `${Math.ceil(maxW + pad + border) + 2}px`;
  } catch { /* a bubble that cannot be measured keeps its CSS width */ }
}

function appendRow(message) {
  const host = document.querySelector('.st-messages');
  if (!host) return null;
  const row = messageRow(message);
  /* Only an arriving message fades in. A repaint of the transcript rebuilds every row and must not
     animate them all at once, so the class is written here and nowhere in `messageRow`. */
  row.classList.add('fade-in');
  host.append(row);
  /* The user bubble is measured once it is in the page: its widest rendered line sets its width. */
  if (row.classList.contains('st-msg--user')) shrinkWrapUserBubble(row.querySelector('.st-bubble'));
  const viewport = document.querySelector('.st-chat__scroll');
  /* UI Overhaul 4: the auto-scroll yields to a held view - the smart scroll lock pauses it the
     moment the person scrolls up during a stream, and the pill offers the way back down. */
  if (viewport && !scrollHold) viewport.scrollTop = viewport.scrollHeight;
  return row;
}

/* ---- send --------------------------------------------------------------- */

function modelForRequest() {
  const active = getActiveModelOfRecord();
  if (active.kind === 'external') return active.id || '';
  return active.path || active.id || 'unstrata';
}

function privacySnapshot(session = activeSession()) {
  const composer = attachedContextSnapshot();
  const picked = composerContextSnapshot();
  const messages = messagesOf(session);
  const active = getActiveModelOfRecord();
  const markedLocal = messages.some((message) => obj(message).modelKind === 'local');
  const legacyLocal = messages.length > 0 && !markedLocal
    && messages.every((message) => !obj(message).modelKind) && active.kind === 'local';
  const localHistory = markedLocal || legacyLocal || (session && session.modelKind === 'local' && messages.length > 0);
  return {
    sessionKey: str(store.activeId) || 'draft',
    sessionModel: session ? str(session.model) : '',
    sessionModelKind: session && session.modelKind ? str(session.modelKind) : (legacyLocal ? 'local' : ''),
    localHistory,
    sessionMessages: messages,
    attachments: composer.attachments,
    images: composer.images,
    workspaceRoot: activeWorkspaceRoot,
    attachedWorkspaces: picked.folder ? [picked.folder] : [],
    notes: [...picked.notes, ...pendingPastes.map((paste, index) => `Pasted snippet ${index + 1} (${paste.lines} lines)`)],
    mentions: stagedMentionSnapshot(),
    includeNotes: uiPref('includeNotes', false) === true,
  };
}

function sessionContextFootprint(session = activeSession()) {
  let chars = 0;
  for (const message of messagesOf(session)) {
    const content = obj(message).content;
    chars += typeof content === 'string' ? content.length : JSON.stringify(content || '').length;
  }
  const privacy = privacySnapshot(session);
  for (const item of [...privacy.attachments, ...privacy.images]) chars += Number(item.size) || 0;
  /* A staged note can contribute up to the picker's 1200-character cap; count that cap rather
   * than issuing a read just to price a switch. */
  chars += privacy.notes.length * 1200;
  return Math.round(chars / 4);
}

function requeueSteering(runner, text) {
  if (!runner || !Array.isArray(runner.steeringQueue) || runner.steeringQueue.includes(text)) return;
  runner.steeringQueue.unshift(text);
  paintQueueBar();
}

function dispatchQueued(runner, text) {
  void send(text, { queuedRunner: runner }).then((ok) => { if (ok === false) requeueSteering(runner, text); });
}

async function persist() {
  const session = activeSession();
  if (!session) return;
  const messages = messagesOf(session);
  const title = str(session.title) || 'Untitled chat';
  /* A cut transcript (an edit's Save & Send or a delete set transcriptCut) is the full truth this
     window holds, and it is deliberately shorter than the file on disk: the save declares the cut
     so the host's shrink guard - which exists to stop a still-loading rail from erasing history -
     lets the edited transcript land instead of refusing it. */
  const answer = await saveSession({ id: str(session.id), title, messages, model: str(session.model), replace: transcriptCut !== null ? true : undefined });
  /* The host file is the record. A refused save leaves the transcript this window holds intact and
     says nothing about the disk, so the rail never claims a write that did not happen. */
  if (answer && answer.ok === false) console.warn('[native] session save refused:', answer.error || answer.status);
  else {
    rememberSession(session.id, messages, title, undefined, str(session.model));
    paintChatRail();
  }
}

/* Step 5: close an interrupted assistant message so it reads as a complete turn. The stream hands this
   layer plain answer text only, so a clean turn usually needs no change - but a stream cut at the token
   limit can leave a reasoning block that never closed or a tool-call block that was only half written.
   Closing the open reasoning block and dropping the partial or unexecuted tool-call block is what keeps
   the message a well-formed assistant frame: with strict user/assistant alternation (the `--jinja`
   contract), a half-open block in the history is a prompt the engine refuses rather than a turn that
   ends. */
function normalizeInterruptedAssistant(message) {
  if (!message || str(message.role) !== 'assistant') return;
  const content = String(message.content || '');
  let text = content;
  /* A reasoning block that opened but never closed is left dangling in the middle of the answer; close
     it so the next frame the engine reads starts on a clean boundary. */
  const openReasoning = text.match(/<reasoning[\s\S]*?$/);
  if (openReasoning && !/<\/reasoning>/.test(text)) {
    text = text.replace(openReasoning[0], `${openReasoning[0]}</reasoning>`);
  }
  /* A tool-call block that was still being written (or never executed) sits at the end of the answer:
     it is not a call the model meant, so strip it rather than let it read as a command that ran. Only a
     trailing block is touched - a call that already ran earlier in the answer keeps its text. */
  text = text.replace(/<tool_call[\s\S]*$/i, '');
  text = text.replace(/\s+$/, '');
  message.content = text;
}

/* Step 5: interrupt the active stream for a live send. Abort the runner and the wire, wait until the
   tool batch in flight has drained and the turn is closed, normalize the interrupted assistant message,
   then return so the caller can dispatch the new message on a clean turn. */
async function interruptForLive() {
  stopStream();
  /* The original send() clears `store.streaming` in its finally block once the abort lands; wait for it
     and for the tool batch to drain before the next turn starts, so the new message never races the
     interrupted one. Bounded so a stuck stream cannot hold the composer forever. */
  const deadline = Date.now() + 10000;
  while (store.streaming || toolCallsInFlight > 0) {
    if (Date.now() > deadline) break;
    await new Promise((resolve) => { setTimeout(resolve, 100); });
  }
  const session = activeSession();
  if (session) {
    const messages = messagesOf(session);
    const last = messages[messages.length - 1];
    normalizeInterruptedAssistant(last);
  }
}

/* ---- Stage 5A: the send refusal notice -------------------------------------
   A send the host refused before any content moved - no engine installed, no model loaded - shows
   this notice above the composer instead of an empty assistant bubble. It carries the one repair
   that fits: "Open Models" on every refusal, "Install Engine" on a missing engine. The notice is a
   plain status plate in the composer's own style; it holds until the next send replaces it, because
   a refusal the person has not acted on yet must not fade away unread. */
let sendNoticeEl = null;
/* UI Overhaul 2: the watch that dismisses the notice the moment the weights turn resident - whether
   the notice's own Load Model button brought them in or the Models screen did. One timer, owned by
   the notice's own life: it dies with the notice and never outlives it. */
let noticeDismissWatch = 0;

function clearSendRefusalNotice() {
  if (noticeDismissWatch) { clearInterval(noticeDismissWatch); noticeDismissWatch = 0; }
  if (sendNoticeEl) {
    sendNoticeEl.remove();
    sendNoticeEl = null;
  }
}

/* UI Overhaul 2: the notice's own Load Model door. It drives the one weights handler of the app
   (./src/inspector.js loadWeights), which raises the service when it has to and reports the host's
   own reason on failure - the button can never silently do nothing. While it runs the button reads
   Loading and the notice's line names the phase; the moment the weights are resident the notice
   dismisses itself, because the refusal it carried is repaired. */
async function loadModelFromNotice(btn) {
  btn.disabled = true;
  btn.textContent = 'Loading model...';
  const line = sendNoticeEl && sendNoticeEl.querySelector('.unstrata-send-notice__line');
  if (line) line.textContent = 'Loading model... the host is bringing the selected weights into memory.';
  await loadWeights().catch(() => {});
  if (weightsLoaded === true) {
    clearSendRefusalNotice();
    return;
  }
  btn.disabled = false;
  btn.textContent = 'Load failed - retry';
  if (line) line.textContent = 'The host did not load the model. Open the Models screen for the full census, or retry.';
}

async function installEngineFromNotice(btn) {
  btn.disabled = true;
  btn.textContent = 'Installing...';
  /* The install POST carries the request, and the host keeps running it even if this window's
     eight-second watchdog cuts the response - a several-hundred-megabyte llama.cpp archive never
     fits inside one. The outcome is therefore read from the host's own doors (the install progress
     and the channel census) on a poll, not from this promise, so the button tells the truth about
     an install that outlives its request. */
  const failInstall = (message) => {
    btn.disabled = false;
    btn.textContent = 'Install failed - retry';
    const line = sendNoticeEl && sendNoticeEl.querySelector('.unstrata-send-notice__line');
    if (line) line.textContent = message;
  };
  api.post('/api/tools/bootstrap', { tool: 'llama-server' }).then((answer) => {
    if (!answer || answer.ok !== true) failInstall(`The install was not started: ${answer?.error || answer?.note || 'the host refused this change.'}`);
  }).catch((err) => failInstall(`The install was not started: ${String(err && err.message ? err.message : err)}`));
  const deadline = Date.now() + 20 * 60 * 1000;
  const noticeLine = () => {
    const note = sendNoticeEl && sendNoticeEl.querySelector('.unstrata-send-notice__line');
    return note || null;
  };
  const mb = (bytes) => (Number(bytes) / (1024 * 1024)).toFixed(1);
  const poll = async () => {
    // The notice is gone because the person started another turn: the poll ends with it.
    if (!sendNoticeEl) return;
    const progress = obj(obj(await api.get('/api/engine/updater/progress').catch(() => null)).progress);
    const phase = str(progress.phase);
    const pct = Number(progress.percent);
    const total = Number(progress.total);
    if (phase === 'downloading' && Number.isFinite(pct) && total > 0) {
      btn.textContent = `Downloading ${mb(progress.received)} / ${mb(total)} MB - ${Math.round(pct)}%`;
    } else if (phase === 'downloading') {
      btn.textContent = 'Downloading...';
    } else if (phase === 'extracting') {
      btn.textContent = 'Extracting...';
    } else if (phase === 'resolving') {
      btn.textContent = 'Resolving release...';
    }
    if (phase === 'failed') {
      btn.textContent = 'Install failed - retry';
      btn.disabled = false;
      const line = noticeLine();
      if (line) line.textContent = str(progress.error) || 'the install failed on the host';
      return;
    }
    const census = obj(await api.get('/api/engine/channels').catch(() => null));
    const installed = arr(census.channels).some((c) => obj(c).installed === true);
    if (installed) {
      btn.textContent = 'Engine installed';
      const line = noticeLine();
      if (line) line.textContent = 'The engine is installed. Load a model on the Models screen, then send your message again.';
      return;
    }
    if (Date.now() < deadline) {
      setTimeout(() => void poll(), 500);
    } else {
      btn.textContent = 'Install timed out - retry';
      btn.disabled = false;
    }
  };
  setTimeout(() => void poll(), 500);
}

function showSendRefusalNotice(refusal) {
  clearSendRefusalNotice();
  const host = document.querySelector('.composerwrap')
    || document.querySelector('.composer')
    || document.querySelector('.chatcol');
  if (!host) return;
  const code = str(obj(refusal).code);
  const isEngine = code === 'engine_missing';
  const isModel = code === 'model_missing';
  const note = el('div', 'unstrata-composer-note unstrata-send-notice', { role: 'status' });
  const hostSentence = str(obj(refusal).error);
  const hostReason = str(obj(refusal).message);
  const capFirst = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : '');
  note.append(el('div', 'unstrata-send-notice__line xs', {
    text: isEngine
      ? 'The engine is not installed on this machine, so the message could not run. Install llama.cpp, or open the Models screen to pick a model first.'
      : isModel
        ? 'No model is loaded, so the message could not run. Open the Models screen and press Load beside a local GGUF file.'
        : hostSentence
          ? `${capFirst(hostSentence)} - the host named the reason below.`
          : hostReason
            ? 'The message could not run - the host named the reason below.'
            : 'The message could not run, and the host named no reason.',
  }));
  if (str(obj(refusal).message)) {
    note.append(el('div', 'unstrata-send-notice__why xs muted', { text: str(obj(refusal).message) }));
  }
  const actions = el('div', 'unstrata-send-notice__actions');
  /* UI Overhaul 2: the one-click repair first. With the engine installed, the refusal is almost
     always "no weights resident", and the fix is one press: load the selected model here, and the
     notice dismisses itself the moment the weights turn resident. A refusal the two codes do not
     name - a refused memory gate, a spawn error - gets no Load door: loading cannot repair it, and
     the host's own sentence below is the guidance. */
  if (isModel) {
    const load = el('button', 'st-btn st-btn--primary xs', { type: 'button', text: 'Load Model' });
    load.addEventListener('click', () => void loadModelFromNotice(load));
    actions.append(load);
  }
  const openModels = el('button', 'st-btn xs', { type: 'button', text: 'Open Models' });
  openModels.addEventListener('click', () => {
    clearSendRefusalNotice();
    window.location.hash = '#/models';
  });
  actions.append(openModels);
  if (isEngine) {
    const install = el('button', 'st-btn st-btn--primary xs', { type: 'button', text: 'Install Engine' });
    install.addEventListener('click', () => void installEngineFromNotice(install));
    actions.append(install);
    /* The label names the build this machine wants: the host's channel census answers whether CUDA is
       available and which channel the router would pick, so the button reads "Install llama.cpp
       (CUDA)" on a CUDA machine instead of a generic word. */
    api.get('/api/engine/channels').then((data) => {
      const census = obj(data);
      if (census.cudaAvailable === true) install.textContent = 'Install llama.cpp (CUDA)';
      else if (str(census.defaultChannel)) install.textContent = `Install llama.cpp (${str(census.defaultChannel)})`;
    }).catch(() => {});
  }
  note.append(actions);
  note.dataset.show = 'true';
  host.prepend(note);
  sendNoticeEl = note;
  /* UI Overhaul 2: auto-dismiss - the moment the weights turn resident, whether through this
     notice's own button or through the Models screen, the refusal is repaired and the notice steps
     aside without a second send. */
  noticeDismissWatch = setInterval(() => {
    if (!sendNoticeEl) { clearInterval(noticeDismissWatch); noticeDismissWatch = 0; return; }
    if (weightsLoaded === true) clearSendRefusalNotice();
  }, 1500);
}

/* The target a tool call points at, for the ledger's detail line: the first named path, command, query
   or url the arguments carry. Pure data out of the arguments, never a guess at a file that is not there. */
function toolTargetOf(call) {
  const args = obj(call && call.args);
  return str(args.path || args.file || args.file_path || args.command || args.query || args.url || args.pattern);
}

/* Read one continuation stream: its content joins the answer, and it may announce the next round of tool
   calls. The shape is the same OpenAI delta the first stream carries - content deltas, tool_calls fragmented
   by index, a finish reason - so the accumulator here mirrors the one in send(). Returns the content and the
   calls the stream announced; an aborted controller ends the read at once, which is what makes Stop cut a
   cold tool round the moment it is pressed. */
async function readContinuationStream(res, controller) {
  let content = "";
  // A tool round can think before it answers: the reasoning this stream carries joins the turn's
  // thought so the fold and the stored message keep the whole reasoning, not only the first round's.
  let reasoning = "";
  const acc = new Map();
  if (!res || !res.ok || !res.body) return { content, toolCalls: [], reasoning };
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    if (controller && controller.signal.aborted) break;
    const chunk = await reader.read();
    if (chunk.done) break;
    buffer += decoder.decode(chunk.value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
      const body = line.startsWith("data:") ? line.slice(5).trim() : line.trim();
      if (!body || body === "[DONE]") continue;
      let frame = null;
      try { frame = JSON.parse(body); } catch { continue; }
      consumeTurnStatusFrame(frame);
      /* The entropy watchdog proved a degenerate loop and cut the upstream: the reason and the
         retry's penalty ride on loopCut, the person gets a clear notice instead of a bare stopped
         badge, and the next request carries the gentle frequency penalty. The done-with-stopped
         frame that follows still ends the turn exactly as a cut does. */
      if (frame && str(obj(frame).type) === 'loop_detected') {
        const why = str(obj(frame).reason) || 'the model fell into a repeated loop';
        const retry = obj(frame.retry);
        loopCut = { reason: why, penalty: num(retry.frequency_penalty, 0) };
        flashComposerNote(`Entropy watchdog: ${why}; the stream was cut. The next ask carries a gentle frequency penalty.`);
        continue;
      }
      /* The host's cut frame ends the turn here too: abort the wire and the runner so the tool
         loop's own check stops the next round, and wear the stopped state on the turn the
         continuation belongs to. */
      if (frame && (frame.stop === true || (frame.type === 'done' && frame.stopped === true))) {
        abortRun(str(store.activeId) || 'current', 'stopped by the person');
        markStoppedTurn(loopCut ? { badge: 'stopped - repeated loop', reason: loopCut.reason } : null);
        if (controller) controller.abort();
        break;
      }
      const choice0 = frame && frame.choices && frame.choices[0] ? frame.choices[0] : null;
      const announced = (choice0 && choice0.delta && choice0.delta.tool_calls)
        || (choice0 && choice0.tool_calls)
        || frame.tool_calls;
      if (Array.isArray(announced)) {
        for (const call of announced) {
          const slot = num(obj(call).index, 0);
          const fn = obj(obj(call).function);
          const callName = str(obj(call).name || fn.name);
          const prev = acc.get(slot) || { name: "", args: "" };
          if (callName) prev.name = callName;
          prev.args += str(fn.arguments ?? obj(call).arguments);
          acc.set(slot, prev);
        }
      }
      const delta = str(choice0 && choice0.delta ? choice0.delta.content : "");
      if (delta) content += delta;
      /* The reasoning half, read with the same shapes the main send reader reads: a top-level
         `reasoning` word, or the OpenAI `reasoning_content` on the delta. Without it a continuation
         round that thinks produced text no surface ever showed. */
      const think = str(obj(frame).reasoning)
        || str(choice0 && choice0.delta ? choice0.delta.reasoning_content : "");
      if (think) reasoning += think;
    }
  }
  const toolCalls = Array.from(acc.values())
    .filter((c) => c.name)
    .map((c) => { let args = {}; try { args = JSON.parse(c.args || "{}") || {}; } catch { args = {}; } return { name: c.name, args }; });
  return { content, toolCalls, reasoning };
}

/* A deterministic, zero-cost chat title from the opening draft. It is never a background LLM call:
   the engine is a single slot (-np 1), and a second request fired to name the chat would evict the
   conversation's own KV checkpoint before the first answer had even landed. The title names the ask
   with the mention the person typed and the concise opening phrase, so the rail reads a real name
   for free - 0 ms, no token, no eviction. */
function deriveChatTitle(draft) {
  const text = String(draft || '').replace(/\s+/g, ' ').trim();
  if (!text) return 'Untitled chat';
  /* An @mention at the head names the subject of the ask: lead with the mentioned file or word. */
  const mention = /^@(\S{1,32})/.exec(text);
  const lead = mention ? mention[0] : '';
  const body = (lead ? text.slice(lead.length) : text).trim();
  /* The concise opening phrase: cap on a word boundary so the rail reads one clean line. */
  let phrase = body;
  if (phrase.length > 56) phrase = phrase.slice(0, 56).replace(/\s+\S*$/, '');
  const title = lead ? `${lead} ${phrase}`.trim() : phrase;
  return (title || 'Untitled chat').trim();
}

async function send(text, options = {}) {
  /* UI Overhaul 4: a collapsed paste rides the message it was pasted into. The chips above the pill
     hold the words until this send spends them, so a thirty-line paste never floods the pill and
     never leaves the message: one chip, one block, one turn. */
  if (isSwitchInFlight()) await waitForSwitchIdle();
  const queuedText = options.queuedRunner ? String(text || '').trim() : '';
  if (options.queuedRunner) {
    const runner = options.queuedRunner;
    if (!runner || !Array.isArray(runner.steeringQueue) || runner.steeringQueue[0] !== queuedText) return null;
  }
  if (pendingPastes.length) {
    const blocks = pendingPastes.map((paste) => `Pasted snippet (${paste.lines} lines):\n${paste.text}`).join('\n\n');
    text = `${blocks}\n\n${String(text || '')}`;
  }
  const draft = String(text || '').trim();
  if (!draft) return false;
  const contextIssue = maxTokensContextIssue(readInspector());
  if (contextIssue) {
    flashComposerNote(contextIssue);
    return false;
  }
  /* UA09 send-time net: this runs before uploads, transcript mutation, queueing, or any API send.
   * The same guard is reached by direct sends and by queued follow-ups through send(next). */
  const privacy = privacySnapshot();
  const privacyDecision = await chatPrivacyGuard.authorize({
    sessionKey: str(store.activeId) || 'draft',
    target: getActiveModelOfRecord(),
    snapshot: privacy,
  });
  if (!privacyDecision.allowed) {
    flashComposerNote('Send cancelled: local context was not approved for the external target. Nothing was sent or saved.');
    return false;
  }
  if (pendingPastes.length) {
    pendingPastes.length = 0;
    paintPasteStrip();
  }
  /* A queued turn keeps its place in the runner until every guard has passed.  If a transaction
   * stopped/cleared the queue while confirmation was open, return null and never dispatch it. */
  if (options.queuedRunner) {
    if (isSwitchInFlight()) await waitForSwitchIdle();
    const runner = options.queuedRunner;
    if (!runner || !Array.isArray(runner.steeringQueue) || runner.steeringQueue[0] !== queuedText) return null;
    takeNextSteering(runner);
    paintQueueBar();
  }
  /* Stage 5A: a refusal notice belongs to the turn that raised it. The next send replaces it, whether
     that turn succeeds or fails again. */
  clearSendRefusalNotice();
  /* Step 5: what a send does while an answer is still streaming, per the "While an answer is being
     written" choice. `wait` blocks it until the turn ends, `after` queues it and sends it when the turn
     completes, `live` interrupts the stream and sends immediately. The default (`after`) is the shipped
     behaviour: words typed while this chat is running are steering, not a second turn - they go on the
     queue for this chat and reach the model as a user frame immediately before its next inference call;
     the tool batch in flight is never interrupted, and the draft is spent either way so the field does
     not look unsent. */
  if (store.streaming) {
    const mode = whileWriting;
    if (mode === 'wait') {
      /* Block: the draft stays in the field and is not dispatched, so the person can edit or resend it
         once the answer has finished. */
      flashComposerNote('Blocked: the answer is still streaming. Send again after it finishes.');
      return false;
    }
    if (mode === 'live') {
      /* Interrupt the stream, wait for it to drain, normalize the interrupted answer, then fall through
         to the normal send path below - `store.streaming` is false by then, so this is a fresh turn, not
         a recursion. */
      await interruptForLive();
    } else {
      const running = str(store.activeId) || 'current';
      const waiting = queueSteering(running, draft);
      const field = document.querySelector('.st-composer textarea');
      if (field) {
        field.value = '';
        field.dispatchEvent(new Event('input', { bubbles: true }));
      }
      flashComposerNote(`Queued for this chat: ${waiting} message${waiting === 1 ? '' : 's'} reach${waiting === 1 ? 'es' : ''} the model before its next step${isRunning(running) ? ' of the running task' : ''}.`);
      /* UI Overhaul 4: the queue bar names what waits above the pill while the turn runs. */
      paintQueueBar();
      return true;
    }
  }
  /* A staged hand-off that has not landed yet would be a path to a file the host never wrote, so the
     turn waits for the uploads it owns before it reads the draft. */
  await uploadsFinished();

  let session = activeSession();
  if (!session) {
    const id = `s${Date.now().toString(36)}`;
    store.activeId = id;
    chatPrivacyGuard.remap('draft', id);
    void writeUiPref('sessionOpen', id);
    session = { id, title: deriveChatTitle(draft), updatedAt: '', messages: sessionBody(id) };
  }
  const target = getActiveModelOfRecord();
  const requestModel = modelForRequest();
  const recordedModel = target.kind === 'external' ? (target.id || 'provider-default') : (target.path || target.id || 'unstrata');
  const user = {
    id: `u${Date.now().toString(36)}`, role: 'user', content: draft, at: new Date().toISOString(),
    modelKind: target.kind, model: recordedModel,
    attachments: privacy.attachments, images: privacy.images, notes: privacy.notes, mentions: privacy.mentions,
  };
  /* A staged quote rides onto the message: the block above the bubble and the words the host renders
     for the model are both spent here, and the chip goes dark with them. */
  if (quoteDraft) {
    user.quote = {
      sourceId: str(quoteDraft.sourceId),
      role: str(quoteDraft.role),
      author: str(quoteDraft.author),
      text: str(quoteDraft.text),
    };
    quoteDraft = null;
    paintQuoteChip();
  }
  session.messages.push(user);
  session.updatedAt = user.at;
  /* The header row the rail reads is the one this window just wrote: the count and the stamp follow the
     body in memory, and the file itself lands when the turn is over. */
  rememberSession(session.id, session.messages, str(session.title) || deriveChatTitle(draft), undefined, str(session.model));
  paintChatRail();
  appendRow(user);
  /* HOTFIX: the carry door rides the transcript paint, but a send grows the transcript through
     appendRow and never repaints it whole - so after the first live turn the door stayed hidden
     while the chat plainly held turns. The door follows the message count at the moment the count
     changes: one call here, and the full paint covers every other transition. */
  updateCarryDoor();
  /* One assistant message, one id, from the moment its row appears to the moment it is stored. The old
     code appended an empty row under one id and pushed a fresh object under another when the turn
     closed, so nothing tied the answer's numbers to the row that showed them - and the host's closing
     frame, which reports tokensOut and durationMs for exactly this answer, had no message to land on. */
  const assistant = { id: `a${Date.now().toString(36)}`, role: 'assistant', content: '', at: new Date().toISOString(), modelKind: target.kind, model: recordedModel };
  const row = appendRow(assistant);
  const bubble = row ? row.querySelector('.st-bubble') : null;
  /* The live turn paints through the word-fade contract instead of repainting the whole bubble on every
     delta; see createStreamPainter. A finished turn is still one clean renderMarkdown in the finally. */
  const painter = bubble ? createStreamPainter(bubble) : null;
  /* The draft is spent the moment the turn is on the wire: leaving it in the field made the same
     message look unsent, and Send re-armed for a duplicate. It comes back only if the turn failed. */
  const field = document.querySelector('.st-composer textarea');
  if (field) {
    field.value = '';
    field.dispatchEvent(new Event('input', { bubbles: true }));
  }

  const inspector = readInspector();
  const system = str(inspector.system).trim();
  /* The id rides the wire copy in `tid` and nothing else: the host's compaction anchors its digest
     to it, and the window reads that anchor back to paint the summarize boundary on the right
     message. The stored session keeps the id where it always was; the wire only repeats it. */
  const history = messagesOf(session).map((m) => ({ role: str(obj(m).role), content: str(obj(m).content), tid: str(obj(m).id) }));
  /* A picked Workspace Folder or Note rides THIS turn's user frame and nowhere else. The block is added
     to the wire copy after the words the person typed, so the session file keeps the plain question, and
     it is added BELOW the system prefix, which this layer never writes - the prefix the engine keyed its
     KV cache on stays byte-identical from turn to turn, and the context costs a recomputed suffix rather
     than a rebuilt prompt. */
  const contextBlock = await composerContextBlock();
  if (contextBlock && history.length) {
    const last = obj(history[history.length - 1]);
    history[history.length - 1] = { ...last, content: `${str(last.content)}\n\n${contextBlock}` };
  }
  /* A picture rides this turn only. The stored session keeps the words, so the rail and the file stay
     readable; the wire copy of the last user frame gets parts, which is the shape the vision bridge
     reads before the engine embeds the image. */
  const parts = imageParts();
  if (parts.length && history.length) {
    const last = obj(history[history.length - 1]);
    history[history.length - 1] = { ...last, content: [{ type: 'text', text: str(last.content) }, ...parts] };
  }
  /* The quote travels as a field the host renders and defangs; the stored message keeps the
     metadata for the screen, the wire keeps the words for the model. */
  if (user.quote && history.length) {
    const last = obj(history[history.length - 1]);
    history[history.length - 1] = { ...last, quote: { role: str(obj(user.quote).role) || 'assistant', text: str(obj(user.quote).text) } };
  }
  const payload = {
    model: requestModel,
    /* The session key rides the ask so the host keys this stream's cut ticket to this chat: a
       per-session Stop cuts this stream alone, a global Stop still cuts everything. Same field
       name the stop door already sends. */
    sessionId: str(session.id),
    /* The clock rides the wire copy only. `stampedWire` puts one line on the last user frame and never
       stamps a turn twice; the session file keeps the unstamped words. */
    messages: stampedWire({ messages: system ? [{ role: 'system', content: system }, ...history] : history }).messages,
    ...chatSettingsEnvelope(inspector),
    stream: true,
  };

  if (target.kind === 'external' && !requestModel) delete payload.model;
  /* Entropy watchdog retry: the cut that ended the previous turn carried a gentle frequency
     penalty, and this ask spends it once so the sampler cannot fall into the same loop. */
  if (loopCut) {
    if (loopCut.penalty > 0) payload.frequency_penalty = loopCut.penalty;
    loopCut = null;
  }

  store.streaming = true;
  /* ./src/core.js arms an eight-second stall watchdog on the Send click and stands it down only when
     frames were seen. This layer owns the wire now, so it reports the frames itself; without this a
     healthy answer was also reported as a timeout, the draft was restored and a plate was painted. */
  setStreamLive(true);
  setFramesSeen(0);
  const button = document.querySelector('.st-composer .st-btn--primary');
  if (button) { button.textContent = 'Stop'; button.dataset.stop = 'true'; button.disabled = false; }

  const controller = new AbortController();
  store.controller = controller;
  beginTurnStatus(() => stopStream());
  let answer = '';
  /* Stage 5A: the empty-turn guard. `preStreamError` holds the first error frame that arrived before
     any content, and `sawContent` says whether the answer ever started. A refusal the host coded
     (engine_missing, model_missing) with no content behind it is a fact about the machine, not an
     answer: the finally block drops the empty bubble for the action notice instead of storing it. */
  let preStreamError = null;
  let sawContent = false;
  /* The host's own numbers for this answer, read off the frame that closes the stream. A stream that
     never sends a closing frame is timed by the wall clock of this turn instead, and its tokens are
     left out rather than guessed. */
  const turnOpenedAt = Date.now();
  let tokensOut = 0;
  let durationMs = 0;
  /* Stage 9.11: the engine's own speed counters for this turn, read off the closing frame's
     timings block, and the throttle for the live estimate the head strip paints mid-stream. */
  let timingsTokS = 0;
  let timingsPpts = 0;
  let lastLivePaintAt = 0;
  /* Block 2: the decode-phase frame counters. The live rate counts frames from the FIRST frame over
     the seconds since the first frame, so the cold prefill wait sits outside the window by
     construction - the old characters-over-turn-seconds guess read a healthy slow prefill as 0.2
     tok/s no matter how fast the decode ran. */
  let decodeStartedAt = 0;
  let decodeFrames = 0;
  let lastCaptionPaintAt = 0;
  let contextMax = 0;
  /* AUDIT2-T02: the file edits this turn's tool traffic produced, kept as plain data so the card can
     travel with the message. The host's write door answers a successful edit with the diff it applied
     and the counts it cost, so the card shows the change that really landed on disk - and because the
     numbers sit on the message, a chat reopened from disk paints the same cards without reading a file. */
  const edits = [];
  /* The tool calls this stream announced, accumulated by index the way the OpenAI wire fragments them:
     a call name rides one chunk and its arguments arrive across several, so each index collects a
     name and a growing argument string until the stream closes. The loop below runs what this holds -
     the native send owns its own tool traffic now, because the fence captureStream only ever saw the
     requests that went through the window.fetch wrapper, and this layer sends through nativeFetch. */
  const toolCallAcc = new Map();
  /* The activity ledger: every tool call this turn really ran, classified, plus every write the host
     answered with a diff. The bar is painted from it at turn close and rides on the message, so a chat
     reopened from disk counts the same actions. */
  const turnActions = [];
  const turnEdits = [];
  /* The tool exchange trace: name, arguments and a bounded result per call, so the
     continuation turn is persisted on the assistant message and a reload can show what ran. */
  const toolTrace = [];
  /* The web sources this turn really read, captured before any result is truncated. They ride the
     message beside the trace, so the chip row survives a cold restart. */
  const turnSources = [];
  const turnSourcesSeen = new Set();
  /* Phase 4.2: the reasoning half of the stream. `--jinja` servers emit it as `reasoning_content`
     on the delta (or as `reasoning` on the frame), the same three shapes ./chat-render.js reads
     for the tool loop. The first thinking frame opens the fold, every frame after it appends to
     the body, and the close stamps the elapsed seconds on the message. */
  let thought = '';
  let thinkingOpenedAt = 0;
  /* The moment the first answer token settled the fold: the reasoning the person watched ends here,
     not at the end of the whole stream. The settled caption and the stored figure both read this, so
     a reopened transcript shows the seconds the fold actually showed instead of the wall clock grown
     by every answer token that followed. Zero while no answer has landed yet. */
  let thinkingClosedAt = 0;
  let fold = null;
  let foldBody = null;
  let foldCollapse = null;
  const ensureThinkingFold = () => {
    if (fold || !bubble) return;
    fold = thinkingFold('', 0);
    foldBody = fold.querySelector('.unstrata-answer__thinking-body');
    foldCollapse = fold.querySelector('.unstrata-answer__thinking-fold');
    bubble.insertBefore(fold, bubble.firstChild);
    /* Block 2: the fold streams OPEN while the engine reasons. A fold that stays closed hides the
       very thing the person asked to watch - the reasoning arrives and nothing moves on screen.
       UI Overhaul 1: the open window is a bounded live preview (about six rows, see the data-live
       rule in components.css) that follows the newest thought, and the first answer token settles
       the block into a clean one-line pill; the head's own click still toggles the full reasoning
       with its bounded internal scroll. Block 4: the open flag belongs to the INNER collapse
       element - `.st-collapse[data-open="true"]` is the rule the sheet expands, and `thinkingFold`
       returns the wrapper that holds the head and the collapse. Setting the flag on the wrapper
       left the body folded shut while the reasoning streamed, so the live fold never opened at
       all; the head's own click toggles the inner node, and this now agrees with it. */
    if (foldCollapse) { foldCollapse.dataset.open = 'true'; foldCollapse.dataset.live = 'true'; }
    fold.dataset.open = 'true';
    // The mark says this fold belongs to the stream that is open right now, so the sheet can breathe
    // a monochrome pulse on its head while reasoning arrives. ./src/state.js clears every mark when
    // the stream closes, so a settled answer never keeps breathing.
    fold.dataset.streamLiveMark = 'true';
    const head = fold.querySelector('.unstrata-answer__thinking-head');
    if (head) head.setAttribute('aria-expanded', 'true');
  };
  /* Only the actual dispatch records Session Last-Used Model; viewing or a cancelled turn cannot
   * silently rewrite the historical session.model metadata. */
  session.model = recordedModel;
  session.modelKind = target.kind;
  recordSessionModel(session.id, recordedModel, target.kind);
  paintComposerModel();
  try {
    const res = await authorizedFetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (!res || !res.ok) {
      /* HOTFIX: a refused send is never a bare status code. The host codes its refusals
         ({ type: error, code, message, ... }); the body is read here so the notice carries the
         host's own sentence - "no model is selected", "the engine could not be raised because..." -
         instead of "the host answered 502". A coded refusal (engine_missing, model_missing,
         engine_failed) becomes a pre-stream refusal, so the finally block drops the empty bubble and
         offers the repair door; anything else keeps the honest sentence in the bubble. */
      let reason = '';
      let code = '';
      try {
        const text = await res.text();
        let frame = null;
        try { frame = JSON.parse(text); } catch { frame = null; }
        if (frame && typeof frame === 'object') {
          const raw = frame.error;
          code = String(frame.code || '');
          const nested = raw && typeof raw === 'object' ? raw : null;
          reason = String(frame.message || (nested ? nested.message : '') || (typeof raw === 'string' ? raw : ''));
        }
      } catch { /* an unreadable body keeps the bare status below */ }
      if (res.status >= 400 && res.status < 500 && code) {
        preStreamError = { code, message: reason, error: reason || `the host answered ${res.status}` };
        throw new Error(reason || `the host answered ${res.status}`);
      }
      throw new Error(reason || (res ? `the host answered ${res.status}` : 'the host is not answering'));
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const chunk = await reader.read();
      if (chunk.done) break;
      buffer += decoder.decode(chunk.value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      for (const line of lines) {
        /* An SSE comment line (a leading colon) is a keep-alive, not a frame: while the engine is
           cold the host holds the socket open with them (": waiting for 8080") while the port binds
           and the weights load. They are proof the stream is live and the host is actively waiting,
           so the stall watch counts each one as an arrival - a legitimate cold load that runs past
           the default window is then never mistaken for a dead turn and falsely cut. Mid-stream
           answers carry no comment lines, so mid-generation stall detection is untouched, and the
           Stop tile still cuts a turn the instant it is pressed. */
        if (line.startsWith(':')) {
          stallFrame(false);
          continue;
        }
        /* The host writes each closing fact twice on purpose: a bare bundle line for the frame's
           streamPost readers and a `data:` SSE line for OpenAI-style readers. This parser took only
           the `data:` lines, so the closing done frame - the one carrying tokensOut, durationMs,
           contextMax and the engine's timings block - never reached it, and the footer and the head
           strip had no engine counters to print. The bare line is accepted here exactly the way
           ./chat-render.js `take` has always accepted it; the typed frames carry no text this
           reader acts on, so nothing is counted twice. */
        const body = line.startsWith('data:') ? line.slice(5).trim() : line.trim();
        if (!body || body === '[DONE]') continue;
        let frame = null;
        try { frame = JSON.parse(body); } catch { continue; }
        consumeTurnStatusFrame(frame);
        /* The host's cut frame - the StreamedBody stop marker, or the FrameBody done carrying the
           stopped flag - says this turn was cut somewhere this window did not cut it (the stall
           watch posts /api/chat/stop without touching this controller). Treat it exactly like the
           Stop tile: abort the wire and the runner so a pending tool round never runs on, and wear
           the stopped state. A completed turn's done frame never carries the stopped flag, so this
           can only fire on a real cut. */
        /* The entropy watchdog proved a degenerate loop and cut the upstream: the reason and the
           retry's penalty ride on loopCut, the person gets a clear notice instead of a bare stopped
           badge, and the next request carries the gentle frequency penalty. The done-with-stopped
           frame that follows still ends the turn exactly as a cut does. */
        if (str(obj(frame).type) === 'loop_detected') {
          const why = str(obj(frame).reason) || 'the model fell into a repeated loop';
          const retry = obj(frame.retry);
          loopCut = { reason: why, penalty: num(retry.frequency_penalty, 0) };
          flashComposerNote(`Entropy watchdog: ${why}; the stream was cut. The next ask carries a gentle frequency penalty.`);
          continue;
        }
        if (frame.stop === true || (str(obj(frame).type) === 'done' && obj(frame).stopped === true)) {
          abortRun(str(store.activeId) || 'current', 'stopped by the person');
          markStoppedTurn(loopCut ? { badge: 'stopped - repeated loop', reason: loopCut.reason } : null);
          if (store.controller) store.controller.abort();
          break;
        }
        /* Stage 5A: a refusal that arrives before any content is a fact about the machine, not an
           answer. The frame carries a structured code (engine_missing, model_missing); it is captured
           here, and the finally block acts on it once the stream is over. An error frame that arrives
           after content started is a different story: the partial answer stays and this layer says
           nothing more about it. */
        if (!sawContent && str(obj(frame).type) === 'error' && !preStreamError) {
          /* The host codes its own refusals flat (code + message); the engine's own 400s ride through
             nested under `error` ({code, message, type, ...}). Both shapes are read, so the notice
             carries the engine's real sentence - "request exceeds the available context size" -
             instead of swallowing the object into a bare "no reason". */
          const rawError = frame && typeof frame === 'object' ? frame.error : undefined;
          const nestedIsObject = rawError !== null && typeof rawError === 'object';
          preStreamError = {
            code: str(obj(frame).code) || (nestedIsObject ? str(rawError.code) : ''),
            message: str(obj(frame).message)
              || (nestedIsObject ? str(rawError.message) : str(rawError)),
            // The host's own sentence for the refusal ("the engine could not be raised") rides the
            // frame's `error` string; the notice's title is built from it, so it is kept whole.
            error: typeof rawError === 'string' ? rawError : '',
          };
        }
        /* Block 2: the host's prefill heartbeat - the engine accepted the request and is processing
           the prompt. It is progress: the stall watch counts it, and the turn stops reading as
           silence the moment the engine starts work, before the first token lands. */
        /* The host's start frame means the turn was accepted and the engine is being spoken to: an
           arrival for the stall watch, exactly like the prefill heartbeat. Without it a long cold
           prefill - silence between acceptance and the first token - reads as a dead turn and the
           cold window cuts a perfectly healthy ask. */
        if (str(obj(frame).type) === 'start') {
          setFramesSeen(framesSeen + 1);
          stallFrame(false);
          continue;
        }
        if (frame.prefill === true) {
          setFramesSeen(framesSeen + 1);
          // The heartbeat is an arrival: the cold window stands down, but the answer has not moved
          // yet, so the mid-generation gap window stays closed.
          stallFrame(false);
          continue;
        }
        /* Read the numbers before the delta test: the frame that closes a stream carries no content of
           its own, and it is the one carrying tokensOut, durationMs and contextMax. */
        const reportedTokens = num(obj(frame).tokensOut, 0);
        if (reportedTokens > 0) tokensOut = reportedTokens;
        const reportedMs = num(obj(frame).durationMs, 0);
        if (reportedMs > 0) durationMs = reportedMs;
        const reportedWindow = num(obj(frame).contextMax, 0);
        if (reportedWindow > 0) contextMax = reportedWindow;
        /* Block 2: the engine's own timings block rides the closing frame. The rates the engine
           prints directly (`predicted_per_second`, `prompt_per_second`) are the authoritative
           figures and ride first; the n-over-ms arithmetic stands in only when a build prints the
           counts without the rates. Neither is a wall-clock guess, so the strip and the footer agree
           with the engine's own ledger. */
        const tim = obj(obj(frame).timings);
        if (tim && Object.keys(tim).length > 0) {
          const predRate = num(tim.predicted_per_second, 0);
          const promptRate = num(tim.prompt_per_second, 0);
          const predN = num(tim.predicted_n, 0);
          const predMs = num(tim.predicted_ms, 0);
          const promptN = num(tim.prompt_n, 0);
          const promptMs = num(tim.prompt_ms, 0);
          if (predRate > 0) timingsTokS = predRate;
          else if (predN > 0 && predMs > 0) timingsTokS = predN / (predMs / 1000);
          if (promptRate > 0) timingsPpts = promptRate;
          else if (promptN > 0 && promptMs > 0) timingsPpts = promptN / (promptMs / 1000);
          if (timingsTokS > 0) setTurnStatusSpeed(timingsTokS);
        }
        /* The tool traffic is read before the delta test: a frame carrying a tool result carries no
           content of its own, and an edit that streamed past this loop unnoticed is an edit the person
           never sees. Only a result that names a change becomes a card. The `unstrata_mcp` field is a
           protocol key this host does not emit - the real tool traffic runs through the tool loop in
           ./chat-render.js, which keeps its own ledger and paints the turn's activity bar - but a
           result that does arrive on the wire is still read here, so an external bridge is not ignored. */
        const mcp = obj(obj(frame).unstrata_mcp);
        if (str(mcp.event) === 'result' || (str(obj(frame).type) === 'mcp' && str(frame.event) === 'result')) {
          const packet = mcp.event ? mcp : frame;
          let reported = null;
          try { reported = JSON.parse(str(packet.text)); } catch { reported = null; }
          if (reported && typeof reported === 'object' && str(reported.diff)) {
            edits.push({
              file: str(reported.path) || str(reported.resolved) || 'a file',
              tool: str(packet.name) || 'file edit',
              adds: num(reported.adds, 0),
              dels: num(reported.dels, 0),
              diff: str(reported.diff),
            });
          }
        }
        /* The tool calls the engine announced on this stream: the OpenAI delta shape fragments them by
           index (a name rides one chunk, arguments across several), so each index accumulates a name and
           a growing argument string until the stream closes. The continuation loop below runs what this
           holds - the native send owns its tool traffic, it no longer waits on a wire field nobody sends. */
        const choice0 = frame && frame.choices && frame.choices[0] ? frame.choices[0] : null;
        const announced = (choice0 && choice0.delta && choice0.delta.tool_calls)
          || (choice0 && choice0.tool_calls)
          || frame.tool_calls;
        if (Array.isArray(announced)) {
          for (const call of announced) {
            const slot = num(obj(call).index, 0);
            const fn = obj(obj(call).function);
            const callName = str(obj(call).name || fn.name);
            const prev = toolCallAcc.get(slot) || { name: "", args: "" };
            if (callName) prev.name = callName;
            prev.args += str(fn.arguments ?? obj(call).arguments);
            toolCallAcc.set(slot, prev);
          }
        }
        /* Phase 4.2: the reasoning half is read before the delta test - a thinking frame usually
           carries no answer content of its own, and a `continue` here would drop it unseen. */
        const think = str(obj(frame).reasoning)
          || str(obj(obj(frame).delta).reasoning_content)
          || str(obj(obj(obj(frame).choices?.[0]).delta).reasoning_content);
        if (think) {
          if (!thinkingOpenedAt) { thinkingOpenedAt = Date.now(); ensureThinkingFold(); }
          thought += think;
          /* Block 2: reasoning frames are progress too - the stall watch counts them, and the live
             decode window opens with the first thought exactly as it opens with the first word. */
          setFramesSeen(framesSeen + 1);
          stallFrame(true);
          if (!decodeStartedAt) decodeStartedAt = Date.now();
          decodeFrames += 1;
          /* Reasoning that reached the screen is content too: a turn that thought before it answered
             is never an empty turn, so the guard below leaves it alone. */
          sawContent = true;
          if (foldBody) {
            foldBody.textContent = thought;
            /* The live preview follows the newest thought: while the fold streams, the bounded
               window scrolls to the bottom on every append so the person always watches the
               present line of reasoning. */
            if (foldCollapse && foldCollapse.dataset.live === 'true') foldBody.scrollTop = foldBody.scrollHeight;
          }
          /* The caption ticks while the engine reasons, so the open fold reads as live work and
             settles into the elapsed figure when the turn closes. */
          const caption = fold ? fold.querySelector('.unstrata-answer__thinking-caption') : null;
          const capNow = Date.now();
          if (caption && capNow - lastCaptionPaintAt > 250) {
            lastCaptionPaintAt = capNow;
            caption.textContent = `Thinking... ${((capNow - thinkingOpenedAt) / 1000).toFixed(1)}s`;
          }
        }
        const rawDelta = str(obj(obj(frame).choices?.[0]).delta?.content);
        if (!rawDelta) continue;
        /* Block 2 safety net: a template stream that carries raw think tags inside the answer (the
           shapes --reasoning-format cannot always extract) is split here - the tagged part feeds the
           same fold, the clean part stays the answer. A stream with no tags passes through untouched. */
        let delta = rawDelta;
        if (rawDelta.includes('<think>') || rawDelta.includes('</think>')) {
          const parts = rawDelta.split(/(<think>|<\/think>)/i);
          let inThink = Boolean(thought) || thinkingOpenedAt > 0;
          let clean = '';
          for (const part of parts) {
            if (/^<think>$/i.test(part)) { inThink = true; continue; }
            if (/^<\/think>$/i.test(part)) { inThink = false; continue; }
            if (inThink) thought += part;
            else clean += part;
          }
          if (thought && !thinkingOpenedAt) { thinkingOpenedAt = Date.now(); ensureThinkingFold(); }
          if (thought && foldBody) foldBody.textContent = thought;
          delta = clean;
        }
        if (!delta) continue;
        /* The first answer token settles the fold: the reasoning has been watched, so the block
           collapses into a clean one-line pill and the answer is what meets the eye. One click on
           the head reopens the full reasoning inside its bounded scroll. */
        if (fold && fold.dataset.settled !== 'true') {
          fold.dataset.settled = 'true';
          /* The watched reasoning ends with the first answer token: stamp the moment the fold
             settled, so the figure below measures the thought and not the answer that follows. */
          if (!thinkingClosedAt) thinkingClosedAt = Date.now();
          if (foldCollapse) { foldCollapse.dataset.open = 'false'; delete foldCollapse.dataset.live; }
          fold.dataset.open = 'false';
          const settledHead = fold.querySelector('.unstrata-answer__thinking-head');
          if (settledHead) settledHead.setAttribute('aria-expanded', 'false');
        }
        answer += delta;
        sawContent = true;
        setFramesSeen(framesSeen + 1);
        stallFrame(true);
        /* Block 2: the live speed the head strip paints while the turn is in flight is the decode-phase
           frame rate: frames counted since the FIRST frame, over the seconds since the first frame.
           The cold prefill wait sits outside the window by construction; the closing frame's engine
           timings replace this the moment the turn ends. */
        const nowMs = Date.now();
        if (!decodeStartedAt) decodeStartedAt = nowMs;
        decodeFrames += 1;
        if (nowMs - lastLivePaintAt > 500) {
          lastLivePaintAt = nowMs;
          const decodeSeconds = Math.max(0.5, (nowMs - decodeStartedAt) / 1000);
          const liveSpeed = decodeFrames / decodeSeconds;
          setLiveTokS(liveSpeed);
          setTurnStatusSpeed(liveSpeed);
        }
        /* The delta is buffered, not painted: one repaint per animation frame keeps a fast model from
           flooding the layout, and only words that never reached the screen get the fade. */
        if (painter) { painter.pending = answer; painter.schedule(); }
      }
    }
    /* ---- The tool loop. The engine announced tool calls, so this turn is not over: the native send
       runs the loop itself, because the fence captureStream only ever saw the requests that went
       through the window.fetch wrapper and this layer sends through nativeFetch. Each announced call is
       dispatched through the one door every tool of this host uses, the result rides back as a
       continuation turn on the grown wire history, and the ledger counts what really ran. The trace and
       the ledger ride on the assistant message below, so the continuation turn is persisted and a reload
       paints the same bar. A Stop cuts the loop at once: the controller is checked before every round. */
    let pendingCalls = Array.from(toolCallAcc.values())
      .filter((c) => c.name)
      .map((c) => { let args = {}; try { args = JSON.parse(c.args || "{}") || {}; } catch { args = {}; } return { name: c.name, args }; });
    /* Self-healing call rescue. A small tester that never met the native tool grammar sometimes
       answers a tool ask with the call written as plain text - one JSON object, a name and its
       arguments - instead of the structured entry. When the whole answer is exactly that shape,
       the loop picks the call up and runs it: the person asked for the tool, the model meant the
       call, and the prose JSON was the format failing, not the intent. The rescue is strict - the
       ENTIRE trimmed answer must parse as one object with a string name and an arguments member -
       so a real answer that merely mentions JSON is never swallowed, and an unknown name simply
       meets the host's own refusal on the next round. */
    if (!pendingCalls.length && answer) {
      /* Two gates stand between the prose and a rescued call.
         1. The Structured Outputs law: while a named schema is active the host strips
            the tool grammar from this very prompt, so a rescued call would run a tool
            the person paused for the turn. No rescue while the schema holds the wire.
         2. The Settings law: a tool the Tools pane has switched off is never picked up
            - dispatch would only answer its refusal, and the refusal would eat the
            person's answer for a tool that was never allowed to run.
         The shape rules live in ./tool-rescue.js (unit tested on their own); the CATALOG
         check lives here: the name must be one this host actually offers, so an
         illustrative JSON snippet in ordinary prose - a name no catalog holds - is never
         picked up as a call. */
      const structuredLive = uiPref('structuredOutputs', false) === true
        && String(uiPref('activeSchemaId', '') || '') !== '';
      const parsedCall = structuredLive ? null : parseRescuedToolCall(answer);
      const healed = parsedCall && toolAllowed(parsedCall.name) && (await isKnownToolName(parsedCall.name)) ? parsedCall : null;
      if (healed) {
        pendingCalls = [healed];
        /* The prose JSON was the call's body, not the answer: the bubble keeps the continuation
           the tool result buys, not the rescued text. */
        answer = '';
        sawContent = true;
        if (painter) painter.pending = answer;
      }
    }
    let toolRound = 0;
    const MAX_TOOL_ROUNDS = 8;
    /* Wave 4: the hash-based stuck-loop breaker. One signature per round - the round's calls
       hashed by name and arguments - and the pure stuckLoop law ends the loop on three identical
       rounds or an A->B->A->B alternation, with the loop note in the bubble instead of eight
       rounds of the same mistake. */
    const loopSigs = [];
    while (pendingCalls.length && toolRound < MAX_TOOL_ROUNDS && controller && !controller.signal.aborted) {
      toolRound += 1;
      loopSigs.push(pendingCalls.map((c) => toolSig(c.name, c.args)).join(' + '));
      if (stuckLoop(loopSigs)) {
        answer = answer ? `${answer}\n\n${LOOP_NOTE}` : LOOP_NOTE;
        sawContent = true;
        break;
      }
      const idBase = `tc_${str(session && session.id) || "turn"}_${toolRound}`;
      const wireCalls = pendingCalls.map((c, i) => ({
        id: `${idBase}_${i}`,
        type: "function",
        function: { name: c.name, arguments: JSON.stringify(c.args ?? {}) },
      }));
      /* The wire history grows: the assistant frame that carries the calls, then one result frame per
         call - paired with the ids the host templates expect, or the Qwen and ChatML shapes answer 400. */
      payload.messages.push({ role: "assistant", content: "", tool_calls: wireCalls });
      for (let i = 0; i < pendingCalls.length; i += 1) {
        const call = pendingCalls[i];
        const result = await dispatchToolCall(call.name, call.args);
        const rendered = typeof result === "string" ? result : JSON.stringify(result ?? {});
        payload.messages.push({ role: "tool", tool_call_id: wireCalls[i].id, content: guardToolResult(rendered) });
        /* The ledger counts every call the loop really ran - the bar is painted from it, and it rides on
           the message so a reload counts the same actions. A write the host answered with a diff joins
           the ledger as an edit card, built from the change that really landed on disk. */
        turnActions.push({ kind: activityKindOf(call.name), name: call.name, path: toolTargetOf(call) });
        const resultObj = obj(result);
        if (str(resultObj.diff).trim()) {
          turnEdits.push({
            file: str(resultObj.resolved || resultObj.path),
            tool: call.name,
            adds: num(resultObj.adds, 0),
            dels: num(resultObj.dels, 0),
            linesAfter: num(resultObj.linesAfter, 0),
            diff: str(resultObj.diff),
          });
        }
        /* The web sources are captured BEFORE the result is truncated: the chip row and the
           "Found N sources" count read these, and a truncated string cannot be parsed back. The
           trace keeps its own shape; the sources ride beside it when a web tool really answered. */
        const callSources = webSourcesOfToolResult(call.name, result);
        for (const item of callSources) pushWebSource(turnSources, turnSourcesSeen, item);
        const traceEntry = { name: call.name, args: call.args, result: str(rendered).slice(0, 400) };
        if (callSources.length) traceEntry.sources = callSources;
        toolTrace.push(traceEntry);
      }
      /* The continuation ask: the same envelope, the grown wire history. The abort signal is the same one
         the first stream carried, so Stop ends a cold tool round the moment it is pressed. */
      const contBody = {
        model: requestModel,
        sessionId: str(session.id),
        messages: payload.messages,
        ...chatSettingsEnvelope(readInspector()),
        stream: true,
      };
      if (target.kind === 'external' && !requestModel) delete contBody.model;
      /* The same watchdog retry the main ask spends: a loop cut inside a tool round carries its
         penalty into the next continuation. */
      if (loopCut) {
        if (loopCut.penalty > 0) contBody.frequency_penalty = loopCut.penalty;
        loopCut = null;
      }
      const contRes = await authorizedFetch("/api/chat/stream", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(contBody),
        signal: controller.signal,
      });
      if (!contRes || !contRes.ok) break;
      const cont = await readContinuationStream(contRes, controller);
      if (cont.content) {
        answer = answer ? `${answer}\n\n${cont.content}` : cont.content;
        sawContent = true;
      }
      /* A tool round that thought joins the turn's reasoning: the fold body (open or already
         settled) keeps the whole thought, and the stored message carries it. The done-frame numbers
         stay with the first stream on purpose: each request's done carries that request's own
         counts, and the turn total is the first stream's ledger. */
      if (cont.reasoning) {
        thought += cont.reasoning;
        if (!thinkingOpenedAt) { thinkingOpenedAt = Date.now(); ensureThinkingFold(); }
        if (foldBody) foldBody.textContent = thought;
        sawContent = true;
        setFramesSeen(framesSeen + 1);
      }
      pendingCalls = cont.toolCalls;
    }
  } catch (error) {
    finishTurnStatus({ type: 'error', durationMs: Date.now() - turnOpenedAt });
    /* A turn that produced nothing puts the prompt back in the field so it can be resent; a turn that
       was cut mid-answer keeps what arrived in the bubble and leaves the field empty, because putting
       the prompt back would read as a second, unsent copy of the same message. */
    if (field && !answer) {
      field.value = draft;
      field.dispatchEvent(new Event('input', { bubbles: true }));
    }
    /* Stage 5A: a refusal the host coded before any content moved is an action, not an answer - the
       finally block drops the empty bubble and paints the notice. Any other failure keeps the honest
       sentence, because a wire that dropped is not the same thing as a machine with no engine. */
    if (!preStreamError) {
      /* The host's reason, never a raw body: a provider that answered with a bare object or an empty
         string used to print as "The answer did not arrive: {}", which tells the person nothing. A
         message that is empty or wears JSON braces is replaced by the honest wire sentence. */
      const aborted = error && error.name === 'AbortError';
      const rawMessage = aborted ? '' : str(error && error.message).trim();
      const readable = rawMessage && !rawMessage.startsWith('{') && !rawMessage.startsWith('[') ? rawMessage : '';
      answer = answer || (aborted ? 'The answer was stopped.' : `The answer did not arrive: ${readable || 'the wire failed'}`);
    }
  } finally {
    finishTurnStatus({ type: 'done', durationMs: durationMs || Date.now() - turnOpenedAt });
    store.streaming = false;
    store.controller = null;
    setStreamLive(false);
    /* UI Overhaul 4: the turn is over - the scroll hold releases, the pill stands down and the
       queue bar repaints against whatever still waits for the next turn. */
    scrollHold = false;
    if (scrollPillEl) scrollPillEl.hidden = true;
    paintQueueBar();
    /* Stage 9.11: the live estimate dies with the turn; the closing frame's engine timings are
       the only speed this session keeps printing after this line. */
    setLiveTokS(0);
    /* The eight-second watch guards a Send that never produced a token. Once this turn is over the
       watch has nothing left to guard: a healthy answer already reported its frames, and a failed one
       just painted its own named failure in the bubble. Letting the timer run would stop the engine a
       second time and paste the prompt back over a turn the person already read. */
    if (sendWatch) { clearTimeout(sendWatch); setSendWatch(0); }
    // The turn is over: the stall watch has nothing left to guard, and a late frame from a dying
    // socket must never re-arm it.
    stallDisarm();
    /* The reasoning half of the turn has finished: the live fold settles into a clean, clickable bar
       directly above the answer that reads the total elapsed thought time, closed at rest so the
       answer is what meets the eye and the full reasoning stays one click away. */
    if (fold && thought) {
      /* The settled figure measures the thought the person watched: from the first reasoning frame
         to the fold's own settling, or - when no answer token ever landed - to the close of the
         stream. It agrees with the stored figure below by construction. */
      const spentMs = thinkingOpenedAt ? (thinkingClosedAt || Date.now()) - thinkingOpenedAt : 0;
      const head = fold.querySelector('.unstrata-answer__thinking-head');
      const caption = fold.querySelector('.unstrata-answer__thinking-caption');
      if (caption) caption.textContent = `Thought for ${Math.max(0.1, spentMs / 1000).toFixed(1)}s`;
      const collapse = fold.querySelector('.unstrata-answer__thinking-fold');
      if (collapse) { collapse.dataset.open = 'false'; delete collapse.dataset.live; }
      fold.dataset.open = 'false';
      delete fold.dataset.streamLiveMark;
      if (head) head.setAttribute('aria-expanded', 'false');
    }
    /* A picture is spent with the turn that answered it. A turn that produced nothing keeps the chips,
       so the retry carries the same picture instead of silently asking about text. */
    if (answer) clearImages();
    document.documentElement.dataset.unstrataTimeout = 'false';
    if (button) { button.textContent = 'Send'; button.dataset.stop = 'false'; }
    /* Phase 9, item 1: steering that never met a next inference call - typed while the answer was
       streaming, and the turn then closed - is not thrown away. Unless the person stopped the run, the
       queued words open the next turn in the order they were typed; after a Stop they go back into the
       field, where they can be read and edited rather than sent on a run that was cancelled. */
    const turnRunner = runnerFor(str(session && session.id) || 'current');
    if (aborted(turnRunner)) {
      /* A Stop returns every queued word to the editor; an explicit Send now keeps the queue for
         its own turn instead of letting the interrupted turn consume it. */
      if (!queueActionActive) {
        const waiting = takeSteering(turnRunner);
        const held = document.querySelector('.st-composer textarea');
        if (held && waiting.length) {
          held.value = waiting.join('\n');
          held.dispatchEvent(new Event('input', { bubbles: true }));
        }
      }
    } else {
      const queued = turnRunner && Array.isArray(turnRunner.steeringQueue) ? turnRunner.steeringQueue[0] : '';
      if (queued) dispatchQueued(turnRunner, queued);
    }
    /* Stage 5A: the empty-turn guard. A send the host refused before any byte of the answer moved -
       no engine installed, no model loaded - never becomes a message: the empty row leaves the DOM,
       the draft goes back to the field, and an inline notice offers the one repair that fits. The
       user's own message stays on disk; the assistant never spoke, so nothing assistant-shaped is
       stored beside it and no 0.0s bubble is ever painted or persisted. */
    const refusal = preStreamError && !answer && !sawContent ? preStreamError : null;
    /* Every pre-stream refusal is answered, not swallowed. The two coded repairs (engine_missing,
       model_missing) carry their one-click doors; any other host refusal - a refused memory gate, a
       spawn error, a ceiling - carries its own honest sentence, and the window's job is to show it.
       The old gate named only the two codes: an `engine_failed` refusal left an empty bubble and no
       reason on screen, which read as a dead app rather than a named fact about the machine. */
    if (refusal) {
      if (row) row.remove();
      if (field) {
        field.value = draft;
        field.dispatchEvent(new Event('input', { bubbles: true }));
      }
      showSendRefusalNotice(refusal);
    } else {
      /* The same object the row was painted from, now carrying the answer and what it cost. The clock
       * stays the one the turn opened with: the meta line prints the elapsed time beside it, so a start
       * plus a duration is a truer pair than an end time plus a duration. */
      assistant.content = answer;
      const spent = durationMs > 0 ? durationMs : Date.now() - turnOpenedAt;
      if (tokensOut > 0) assistant.tokensOut = tokensOut;
      if (spent > 0) assistant.durationMs = spent;
      if (contextMax > 0) assistant.contextMax = contextMax;
      /* Stage 9.11: the turn's own speed, from the engine's timings when it reported them and from
         tokens over seconds otherwise. It rides on the message, so a reload paints the same figure. */
      if (timingsTokS > 0) assistant.tokS = Math.round(timingsTokS * 10) / 10;
      /* UI polish: the derived rate stands only on the engine's OWN duration - the one the closing
         frame reported. A wall-clock turn that never reported one includes the cold wait (engine
         raise, weights, first token), and dividing tokens by it would print a rate the decode never
         ran at. No reported duration, no derived rate: the footer prints the tokens and the
         elapsed seconds, which are both honest. */
      else if (tokensOut > 0 && durationMs > 0) assistant.tokS = Math.round((tokensOut / (durationMs / 1000)) * 10) / 10;
      if (timingsPpts > 0) assistant.ppts = Math.round(timingsPpts);
      if (assistant.tokS > 0) setTurnSpeed(assistant.tokS, assistant.ppts);
      /* The turn ledger rides on the message: every action the loop really ran, every write that landed
         with a diff, and the tool exchange trace - so a chat reopened from disk paints the same bar and
         counts the same actions. The unstrata_mcp edits (an external bridge, should one ever arrive) join
         the edit list when the native ledger is empty; the native loop is the primary source. */
      if (turnActions.length) assistant.activity = turnActions;
      if (turnEdits.length) assistant.edits = turnEdits;
      else if (edits.length) assistant.edits = edits;
      if (toolTrace.length) assistant.toolCalls = toolTrace;
      /* The sources the turn read ride the message, so a chat reopened from disk paints the same
         chips the live turn ended with. */
      if (turnSources.length) assistant.webSources = turnSources;
      /* The summarize boundary of this turn, read back from the host: the compaction ran while the
         request was prepared, and the record names the first message the engine still saw. The
         divider is painted from the fact this stamps, so a reload paints the same boundary. */
      try {
        const comp = obj(await api.get('/api/chat/last-compaction'));
        if (num(comp.atMs, 0) >= turnOpenedAt) {
          assistant.digest = {
            count: num(comp.collapsedCount, 0),
            firstKeptTid: str(comp.firstKeptTid),
            summary: str(comp.summary),
          };
        }
      } catch { /* a host that does not answer this simply carries no boundary */ }
      /* Phase 4.2: the reasoning text and the seconds it took ride on the message, so the fold
         survives a reload exactly like the tokens and the clock do. */
      let thinkingMs = 0;
      if (thought) {
        /* The stored figure is the same one the settled caption just painted: the measured thought
           time, not the wall clock grown by the answer tokens. A reopened transcript therefore
           repaints the fold with the seconds the person watched. */
        thinkingMs = Math.max(1, (thinkingClosedAt || Date.now()) - (thinkingOpenedAt || turnOpenedAt));
        assistant.thinking = thought;
        assistant.thinkingMs = thinkingMs;
        if (row) {
          row.dataset.thinking = thought;
          row.dataset.thinkingMs = String(thinkingMs);
        }
      }
      if (row) {
        /* The row wears what the message now carries, so a transcript saved from the DOM - the path in
           ./chat-render.js - keeps the same figures this window painted. */
        if (assistant.tokensOut) row.dataset.tokensOut = String(assistant.tokensOut);
        if (assistant.durationMs) row.dataset.durationMs = String(assistant.durationMs);
        if (assistant.contextMax) row.dataset.contextMax = String(assistant.contextMax);
        if (assistant.tokS) row.dataset.tokS = String(assistant.tokS);
        if (assistant.ppts) row.dataset.ppts = String(assistant.ppts);
        /* AUDIT2-T02 / Stage 4: the turn activity bar is a child of the row, not of the bubble. The
           bubble is rewritten when the stream closes and again when the transcript is repainted; a bar
           that lived inside it would be thrown away with the answer text. The bar stands above the
           bubble - the one place the reload painter and the closing pass both use - and a bar an earlier
           pass left is replaced, so one turn never wears two. It is painted from the native ledger: every
           read, command, search and edit the tool loop really ran this turn, and the same counts ride the
           row dataset so a transcript rebuilt from the DOM keeps them. */
        if (turnActions.length || turnEdits.length || edits.length) {
          const barActions = turnActions.length ? turnActions : [];
          const barEdits = turnEdits.length ? turnEdits : edits;
          row.dataset.edits = JSON.stringify(barEdits);
          row.dataset.activity = JSON.stringify(barActions);
          for (const old of Array.from(row.querySelectorAll('.unstrata-turnedit'))) old.remove();
          const bar = turnActivityBar(barActions, barEdits, durationMs || Date.now() - turnOpenedAt);
          if (bar) {
            const bubbleEl = row.querySelector('.st-bubble');
            if (bubbleEl) row.insertBefore(bar, bubbleEl);
            else row.appendChild(bar);
          }
        }
        /* The source chips stand with the bar: one row above the bubble, replaced rather than
           doubled, and stamped on the row so a transcript rebuilt from the DOM keeps them. */
        if (turnSources.length) {
          row.dataset.webSources = JSON.stringify(turnSources);
          for (const old of Array.from(row.querySelectorAll('.unstrata-srcrow'))) old.remove();
          const chipRow = webSourceChipRow(turnSources);
          if (chipRow) {
            const bubbleEl = row.querySelector('.st-bubble');
            if (bubbleEl) row.insertBefore(chipRow, bubbleEl);
            else row.appendChild(chipRow);
          }
        }
        /* Stage 9.11: the closing pass repaints the same speed line the reload painter prints -
           `87t - 61.4 tok/s` - from the engine's own counters when it reported them. */
        const speed = row.querySelector('.st-msg__meta');
        if (speed) {
          for (const extra of [...speed.querySelectorAll('.st-msg__speed')]) extra.remove();
          const seconds = Number(assistant.durationMs || 0) / 1000;
          const parts = [];
          if (assistant.tokensOut && assistant.tokS) parts.push(`${Math.round(assistant.tokensOut)}t - ${Number(assistant.tokS).toFixed(1)} tok/s`);
          else if (assistant.tokensOut) parts.push(`${Math.round(assistant.tokensOut)}t`);
          if (assistant.ppts) parts.push(`${Math.round(assistant.ppts)} ppts`);
          /* Night Stage A: the same law the reload painter keeps - an empty or failed turn never
             carries a bare "0.0 s": under one second with no tokens out, the seconds are the noise
             of a turn that died before it decoded. */
          const showSeconds = (Number(assistant.tokensOut) || 0) > 0 || seconds >= 1;
          if (seconds > 0 && showSeconds) {
            parts.push(seconds < 60 ? `${seconds.toFixed(1)} s` : `${Math.floor(seconds / 60)} m ${pad2(Math.round(seconds % 60))} s`);
          }
          if (parts.length) speed.append(el('span', 'st-msg__speed', { text: parts.join(' - ') }));
        }
      }
      session.messages.push(assistant);
      session.updatedAt = assistant.at;
      if (bubble) {
        /* The turn is over: stand the stream down first so a queued frame cannot repaint the bubble after
           this clean pass, then write the finished answer with no fade and no leftover word spans. The
           trailing whitespace a model leaves is trimmed for the same reason the stored rows are: no dead
           band between the last line and the timestamp bar. */
        if (painter) painter.finish();
        renderMarkdown(bubble, answer.replace(/\s+$/, ''));
        /* The clean pass wiped the live fold together with the bubble. Stand it up again from the
           stored text, closed at rest, with the elapsed seconds in its caption. */
        if (thought) {
          bubble.insertBefore(thinkingFold(thought, Math.max(1, Math.round(thinkingMs / 1000))), bubble.firstChild);
        }
      }
    }
    void persist();
  }
  return true;
}

/* ---- UI Overhaul 4: the queue bar, the paste chips and the stopped turn ----
   Three small painters and the doors above the pill. Every one of them reads the runner's own
   steering queue or the paste memory - nothing here keeps a second copy of either. */
function paintQueueBar() {
  if (!queueBarEls) return;
  const { bar, text } = queueBarEls;
  const runner = runnerFor(str(store.activeId) || 'current');
  const queued = runner && Array.isArray(runner.steeringQueue) ? runner.steeringQueue : [];
  if (!queued.length || !store.streaming) {
    bar.hidden = true;
    return;
  }
  /* The bar and the composer note tell one story with one number: the note names the queued count
     the moment the message lands, and the bar keeps that same count in view while the queue waits,
     in every whileWriting mode that queues at all. */
  text.textContent = `Queued next: "${str(queued[0]).slice(0, 120)}" (${queued.length} queued for this chat)`;
  bar.hidden = false;
}

let queueActionActive = false;

function queueSendNow() {
  const runner = runnerFor(str(store.activeId) || 'current');
  const first = runner && Array.isArray(runner.steeringQueue) ? runner.steeringQueue[0] : '';
  if (!first) return;
  queueActionActive = true;
  void (async () => {
    try {
      if (isSwitchInFlight()) await waitForSwitchIdle();
      await interruptForLive();
      await send(first, { queuedRunner: runner });
    } finally {
      queueActionActive = false;
      paintQueueBar();
    }
  })();
}

function queueEditFirst() {
  const field = document.querySelector('.st-composer textarea');
  if (!field) return;
  const runner = runnerFor(str(store.activeId) || 'current');
  const first = takeNextSteering(runner);
  paintQueueBar();
  if (!first) return;
  field.value = first;
  field.dispatchEvent(new Event('input', { bubbles: true }));
  field.focus();
}

function queueCancelFirst() {
  const runner = runnerFor(str(store.activeId) || 'current');
  clearSteering(runner);
  paintQueueBar();
}

function paintPasteStrip() {
  if (!pasteStripEl) return;
  pasteStripEl.textContent = '';
  if (!pendingPastes.length) {
    pasteStripEl.hidden = true;
    return;
  }
  pendingPastes.forEach((paste, index) => {
    const chip = el('div', 'st-paste-chip xs');
    chip.append(el('span', 'st-paste-chip__label', { text: `Pasted snippet (${paste.lines} lines)` }));
    const show = el('button', 'st-btn st-paste-chip__btn xs', { type: 'button', text: 'Expand' });
    const pre = el('pre', 'st-paste-chip__body xs', { hidden: 'true' });
    pre.textContent = paste.text;
    show.addEventListener('click', () => {
      const open = pre.hidden === true;
      pre.hidden = !open;
      show.textContent = open ? 'Collapse' : 'Expand';
    });
    const drop = el('button', 'st-btn st-paste-chip__btn xs', { type: 'button', text: 'Remove' });
    drop.addEventListener('click', () => {
      pendingPastes.splice(index, 1);
      paintPasteStrip();
    });
    chip.append(show, drop);
    pasteStripEl.append(chip, pre);
  });
  pasteStripEl.hidden = false;
}

/* A stopped turn wears its state: one badge on the row that says so, and one door that carries on.
   Continue re-sends a short instruction, so the model reads the partial turn already in the transcript
   and picks the answer up where the Stop cut it - no duplicate question, no lost half. When the cut
   was the entropy watchdog's, `detail` explains the badge: a bare "stopped" leaves the person reading
   an unexplained cut, while "stopped - repeated loop" plus the reason names what happened. */
function markStoppedTurn(detail) {
  const rows = document.querySelectorAll('.st-msg--assistant');
  const row = rows.length ? rows[rows.length - 1] : null;
  if (!row) return;
  row.dataset.stopped = 'true';
  if (row.querySelector('.st-turn-stopped')) return;
  const strip = el('div', 'st-turn-stopped');
  const badge = detail && detail.badge ? str(detail.badge) : 'stopped';
  strip.append(el('span', 'st-turn-stopped__badge xs', { text: badge }));
  if (detail && str(detail.reason)) {
    strip.append(el('span', 'st-turn-stopped__why xs muted', { text: str(detail.reason) }));
  }
  const cont = el('button', 'st-btn st-turn-stopped__btn xs', { type: 'button', 'data-testid': 'turn-continue', text: 'Continue' });
  cont.addEventListener('click', () => {
    const live = row.querySelector('.st-turn-stopped');
    if (live) live.remove();
    row.dataset.stopped = '';
    void send('Continue from where the turn stopped.');
  });
  strip.append(cont);
  row.append(strip);
}

function stopStream() {
  finishTurnStatus({ type: 'aborted' });
  const session = activeSession();
  /* Phase 9, item 1: Stop aborts the runner for this chat and nothing else. Every step of that run asks
     the abort flag before it touches the transcript, sleeps for a retry, compacts or nudges, so a
     cancelled turn cannot end half applied; another chat's run keeps going. */
  abortRun(str(store.activeId) || 'current', 'stopped by the person');
  /* UI Overhaul 4: the half that landed stays on screen, wearing its state - the badge says stopped
     and the Continue door carries the turn on from where the cut happened. */
  markStoppedTurn();
  if (store.controller) store.controller.abort();
  if (session) void api.post('/api/chat/stop', { sessionId: str(session.id) });
}

/* ---- sessions ----------------------------------------------------------- */

/* One ask per boot: the headers the host lists, then the transcript of the chat this window shows.
   The chat that is open is the hash first, then `sessionOpen` on the host config - never browser storage. */
async function bindChat() {
  const fromHash = /^#\/chat\/([^/?#]+)/i.exec(str(window.location.hash || ''));
  const wanted = str(fromHash ? fromHash[1] : uiPref('sessionOpen', ''));
  await loadSessions(wanted);
  const rows = sessionRows();
  const active = rows.some((s) => str(obj(s).id) === wanted) ? wanted : str(obj(rows[0]).id) || '';
  store.activeId = active || null;
  const activeRow = rows.find((row) => str(obj(row).id) === active);
  viewSessionModel(active || 'draft', activeRow ? obj(activeRow).model : '', activeRow ? obj(activeRow).modelKind : '');
  if (!active) recordSessionModel('draft', '', '');
  if (active) {
    void writeUiPref('sessionOpen', active);
    /* AUDIT2-014: the list door answers headers only. When the chat this window opens is the newest
       one rather than the id the hash or the stored preference named, nothing has asked for its
       transcript yet - and the screen showed a chat whose title was right and whose feed was empty,
       with the "write a message below" plate inside it. The body is pulled here, once, before the
       first paint, so the title and the words under it always belong to the same chat. */
    if (active !== wanted) await loadSessionBody(active).catch(() => {});
  }
  paintTranscript();
  paintChatRail();
  paintComposerModel();
  /* The @mention interceptor rides the composer once per boot: one AbortController owns its
     capture-phase listeners, and a reinstall would drop them in one abort(). */
  installMentions();
}

function openSession(id) {
  if (!sessionRows().some((s) => str(obj(s).id) === id)) return false;
  store.activeId = id;
  const row = sessionRows().find((entry) => str(obj(entry).id) === id);
  viewSessionModel(id, row ? obj(row).model : '', row ? obj(row).modelKind : '');
  void writeUiPref('sessionOpen', id);
  window.location.hash = `#/chat/${id}`;
  /* The native hash listener owns the screen switch. Paint the chat's own content now so a cached
     transcript does not wait for that later task; the route remains the router's authority. */
  /* A chat whose body this window already holds paints in this frame; one whose body has not crossed
     the wire yet keeps the column it has until the answer lands, so the switch never shows the
     empty-chat plate of a chat that is not empty. The paintTranscript shield inside decides which. */
  paintTranscript();
  paintChatRail();
  paintComposerModel();
  /* The fetch is fire-and-forget, so it carries its own handler: the late answer paints only while
     this chat is still the open one (a quick switch must not be repainted by the slower chat behind
     it), and a read that comes back empty for a chat the host names as holding words says so in
     words instead of borrowing the empty-chat plate. */
  void loadSessionBody(id)
    .then((messages) => {
      if (str(store.activeId) !== str(id)) return;
      const row = sessionRows().find((s) => str(obj(s).id) === str(id));
      if (!arr(messages).length && num(obj(row).messages, 0) > 0) {
        const host = document.querySelector('.st-messages');
        if (host) {
          host.textContent = '';
          const plate = el('div', 'chat-start');
          plate.append(el('div', 'chat-start__title', { text: 'The transcript could not be read' }));
          plate.append(el('div', 'chat-start__lines', {}, [
            el('div', 'chat-start__line', { text: 'The host names messages for this chat, but the read came back empty. Press the chat again, or restart the window if it stays this way.' }),
          ]));
          host.append(plate);
        }
        return;
      }
      paintTranscript();
    })
    .catch(() => {
      if (str(store.activeId) !== str(id)) return;
      paintTranscript();
    });
  return true;
}

/* The one door into a chat, offered to ./src/global-search.js. A chat row is not a URL to write: which
   chat is open is this module's state (and the stored `sessionOpen` the next boot reads), so a hash
   changed from outside is snapped back to the chat the router reads from here. The door answers false for
   an id the rail has never listed, so a caller can tell a move from a refusal. */
window.unstrataOpenChat = (id) => openSession(str(id));

/* UI Overhaul 4: Carry to new chat. One click opens a fresh 0K conversation pre-seeded with a
   handover card: the summary of this chat's latest exchange, the files its turns touched, and the
   workspace root the tools live in. The card is a plain user message - visible, editable, deletable -
   so the new chat carries the context without a single engine token spent on carrying it. */
export async function carryToNewChat() {
  const session = activeSession();
  const messages = messagesOf(session);
  if (!messages.length) return false;
  let summary = '';
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (obj(messages[i]).role === 'assistant') {
      summary = str(obj(messages[i]).content).replace(/\s+/g, ' ').trim().slice(0, 400);
      break;
    }
  }
  const files = [];
  for (const m of messages) {
    for (const e of arr(obj(m).edits)) {
      const name = str(obj(e).file) || str(obj(e).path);
      if (name && !files.includes(name)) files.push(name);
    }
  }
  /* The workspace the tools live in: the host's own answer when it names one, and the release
     folder when a fresh window has not chosen a root yet - the card never leaves the line out. */
  const workspace = str(obj(await api.get('/api/workspace').catch(() => null)).root) || 'the release folder';
  const card = [
    `Handover from "${str(obj(session).title) || sessionTitle(str(store.activeId)) || 'this chat'}".`,
    summary ? `Summary: ${summary}` : '',
    `Modified files: ${files.length ? files.slice(0, 12).join(', ') : 'none recorded'}.`,
    `Workspace: ${workspace}`,
    'Continue here.',
  ].filter(Boolean).join('\n');
  const id = `carry-${Date.now().toString(36)}`;
  const seed = [{ role: 'user', content: card, at: new Date().toISOString() }];
  const answer = obj(await saveSession({ id, title: 'Handover chat', messages: seed, replace: true }));
  if (answer.written !== true && answer.ok !== true) return false;
  rememberSession(id, seed, 'Handover chat');
  await writeUiPref('sessionOpen', id);
  openSession(id);
  return true;
}

/* The carry door stays hidden while the open chat holds no turns: a fresh draft has nothing to
   carry, and a census walking the screens must never find a door that mutates an empty session. */
export function updateCarryDoor() {
  const door = document.querySelector('[data-testid="chat-carry"]');
  if (!door) return;
  const messages = messagesOf(activeSession());
  door.hidden = messages.length === 0;
}

function freshChat() {
  store.activeId = null;
  chatPrivacyGuard.reset();
  recordSessionModel('draft', '', '');
  void writeUiPref('sessionOpen', '');
  window.location.hash = '#/chat';
  paintTranscript();
  /* The rail drops the row of a chat that was never written: a draft is not a conversation. */
  paintChatRail();
  paintComposerModel();
}

/* ---- wiring ------------------------------------------------------------- */



document.addEventListener('unstrata-model-record', () => paintComposerModel());

/* Chat owns the stream/queue/persistence facts used by every model entrypoint.  The bridge is
 * installed once; model-switch.js never imports this module and therefore cannot create a cycle. */
window.unstrataChatSwitchBridge = {
  snapshot: () => privacySnapshot(),
  sessionKey: () => str(store.activeId) || 'draft',
  streaming: () => store.streaming || streamLive === true,
  queueDepth: () => {
    const runner = runnerFor(str(store.activeId) || 'current');
    return runner && Array.isArray(runner.steeringQueue) ? runner.steeringQueue.length : 0;
  },
  contextTokens: () => sessionContextFootprint(),
  stopAndClear: async () => {
    const runner = runnerFor(str(store.activeId) || 'current');
    queueActionActive = true;
    try {
      if (store.streaming) stopStream();
      clearSteering(runner);
      paintQueueBar();
      await persist();
    } finally {
      queueActionActive = false;
    }
  },
  persist: async () => { await persist(); return true; },
  restoreUI: () => paintComposerModel(),
  committed: () => paintComposerModel(),
};

/* The whole-turn ledger from the tool loop (./chat-render.js) lands here: the automatic save ran when
   the FIRST stream closed, before any tool had run, so the message in the session store carries no
   activity yet. The event stamps the turn's assistant message with the ledger the loop really kept and
   saves again - a chat reopened from disk paints the same activity bar the live turn ended with. The
   id guard keeps a run that outlived a chat switch out of the chat now on screen. */
document.addEventListener('unstrata-turn-activity', (event) => {
  const detail = obj(event && event.detail);
  const sessionId = str(detail.sessionId);
  if (!sessionId) return;
  const currentId = str(store.activeId);
  if (currentId && sessionId !== 'current' && sessionId !== currentId) return;
  const session = activeSession();
  if (!session) return;
  const messages = arr(session.messages);
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const m = obj(messages[i]);
    if (str(m.role) !== 'assistant') continue;
    if (Array.isArray(detail.activity) && detail.activity.length) m.activity = detail.activity;
    if (Array.isArray(detail.edits) && detail.edits.length) m.edits = detail.edits;
    if (Array.isArray(detail.sources) && detail.sources.length) m.webSources = detail.sources;
    break;
  }
  void persist();
});

/* Block 2: Escape cuts a live generation the way the Stop button does. The shortcut registry asks this
   fallback whenever Escape lands with nothing of ours open: a stream in flight is stopped (the engine is
   aborted and the stream epoch raised), and the fallback answers true so the key is consumed. With no
   stream live it answers false and Escape stays the host's, exactly as it was. */
setEscapeFallback(() => {
  if (!store.streaming) return false;
  stopStream();
  return true;
});

export { activeSession, bindChat, chatMarkup, freshChat, openSession, send, stageQuoteFromRow, stopStream, store };
