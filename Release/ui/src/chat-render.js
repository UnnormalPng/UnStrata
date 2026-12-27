

import { activeText, currentSessionId, foldVersions, persistTranscript, pruneCheckpointsAfter, pruneStoredSession, pruneVersionStore, rememberDropped, saveVersionStore, turnKey, turnOfUserRow, userMessageAt } from './chat-store.js';
import { addTasks, clockOf, cueComplete, openTasks, pad2, taskLines } from './monitor.js';
import { agentTurns, arr, chatSettingsEnvelope, engineVision, framesSeen, inspector, lastChatPayload, lastToolSig, num, obj, pendingRefusal, readInspector, setAgentTurns, setFramesSeen, setLastToolSig, setPendingRefusal, setStreamLive, setToolLoopBlocked, setTranscriptCut, stallDisarm, stallFrame, str, streamLive, transcriptCut, versionStore } from './state.js';
import { anchor, draftBeforeSend, flashComposerNote, fromIsland, mount, noteThinkingDepth, showSoft, spriteIcon, svgIcon, unanchor } from './dom.js';
import { api, authorizedFetch, nativeFetch } from './api-client.js';
import { attachedFiles, paintAttachments } from './chat-attachments.js';
import { turnEditBar } from './chat-file-drawer.js';
import { setMathFormatter } from './markdown.js';
import { buildSearch } from './chat-find.js';
import { deleteTurn, deleteVersion, enableSend } from './composer.js';
import { guardToolResult, LOOP_NOTE, MAX_AGENT_TURNS, TOOL_RESULT_CAP, toolSig } from './tool-exec.js';
import { rememberSession, sessionBody } from './sessions.js';
import { uiPref, writeUiPref } from './prefs.js';
import { consumeTurnStatusFrame } from './turn-status.js';

/* The native chat layer owns per-chat run state. This module paints the transcript and keeps the
   DOM half away from that state, so a chat switch never rebuilds a running session. */

  // The stream needs the fetch the entry has not patched; the transport owns that copy.
  const origFetch = nativeFetch;

  const jsonMaybe = (raw) => {
    const s = String(raw || '').trim();
    if (!s) return null;
    try { return JSON.parse(s); } catch { /* not JSON as written */ }
    const braces = s.match(/\{[\s\S]*\}/);
    if (!braces) return null;
    try { return JSON.parse(braces[0]); } catch { return null; }
  };


  /* What the last stream told this view: why the model stopped, the window the engine says it serves,
     and whether the stream ended on an error frame or a dropped socket. The loop reads these instead of
     guessing from the text, because "it stopped talking" and "it ran out of room" need different answers. */
  const streamFacts = { finishReason: '', contextMax: 0, errored: false, socketDropped: false, loopRetry: null };



  let pendingAnswer = '';
  let pendingThinking = '';
  /* AUDIT2-T02: the file edits this turn's tool traffic produced. The host's write door answers a
     successful edit with the diff it applied and the counts it cost, so each card is built from the
     change that really landed on disk - never from a patch the model happened to type into its answer.
     The cards are built once and appended under the answer, outside the Thinking fold, where closing
     that fold cannot hide them. */
  const pendingEditEntries = [];
  let pendingEditBar = null;
  const noteToolResult = (mcp) => {
    const parsed = jsonMaybe(String(mcp.text || ''));
    if (!parsed || typeof parsed !== 'object' || typeof parsed.diff !== 'string' || !parsed.diff.trim()) return;
    if (parsed.status && parsed.status !== 'ok') return;
    pendingEditEntries.push({
      file: str(parsed.path) || str(parsed.resolved),
      tool: str(mcp.name),
      adds: num(parsed.adds, 0),
      dels: num(parsed.dels, 0),
      linesAfter: num(parsed.linesAfter, 0),
      diff: String(parsed.diff),
    });
  };
  /* When the first thinking frame landed. The fold's caption reads `Thinking (Xs)` once the stream
     closes, so the person can see how long the model spent reasoning without counting frames. */
  let thinkingOpenedAt = 0;
  const thinkingCaption = () => {
    if (!thinkingOpenedAt) return 'Thinking';
    const seconds = Math.max(1, Math.round((Date.now() - thinkingOpenedAt) / 1000));
    // The elapsed tick runs while the stream is open too: a fold that reads `Thinking` for a whole
    // minute of reasoning hides the one number that says the model is still working.
    return `Thinking (${seconds}s)`;
  };
  /* The thinking block is a fold, not a slab: the head is a button, and the text sits in a row that
     animates from 0fr to 1fr (see `.st-collapse` in ./unstrata-tokens.css), so opening it never
     jumps the bubble's layout and closing it never clips a line mid-motion. */
  function thinkingBlock() {
    const outer = document.createElement('div');
    outer.className = 'unstrata-answer__thinking';
    /* Phase 4.2: the head is the mockup's bar - the thinking glyph, the caption and the chevron on
       one line - so the regular chat and the tool loop paint the same fold with the same sheet. */
    const head = document.createElement('button');
    head.type = 'button';
    head.className = 'unstrata-answer__thinking-head';
    head.setAttribute('aria-expanded', 'false');
    head.append(spriteIcon('i-thinking', 13));
    head.append(Object.assign(document.createElement('span'), {
      className: 'unstrata-answer__thinking-caption',
      textContent: 'Thinking',
    }));
    head.append(spriteIcon('i-chevron', 12));
    const fold = document.createElement('div');
    fold.className = 'unstrata-answer__thinking-fold st-collapse';
    fold.dataset.open = 'false';
    const body = document.createElement('div');
    body.className = 'unstrata-answer__thinking-body';
    fold.appendChild(body);
    outer.appendChild(head);
    outer.appendChild(fold);
    head.addEventListener('click', () => {
      const open = fold.dataset.open !== 'true';
      fold.dataset.open = open ? 'true' : 'false';
      head.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
    return outer;
  }
  /* pendingRefusal is shared state in ./src/state.js, written through setPendingRefusal. */
  /* The plate carries the short reason plus the engine's own line, and one door. Both lines come from
     the error frame the host wrote; the prompt that failed is kept so Retry repeats exactly it. */
  let refusalDetail = '';
  let refusedPrompt = '';

  const writeRefusal = (reason, detail) => {
    setPendingRefusal(reason);
    refusalDetail = String(detail || '').trim();
  };

  const draftSetter = (ta, value) => {
    const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set;
    if (setter) setter.call(ta, value);
    else ta.value = value;
    ta.dispatchEvent(new Event('input', { bubbles: true }));
  };

  /* A failed turn hands the keyboard back. The draft is already gone from the transcript, so the
     field is emptied, the caret returns to it and Send is re-enabled in the same frame; without this
     the bar stays in Stop and the next message cannot be written. */
  function resetComposerAfterFailure() {
    const ta = document.querySelector('.st-composer textarea') || document.querySelector('textarea');
    if (ta) {
      draftSetter(ta, '');
      ta.focus();
    }
    if (enableSend) enableSend();
  }

  /* Retry is one door, not a retry loop: it puts the same prompt back and presses Send once. A host
     that still has no weights is reported instead of hammered. */
  function retryRefused() {
    if (!refusedPrompt) return;
    const ta = document.querySelector('.st-composer textarea') || document.querySelector('textarea');
    if (!ta) return;
    draftSetter(ta, refusedPrompt);
    ta.focus();
    if (enableSend) enableSend();
    const bar = document.querySelector('.st-composer__bar');
    const button = bar ? Array.from(bar.querySelectorAll('button')).find((b) => /^(send|stop)$/i.test(str(b.textContent).trim())) : null;
    if (!button || button.disabled) {
      flashComposerNote('Retry: the engine has no weights to raise yet.');
      return;
    }
    button.click();
  }

  const deltaText = (frame) => {
    const direct = frame.text || (frame.delta && frame.delta.content) || frame.delta ||
      (frame.choices && frame.choices[0] && frame.choices[0].delta && frame.choices[0].delta.content) ||
      frame.content || '';
    return typeof direct === 'string' ? direct : '';
  };

  const thinkingText = (frame) => {
    const direct = frame.reasoning || (frame.delta && frame.delta.reasoning_content) ||
      (frame.choices && frame.choices[0] && frame.choices[0].delta && frame.choices[0].delta.reasoning_content) || '';
    return typeof direct === 'string' ? direct : '';
  };

  let replyBox = null;

  function replyTarget() {
    const rows = [...document.querySelectorAll('.st-msg--assistant')];
    // The newest assistant row whose bubble carries no text of its own is the reply this stream
    // belongs to; once the frame paints real text, the overlay stands down by itself.
    for (let i = rows.length - 1; i >= 0; i--) {
      const bubble = rows[i].querySelector('.st-bubble');
      if (!bubble) continue;
      if (bubble.textContent.trim()) continue;
      return bubble;
    }
    return null;
  }

  /* A refusal has to be readable even when the turn never produced an assistant row: an autostart
     that died while the engine was being raised ends before any bubble exists, and a plate with no
     host would be thrown away - the user would see their own message and then silence. The last user
     row carries the plate instead, so the reason sits directly under the prompt that failed. */
  function refusalTarget() {
    const rows = [...document.querySelectorAll('.st-msg--user')];
    for (let i = rows.length - 1; i >= 0; i--) {
      if (rows[i].querySelector('.st-bubble')) return rows[i];
    }
    const any = [...document.querySelectorAll('.st-msg')];
    if (any.length) return any[any.length - 1].parentElement || any[any.length - 1];
    const list = document.querySelector('.st-messages') || document.querySelector('main');
    return list || document.body;
  }

  /* The plate markup, built once for both hosts: an empty assistant bubble, or - when the turn died
     before any bubble existed - the user row that carries the failed prompt. */
  function paintRefusalInto(box) {
    box.className = 'error-notice';
    box.dataset.unstrataRefusal = 'true';
    box.setAttribute('role', 'alert');
    box.textContent = '';
    const reason = document.createElement('span');
    reason.className = 'unstrata-refusal__reason';
    reason.textContent = pendingRefusal;
    box.appendChild(reason);
    if (refusalDetail) {
      const detail = document.createElement('span');
      detail.className = 'unstrata-refusal__detail';
      detail.textContent = refusalDetail;
      box.appendChild(detail);
    }
    if (refusedPrompt) {
      const retry = document.createElement('button');
      retry.className = 'unstrata-refusal__retry';
      retry.type = 'button';
      retry.textContent = 'Retry';
      retry.title = 'Send the same prompt again';
      retry.addEventListener('click', retryRefused);
      box.appendChild(retry);
    }
    document.documentElement.dataset.unstrataRefusal = pendingRefusal.slice(0, 200);
  }

  /* The answer's own numbers, kept OUT of the DOM on purpose: the frame repaints bubbles and would drop a
     span this layer inserted inside one, and a re-painted bubble loses any attribute it did not build. So
     the closing frame of a stream writes tokensOut and durationMs into this map under the ID of the answer
     it answers, and transcriptFromRows puts them on the message when the chat is saved. A reload reads them
     back off the transcript file, which the host writes with whatever fields a message carries. */
  const ANSWER_MEASURES = new Map();

  function answerMeasures(sessionId) {
    if (!ANSWER_MEASURES.has(sessionId)) ANSWER_MEASURES.set(sessionId, new Map());
    return ANSWER_MEASURES.get(sessionId);
  }

  function recordAnswerMeasure(sessionId, answerId, measure) {
    /* Fix 11 (2026-11-24): the key is the message, never a position. A measure with no message to name is
       dropped rather than parked on whatever row happens to sit at that index. */
    const id = str(answerId);
    if (!sessionId || !id) return;
    const tokensOut = num(obj(measure).tokensOut, 0);
    const durationMs = num(obj(measure).durationMs, 0);
    if (tokensOut <= 0 && durationMs <= 0) return;
    const perSession = answerMeasures(sessionId);
    perSession.set(id, { tokensOut, durationMs });
    // One long-lived window must not grow this map forever: the oldest answers of a session are
    // saved and their measures read back off the transcript file, so keeping the newest 512 per
    // session is enough for every save this layer itself drives.
    if (perSession.size > 512) {
      for (const key of [...perSession.keys()].slice(0, perSession.size - 512)) perSession.delete(key);
    }
  }

  /* Which answer the current stream is writing, named as soon as it has a row. `streamRow` exists only
     once the first token has been anchored, so the name is taken then: the row already wears its id when
     the frame built it from a message object (messageRow in ./native.js stamps data-msg-id), and when it
     did not, this mints one that BOTH the measure map and the saved record use. One stream at a time, so
     one name in flight is enough; captureStream clears it before the next send. */
  let answerSeq = 0;
  let measureAnswerId = '';
  function bindMeasureId() {
    if (measureAnswerId) return measureAnswerId;
    if (!streamRow) return '';
    measureAnswerId = str(streamRow.dataset.msgId) || `a${Date.now().toString(36)}-${(answerSeq += 1)}`;
    streamRow.dataset.msgId = measureAnswerId;
    return measureAnswerId;
  }

  function paintReply() {
    if (!pendingAnswer && !pendingThinking && !pendingRefusal) {
      if (replyBox) { unanchor(replyBox); replyBox = null; }
      return;
    }
    const bubble = replyTarget();
    if (!bubble) {
      if (pendingRefusal) {
        // No bubble to hang the plate on: pin it under the prompt that failed instead of dropping it.
        if (!replyBox) {
          replyBox = document.createElement('div');
          mount(replyBox);
        }
        anchor(replyBox, refusalTarget);
        paintRefusalInto(replyBox);
        return;
      }
      if (replyBox) { unanchor(replyBox); replyBox = null; }
      pendingAnswer = ''; pendingThinking = ''; thinkingOpenedAt = 0; setPendingRefusal('');
      pendingEditEntries.length = 0; pendingEditBar = null;
      refusalDetail = ''; refusedPrompt = '';
      return;
    }
    if (!replyBox) {
      replyBox = document.createElement('div');
      mount(replyBox);
    }
    /* The streamed answer is appended INSIDE the empty bubble it belongs to, so the bubble grows
       with the reply instead of carrying a plate pinned over it. A zero-height wrapper cannot
       swallow the text: the block is a block in flow with its own line metrics. */
    anchor(replyBox, replyTarget);
    if (pendingRefusal) {
      paintRefusalInto(replyBox);
      return;
    }
    replyBox.className = 'unstrata-answer';
    replyBox.dataset.unstrataAnswer = 'true';
    // A row that is still receiving tokens is not a finished version yet: foldVersions leaves it
    // alone until the stream closes, otherwise every chunk would become a new version.
    streamRow = replyBox.closest('.st-msg');
    // The row this stream owns is named the moment it exists, so a closing frame that lands before the
    // transcript is ever read still finds the message it belongs to.
    bindMeasureId();
    replyBox.removeAttribute('role');
    let think = replyBox.querySelector('.unstrata-answer__thinking');
    if (pendingThinking && !think) {
      think = thinkingBlock();
      thinkingOpenedAt = Date.now();
      replyBox.insertBefore(think, replyBox.firstChild);
    }
    if (think) {
      // The mark says this fold belongs to the stream that is open right now, so the sheet can pulse
      // its head while reasoning arrives; ./src/state.js clears every mark when the stream closes.
      think.dataset.streamLiveMark = streamLive ? 'true' : 'false';
      const thinkingBody = think.querySelector('.unstrata-answer__thinking-body');
      if (thinkingBody) thinkingBody.textContent = pendingThinking;
      /* Phase 4.2: the caption lives in its own span now, so refreshing the seconds never wipes
         the glyph and the chevron that ride the same bar. */
      const head = think.querySelector('.unstrata-answer__thinking-head');
      const caption = head && head.querySelector('.unstrata-answer__thinking-caption');
      if (caption) caption.textContent = thinkingCaption();
      /* Once the answer's tokens begin the fold settles into a clean one-line pill: the reasoning
         has been watched, and the answer is what meets the eye. One click on the head reopens the
         full reasoning inside its bounded internal scroll. The settled marker lives on the live DOM
         only; a reopened transcript repaints the fold in its resting clamp. */
      if (pendingAnswer && think.dataset.settled !== 'true') {
        think.dataset.settled = 'true';
        const collapse = think.querySelector('.unstrata-answer__thinking-fold');
        if (collapse) { collapse.dataset.open = 'false'; delete collapse.dataset.live; }
        think.dataset.open = 'false';
        if (head) head.setAttribute('aria-expanded', 'false');
      }
    }
    let body = replyBox.querySelector('.unstrata-answer__text');
    if (!body) {
      body = document.createElement('div');
      body.className = 'unstrata-answer__text';
      replyBox.appendChild(body);
    }
    renderText(body, pendingAnswer);
    /* AUDIT2-T02 / Stage 4: one report bar for the turn's file edits, under the answer text and
       outside the Thinking fold above. The bar is rebuilt only when the turn's edit count changes,
       so the repaint that follows a new token does not throw away a bar the person opened. */
    if (pendingEditEntries.length && pendingEditBar && pendingEditBar.dataset.count !== String(pendingEditEntries.length)) {
      pendingEditBar = null;
    }
    if (pendingEditEntries.length && !pendingEditBar) {
      pendingEditBar = turnEditBar(pendingEditEntries);
      if (pendingEditBar) {
        pendingEditBar.dataset.count = String(pendingEditEntries.length);
        replyBox.appendChild(pendingEditBar);
      }
    }
    document.documentElement.dataset.unstrataAnswer = pendingAnswer.slice(0, 200);
  }

  async function captureStream(res) {
    pendingAnswer = ''; pendingThinking = ''; thinkingOpenedAt = 0; setPendingRefusal('');
    pendingEditEntries.length = 0; pendingEditBar = null;
    refusalDetail = '';
    refusedPrompt = String(draftBeforeSend || '').trim();
    setStreamLive(true);
    /* The answer's own clock and its own name. The clock starts here, so a stream that never sends a
       closing frame still reports the time it actually took. The name replaces the old turn count -
       `document.querySelectorAll('.st-msg--user').length` at the moment of the send - which moved under
       an edit, a hidden ghost row or a re-painted transcript and parked the numbers on another message. */
    const measureSessionId = currentSessionId();
    measureAnswerId = '';
    // Performance Package 1: a fresh send starts clean. A retry card from an earlier stream must not
    // leak into an unrelated turn; it is consumed by this run's continuation, or it dies here.
    streamFacts.loopRetry = null;
    const streamStartedAt = Date.now();
    let reportedTokens = 0;
    let reportedDuration = 0;
    // Task I.2: the watchdog measures frames, not response headers. Headers alone mean nothing -
    // a host that opens the stream and then goes silent is exactly the case this catches.
    setFramesSeen(0);
    /* Dedup invariant: a packet is applied once per (message_id, chunk_seq). The proxy forwards the
       same chunk twice - once as a frame frame, once as an OpenAI frame - and a packet replayed after
       a reconnect arrives with the same pair. Without this the bubble renders the text twice and the
       screen flashes empty between the two copies. A frame carrying no sequence number is NOT deduped:
       ordinary deltas have no id, and dropping them would cut the answer off. */
    const streamSeen = new Set();
    /* Stage 4A: the text channel this stream has committed to - '' until the first words land, then
       'typed' or 'openai'. The two copies of every chunk may carry no sequence number, so the
       channel is the dedup that survives an out-of-order arrival. */
    let contentChannel = '';
    /* Tool asks that arrive as structure rather than text: the OpenAI `tool_calls` field, in a delta
       or on the finishing frame. They feed the same dispatcher as the `<tool_call>` tag. */
    const openaiToolCalls = [];
    const packetKey = (frame) => {
      const msgId = frame.message_id ?? frame.id;
      const seq = frame.chunk_seq ?? frame.seq ?? frame.index;
      if (typeof msgId !== 'string' || !msgId || seq === undefined || seq === null) { return null; }
      return `${msgId}|${seq}`;
    };
    // The proxy sends each chunk twice on purpose: a frame frame `{"type":"delta","text":...}` and
    // an OpenAI frame `data: {"choices":[{"delta": ...}]}`. Once a typed frame has arrived, the SSE
    // line carries the SAME text, so it must not be counted again - otherwise the bubble shows the
    // reply twice ("WorkingWorking"). A stream that carries only OpenAI frames is still read.
    let sawTypedFrame = false;
    /* The host's cut frame ends this read at once: the runner is aborted so the tool loop's own
       checks stop the next round, and the reader leaves the socket instead of painting past the cut. */
    let hostCut = false;
    const take = (line) => {
      /* An SSE comment line (a leading colon) is a keep-alive, not a frame: the host holds a cold
         engine's socket open with them while the port binds. Count them as stall-watch arrivals so
         a legitimate cold load is never falsely cut - the same rule the native send reader keeps. */
      if (line.startsWith(':')) {
        stallFrame(false);
        return;
      }
      const payload = line.startsWith('data:') ? line.slice(5).trim() : line.trim();
      if (!payload || payload === '[DONE]') return;
      let frame = null;
      try { frame = JSON.parse(payload); } catch { return; }
      if (!frame || typeof frame !== 'object') return;
      consumeTurnStatusFrame(frame);
      /* The host's cut frame - the StreamedBody stop marker, or the FrameBody done carrying the
         stopped flag - says this turn was cut somewhere this view did not cut it (the stall watch
         posts /api/chat/stop without touching this run). Abort the runner so no pending tool round
         runs on; the loop's own aborted checks end the turn cleanly. A completed turn's done frame
         never carries the stopped flag, so this can only fire on a real cut. */
      if (frame.stop === true || (frame.type === 'done' && frame.stopped === true)) {
        hostCut = true;
        runner.aborted = true;
        runner.haltedReason = 'stopped by the host';
        runner.abortController.abort();
        return;
      }
      const key = packetKey(frame);
      if (key) {
        if (streamSeen.has(key)) return;
        streamSeen.add(key);
        // P0.3: the dedup window is bounded. A replay only ever lands near the chunk it belongs to,
        // so the oldest keys are dropped instead of accumulating one entry per token in window memory.
        if (streamSeen.size > BUFFER_CAP) streamSeen.clear();
      }
      setFramesSeen(framesSeen + 1);
      // Every parsed frame is an arrival for the stall watch: heartbeats and meta frames stand the
      // cold window down, and the content branches below open the mid-generation gap window.
      stallFrame(false);
      // Task 4.2: the first chunk is the proof the engine is alive, so the timeout gate comes off in
      // the same frame - the spinner is allowed back the moment tokens really move.
      document.documentElement.dataset.unstrataTimeout = 'false';
      const kind = typeof frame.type === 'string' ? frame.type : '';
      if (kind === 'error') {
        // The host writes `error` as the human sentence and `message` as the engine's own line; the
        // plate shows both, so the reason is readable and the detail is still there.
        const reason = String(frame.error || frame.message || 'The engine refused the request');
        const detail = String(frame.message || '').trim();
        const where = String(frame.engine || '').trim();
        const state = String(frame.status ?? '').trim();
        let extra = detail;
        if (where) extra = `${extra}\nengine: ${where}`;
        if (state) extra = `${extra}\nengine state: ${state}`;
        writeRefusal(reason, extra.trim());
        return;
      }
      if (kind === 'loop_detected') {
        /* Performance Package 1: the entropy watchdog proved a degenerate loop and cut the upstream.
           The partial answer stays as it is; the card's gentle frequency penalty is inherited by the
           next continuation request, and the person is told why the answer stopped. */
        if (frame.retry) streamFacts.loopRetry = frame.retry;
        flashComposerNote('Entropy watchdog: the model fell into a repeated loop and the stream was cut; the next ask carries a gentle frequency penalty.');
        return;
      }
      if (kind === 'delta' || kind === 'reasoning') sawTypedFrame = true;
      else if (!kind && sawTypedFrame) return;
      /* The frame that closes a stream carries the host's own numbers for this answer. They are recorded,
         not painted here: the bubble belongs to the frame, and the numbers ride onto the saved message. */
      if (kind === 'done') {
        reportedTokens = num(frame.tokensOut, 0);
        reportedDuration = num(frame.durationMs, 0);
        recordAnswerMeasure(measureSessionId, bindMeasureId(), {
          tokensOut: reportedTokens,
          durationMs: reportedDuration > 0 ? reportedDuration : (Date.now() - streamStartedAt)
        });
      }
      // ---- the fence reads the tool traffic before any of it can become reply text ----
      // The engine's MCP loop announces a call (`event: "call"`) and hands back its result
      // (`event: "result"`) in the `unstrata_mcp` field of a chunk; a typed `mcp` frame is the same thing.
      const mcp = frame.unstrata_mcp || (kind === 'mcp' ? frame : null);
      if (mcp) {
        if (mcp.event === 'call') {
          const sig = toolSig(mcp.name, mcp.arguments);
          if (sig === lastToolSig) {
            // The same command again: it is not run, the loop is blocked, and the reason lands in the bubble.
            setToolLoopBlocked( true);
            setPendingRefusal(JSON.stringify({ error: LOOP_NOTE }));
            // Repeating the prompt would run the same command again, so this plate has no door.
            refusedPrompt = '';
            refusalDetail = '';
            return;
          }
          setLastToolSig( sig);
        }
        if (mcp.event === 'result' && typeof mcp.text === 'string' && mcp.text.length > TOOL_RESULT_CAP) {
          mcp.text = guardToolResult(mcp.text);
          mcp.chars = mcp.text.length;
          mcp.truncated = true;
        }
        // A result that reports a file change becomes its own card in the transcript. The read of the
        // payload happens here, in the fence that already owns tool traffic, so nothing about a tool
        // reply ever reaches the answer text by accident.
        if (mcp.event === 'result') noteToolResult(mcp);
      }
      const finish = (frame.choices && frame.choices[0] && frame.choices[0].finish_reason) || frame.finish_reason;
      /* Phase 9, items 4 and 5: the first stream records the same facts the loop reads, so a turn that ran
         out of tokens or out of room is answered with the right repair on its first continuation instead
         of its second. */
      if (typeof finish === 'string' && finish) streamFacts.finishReason = finish;
      if (num(frame.contextMax, 0) > 0) streamFacts.contextMax = num(frame.contextMax, 0);
      if (num(frame.usedTokens, 0) > 0) streamFacts.usedTokens = num(frame.usedTokens, 0);
      if (finish === 'tool_calls') {
        setAgentTurns(agentTurns + 1);
        if (agentTurns >= MAX_AGENT_TURNS) setToolLoopBlocked(true);
      }
      // A frame that names a call is collected here; the dispatcher runs once the stream has closed.
      const calls = (frame.choices && frame.choices[0] && (frame.choices[0].delta?.tool_calls || frame.choices[0].tool_calls))
        || frame.tool_calls;
      if (Array.isArray(calls)) {
        for (const c of calls) {
          const fn = obj(obj(c).function);
          const name = str(obj(c).name || fn.name);
          if (!name) continue;
          openaiToolCalls.push({ name, args: jsonMaybe(str(fn.arguments ?? obj(c).arguments)) || {} });
        }
      }
      // A plan/goal frame is the task list, not reply text. It feeds the same block the /plan and
      // /goal commands open; nothing of it ever enters the bubble.
      if (kind === 'plan' || kind === 'goal') {
        addTasks(taskLines(frame.text || ''));
        openTasks('frame');
        return;
      }
      if (kind && kind !== 'delta' && kind !== 'reasoning') return;
      /* Stage 4A - the double-text fix. The proxy sends each chunk twice on purpose: once as a typed
         frame and once as an OpenAI frame, carrying the SAME words. The sequence-number dedup above
         only catches the copies when both carry an id, so the text channel is exclusive: the first
         channel that contributes words owns the bubble for the whole stream, and the other channel's
         copies are dropped even when they arrive FIRST. Without this a stream whose OpenAI frame
         lands before its typed frame rendered every word twice - the prompt echoed back to back in
         the bubble. `contentChannel` lives beside `streamSeen`, one per stream. */
      if (kind === 'reasoning') {
        if (contentChannel !== 'openai') {
          pendingThinking += String(frame.text || '');
          contentChannel = 'typed';
          if (String(frame.text || '').length) stallFrame(true);
        }
        return;
      }
      if (kind === 'delta') {
        if (contentChannel !== 'openai') {
          pendingAnswer += String(frame.text || '');
          contentChannel = 'typed';
          if (String(frame.text || '').length) stallFrame(true);
        }
        return;
      }
      // An OpenAI chunk may carry both halves at once: content into the answer, thinking into
      // the reasoning block. Neither key is read as the other, and a typed frame that already owns
      // the channel closes the door on this copy too.
      if (contentChannel !== 'typed') {
        const openThink = thinkingText(frame);
        const openDelta = deltaText(frame);
        pendingThinking += openThink;
        pendingAnswer += openDelta;
        contentChannel = 'openai';
        if (openThink || openDelta) stallFrame(true);
      }
    };
    try {
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      for (;;) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buf += dec.decode(chunk.value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop();
        for (const line of lines) take(line);
        paintReply();
        if (hostCut) break;
      }
      take(buf);
    } catch {
      // A socket that dies mid-turn is a turn that ENDED. The plate, not an empty bubble, is what
      // the person sees; the composer is handed back in the same frame.
      stallDisarm();
      paintReply();
      setStreamLive(false);
      streamRow = null;
      if (!pendingAnswer && !pendingThinking && !pendingRefusal) {
        writeRefusal('The stream closed before the first token', '');
      }
      paintReply();
      if (pendingRefusal) resetComposerAfterFailure();
      return;
    }
    paintReply();
    setStreamLive(false);
    // The turn is over: the stall watch has nothing left to guard, and a late frame from a dying
    // socket must never re-arm it.
    stallDisarm();
    streamRow = null;
    // A stream that closed without a `done` frame still took real time; record the wall clock so the
    // answer is not left without a number, and leave the tokens out rather than guessing them.
    if (reportedDuration === 0) {
      recordAnswerMeasure(measureSessionId, bindMeasureId(), {
        tokensOut: reportedTokens,
        durationMs: Date.now() - streamStartedAt
      });
    }
    if (pendingRefusal) resetComposerAfterFailure();
    /* The ask is executed only once the stream has closed: while tokens are arriving the bubble is
     * still being written, and a tool result painted mid-stream would cut the answer off. The
     * continuation replaces the raw `<tool_call>` text in the same bubble. */
    // Stream capture is observational only. The native send loop owns tool execution and continuation.
    // Task C2.2: the answer landed. The cue plays asynchronously, so a window that is not focused
    // still hears it; nothing here waits on the audio.
    void cueComplete();
    let painting = false;
    /* P0.3: one paint per wake, and the watcher stands down WHILE the paint runs. the frame owns the
       bubble and clears foreign children on its next render, so the reply is re-painted on every
       render until the frame paints its own text; the observer never sees this layer's own work. */
    /* Records are COALESCED, never dropped: a token burst or the frame's start-up mount hands this watcher
       hundreds of subtree records in one tick, and a walk that stopped at a fixed count threw the
       first of them away. Every record is collected and the paint below runs once per frame whatever
       the burst says. The bound limits the hidden root CHECK only - a batch larger than it is the frame's
       own work, so the paint runs for it rather than being skipped. */
    let pendingTargets = [];
    let paintQueued = false;
    const ISLAND_SCAN_CAP = 200;
    const paintGuarded = () => {
      if (painting) return;
      painting = true;
      watcher.disconnect();
      try { paintReply(); } finally {
        painting = false;
        if (pendingAnswer || pendingThinking || pendingRefusal) {
          watcher.observe(document.body, { subtree: true, childList: true });
        }
      }
    };
    const watcher = new MutationObserver((records) => {
      for (const rec of records) pendingTargets.push(rec.target);
      if (paintQueued) return;
      paintQueued = true;
      requestAnimationFrame(() => {
        paintQueued = false;
        const targets = pendingTargets;
        pendingTargets = [];
        if (targets.length <= ISLAND_SCAN_CAP && targets.every((t) => fromIsland(t))) return;
        paintGuarded();
        if (!pendingAnswer && !pendingThinking && !pendingRefusal) watcher.disconnect();
      });
    });
    watcher.observe(document.body, { subtree: true, childList: true });
  }

  async function collectStream(res) {
    let answer = '';
    let thinking = '';
    let sawTypedFrame = false;
    // Each stream answers for itself: a card from the previous one was already inherited or dropped.
    streamFacts.loopRetry = null;
    streamFacts.reasoningOnly = false;
    /* The host's cut frame ends this read at once: the runner is aborted so the tool loop's own
       checks stop the next round, and the reader leaves the socket instead of collecting past it. */
    let hostCut = false;
    const take = (line) => {
      // An SSE comment line (a leading colon) is a keep-alive, not a frame: the same rule the
      // native send reader and the capture reader keep, so a cold-engine comment never reaches
      // the JSON parse below.
      if (line.startsWith(':')) return;
      const payload = line.startsWith('data:') ? line.slice(5).trim() : line.trim();
      if (!payload || payload === '[DONE]') return;
      let frame = null;
      try { frame = JSON.parse(payload); } catch { return; }
      if (!frame || typeof frame !== 'object') return;
      consumeTurnStatusFrame(frame);
      /* Same rule as the capture reader: the stop marker or the done-with-stopped flag is a cut. */
      if (frame.stop === true || (frame.type === 'done' && frame.stopped === true)) {
        hostCut = true;
        runner.aborted = true;
        runner.haltedReason = 'stopped by the host';
        runner.abortController.abort();
        return;
      }
      const kind = typeof frame.type === 'string' ? frame.type : '';
      if (kind === 'error') { streamFacts.errored = true; return; }
      if (kind === 'loop_detected') { if (frame.retry) streamFacts.loopRetry = frame.retry; return; }
      if (kind === 'plan' || kind === 'goal') return;
      if (kind === 'reasoning') { thinking += String(frame.text || ''); return; }
      if (kind === 'delta') { answer += String(frame.text || ''); return; }
      /* Phase 9, items 4 and 5: the facts the loop needs to decide what to do next. Why the model
         stopped (a token limit and a stop are different problems), the window the engine says it serves,
         and how much of it the last turn used. */
      if (typeof frame.finish_reason === 'string' && frame.finish_reason) streamFacts.finishReason = frame.finish_reason;
      if (num(frame.contextMax, 0) > 0) streamFacts.contextMax = num(frame.contextMax, 0);
      if (num(frame.usedTokens, 0) > 0) streamFacts.usedTokens = num(frame.usedTokens, 0);
      const usage = obj(frame.usage);
      if (num(usage.total_tokens, 0) > 0) streamFacts.usedTokens = num(usage.total_tokens, 0);
      if (kind === 'delta' || kind === 'reasoning') sawTypedFrame = true;
      else if (!kind && sawTypedFrame) return;
      thinking += thinkingText(frame);
      answer += deltaText(frame);
    };
    try {
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      for (;;) {
        const chunk = await reader.read();
        if (chunk.done) break;
        buf += dec.decode(chunk.value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop();
        for (const line of lines) take(line);
        if (hostCut) break;
      }
      take(buf);
    } catch { streamFacts.socketDropped = true; return answer; }
    /* A reasoning-only turn - the model spent its thinking budget and returned no content. The loop uses
       this to retry with an ephemeral nudge instead of showing the raw thinking as the answer. */
    streamFacts.reasoningOnly = !answer.trim() && Boolean(thinking.trim());
    return answer || thinking;
  }

  const KATEX_CHUNK = '/assets/katex-Dl3zUnAN.js';
  const KATEX_CSS = '/assets/katex-DKXwt1Yq.css';
  let katexToString = null;
  let katexTried = false;

  function loadKatex() {
    if (katexTried) return;
    katexTried = true;
    /* This is a bundled asset, not a host route: the stylesheet is read as text and dropped into the
       render layer, so it keeps its own fetch rather than the JSON transport in ./src/api-client.js. */
    void fetch(KATEX_CSS, { cache: 'no-store' })
      .then((r) => (r.ok ? r.text() : ''))
      .then((text) => {
        if (!text) return;
        const sheet = document.createElement('style');
        sheet.textContent = text;
        layer.appendChild(sheet);
      })
      .catch(() => {});
    void import(KATEX_CHUNK)
      .then((mod) => {
        const fn = mod && (mod.renderToString || (mod.default && mod.default.renderToString));
        if (typeof fn === 'function') katexToString = fn;
      })
      .catch(() => {});
  }

  const MATH_SPLIT = /(```[\s\S]*?```)|(\$\$[\s\S]+?\$\$)|(\$[^$\n]+?\$)/g;

  function mathPiece(source, display) {
    const span = document.createElement('span');
    span.className = display ? 'unstrata-math unstrata-math--display' : 'unstrata-math';
    const body = source.startsWith('$$') ? source.slice(2, -2) : source.slice(1, -1);
    if (katexToString) {
      try {
        // The one innerHTML in this file, and the reason is the trust boundary: the bytes handed to
        // it are KaTeX's own sanitized HTML output - the bundled library parses the formula, refuses
        // unsafe commands (trust: false), bounds expansion (maxSize, maxExpand) and escapes every
        // character it keeps. Raw model text never reaches this line; it reaches the line below, as
        // textContent, when KaTeX refuses the formula.
        span.innerHTML = katexToString(body, {
          displayMode: display,
          throwOnError: false,
          strict: 'ignore',
          trust: false,
          maxSize: 30,
          maxExpand: 500,
        });
        return span;
      } catch { /* fall through to the raw source */ }
    }
    span.textContent = source;
    return span;
  }

  /* The native markdown writer paints formulas through this one door (./markdown.js's hook): while
     the bundled chunk loads, a `$...$` run stays the raw source it looks like; once KaTeX answers,
     the same formatter paints the real thing. One formatter, two renderers, no second copy. */
  setMathFormatter((source) => mathPiece(source, String(source).startsWith('$$')));

  function renderText(el, text) {
    el.textContent = '';
    if (!text) return;
    let last = 0;
    MATH_SPLIT.lastIndex = 0;
    let match = null;
    for (;;) {
      match = MATH_SPLIT.exec(text);
      if (!match) break;
      if (match.index > last) el.appendChild(document.createTextNode(text.slice(last, match.index)));
      if (match[1]) {
        /* A fenced run inside a text node is a code CARD, not a word of code: it keeps `.unstrata-code`,
           the one class this sheet styles as a block (display block, its own hairline, `pre` inside).
           The fence markers themselves and the language the opener named are punctuation of the source,
           not content, so they are cut before the text lands - a card that still prints its own ``` and
           `python` is a card showing its scaffolding. */
        const code = document.createElement('code');
        code.className = 'unstrata-code';
        code.textContent = match[1]
          .replace(/^```[ \t]*[A-Za-z0-9+#._-]*[ \t]*\r?\n?/, '')
          .replace(/\r?\n?```[ \t]*$/, '');
        el.appendChild(code);
      } else {
        el.appendChild(mathPiece(match[2] || match[3], !!match[2]));
      }
      last = match.index + match[0].length;
    }
    if (last < text.length) el.appendChild(document.createTextNode(text.slice(last)));
  }

  /* Which diff cards a transcript has open is a view choice the host stores (`diffOpen` in
     data\ui_prefs.json), keyed by the short signature of the card's message. The words of the diff stay
     in the session; only the open flag travels. */
  const readDiffOpen = () => obj(uiPref('diffOpen'));
  const writeDiffOpen = (map) => { void writeUiPref('diffOpen', map); };

  const signature = (text) => {
    let h = 5381;
    for (let i = 0; i < text.length; i++) h = (h * 33 + text.charCodeAt(i)) ^ 0;
    return `s${h >>> 0}`;
  };

  function parseDiff(text) {
    const rows = [];
    let adds = 0;
    let dels = 0;
    let file = '';
    for (const line of String(text || '').split('\n')) {
      if (line.startsWith('+++ ') || line.startsWith('--- ')) {
        const name = line.slice(4).trim();
        if (name && name !== '/dev/null') file = file || name;
        rows.push(['meta', line]);
        continue;
      }
      if (line.startsWith('diff --git') || line.startsWith('index ')) { rows.push(['meta', line]); continue; }
      if (line.startsWith('@@')) { rows.push(['hunk', line]); continue; }
      if (line.startsWith('+')) { adds += 1; rows.push(['add', line]); continue; }
      if (line.startsWith('-')) { dels += 1; rows.push(['del', line]); continue; }
      rows.push(['ctx', line]);
    }
    return { rows, adds, dels, file };
  }

  function looksLikeDiff(pre) {
    const code = pre.querySelector('code') || pre;
    if (/language-diff|lang-diff|\bdiff\b/i.test(String(code.className || ''))) return true;
    const lines = String(pre.textContent || '').split('\n');
    if (lines.length < 2) return false;
    if (lines[0].startsWith('diff --git')) return true;
    let adds = 0;
    let dels = 0;
    for (const line of lines) {
      if (line.startsWith('+') && !line.startsWith('+++')) adds += 1;
      else if (line.startsWith('-') && !line.startsWith('---')) dels += 1;
    }
    return adds >= 1 && dels >= 1;
  }

  const diffViews = new Map();

  /* A fenced block gets one quiet bar under it: the language the fence named, and a door that puts the
     block's own text on the clipboard. The bar is an island - it is built here, placed next to the block
     it belongs to, and taken out when that block leaves. Nothing in the frame's tree is rewritten, and a
     block that reads as a diff keeps its fold instead of a copy bar, because a patch is read, not pasted. */
  const copyBars = new Map();

  const codeLang = (pre) => {
    const code = pre.querySelector('code') || pre;
    const named = String(code.className || '').match(/language-([a-z0-9+#.]+)/i);
    return named ? named[1] : 'code';
  };

  function paintCodeCopy(live) {
    for (const pre of live) {
      if (fromIsland(pre) || pre.dataset.unstrataDiff) continue;
      /* The bar rides as a DIRECT child of the bubble, beside the whole block it serves - not inside
         the card. bubbleText skips island nodes by their direct-child ignore mark, and a bar nested
         one level deeper (inside the card, once the code rides in a `pre`) would slip past that mark
         and read its own labels - language, Copy, Show all - as the answer's words, which the version
         store then counts as a fresh generation and hides the bubble's own content behind. */
      const bubble = pre.closest('.st-bubble');
      let block = pre;
      if (bubble) {
        while (block.parentElement && block.parentElement !== bubble) block = block.parentElement;
      }
      const host = block.parentElement || pre.parentElement;
      if (!host) continue;
      let bar = copyBars.get(pre);
      if (!bar) {
        bar = document.createElement('div');
        bar.className = 'st-code__bar';
        mount(bar);
        const lang = document.createElement('span');
        lang.className = 'st-code__lang xs muted';
        lang.textContent = codeLang(pre);
        const door = document.createElement('button');
        door.type = 'button';
        door.className = 'st-code__copy xs';
        door.textContent = 'Copy';
        door.addEventListener('click', () => {
          const source = String(pre.textContent || '');
          const done = (label) => {
            door.textContent = label;
            setTimeout(() => { door.textContent = 'Copy'; }, 1600);
          };
          if (!navigator.clipboard || !navigator.clipboard.writeText) {
            done('No clipboard');
            return;
          }
          navigator.clipboard.writeText(source).then(
            () => done('Copied'),
            () => done('Copy failed'),
          );
        });
        /* A long block starts folded behind its own door (UI Overhaul 1): sixteen rows of code are
           already a wall inside a bubble, so the door opens or closes the clip and the bar keeps
           its language figure and Copy door either way. A short block never sees the door. */
        const lineCount = String(pre.textContent || '').split('\n').length;
        if (lineCount > 16) {
          const foldDoor = document.createElement('button');
          foldDoor.type = 'button';
          foldDoor.className = 'st-code__fold xs';
          foldDoor.textContent = 'Show all';
          pre.dataset.tall = 'true';
          foldDoor.addEventListener('click', () => {
            const tall = pre.dataset.tall === 'true';
            pre.dataset.tall = tall ? 'false' : 'true';
            foldDoor.textContent = tall ? 'Show all' : 'Show less';
          });
          bar.append(lang, foldDoor, door);
        } else {
          bar.append(lang, door);
        }
        copyBars.set(pre, bar);
      }
      // Night Stage A: the bar is the HEAD of the code frame, not a plate under it: it sits directly
      // BEFORE its block, so the language label and the Copy door ride above the code inside one
      // rounded card (the CSS joins bar and card with a shared border and zero gap). The check stays
      // idempotent: a bar that drifted is moved back in front of its block, never duplicated, and the
      // bar remains a direct child of the bubble so the transcript reader's island skip holds.
      if (bar.parentElement !== host || bar.nextSibling !== block) {
        host.insertBefore(bar, block);
      }
    }
    for (const [pre, bar] of Array.from(copyBars)) {
      if (!live.has(pre) || !document.contains(pre)) {
        if (bar.parentElement) bar.parentElement.removeChild(bar);
        copyBars.delete(pre);
      }
    }
  }

  function paintDiffViews() {
    const blocks = [...document.querySelectorAll('.st-msg .st-bubble pre, .st-msg .st-code pre')];
    const live = new Set(blocks);
    for (const pre of blocks) {
      if (fromIsland(pre)) continue;
      if (!looksLikeDiff(pre)) {
        if (pre.dataset.unstrataDiff) {
          delete pre.dataset.unstrataDiff;
          const stale = diffViews.get(pre);
          if (stale) { unanchor(stale); diffViews.delete(pre); }
        }
        continue;
      }
      const source = String(pre.textContent || '');
      const parsed = parseDiff(source);
      const key = parsed.file || signature(source);
      pre.dataset.unstrataDiff = 'true';
      let view = diffViews.get(pre);
      if (!view) {
        view = document.createElement('details');
        view.className = 'unstrata-diff-view';
        view.dataset.key = key;
        mount(view);
        view.addEventListener('toggle', () => {
          const map = readDiffOpen();
          map[key] = view.open;
          writeDiffOpen(map);
        });
        diffViews.set(pre, view);
      }
      // The body is rebuilt only when the block changed; a re-render of the same text keeps the
      // scroll position inside an open block and does not re-parse every frame.
      const sig = `${key}::${parsed.adds}:${parsed.dels}:${parsed.rows.length}`;
      if (view.dataset.sig !== sig) {
        view.dataset.sig = sig;
        view.dataset.file = parsed.file || '';
        view.textContent = '';
        /* Stage 9.7c-C3 part 2: the head row gains a chevron, and a shut card keeps a five-line
           preview of its own first rows - the summary is the one part of a closed details element
           the browser still paints, so the preview lives inside it and CSS hides it when open. The
           open state, its persistence and the counts are exactly what they were. */
        const summary = document.createElement('summary');
        summary.className = 'unstrata-diff-view__summary';
        const head = document.createElement('div');
        head.className = 'unstrata-diff-view__head';
        const name = document.createElement('span');
        name.className = 'unstrata-diff-view__file';
        name.textContent = parsed.file || 'Diff changes';
        const counts = document.createElement('span');
        counts.className = 'unstrata-diff-view__counts';
        counts.textContent = `(+${parsed.adds} / -${parsed.dels})`;
        const chevron = spriteIcon('i-chevron', 12);
        chevron.classList.add('unstrata-diff-view__chevron');
        head.append(name, counts, chevron);
        summary.appendChild(head);
        const preview = document.createElement('div');
        preview.className = 'unstrata-diff-view__preview';
        for (const [kind, line] of parsed.rows.slice(0, 5)) {
          const row = document.createElement('span');
          row.className = `unstrata-diff-line unstrata-diff-line--${kind}`;
          row.textContent = line;
          preview.appendChild(row);
        }
        summary.appendChild(preview);
        const body = document.createElement('pre');
        body.className = 'unstrata-diff-view__body';
        for (const [kind, line] of parsed.rows) {
          const row = document.createElement('span');
          row.className = `unstrata-diff-line unstrata-diff-line--${kind}`;
          row.textContent = line;
          body.appendChild(row);
        }
        view.append(summary, body);
      }
      view.open = readDiffOpen()[key] !== false;
      /* The island is appended into the bubble that carries the block, so the fold sits in the
         answer's own flow, right where the fenced block was. */
      anchor(view, () => pre.parentElement || pre);
    }
    for (const [pre, view] of Array.from(diffViews)) {
      if (!live.has(pre)) {
        unanchor(view);
        diffViews.delete(pre);
      }
    }
    paintCodeCopy(live);
  }

  /* AUDIT2-T02 / Stage 4: the per-edit card is gone. The turn's edits travel as one report bar
     (./chat-file-drawer.js) and every file it lists opens the right-side drawer, so the diff body
     lives in one place per file instead of one card per edit. */

  /* The open flags arrive with the host's answer, so the folds repaint from it; nothing here posts a
     default, which would erase a fold the person left open. */
  document.addEventListener('unstrata-prefs', () => paintDiffViews());

  const MAX_VERSIONS = 8;

  function scrubThoughtText(text) {
    if (!text) return '';
    let out = String(text);
    out = out.replace(/<think[^>]*>[\s\S]*?<\/think>/gi, '');
    out = out.replace(/<thinking[^>]*>[\s\S]*?<\/thinking>/gi, '');
    out = out.replace(/<\/?think[^>]*>/gi, '');
    out = out.replace(/<\/?thinking[^>]*>/gi, '');
    return out.replace(/\n{3,}/g, '\n\n').trim();
  }


  /* The model's clock. One line on the WIRE copy of the last user message only: earlier turns stay
     byte-identical, so the KV prefix of the dialogue is not invalidated, and the transcript on disk
     never carries the stamp. A turn that already carries one is never stamped twice. This is the only
     place the sentence is written - the entry patch and the native send both call it, so a turn cannot
     arrive at the engine without a clock or with two of them. */
  const dateStamp = (ms) => {
    const d = new Date(ms);
    return `${pad2(d.getDate())}.${pad2(d.getMonth() + 1)}.${d.getFullYear()}`;
  };
  const localTimeStamp = (ms) => `[Local time: ${dateStamp(ms)} ${clockOf(ms)}]`;


  /* The bubble's own text, minus the thinking block that sits inside it. */
  function bubbleText(row) {
    const bubble = row.querySelector('.st-bubble');
    if (!bubble) return '';
    let out = '';
    for (const node of bubble.childNodes) {
      if (node.nodeType !== 1) { out += node.textContent || ''; continue; }
      if (node.classList.contains('unstrata-answer__thinking')) continue;
      if (node.classList.contains('unstrata-answer')) {
        const body = node.querySelector('.unstrata-answer__text');
        out += body ? str(body.textContent) : '';
        continue;
      }
      /* The island layers that paint inside a bubble - the version being read and the inline editor -
         are not the bubble's own words. Reading them as text is what made one answer fold into three
         versions: the painted alternative rode inside the bubble while the next fold pass counted it
         as a fresh generation. */
      if (node.dataset && node.dataset.unstrataIgnore === 'true') continue;
      out += node.textContent || '';
    }
    return out;
  }

  /* streamLive is shared state in ./src/state.js, written through setStreamLive. */
  let streamRow = null;

  function turnRows() {
    const groups = new Map();
    let turn = 0;
    for (const row of document.querySelectorAll('.st-msg')) {
      if (row.dataset.unstrataGhost === '1') continue;
      if (streamLive && row === streamRow) continue;
      if (row.classList.contains('st-msg--user')) { turn += 1; continue; }
      if (!row.classList.contains('st-msg--assistant')) continue;
      const t = Math.max(turn, 1);
      const list = groups.get(t) || [];
      list.push(row);
      groups.set(t, list);
    }
    return groups;
  }

  const versionBars = new Map();
  const versionPaints = new Map();

  function buildVersionBar(turn, key) {
    const bar = document.createElement('div');
    bar.className = 'unstrata-versions';
    bar.dataset.key = key;
    const prev = document.createElement('button');
    prev.className = 'unstrata-versions__step unstrata-versions__prev';
    prev.type = 'button';
    prev.textContent = '\u2039';
    prev.setAttribute('aria-label', 'Previous version');
    const count = document.createElement('span');
    count.className = 'unstrata-versions__count';
    const next = document.createElement('button');
    next.className = 'unstrata-versions__step unstrata-versions__next';
    next.type = 'button';
    next.textContent = '\u203a';
    next.setAttribute('aria-label', 'Next version');
    const regen = document.createElement('button');
    regen.className = 'unstrata-versions__regen';
    regen.type = 'button';
    /* A circular arrow, not a word on a plate: the door is the same borderless glyph family as Copy,
       Edit and Delete it rides beside. The sentence it performs stays on the button as its accessible
       name and its tooltip, so the door is announced and titled without painting a pill. */
    regen.setAttribute('aria-label', 'Regenerate this answer');
    regen.title = 'Regenerate this answer';
    regen.appendChild(spriteIcon('i-refresh', 14));
    /* the trash rides on the same plate as the arrows. It is a button of this layer, appended
       into the plate this layer built - no frame node is touched. */
    const del = document.createElement('button');
    del.className = 'unstrata-version-delete';
    del.type = 'button';
    del.setAttribute('aria-label', 'Delete this version');
    del.title = 'Delete the version you are reading';
    del.appendChild(spriteIcon('i-trash', 14));
    prev.addEventListener('click', (event) => { event.preventDefault(); event.stopPropagation(); stepVersion(key, -1); });
    next.addEventListener('click', (event) => { event.preventDefault(); event.stopPropagation(); stepVersion(key, 1); });
    regen.addEventListener('click', (event) => { event.preventDefault(); event.stopPropagation(); void regenerateVersion(turn); });
    del.addEventListener('click', (event) => { event.preventDefault(); event.stopPropagation(); void deleteVersion(key, turn); });
    bar.dataset.turn = String(turn);
    bar.append(prev, count, next, regen, del);
    mount(bar);
    return bar;
  }

  function updateVersionBar(bar, entry) {
    // The count is data on the bar, so CSS can drop a plate that has nothing to switch between.
    bar.dataset.count = String(entry.versions.length);
    const count = bar.querySelector('.unstrata-versions__count');
    if (count) count.textContent = `${entry.active + 1} / ${entry.versions.length}`;
    const prev = bar.querySelector('.unstrata-versions__prev');
    const next = bar.querySelector('.unstrata-versions__next');
    if (prev) prev.disabled = entry.active === 0;
    if (next) next.disabled = entry.active === entry.versions.length - 1;
    /* the trash answers only where deleting is safe - more than one version, and this turn is
       the last assistant turn of the branch. Deleting a version of an older turn would rewrite an
       answer the following turns were built on, which is how orphan branches are made. */
    const del = bar.querySelector('.unstrata-version-delete');
    if (del) {
      const turn = Number(bar.dataset.turn);
      const last = lastAssistantTurn();
      const deletable = entry.versions.length > 1 && Number.isFinite(turn) && turn >= last;
      del.disabled = !deletable;
      del.hidden = entry.versions.length <= 1;
      del.title = deletable
        ? 'Delete the version you are reading'
        : entry.versions.length <= 1 ? 'This answer has one version' : 'Only the last answer can be trimmed';
    }
  }

  function lastAssistantTurn() {
    let last = 0;
    for (const [turn, list] of turnRows()) {
      if (list.length && turn > last) last = turn;
    }
    return last;
  }


  function stepVersion(key, delta) {
    const entry = versionStore.get(key);
    if (!entry || entry.versions.length < 2) return;
    const next = Math.min(entry.versions.length - 1, Math.max(0, entry.active + delta));
    if (next === entry.active) return;
    entry.active = next;
    saveVersionStore();
    foldVersions();
  }

  function historyThroughTurn(turn) {
    const out = [];
    let t = 0;
    for (const row of document.querySelectorAll('.st-msg')) {
      if (row.dataset.unstrataGhost === '1') continue;
      const isUser = row.classList.contains('st-msg--user');
      const isAssistant = row.classList.contains('st-msg--assistant');
      if (!isUser && !isAssistant) continue;
      if (isUser) {
        t += 1;
        if (t > turn) break;
        const text = bubbleText(row);
        if (text.trim()) out.push({ role: 'user', content: text });
        continue;
      }
      if (t > turn) break;
      if (t === turn) continue; // the answer being regenerated is not part of the request
      const text = activeText(turnKey(currentSessionId(), t)) || bubbleText(row);
      if (text.trim()) out.push({ role: 'assistant', content: text });
    }
    return out;
  }

  async function regenerateVersion(turn) {
    /* Wave 9: a regeneration never races the stream that is already writing this window - the
       answer in flight belongs to the transcript, and a second stream over it would interleave.
       streamLive is the state module's live boolean, not a function: calling it threw a TypeError
       on the door's first line, so the regenerate button silently did nothing. */
    if (streamLive) return;
    const key = turnKey(currentSessionId(), turn);
    const entry = versionStore.get(key);
    if (!entry) return;
    const history = historyThroughTurn(turn);
    if (!history.length || obj(history[history.length - 1]).role !== 'user') return;
    const inspector = readInspector();
    const messages = inspector.system.trim()
      ? [{ role: 'system', content: inspector.system.trim() }, ...history]
      : history;
    const payload = {
      model: str(obj(lastChatPayload).model) || 'unstrata',
      /* The real session id, so a per-session Stop reaches this regeneration stream. The raw
         currentSessionId() is used, not a placeholder: an empty id makes the stream stateless. */
      sessionId: currentSessionId(),
      messages,
      // The same envelope as every other chat path, from chatSettingsEnvelope (./src/state.js).
      ...chatSettingsEnvelope(inspector),
      stream: true,
    };
    let res = null;
    try {
      res = await authorizedFetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(payload),
      });
    } catch { return; }
    if (!res || !res.ok) return;
    noteThinkingDepth(res);
    const text = await collectStream(res);
    if (!text.trim()) return;
    entry.versions.push(text);
    if (entry.versions.length > MAX_VERSIONS) entry.versions = entry.versions.slice(entry.versions.length - MAX_VERSIONS);
    entry.active = entry.versions.length - 1;
    saveVersionStore();
    foldVersions();
    /* Wave 9: a regenerated answer replaces the turn it sits on, and everything built after it
       goes with it. The rows after this turn's answer go ghost, the version store and the stored
       transcript cut at this turn, and the orphaned checkpoints of the removed turns go with the
       cutoff - the same truncation an edit applies, from the other door. */
    const rows = Array.from(document.querySelectorAll('.st-msg'));
    let seenUser = 0;
    let userRow = null;
    for (const r of rows) {
      /* Ghost rows are skipped here for the same reason turnRows and turnOfUserRow skip them: the
         bar's turn number counts LIVE user rows only. Counting the ghosts as well picked a wrong
         user row after an edit had ghosted rows - the regenerate then ghosted the very answer it
         was replacing, and the stepper never reached a second version on screen. */
      if (r.dataset.unstrataGhost === '1') continue;
      if (r.classList.contains('st-msg--user')) {
        seenUser += 1;
        if (seenUser === turn) userRow = r;
      }
    }
    let ghosted = false;
    if (userRow) {
      let pastAnswer = false;
      for (const r of rows) {
        if (r === userRow) { pastAnswer = true; continue; }
        if (!pastAnswer) continue;
        if (!ghosted && r.classList.contains('st-msg--assistant')) { ghosted = true; continue; }
        if (ghosted) {
          r.dataset.unstrataGhost = '1';
          rememberDropped(r);
        }
      }
    }
    pruneVersionStore(turn + 1);
    /* The cutoff is the replaced turn's own user-message birth: `turn` counts user rows from one,
       so the zero-based reader of that birth is userMessageAt(turn - 1). */
    void pruneCheckpointsAfter(userMessageAt(turn - 1));
    void persistTranscript();
    /* The in-flight edit bar belongs to the turn that was just replaced: a stale bar over a
       ghosted answer is a control for work that no longer exists. */
    pendingEditEntries.length = 0;
    pendingEditBar = null;
  }

  const DIGEST_TAG = '[CONVERSATION_DIGEST]';

  /* Fix 3 (2026-11-24): a message's clock and its cost ride on the row that shows them. A transcript
     rebuilt from the DOM used to carry role and content only, so the first save after a reload dropped
     the minute the answer was given and the tokens it took - the file ended up with rows that have
     "at" and rows that do not, and the meta line under such a message printed nothing. The row wears
     id, at, tokensOut, durationMs and contextMax (stamped in messageRow, ./native.js), and this copies
     what is there. Nothing is invented: a row that wears no clock is saved without one, and the host
     stamps it with the UTC time of the write. */
  function withStamps(row, record) {
    const id = str(row.dataset.msgId);
    if (id) record.id = id;
    const at = str(row.dataset.at);
    if (at) record.at = at;
    for (const key of ['tokensOut', 'durationMs', 'contextMax', 'tokS', 'ppts']) {
      const n = num(row.dataset[key], 0);
      if (n > 0) record[key] = n;
    }
    /* AUDIT2-T02: the edit cards travel with the message. The numbers are the host's own - the write
       door answers with what it changed - so a transcript reloaded from disk paints the same cards in
       the same order without reading a single file again. */
    const edits = jsonMaybe(str(row.dataset.edits));
    if (Array.isArray(edits) && edits.length) record.edits = edits;
    /* The activity ledger travels with the row the same way the edit counts do: a transcript reloaded
       from disk repaints the whole turn bar - edits, reads, commands, searches - from these bytes. */
    const activity = jsonMaybe(str(row.dataset.activity));
    if (Array.isArray(activity) && activity.length) record.activity = activity;
    /* The web sources travel with the row the same way: a transcript rebuilt from the DOM keeps the
       chips under a web-grounded answer instead of dropping them on the next save. */
    const webSources = jsonMaybe(str(row.dataset.webSources));
    if (Array.isArray(webSources) && webSources.length) record.webSources = webSources;
    /* Phase 4.2: the reasoning text and its elapsed time travel with the row, so a transcript
       rebuilt from the DOM keeps the fold instead of dropping it on the next save. */
    const thought = str(row.dataset.thinking);
    if (thought) record.thinking = thought;
    const thinkMs = num(row.dataset.thinkingMs, 0);
    if (thinkMs > 0) record.thinkingMs = thinkMs;
    return record;
  }

  function transcriptFromRows() {
    const out = [];
    let turn = 0;
    /* The answer's numbers live in this map, not in the DOM: the frame repaints bubbles and would drop a
       span this layer added inside one. The stream handler records tokensOut and durationMs under the id
       of the answer it wrote when the closing frame lands, and the row that is being written now is
       skipped here anyway. The lookup is by that id, so a measure can only land on its own message. */
    const measured = answerMeasures(currentSessionId());
    for (const row of document.querySelectorAll('.st-msg')) {
      if (row.dataset.unstrataGhost === '1') continue;
      const isUser = row.classList.contains('st-msg--user');
      const isAssistant = row.classList.contains('st-msg--assistant');
      if (!isUser && !isAssistant) continue;
      if (isUser) {
        turn += 1;
        const text = bubbleText(row);
        if (text.trim()) out.push(withStamps(row, { role: 'user', content: text }));
        continue;
      }
      if (streamLive && row === streamRow) continue;
      if (out.length && obj(out[out.length - 1]).role === 'assistant') continue;
      const text = activeText(turnKey(currentSessionId(), turn)) || bubbleText(row);
      if (!text.trim()) continue;
      const record = withStamps(row, { role: 'assistant', content: text });
      const measure = obj(measured.get(str(row.dataset.msgId)));
      if (num(measure.tokensOut, 0) > 0) record.tokensOut = num(measure.tokensOut, 0);
      if (num(measure.durationMs, 0) > 0) record.durationMs = num(measure.durationMs, 0);
      out.push(record);
    }
    return out;
  }

  function saveGlyph() {
    const glyph = svgIcon([
      'M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z',
      'M17 21v-8H7v8',
      'M7 3v5h8',
    ]);
    glyph.style.width = '16px';
    glyph.style.height = '16px';
    return glyph;
  }

  function composerField() {
    return document.querySelector('.st-composer textarea')
      || document.querySelector('.composer textarea')
      || document.querySelector('textarea.st-input')
      || document.querySelector('textarea');
  }

  function setComposerText(text) {
    const field = composerField();
    if (!field) return;
    const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set;
    if (setter) setter.call(field, text);
    else field.value = text;
    field.dispatchEvent(new Event('input', { bubbles: true }));
    field.focus();
  }

  const editButtons = new Map();


  /* ---------- editing a sent prompt, in place ----------
     The pencil opens the editor where the message stands: the bubble's own text becomes an editable
     textarea carrying Save & Send and Cancel, so the person rewrites the sentence inside its context
     instead of watching it fly away to the composer. Cancel closes the box and the message is exactly
     as it was - nothing moved, nothing was sent. Save & Send retires this turn's old text and every
     row after it (they were built on the prompt being replaced), then rides the frame's own Send door
     with the edited text, so the completion starts through the same path a typed message takes. */
  let openEditor = null; // { row, close } for the one bubble being edited right now

  function closeUserEditor() {
    if (!openEditor) return;
    const editor = openEditor;
    openEditor = null;
    editor.close();
  }

  function editUserMessage(row) {
    if (openEditor && openEditor.row === row) { closeUserEditor(); return; }
    closeUserEditor();
    const bubble = row.querySelector('.st-bubble');
    if (!bubble) return;
    const original = bubbleText(row);
    if (!original.trim()) return;
    const editor = document.createElement('div');
    editor.className = 'unstrata-msg-editor';
    const ta = document.createElement('textarea');
    ta.className = 'unstrata-msg-editor__input';
    ta.setAttribute('aria-label', 'Edit this message');
    ta.value = original;
    const doors = document.createElement('div');
    doors.className = 'unstrata-msg-editor__doors';
    const save = document.createElement('button');
    save.className = 'unstrata-msg-editor__save';
    save.type = 'button';
    save.textContent = 'Save & Send';
    const cancel = document.createElement('button');
    cancel.className = 'unstrata-msg-editor__cancel';
    cancel.type = 'button';
    cancel.textContent = 'Cancel';
    doors.append(save, cancel);
    editor.append(ta, doors);
    mount(editor);
    const close = () => {
      unanchor(editor);
      row.dataset.unstrataOverride = '0';
    };
    openEditor = { row, close };
    // The bubble keeps its box; its own text steps aside (the override rule) and the editor wears it.
    row.dataset.unstrataOverride = '1';
    anchor(editor, () => row.querySelector('.st-bubble') || row);
    const autosize = () => {
      ta.style.height = 'auto';
      ta.style.height = `${Math.min(320, Math.max(56, ta.scrollHeight))}px`;
    };
    ta.addEventListener('input', autosize);
    autosize();
    ta.focus();
    ta.setSelectionRange(ta.value.length, ta.value.length);
    cancel.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      closeUserEditor();
    });
    ta.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        closeUserEditor();
        return;
      }
      if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        event.stopPropagation();
        save.click();
      }
    });
    save.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      const text = str(ta.value).trim();
      if (!text) { closeUserEditor(); return; }
      const turn = turnOfUserRow(row);
      // The rewritten turn takes its tail with it: everything after was built on the old prompt.
      let cut = false;
      for (const r of document.querySelectorAll('.st-msg')) {
        if (r === row) cut = true;
        if (cut) {
          r.dataset.unstrataGhost = '1';
          rememberDropped(r);
        }
      }
      /* Wave 9: the checkpoints of the removed turns are orphaned by this edit; the host prunes
         every checkpoint born at or after the edited message's own birth, and the fold repaints.
         The cutoff is the edited turn's OWN birth - `turn` counts user rows from one, so the
         zero-based reader of that birth is userMessageAt(turn - 1) - and it is read BEFORE the
         store cut: the truncation drops the very message that carries the stamp, and a cutoff
         read afterwards is always zero, which prunes nothing. */
      const cutoffAt = userMessageAt(turn - 1);
      setTranscriptCut(turn > 0 ? turn - 1 : 0);
      pruneVersionStore(turn);
      pruneStoredSession(transcriptCut);
      void pruneCheckpointsAfter(cutoffAt);
      closeUserEditor();
      foldVersions();
      // The edited prompt is the message: it rides the frame's own Send door, so a Save & Send is a
      // send in every sense - same stream, same stamps, same transcript write as a typed one.
      setComposerText(text);
      enableSend();
      const sendDoor = document.querySelector('.st-composer .st-btn--primary');
      if (sendDoor && !sendDoor.disabled) sendDoor.click();
    });
  }

  /* ---------- the message footer: one horizontal row of doors ----------
     Every door a message answers to rides ONE row under the bubble, beside the minute the message
     was given: Copy on both sides, Edit and Delete on the user's, the branch stepper and Regenerate
     on the assistant's. The row is this layer's own node anchored to the frame's message row - never
     a child of the bubble's text container, so a repaint of the answer cannot drop a door, and never
     a stack: the row is flex-row nowrap, so doors sit shoulder to shoulder at every width. */
  const msgFooters = new Map();
  const copyButtons = new Map();
  const deleteButtons = new Map();
   const quoteButtons = new Map();

   /* The Quote door: stages this message for the next turn. The words are read by ./src/native.js
      from the selection when one lives inside the row, else from the message's own visible text -
      this layer only raises the event and never touches the quote itself. */
   function buildQuoteButton(row) {
     const btn = document.createElement('button');
     btn.className = 'unstrata-msg-quote';
     btn.type = 'button';
     btn.setAttribute('aria-label', 'Quote this message');
     btn.title = 'Quote this message in the next turn';
     btn.appendChild(spriteIcon('i-chat', 14));
     btn.addEventListener('click', (event) => {
       event.preventDefault();
       event.stopPropagation();
       document.dispatchEvent(new CustomEvent('unstrata-quote', { detail: { row } }));
     });
     mount(btn);
     return btn;
   }

  function buildCopyButton(row) {
    const btn = document.createElement('button');
    btn.className = 'unstrata-msg-copy';
    btn.type = 'button';
    btn.setAttribute('aria-label', 'Copy this message');
    btn.title = 'Copy the message text';
    btn.appendChild(spriteIcon('i-copy', 14));
    btn.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      void copyMessage(row, btn);
    });
    mount(btn);
    return btn;
  }

  async function copyMessage(row, btn) {
    const text = bubbleText(row);
    let ok = false;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        ok = true;
      }
    } catch { ok = false; }
    if (!ok) {
      // The WebView can refuse the async clipboard outside a gesture; the classic path through a
      // detached textarea still answers inside this one click.
      try {
        const hold = document.createElement('textarea');
        hold.value = text;
        hold.setAttribute('readonly', 'true');
        hold.style.position = 'fixed';
        hold.style.opacity = '0';
        document.body.appendChild(hold);
        hold.select();
        ok = document.execCommand('copy');
        document.body.removeChild(hold);
      } catch { ok = false; }
    }
    if (!btn.isConnected) return;
    // The checkmark is the answer: the glyph swaps for one and back, no toast, no noise.
    btn.textContent = '';
    btn.appendChild(spriteIcon(ok ? 'i-check' : 'i-x', 14));
    btn.dataset.copied = ok ? 'true' : 'false';
    btn.title = ok ? 'Copied' : 'Copy failed';
    setTimeout(() => {
      if (!btn.isConnected) return;
      btn.textContent = '';
      btn.appendChild(spriteIcon('i-copy', 14));
      btn.dataset.copied = 'false';
      btn.title = 'Copy the message text';
    }, 1600);
  }

  function buildEditButton(row) {
    const btn = document.createElement('button');
    btn.className = 'unstrata-msg-edit';
    btn.type = 'button';
    btn.setAttribute('aria-label', 'Edit this message');
    btn.title = 'Edit and resend';
    btn.appendChild(spriteIcon('i-pencil', 14));
    btn.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      editUserMessage(row);
    });
    mount(btn);
    return btn;
  }

  function buildDeleteButton(row) {
    const btn = document.createElement('button');
    btn.className = 'unstrata-msg-delete';
    btn.type = 'button';
    btn.setAttribute('aria-label', 'Delete this turn and everything after it');
    btn.title = 'Delete this turn and everything after it';
    btn.appendChild(spriteIcon('i-trash', 14));
    btn.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      void deleteTurn(row);
    });
    mount(btn);
    return btn;
  }

  function ensureFooter(row) {
    let footer = msgFooters.get(row);
    if (!footer) {
      footer = row.querySelector(':scope > .unstrata-msg-actions');
      if (!footer) {
        footer = document.createElement('div');
        footer.className = 'unstrata-msg-actions';
        mount(footer);
      }
      msgFooters.set(row, footer);
      showSoft(footer);
    }
    let copy = copyButtons.get(row);
    if (!copy) {
      copy = footer.querySelector('.unstrata-msg-copy') || buildCopyButton(row);
      copyButtons.set(row, copy);
    }
    if (copy.parentElement !== footer) footer.appendChild(copy);
    /* The quote door rides beside Copy on every message - a model answer and the
       person's own are both worth quoting, and the next turn is where the quote lands. */
    let quote = quoteButtons.get(row);
    if (!quote) {
      quote = footer.querySelector('.unstrata-msg-quote') || buildQuoteButton(row);
      quoteButtons.set(row, quote);
    }
    if (quote.parentElement !== footer) footer.appendChild(quote);
    const isUser = row.classList.contains('st-msg--user');
    if (isUser) {
      let edit = editButtons.get(row);
      if (!edit) {
        edit = footer.querySelector('.unstrata-msg-edit') || buildEditButton(row);
        editButtons.set(row, edit);
      }
      if (edit.parentElement !== footer) footer.appendChild(edit);
      let del = deleteButtons.get(row);
      if (!del) {
        del = footer.querySelector('.unstrata-msg-delete') || buildDeleteButton(row);
        deleteButtons.set(row, del);
      }
      if (del.parentElement !== footer) footer.appendChild(del);
    } else {
      const edit = editButtons.get(row);
      if (edit) {
        if (edit.parentElement) edit.parentElement.removeChild(edit);
        editButtons.delete(row);
      }
      const del = deleteButtons.get(row);
      if (del) {
        if (del.parentElement) del.parentElement.removeChild(del);
        deleteButtons.delete(row);
      }
    }
    /* One timestamp per message. The frame's own meta line already prints "18:00:00 - 24 Nov"
       under the bubble; this footer used to add a second bare clock beside the doors, so every
       message read its minute twice. The duplicate is gone, and any leftover node from an earlier
       paint is swept here so a reopened chat cannot show it either. */
    const stamp = footer.querySelector('.unstrata-msg-time');
    if (stamp) footer.removeChild(stamp);
    anchor(footer, () => row);
    return footer;
  }

function paintUserEdits() {
    // One painter owns the footer for every message row, user and assistant alike.
    for (const row of document.querySelectorAll('.st-msg')) {
      if (row.dataset.unstrataGhost === '1') continue;
      if (!row.classList.contains('st-msg--user') && !row.classList.contains('st-msg--assistant')) continue;
      ensureFooter(row);
    }
    // Rows that lost their place - ghosted or repainted away - lose the footer and every door on it.
    for (const [row, footer] of msgFooters) {
      if (row.isConnected && row.dataset.unstrataGhost !== '1') continue;
      unanchor(footer);
      msgFooters.delete(row);
      copyButtons.delete(row);
      editButtons.delete(row);
      deleteButtons.delete(row);
    }
  }

function paintUserDeletes() {
    // The footer painter above is idempotent and paints both doors; this pass is the same sweep
    // under its other name, kept because the refresh paths call the pair.
    paintUserEdits();
  }

  let renameBox = null;

  function titleElement() {
    /* The candidates are walked in order and the FIRST one that actually holds a title wins. This
       matters on a chat screen: `.chat-toolbar__conversation` is the toolbar row the frame builds
       there, and it carries no title of its own (only the tools at its right edge), so picking it and
       then looking inside used to answer null and leave the rename door unarmed. The words the person
       reads - `.main__head__title` on this build, an `h1` on the other shells - are the target, and
       whichever candidate owns them is the head this feature should ask. */
    const candidates = [
      '.chat-toolbar__conversation',
      '.main__head',
      '.screen__head',
      'header',
    ];
    const inner = 'h1, .main__head__title, .screen__title, [class*="title"]';
    for (const selector of candidates) {
      const head = document.querySelector(selector);
      if (!head) continue;
      const found = head.querySelector(inner);
      if (found) return found;
    }
    return null;
  }

  function paintTitle(el, title) {
    if (!el) return;
    let painted = false;
    const walk = (node) => {
      for (const child of node.childNodes) {
        if (child === renameBox || fromIsland(child)) continue;
        if (child.nodeType === 3) {
          child.nodeValue = painted ? '' : title;
          painted = true;
          continue;
        }
        if (child.nodeType === 1) walk(child);
      }
    };
    walk(el);
  }

  async function sendTitle(method, id, title) {
    /* A rename is one named record, so it rides the transport rule in ./src/api-client.js rather than
       opening its own socket: the host answers PATCH for this named record, and its own sentence
       is what the rename box shows. */
    const path = `/api/sessions/${encodeURIComponent(id)}/title`;
    const answer = method === 'PATCH'
      ? await api.patch(path, { title })
      : await api.post(path, { title });
    if (!answer) return { ok: false, status: 0, note: 'the host is not answering' };
    if (answer.ok === false) {
      return { ok: false, status: Number(answer.status) || 0, note: str(answer.error) || 'the host refused this request' };
    }
    const payload = obj(answer);
    return { ok: true, status: 200, note: str(payload.error) || str(payload.note) || '' };
  }

  function renameFailed(reason) {
    if (!renameBox) return;
    renameBox.dataset.error = 'true';
    renameBox.title = reason;
  }

  /* Open the field on the title's own axis. The title element is looked up here rather than captured:
     the frame can repaint its heading, and a rename that began on a node the frame replaced would write
     the new name into a detached element. */
  function beginRename() {
    if (!renameBox) return;
    const el = titleElement();
    if (!el) return;
    renameBox.dataset.editing = 'true';
    const field = renameBox.querySelector('input');
    field.value = str(el.textContent).trim();
    field.focus();
    field.select();
  }

  function commitRename(input, current) {
    const title = input.value.trim();
    renameBox.dataset.editing = 'false';
    renameBox.dataset.error = 'false';
    // An unchanged name is not a write: nothing is sent, nothing is rewritten.
    if (!title || title === current) { input.value = current; return; }
    input.value = title;
    paintTitle(titleElement(), title);
    const id = currentSessionId();
    // The header this window holds carries the new name until the host confirms the write; there is no
    // browser copy of the list to rewrite. The rail belongs to ./src/native.js, so it is told to repaint
    // rather than painted from here.
    if (id) rememberSession(id, sessionBody(id), title);
    document.dispatchEvent(new CustomEvent('unstrata-rail'));
    if (!id) { renameFailed('This chat has no id yet; the new name is kept locally.'); return; }
    void (async () => {
      const answer = await sendTitle('PATCH', id, title);
      if (!answer.ok) { renameFailed(`Title not stored: ${answer.status} ${answer.note}`); return; }
      renameBox.dataset.error = 'false';
    })();
  }

  function enableRename() {
    // Rename belongs to a chat only. On Monitor/Models the plate had no title to sit on,
    // so it turned into a floating black slab over the header.
    const hash = window.location.hash || '';
    const onChat = /^#\/chat/i.test(hash);
    if (!onChat) { if (renameBox) unanchor(renameBox); return; }
    const el = titleElement();
    if (!el) { if (renameBox) unanchor(renameBox); return; }
    if (!renameBox) {
      renameBox = document.createElement('div');
      renameBox.className = 'unstrata-rename-host';
      renameBox.dataset.editing = 'false';
      renameBox.dataset.error = 'false';
      /* UI Overhaul 2: the floating pencil and the diskette save button are gone from the header.
         The title itself is the editing door - a click on the words opens the field in place - and
         every settled turn already writes the session to disk, so the save tile had nothing left to
         save. The host keeps the input and the two dataset flags the sheet reads. */
      const input = document.createElement('input');
      input.className = 'unstrata-rename-input';
      input.type = 'text';
      input.setAttribute('aria-label', 'Chat title');
      /* The name on screen, read when it is asked for: the field's two doors and the click that opened
         it all need the title as it stands NOW, not as it stood when this box was first built. */
      const onScreen = () => str((titleElement() || el).textContent).trim();
      input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') { e.preventDefault(); commitRename(input, onScreen()); }
        // Escape cancels: the field goes back to the name that was on screen, nothing is sent.
        if (e.key === 'Escape') {
          input.value = onScreen();
          renameBox.dataset.editing = 'false';
          renameBox.dataset.error = 'false';
        }
      });
      input.addEventListener('blur', () => {
        if (renameBox.dataset.editing === 'true') commitRename(input, onScreen());
      });
      renameBox.append(input);
      mount(renameBox);
    }
    /* UI Overhaul 2: the field is anchored in the header's flow beside the title; the title shrinks
       alone at tight widths because nothing of it rides inside the shrinking box any more. */
    anchor(renameBox, () => document.querySelector('.unstrata-head-right'), 'prepend');
    /* The title is editable on click, not only on the pencil it carries: a person aiming at the words
       aims at the words. The arming is a data flag, so a repaint of the header cannot stack a second
       listener on the same node, and a click that lands on the pencil, the diskette or the open field is
       left to the handler that owns it. */
    if (el.dataset.unstrataRenameArmed !== 'true') {
      el.dataset.unstrataRenameArmed = 'true';
      el.title = 'Click to rename this chat';
      el.addEventListener('click', (event) => {
        const target = event.target;
        if (target && target.closest && target.closest('.unstrata-rename-host')) return;
        if (renameBox && renameBox.dataset.editing === 'true') return;
        event.preventDefault();
        event.stopPropagation();
        beginRename();
      });
    }
  }
  async function runSearch() {
    const box = buildSearch();
    const input = box.querySelector('.unstrata-search__input');
    const results = box.querySelector('.unstrata-search__results');
    const q = str(input.value).trim();
    results.textContent = '';
    if (!q) return;
    const scope = box.querySelector('.unstrata-capsule-pill[data-active="true"]')?.dataset.scope || 'chat';
    const data = obj(await api.post('/api/search', { q, scope, sessionId: currentSessionId() }));
    let hits = arr(data.matches);
    if (scope === 'chat' && !hits.length) {
      // A chat that was never written to the host has no file to search. The frames this window holds
      // are the only copy, so the search reads them rather than reporting nothing.
      const frames = [...sessionBody(currentSessionId()), ...transcriptFromRows()];
      const needle = q.toLowerCase();
      const seen = new Set();
      for (const m of frames) {
        const text = str(obj(m).content);
        if (!text.trim() || seen.has(text)) continue;
        seen.add(text);
        if (text.toLowerCase().includes(needle)) {
          hits.push({ file: 'chat in memory', line: '', text: text.slice(0, 240) });
        }
      }
    }
    if (!hits.length) {
      const empty = document.createElement('p');
      empty.className = 'unstrata-search__empty';
      empty.textContent = 'No match.';
      results.appendChild(empty);
      return;
    }
    for (const hit of hits.slice(0, 60)) {
      const row = document.createElement('div');
      row.className = 'unstrata-search__row';
      const where = document.createElement('span');
      where.className = 'unstrata-search__where';
      where.textContent = `${str(hit.file)}${hit.line ? `:${str(hit.line)}` : ''}`;
      const body = document.createElement('span');
      body.className = 'unstrata-search__text';
      body.textContent = str(hit.text);
      row.append(where, body);
      results.appendChild(row);
    }
  }
  function clearHotContext() {
    const id = currentSessionId() || 'current';
    const prefix = `${id}::`;
    let dropped = 0;
    for (const key of [...versionStore.keys()]) {
      if (key.startsWith(prefix)) { versionStore.delete(key); dropped += 1; }
    }
    saveVersionStore();
    pendingAnswer = ''; pendingThinking = ''; thinkingOpenedAt = 0; setPendingRefusal('');
    pendingEditEntries.length = 0; pendingEditBar = null;
    refusalDetail = ''; refusedPrompt = '';
    foldVersions();
    flashComposerNote(dropped
      ? `Context cleared: ${dropped} answer version(s) dropped. The chat file on disk is untouched.`
      : 'Context cleared. The chat file on disk is untouched.');
  }

  const TEXT_EXT = ['txt', 'md', 'rs', 'py', 'js', 'json', 'csv', 'log', 'toml', 'yaml'];
  // documents attach as extracted text, never as a picture. .docx and .xlsx are ZIP
  // containers, .pdf is read by this release's own extractor script.
  const DOC_EXT = ['pdf', 'docx', 'xlsx'];
  // pictures attach as pictures. The host embeds them through the encoder that sits beside
  // the weights, so they travel as image parts on the wire, never as text. The formats listed are the
  // ones the vision bridge accepts: jpeg/png/bmp/gif go straight in, webp/tiff/avif are converted to
  // PNG there. A picture is taken only when the host says this engine can take images.
  const IMAGE_EXT = ['png', 'jpg', 'jpeg', 'webp', 'gif', 'bmp', 'tif', 'tiff', 'avif'];
  const extOf = (name) => String(name).split('.').pop().toLowerCase();
  const isTextName = (name) => TEXT_EXT.includes(extOf(name));
  const isDocumentName = (name) => DOC_EXT.includes(extOf(name));
  const isImageName = (name) => IMAGE_EXT.includes(extOf(name));
  const ATTACH_NOTE = 'Text files attach as text: .txt, .md, .rs, .py, .js, .json, .csv, .log, .toml, .yaml. '
    + 'Documents attach as extracted text: .pdf, .docx, .xlsx. '
    + 'Pictures attach as pictures when the engine can take images: .png, .jpg, .webp, .gif, .bmp, .tif, .avif.';
  // A document that is bigger than this is refused before a byte of it is read: a 5 MB PDF would
  // spend the whole prompt budget on one attachment.
  const MAX_ATTACH_BYTES = 5 * 1024 * 1024;
  const OVER_SIZE_NOTE = 'File exceeds 5 MB limit. Please use smaller documents.';
  // a text file is injected whole into the prompt, so its own ceiling is far lower than the
  // document ceiling. 256 KB of text is roughly 60K tokens of context spent on one attachment; past
  // that the file is refused rather than injected.
  const TEXT_INJECT_BYTES = 256 * 1024;
  const TEXT_INJECT_NOTE = 'File exceeds 256 KB text injection limit.';
  /* A file that came from Explorer or the clipboard is not carried as words here: the draft keeps one
     line `Attached <path>` and the host reads the file at prompt-build time (api/attach.rs), so the
     session file on disk holds one line, never a copy of the document. `block` is what Remove pulls
     back out of the textarea; `thumb` is a canvas data URI for the card, never a file:/// address. */
  const attachedPaths = [];   // { name, block, path, thumb }
  /* Staged hand-offs still on the wire: the send path awaits these before it builds the turn, so an
     upload that has not landed yet cannot be sent as a path to a file the host has not written. */
  const pendingUploads = [];
  // Pictures are held apart from text on purpose: a text attachment is injected into the draft where
  // the operator can read it, a picture is bytes that only the wire carries. `attachedImages` holds
  // { name, dataUrl, size } and is spent the moment the turn goes out.
  const attachedImages = [];
  // A picture is bytes on the wire and a file the encoder reads; past this ceiling the file is refused
  // rather than half-sent, because a truncated embedding is worse than no picture.
  const MAX_IMAGE_BYTES = 6 * 1024 * 1024;
  const IMAGE_SIZE_NOTE = 'Image exceeds 6 MB limit. Please use a smaller picture.';
  // The refusal is the host's fact, not this layer's guess: engineVision comes from /api/engine, which
  // derives it from the mmproj beside the weights plus the encoder that reads it.
  const NO_VISION_NOTE = 'This engine cannot take images: the weights it runs have no vision file beside them. '
    + 'Place the model\'s mmproj .gguf next to its weights and raise the engine again. Nothing was sent.';

  const readImageData = (file) => new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => resolve('');
    reader.readAsDataURL(file);
  });

  async function attachImage(file) {
    if (!engineVision) {
      flashComposerNote(NO_VISION_NOTE);
      return false;
    }
    if (num(file.size, 0) > MAX_IMAGE_BYTES) {
      flashComposerNote(`${IMAGE_SIZE_NOTE} ${file.name} is ${Math.round(num(file.size, 0) / 1024)} KB.`);
      return false;
    }
    const dataUrl = await readImageData(file);
    if (!dataUrl.startsWith('data:image')) {
      flashComposerNote(`The file ${file.name} was not read as a picture; nothing was attached.`);
      return false;
    }
    attachedImages.push({ name: file.name, dataUrl, size: num(file.size, 0) });
    paintAttachments();
    return true;
  }
  const fileBlock = (name, content) => `\n\`\`\`${name}\n${content}\n\`\`\`\n`;

  const readTextFile = (file) => new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => resolve('');
    reader.readAsText(file);
  });

  function attachText(name, content) {
    const field = composerField();
    if (!field) return false;
    const block = fileBlock(name, content);
    setComposerText(String(field.value || '') + block);
    attachedFiles.push({ name, block });
    paintAttachments();
    return true;
  }

  async function zipReader(file) {
    const buffer = await file.arrayBuffer();
    const view = new DataView(buffer);
    const decode = (bytes) => new TextDecoder('utf-8').decode(bytes);
    // The central directory carries the sizes and the offset of each local header; a local header may
    // hold zeros when the writer used a data descriptor, so it is not trusted.
    let eocd = -1;
    for (let at = Math.max(0, buffer.byteLength - 640); at + 4 <= buffer.byteLength; at += 1) {
      if (view.getUint32(at, true) === 0x06054b50) { eocd = at; break; }
    }
    const entries = [];
    if (eocd !== -1) {
      const count = view.getUint16(eocd + 8, true);
      let at = view.getUint32(eocd + 16, true);
      for (let i = 0; i < count && at + 46 <= buffer.byteLength; i += 1) {
        if (view.getUint32(at, true) !== 0x02014b50) break;
        const method = view.getUint16(at + 10, true);
        const compressed = view.getUint32(at + 20, true);
        const nameLength = view.getUint16(at + 28, true);
        const extraLength = view.getUint16(at + 30, true);
        const commentLength = view.getUint16(at + 32, true);
        const localOffset = view.getUint32(at + 42, true);
        entries.push({ name: decode(buffer.slice(at + 46, at + 46 + nameLength)), method, compressed, localOffset });
        at += 46 + nameLength + extraLength + commentLength;
      }
    }
    const read = async (name) => {
      const found = entries.find((e) => e.name === name);
      if (!found) return '';
      const headerAt = found.localOffset;
      if (headerAt + 30 > buffer.byteLength) return '';
      const dataAt = headerAt + 30 + view.getUint16(headerAt + 26, true) + view.getUint16(headerAt + 28, true);
      const raw = buffer.slice(dataAt, dataAt + found.compressed);
      if (found.method === 0) return decode(raw);
      if (!window.DecompressionStream) return '';
      const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
      return decode(await new Response(stream).arrayBuffer());
    };
    return { entries, read };
  }

  const xmlTags = (xml, tag) => {
    const doc = new DOMParser().parseFromString(xml, 'application/xml');
    if (doc.getElementsByTagName('parsererror').length) return [];
    return [...doc.getElementsByTagName(tag)];
  };

  async function extractDocxText(file) {
    const zip = await zipReader(file);
    const xml = await zip.read('word/document.xml');
    if (!xml) return '';
    return xmlTags(xml, 'w:p')
      .map((para) => xmlTags(para, 'w:t').map((node) => node.textContent || '').join('').trim())
      .filter((line) => line)
      .join('\n');
  }

  async function extractXlsxText(file) {
    const zip = await zipReader(file);
    const shared = xmlTags(await zip.read('xl/sharedStrings.xml'), 'si')
      .map((si) => xmlTags(si, 't').map((node) => node.textContent || '').join(''));
    const sheets = zip.entries.filter((e) => e.name.startsWith('xl/worksheets/sheet') && e.name.endsWith('.xml')).length;
    const rows = [];
    for (let index = 1; index <= sheets; index += 1) {
      const xml = await zip.read(`xl/worksheets/sheet${index}.xml`);
      if (!xml) continue;
      for (const row of xmlTags(xml, 'row')) {
        const cells = xmlTags(row, 'c').map((cell) => {
          const kind = cell.getAttribute('t');
          const value = cell.getElementsByTagName('v')[0];
          const inline = cell.getElementsByTagName('is')[0];
          if (kind === 's' && value) return shared[Number(value.textContent)] || '';
          if (inline) return xmlTags(inline, 't').map((node) => node.textContent || '').join('');
          return value ? String(value.textContent || '') : '';
        });
        if (cells.some((cell) => cell !== '')) rows.push(cells.join(','));
      }
    }
    if (rows.length) return rows.join('\n');
    return shared.filter((s) => s).join('\n');
  }

  async function attachDocument(file) {
    const path = str(file.path);   // a host that hands the real path to the drop; a browser does not
    if (path) {
      // The extractor is native: this host opens the document itself and answers {ok, content}.
      // No interpreter and no shell run, so a dropped .docx or .xlsx cannot fail because a python
      // script on disk is missing or was renamed.
      const payload = obj(await api.post('/api/extract', { path }));
      if (payload.ok !== true || !String(payload.content || '').trim()) {
        flashComposerNote(str(payload.note) || str(payload.reason) || `The extractor could not read ${file.name}.`);
        return false;
      }
      return attachText(file.name, String(payload.content));
    }
    if (extOf(file.name) === 'pdf') {
      flashComposerNote(`A PDF dropped from the window has no path on disk, so the extractor cannot read it. `
        + `Attach it with the (+) picker from the workspace folder.`);
      return false;
    }
    const content = extOf(file.name) === 'docx' ? await extractDocxText(file) : await extractXlsxText(file);
    if (!content.trim()) {
      flashComposerNote(`No text could be read from ${file.name}.`);
      return false;
    }
    return attachText(file.name, content);
  }

  async function attachFile(file) {
    if (!file) return false;
    if (num(file.size, 0) > MAX_ATTACH_BYTES) {
      flashComposerNote(OVER_SIZE_NOTE);
      return false;
    }
    if (isDocumentName(file.name)) return attachDocument(file);
    if (isImageName(file.name)) return attachImage(file);
    if (!isTextName(file.name)) {
      flashComposerNote(`Not a file this layer can attach: ${file.name}. ${ATTACH_NOTE}`);
      return false;
    }
    // A text file is injected as a fenced block, so it is refused past its own ceiling instead of
    // being read and half-truncated: half a file in the prompt is worse than no file.
    if (num(file.size, 0) > TEXT_INJECT_BYTES) {
      flashComposerNote(`${TEXT_INJECT_NOTE} ${file.name} is ${Math.round(num(file.size, 0) / 1024)} KB.`);
      return false;
    }
    const content = await readTextFile(file);
    if (!content.trim()) {
      flashComposerNote(`The file ${file.name} was empty; nothing was attached.`);
      return false;
    }
    return attachText(file.name, content);
  }

  function removeAttached(name) {
    // A picture has no text to pull back out of the draft: removing its chip drops the bytes only.
    const imageIndex = attachedImages.findIndex((f) => f.name === name);
    if (imageIndex !== -1) {
      attachedImages.splice(imageIndex, 1);
      paintAttachments();
      return;
    }
    /* A path-backed card has no fenced text to pull out: removing it drops the `Attached <path>` line,
       which is all the draft ever carried for that file. */
    const pathIndex = attachedPaths.findIndex((f) => f.name === name);
    if (pathIndex !== -1) {
      const entry = attachedPaths[pathIndex];
      attachedPaths.splice(pathIndex, 1);
      const field = composerField();
      if (field) setComposerText(String(field.value || '').split(entry.block).join('\n'));
      paintAttachments();
      return;
    }
    const index = attachedFiles.findIndex((f) => f.name === name);
    if (index === -1) return;
    const entry = attachedFiles[index];
    attachedFiles.splice(index, 1);
    const field = composerField();
    if (field) setComposerText(String(field.value || '').split(entry.block).join('\n'));
    paintAttachments();
  }

  /* The file door is named by its class, not by its words. The old label sniffing matched any button
     whose text said "file" or "attach", which is how a screen door that mentions attaching a picture
     ended up opening the OS picker: a control is identified by the class its owner wrote, and only
     `.composer-add` carries the attribute ./src/core.js answers in the capture phase. */
  function unblockAttachments() {
    const bar = document.querySelector('.st-composer__bar') || document.querySelector('.composer-parent');
    if (!bar) return;
    const add = bar.querySelector('.composer-add');
    if (add) {
      add.disabled = false;
      add.removeAttribute('disabled');
      add.setAttribute('aria-disabled', 'false');
      add.dataset.unstrataAttach = 'open';
    }
    document.documentElement.dataset.unstrataAttach = 'open';
  }


  /* ---------- the hand-off from Explorer and the clipboard -------------------------------------
     Tauri v2 answers an Explorer drag with tauri://drag-enter, tauri://drag-leave and tauri://drag-drop,
     whose payload carries the real disk paths; the web engine answers the HTML5 pair for a DOM drag.
     Both end in one line in the draft - `Attached <path>` - because the host reads that file at prompt-
     build time (api/attach.rs) and the session file on disk keeps only the line, never a copy of the
     document. A 500 ms dedup keeps one Explorer gesture, which fires again on every frame it crosses,
     from writing the same path three times into the same draft. */
  const dragSeen = new Map();   // path -> stamp of the last hand-off accepted

  function dragFresh(pathText) {
    const now = Date.now();
    const seen = num(dragSeen.get(pathText), 0);
    if (now - seen < 500) return false;
    dragSeen.set(pathText, now);
    if (dragSeen.size > 64) {
      for (const key of [...dragSeen.keys()].slice(0, dragSeen.size - 64)) dragSeen.delete(key);
    }
    return true;
  }

  /* The badge names what the file is by its own suffix, so a card says PDF or CODE instead of a generic
     word; an unknown suffix stays FILE rather than pretending to be one of the shapes this reader knows. */
  const SUFFIX_BADGES = new Map([
    ['.pdf', 'PDF'], ['.docx', 'DOCX'], ['.doc', 'DOC'], ['.odt', 'ODT'], ['.rtf', 'RTF'], ['.epub', 'EPUB'],
    ['.xlsx', 'XLSX'], ['.xls', 'XLS'], ['.ods', 'ODS'], ['.csv', 'CSV'], ['.tsv', 'TSV'], ['.jsonl', 'CODE'],
    ['.rs', 'CODE'], ['.js', 'CODE'], ['.mjs', 'CODE'], ['.jsx', 'CODE'], ['.ts', 'CODE'], ['.py', 'CODE'],
    ['.c', 'CODE'], ['.h', 'CODE'], ['.cpp', 'CODE'], ['.css', 'CODE'], ['.html', 'CODE'], ['.htm', 'CODE'],
    ['.md', 'TEXT'], ['.txt', 'TEXT'], ['.png', 'IMG'], ['.jpg', 'IMG'], ['.jpeg', 'IMG'], ['.gif', 'IMG'],
    ['.webp', 'IMG'], ['.bmp', 'IMG'], ['.mp3', 'AUDIO'], ['.wav', 'AUDIO'], ['.m4a', 'AUDIO'],
    ['.mp4', 'VIDEO'], ['.mov', 'VIDEO'], ['.mkv', 'VIDEO'], ['.avi', 'VIDEO'],
  ]);

  function badgeFor(name, isPicture) {
    if (isPicture) return 'IMG';
    const lower = String(name).toLowerCase();
    const dot = lower.lastIndexOf('.');
    if (dot > 0) {
      const found = SUFFIX_BADGES.get(lower.slice(dot));
      if (found) return found;
    }
    return 'FILE';
  }

  /* The card keeps what the host told it about the staged file - its size and its kind - so the meta pill
     reads from the same answer that wrote the file, not from a guess made in this window. */
  function attachPathLine(pathText, thumb, meta) {
    const shown = String(pathText || '').trim();
    if (!shown) return false;
    const line = `Attached ${shown}`;
    const field = composerField();
    if (field) {
      const current = String(field.value || '');
      if (current.split('\n').some((row) => row.trim() === line)) return true;
      setComposerText(`${current}\n${line}`.trim());
    }
    attachedPaths.push({
      name: shown,
      block: `\n${line}`,
      path: shown,
      thumb: String(thumb || ''),
      size: num(obj(meta).size, 0),
      kind: str(obj(meta).kind) || '',
    });
    paintAttachments();
    return true;
  }

  function bytesToBase64(bytes) {
    // Chunked so a multi-megabyte picture never builds one giant intermediate string.
    const chunk = 32768;
    let binary = '';
    for (let at = 0; at < bytes.length; at += chunk) {
      binary += String.fromCharCode.apply(null, Array.from(bytes.subarray(at, Math.min(at + chunk, bytes.length))));
    }
    return btoa(binary);
  }

  function readBytesFile(file) {
    return new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result instanceof ArrayBuffer ? new Uint8Array(reader.result) : null);
      reader.onerror = () => resolve(null);
      reader.readAsArrayBuffer(file);
    });
  }

  async function stagePayload(name, packed) {
    const answer = await api.post('/api/attachments/stage', { name: String(name || ''), b64: String(packed || '') });
    if (!answer || answer.ok !== true) {
      flashComposerNote(`The host refused the staged file ${name}: ${(answer && (answer.reason || answer.error)) || 'no answer'}`);
      return null;
    }
    const path = str(answer.path);
    if (!path) return null;
    return { path, size: num(answer.size, 0), kind: str(answer.kind) };
  }

  async function canvasDataUrl(file, edge) {
    // The paste path redraws the picture on a canvas: it shrinks to the long edge and becomes bytes
    // this window really holds, so a 4000-pixel screenshot cannot spend its whole size on the wire.
    try {
      const bitmap = await createImageBitmap(file);
      const scale = Math.min(1, num(edge, 1600) / Math.max(1, Math.max(bitmap.width, bitmap.height)));
      const wide = Math.max(1, Math.round(num(bitmap.width, 1) * scale));
      const tall = Math.max(1, Math.round(num(bitmap.height, 1) * scale));
      const canvas = document.createElement('canvas');
      canvas.width = wide;
      canvas.height = tall;
      const context = canvas.getContext('2d');
      if (!context) return '';
      context.drawImage(bitmap, 0, 0, wide, tall);
      const packed = String(canvas.toDataURL('image/jpeg', 0.85));
      bitmap.close();
      return packed;
    } catch (unused) {
      return '';
    }
  }

  async function pasteFileHandoff(file) {
    if (!file) return false;
    /* A clipboard item that carries no bytes is a stub, not an attachment: Explorer leaves such stubs
       behind for shortcuts and cloud placeholders. */
    if (num(file.size, 0) === 0) {
      flashComposerNote('The clipboard held a file of no bytes; nothing was attached.');
      return false;
    }
    const name = String(file.name || 'clipboard file');
    if (isImageName(name)) {
      const packed = await canvasDataUrl(file, 1600);
      if (!packed) {
        flashComposerNote('The pasted picture could not be redrawn on a canvas; nothing was attached.');
        return false;
      }
      const staged = await stagePayload(`${name}.jpg`, packed.slice(packed.indexOf('base64,') + 7));
      if (!staged) return false;
      return attachPathLine(staged.path, packed, staged);
    }
    const bytes = await readBytesFile(file);
    if (!bytes || !bytes.length) {
      flashComposerNote(`The clipboard file ${name} held no readable bytes; nothing was attached.`);
      return false;
    }
    const staged = await stagePayload(name, bytesToBase64(bytes));
    if (!staged) return false;
    return attachPathLine(staged.path, '', staged);
  }

  const VIRTUAL_WINDOW = 15;

  const BUFFER_CAP = 100;
  const rowHeights = new Map();
  function capMap(map) {
    if (map.size <= BUFFER_CAP) return;
    for (const key of [...map.keys()].slice(0, map.size - BUFFER_CAP)) map.delete(key);
  }

  function virtualizeChat() {
    const viewport = document.querySelector('.chat_viewport')
      || document.querySelector('.st-chat__scroll')
      || document.querySelector('main');
    if (!viewport) return;
    const rows = [...viewport.querySelectorAll('.st-msg')];
    if (rows.length <= VIRTUAL_WINDOW) {
      for (const row of rows) { row.removeAttribute('data-unstrata-virtual'); row.style.minHeight = ''; }
      return;
    }
    const box = viewport.getBoundingClientRect();
    let anchorRow = -1;
    for (let i = 0; i < rows.length; i++) {
      const rect = rows[i].getBoundingClientRect();
      if (rect.bottom >= box.top && rect.top <= box.bottom) { anchorRow = i; break; }
    }
    if (anchorRow < 0) {
      // Nothing intersects the viewport: the scroll position itself is the anchor.
      const travel = Math.max(1, (viewport.scrollHeight || 0) - (viewport.clientHeight || 0));
      anchorRow = Math.round(((viewport.scrollTop || 0) / travel) * (rows.length - 1));
    }
    anchorRow = Math.min(rows.length - 1, Math.max(0, anchorRow));
    // At the bottom the window is the 15 nearest messages; anywhere else it is +/-15 around the anchor.
    const atBottom = anchorRow >= rows.length - 2;
    const safeFirst = Math.max(0, atBottom ? rows.length - VIRTUAL_WINDOW : anchorRow - VIRTUAL_WINDOW);
    const safeLast = Math.min(rows.length - 1, atBottom ? rows.length - 1 : anchorRow + VIRTUAL_WINDOW);
    rows.forEach((row, i) => {
      // The row that is receiving tokens right now is never folded: its height changes every frame.
      if (streamRow && row === streamRow) { row.removeAttribute('data-unstrata-virtual'); return; }
      if (i < safeFirst || i > safeLast) {
        const rect = row.getBoundingClientRect();
        if (rect.height > 0) rowHeights.set(row, rect.height);
        row.dataset.unstrataVirtual = 'off';
        row.style.minHeight = '';
      } else {
        row.removeAttribute('data-unstrata-virtual');
        row.style.minHeight = '';
      }
    });
    capMap(rowHeights);
  }

export { DIGEST_TAG, MAX_VERSIONS, NO_VISION_NOTE, attachFile, attachPathLine, attachedImages, attachedPaths, badgeFor, bubbleText, buildVersionBar, capMap, captureStream, clearHotContext, copyButtons, deleteButtons, dragFresh, editButtons, enableRename, ensureFooter, katexToString, loadKatex, localTimeStamp, msgFooters, origFetch, paintDiffViews, paintUserDeletes, paintUserEdits, pasteFileHandoff, pendingUploads, removeAttached, renderText, rowHeights, runSearch, saveGlyph, scrubThoughtText, setComposerText, titleElement, transcriptFromRows, turnRows, unblockAttachments, updateVersionBar, versionBars, versionPaints, virtualizeChat };
