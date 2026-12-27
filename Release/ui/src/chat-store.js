/* chat-store.js - Stage 3A: the wire frames, the version store and the session persistence of the transcript. Split out of chat-render.js without behavior changes. */

import { anchor, mount, showSoft, spriteIcon, unanchor } from './dom.js';
import { api } from './api-client.js';
import { arr, num, obj, setTranscriptCut, str, streamLive, transcriptCut, versionStore } from './state.js';
import { bubbleText, buildVersionBar, capMap, copyButtons, deleteButtons, DIGEST_TAG, editButtons, ensureFooter, localTimeStamp, MAX_VERSIONS, msgFooters, renderText, saveGlyph, scrubThoughtText, setComposerText, titleElement, transcriptFromRows, turnRows, updateVersionBar, versionBars, versionPaints } from './chat-render.js';
import { hasSessionBody, rememberSession, saveSession, sessionBody, sessionPinned, sessionRows, sessionTitle } from './sessions.js';
import { uiPref, writeUiPref } from './prefs.js';

  const turnKey = (sessionId, turn) => `${sessionId || 'current'}::${turn}`;


  /* A turn's alternate answers are words, so they belong to the conversation and live on the host as
     `data\turn_versions.json`. The bar reads the door's answer directly; browser storage holds none of
     them, and a write the host refuses leaves the store it already had. */
  /* The store is read from the host once per boot. Until that read lands, the transcript on screen is
     all the layer knows, and a save written before the read would paste that thin view over the branch
     history on disk - the second version of a restored turn would simply stop existing. So persistence
     waits for the read, and the fold re-runs when the read arrives. */
  let versionsLoaded = false;
  let versionLoadSequence = 0;

  async function loadVersionStore() {
    const sequence = ++versionLoadSequence;
    // A failed reload revokes write permission as well: an old in-memory map is not proof that the
    // host still has the same whole-store document.
    versionsLoaded = false;
    const failed = () => {
      if (sequence === versionLoadSequence) versionsLoaded = false;
      return false;
    };
    let answer;
    try { answer = await api.get('/api/turn/versions'); } catch { return failed(); }
    if (!answer || answer.ok === false || typeof answer !== 'object' || Array.isArray(answer)) return failed();
    if (answer.status !== undefined) {
      const status = Number(answer.status);
      if (!Number.isFinite(status) || status < 200 || status >= 300) return failed();
    }
    const data = obj(answer.data);
    const raw = data.versions ? data.versions : answer.versions;
    // The backend answers {versions: {key: {versions: [...], active: n}}}. Do not let obj() turn a
    // null, array, string or failed response into an empty map and authorize a destructive write.
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return failed();
    const loaded = new Map();
    for (const [key, entry] of Object.entries(raw)) {
      const record = obj(entry);
      if (!entry || typeof entry !== 'object' || Array.isArray(entry) || !Array.isArray(record.versions)) return failed();
      if (record.versions.some((value) => typeof value !== 'string')) return failed();
      const versions = record.versions.filter((value) => value.length > 0);
      if (!versions.length) continue;
      const active = Math.round(num(record.active, 0));
      loaded.set(key, { versions, active: Math.min(versions.length - 1, Math.max(0, active)) });
    }
    // A slower, older read must not overwrite the state of a newer load attempt.
    if (sequence !== versionLoadSequence) return false;
    for (const [key, entry] of loaded) versionStore.set(key, entry);
    versionsLoaded = true;
    /* The store can answer after the transcript was first folded. Re-fold so a stored branch keeps
       its plate instead of waiting for the next real edit. */
    if (typeof document !== 'undefined' && document.querySelector('.st-msg--assistant')) foldVersions();
    return true;
  }

  async function saveVersionStore() {
    // Refuse to write what has not been read yet: see `versionsLoaded` above.
    if (!versionsLoaded) return false;
    const out = {};
    for (const [key, entry] of versionStore) out[key] = { versions: entry.versions, active: entry.active };
    const answer = await api.post('/api/turn/versions/save', { versions: out });
    return !!answer && answer.ok !== false;
  }

  const activeText = (key) => {
    const entry = versionStore.get(key);
    if (!entry || !entry.versions.length) return '';
    return str(entry.versions[entry.active]);
  };

  function scrubTurnThoughts(messages) {
    const out = [];
    for (const m of arr(messages)) {
      const msg = obj(m);
      if (!msg || msg.role !== 'assistant') { out.push(m); continue; }
      const next = { ...msg };
      delete next.reasoning;
      delete next.reasoning_content;
      if (Array.isArray(msg.content)) {
        next.content = msg.content.map((part) => (
          part && typeof part.text === 'string' ? { ...part, text: scrubThoughtText(part.text) } : part
        ));
      } else {
        next.content = scrubThoughtText(str(msg.content));
      }
      // A turn that carried nothing but thinking has no answer to send; an empty assistant frame
      // would only cost tokens and break the alternation the engine reads.
      if (Array.isArray(next.content) ? next.content.some((p) => obj(p).text) : str(next.content)) {
        out.push(next);
      }
    }
    return out;
  }

  /* Parts are preserved: a turn that carries a picture gets the stamp as its own text part, so the
     image still reaches the encoder instead of being flattened into words. */
  function stampedWire(parsed) {
    const wire = arr(obj(parsed).messages).slice();
    for (let i = wire.length - 1; i >= 0; i--) {
      const msg = obj(wire[i]);
      if (msg.role !== 'user') continue;
      const text = frameText(msg);
      if (text.includes('[Local time:')) return parsed;
      const stamp = localTimeStamp(Date.now());
      wire[i] = Array.isArray(msg.content)
        ? { ...msg, content: [...msg.content, { type: 'text', text: stamp }] }
        : { ...msg, content: `${text}\n\n${stamp}` };
      break;
    }
    return { ...parsed, messages: wire };
  }

  /* A frame's words, whether its content is a plain string or a list of parts. A picture part carries
     no text, so it contributes nothing here: the transcript, the draft check and the clock all read
     what a turn says, never the bytes of an image. */
  function frameText(m) {
    const content = obj(m).content;
    if (Array.isArray(content)) {
      return content
        .filter((p) => obj(p).type === 'text' || typeof obj(p).text === 'string')
        .map((p) => str(obj(p).text))
        .join('\n');
    }
    return str(content);
  }

  /* The transcript is words, not bytes: an attached picture rides the wire for the turn it was
     attached in and is never written into the session file, so a screen capture cannot turn the
     history into megabytes or make a later turn carry a picture nobody attached. */
  const textFrame = (m) => (Array.isArray(obj(m).content) ? { ...obj(m), content: frameText(m) } : m);
function foldVersions() {
    // While a stream is still arriving, the bubble holds partial text: folding now would record
    // every chunk as a separate version. The pass runs once the stream closes.
    if (streamLive) return;
    const groups = turnRows();
    const live = new Set();
    for (const [turn, list] of groups) {
      const key = turnKey(currentSessionId(), turn);
      let entry = versionStore.get(key);
      const seen = [];
      for (const row of list) {
        const text = bubbleText(row);
        if (!text.trim()) continue;
        if (seen.length && seen[seen.length - 1] === text) continue;
        seen.push(text);
      }
      if (!seen.length) continue;
      if (!entry) {
        entry = { versions: seen.slice(0, MAX_VERSIONS), active: 0 };
        versionStore.set(key, entry);
      } else {
        for (const text of seen) {
          if (entry.versions.includes(text)) continue;
          entry.versions.push(text);
          entry.active = entry.versions.length - 1; // a fresh generation is what the user came to read
        }
        if (entry.versions.length > MAX_VERSIONS) {
          entry.versions = entry.versions.slice(entry.versions.length - MAX_VERSIONS);
        }
        entry.active = Math.min(entry.versions.length - 1, Math.max(0, entry.active));
      }
      const display = list[0];
      live.add(display);
      display.dataset.unstrataVersion = String(entry.versions.length);
      display.dataset.unstrataActive = String(entry.active);
      for (let i = 1; i < list.length; i++) list[i].dataset.unstrataFold = '1';

      /* The plate rides every readable answer: Regenerate belongs beside Copy whether or not there
         is a second version to page to. With one version the arrows and the counter stay hidden
         (CSS drops them at data-count="1") and only the Regenerate door shows; with several the
         full `< 1 / N >` stepper rides along. An empty answer (interrupted, refused, a row the
         frame has since cleared) still gets no plate hanging over blank space. */
      const readable = str(entry.versions[entry.active]).trim().length > 0
        && str(display.querySelector('.st-bubble')?.textContent || '').trim().length > 0;
      if (readable) {
        let bar = versionBars.get(display);
        if (!bar) {
          /* A bar this layer painted earlier is reused, never copied: a hidden leftover in the same
             row would be a second plate for one message. */
          bar = display.querySelector('.unstrata-versions') || buildVersionBar(turn, key);
          versionBars.set(display, bar);
          showSoft(bar);
        }
        updateVersionBar(bar, entry);
        /* One branch bar per message: it rides the message's own footer row, shoulder to shoulder
           with Copy and the clock. The footer belongs to this row alone, so a bar is never painted
           over another row's bar, which is what made two carousels read as one message's footer. */
        anchor(bar, () => ensureFooter(display));
      } else {
        const bar = versionBars.get(display);
        if (bar) { unanchor(bar); versionBars.delete(display); }
      }

      const override = entry.active !== 0 ? activeText(key) : '';
      if (override) {
        display.dataset.unstrataOverride = '1';
        let paint = versionPaints.get(display);
        if (!paint) {
          paint = display.querySelector('.unstrata-version-paint');
          if (!paint) {
            paint = document.createElement('div');
            paint.className = 'unstrata-version-paint';
            mount(paint);
          }
          versionPaints.set(display, paint);
          showSoft(paint);
        }
        renderText(paint, override);
        /* The version being read is painted inside the bubble itself; CSS hides the bubble's own
           children while `data-unstrata-override="1"` is set, so exactly one text layer is visible
           and it carries the canonical line metrics. */
        anchor(paint, () => display.querySelector('.st-bubble') || display);
      } else {
        display.dataset.unstrataOverride = '0';
        const paint = versionPaints.get(display);
        if (paint) { unanchor(paint); versionPaints.delete(display); }
      }
    }
    // P0.3: the version history is hot context, not an archive. Turns older than the window are
    // dropped from memory; the session file on disk still carries them.
    capMap(versionStore);
    for (const [row, bar] of versionBars) {
      // The plate rides every live answer: Regenerate is a door of the message, not a reward for
      // having alternatives. A row that lost its extra versions keeps the plate (the arrows and
      // counter hide at data-count="1"); only rows that left the chat lose it.
      const entry = versionStore.get(bar.dataset.key);
      if (live.has(row) && entry) continue;
      unanchor(bar);
      versionBars.delete(row);
    }
    for (const [row, paint] of versionPaints) {
      if (live.has(row)) continue;
      unanchor(paint);
      versionPaints.delete(row);
    }
    saveVersionStore();
  }

  const savedSessions = new Set();

  // Which chat this window is showing: the address names it, and when the address carries no id the
  // host's stored choice names it. Nothing about a chat is remembered in browser storage.
  const currentSessionId = () => {
    const fromHash = /^#\/chat\/([^/?#]+)/i.exec(window.location.hash || '');
    if (fromHash) return fromHash[1];
    return str(uiPref('sessionOpen', ''));
  };

  function cutGhostRail() {
    const now = Date.now();
    // The host's headers already carry a message count, so a rail link is judged against the file
    // without pulling every transcript. The list is refreshed at most once a second.
    if (now - ghostRealAt > 1000) {
      ghostRealAt = now;
      ghostRealIds = new Set(
        sessionRows().filter((row) => num(obj(row).messages) > 0).map((row) => str(obj(row).id)).filter((id) => id !== '')
      );
    }
    const real = ghostRealIds;
    let ghosts = 0;
    for (const item of document.querySelectorAll('.nav-recent__chat')) {
      const href = str(item.getAttribute('href'));
      const id = (/^#\/chat\/([^/?#]+)/i.exec(href) || [])[1] || '';
      if (id !== '' && !real.has(id)) {
        item.dataset.unstrataGhost = '1';
        ghosts += 1;
      } else if (item.dataset.unstrataGhost) {
        delete item.dataset.unstrataGhost;
      }
    }
    document.documentElement.dataset.unstrataGhosts = String(ghosts);
  }
  let ghostRealIds = new Set();
  let ghostRealAt = 0;

  const isDigestFrame = (m) => str(obj(m).content).startsWith(DIGEST_TAG);

  let droppedFrames = new Set();

function rememberDropped(row) {
    const role = row.classList.contains('st-msg--user') ? 'user'
      : row.classList.contains('st-msg--assistant') ? 'assistant' : '';
    if (!role) return;
    const text = bubbleText(row).trim();
    if (text) droppedFrames.add(`${role}::${text}`);
  }

  /* Whether this window has deliberately cut the transcript - an edit or a delete set the cut, and
     any door that ghosts rows (edit, delete, regenerate) has dropped frames. Both facts mean the
     shorter list the save carries is the full truth, and the host's shrink guard hears the
     declaration instead of refusing the save. */
  function cutDeclared() {
    return transcriptCut !== null || droppedFrames.size > 0;
  }

  function mergeAssistantMetadata(older, newer) {
    const merged = { ...older };
    for (const [key, value] of Object.entries(newer)) {
      // Empty DOM fields do not erase a valid stored id, timestamp, reasoning or branch metadata.
      // A non-empty live value (including status) always wins over the older stored row.
      if (value === undefined || value === null || value === '') continue;
      merged[key] = value;
    }
    // Status is turn state, not archival metadata: an older error must not survive a painted row
    // which has no status of its own.
    if (!str(newer.status).trim()) delete merged.status;
    return merged;
  }

  function mergeSessionFrames(id, sources) {
    const bySlot = new Map();
    const order = [];
    // Sources are oldest first: saveActiveSession passes stored rows and then painted rows. The
    // last source is the painted authority; earlier rows only fill metadata for an unchanged answer.
    for (const [sourceIndex, list] of sources.entries()) {
      let turn = 0;
      for (const m of arr(list)) {
        const msg = obj(m);
        const role = str(msg.role);
        if (role === 'system' || isDigestFrame(m)) continue;
        if (role === 'user') turn += 1;
        const content = str(msg.content).trim();
        const liveSource = sourceIndex === sources.length - 1;
        let paintedContent = content;
        // transcriptFromRows consults activeText. If the DOM has a newer, non-overlay answer, its
        // bubble is newer than that stored branch and must win; an explicit overlay is already the
        // painted branch and is left alone.
        if (liveSource && role === 'assistant' && typeof document !== 'undefined'
            && typeof document.querySelector === 'function') {
          const row = turnRows().get(turn)?.[0];
          if (row && str(row.dataset.unstrataOverride) !== '1') {
            const domText = bubbleText(row).trim();
            if (domText) paintedContent = domText;
          }
        }
        const text = role === 'assistant'
          ? (liveSource ? paintedContent : (activeText(turnKey(id, turn)) || content)).trim()
          : content;
        if (droppedFrames.has(`${role}::${text}`)) continue;
        if (role === 'assistant') {
          const slot = `assistant:${turn}`;
          const existing = bySlot.get(slot);
          if (existing) {
            const newer = text ? { ...msg, content: text } : msg;
            const changed = text && str(existing.content).trim() !== text;
            // A regenerated/branch-switched reply is a new message, not the old row with fresh
            // words. Do not carry its id, tool calls, reasoning or other archival metadata over.
            const freshPainted = liveSource && (changed || str(msg.id).trim() || cutDeclared());
            bySlot.set(slot, freshPainted ? newer : mergeAssistantMetadata(existing, newer));
            continue;
          }
          if (!text) continue;
          bySlot.set(slot, { ...msg, content: text });
          order.push(slot);
          continue;
        }
        const slot = `${role}:${turn}:${text}`;
        if (bySlot.has(slot)) continue;
        if (!text) continue;
        bySlot.set(slot, m);
        order.push(slot);
      }
    }
    return order.map((slot) => bySlot.get(slot));
  }
async function persistTranscript() {
    const id = currentSessionId();
    if (!id) return false;
    const transcript = mergeSessionFrames(id, [transcriptFromRows()]);
    const emptyDelete = transcript.length === 0 && cutDeclared();
    if (!transcript.some((m) => obj(m).role === 'user') && !emptyDelete) return false;
    const title = sessionTitle(id) || str(titleElement()?.textContent || '').trim() || 'Untitled chat';
    /* The DOM truth is shorter than the file when ghost rows carry the cut (an edit, a delete, a
       regenerate): the save declares the replace so the host's shrink guard lets it through. */
    const answer = obj(await saveSession({ id, title, messages: transcript, pinned: sessionPinned(id), replace: cutDeclared() ? true : undefined }));
    if (answer.written === true) {
      savedSessions.add(id);
      // The memory copy is the host's answer, not a second store: the rail and the transcript read it
      // until the next ask, and nothing here survives a reload on its own.
      rememberSession(id, transcript, title, sessionPinned(id));
      document.dispatchEvent(new CustomEvent('unstrata-rail'));
    }
    return answer.written === true;
  }

  async function saveActiveSession() {
    const id = currentSessionId();
    if (!id) return false;
    const storedLoaded = hasSessionBody(id);
    const knownSession = sessionRows().some((row) => str(obj(row).id) === id);
    // A known chat whose body has not crossed the wire can still have the previous chat painted in
    // the column. Never save that partial/unhydrated view under the new id.
    if (knownSession && !storedLoaded) return false;
    const storedMessages = sessionBody(id).filter((m) => obj(m).role !== 'system' && !isDigestFrame(m));
    const painted = transcriptFromRows().filter((m) => obj(m).role !== 'system' && !isDigestFrame(m));
    // Without a declared cut, a shorter painted list is hydration in progress, not permission to
    // replace a fuller stored transcript with a partial one. A virtualized long chat is the
    // exception: merge the visible painted rows with the stored body instead of refusing the save.
    const virtualized = typeof document !== 'undefined' && typeof document.querySelector === 'function'
      && !!document.querySelector('.st-msg[data-unstrata-virtual="off"]');
    if (storedLoaded && transcriptCut === null && !cutDeclared() && !virtualized
        && painted.length < storedMessages.length) return false;
    const merged = mergeSessionFrames(id, [storedMessages, painted]);
    if (!merged.length) return false;
    const title = sessionTitle(id) || str(titleElement()?.textContent || '').trim() || 'Untitled chat';
    const answer = obj(await saveSession({ id, title, messages: merged, pinned: sessionPinned(id), replace: cutDeclared() ? true : undefined }));
    if (answer.written !== true) return false;
    savedSessions.add(id);
    rememberSession(id, merged, title, sessionPinned(id));
    document.dispatchEvent(new CustomEvent('unstrata-rail'));
    return true;
  }

  let saveFlash = 0;
  async function runSave(btn) {
    if (!btn || btn.dataset.busy === 'true') return;
    btn.dataset.busy = 'true';
    let ok = false;
    try { ok = await saveActiveSession(); } catch { ok = false; }
    btn.dataset.busy = 'false';
    btn.dataset.saved = ok ? 'true' : 'false';
    btn.dataset.failed = ok ? 'false' : 'true';
    btn.textContent = '';
    btn.appendChild(ok ? spriteIcon('i-check', 14) : saveGlyph());
    const note = document.createElement('span');
    note.className = 'unstrata-save-btn__note';
    note.textContent = ok ? 'Session saved' : 'Nothing to save';
    btn.appendChild(note);
    if (saveFlash) clearTimeout(saveFlash);
    saveFlash = setTimeout(() => {
      btn.dataset.saved = 'false';
      btn.dataset.failed = 'false';
      btn.textContent = '';
      btn.appendChild(saveGlyph());
    }, 1500);
  }

  function startFreshChat() {
    document.documentElement.dataset.unstrataDraft = 'true';
    setTranscriptCut(null);
    droppedFrames.clear();
    // Keep the global branch store intact: a saved chat's keys must survive a New chat so a later
    // whole-store save cannot erase its branch history. Only active UI/draft state is reset here.
    void writeUiPref('sessionOpen', '');
    for (const [, bar] of versionBars) { unanchor(bar); }
    versionBars.clear();
    for (const [, paint] of versionPaints) { unanchor(paint); }
    versionPaints.clear();
    for (const [, btn] of editButtons) { unanchor(btn); }
    editButtons.clear();
    for (const [, btn] of deleteButtons) { unanchor(btn); }
    deleteButtons.clear();
    // The footer carries the doors; taking the row's footer away takes Copy and the clock with it.
    for (const [, footer] of msgFooters) { unanchor(footer); }
    msgFooters.clear();
    copyButtons.clear();
    setComposerText('');
  }

function turnOfUserRow(row) {
    let turn = 0;
    for (const r of document.querySelectorAll('.st-msg')) {
      if (r.dataset.unstrataGhost === '1') continue;
      if (!r.classList.contains('st-msg--user')) continue;
      turn += 1;
      if (r === row) return turn;
    }
    return 0;
  }

function pruneVersionStore(fromTurn) {
    for (const key of [...versionStore.keys()]) {
      const t = Number(key.split('::')[1]);
      if (Number.isFinite(t) && t >= fromTurn) versionStore.delete(key);
    }
    saveVersionStore();
  }

function pruneStoredSession(cutTurn) {
    const id = currentSessionId();
    if (!id) return;
    // A rewritten turn takes its tail with it. The transcript this window holds is trimmed now; the
    // host's file follows on the next write, which carries exactly this list.
    const kept = [];
    let turn = 0;
    for (const m of sessionBody(id)) {
      if (obj(m).role === 'user') turn += 1;
      if (turn > cutTurn) continue;
      kept.push(m);
    }
    rememberSession(id, kept, sessionTitle(id));
    document.dispatchEvent(new CustomEvent('unstrata-rail'));
  }

  /* The birth time of one turn's user message, read from the transcript this window already holds -
     never a disk read per call. Zero when the turn has no message, and a zero cutoff prunes nothing. */
  function userMessageAt(turn) {
    const id = currentSessionId();
    if (!id) return 0;
    let seen = 0;
    for (const m of sessionBody(id)) {
      if (obj(m).role !== 'user') continue;
      seen += 1;
      if (seen === turn + 1) return Date.parse(str(obj(m).at)) || 0;
    }
    return 0;
  }

  /* Wave 9: a truncation - an edit's Save & Send, a deleted turn, a regenerated answer - leaves the
     checkpoints of the removed turns orphaned. The host prunes every checkpoint born at or after the
     cutoff; the checkpoints an earlier turn still references are born before it and survive with the
     blobs they name. The fold repaints through the window bridge the inspector installs. */
  async function pruneCheckpointsAfter(ms) {
    const at = Number(ms);
    if (!Number.isFinite(at) || at <= 0) return;
    try {
      await api.post('/api/checkpoints/prune', { beforeMs: at });
    } catch { /* a host that does not answer keeps its shelf; the transcript is already cut */ }
    if (typeof window.unstrataCheckpointsRepaint === 'function') window.unstrataCheckpointsRepaint();
  }

export { activeText, currentSessionId, cutGhostRail, droppedFrames, foldVersions, frameText, isDigestFrame, loadVersionStore, mergeSessionFrames, persistTranscript, pruneCheckpointsAfter, pruneStoredSession, pruneVersionStore, rememberDropped, runSave, saveActiveSession, saveVersionStore, savedSessions, scrubTurnThoughts, stampedWire, startFreshChat, textFrame, turnKey, turnOfUserRow, userMessageAt };
