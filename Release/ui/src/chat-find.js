/* chat-find.js - Stage 3A: the in-chat find bar - the hit index, the bar and its keyboard doors. Split out of chat-render.js without behavior changes. */

import { anchor, mount, spriteIcon, unanchor } from './dom.js';
import { currentSessionId, isDigestFrame } from './chat-store.js';
import { findBar, obj, searchBox, setFindBar, setSearchBox, str } from './state.js';
import { overlayHost } from './monitor.js';
import { runSearch, transcriptFromRows } from './chat-render.js';
import { sessionBody } from './sessions.js';

  function buildSearch() {
    if (searchBox) return searchBox;
    setSearchBox( document.createElement('div'));
    searchBox.className = 'unstrata-search';
    searchBox.dataset.open = 'false';
    const modes = document.createElement('div');
    modes.className = 'unstrata-ins__capsules';
    let scope = 'chat';
    for (const [key, label] of [['chat', 'This Chat'], ['catalog', 'Whole Catalog']]) {
      const pill = document.createElement('button');
      pill.className = 'unstrata-capsule-pill';
      pill.textContent = label;
      pill.dataset.scope = key;
      pill.dataset.active = key === scope ? 'true' : 'false';
      pill.addEventListener('click', () => {
        scope = key;
        for (const el of Array.from(modes.querySelectorAll('.unstrata-capsule-pill'))) {
          el.dataset.active = el.dataset.scope === key ? 'true' : 'false';
        }
        void runSearch();
      });
      modes.appendChild(pill);
    }
    const input = document.createElement('input');
    input.className = 'unstrata-search__input';
    input.type = 'search';
    input.placeholder = 'Search';
    input.setAttribute('aria-label', 'Search chats');
    input.addEventListener('input', () => void runSearch());
    const results = document.createElement('div');
    results.className = 'unstrata-search__results';
    searchBox.append(modes, input, results);
    mount(searchBox);
    /* The search panel is a child of `.main`, opened and closed by its own `data-open`; the
       stylesheet places it against the screen's edge. It is never appended to <body>. */
    anchor(searchBox, overlayHost);
    return searchBox;
  }

  let findHits = [];
  let findIndex = 0;
  const FIND_CAP = 500;

  function findRows() {
    const viewport = document.querySelector('.chat_viewport')
      || document.querySelector('.st-chat__scroll')
      || document.querySelector('main');
    if (!viewport) return [];
    return [...viewport.querySelectorAll('.st-msg')];
  }

  const countNeedle = (text, needle) => {
    let at = 0;
    let hits = 0;
    while (at < text.length) {
      const found = text.indexOf(needle, at);
      if (found === -1) return hits;
      hits += 1;
      at = found + needle.length;
    }
    return hits;
  };

  function transcriptTurns() {
    const id = currentSessionId();
    // The host's transcript for this chat plus the rows on screen; the same frame is counted once.
    const frames = [...sessionBody(id), ...transcriptFromRows()];
    const seen = new Set();
    const turns = [];
    for (const m of frames) {
      if (obj(m).role === 'system' || isDigestFrame(m)) continue;
      const key = `${str(obj(m).role)}::${str(obj(m).content)}`;
      if (seen.has(key)) continue;
      seen.add(key);
      turns.push(m);
    }
    return turns;
  }

  function clearFindMarks() {
    for (const row of findRows()) {
      if (row.dataset.unstrataFind) row.removeAttribute('data-unstrata-find');
    }
  }

  function findCount() {
    return findBar ? findBar.querySelector('.unstrata-find__count') : null;
  }

  function gotoHit(step) {
    if (!findBar || !findHits.length) {
      findIndex = 0;
      const counter = findCount();
      if (counter) counter.textContent = '0 of 0';
      return;
    }
    findIndex = ((findIndex + step) % findHits.length + findHits.length) % findHits.length;
    const hit = findHits[findIndex];
    const row = hit.row;
    if (row) {
      // Unfold first: a folded row has no laid-out height, so a smooth scroll would land on the
      // placeholder rather than on the text.
      row.removeAttribute('data-unstrata-virtual');
      row.dataset.unstrataFind = 'current';
      row.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
    for (const other of findHits) {
      if (other.row && other.row !== row) other.row.dataset.unstrataFind = 'match';
    }
    const counter = findCount();
    if (counter) {
      counter.textContent = `${findIndex + 1} of ${findHits.length}`;
      counter.title = hit.turn >= 0 ? `Turn ${hit.turn + 1} of ${hit.total}` : `Row ${findIndex + 1} of ${hit.total}`;
    }
  }

  function runFind() {
    if (!findBar) return;
    const needle = str(findBar.querySelector('.unstrata-find__input').value).toLowerCase();
    const counter = findCount();
    clearFindMarks();
    findHits = [];
    findIndex = 0;
    if (!needle) {
      findBar.dataset.found = 'none';
      if (counter) counter.textContent = '0 of 0';
      return;
    }
    const rows = findRows();
    const turns = transcriptTurns();
    if (turns.length) {
      // Turns drive the search; rows only receive the highlight. `cursor` walks the rows in the same
      // order the turns were written, so a match pairs with the row that carries it.
      let cursor = 0;
      for (let t = 0; t < turns.length && findHits.length < FIND_CAP; t++) {
        const text = str(obj(turns[t]).content).toLowerCase();
        const n = countNeedle(text, needle);
        if (!n) continue;
        const role = str(obj(turns[t]).role);
        let row = null;
        for (let i = cursor; i < rows.length; i++) {
          const candidate = rows[i];
          if (role === 'user' && !candidate.classList.contains('st-msg--user')) continue;
          if (role === 'assistant' && !candidate.classList.contains('st-msg--assistant')) continue;
          if (!(candidate.textContent || '').toLowerCase().includes(needle)) continue;
          row = candidate;
          cursor = i + 1;
          break;
        }
        if (!row) {
          // No painted row carries the turn (a collapsed version, a row the frame did not keep). Pair it
          // with the nearest row of the same role so the counter still names a place to scroll to.
          row = rows.find((r) => (role === 'user'
            ? r.classList.contains('st-msg--user')
            : r.classList.contains('st-msg--assistant'))) || null;
        }
        for (let k = 0; k < n && findHits.length < FIND_CAP; k++) {
          findHits.push({ turn: t, total: turns.length, row });
        }
      }
    } else {
      // Nothing stored yet - a draft is searched through the rows that are painted.
      for (const row of rows) {
        const n = countNeedle((row.textContent || '').toLowerCase(), needle);
        for (let k = 0; k < n && findHits.length < FIND_CAP; k++) {
          findHits.push({ turn: -1, total: rows.length, row });
        }
        if (findHits.length >= FIND_CAP) break;
      }
    }
    findBar.dataset.found = findHits.length ? 'yes' : 'none';
    if (findHits.length) {
      gotoHit(0);
    } else if (counter) {
      counter.textContent = '0 of 0';
    }
  }

  function openFind() {
    enableChatFind();
    if (!findBar) return;
    findBar.dataset.open = 'true';
    const input = findBar.querySelector('.unstrata-find__input');
    input.focus();
    input.select();
    if (input.value) runFind();
  }

  function closeFind() {
    if (!findBar) return;
    findBar.dataset.open = 'false';
    findBar.dataset.found = 'none';
    const input = findBar.querySelector('.unstrata-find__input');
    input.value = '';
    findHits = [];
    findIndex = 0;
    const counter = findCount();
    if (counter) counter.textContent = '0 of 0';
    clearFindMarks();
  }

  function enableChatFind() {
    // The bar belongs to a chat only; on Monitor or Models there is no thread to search in.
    const hash = window.location.hash || '';
    if (!/^#\/chat/i.test(hash)) {
      if (findBar) { unanchor(findBar); setFindBar(null); }
      return;
    }
    const head = document.querySelector('.chat-toolbar__conversation')
      || document.querySelector('.main__head')
      || document.querySelector('.screen__head')
      || document.querySelector('header');
    if (!head) {
      if (findBar) { unanchor(findBar); setFindBar(null); }
      return;
    }
    if (!findBar) {
      setFindBar( document.createElement('div'));
      findBar.className = 'unstrata-find';
      findBar.dataset.open = 'false';
      findBar.dataset.found = 'none';
      const glyph = spriteIcon('i-search', 14);
      const input = document.createElement('input');
      input.className = 'unstrata-find__input';
      input.type = 'text';
      input.placeholder = 'Find in this chat';
      input.setAttribute('aria-label', 'Find messages in this chat');
      input.addEventListener('input', () => runFind());
      input.addEventListener('keydown', (event) => {
        if (event.key === 'Escape') { event.preventDefault(); closeFind(); return; }
        if (event.key === 'Enter') { event.preventDefault(); gotoHit(event.shiftKey ? -1 : 1); return; }
        if (event.key === 'ArrowDown') { event.preventDefault(); gotoHit(1); return; }
        if (event.key === 'ArrowUp') { event.preventDefault(); gotoHit(-1); }
      });
      const counter = document.createElement('span');
      counter.className = 'unstrata-find__count';
      counter.textContent = '0 of 0';
      const nav = (label, step) => {
        const button = document.createElement('button');
        button.className = 'unstrata-find__nav';
        button.type = 'button';
        button.setAttribute('aria-label', label);
        button.title = label;
        button.textContent = step > 0 ? '\u2191' : '\u2193';
        button.addEventListener('click', (event) => {
          event.preventDefault();
          event.stopPropagation();
          gotoHit(step);
        });
        return button;
      };
      const close = document.createElement('button');
      close.className = 'unstrata-find__close';
      close.type = 'button';
      close.setAttribute('aria-label', 'Close search');
      close.title = 'Close search (Escape)';
      close.appendChild(spriteIcon('i-x', 14));
      close.addEventListener('click', (event) => {
        event.preventDefault();
        event.stopPropagation();
        closeFind();
      });
      findBar.append(glyph, input, counter, nav('Previous match', -1), nav('Next match', 1), close);
      mount(findBar);
    }
    // Appended into the header's own conversation row, after the title: in flow, never floating.
    anchor(findBar, () => document.querySelector('.chat-toolbar__conversation')
      || document.querySelector('.main__head')
      || document.querySelector('.screen__head')
      || document.querySelector('header'));
  }

export { buildSearch, closeFind, enableChatFind, findHits, findIndex, openFind };
