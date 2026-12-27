/* The markdown writer for chat answers: paragraphs, headings, lists, fenced code, inline code, links
   and emphasis. It lives apart from ./native.js for one reason - it is pure text-to-elements, so a
   test can hand it a string and read the elements back without a window. The page imports it and calls
   it exactly as it called the copy that used to sit inside the shell module. */

/* The same tiny element builder the shell uses, kept local so this module pulls in nothing. */
function el(tag, cls, attrs = {}, children = []) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  for (const [name, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined) continue;
    if (name === 'text') node.textContent = String(value);
    else node.setAttribute(name, String(value));
  }
  for (const child of children) node.append(child);
  return node;
}


/* A small markdown writer: paragraphs, headings, lists, fenced code, inline code, links, emphasis.
   The frame had a full markdown engine; this layer needs the parts a chat answer actually uses, and
   renders them without a foreign library. */
/* `revealWords` and `counter` carry the word-fade contract for a live stream (see createStreamPainter):
   words this turn has already put on screen are written as plain text, later ones become `.stream-word`
   spans. A caller that omits them paints everything with no fade, which is what every finished render does. */
/* A fence line: up to three leading spaces, a run of three or more backticks, and an optional info
   string. The info string is what broke the first writer - it stored the whole opening line as the
   fence's identity, so a closing ``` never matched an opening ```python and everything under a tagged
   fence was swallowed into one code block. A fence is its run length now, nothing else. */
function fenceOpen(line) {
  const m = /^ {0,3}(`{3,})(.*)$/.exec(line);
  if (!m) return null;
  /* The info string rides along now (UI Overhaul 1): the language the fence named is what the code
     bar under the block reads for its header. A strict whitelist keeps an arbitrary info string from
     ever reaching a class name. */
  const info = /^[a-z0-9+#.-]{1,24}$/i.exec(m[2].trim());
  return { run: m[1].length, lang: info ? info[0].toLowerCase() : '' };
}

/* A closing fence is a line of nothing but backticks, at least as long as the run that opened it. */
function fenceCloseRun(line) {
  const m = /^ {0,3}(`{3,})[ \t]*$/.exec(line);
  return m ? m[1].length : 0;
}

/* Block openers are tested against the line with its leading indent removed, because nested model
   output indents: `  # Title` and `  - item` used to fall through to the paragraph branch and print
   their raw marker. Up to three spaces is a block; four or more is prose, as CommonMark draws it. */
const MD_HEADING = /^ {0,3}(#{1,6})\s+(.*?)\s*$/;
const MD_BULLET = /^ {0,3}[-*+]\s+(.*)$/;
const MD_ORDERED = /^ {0,3}\d{1,9}[.)]\s+(.*)$/;

/* Pipe-table recognition (UI Overhaul 1). A table is a pipe row whose NEXT line is the delimiter row
   of dashes and colons - the two lines GFM demands - so prose that happens to carry a pipe never
   turns into a table. The row test asks for an outer pipe on at least one side, which is the shape
   every model writes; a bare `a | b` sentence stays a sentence. */
const MD_TABLE_DELIM = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
function isPipeRow(line) {
  const t = String(line || '').trim();
  return t.length > 1 && t.includes('|') && (t.startsWith('|') || t.endsWith('|'));
}
/* One row into cells: the outer pipes are the frame, the inner pipes are the walls. */
function splitPipeCells(row) {
  return String(row || '').trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
}

function renderMarkdown(target, text, revealWords, counter) {
  target.textContent = '';
  const source = String(text || '');
  if (!source) return;
  const lines = source.split('\n');
  let paragraph = [];
  let list = null;
  let fence = null;

  const flushParagraph = () => {
    if (!paragraph.length) return;
    const p = el('p', 'st-md__p');
    inlineInto(p, paragraph.join(' '), revealWords, counter);
    paragraph = [];
    /* The paragraph has to reach the target: building it and dropping it left every bubble empty. */
    target.append(p);
  };
  const flushList = () => {
    if (!list) return;
    list.append(...listItems);
    target.append(list);
    list = null;
    listItems = [];
  };
  let listItems = [];

  /* An indexed walk, not for..of: the table branch looks one line ahead for its delimiter row, and
     a table consumes the rows it owns before the walk moves on. */
  for (let li = 0; li < lines.length; li += 1) {
    const line = lines[li];
    if (fence) {
      const close = fenceCloseRun(line);
      if (close && close >= fence.run) {
        fence.code.textContent = fence.body.join('\n');
        target.append(fence.block);
        fence = null;
        continue;
      }
      fence.body.push(line);
      continue;
    }
    const opened = fenceOpen(line);
    if (opened) {
      flushParagraph();
      flushList();
      /* The card keeps its shape - one bordered plate the sheet scrolls sideways - but the code now
         rides inside a `pre` (UI Overhaul 1): the copy bar, the language header and the fold door
         under a long block all key off the `pre` element, and a bare `code` child was invisible to
         every one of them. The language the fence named lands on the code's class, which is the one
         figure the bar's header reads. */
      const block = el('div', 'st-code');
      const pre = document.createElement('pre');
      const code = el('code', opened.lang ? `language-${opened.lang}` : null);
      pre.append(code);
      block.append(pre);
      fence = { run: opened.run, body: [], block, code };
      continue;
    }
    /* A pipe row followed by its delimiter row opens a table (UI Overhaul 1). The table is one
       bordered plate that the sheet scrolls sideways inside the bubble; every cell rides the same
       inline writer as prose, so emphasis and code spans inside cells behave as they do outside. */
    if (isPipeRow(line) && li + 1 < lines.length && MD_TABLE_DELIM.test(lines[li + 1])) {
      flushParagraph();
      flushList();
      const table = el('table', 'st-md__table');
      const thead = el('thead');
      const headRow = el('tr');
      for (const cell of splitPipeCells(line)) {
        const th = el('th');
        inlineInto(th, cell, revealWords, counter);
        headRow.append(th);
      }
      thead.append(headRow);
      table.append(thead);
      const tbody = el('tbody');
      let ri = li + 2;
      for (; ri < lines.length; ri += 1) {
        if (!isPipeRow(lines[ri])) break;
        const tr = el('tr');
        for (const cell of splitPipeCells(lines[ri])) {
          const td = el('td');
          inlineInto(td, cell, revealWords, counter);
          tr.append(td);
        }
        tbody.append(tr);
      }
      table.append(tbody);
      target.append(table);
      li = ri - 1;
      continue;
    }
    const heading = MD_HEADING.exec(line);
    if (heading) {
      flushParagraph();
      flushList();
      target.append(el(`h${Math.min(6, heading[1].length)}`, 'st-md__h', { text: heading[2] }));
      continue;
    }
    const bullet = MD_BULLET.exec(line);
    const ordered = bullet ? null : MD_ORDERED.exec(line);
    if (bullet || ordered) {
      flushParagraph();
      const wants = ordered ? 'ol' : 'ul';
      if (!list || list.tagName.toLowerCase() !== wants) {
        flushList();
        list = el(wants, 'st-md__list');
        listItems = [];
      }
      listItems.push(el('li', null, { text: '' }));
      inlineInto(listItems[listItems.length - 1], (bullet || ordered)[1], revealWords, counter);
      continue;
    }
    if (!line.trim()) {
      flushParagraph();
      flushList();
      continue;
    }
    paragraph.push(line.trim());
  }
  if (fence) { fence.code.textContent = fence.body.join('\n'); target.append(fence.block); }
  flushParagraph();
  flushList();
}

/* A link's destination is model-authored text, so it never reaches an anchor untouched. Only http,
   https, mailto and this app's own relative forms survive; `javascript:`, `data:`, `vbscript:` and
   `file:` paint the label as plain text with no destination at all. Control characters are dropped
   because they are how a destination hides behind itself. */
function safeHref(value) {
  const raw = String(value || '').replace(/[\x00-\x1f\x7f]/g, '').trim();
  if (!raw) return '';
  if (raw[0] === '#' || raw[0] === '/') return raw;
  const scheme = /^([a-z][a-z0-9+.-]*):/i.exec(raw);
  if (!scheme) return '';
  const name = scheme[1].toLowerCase();
  if (name !== 'http' && name !== 'https' && name !== 'mailto') return '';
  return raw.replace(/"/g, '%22');
}

/* Inline spans in the order a reader expects them: a code span first, so asterisks inside backticks
   stay literal; then `***both***`, which has to be tried before bold or it leaves one star behind;
   then bold (`**` or `__`); then one-asterisk and one-underscore emphasis, which the first writer
   never implemented at all and which is why a single `*` used to print raw. The emphasis branch
   refuses a delimiter that touches a word character on the outside, so `some_var_name` and `3 * 4`
   stay prose. */
const MD_INLINE = /(`+)([^`]+)\1|(\*\*\*)(?=\S)([\s\S]*?[^\s\\])\*\*\*|(\*\*|__)(?=\S)([\s\S]*?[^\s\\])\5|(?<!\w)([*_])(?=\S)([\s\S]*?[^\s\\])\7(?!\w)|\[([^\]]*)\]\(([^)\s]*)\)/g;

/* Math (UI Overhaul 1): a formula is a span the host's KaTeX library paints, and the library is
   wired in from outside - this module pulls in nothing, so ./chat-render.js hands it the formatter
   once the bundled chunk loads. `setMathFormatter` is the only door; with no formatter set, a
   `$...$` run stays the prose it looks like. The split patterns are the ones the frame's own math
   path uses: a `$$` block, then a single-line `$` span. */
let mathFormatter = null;
export function setMathFormatter(fn) {
  mathFormatter = typeof fn === 'function' ? fn : null;
}
const MD_MATH_SPLIT = /(\$\$[\s\S]+?\$\$)|(\$[^$\n]+?\$)/g;
const MD_MATH_BLOCK = /^\$\$[\s\S]+\$\$$/;
const MD_MATH_INLINE = /^\$[^$\n]+\$$/;

function inlineInto(node, text, revealWords, counter) {
  /* A dollar run is cut out first, so the inline writer below never sees its delimiters as
     emphasis: each piece is either a plain run (the writer's own) or a formula span. */
  if (mathFormatter && String(text).includes('$')) {
    const parts = String(text).split(MD_MATH_SPLIT);
    for (let i = 0; i < parts.length; i += 1) {
      const piece = parts[i];
      if (!piece) continue;
      if (MD_MATH_BLOCK.test(piece) || MD_MATH_INLINE.test(piece)) {
        node.append(mathFormatter(piece));
        continue;
      }
      inlinePlainInto(node, piece, revealWords, counter);
    }
    return;
  }
  inlinePlainInto(node, text, revealWords, counter);
}

function inlinePlainInto(node, text, revealWords, counter) {
  const pattern = new RegExp(MD_INLINE.source, 'g');
  let last = 0;
  let match = null;
  for (;;) {
    match = pattern.exec(text);
    if (!match) break;
    if (match.index > last) appendStreamWords(node, text.slice(last, match.index), revealWords, counter);
    if (match[1]) {
      /* A single-backtick span is a WORD of code inside a sentence, so it gets its own inline class.
         It used to share `.unstrata-code` with the fenced block, and that class is a card: display
         block, its own border and `white-space: pre`, so one `flag` in the middle of a line broke the
         line and painted a full-width bar. The card keeps `.st-code` (the fence branch above), the
         span keeps `.st-inline-code`, and neither borrows the other's box. */
      node.append(el('code', 'st-inline-code', { text: match[2] }));
    } else if (match[3]) {
      node.append(el('em', null, {}, [el('strong', null, { text: match[4] })]));
    } else if (match[5]) {
      node.append(el('strong', null, { text: match[6] }));
    } else if (match[7]) {
      node.append(el('em', null, { text: match[8] }));
    } else {
      const href = safeHref(match[10]);
      if (href) {
        node.append(el('a', 'st-md__link', {
          href,
          rel: 'noopener noreferrer',
          referrerpolicy: 'no-referrer',
          text: match[9],
        }));
      } else {
        node.append(document.createTextNode(match[9]));
      }
    }
    last = match.index + match[0].length;
  }
  if (last < text.length) appendStreamWords(node, text.slice(last), revealWords, counter);
}

/* One run of plain prose, written word by word. Whitespace stays bare so the line can still break where
   it used to; `counter.n` counts the words this paint laid down in reading order, and only a word past
   `revealWords` is wrapped. Code spans, emphasis and links are their own elements above and never come
   through here, which is what keeps a code fence or a math subtree out of the animation. */
function appendStreamWords(node, run, revealWords, counter) {
  if (!run) return;
  const from = (revealWords === null || revealWords === undefined) ? Infinity : Number(revealWords);
  for (const piece of run.split(/(\s+)/)) {
    if (!piece) continue;
    const isWord = !/\s/.test(piece[0]);
    if (isWord && counter) counter.n += 1;
    if (isWord && counter && counter.n > from) node.append(el('span', 'stream-word', { text: piece }));
    else node.append(document.createTextNode(piece));
  }
}

/* Where a live answer may be frozen into finished blocks: the offset just past the last block this
   markdown writer would already have flushed. A blank line closes a paragraph or a list, a heading is
   its own block, and a code fence closes only on its marker line - so an open fence keeps everything
   under it in the growing tail, and nothing half-written can be mistaken for finished work. */
function freezePoint(text) {
  const lines = text.split('\n');
  let closed = 0;
  let offset = 0;
  let kind = '';
  let fenceRun = 0;
  for (const line of lines) {
    const lineEnd = offset + line.length + 1;
    if (fenceRun) {
      const close = fenceCloseRun(line);
      if (close && close >= fenceRun) {
        closed = Math.min(lineEnd, text.length);
        fenceRun = 0;
      }
      offset = lineEnd;
      kind = '';
      continue;
    }
    const opened = fenceOpen(line);
    if (opened) {
      fenceRun = opened.run;
      kind = 'fence';
      offset = lineEnd;
      continue;
    }
    if (!line.trim()) {
      closed = Math.min(lineEnd, text.length);
      kind = '';
      offset = lineEnd;
      continue;
    }
    if (MD_HEADING.test(line)) {
      closed = Math.min(lineEnd, text.length);
      kind = '';
      offset = lineEnd;
      continue;
    }
    const next = MD_BULLET.test(line) || MD_ORDERED.test(line) ? 'item' : 'text';
    if (kind && kind !== next) closed = Math.max(closed, offset);
    kind = next;
    offset = lineEnd;
  }
  return safeFreezeCut(text, Math.min(closed, text.length));
}

/* A frozen block is rendered as a document of its own, so a slice that stops inside an unclosed inline
   span would freeze raw delimiters into the bubble for good. The cut is pulled back to before the last
   delimiter that has no partner in the slice, and the tail keeps animating until its partner lands. */
function lastUnmatchedDelim(text) {
  let cut = -1;
  /* Emphasis and block delimiters. A triple-backtick fence is a block delimiter: an odd count means the
     fence is still open, so the tail keeps animating until its closer lands. */
  for (const delim of ['```', '**', '_', '*']) {
    let count = 0;
    let at = -1;
    for (let i = 0; i + delim.length <= text.length; i += 1) {
      if (text.startsWith(delim, i)) {
        count += 1;
        at = i;
        i += delim.length - 1;
      }
    }
    if (count % 2 === 1 && at > cut) cut = at;
  }
  /* Single backticks are inline spans, but the fence backticks counted above are not: count only the
     ticks that are not part of a triple-backtick fence, otherwise a fence holding an odd number of
     inline ticks would drag the freeze cut back to the fence opener and freeze raw delimiters into the
     bubble. */
  let count = 0;
  let at = -1;
  for (let i = 0; i < text.length; i += 1) {
    if (text.startsWith('```', i)) {
      i += 2;
      continue;
    }
    if (text[i] === '`') {
      count += 1;
      at = i;
    }
  }
  if (count % 2 === 1 && at > cut) cut = at;
  return cut;
}

function safeFreezeCut(text, cut) {
  const opener = lastUnmatchedDelim(text.slice(0, cut));
  if (opener < 0 || opener >= cut) return cut;
  return Math.min(cut, opener);

}
export { renderMarkdown, freezePoint };
