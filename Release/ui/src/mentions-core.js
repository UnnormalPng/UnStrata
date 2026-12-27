/* The pure half of the @mention layer: no DOM, no fetch, no state. Every rule the composer's
   mention picker applies to the draft lives here so the unit tests can drive it without a
   browser: where an `@` opens a mention, how the typed slice is replaced, and how a staged
   mention never duplicates itself. */

/* The mention slice at the caret: an `@` that starts the draft or follows whitespace, with the
   query being everything up to the caret and holding no whitespace. Returns null for a mid-word
   `@` (an email address), for no `@` at all, and for a draft whose `@` already closed. */
export function detectMentionQuery(value, caret) {
  const before = String(value ?? '').slice(0, caret);
  const at = before.lastIndexOf('@');
  if (at < 0) return null;
  /* An `@` at the very start of the draft opens like an `@` after whitespace. */
  if (at !== 0 && !/\s/.test(before[at - 1])) return null;
  const text = before.slice(at + 1);
  if (/\s/.test(text)) return null;
  return { start: at, end: caret, text };
}

/* The draft with the typed `@query` slice replaced by the chosen chip word, and the caret parked
   right after it so the next keystroke continues the sentence, not the mention. */
export function replaceMentionSlice(value, query, label) {
  const v = String(value ?? '');
  const head = v.slice(0, query.start);
  let tail = v.slice(query.end);
  /* The chip word carries its own trailing space, so a tail that opens with the space the
     person typed after the query loses it: one space between the chip and the sentence. */
  if (tail.startsWith(' ')) tail = tail.slice(1);
  const word = `@${label} `;
  return { value: head + word + tail, caret: head.length + word.length };
}

/* One mention per target: the same file, note or skill staged twice is one chip. */
export function dedupeStage(list, item) {
  return list.some((m) => m.kind === item.kind && m.ref === item.ref) ? list : list.concat([item]);
}