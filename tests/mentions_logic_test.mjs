/* The @mention rules, unit-tested without a browser: where an `@` opens the popover, how the
   typed slice is replaced on selection, and how a staged mention never duplicates itself.
   Usage: node tests/mentions_logic_test.mjs (exit 0 on pass, 1 on any failure). */

import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.join(HERE, '..', 'Release', 'ui', 'src', 'mentions-core.js');
const { detectMentionQuery, replaceMentionSlice, dedupeStage } = await import(pathToFileURL(SRC).href);

let failures = 0;
function check(name, cond, detail) {
  if (!cond) { failures += 1; console.log(`FAIL  ${name}${detail !== undefined ? `  [${detail}]` : ''}`); }
  else console.log(`ok    ${name}`);
}

const eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);

check('an @ at the start of the draft opens an empty query',
  eq(detectMentionQuery('@', 1), { start: 0, end: 1, text: '' }));
check('an @ after whitespace opens with the typed query',
  eq(detectMentionQuery('summarize @no', 15), { start: 10, end: 15, text: 'no' }));
check('a mid-word @ (an email) never opens',
  detectMentionQuery('ana@example.com', 16) === null);
check('an @ closed by whitespace before the caret never opens',
  detectMentionQuery('@file more', 10) === null);
check('a draft with no @ never opens', detectMentionQuery('plain words', 11) === null);
check('a caret before the @ never opens', detectMentionQuery('a@b', 1) === null);

const replaced = replaceMentionSlice('summarize @no', { start: 10, end: 15, text: 'no' }, 'notes.md');
check('selection replaces the typed slice and parks the caret after the chip word',
  replaced.value === 'summarize @notes.md ' && replaced.caret === 20, JSON.stringify(replaced));

const tail = replaceMentionSlice('@no and more', { start: 0, end: 3, text: 'no' }, 'a.md');
check('the text after the slice survives the replacement',
  tail.value === '@a.md and more' && tail.caret === 6, JSON.stringify(tail));

const once = dedupeStage([], { kind: 'file', ref: 'a.md', label: 'a.md' });
const twice = dedupeStage(once, { kind: 'file', ref: 'a.md', label: 'a.md' });
check('the same target staged twice is one chip', twice.length === 1 && twice === once);
const other = dedupeStage(once, { kind: 'note', ref: 'a.md', label: 'a.md' });
check('the same ref under another kind is a second chip', other.length === 2);

console.log(failures === 0 ? 'mention logic: all checks passed' : `mention logic: ${failures} check(s) failed`);
process.exit(failures === 0 ? 0 : 1);