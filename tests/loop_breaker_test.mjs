/* The stuck-loop circuit breaker, unit-tested against the real shipped module.
   The law: three identical round signatures in a row, or the A->B->A->B alternation, trip the
   breaker; anything else - progress, a single repeat, two different calls trading once - does
   not. Usage: node tests/loop_breaker_test.mjs (exit 0 on pass, 1 on any failure). */

import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.join(HERE, '..', 'Release', 'ui', 'src', 'tool-rescue.js');
const { stuckLoop } = await import(pathToFileURL(SRC).href);

let failures = 0;
function check(name, cond, detail) {
  if (!cond) { failures += 1; console.log(`FAIL  ${name}${detail !== undefined ? `  [${detail}]` : ''}`); }
  else console.log(`ok    ${name}`);
}

check('two rounds never trip', stuckLoop(['a', 'b']) === null);
check('one repeat does not trip', stuckLoop(['a', 'a']) === null);
check('three identical rounds trip', stuckLoop(['a', 'a', 'a']) === 'identical', JSON.stringify(stuckLoop(['a', 'a', 'a'])));
check('four identical rounds still trip', stuckLoop(['a', 'a', 'a', 'a']) === 'identical');
check('a break between repeats does not trip', stuckLoop(['a', 'b', 'a']) === null);
check('A->B->A->B trips as alternating', stuckLoop(['a', 'b', 'a', 'b']) === 'alternating');
check('a shorter alternation does not trip', stuckLoop(['a', 'b', 'a']) === null);
check('progress never trips', stuckLoop(['a', 'b', 'c', 'd', 'e']) === null);
check('A->B->C->B does not trip', stuckLoop(['a', 'b', 'c', 'b']) === null);
check('the identical law wins over the alternating shape', stuckLoop(['a', 'a', 'a', 'b']) === 'identical' || stuckLoop(['a', 'a', 'a', 'b']) === null, JSON.stringify(stuckLoop(['a', 'a', 'a', 'b'])));
check('a non-array answers no', stuckLoop(null) === null && stuckLoop('abc') === null);

console.log(failures === 0 ? 'loop breaker: all checks passed' : `loop breaker: ${failures} check(s) failed`);
process.exit(failures === 0 ? 0 : 1);