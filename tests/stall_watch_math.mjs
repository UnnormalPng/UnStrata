/* The stall watch, tested offline against the real shipped module.
 *
 * The E2E real-binary verification proved the shipped one-shot watch could not honour its promise:
 * it fired only while ZERO frames had arrived and the first frame cleared it forever, so a stream
 * that stalled mid-generation was never cut. The fix lives in Release/ui/src/stall-watch.js as one
 * two-phase state machine. This gate imports that real module - no copy of the logic - and drives
 * it through a fake clock:
 *   1. a turn that never produces a frame is cut (cold window);
 *   2. a long prefill with heartbeats is NEVER falsely cut (phase 1 stands down on arrivals);
 *   3. a stream that stalls mid-generation IS cut (phase 2 gap window);
 *   4. steady frames never fire, however long the turn runs (the gap re-arms on every frame);
 *   5. disarm stops the watch for good (a late frame cannot resurrect it).
 *
 * Usage: node tests/stall_watch_math.mjs   (exit 0 on pass, 1 on any failure)
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = path.join(REPO, 'Release', 'ui', 'src', 'stall-watch.js');

/* stall-watch.js is a bare ES module with no imports, so it loads straight from a data URL: the
   real shipped code is tested, never a transcription of it. */
const src = fs.readFileSync(SRC, 'utf8');
const mod = await import(`data:text/javascript;base64,${Buffer.from(src, 'utf8').toString('base64')}`);
const { createStallWatch } = mod;

let failures = 0;
function check(name, cond, detail) {
  if (cond) {
    console.log(`  ok  ${name}`);
  } else {
    failures += 1;
    console.log(`  FAIL ${name}${detail ? ` - ${detail}` : ''}`);
  }
}

/* A fake clock: timers are recorded, and `advance` runs whatever is due. */
function fakeClock() {
  let now = 0;
  let seq = 0;
  const timers = new Map();
  return {
    now: () => now,
    setTimer(fn, ms) { const id = ++seq; timers.set(id, { fn, at: now + ms }); return id; },
    clearTimer(id) { timers.delete(id); },
    advance(ms) {
      const target = now + ms;
      for (;;) {
        let next = null;
        for (const [id, t] of timers) if (t.at <= target && (!next || t.at < next[1].at)) next = [id, t];
        if (!next) break;
        now = next[1].at;
        timers.delete(next[0]);
        next[1].fn();
      }
      now = target;
    },
  };
}

function harness(seconds) {
  const clock = fakeClock();
  const fired = [];
  const watch = createStallWatch({
    seconds,
    setTimer: clock.setTimer,
    clearTimer: clock.clearTimer,
    onFire: (phase) => fired.push(phase),
  });
  return { clock, fired, watch };
}

/* 1. A turn that never produces a frame is cut at the window. */
{
  const { clock, fired, watch } = harness(10);
  watch.arm();
  clock.advance(9999);
  check('the cold window does not fire one millisecond early', fired.length === 0);
  clock.advance(1);
  check('a turn with zero frames is cut at the window', fired.length === 1 && fired[0] === 'cold', JSON.stringify(fired));
}

/* 2. A long prefill with heartbeats is never falsely cut. */
{
  const { clock, fired, watch } = harness(10);
  watch.arm();
  clock.advance(4000);
  watch.frame(false); // the host's prefill heartbeat: an arrival, not content
  clock.advance(20000); // the prefill runs far past the window
  check('a prefill heartbeat stands the cold window down for good', fired.length === 0, JSON.stringify(fired));
  watch.frame(true); // the first token finally lands
  clock.advance(500);
  check('the first token alone does not fire the gap window', fired.length === 0, JSON.stringify(fired));
}

/* 3. A stream that stalls mid-generation IS cut. */
{
  const { clock, fired, watch } = harness(10);
  watch.arm();
  watch.frame(false); // heartbeat
  clock.advance(13000); // long prefill, survived
  watch.frame(true); // first token
  clock.advance(5000);
  watch.frame(true); // second token
  clock.advance(9999);
  check('the gap window does not fire one millisecond early', fired.length === 0);
  clock.advance(1);
  check('a mid-generation stall is cut at the window', fired.length === 1 && fired[0] === 'stall', JSON.stringify(fired));
}

/* 4. Steady frames never fire, however long the turn runs. */
{
  const { clock, fired, watch } = harness(10);
  watch.arm();
  watch.frame(true);
  for (let i = 0; i < 60; i += 1) {
    clock.advance(5000); // a frame every five seconds against a ten-second window
    watch.frame(true);
  }
  check('steady frames keep the watch quiet for the whole turn', fired.length === 0, JSON.stringify(fired));
}

/* 5. Disarm stops the watch for good. */
{
  const { clock, fired, watch } = harness(10);
  watch.arm();
  watch.frame(true);
  watch.clear();
  clock.advance(60000);
  check('a disarmed watch never fires, however long the silence grows', fired.length === 0, JSON.stringify(fired));
  check('a disarmed watch reports no armed timer', watch.armed === false);
}

/* 6. A new Send re-arms cleanly: no stale phase, no stale count. */
{
  const { clock, fired, watch } = harness(10);
  watch.arm();
  watch.frame(true);
  clock.advance(5000);
  watch.arm(); // the person sends again mid-turn
  clock.advance(10001);
  check('re-arming restarts the cold window from zero', fired.length === 1 && fired[0] === 'cold', JSON.stringify(fired));
}

/* 7. A zero window arms nothing: the watch is off, exactly as the setting says. */
{
  const { clock, fired, watch } = harness(0);
  watch.arm();
  clock.advance(600000);
  check('a zero stallTimeoutS arms no timer at all', fired.length === 0 && watch.armed === false, JSON.stringify(fired));
}

console.log(failures === 0 ? 'stall watch: all checks passed' : `stall watch: ${failures} check(s) failed`);
process.exit(failures === 0 ? 0 : 1);