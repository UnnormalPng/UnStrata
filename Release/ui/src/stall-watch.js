/* The stall watch, as one pure state machine.
 *
 * Task 4.2 gave the person a configurable `stallTimeoutS`; the E2E real-binary verification then
 * proved the shipped shape could not honour its own promise: the watch was ONE one-shot timer armed
 * on Send that fired only while ZERO frames had arrived, and the first frame cleared it forever.
 * A stream that stalled mid-generation - tokens flowing, then silence - was therefore never cut,
 * while the doc claimed "every frame type re-arms it".
 *
 * The two-phase rule that satisfies both halves of the promise:
 *   phase 1 (before the first CONTENT frame): one timer from Send. It cuts only when NOTHING at all
 *     arrived within the window - a prefill heartbeat or a reasoning frame counts as arrival, so a
 *     long cold prefill with heartbeats is never falsely aborted.
 *   phase 2 (after the first content or reasoning frame): a GAP timer re-armed on every frame. It
 *     cuts when no frame arrives for a whole window mid-turn - the real mid-generation stall.
 *
 * The module owns no DOM and reads no prefs: the caller injects the timer primitives and the fire
 * callback, which is what makes it testable offline (tests/stall_watch_math.mjs imports this real
 * module and drives it through a fake clock).
 */

export function createStallWatch(options) {
  const seconds = Math.max(0, Number(options.seconds) || 0);
  const coldSeconds = options.coldSeconds === undefined
    ? seconds
    : Math.max(0, Number(options.coldSeconds) || 0);
  const gapSeconds = options.gapSeconds === undefined
    ? seconds
    : Math.max(0, Number(options.gapSeconds) || 0);
  const setTimer = options.setTimer; // (fn, ms) -> id
  const clearTimer = options.clearTimer; // (id) -> void
  const onFire = options.onFire; // (phase: 'cold' | 'stall') -> void

  let coldTimer = 0;
  let gapTimer = 0;
  let contentStarted = false;
  let framesSeen = 0;

  const clearGap = () => {
    if (gapTimer) {
      clearTimer(gapTimer);
      gapTimer = 0;
    }
  };
  const clearCold = () => {
    if (coldTimer) {
      clearTimer(coldTimer);
      coldTimer = 0;
    }
  };

  const api = {
    /* The Send click arms phase 1. Every prior state is dropped: a new turn starts the watch clean. */
    arm() {
      api.clear();
      contentStarted = false;
      framesSeen = 0;
      if (coldSeconds <= 0) return;
      coldTimer = setTimer(() => {
        coldTimer = 0;
        // Nothing at all arrived: the engine never even opened the turn. Cut it.
        if (framesSeen === 0 && !contentStarted) onFire('cold');
      }, coldSeconds * 1000);
    },
    /* One parsed frame. `content` is true only for the frames that move the ANSWER (a content or
       reasoning delta); heartbeats and meta frames are arrivals (phase 1 stands down) but do not
       open phase 2. */
    frame(content) {
      framesSeen += 1;
      if (content === true && !contentStarted) {
        contentStarted = true;
        clearCold(); // the turn is alive: the cold window no longer guards it
        if (gapSeconds > 0) {
          gapTimer = setTimer(() => {
            gapTimer = 0;
            onFire('stall');
          }, gapSeconds * 1000);
        }
      } else if (contentStarted) {
        clearGap(); // every frame re-arms the gap: the watch measures silence, not the whole turn
        if (gapSeconds > 0) {
          gapTimer = setTimer(() => {
            gapTimer = 0;
            onFire('stall');
          }, gapSeconds * 1000);
        }
      }
    },
    /* The turn ended (or a new Send is pending): nothing left to guard. */
    clear() {
      clearCold();
      clearGap();
    },
    get contentStarted() { return contentStarted; },
    get framesSeen() { return framesSeen; },
    get armed() { return coldTimer !== 0 || gapTimer !== 0; },
  };
  return api;
}