/* Frame pacing. One requestAnimationFrame heartbeat that measures this machine's real frame time
   and hands every animated screen a delta-time tick.

   Why a module exists at all: an rAF callback already arrives at the monitor's own cadence - 60,
   120, 144, 240 Hz - so an animation driven from this heartbeat runs natively at whatever panel
   this window stands on, with no hardcoded 16 ms anywhere. What a hardcoded interval steals is the
   other half of that story: a setTimeout(fn, 16) on a 240 Hz panel animates a third as smoothly as
   the display could, and on a 50 Hz TV it overshates. Every subscriber therefore receives `dt`,
   the measured milliseconds since the previous frame, and moves by time rather than by frames.

   Two honest numbers name the pace:
   - `panelHz`  : the refresh rate the host read off the display device itself
                  (EnumDisplaySettingsW / dmDisplayFrequency in Rust, arriving on the
                  /api/hardware and /api/monitor payloads as `display.refreshHzExact`).
   - `measuredHz`: what this window's frames actually measured, the exponential mean of the rAF
                  deltas. A 143.87 Hz panel reports 143.87 here while frames are arriving; a
                  stalled or backgrounded window does not lie about its rate, because the loop
                  does not run when nothing is subscribed.
   The loop exists only while somebody subscribes, so an idle window pays nothing. */

/* Subscribers: id -> { fn, everyMs, since }. One Map keeps subscription ids unique, so two screens
   cannot collide and one screen can replace its own entry on a re-render. */
const subs = new Map();
let frameId = 0;
let lastAt = 0;
/* The exponential mean of the frame delta. 0.1 of the new sample per frame settles a fresh loop
   onto the machine's real rate within about a second without letting one long GC frame speak as
   loudly as a hundred steady ones. */
let meanDt = 0;
let panelHz = 0;

const DT_CAP_MS = 200;

function stats() {
    return {
      dt: meanDt,
      measuredHz: meanDt > 0 ? 1000 / meanDt : 0,
      panelHz,
    };
  }

function loop(now) {
    frameId = 0;
    if (!subs.size) { lastAt = 0; return; }
    // The first frame has no predecessor inside this loop: a delta measured against a timestamp
    // from before the tab was hidden would claim a frame took the whole hidden span. Seed and go on.
    if (!lastAt) {
      lastAt = now;
      frameId = requestAnimationFrame(loop);
      return;
    }
    let dt = now - lastAt;
    lastAt = now;
    if (!(dt > 0)) { frameId = requestAnimationFrame(loop); return; }
    // A frame that took longer than the cap is a stall (a dialog, a suspend), not a slow refresh:
    // the mean keeps its last good reading so `measuredHz` cannot drop to a single-digit lie.
    const sample = dt <= DT_CAP_MS ? dt : (meanDt > 0 ? meanDt : DT_CAP_MS);
    meanDt = meanDt > 0 ? meanDt * 0.9 + sample * 0.1 : sample;
    for (const [id, sub] of subs) {
      sub.since += dt;
      if (sub.since < sub.everyMs) continue;
      sub.since = 0;
      try { sub.fn(Math.min(dt, DT_CAP_MS), stats()); }
      catch { /* one screen's paint must not unhook the heartbeat from the others */ }
      if (!subs.has(id)) break; // a callback that unsubscribed mid-iteration reshaped the walk
    }
    frameId = requestAnimationFrame(loop);
  }

function ensureLoop() {
    if (frameId) return;
    lastAt = 0;
    frameId = requestAnimationFrame(loop);
  }

/* `everyMs` is a floor, not a resampler: a subscriber asking for 1000 ms still receives frames at
   the panel's cadence from the loop, and only its own callback is skipped between floors. Default
   is every frame - the native refresh rate of the monitor this window is on. */
export function onFrame(id, fn, everyMs = 0) {
    if (typeof fn !== 'function') return;
    subs.set(String(id), { fn, everyMs: Math.max(0, Number(everyMs) || 0), since: 0 });
    ensureLoop();
  }

export function offFrame(id) {
    if (subs.delete(String(id)) && !subs.size && frameId) {
      cancelAnimationFrame(frameId);
      frameId = 0;
      lastAt = 0;
    }
  }

/* The Hz the host read from the display device. Called by every painter that sees the hardware
   payload; a reading of 0 (unknown panel) must not overwrite a panel this session already read. */
export function setPanelHz(hz) {
    const n = Number(hz);
    if (Number.isFinite(n) && n >= 20 && n <= 1000) panelHz = n;
  }

export function frameStats() {
    return stats();
  }
