/* The scheduler. One timer for every poll this layer runs.

   Five blind setInterval calls used to fire forever: nothing ever cleared them, a host that refused
   was asked again every 750 ms, and the hardware route was read on screens that never show the bus
   tile. A task now declares its pace and the routes it belongs to; the scheduler asks once per tick
   whether the task is due, whether its screen is open, and whether the wire is healthy.

   The failure policy is the one the wire already knows. api-client.js keeps the last failure with its
   status, so the scheduler reads that instead of guessing. A drop (status 0) is retried exactly once
   at the task's own pace; a refusal (4xx, 5xx) is never retried at that pace - the task falls back to
   a slow liveness probe, which is what lets the UI notice the host coming back without hammering it.
   A success puts the task back to its own pace. */
import { transportFailure, watchTransport } from './api-client.js';
import { routeState } from './dom.js';

const TICK = 250;
const PROBE = 30000;

const tasks = [];
let timer = null;
/* Failures are counted, not compared by timestamp: two refusals can land in the same millisecond, and
   a failure from another route must not be charged to a task whose own request answered fine. The
   scheduler watches the wire and counts reports; a task is charged only for what its own call raised. */
let failures = 0;
watchTransport((failure) => { if (failure) failures += 1; });

/* `routes` is the list of screens the task belongs to; null means the task paints furniture that is
   on every screen (the header pill, the rail, the engine dock). */
export function schedule(name, fn, intervalMs, routes) {
    const base = Math.max(Number(intervalMs) || TICK, TICK);
    /* ONE task per name. Every name is registered once today - the calls sit at module scope or inside
       the single boot() - so this changes nothing on the wire. It is written down because the shape this
       file exists to end was a poll registered per view switch: a second registration of one name would
       have ADDED a second task at the same pace, doubling that door's traffic for the life of the window.
       A repeat now replaces the first, so the task list holds one entry per distinct poll whatever the
       registration count is. */
    const task = {
      name,
      fn,
      base,
      routes: Array.isArray(routes) ? routes : null,
      due: 0,
      retries: 0,
      running: false,
      last: 'idle',
    };
    const at = tasks.findIndex((t) => t.name === name);
    if (at >= 0) tasks[at] = task;
    else tasks.push(task);
  }

export function startScheduler() {
    if (timer) return;
    timer = setInterval(() => { void tick(); }, TICK);
  }

/* The deadline bump: a manual route entry just walked a screen by hand, so the scheduled task for
   that screen is pushed to its natural pace instead of landing an instant later and walking the
   same doors a second time. A name that was never scheduled is ignored. */
export function bump(name, ms) {
    const task = tasks.find((t) => t.name === name);
    if (task) task.due = Date.now() + Math.max(Number(ms) || TICK, TICK);
  }

function openOn(task) {
    if (!task.routes) return true;
    return task.routes.includes(routeState().name);
  }

/* A hidden window paints nothing, so a hidden window asks for nothing. The tick returns before any
   task is examined, which stops every poll - the hardware tile, the engine dock, the log tail - while
   the page is in a background tab or behind another window. Nothing is asked and nothing is written,
   so no buffer grows while nobody is looking. When the window comes back the first tick runs at once,
   so the numbers a returning reader sees are current. */
function pageHidden() {
  return typeof document !== 'undefined' && document.hidden === true;
}

if (typeof document !== 'undefined') {
  document.addEventListener('visibilitychange', () => {
    /* The same verdict that stops the polls is written on the root, so a style can stop paying for a
       loop nobody can see: the status dot breathes on an 8px node, and while the window is hidden that
       frame is rasterized on the processor for no reader at all. */
    if (document.documentElement) {
      document.documentElement.dataset.windowHidden = pageHidden() ? 'true' : 'false';
    }
    if (!pageHidden()) void tick();
  });
  // The boot state is written too, so a window that opens behind another one never runs one loop first.
  if (document.documentElement) {
    document.documentElement.dataset.windowHidden = pageHidden() ? 'true' : 'false';
  }
}

async function tick() {
    const now = Date.now();
    if (pageHidden()) return;
    for (const t of tasks) {
      if (t.running || t.due > now || !openOn(t)) continue;
      const raisedBefore = failures;
      const known = transportFailure();
      /* A refusal already got its one attempt; the slow probe is the only thing that runs now.
         The guard reads the age of the failure, not just its existence: api-client clears a
         failure only when the SAME path answers well again, and a refusal can come from a
         one-shot route a poll never asks again (a write, or the models screen's remote check).
         Without the age test such a stale refusal parked every task that had ever retried, the
         branch ran before each probe, and the probe it promised could never happen - the whole
         layer fell silent on a live host. A drop whose route is truly down keeps answering, so
         its fresh failures keep this guard tight; once a probe cycle passes in peace, the task
         runs, and a success puts it back to its own pace exactly as this law always promised. */
      if (known && known.status >= 400 && t.retries >= 1 && now - (Number(known.at) || 0) < PROBE) {
        t.due = now + PROBE;
        t.last = 'refused';
        continue;
      }
      t.running = true;
      let result = null;
      try { result = await t.fn(); } catch { result = null; }
      t.running = false;
      // The wire is the authority: a poll that returns nothing is not a failure, only a failure this
      // task's own call raised is.
      const failed = (result && result.ok === false) || failures > raisedBefore;
      if (!failed) {
        t.retries = 0;
        t.due = Date.now() + t.base;
        t.last = 'ok';
        continue;
      }
      const status = transportFailure() ? transportFailure().status : 0;
      if (status === 0 && t.retries < 1) {
        t.retries = 1;
        t.due = Date.now() + t.base;
        t.last = 'retry';
        continue;
      }
      /* A refusal gets no second attempt at the task's own pace - the slow liveness probe is the only
         thing that runs after it. `retries` is what the guard above reads, so it is raised here too:
         without it every tick asked a refusing host again, which is exactly the hammering this policy
         exists to stop. */
      t.retries = 1;
      t.due = Date.now() + PROBE;
      t.last = status >= 400 ? 'refused' : 'paused';
    }
  }

