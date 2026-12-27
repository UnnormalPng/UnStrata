/* The agentic runner: the state one chat's run owns, and the decisions the loop makes from it.

   No DOM in this file, on purpose. A run belongs to a chat, not to the view that happens to be mounted:
   the person switching to another chat must not abort it, and one chat's tool cards must never be
   painted into another chat's transcript. Every record here is keyed by chatId, and the view binds to a
   record when it is showing that chat and unbinds when it is not.

   The same reason the decisions live here rather than inline in the renderer: they are pure, so they can
   be driven from a script and argued about with numbers instead of screenshots. */

const runners = new Map();

/* How many chat records this window keeps. Opening a chat allocates one, and a long session that
   wanders through chats would otherwise carry a read ledger, a hash history and an AbortController for
   every chat it ever touched. Finished and aborted records are dropped when the pool fills; a chat that
   is still running is never evicted. */
const RUNNER_POOL = 64;

/* The write lock, one entry per normalized workspace root. Reads are free to run in parallel across
   chats; two chats writing the same tree is how a file ends up half one model's edit and half another's. */
const writersByWorkspace = new Map();

/* One segment is 50 tool calls, and a prompt may run five of them while it keeps making progress. The
   soft checkpoint at each boundary is a status line, not a stop: a long task is legitimate, a long task
   that repeats itself is not. */
export const SEGMENT_STEPS = 50;
export const MAX_SEGMENTS = 5;
export const MAX_STEPS_PER_PROMPT = SEGMENT_STEPS * MAX_SEGMENTS;

/* Package 2: the budget escalation. Four steps before a segment runs out, the ephemeral status line
   stops reporting the ceiling silently and names it, so the model hears the segment closing while it
   can still act - consolidate, verify, or call finish_task - rather than being cut off mid-edit at the
   boundary. Returns '' when there is nothing to warn about. */
export function budgetWarning(steps, segment) {
  const used = Number(steps) || 0;
  const withinSegment = used % SEGMENT_STEPS;
  const left = withinSegment === 0 ? SEGMENT_STEPS : SEGMENT_STEPS - withinSegment;
  if (left > 4) return '';
  const segmentsLeft = Math.max(0, MAX_SEGMENTS - (Number(segment) || 0));
  if (segmentsLeft <= 0) {
    return `budget: this is the LAST segment and ${left} step(s) remain - verify now and call finish_task`;
  }
  return `budget: ${left} step(s) left in this segment, ${segmentsLeft} segment(s) after it - consolidate and verify before the boundary`;
}

/* Six steps in a row that changed nothing this model has not already seen is the point to stop and say
   so, rather than spend the next hundred on the same failing test. */
const ZERO_PROGRESS_HALT = 6;

/* A plain-text stop in the middle of an agentic turn is usually the model waiting for permission it will
   never get. Two internal nudges is the whole allowance; a third is the loop arguing with itself. */
export const MAX_INTERNAL_NUDGES = 2;
/* UI Overhaul 2: the self-healing allowance for tool calls whose arguments arrived as text that is
   not JSON. Each repair hands the model a compact validation hint as that call's own tool result and
   lets it re-send exactly that call; the allowance is small per turn, and a model that keeps emitting
   the same broken call runs into the signature loop breaker instead of burning steps on it. */
export const MAX_ARG_REPAIRS_PER_TURN = 3;
export const INTERNAL_NUDGE_TEXT = 'Continue the task with tools. If the work is done, call finish_task; if you need something only the person can give, call ask_user. Do not answer in prose and wait.';

/* A transient engine failure is retried three times, backing off. Anything past that is reported. */
export const TRANSIENT_RETRY_WAITS_MS = [1000, 3000, 8000];
const TRANSIENT_HTTP = [502, 503];

/* Performance Package 1: the entropy watchdog cuts a degenerate stream and hands back one retry card
   with a gentle frequency penalty. Two re-asks per continuation step is the whole allowance - the
   watchdog itself caps its cards at two, and a third identical failure is reported, not retried. */
export const MAX_LOOP_RETRIES_PER_STEP = 2;

/* The block compaction trigger: 88 percent of the window the engine actually serves. Below it nothing in
   the history is touched at all, because rewriting the prefix is what throws away the engine's KV cache. */
const COMPACT_AT_RATIO = 0.88;
export const MAX_OVERFLOW_RETRIES_PER_TURN = 2;

/* The file families the verification gate cares about. A changed .rs that was never tested is not a
   finished task; a changed .md is. */
const EXECUTABLE_SUFFIXES = ['rs', 'toml', 'js', 'mjs', 'ts', 'tsx', 'py', 'go', 'c', 'cpp', 'h', 'ps1', 'sh', 'bat', 'cmd'];
const DOCUMENT_SUFFIXES = ['md', 'txt', 'json', 'css', 'html'];

/* The two tools that end a turn. They are always executed last in a batch, because a batch that calls
   finish_task and then edits a file has finished nothing. */
const TERMINAL_TOOLS = ['ask_user', 'finish_task'];
const READ_ONLY_TOOLS = ['read_slice', 'grep', 'fast_search', 'file_outline', 'read_skill', 'sys_probe', 'data_probe', 'compute_verify', 'web_read_page', 'web_search'];

function suffixOf(path) {
  const name = String(path || '').split(/[\\/]/).pop() || '';
  const at = name.lastIndexOf('.');
  return at > 0 ? name.slice(at + 1).toLowerCase() : '';
}

function isExecutableFile(path) {
  return EXECUTABLE_SUFFIXES.includes(suffixOf(path));
}

/* Package 2: the layered verification tier of one path. The old gate asked every changed file for a
   full suite run, which dragged a whole `cargo test` through a one-line CSS fix and, worse, said
   nothing at all about a stylesheet or a page because those were "documents" and untracked. Now each
   family owes exactly the check that can actually break it:

   - rust   : anything under src-tauri/, any Cargo.* manifest, any .rs/.toml - owes a full cargo test.
   - static : .css/.js/.mjs/.html/.htm/.json - owes the host's static gates (a pass of static_check),
              which run node --check for JS when node is on PATH and the pure-Rust fallback when not.
   - exempt : .md/.txt and anything with no buildable meaning - owes nothing.
   - other  : the remaining executable families (py/go/c/ps1/...) keep the old dirtyFiles behaviour. */
function verificationTier(path) {
  const name = String(path || '').split(/[\\/]/).pop().toLowerCase();
  const suffix = suffixOf(path);
  const slashed = String(path || '').replace(/\\/g, '/').toLowerCase();
  if (slashed === 'src-tauri' || slashed.startsWith('src-tauri/') || slashed.includes('/src-tauri/')) return 'rust';
  if (name.startsWith('cargo.')) return 'rust';
  if (suffix === 'rs' || suffix === 'toml') return 'rust';
  if (suffix === 'md' || suffix === 'txt') return 'exempt';
  if (suffix === 'css' || suffix === 'js' || suffix === 'mjs' || suffix === 'html' || suffix === 'htm' || suffix === 'json') return 'static';
  if (isExecutableFile(path)) return 'other';
  return 'exempt';
}

/* A workspace root as one key. The same folder written as `C:\work` and `C:\work\` must not be two
   locks, and Windows names are not case sensitive. */
function normalizeWorkspace(root) {
  let text = String(root || '').trim().replace(/[\\/]+$/, '');
  if (!text) return '';
  text = text.replace(/[\\/]/g, '\\');
  return text.toLowerCase();
}

export function runnerFor(chatId) {
  const id = String(chatId || '');
  let runner = runners.get(id);
  if (!runner) {
    runner = {
      chatId: id,
      /* Whether this turn is agentic at all. A plain question that gets a prose answer is not a task, and
         finish_task on turn zero is then a conversational close rather than a gate to pass. */
      agenticMode: false,
      /* Set when finish_task was accepted: the next plain-text answer closes the turn instead of
         triggering a nudge. */
      awaitingFinalResponse: false,
      /* What the workspace looked like when this prompt started, so a file that was already dirty before
         the model touched it never blocks completion. */
      baselineDirtyMap: new Map(),
      /* Executable files this run changed and has not yet verified. */
      dirtyFiles: new Map(),
      /* Package 2: the static-tier files (css/js/html/json) this run changed and has not yet passed
         through the host's static gates. A pass of static_check clears one; finish_task refuses while
         any remain, so a stylesheet or a page can no longer slip through unverified the way an
         untracked "document" used to. */
      pendingGates: new Set(),
      lastVerificationFailed: false,
      /* The last content hash seen per path, and how often each hash has been visited: the difference
         between a rollback (A to B to A, legitimate) and an oscillation (A to B to A to B, a loop). */
      fileHashHistory: new Map(),
      /* Read ledger for this run: a slice of a file already handed over is not new information. */
      seenReads: new Set(),
      /* Command ledger: the same exit code over the same normalized output is the same result. */
      seenCommands: new Set(),
      zeroProgressStreak: 0,
      /* How many steps of this run have been counted as progress, in total. The segment boundary reads
         it: a run that crosses a whole 50-step segment without raising this number is spending its
         ceiling on work that changes nothing, and the segment is where that gets named out loud. */
      progressMarks: 0,
      marksAtLastSegment: 0,
      haltedReason: '',
      steps: 0,
      segment: 0,
      nudgesInjected: 0,
      emptyReasoningRetries: 0,
      /* UI Overhaul 2: invalid-argument repairs spent this turn. Reset at the top of every tool loop
         run, so the allowance belongs to one turn and never leaks into the next. */
      argRepairRetries: 0,
      toolCallsThisTurn: 0,
      steeringQueue: [],
      abortController: typeof AbortController === 'function' ? new AbortController() : { signal: { aborted: false }, abort() {} },
      /* The view bound to this run right now, if any. Painting goes through it, so a detached view simply
         does not receive the frame. */
      view: null,
    };
    if (runners.size >= RUNNER_POOL) {
      for (const [key, record] of runners) {
        if (record.finished || record.aborted) {
          releaseWorkspace(record);
          runners.delete(key);
        }
      }
    }
    runners.set(id, runner);
  }
  return runner;
}

export function dropRunner(chatId) {
  const id = String(chatId || '');
  const runner = runners.get(id);
  if (runner) {
    releaseWorkspace(runner);
    runners.delete(id);
  }
}

export function isRunning(chatId) {
  const runner = runners.get(String(chatId || ''));
  return Boolean(runner && !runner.finished);
}

/* The write lock. A chat that already holds it may keep working; a second chat asking for the same root
   is refused with the chat that holds it, so the person can see who is busy rather than guessing. */
export function claimWorkspace(runner, root) {
  const key = normalizeWorkspace(root);
  if (!key) return { ok: false, reason: 'no workspace root was named for this run' };
  const holder = writersByWorkspace.get(key);
  if (holder && holder !== runner.chatId) return { ok: false, busyBy: holder, root: key };
  writersByWorkspace.set(key, runner.chatId);
  runner.workspaceKey = key;
  return { ok: true, root: key };
}

export function releaseWorkspace(runner) {
  if (!runner || !runner.workspaceKey) return;
  if (writersByWorkspace.get(runner.workspaceKey) === runner.chatId) writersByWorkspace.delete(runner.workspaceKey);
  delete runner.workspaceKey;
}


/* Steering: a message typed while the run is working. It is not an interrupt - the tool batch in flight
   finishes, and the words go in as a user frame immediately before the next inference call. */
export function queueSteering(chatId, message) {
  const runner = runnerFor(chatId);
  const text = String(message || '').trim();
  if (text) runner.steeringQueue.push(text);
  return runner.steeringQueue.length;
}

export function takeSteering(runner) {
  if (!runner || !runner.steeringQueue.length) return [];
  return runner.steeringQueue.splice(0, runner.steeringQueue.length);
}

/* Take one message, not the whole queue. The remaining entries stay queued for the next turn. */
export function takeNextSteering(runner) {
  if (!runner || !runner.steeringQueue.length) return '';
  return runner.steeringQueue.shift();
}

/* UI Overhaul 4: the queue bar's Cancel door empties this chat's steering queue and nothing else. */
export function clearSteering(chatId) {
  const runner = runners.get(String(chatId || ''));
  if (runner) runner.steeringQueue.length = 0;
}

export function abortRun(chatId, reason) {
  /* Look the record up rather than create one. A Stop pressed in a chat that is not running has nothing
     to abort, and allocating a record for it would keep a ledger alive for a chat that never ran. */
  const runner = runners.get(String(chatId || ''));
  if (!runner) return '';
  runner.abortController.abort();
  runner.aborted = true;
  runner.haltedReason = String(reason || 'aborted by the person');
  releaseWorkspace(runner);
  return runner.haltedReason;
}

/* The one question every step asks. Nothing after this returns true may touch the transcript or send a
   request: an aborted run that keeps writing is how a cancelled turn ends up half applied. */
export function aborted(runner) {
  return Boolean(!runner || runner.aborted || (runner.abortController && runner.abortController.signal && runner.abortController.signal.aborted));
}

export function bindView(runner, view) {
  if (runner) runner.view = view || null;
}

export function paint(runner, kind, text) {
  if (!runner || !runner.view || typeof runner.view[kind] !== 'function') return;
  runner.view[kind](text);
}

/* Transient numbers are what make two identical failures look like progress: the same failing test
   reported with a new duration, a new pid and a new timestamp reads as a different command output, and a
   loop then looks like forward motion for a hundred steps. */
export function normalizeOutput(text) {
  let out = String(text || '');
  out = out.replace(/\b\d+(?:[.,]\d+)?\s?(?:ms|milliseconds?|s|secs?|seconds?|mins?|minutes?|hours?)\b/gi, '<duration>');
  out = out.replace(/\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2})?(?:\.\d+)?(Z|[+-]\d{2}:?\d{2})?\b/g, '<timestamp>');
  out = out.replace(/\b\d{1,2}:\d{2}(:\d{2})?\b/g, '<clock>');
  out = out.replace(/\b0x[0-9a-f]{4,}\b/gi, '<address>');
  out = out.replace(/\b(?:pid|process id|taskkill \/pid|thread id)\D{0,3}\d+\b/gi, '<pid>');
  out = out.replace(/\b\d+\s*(?:bytes?|KiB|MiB|GiB|MB|GB|kB)\b/gi, '<size>');
  out = out.replace(/[ \t]+/g, ' ');
  return out.trim();
}

/* FNV-1a over the normalized text plus the exit code. The hash is a loop detector, not a security
   boundary, and it has to be stable across reloads, which a string comparison of a megabyte is not. */
export function outputHash(exitCode, normalized) {
  let hash = 0x811c9dc5;
  const text = `${Number(exitCode) || 0}|${String(normalized || '')}`;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash.toString(16);
}

/* One step of the run, described by what it touched. The answer says whether this step taught the model
   anything new, and the streak is what stops a run that is only re-reading its own work. */
export function noteToolStep(runner, step) {
  if (!runner || !step) return { progressed: false, streak: runner ? runner.zeroProgressStreak : 0, halted: false };
  runner.steps += 1;
  let progressed = false;

  if (step.kind === 'read') {
    const key = `${String(step.path || '')}|${Number(step.startLine) || 1}|${Number(step.endLine) || 0}|${String(step.fileHash || '')}`;
    if (!runner.seenReads.has(key)) {
      runner.seenReads.add(key);
      progressed = true;
    }
  } else if (step.kind === 'write') {
    const path = String(step.path || '');
    const hash = String(step.fileHash || '');
    const history = runner.fileHashHistory.get(path) || [];
    /* A to B to A is a rollback and is progress: undoing a bad edit is real work. A to B to A to B is the
       model re-applying the change it just removed, which is a loop and is not. */
    const visits = history.filter((seen) => seen === hash).length;
    const previous = history.length ? history[history.length - 1] : '';
    if (hash !== previous && visits < 2) progressed = true;
    history.push(hash);
    runner.fileHashHistory.set(path, history);
    const touchedTier = verificationTier(path);
    if (touchedTier === 'rust' || touchedTier === 'other') runner.dirtyFiles.set(path, hash);
    else if (touchedTier === 'static') runner.pendingGates.add(path);
    if (visits >= 2) {
      runner.oscillating = true;
      runner.haltedReason = `the same edit to ${path} has been applied and undone twice: the model is oscillating, not converging`;
    }
  } else if (step.kind === 'command') {
    const key = `${Number(step.exitCode) || 0}|${String(step.outputHash || '')}`;
    if (!runner.seenCommands.has(key)) {
      runner.seenCommands.add(key);
      progressed = true;
    }
  }

  runner.zeroProgressStreak = progressed ? 0 : runner.zeroProgressStreak + 1;
  if (progressed) runner.progressMarks += 1;
  const halted = runner.zeroProgressStreak >= ZERO_PROGRESS_HALT || Boolean(runner.oscillating);
  if (halted && !runner.haltedReason) {
    runner.haltedReason = `${runner.zeroProgressStreak} steps in a row produced nothing this run has not already seen`;
  }
  return { progressed, streak: runner.zeroProgressStreak, halted, reason: runner.haltedReason };
}

/* What a command says about verification. `cargo check` and a filtered single test are not the full
   suite, and clearing a dirty file on either is how a broken build gets reported as finished. */
function classifyVerification(command) {
  const line = String(command || '').toLowerCase();
  const family = line.includes('cargo') ? 'rust' : (/(^|[\s;])(npm|pnpm|yarn|node|tsc)\b/.test(line) ? 'js' : '');
  if (!family) return { family: '', fullSuite: false, kind: '' };
  if (family === 'rust') {
    if (/\bcargo\s+(check|clippy)/.test(line)) return { family, fullSuite: false, kind: 'cargo check' };
    if (/\bcargo\s+test\b/.test(line)) {
      const after = line.split(/\bcargo\s+test\b/)[1] || '';
      const filtered = /(^|\s)(--?filter|-I)\b|(^|\s)[a-z0-9_]{3,}($|\s)/i.test(after.replace(/--[a-z-]+/g, ' ').replace(/-j\s*\d+/g, ' '));
      return { family, fullSuite: !filtered, kind: filtered ? 'cargo test (filtered)' : 'cargo test' };
    }
    if (/\bcargo\s+(build|run)/.test(line)) return { family, fullSuite: false, kind: 'cargo build' };
    return { family, fullSuite: false, kind: 'cargo' };
  }
  if (/\b(tsc|npm\s+(run\s+)?test|pnpm\s+(run\s+)?test|yarn\s+test)\b/.test(line)) return { family, fullSuite: true, kind: 'js suite' };
  if (/\bnode\s+--check\b/.test(line)) return { family, fullSuite: false, kind: 'node --check' };
  return { family, fullSuite: false, kind: 'node' };
}

export function noteVerificationResult(runner, command, exitCode) {
  if (!runner) return null;
  const verdict = classifyVerification(command);
  if (!verdict.family) return verdict;
  const passed = Number(exitCode) === 0;
  if (verdict.fullSuite) {
    runner.lastVerificationFailed = !passed;
    if (passed) {
      /* The suite passed: the files of that family this run changed are no longer unverified. Files of
         another family stay dirty, because a green cargo test says nothing about a JavaScript edit. */
      for (const [path] of [...runner.dirtyFiles]) {
        const suffix = suffixOf(path);
        if ((verdict.family === 'rust' && (suffix === 'rs' || suffix === 'toml'))
          || (verdict.family === 'js' && ['js', 'mjs', 'ts', 'tsx'].includes(suffix))) {
          runner.dirtyFiles.delete(path);
        }
      }
    }
  } else if (!passed) {
    runner.lastVerificationFailed = true;
  }
  return verdict;
}

export function noteBaseline(runner, entries) {
  if (!runner) return;
  for (const entry of Array.isArray(entries) ? entries : []) {
    const path = String(entry && entry.path ? entry.path : entry || '');
    if (path) runner.baselineDirtyMap.set(path, String(entry && entry.hash ? entry.hash : ''));
  }
}

export function noteFileTouched(runner, path, hash) {
  if (!runner) return;
  const name = String(path || '');
  if (!name || runner.baselineDirtyMap.has(name)) {
    /* Already dirty before this prompt started: the run did not make it dirty and is not on the hook for
       verifying somebody else's unfinished work. */
    return;
  }
  const tier = verificationTier(name);
  if (tier === 'rust' || tier === 'other') runner.dirtyFiles.set(name, String(hash || ''));
  else if (tier === 'static') runner.pendingGates.add(name);
}

/* Package 2: a static_check pass clears one static-tier file. The host ran the gates over the file as
   it stands on disk and answered ok, so the sheet/page/script is no longer unverified - no cargo test
   dragged through it. A failure leaves it pending, and finish_task will still ask. */
export function noteStaticCheck(runner, path, ok) {
  if (!runner) return;
  const name = String(path || '');
  if (!name) return;
  if (ok) runner.pendingGates.delete(name);
}

/* The gate in one function. Every branch answers with the reason the model is given, so a refusal teaches
   the next step instead of just blocking it. */
export function finishTaskVerdict(runner, unverifiedReason) {
  if (!runner) return { accept: true, reason: '' };
  const reason = String(unverifiedReason || '').trim();
  if (!runner.agenticMode) {
    runner.awaitingFinalResponse = true;
    return { accept: true, conversational: true, reason: 'OK. Output your concise final response to the user without calling tools.' };
  }
  if (runner.lastVerificationFailed) {
    if (!reason) {
      return { accept: false, reason: 'finish_task refused: the last verification run failed. Either fix it or pass unverified_reason saying why you are stopping anyway.' };
    }
  }
  const pending = [...runner.dirtyFiles.keys()];
  if (pending.length) {
    if (!reason) {
      return { accept: false, reason: `finish_task refused: these changed files have not passed a full suite run: ${pending.join(', ')}. Run the suite for that family, or pass unverified_reason.` };
    }
  }
  /* Package 2: the static tier. A changed sheet, page, script or JSON owes the host's static gates,
     not a cargo test - run static_check on it and a pass clears it here. */
  const gates = [...runner.pendingGates];
  if (gates.length) {
    if (!reason) {
      return { accept: false, reason: `finish_task refused: these changed files have not passed the static gates: ${gates.join(', ')}. Run static_check on each (it runs node --check for JS when available, the pure-Rust fallback otherwise) and a pass clears it, or pass unverified_reason.` };
    }
  }
  runner.awaitingFinalResponse = true;
  runner.finished = true;
  releaseWorkspace(runner);
  return { accept: true, reason: 'OK. Output your concise final response to the user without calling tools.' };
}

/* Terminal tools last, always. A batch that asks the person a question and then edits three files has
   answered a question the person has not had time to ask. */
export function orderBatch(calls) {
  const list = Array.isArray(calls) ? calls.slice() : [];
  const ordinary = list.filter((call) => !TERMINAL_TOOLS.includes(String(call && call.name || '')));
  const terminal = list.filter((call) => TERMINAL_TOOLS.includes(String(call && call.name || '')));
  return ordinary.concat(terminal);
}

/* After a mutating tool in the batch fails, the rest of the batch that could build on the broken state
   is skipped; read-only tools still run, because what they report is still true. */
export function skipAfterFailure(calls, failedIndex) {
  const list = Array.isArray(calls) ? calls.slice() : [];
  return list.map((call, index) => {
    if (index <= failedIndex) return { call, run: true };
    const name = String(call && call.name || '');
    if (READ_ONLY_TOOLS.includes(name)) return { call, run: true };
    if (name === 'finish_task') return { call, run: false, reason: 'Skipped: earlier edit in this batch failed' };
    if (name === 'ask_user') return { call, run: true };
    return { call, run: false, reason: 'Skipped: earlier edit in this batch failed' };
  });
}

/* The recovery messages. Each one names what the model did wrong in the words the next attempt can act
   on; a generic "try again" is how a format error survives forty steps. */
export function recoveryFor(answer) {
  const text = String((answer && answer.content) || '');
  const calls = Array.isArray(answer && answer.tool_calls) ? answer.tool_calls : [];
  if (!calls.length && /<tool_call|<function[=\s]/i.test(text)) {
    return { kind: 'format', message: 'Your tool call was written as text inside the answer and never reached the host. Emit it as a structured tool_calls entry with a name and JSON arguments, with no angle-bracket markup.' };
  }
  const broken = calls.find((call) => call && call.argumentsMalformed);
  if (broken) {
    return { kind: 'arguments', message: `The arguments of ${String(broken.name || 'a tool call')} are not valid JSON. Re-send that one call with a JSON object as arguments.` };
  }
  if (answer && answer.finish_reason === 'length') {
    if (calls.length) {
      return { kind: 'length', message: 'The answer was cut off at the token limit. Split the write into smaller multi_edit chunks and send one at a time.' };
    }
    return { kind: 'length', message: 'The answer was cut off while still thinking, with no tool call emitted. Shorten the reasoning and emit the tool call now.' };
  }
  return null;
}

/* A turn that spent its reasoning budget but returned no content and no tool call is a stall: the model
   has thought but done nothing. The allowance is two ephemeral nudges - never persisted, never in Frame 0,
   so the system prefix and every historical turn stay byte-identical across the run. The final retry
   issues a no-tools completion turn so the turn always closes instead of stalling at the ceiling. */
const EMPTY_REASONING_RETRIES = 2;
const EMPTY_REASONING_NUDGE = 'You produced reasoning but no answer and no tool call. Call a tool now, or if the work is done call finish_task. Do not think again.';
const EMPTY_REASONING_FINAL = 'You have produced no answer and no tool call. End the turn now: call finish_task with your verdict, or give a short plain-text answer. No more tools, no more reasoning.';

/* The decision for a reasoning-only turn (no content, no tool call). Returns the nudge to send and
   whether this retry is the final no-tools completion turn, or null when the allowance is spent. */
export function emptyContentRetry(retriesSoFar) {
  if (retriesSoFar >= EMPTY_REASONING_RETRIES) return null;
  const finalCompletion = retriesSoFar === EMPTY_REASONING_RETRIES - 1;
  return { nudge: finalCompletion ? EMPTY_REASONING_FINAL : EMPTY_REASONING_NUDGE, finalCompletion };
}

/* Whether a stream failure is worth retrying. A 502 or 503 from the engine, or a socket that died before
   the stream closed, is the engine having a moment; a 400 is a prompt the template refused, and retrying
   it forty times produces the same 400. */
export function isTransientFailure(error) {
  if (!error) return false;
  const status = Number(error.status || error.statusCode || 0);
  if (TRANSIENT_HTTP.includes(status)) return true;
  return Boolean(error.socketDropped || error.kind === 'socket');
}

/* The compaction decision. Below the trigger nothing is rewritten at all: the prefix is what the engine
   has cached, and touching it costs the whole run its speed. */
export function shouldCompact(usedTokens, contextTokens, overflowCaught) {
  const used = Number(usedTokens) || 0;
  const total = Number(contextTokens) || 0;
  if (overflowCaught) return true;
  if (total <= 0) return false;
  return used / total >= COMPACT_AT_RATIO;
}

/* One block compaction. The system frame and the opening ask stay byte-identical, the newest intact
   assistant/tool group stays whole, and the oldest half of the tool outputs collapse to one line each.
   A call and its result are never split: a tool_call_id with no matching frame is the 400 this loop is
   built to avoid. */
export function compactBlocks(messages) {
  const frames = Array.isArray(messages) ? messages.slice() : [];
  if (frames.length < 6) return { frames, collapsed: 0 };
  const head = [];
  while (head.length < 2 && frames.length && ['system', 'user'].includes(frames[0].role)) head.push(frames.shift());
  const tail = [];
  while (frames.length && (frames[frames.length - 1].role === 'assistant' || frames[frames.length - 1].role === 'tool')) {
    tail.unshift(frames.pop());
    if (tail.some((frame) => frame.role === 'assistant' && Array.isArray(frame.tool_calls) && frame.tool_calls.length)) break;
  }
  const middle = frames;
  const half = Math.floor(middle.length / 2);
  let collapsed = 0;
  const kept = middle.map((frame, index) => {
    if (index >= half || frame.role !== 'tool') return frame;
    const text = String(frame.content || '');
    if (text.length <= 160) return frame;
    collapsed += 1;
    const first = text.split('\n')[0].slice(0, 120);
    return { ...frame, content: `[compacted ${text.length} chars] ${first}` };
  });
  return { frames: head.concat(kept, tail), collapsed };
}
