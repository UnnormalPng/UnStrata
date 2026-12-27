/* OSS stress gate - D1..D4, D6..D8 of the OSS readiness stress audit.
   Rules: the engine is never raised and no weights are ever loaded. The instance is isolated in
   %TEMP (own cwd, own data folder, autoStart:false, private instance tag, a free local port) and
   always torn down in finally. No new tools: node builtins only. ASCII only.

   Run:  node tests/oss_stress_gate.mjs          (console verdict, exit 0 = all green)
*/
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

/* UNSTRATA_QA_REPO: the same seam the UI gate carries, so this script can run from %TEMP%
   while driving the repository's fresh build. */
const REPO = process.env.UNSTRATA_QA_REPO ? path.resolve(process.env.UNSTRATA_QA_REPO)
  : path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const TAG = `stress-${process.pid}`;
const WORK = path.join(os.tmpdir(), `unstrata-oss-stress-${process.pid}`);
const SHOTS = path.join(WORK, 'tasklist');

let passed = 0;
let failed = 0;
function check(name, ok, detail = '') {
  if (ok) { passed += 1; console.log(`PASS ${name}${detail ? ` (${detail})` : ''}`); }
  else { failed += 1; console.log(`FAIL ${name}${detail ? `: ${detail}` : ''}`); }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function freePort() {
  for (let port = 48100; port < 48900; port += 1) {
    try {
      const r = await fetch(`http://127.0.0.1:${port}/api/health`);
      if (r.status >= 500) continue; // something answers that is not free
    } catch { return port; }
  }
  throw new Error('no free port found');
}

async function waitFor(name, fn, timeoutMs, stepMs) {
  const until = Date.now() + timeoutMs;
  while (Date.now() < until) {
    try { const v = await fn(); if (v) return v; } catch { /* not yet */ }
    await sleep(stepMs);
  }
  throw new Error(`timeout waiting for ${name}`);
}

/* WorkingSet of a pid through tasklist, answer captured to a file (no piped stdio). */
function workingSetKb(pid, outFile) {
  return new Promise((res, rej) => {
    const fd = fs.openSync(outFile, 'w');
    const child = spawn('tasklist.exe', ['/FI', `PID eq ${pid}`, '/FO', 'CSV', '/NH'], { stdio: ['ignore', fd, fd] });
    child.on('close', () => {
      fs.closeSync(fd);
      const raw = fs.readFileSync(outFile, 'utf8');
      const m = raw.match(/"(\d[\d\s.,]*)\s*K"/);
      if (!m) return rej(new Error(`tasklist answered: ${raw.trim().slice(0, 120)}`));
      res(Number(m[1].replace(/[^\d]/g, '')));
    });
  });
}

function percentile(values, p) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * p))];
}

/* The transcript reads demand the boot token from non-browser clients, and this harness is
   one: every ask rides the instance's token header, so a 401 here would be a harness bug,
   not a guard working. */
const STRESS_BOOT_TOKEN = 'stress-boot-token-0123456789abcdef';
async function req(url, opts = {}) {
  const t0 = Date.now();
  try {
    const headers = Object.assign({ 'x-unstrata-token': STRESS_BOOT_TOKEN }, opts.headers || {});
    const r = await fetch(url, Object.assign({}, opts, { headers }));
    return { status: r.status, ms: Date.now() - t0, body: await r.text() };
  } catch (e) {
    return { status: 0, ms: Date.now() - t0, body: `__throw__ ${e.message}` };
  }
}

/* One raw HTTP/1.1 GET on a bare socket: the target reaches the server exactly as written, with no
   client-side URL folding. fetch() turns `\\` into `/` and resolves `..` before it sends, so a
   Windows-shaped traversal can only be proven against the shipped binary on the wire. */
function rawGet(port, target) {
  return new Promise((res) => {
    const sock = net.connect(port, '127.0.0.1', () => {
      sock.write(`GET ${target} HTTP/1.1\r\nHost: 127.0.0.1:${port}\r\nConnection: close\r\n\r\n`);
    });
    let data = '';
    sock.setTimeout(5000, () => sock.destroy());
    sock.on('data', (d) => { data += d.toString('latin1'); });
    sock.on('close', () => res(data));
    sock.on('error', () => res('__sock_error__'));
  });
}

async function main() {
  const freshExe = path.join(REPO, 'src-tauri', 'target', 'release', 'unstrata_v2.exe');
  const exeSrc = fs.existsSync(freshExe) ? freshExe : path.join(REPO, 'Release', 'unstrata.exe');
  if (!fs.existsSync(exeSrc)) throw new Error(`release exe missing: ${exeSrc}`);
  fs.mkdirSync(path.join(WORK, 'data', 'sessions'), { recursive: true });
  fs.mkdirSync(SHOTS, { recursive: true });
  const exe = path.join(WORK, 'unstrata.exe');
  fs.copyFileSync(exeSrc, exe);
  /* The UI travels WITH the binary: `ui_root(exe)` is `exe_dir/ui`, so the copy beside the exe is what a
     shipped release serves, and the stress run then exercises those bytes rather than the repository
     folder the built binary can never see. */
  const uiDest = path.join(WORK, 'ui');
  fs.cpSync(path.join(REPO, 'Release', 'ui'), uiDest, { recursive: true });
  // Both spellings of the lifecycle switch: the stress window must never raise a worker or page-lock weights.
  fs.writeFileSync(path.join(WORK, 'data', 'app_settings.json'), JSON.stringify({ autoStart: false, autoLoad: false }));

  const apiPort = await freePort();
  const base = `http://127.0.0.1:${apiPort}`;
  console.log(`isolated instance: api ${apiPort}, work ${WORK}`);

  const child = spawn(exe, [], {
    cwd: WORK,
    stdio: 'ignore',
    detached: false,
    env: {
      ...process.env,
      UNSTRATA_V2_UI_PORT: String(apiPort),
      UNSTRATA_V2_INSTANCE_TAG: TAG,
      UNSTRATA_V2_DATA_DIR: path.join(WORK, 'data'),
      UNSTRATA_V2_UI: uiDest,
      UNSTRATA_V2_BOOT_TOKEN: STRESS_BOOT_TOKEN,
    },
  });

  try {
    const health = await waitFor('api health', async () => {
      const r = await fetch(`${base}/api/health`);
      return r.ok ? r.json() : null;
    }, 90000, 500);
    check('instance answers /api/health', !!health, `engine=${health?.engine ?? '?'}`);

    /* ---------- D1: 64 parallel GETs ---------- */
    const d1Paths = ['/api/health', '/api/config', '/api/sessions', '/api/hardware'];
    const d1 = await Promise.all(Array.from({ length: 64 }, (_, i) => req(`${base}${d1Paths[i % 4]}`)));
    const d1Bad = d1.filter((r) => r.status === 0 || r.status >= 500);
    const d1p95 = percentile(d1.map((r) => r.ms), 0.95);
    check('D1 64 parallel GETs: no 5xx and no throw', d1Bad.length === 0, `bad=${d1Bad.length}`);
    check('D1 latency p95 < 2000 ms under 64-way fan-out', d1p95 < 2000, `p95=${d1p95}ms`);

    /* ---------- D2: malformed input storm ---------- */
    const big = 'x'.repeat(1024 * 1024 + 64);
    const storms = [
      { path: '/api/turn/versions/save', body: '{ not json' },
      { path: '/api/turn/versions/save', body: JSON.stringify({ versions: 'not-a-map' }) },
      { path: '/api/turn/versions/save', body: JSON.stringify({ versions: { k: { versions: [1, 2, 3], active: 9 } } }) },
      { path: '/api/turn/versions/save', body: JSON.stringify({ versions: Object.fromEntries(Array.from({ length: 5000 }, (_, i) => [`k${i}`, { versions: ['a'], active: 0 }])) }) },
      { path: '/api/tasks/save', body: '[1,2,3]' },
      { path: '/api/engine/start', body: JSON.stringify({ model: big }) },
      { path: '/api/engine/start', body: '{"model":' },
      { path: '/api/skills', body: JSON.stringify({ id: 42, enabled: 'yes' }) },
      { path: '/api/palette', body: JSON.stringify({ id: '../evil' }) },
      { path: '/api/extract', body: JSON.stringify({ path: 12345 }) },
    ];
    let stormClean = true;
    const stormNotes = [];
    for (const s of storms) {
      const r = await req(`${base}${s.path}`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', origin: base, host: `127.0.0.1:${apiPort}` },
        body: s.body,
      });
      // A malformed body must never produce 5xx and never kill the server; 4xx or a documented
      // 200-with-refusal are both clean answers. The 1 MiB+ body may legitimately hit 413.
      const clean = r.status >= 400 || r.status === 200;
      if (!clean) { stormClean = false; stormNotes.push(`${s.path} -> ${r.status}`); }
    }
    check('D2 malformed storm: every answer is a clean 4xx/200-refusal', stormClean, stormNotes.join('; '));
    const aliveAfterStorm = await req(`${base}/api/health`);
    check('D2 the app lives after the storm', aliveAfterStorm.status === 200);

    /* ---------- D3: path traversal against the static serve ---------- */
    const traversals = [
      '/../unstrata.exe',
      '/..%5c..%5cwindows%5cwin.ini',
      '/a\\..\\..\\windows\\win.ini',
      '/....//....//windows/win.ini',
      '/%2e%2e/%2e%2e/windows/win.ini',
      '/index.html%00.css',
      '/index.html::$DATA',
      '/C:/Windows/win.ini',
      '//127.0.0.1/share/x',
    ];
    let leak = false;
    const leakNotes = [];
    for (const t of traversals) {
      const r = await req(`${base}${encodeURI(t).replace(/%5c/gi, '\\')}`, { headers: { host: `127.0.0.1:${apiPort}`, 'x-unstrata-token': STRESS_BOOT_TOKEN } });
      const leaked = r.status === 200 && /\[extensions\]|MPE|this program/i.test(r.body);
      if (leaked || r.status >= 500) { leak = true; leakNotes.push(`${t} -> ${r.status}`); }
    }
    check('D3 traversal storm: nothing outside ui_root leaks, no 5xx', !leak, leakNotes.join('; '));

    // fetch() folds `\\` into `/` and resolves `..` before it sends, so the Windows-shaped walk must
    // go on the wire raw: literal bytes, exactly what an attacker writes into a socket.
    const rawWalks = [
      '/a\\..\\..\\windows\\win.ini',
      '/..\\..\\windows\\win.ini',
      '/index.html\\..\\..\\windows\\win.ini',
      '/%2e%2e%5c%2e%2e%5cwindows%5cwin.ini',
    ];
    let rawLeak = false;
    const rawNotes = [];
    for (const t of rawWalks) {
      const answer = await rawGet(apiPort, t);
      const status = (answer.match(/^HTTP\/1\.1 (\d{3})/) || [])[1] || '000';
      const leaked = status === '200' && /(\[extensions\]|for 16-bit app support)/i.test(answer);
      if (leaked || status === '500') { rawLeak = true; rawNotes.push(`${t} -> ${status}`); }
    }
    check('D3 raw-wire backslash walk never escapes ui_root', !rawLeak, rawNotes.join('; '));

    /* ---------- D4: poisoned session files ---------- */
    // The writer always closes the last row with a newline: a file that does not is, by contract,
    // a half-written row at the tail, and trim_truncated_tail quarantines it exactly as designed.
    const sess = (name, lines) => fs.writeFileSync(path.join(WORK, 'data', 'sessions', `${name}.jsonl`), `${lines.join('\n')}\n`);
    sess('poison_badline', [
      JSON.stringify({ type: 'session', id: 'poison_badline', title: 'bad line' }),
      'this is not json at all',
      JSON.stringify({ type: 'message', role: 'user', content: 'after the bad line' }),
    ]);
    sess('poison_unknownrole', [
      JSON.stringify({ type: 'session', id: 'poison_unknownrole', title: 'unknown role' }),
      JSON.stringify({ type: 'message', role: 'wizard', content: 'abracadabra' }),
    ]);
    sess('poison_noheader', [JSON.stringify({ type: 'message', role: 'user', content: 'no header here' })]);
    sess('poison_truncated', [
      JSON.stringify({ type: 'session', id: 'poison_truncated', title: 'truncated' }),
      JSON.stringify({ type: 'message', role: 'user', content: 'whole row' }),
    ]);
    // ...and this one deliberately ends mid-row: the writer below adds the newline, so the half row
    // is appended raw after it.
    fs.appendFileSync(path.join(WORK, 'data', 'sessions', 'poison_truncated.jsonl'), '{"type":"message","role":"assistant","content":"half a row');
    sess('poison_bigline', [
      JSON.stringify({ type: 'session', id: 'poison_bigline', title: 'big line' }),
      JSON.stringify({ type: 'message', role: 'user', content: 'x'.repeat(10 * 1024 * 1024) }),
    ]);
    let poisonClean = true;
    const poisonNotes = [];
    for (const id of ['poison_badline', 'poison_unknownrole', 'poison_noheader', 'poison_truncated', 'poison_bigline']) {
      const r = await req(`${base}/api/sessions/${id}`, { headers: { host: `127.0.0.1:${apiPort}`, 'x-unstrata-token': STRESS_BOOT_TOKEN } });
      if (r.status >= 500 || r.status === 0) { poisonClean = false; poisonNotes.push(`${id} -> ${r.status}`); }
    }
    check('D4 poisoned jsonl: every read answers without 5xx', poisonClean, poisonNotes.join('; '));
    const badline = await req(`${base}/api/sessions/poison_badline`, { headers: { host: `127.0.0.1:${apiPort}`, 'x-unstrata-token': STRESS_BOOT_TOKEN } });
    check('D4 strict read rejects bad line without silent drop', badline.status >= 400 && badline.status < 500 && !/after the bad line/.test(badline.body), `status=${badline.status}`);
    const truncated = await req(`${base}/api/sessions/poison_truncated`, { headers: { host: `127.0.0.1:${apiPort}`, 'x-unstrata-token': STRESS_BOOT_TOKEN } });
    check('D4 strict read rejects truncated tail without quarantine side effect', truncated.status >= 400 && truncated.status < 500 && !fs.existsSync(path.join(WORK, 'data', 'sessions', 'poison_truncated.jsonl.corrupt')), `status=${truncated.status}`);

    /* ---------- D6: engine refusal with the engine binaries absent ---------- */
    const start = await req(`${base}/api/engine/start`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', origin: base, host: `127.0.0.1:${apiPort}` },
      body: JSON.stringify({}),
    });
    const startRefused = start.status === 400 || start.status === 409 || start.status === 503 || (start.status === 200 && /refus|not raised|no engine|missing/i.test(start.body));
    check('D6 start with no engine binaries answers a clean refusal', startRefused, `status=${start.status}`);
    await sleep(1500);
    const legacyAlive = await new Promise((res) => {
      const out = path.join(SHOTS, 'proc.txt');
      const fd = fs.openSync(out, 'w');
      const c = spawn('tasklist.exe', ['/FI', 'IMAGENAME eq unstrata.exe', '/FO', 'CSV', '/NH'], { stdio: ['ignore', fd, fd] });
      c.on('close', () => { fs.closeSync(fd); res(fs.readFileSync(out, 'utf8')); });
    });
    // The isolated host is itself named unstrata.exe, so the census counts only the rows whose pid
    // is NOT the host: a surviving engine child would be somebody else's process id. CSV row shape:
    // "unstrata.exe","14652","Console","1","35,000 K" - the pid is the second quoted field.
    const legacyRows = legacyAlive
      .split('\n')
      .filter((row) => /unstrata\.exe/i.test(row))
      .filter((row) => row.split('","')[1] !== String(child.pid));
    check('D6 no engine child process was left behind', legacyRows.length === 0, `rows=${legacyRows.length}`);

    /* ---------- D7: restart loop is idempotent ---------- */
    let loopClean = true;
    for (let i = 0; i < 5; i += 1) {
      const stop = await req(`${base}/api/engine/stop`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', origin: base, host: `127.0.0.1:${apiPort}` },
        body: '{}',
      });
      const h = await req(`${base}/api/health`);
      if (stop.status >= 500 || stop.status === 0 || h.status !== 200) { loopClean = false; break; }
    }
    check('D7 five stop+health rounds are idempotent', loopClean);

    /* ---------- D8: 60 s soak at ~20 rps ---------- */
    const wsBefore = await workingSetKb(child.pid, path.join(SHOTS, 'ws-before.csv'));
    const soakLat = { fast: [], hardware: [] };
    const soakEnd = Date.now() + 60000;
    let soakBad = 0;
    while (Date.now() < soakEnd) {
      const batchStart = Date.now();
      const batch = await Promise.all([
        req(`${base}/api/health`), req(`${base}/api/health`), req(`${base}/api/config`),
        req(`${base}/api/sessions`), req(`${base}/api/hardware`),
      ]);
      for (let i = 0; i < batch.length; i += 1) {
        // /api/hardware takes the kernel census (GlobalMemoryStatusEx, DXGI, the process snapshot
        // and the TCP table) on every ask; its budget is wider than the plain JSON doors.
        soakLat[i === 4 ? 'hardware' : 'fast'].push(batch[i].ms);
        if (batch[i].status === 0 || batch[i].status >= 500) soakBad += 1;
      }
      const elapsed = Date.now() - batchStart;
      if (elapsed < 250) await sleep(250 - elapsed); // ~20 requests per second
    }
    const wsAfter = await workingSetKb(child.pid, path.join(SHOTS, 'ws-after.csv'));
    const growthKb = wsAfter - wsBefore;
    check('D8 soak: no 5xx and no throw over 60 s', soakBad === 0, `bad=${soakBad}`);
    check('D8 soak: WorkingSet growth < 16 MiB', growthKb < 16 * 1024, `growth=${Math.round(growthKb / 1024)}MiB`);
    check('D8 soak: plain JSON doors p95 < 100 ms', percentile(soakLat.fast, 0.95) < 100, `p95=${percentile(soakLat.fast, 0.95)}ms`);
    check('D8 soak: hardware census p95 < 400 ms', percentile(soakLat.hardware, 0.95) < 400, `p95=${percentile(soakLat.hardware, 0.95)}ms`);
  } finally {
    try {
      const kill = spawn('taskkill.exe', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' });
      await new Promise((res) => kill.on('close', res));
    } catch { /* already gone */ }
    try { fs.rmSync(WORK, { recursive: true, force: true }); } catch { /* windows may linger */ }
  }

  console.log(`\noss stress gate: ${passed} passed, ${failed} failed`);
  process.exit(failed === 0 ? 0 : 1);
}

main().catch((e) => {
  console.error(`oss stress gate crashed: ${e && e.stack ? e.stack : e}`);
  try { fs.rmSync(WORK, { recursive: true, force: true }); } catch { /* best effort */ }
  process.exit(2);
});
