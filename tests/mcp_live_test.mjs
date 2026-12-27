/* MCP live test - the wire against a REAL host, not a stub.
   Boots one isolated copy of the release exe in %TEMP% (its own data folder, its
   own instance tag, a boot token this script names, no weights, autoStart off),
   spawns tests/mcp_server.mjs against its API over stdio, and drives the full
   handshake plus every read tool through the JSON-RPC wire. Nothing here touches
   the user's running instance, the release data folder or any model weights.

   Usage:  node tests/mcp_live_test.mjs [--keep]
   Exit 0 = every check passed. */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..');
const KEEP = process.argv.includes('--keep');
const TAG = `mcp-live-${Date.now()}`;
const WORK = path.join(os.tmpdir(), `unstrata-${TAG}`);
const TOKEN = 'mcp-live-test-token-0123456789';

const results = [];
function check(name, ok, detail) {
  results.push({ name, ok: !!ok });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail !== undefined ? `  [${detail}]` : ''}`);
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function freePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.once('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
  });
}

function tasklistHas(pid) {
  return new Promise((resolve) => {
    const child = spawn('tasklist.exe', ['/FI', `PID eq ${pid}`, '/FO', 'CSV', '/NH'], { stdio: 'pipe' });
    let out = '';
    child.stdout.on('data', (d) => { out += d; });
    child.once('close', () => resolve(out.includes(String(pid))));
  });
}

async function main() {
  const freshExe = path.join(REPO, 'src-tauri', 'target', 'release', 'unstrata_v2.exe');
  const exeSrc = fs.existsSync(freshExe) ? freshExe : path.join(REPO, 'Release', 'unstrata.exe');
  if (!fs.existsSync(exeSrc)) throw new Error(`release exe missing: ${exeSrc}`);

  fs.mkdirSync(path.join(WORK, 'data', 'sessions'), { recursive: true });
  /* One seeded session so sessions_list and session_read answer with a real fact
     instead of an empty list - the same contract the UI plates read. */
  const at = new Date(1764000000000).toISOString();
  fs.writeFileSync(path.join(WORK, 'data', 'sessions', 'mcp_probe.jsonl'), [
    JSON.stringify({ createdAt: at, id: 'mcp_probe', title: 'MCP probe', type: 'session', updatedAt: at }),
    JSON.stringify({ content: 'ping from the disk', role: 'user', type: 'message', at }),
    JSON.stringify({ content: 'pong from the file', role: 'assistant', type: 'message', at }),
  ].join('\n') + '\n');
  fs.writeFileSync(path.join(WORK, 'data', 'app_settings.json'), JSON.stringify({ autoStart: false, autoLoad: false }));

  const uiSrc = path.join(REPO, 'Release', 'ui');
  const uiDest = path.join(WORK, 'ui');
  fs.cpSync(uiSrc, uiDest, { recursive: true });

  /* The exe travels to WORK: ui_root and data_dir resolve beside the binary, so
     a copy in WORK reads the sessions seeded above - exactly what a shipped
     release does. */
  const exe = path.join(WORK, 'unstrata.exe');
  fs.copyFileSync(exeSrc, exe);

  const apiPort = await freePort();
  console.log(`isolated instance: api ${apiPort}, work ${WORK}`);
  const child = spawn(exe, [], {
    cwd: WORK,
    stdio: 'ignore',
    env: {
      ...process.env,
      UNSTRATA_V2_UI_PORT: String(apiPort),
      UNSTRATA_V2_INSTANCE_TAG: TAG,
      UNSTRATA_V2_DATA_DIR: path.join(WORK, 'data'),
      UNSTRATA_V2_UI: uiDest,
      UNSTRATA_V2_BOOT_TOKEN: TOKEN,
    },
  });

  /* The MCP server: stdio child, pointed at the instance, the same token in its
     environment. A frame written to its stdin, a frame read from its stdout. */
  const mcp = spawn(process.execPath, [path.join(HERE, 'mcp_server.mjs')], {
    stdio: ['pipe', 'pipe', 'pipe'],
    env: {
      ...process.env,
      UNSTRATA_V2_API: `http://127.0.0.1:${apiPort}`,
      UNSTRATA_V2_BOOT_TOKEN: TOKEN,
    },
  });
  let buf = '';
  const pending = new Map();
  mcp.stdout.on('data', (d) => {
    buf += d.toString();
    let nl;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line) continue;
      let frame = null;
      try { frame = JSON.parse(line); } catch { continue; }
      const resolve = pending.get(frame.id);
      if (resolve) { pending.delete(frame.id); resolve(frame); }
    }
  });
  let rpcId = 0;
  function rpc(method, params, timeoutMs = 20000) {
    const id = ++rpcId;
    const frame = { jsonrpc: '2.0', id, method, params };
    const p = new Promise((resolve, reject) => {
      pending.set(id, resolve);
      setTimeout(() => { if (pending.delete(id)) reject(new Error(`timeout waiting for ${method}`)); }, timeoutMs);
    });
    mcp.stdin.write(JSON.stringify(frame) + '\n');
    return p;
  }

  try {
    /* Boot wait: the API answers /api/health before the server is asked anything. */
    let health = null;
    for (let i = 0; i < 240 && !health; i += 1) {
      await sleep(500);
      try {
        const r = await fetch(`http://127.0.0.1:${apiPort}/api/health`);
        if (r.ok) health = await r.json();
      } catch { /* still booting */ }
    }
    check('isolated instance answers /api/health', !!health, health ? `engine=${health.engine ?? '?'}` : 'never came up');
    if (!health) throw new Error('the instance never booted');

    const init = await rpc('initialize', { protocolVersion: '2024-11-05', capabilities: {} });
    check('MCP handshake over the wire', init.result && init.result.serverInfo && init.result.serverInfo.name === 'unstrata',
      JSON.stringify(init.result && init.result.serverInfo));

    const list = await rpc('tools/list', {});
    const names = (list.result && list.result.tools || []).map((t) => t.name);
    check('every tool is listed', names.length >= 9, names.join(','));

    const status = await rpc('tools/call', { name: 'engine_status', arguments: {} });
    check('engine_status answers with host text', status.result && !status.result.isError && typeof status.result.content[0].text === 'string',
      status.result ? status.result.content[0].text.slice(0, 80) : JSON.stringify(status.error));

    const models = await rpc('tools/call', { name: 'models_list', arguments: {} });
    check('models_list answers', models.result && !models.result.isError, models.result ? '' : JSON.stringify(models.error));

    const sessions = await rpc('tools/call', { name: 'sessions_list', arguments: {} });
    const sessText = sessions.result ? sessions.result.content[0].text : '';
    check('sessions_list sees the seeded session', !sessions.result?.isError && /mcp_probe/.test(sessText), sessText.slice(0, 100));

    const read = await rpc('tools/call', { name: 'session_read', arguments: { id: 'mcp_probe' } });
    const readText = read.result ? read.result.content[0].text : '';
    check('session_read carries the seeded turn', !read.result?.isError && /ping from the disk/.test(readText), readText.slice(0, 100));

    const tools = await rpc('tools/call', { name: 'tools_list', arguments: {} });
    check('tools_list answers', tools.result && !tools.result.isError, '');

    /* The refusal path against the REAL host: engine_stop with nothing running.
       The host answers its own sentence; the server must carry it back as content
       (isError or not - either way the sentence must arrive, once). */
    const stop = await rpc('tools/call', { name: 'engine_stop', arguments: {} }, 30000);
    const stopText = stop.result ? stop.result.content[0].text : '';
    check('engine_stop rides the wire against a sleeping engine', stop.result && typeof stopText === 'string' && stopText.length > 0,
      `${stop.result && stop.result.isError ? 'isError ' : ''}${stopText.slice(0, 100)}`);

    /* An unknown tool must be refused by the server, not by the host. */
    const bad = await rpc('tools/call', { name: 'not_a_tool', arguments: {} });
    check('unknown tool refused on the wire', bad.error && bad.error.code === -32601, JSON.stringify(bad.error));

    /* The bridge itself requires the boot token. It must refuse to start rather than
       sending an unauthenticated request to the host. */
    const noToken = spawn(process.execPath, [path.join(HERE, 'mcp_server.mjs')], {
      stdio: ['pipe', 'pipe', 'pipe'],
      env: { ...process.env, UNSTRATA_V2_API: `http://127.0.0.1:${apiPort}`, UNSTRATA_V2_BOOT_TOKEN: '' },
    });
    let tokenError = '';
    noToken.stderr.on('data', (d) => { tokenError += d.toString(); });
    const noTokenExit = await new Promise((resolve) => {
      noToken.once('close', (code) => resolve(code));
      setTimeout(() => { noToken.kill(); resolve(null); }, 15000);
    });
    check('a tokenless server refuses to start', noTokenExit === 2 && /BOOT_TOKEN/.test(tokenError),
      `exit=${noTokenExit}: ${tokenError.trim().slice(0, 120)}`);
  } finally {
    mcp.kill();
    if (KEEP) {
      console.log(`kept ${WORK} (pid ${child.pid}) - kill it with taskkill /PID ${child.pid} /T /F`);
    } else if (await tasklistHas(child.pid)) {
      spawn('taskkill.exe', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' });
      await sleep(1500);
    }
  }

  const failed = results.filter((r) => !r.ok);
  console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
  process.exit(failed.length ? 1 : 0);
}

main().catch((err) => {
  console.error('fatal:', err);
  process.exit(2);
});