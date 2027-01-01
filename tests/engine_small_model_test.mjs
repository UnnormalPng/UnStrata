/* Engine small-model test - zero dependencies, Node 20+.
   Raises the release's own llama-server binary on a small GGUF and drives it the way the host does:
   health, props, a non-streaming turn, a streaming turn with timings, an API-key refusal, a tools
   round and a reasoning_effort ask. Every assertion reads the engine's own answer - nothing here
   mocks a byte. The model is the tester's: pass --model=<path to a small .gguf> (or set
   UNSTRATA_SMALL_MODEL). Without a model the script skips unless --allow-skip is supplied;
   skipped prerequisites are failures by default.

   Usage:  node tests/engine_small_model_test.mjs [--model=PATH] [--port=NNNN] [--keep] [--allow-skip]
     --keep    leave the server running for manual inspection (printed on exit)
     --allow-skip  permit prerequisite skips; otherwise they are failures
   Exit 0 = every check passed; skipped prerequisites require --allow-skip. */

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = process.env.UNSTRATA_QA_REPO ? path.resolve(process.env.UNSTRATA_QA_REPO) : path.resolve(HERE, '..');
const ARG_MODEL = process.argv.find((a) => a.startsWith('--model='));
const ARG_PORT = process.argv.find((a) => a.startsWith('--port='));
const KEEP = process.argv.includes('--keep');
const ALLOW_SKIP = process.argv.includes('--allow-skip');
const MODEL = ARG_MODEL ? ARG_MODEL.slice('--model='.length) : (process.env.UNSTRATA_SMALL_MODEL || '');
const PORT = ARG_PORT ? Number(ARG_PORT.slice('--port='.length)) : 8090;
const API_KEY = `qa-key-${process.pid}`;
const SERVER = path.join(REPO, 'Release', 'engine', 'upstream-cuda', 'llama-server.exe');

const results = [];
function check(name, ok, detail) {
  results.push({ name, ok: !!ok, detail: String(detail ?? '') });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail !== undefined ? `  [${detail}]` : ''}`);
}

function portFree(port) {
  return new Promise((resolve) => {
    const srv = net.createServer();
    srv.once('error', () => resolve(false));
    srv.once('listening', () => srv.close(() => resolve(true)));
    srv.listen(port, '127.0.0.1');
  });
}

async function waitForHealth(port, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  let last = '';
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(3000) });
      const body = await res.json().catch(() => ({}));
      last = `${res.status} ${JSON.stringify(body).slice(0, 120)}`;
      if (res.status === 200 && body.status === 'ok') return true;
    } catch (err) {
      last = String(err && err.message || err);
    }
    await new Promise((r) => setTimeout(r, 1000));
  }
  console.log(`health never answered ok: ${last}`);
  return false;
}

async function main() {
  if (!fs.existsSync(SERVER)) {
    console.log(`SKIP  the engine binary is not on disk: ${SERVER}`);
    return ALLOW_SKIP ? 0 : 1;
  }
  if (!MODEL || !fs.existsSync(MODEL)) {
    console.log(`SKIP  no small model given. Pass --model=<path to a small .gguf> or set UNSTRATA_SMALL_MODEL.`);
    return ALLOW_SKIP ? 0 : 1;
  }
  if (!(await portFree(PORT))) {
    console.log(`SKIP  port ${PORT} is taken; pass --port=NNNN to pick another.`);
    return ALLOW_SKIP ? 0 : 1;
  }

  const keyFile = path.join(os.tmpdir(), `unstrata-qa-engine-${process.pid}.key`);
  fs.writeFileSync(keyFile, API_KEY, 'utf8');
  const args = [
    '-m', MODEL,
    '--host', '127.0.0.1',
    '--port', String(PORT),
    '-c', '4096',
    '-b', '512',
    '-ub', '512',
    '-t', String(Math.max(2, Math.min(6, os.cpus().length))),
    '--no-ui',
    '--jinja',
    '--api-key-file', keyFile,
  ];
  console.log(`raising ${SERVER} on port ${PORT} with ${path.basename(MODEL)}`);
  const log = [];
  const server = spawn(SERVER, args, { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  server.stdout.on('data', (d) => log.push(String(d)));
  server.stderr.on('data', (d) => log.push(String(d)));
  let exited = null;
  server.on('exit', (code) => { exited = code; });

  const stop = () => {
    try { server.kill(); } catch { /* already gone */ }
    try { fs.unlinkSync(keyFile); } catch { /* already gone */ }
  };

  try {
    const up = await waitForHealth(PORT, 180_000);
    check('the engine raises and answers /health', up, up ? '' : `exit=${exited} log tail: ${log.slice(-6).join(' ').slice(0, 300)}`);
    if (!up) return 1;

    const auth = { 'content-type': 'application/json', authorization: `Bearer ${API_KEY}` };

    // 1. props: the server names the model it loaded.
    const props = await (await fetch(`http://127.0.0.1:${PORT}/props`, { headers: auth })).json().catch(() => ({}));
    check('/props answers with the loaded model', Boolean(props.model_path || props.model || props.chat_template), `model=${props.model_path || props.model || '?'}`);

    // 2. A keyless request is refused - the host's api-key contract holds.
    const anon = await fetch(`http://127.0.0.1:${PORT}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ messages: [{ role: 'user', content: 'hi' }], max_tokens: 4 }),
    });
    check('a keyless request is refused (401)', anon.status === 401, `status=${anon.status}`);

    // 3. Non-streaming turn: a real answer, real token counts, real timings.
    const t0 = Date.now();
    const one = await (await fetch(`http://127.0.0.1:${PORT}/v1/chat/completions`, {
      method: 'POST',
      headers: auth,
      body: JSON.stringify({
        messages: [{ role: 'user', content: 'Reply with exactly one word: ready.' }],
        max_tokens: 16,
        stream: false,
      }),
    })).json();
    const oneText = String(one?.choices?.[0]?.message?.content || '');
    const oneTokens = Number(one?.usage?.completion_tokens || 0);
    const oneRate = Number(one?.timings?.predicted_per_second || 0);
    check('a non-streaming turn answers with content', oneText.trim().length > 0, `"${oneText.slice(0, 60)}"`);
    check('the usage block counts real tokens', oneTokens > 0, `completion_tokens=${oneTokens}`);
    check('the engine reports its own decode rate', oneRate > 0, `${oneRate.toFixed(1)} tok/s (wall ${Date.now() - t0} ms)`);
    check('the decode rate is sane on this machine', oneRate > 3, `${oneRate.toFixed(1)} tok/s`);

    // 4. Streaming turn: SSE chunks, a finish reason, [DONE] and the timings block.
    const res = await fetch(`http://127.0.0.1:${PORT}/v1/chat/completions`, {
      method: 'POST',
      headers: auth,
      body: JSON.stringify({
        messages: [{ role: 'user', content: 'Count from one to three, one word per line.' }],
        max_tokens: 48,
        stream: true,
      }),
    });
    check('the stream opens with 200', res.status === 200, `status=${res.status}`);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    let chunks = 0;
    let finish = '';
    let sawDone = false;
    let lastUsage = null;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop() || '';
      for (const line of lines) {
        const payload = line.startsWith('data:') ? line.slice(5).trim() : line.trim();
        if (!payload) continue;
        if (payload === '[DONE]') { sawDone = true; continue; }
        let frame = null;
        try { frame = JSON.parse(payload); } catch { continue; }
        chunks += 1;
        const choice = frame?.choices?.[0];
        if (choice?.finish_reason) finish = String(choice.finish_reason);
        if (frame?.usage) lastUsage = frame.usage;
      }
    }
    check('the stream delivers content chunks', chunks > 1, `${chunks} chunks`);
    check('the stream closes with a finish reason', finish === 'stop' || finish === 'length', `finish_reason=${finish || 'none'}`);
    check('the stream ends with [DONE]', sawDone);
    check('the closing chunk can carry usage', lastUsage === null || Number(lastUsage.completion_tokens || 0) >= 0, lastUsage ? `completion_tokens=${lastUsage.completion_tokens}` : 'no usage chunk (optional)');

    // 5. A tools round: the server accepts a tool schema and answers in the OpenAI shape.
    const toolsRes = await fetch(`http://127.0.0.1:${PORT}/v1/chat/completions`, {
      method: 'POST',
      headers: auth,
      body: JSON.stringify({
        messages: [{ role: 'user', content: 'What is the weather in Paris? Use the tool.' }],
        tools: [{
          type: 'function',
          function: {
            name: 'get_weather',
            description: 'Get the weather for a city',
            parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
          },
        }],
        max_tokens: 64,
        stream: false,
      }),
    });
    const toolsBody = await toolsRes.json().catch(() => ({}));
    const choice0 = toolsBody?.choices?.[0];
    const shaped = choice0 && (choice0.message || choice0.delta) && typeof choice0 === 'object';
    check('a tools round answers in the OpenAI shape', toolsRes.status === 200 && shaped, `status=${toolsRes.status}`);
    const called = Array.isArray(choice0?.message?.tool_calls) ? choice0.message.tool_calls : [];
    check('a tool call, when made, carries name and arguments', called.every((c) => c?.function?.name && typeof c.function.arguments === 'string'), called.length ? `${called.length} call(s): ${called.map((c) => c.function.name).join(', ')}` : 'the model answered in prose (valid for a 0.5B)');

    // 6. reasoning_effort rides the wire without breaking a plain chat template.
    const effort = await fetch(`http://127.0.0.1:${PORT}/v1/chat/completions`, {
      method: 'POST',
      headers: auth,
      body: JSON.stringify({
        messages: [{ role: 'user', content: 'Say ok.' }],
        max_tokens: 16,
        stream: false,
        reasoning_effort: 'low',
      }),
    });
    check('reasoning_effort rides the wire without a refusal', effort.status === 200, `status=${effort.status}`);
  } finally {
    if (KEEP) {
      console.log(`KEEP  the server is still running on port ${PORT} (pid ${server.pid}). Stop it when done.`);
    } else {
      stop();
    }
  }

  const failed = results.filter((r) => !r.ok);
  console.log(`\n${results.length - failed.length}/${results.length} checks passed.`);
  return failed.length ? 1 : 0;
}

main().then((code) => process.exit(code)).catch((err) => {
  console.error('the test itself failed:', err);
  process.exit(2);
});