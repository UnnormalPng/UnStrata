import assert from 'node:assert/strict';

/* The dispatcher is browser-module code, but these focused checks only need its transport seam.
   No host, engine, model, or network request is started. */
globalThis.window = { fetch: async () => { throw new Error('unexpected native fetch'); } };
globalThis.document = { dispatchEvent() {} };
globalThis.CustomEvent = class CustomEvent {};

const { api, setToolPermissions, toolGateFor } = await import('../Release/ui/src/api-client.js');
const { runToolCall, isKnownToolName } = await import('../Release/ui/src/tool-exec.js');

const calls = [];
api.post = async (path, body) => {
  calls.push({ path, body });
  return { ok: true };
};

setToolPermissions(['shell', 'web', 'docs']);
for (const name of ['execute_command', 'run_shell', 'shell']) {
  const result = await runToolCall(name, { command: 'echo ok' });
  assert.equal(result.ok, true, `${name} reaches the canonical shell endpoint`);
}
for (const name of ['web_search', 'exa_search']) {
  const result = await runToolCall(name, { query: 'rust' });
  assert.equal(result.ok, true, `${name} reaches the canonical web-search endpoint`);
}
assert.deepEqual(calls.map((call) => call.path), [
  '/api/tools/execute', '/api/tools/execute', '/api/tools/execute',
  '/api/web/search', '/api/web/search',
]);
assert.equal(await isKnownToolName('run_shell'), true);
assert.equal(await isKnownToolName('shell'), true);
assert.equal(await isKnownToolName('exa_search'), true);

calls.length = 0;
setToolPermissions(['shell', 'docs']);
const webDenied = await runToolCall('web_read_page', { url: 'https://example.com' });
assert.match(webDenied.error, /disabled in Settings/, 'web_read_page is refused before its request');
assert.equal(calls.length, 0, 'a disabled web read sends no request');
assert.equal(toolGateFor('/api/search', { method: 'POST', body: JSON.stringify({ query: 'rust' }) }), 'exa_search');

setToolPermissions(['shell', 'web']);
const fileDenied = await runToolCall('file_search', { pattern: 'needle' });
assert.match(fileDenied.error, /disabled in Settings/, 'file_search is refused before its request');
assert.equal(calls.length, 0, 'a disabled file search sends no request');
assert.equal(toolGateFor('/api/search', { method: 'POST', body: JSON.stringify({ q: 'needle' }) }), 'file_search');

setToolPermissions(['shell', 'web', 'docs']);
const fileAllowed = await runToolCall('file_search', { pattern: 'needle' });
assert.equal(fileAllowed.ok, true);
assert.equal(calls.length, 1);
assert.equal(calls[0].path, '/api/search');

console.log('PASS Pass A tool aliases and permission gates');
