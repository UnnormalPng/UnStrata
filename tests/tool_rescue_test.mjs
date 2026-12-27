/* Tool rescue unit test - the self-healing parser's shape rules, on their own.
   Zero dependencies, Node 20+. The parser (Release/ui/src/tool-rescue.js) decides
   from the answer text alone whether a prose JSON object is a tool call written as
   text. These checks pin both halves of the contract:

   - a valid rescue: the exact shapes the 0.5B tester produces (plain JSON, the
     template's doubled-brace escape, arguments as a JSON string) parse to the call;
   - a non-tool passthrough: prose that merely mentions JSON, arrays, missing members,
     a non-plain arguments value, and junk never parse - the caller leaves the prose
     as the answer.

   The catalog half (is the name a tool the host offers) lives in tool-exec.js and is
   exercised live by the E2E; this file pins the shape half.

   Usage:  node tests/tool_rescue_test.mjs
   Exit 0 = every check passed. */

import { parseRescuedToolCall } from '../Release/ui/src/tool-rescue.js';

const results = [];
function check(name, ok, detail) {
  results.push({ name, ok: !!ok });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail !== undefined ? `  [${detail}]` : ''}`);
}
const isCall = (r) => r && typeof r === 'object' && typeof r.name === 'string' && r.name.length > 0
  && r.args && typeof r.args === 'object' && !Array.isArray(r.args);

/* ---- valid rescues ---- */
{
  const r = parseRescuedToolCall('{"name": "seed_tool", "arguments": {"text": "e2e"}}');
  check('a plain JSON call parses', isCall(r) && r.name === 'seed_tool' && r.args.text === 'e2e', JSON.stringify(r));
}
{
  /* The exact shape the 0.5B tester produced on the wire in the E2E: the template's
     doubled brace at the head, one extra brace at the tail. */
  const r = parseRescuedToolCall('{{"name": "seed_tool", "arguments": {"text": "e2e"}}}');
  check('the doubled-brace escape parses', isCall(r) && r.name === 'seed_tool' && r.args.text === 'e2e', JSON.stringify(r));
}
{
  const r = parseRescuedToolCall('  {"name":"read_slice","arguments":{"path":"a.txt","from":1}}  ');
  check('surrounding whitespace and compact JSON parse', isCall(r) && r.name === 'read_slice' && r.args.path === 'a.txt', JSON.stringify(r));
}
{
  /* Templates sometimes stringify the arguments member; the parser accepts the string
     and hands back the object inside. */
  const r = parseRescuedToolCall('{"name": "execute_command", "arguments": "{\\"cmd\\": \\"dir\\"}"}');
  check('a stringified arguments member parses to an object', isCall(r) && r.name === 'execute_command' && r.args.cmd === 'dir', JSON.stringify(r));
}
{
  const r = parseRescuedToolCall('{"name": "tool.v2-x", "arguments": {}}');
  check('dotted and dashed names parse, empty arguments are allowed', isCall(r) && r.name === 'tool.v2-x', JSON.stringify(r));
}

/* ---- non-tool passthrough ---- */
{
  const r = parseRescuedToolCall('Sure - here is an example: {"name": "seed_tool"} - let me know if you want it run.');
  check('prose around JSON is not a call', r === null, String(r));
}
{
  const r = parseRescuedToolCall('{"name": "seed_tool", "text": "e2e"}');
  check('an object without an arguments member is not a call', r === null, String(r));
}
{
  const r = parseRescuedToolCall('{"name": "seed_tool", "arguments": [1, 2]}');
  check('an array arguments member is not a call', r === null, String(r));
}
{
  const r = parseRescuedToolCall('{"name": "seed_tool", "arguments": "not json at all"}');
  check('an unparseable string arguments member is not a call', r === null, String(r));
}
{
  const r = parseRescuedToolCall('{"name": "", "arguments": {}}');
  check('an empty name is not a call', r === null, String(r));
}
{
  const r = parseRescuedToolCall('{"name": "bad name with spaces", "arguments": {}}');
  check('a name outside the tool-name charset is not a call', r === null, String(r));
}
{
  const r = parseRescuedToolCall('[{"name": "seed_tool", "arguments": {}}]');
  check('an array answer is not a call', r === null, String(r));
}
{
  const r = parseRescuedToolCall('');
  check('an empty answer is not a call', r === null, String(r));
}
{
  const r = parseRescuedToolCall(null);
  check('a null answer is not a call', r === null, String(r));
}
{
  const r = parseRescuedToolCall('{"name": "seed_tool", "arguments": {"a": 1}} trailing words');
  check('a trailing sentence after the object is not a call', r === null, String(r));
}

const failed = results.filter((x) => !x.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
process.exit(failed.length ? 1 : 0);