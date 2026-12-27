/* tool-rescue.js - the self-healing tool-call parser, pure and testable.
   A small tester that never met the native tool grammar sometimes answers a tool ask
   with the call written as plain text - one JSON object, a name and its arguments -
   instead of the structured entry. This module decides, from the answer text alone,
   whether that is what happened: the ENTIRE trimmed answer must parse as exactly one
   object carrying a string name and an arguments member that is a plain object.
   Nothing here touches the DOM, the host or the loop, so the shape rules are unit
   testable on their own (tests/tool_rescue_test.mjs). Whether the name is a tool the
   host actually offers is a separate question the caller answers with its own catalog
   - this module never guesses a name into existence. */

/* The strict shape every rescued call must have once parsed:
   - one object, never an array;
   - `name`: a non-empty string of tool-name characters;
   - `arguments`: a plain object (a JSON string holding one is accepted and parsed,
     because templates sometimes stringify the member).
   Returns null for anything else, so prose that merely mentions JSON is never
   swallowed by the caller. */
export function parseRescuedToolCall(text) {
  const cut = String(text ?? '').trim();
  if (!cut.startsWith('{') || !cut.endsWith('}')) return null;
  /* Some chat templates escape the brace layer of a call written as text: a doubled
     `{{` rides in at the head and the tail gains one brace too. The repair tries the
     honest shapes in order - the cut as written, then one character peeled from either
     end - and the FIRST parse that wins must still be the strict shape below. */
  const candidates = cut === cut.slice(1) ? [cut] : [cut, cut.slice(1), cut.slice(0, -1), cut.slice(1, -1)];
  let parsed = null;
  for (const candidate of candidates) {
    if (!candidate || candidate.charAt(0) !== '{') continue;
    try { parsed = JSON.parse(candidate); break; } catch { /* next shape */ }
  }
  if (parsed === null) return null;
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;
  const name = typeof parsed.name === 'string' ? parsed.name : '';
  if (!name || !/^[A-Za-z0-9_.-]+$/.test(name)) return null;
  let args = parsed.arguments;
  if (typeof args === 'string') { try { args = JSON.parse(args); } catch { args = null; } }
  if (!args || typeof args !== 'object' || Array.isArray(args)) return null;
  return { name, args };
}

/* The stuck-loop circuit breaker, pure and hash-based: the caller feeds it one signature per
   tool round (the round's calls hashed by name and arguments) and asks whether the loop has
   started walking in circles. Two shapes trip it: the SAME call three rounds running - a model
   that re-runs one failing command - and the A->B->A->B alternation - two calls trading places
   while neither ever finishes. Both are loops, not progress, and both end here with the loop
   note instead of burning the round ceiling. */
export function stuckLoop(sigs) {
  const list = Array.isArray(sigs) ? sigs : [];
  const n = list.length;
  if (n >= 3 && list[n - 1] === list[n - 2] && list[n - 2] === list[n - 3]) return 'identical';
  if (n >= 4 && list[n - 1] === list[n - 3] && list[n - 2] === list[n - 4] && list[n - 1] !== list[n - 2]) return 'alternating';
  return null;
}