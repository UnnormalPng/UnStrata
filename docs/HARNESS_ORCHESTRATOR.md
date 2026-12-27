# Harness orchestrator: MCP service + cloud plan voice

Status: DESIGN (night of 2026-12-13). Nothing here is implemented yet; this is the
blueprint the user asked for: an MCP service around UnStrata so the harness (or any
MCP client) can drive the app, plus a pattern where a cloud model acts as the
orchestrator/planner while the local small model stays the actor.

Constraints honored by this design:
- Zero new Rust crates. The MCP server is Node (tests/ already run on Node 20+,
  zero-dependency style).
- Light DOM, textContent only, ASCII English. The UI side of this design obeys the
  same laws as the release.
- The cloud key lives in the vault (Release\data\vault or the host's keyring),
  never in a transcript, never in a session file.
- No second heavyweight model. The local actor remains the ~0.5B tester or whatever
  model the person loaded; the cloud voice is an API call, not VRAM.

## 1. Why MCP

An MCP server turns the app into a tool surface for ANY client: this harness,
Claude Desktop, Codex, a phone. The UI keeps working untouched; the server is a
second door into the same host API (127.0.0.1, boot token). The release already has
every fact the server needs - /api/engine/status, /api/models, /api/sessions,
/api/agent/tools, /api/chat/send - so the server is a thin, honest bridge, not a
new engine.

## 2. Server shape (tests/mcp_server.mjs, later src-tauri sidecar optional)

Transport: stdio (the universal MCP transport; no port to fight over).
Auth: the same UNSTRATA_V2_BOOT_TOKEN the WebView uses; the server refuses to start
without it, same as every other host door.

Tools exposed (first cut, each maps 1:1 to an existing host route):
- engine.status        -> GET  /api/engine/status        (loaded?, weights, tok/s)
- engine.start         -> POST /api/engine/start         (refuses large weights: the
                         weight-aware admission guard from the RAM-gate work applies)
- engine.stop          -> POST /api/engine/stop
- models.list          -> GET  /api/models
- sessions.list        -> GET  /api/sessions
- sessions.read        -> GET  /api/sessions/:id         (messages as text)
- chat.send            -> POST /api/chat/send            (one turn, waits for close frame)
- tools.list           -> GET  /api/agent/tools
- budget.counters      -> GET  /api/monitor              (VRAM, RAM, context)

Resources exposed (read-only facts, for planning prompts):
- unstrata://status, unstrata://model, unstrata://sessions

The server never guesses: a route the host did not answer is an error string from
the host, printed as-is. Same law as the UI plates.

## 3. The orchestrator pattern (cloud plan, local hands)

Roles:
- ACTOR: the local model inside UnStrata (the loaded GGUF). Executes, answers,
  calls tools. Never replaced.
- PLANNER: a cloud model (Anthropic/OpenAI/OpenRouter - one adapter each). Sees a
  compact state digest, returns a numbered plan. Never touches the machine.

Loop:
1. Harness asks PLANNER: "goal + state digest (engine status, last answer, tool
   list, budget) -> give me at most 5 steps".
2. Harness executes steps one by one through the MCP tools above.
3. After each step the digest is updated and returned to the PLANNER. It may
   replan, mark a step done, or stop the run.
4. The local model is invoked only where the step says "ask the model" - the
   planner decides WHAT to ask, the actor decides HOW to answer.

Failure policy (the user asked for "instead of stopping"):
- Cloud key absent / API down: degrade to the local self-plan (today's behaviour),
  announce the degradation once in the activity bar, keep going.
- Planner returns garbage or an empty plan: retry once with the error quoted back,
  then degrade. Never an infinite loop - the API error sentinel rule.
- Budget guard: the planner cannot ask for a model load that exceeds the RAM
  admission decision; the server answers the refusal and the planner sees the
  refusal text as the step result.

## 4. What Unsloth Studio taught (source read 2026-12-13)

- Their Agents tab points an EXTERNAL app (Claude Desktop) at the LOCAL engine via
  one Connect button, and the backend owns the lifecycle: settings are restored on
  disconnect or crash. Lesson: lifecycle ownership must be explicit; a crashed
  orchestrator must not leave the machine in a half-state. Our server should write
  a lock file with its PID and recover it on start (same trick as engine port slots).
- ParamSlider end labels ("Max", "Off") - cheap UI win for Run settings later.
- Provider-capability flags decide which knobs render. Our analog: a cloud provider
  adapter declares what it supports (tools? JSON mode? long context?) and the
  planner prompt adapts, instead of one fixed prompt for all.
- Inline validation over modals; charts carry their own gear menus. Layered control,
  never a dumped list. This is the direction the settings screen keeps moving.

## 5. Build order when implemented

1. tests/mcp_server.mjs - stdio server, tool table above, contract tests against a
   mock host (no engine needed).
2. Orchestrator loop in the harness (this agent) using the server; digest format
   documented in the same file.
3. Cloud adapters (one per provider), vault-backed keys, degradation path.
4. UI: a small "Orchestrator" plate under Tools settings showing the active mode
   (cloud planner / local fallback) and the last plan, read-only.