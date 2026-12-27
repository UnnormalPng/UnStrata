# UnStrata minimal frontend

Dependency-free HTML, CSS and vanilla ES modules for the loopback UnStrata daemon. The entrypoint is `index.html`; all asset URLs are relative. Open it through the daemon HTTP server, not `file://`.

- Live: `/` or `/ui/`
- Offline preview: `/index.html?mock=1` or `/ui/index.html?mock=1`
- No build step, CDN, external font, runtime package, or daemon connection is used by mock mode.

## 0. Spec Audit and Risks

The implementation was checked against the current repository rather than against assumed Rust field names.

1. **Authentication is host-injected.** `src-tauri/src/main.rs` installs `window.__UNSTRATA_BOOT_TOKEN__` with WebView2's `initialization_script` before page scripts. `api.js` also accepts `__UNSTRATA_TOKEN__`, a meta tag, and session/local storage fallbacks. Every request carries `X-UnStrata-Token` when available. The backend requires it for mutations and for guarded `/api/*` and `/v1/*` reads; a same-origin GET can omit `Origin`, so a missing token must still prompt. The exact storage key is **`unstrata.token`** in `sessionStorage` (the same key is also read from `localStorage`). A 401/403 pauses polling, opens the token dialog from both the auth event and the normal error path, and retries the initial load after saving. Raw responses stay behind a collapsed Details toggle; there is no automatic retry loop and no hardcoded token.
2. **Launch config has an envelope.** `POST /api/engine/config` reads `incoming["set"]` and calls `launch_apply`; the UI sends `{ "set": { ... } }`. `GET /api/engine/config` returns the camelCase launch view (`ctxSize`, `cacheTypeK`, `loadMode`, `customArgs`, `kvFormats`, and others). The UI does not confuse that view with the write keys.
3. **Profile writes are separate.** `POST /api/engine/packs/profile` accepts `{ "model": ..., "set": ... }`. Its allowed keys include `vision_mode`, `readPictures`, `no_mmproj_offload`, `computerUseMode`, `mtp_draft`, `engine_id`, `pinned_version`, `customArgs`, and `kv_resident`. `POST /api/engine/model-profile` is a read-like POST returning a profile view; it is not used as a write.
4. **Naming differences are intentional.** The launch writer accepts `kvResident`, while a model profile accepts `kv_resident`. `computerUseMode` is a UI preference; profile application turns it into launch config `computer_use`. `cache_type_k`/`cache_type_v` are launch keys, while the Essentials KV preset uses the verified legacy `kv` key so the host can fold aliases such as `q8_0` → `int8` and `f16` → `fp16` according to the active binary.
5. **RAM Auto has one real limitation.** The planner reads `cacheRamMiB`, but `launch_apply` has no direct `cacheRamMiB` write key. Eco/manual use the verified `extra_args: ["--cache-ram", "N"]`; Auto uses `dropArgs: ["--cache-ram"]` to remove an argv override. A hand-edited top-level `cacheRamMiB` cannot be cleared through this route and is called out here rather than silently guessed.
6. **Chat has two surfaces.** `/v1/chat/completions` is the raw OpenAI-compatible passthrough. The UI uses the verified host route `/api/chat/stream`, which accepts `sessionId`, normalizes reasoning/tool frames, and emits both bundle NDJSON and OpenAI SSE. The parser consumes SSE deltas once and bundle terminal/error metadata, avoiding duplicate text. Stop aborts the fetch and posts `{ "sessionId": ... }` to `/api/chat/stop`.
7. **Sessions are explicit writes.** The chat route does not replace the UI's transcript save. After a turn, the UI posts the complete transcript to `POST /api/sessions/save`; lists come from `GET /api/sessions`, and bodies from `GET /api/sessions/{id}`. Empty new chats are not saved because the backend refuses them.
8. **Telemetry is available as SSE but polling is the primary UI source.** `GET /api/telemetry/stream` sends `event: telemetry` with `data: {ts,vramBudgetMb,vramUsedMb,pcieGen,pcieWidth,ram:{totalMb,freeMb},engine}` every 750 ms. The UI uses verified `/api/monitor`, `/api/engine`, and `/v1/models` polling to keep loading and connection state in one place. Missing measurements render as `—`, never zero.
9. **Stopped expert rows are not editable hardware facts.** They remain read-only diagnostics. Launch controls use the verified config writer; static `mem.expertCache` and `mem.lock` rows are never presented as sliders.
10. **Context changes can restart the engine.** Expand and manual context changes confirm the approximately 25-second reload. New Chat offers to keep the current rung or reset to 32k. The next-rung calculation uses the documented ladder capped by `trainedContextTokens`, not the filtered `context.ladder` alone.
11. **Static serving is live from disk.** `api/mod.rs` routes `/ui` and the root to `Release/ui`; `serve_static` fingerprints and reads files with `std::fs::read`, so changes are visible without a Rust rebuild. `tauri.conf.json` also names `../Release/ui` as `frontendDist` for embedded packaging. The current WebView host uses loopback HTTP rather than the Tauri asset protocol; rebuild only if changing the embedded/package path or Rust host itself.

## 1. UX architecture and screen map

```text
Main workspace
┌──────────────────────────────────────────────────────────────┐
│ [sidebar]  Model select   [phase] [Start/Stop] [Light] [Settings]│
│            tok/s | Context used/max · mode | VRAM | RAM        │
│  New chat  ┌──────────────────────────────────────────────┐   │
│  Search    │ Thinking (collapsible)                       │   │
│  Sessions  │ Answer text + structured tool-call cards     │   │
│            │ [Attach] [Enter to send] [Send/Stop]          │   │
│            └──────────────────────────────────────────────┘   │
│            Context warning + Expand (when >85% and not resident)│
└──────────────────────────────────────────────────────────────┘

Essentials settings                 Advanced settings (collapsed groups)
┌ Context: Auto / 32k…1M ┐          ┌ Memory and GPU ────────┐
├ KV: q4_0 / q8_0 / f16 ┤          ├ Performance ───────────┤
├ RAM: Auto / Eco / manual┤         ├ Speculative Decoding ──┤
├ Reasoning + Vision      ┤         ├ Penalties + customArgs ┤
└ Response Style presets  ┘         └ Diagnostics / packs /  ┘
                                     tools / MCP / skills / logs

Auto-Ladder / Resident KV flow
used/max > 85% and standard mode
  → warn with actual used/max and next rung
  → confirm “about 25 seconds”
  → POST config {set:{ctx_size:next}}
  → POST engine/reset when running
  → Loading elapsed timer + engine/models polling
  → Ready only when engine is Ready and /v1/models has data[0].id
Resident KV (residentTokens > 0 and < maxTokens)
  → badge Resident KV; no ladder expansion prompt
```

## 2. Design system

- Neutral dark and light surfaces; no neon, gradients-as-decoration, or cyberpunk effects.
- System font stack: `-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif`; monospace only for logs and structured arguments.
- Spacing tokens: 4, 8, 12, 16, 24, 32 px; radii 8/12/16 px; 1 px structural borders.
- Readable 780 px conversation measure, compact 12–15 px UI type, tabular numeric telemetry.
- Explicit Stopped, Loading with elapsed time, Ready, Generating, Error, empty, disabled, and raw-error states. Reduced-motion preference is respected.

## 3. Control-to-API mapping

“Verified” below means the current backend source was inspected. No visible control is left behind a disabled fake toggle.

| Visible control | Endpoint and payload | Status / notes |
|---|---|---|
| Model selector | `GET /api/models` → `variants[].absPath`, `family`, `diskGb` | Verified |
| Start | `POST /api/engine/start` `{model: selectedAbsPath}` | Verified; polls engine and `/v1/models` |
| Stop / Cancel | `POST /api/engine/stop` `{}` | Verified |
| Phase badge | `GET /api/engine`, `GET /v1/models` | Verified; Ready requires loaded `data[0].id` |
| tok/s, context, VRAM, RAM | `GET /api/monitor`, `GET /api/engine` | Verified; missing values are `—` |
| Session list / search / open | `GET /api/sessions`, `GET /api/sessions/{id}` | Verified |
| New chat | Local empty session; save after first turn | Verified backend refuses empty saves |
| Save transcript | `POST /api/sessions/save` `{id,title,messages,model}` | Verified |
| Send message | `POST /api/chat/stream` `{model: loaded data[0].id,messages,stream:true,sessionId,...settings}` | Verified host route |
| Thinking / answer / tool calls | SSE `choices[0].delta.reasoning_content`, `.content`, `.tool_calls`; finish reasons | Verified parser |
| Stop generation | `AbortController` + `POST /api/chat/stop` `{sessionId}` | Verified |
| Attach | `POST /api/attachments/stage`, raw bytes + `X-File-Name` | Verified; response `{ok,path,name,size,kind}` |
| Context Auto / presets | `POST /api/engine/config` `{set:{ctx_size:N}}`; reset when running | Verified; Auto standard starts at 32k |
| Expand to next rung | Same config write + `POST /api/engine/reset` | Verified; confirmation required |
| KV preset | `POST /api/engine/config` `{set:{kv:"q4_0"|"q8_0"|"f16"}}` | Verified; host validates/folds aliases |
| RAM Auto | `POST /api/engine/config` `{set:{dropArgs:["--cache-ram"]}}` | Verified argv removal; top-level hand edit limitation above |
| RAM Eco / manual | `POST /api/engine/config` `{set:{extra_args:["--cache-ram","N"]}}` | Verified |
| Reasoning | `POST /api/run/settings/save` `{thinking:"off"|"auto"|"high"}` | Verified |
| Vision mode | `POST /api/engine/packs/profile` `{model,set:{vision_mode}}` | Verified per-model profile |
| Read pictures | `POST /api/ui/settings` `{readPictures:boolean}` | Verified UI preference |
| Keep projector in RAM | `POST /api/engine/packs/profile` `{model,set:{no_mmproj_offload:boolean}}` | Verified per-model profile |
| Response presets / sliders | `POST /api/run/settings/save` `{temperature,minP,topK,topP,repeatPenalty,presencePenalty,output}` | Verified run-settings bands |
| Chat sampling envelope | `thinking`, `temperature`, `min_p`, `top_k`, `top_p`, `repeat_penalty`, `presence_penalty`, `maxTokens` | Verified existing host envelope |
| Advanced launch fields | `POST /api/engine/config` `{set:{load_mode,lazy_mode,n_gpu_layers,n_cpu_moe,moe_cache_mib,moe_cache_cpu_share,fit,kvResident,batch_size,ubatch_size,threads,threads_batch,flash_attn,spec_mode,spec_draft_n_max,spec_draft_p_min}}` | Verified launch keys and bounds |
| Computer-use mode | `POST /api/ui/settings` `{computerUseMode}` | Verified UI preference |
| MTP draft / engine ID / pinned version | `POST /api/engine/packs/profile` `{model,set:{mtp_draft,engine_id,pinned_version}}` | Verified profile keys |
| Repeat / presence penalty | `POST /api/run/settings/save` `{repeatPenalty,presencePenalty}` | Verified run-settings keys |
| Custom flags | `POST /api/engine/config` `{set:{customArgs:[{flag,value}],dropArgs:[...]}}` | Verified; host validates flags |
| Logs | `GET /api/engine/logs?lines=80`, fallback `engine.log` | Verified; response includes `text`, `lines`, phase and plan facts |
| Engine packs | `GET /api/engine/packs` | Verified; response `{ok,packs,storage}` |
| Probe pack | `POST /api/engine/packs/probe` `{engineId,version?}` | Verified |
| Bench read / run | `GET /api/packs/bench`; `POST /api/packs/bench` `{binary,model,model_arch?,series_turns,prompt_tokens}` | Verified `BenchRunRequest` |
| Modular tools | `GET /api/tools/modular`; toggle adapter uses `{id,enabled}` | Verified routes |
| MCP servers | `GET /api/mcp/servers`; toggle adapter uses `{id,enabled}` | Verified routes |
| Skills | `GET /api/skills` | Verified |
| Vision proxy config | `GET /api/vision/config` | Verified; read-only in this minimal panel |
| Theme / sidebar / search | Local browser state only | No daemon contract |

## 4. Validation performed

- `node --check` passes for `api.js`, `mock.js`, and `app.js`.
- New HTML/CSS/JS references are relative; no CDN or external asset was added.
- Existing favicons, icons, fonts, and other static files in `Release/ui` were preserved. The old entrypoint was replaced; no backup folder was placed inside the served tree.
- No live daemon or browser runtime test was performed, as requested.
