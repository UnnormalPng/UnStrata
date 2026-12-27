# Feature audit 2026 - Step 1 (anti-CJK vocabulary mask) and the settings surface

Date: 2026-11-29. Scope of this file: what Step 1 actually shipped, and an honest trace of every
control exposed under `RUN SETTINGS` and `App Settings` - which ones reach a real `llama.cpp` /
runtime parameter, which ones only become prompt text, and which ones are stored and then never read.

Method, so the claims can be re-checked: the request envelope is built in
`Release/ui/src/state.js:chatSettingsEnvelope()`; the launch screen writes `data\run_settings.json`
through `POST /api/run/settings/save` (`src-tauri/src/compat/storage.rs:save_run_settings`); app
switches go to `data\app_settings.json` through `POST /api/app-settings`
(`src-tauri/src/engine/mod.rs:app_settings_save`). Each key was then searched for a READER on the
Rust side (`src-tauri/src`) and on the worker side (`Release/serve`). A key with no reader anywhere is
reported as stored-only, whatever its comment claims. Nothing here was inferred from a label.

The three verdicts used below:

- **REAL** - the value reaches a `llama.cpp` argument, or a request field the local worker
  (`Release/serve/server.py`) reads and passes to the engine.
- **PROMPT** - the value becomes text in the prompt or a prefill. It changes what the model reads; it
  is not an engine parameter and it does not bind the model.
- **STORED ONLY** - validated and written to disk (or to browser `localStorage`) and echoed back to a
  screen. No runtime path reads it.

---

## 1. What Step 1 shipped

### 1.1 The module

`src-tauri/src/engine/vocab_mask.rs` (new, registered as `engine::vocab_mask` in
`src-tauri/src/engine/mod.rs`).

It reads three keys out of a GGUF v3 header - `tokenizer.ggml.model`, `tokenizer.ggml.tokens`,
`tokenizer.ggml.token_type` - and turns them into two ascending token-id lists:

| List | Rule | Never banned |
| --- | --- | --- |
| `cjk_ids` (`block_cjk`) | decoded bytes form valid UTF-8 containing U+4E00..U+9FFF, U+3400..U+4DBF, U+F900..U+FAFF or U+20000..U+2FA1F | any `token_type != 1`; any single raw byte in `0x80..0xFF`; any incomplete UTF-8 sequence |
| `ascii_ids` (`strict_english`) | decoded bytes contain any byte >= 0x80 | any `token_type != 1` |

Decoding is dispatched on the tokenizer, because the two families spell a piece differently and a
reader that guesses bans the wrong tokens:

- `tokenizer.ggml.model == "gpt2"` (byte-level BPE: Qwen, Llama 3): each character of a piece is a
  code point from `bytes_to_unicode`, so the inverse map runs FIRST (`U+0120 -> 0x20`,
  `U+010A -> 0x0A`, the 68 shifted bytes reaching up to `U+0143`). The table is built from the
  encoder's own rule, and the test sweeps all 256 bytes round-trip against an independently written
  forward map.
- `tokenizer.ggml.model == "llama"` (SentencePiece: Gemma, Llama 1/2): `U+2581` is the word marker and
  becomes a space; every other character keeps its own UTF-8 bytes. No remapping.
- anything else, and a missing key: native bytes. Safe in the only direction that matters - the
  byte-level alphabet sits below `U+0144`, so a byte-level piece read natively cannot invent a false
  CJK hit.
- `<0xNN>` (the byte-fallback spelling) is read as the one byte it names, in both codecs.

`token_type` is the sequential enum this artifact family writes: `1 NORMAL`, 2 unknown, 3 control,
4 user-defined, 5 unused, 6 byte. Only type 1 is bannable, so `<|im_end|>`, the think-block tags and
every template marker keep their trained logits. The test stages a control token SPELLED with an
ideograph and asserts it survives.

The mask is cached per process, keyed by the path and validated against
`(mtime_nanos, file_size)`: an unchanged pack is read once, a swapped pack is re-read on its new
stamp, and the cached answer is the same allocation (`Arc`, proven by `Arc::ptr_eq` in the test).

### 1.2 Where it rides

`vocab_mask_body()` in `src-tauri/src/api/prompt.rs` is called from the three places a chat turn
leaves this process: `chat_forward()` (the forwarded half of `/api/chat`, `/api/chat/stream` and
`/v1/chat/completions` once the engine is up), `chat_raw()` (the direct forward behind
`/api/chat/raw` and `/v1/chat/completions`), and `chat_stream_auto()` (the auto-raise path, which
posts the body itself the moment the cold socket answers and never passes through `chat_forward` -
missing that one would have made the first message after a Stopped engine the single turn where a
banned character class came back). All three post to `<engine_base>/chat/completions`, the object
form.

- The wire shape follows the endpoint: an OBJECT `{"<id>": -100}` on `/v1/chat/completions`, an ARRAY
  of `[id, -100]` pairs on `/completion` and `/v1/completions`. Handing either one the other's shape
  is an HTTP 400, so `wire_for_path()` decides and refuses to guess on any other path.
- An existing `logit_bias` is UNIONED, never overwritten. The refusal clamp (`with_bias`, S-PRO) and
  the reply-language mask are two features sharing one key; the merge keeps both and is idempotent, so
  a retried request never grows a body.
- **Nothing is sent to an external backend.** `apply()` takes a `local` flag from the caller
  (`!external_mode() && engine::backend_is_local(...)`). Token ids are vocabulary-specific: this
  machine's numbers name arbitrary tokens in somebody else's model, so on an external endpoint the
  mask abstains and the outcome says that is why. This is the same rule the refusal clamp already
  followed (`refusal_bias_supported`).
- A mask that cannot be built degrades to "feature off" with a one-line reason in the runtime log:
  not a local backend, not a maskable endpoint, no weights file named, header unreadable, body not
  JSON.

### 1.3 Measurements (no weights loaded)

All numbers are from `cargo test --offline -j 2 --bin unstrata_v2 vocab_mask -- --nocapture`, against
a synthetic header staged in `%TEMP%`. No file under `Release\models\` was opened, and nothing loaded
a tensor.

| Measurement | Result |
| --- | --- |
| Read and classify a 40 000-entry vocabulary (782 211-byte header) | 37.7 ms once, then cached |
| Serialize 3 920 bans in the object form | 8.7 ms, 57 714 bytes |
| Marginal cost per banned id on the wire | about 14.7 bytes (`"12345":-100,`) |
| Whole suite after the change | 762 passed, 0 failed, no new warnings |

Extrapolating the read to the installed pack's 248 320 entries gives roughly 0.25 s ONCE per
`(path, stamp)`, on the first masked turn. Two consequences are reported rather than hidden:

- The read happens on the request path. A warm-up at Load time would move it off the first message;
  that is a Step 2 item, not a Step 1 one, because it means touching the launch sequence.
- A vocabulary whose CJK ban list exceeds `BIAS_ID_CAP` (65 536 ids, about a megabyte of JSON per
  request, every request) is **refused**: the mask sends nothing, logs why, and leaves `cache_prompt`
  alone. The real banned count of the installed pack is therefore a number Step 2 must measure on a
  machine allowed to open it; if it is over the cap, the answer is a sampler slot or a banned-token
  file, not a bigger body. This is stated as unknown because it was not measured here.

### 1.4 Honest limits of the mechanism

- `logit_bias` acts per token id. It bans every token that spells a complete CJK character. A CJK
  character assembled from three byte-fallback tokens is NOT caught by `block_cjk`, and deliberately
  so: those single bytes are the only road a Cyrillic answer has out of a byte-level model, which is
  the thing this mode promises to keep open. `strict_english` does catch them, because it bans any
  byte >= 0x80.
- Kana (U+3040..U+30FF) and Hangul (U+AC00..U+D7AF) are outside the four ranges the mode names. The
  mode is called `block_cjk` and bans CJK ideographs; a Japanese or Korean answer is a different
  complaint and is not silently swept in.
- This app never posts to `/completion`, so the array form exists for the engine port's own direct
  clients and is covered by unit tests only. It is not wired to a code path in this crate, and this
  report does not claim it is.
- The mask changes sampling, not the transcript. A reply already streamed is not rewritten, and the
  session JSONL keeps whatever the model wrote.

---

## 2. RUN SETTINGS

The drawer's state lives in browser `localStorage` (`readInspector`) and is mirrored to
`data\run_settings.json` by `POST /api/run/settings/save`. The store REFUSES any key it does not know
(`compat/storage.rs:1430`), so the accepted list is the complete list: `thinking`, `mode`, `media`,
`loadProfile`, `system`, `temperature`, `minP`, `topK`, `output`, `stop`, `safety`.

| Control (drawer) | Envelope key sent per turn | Who reads it | Verdict |
| --- | --- | --- | --- |
| Temperature slider (0-1) | `temperature` | worker `server.py` request sampling (`temperature` is in its accepted set, `server.py:8118`) | **REAL** |
| Min-p slider (0-0.2) | `minP` | nobody. The worker reads `min_p` (`server.py:8019`, `8118`); `minP` appears in no Rust reader either (only range validation in `storage.rs:1377`) | **WIRED TO NOTHING - name mismatch** |
| Top-k slider (1-100) | `topK` | nobody. The worker reads `top_k`; `topK` is only produced by `roles.rs` in answer bodies and validated in `storage.rs:1385` | **WIRED TO NOTHING - name mismatch** |
| Output (max tokens) | `maxTokens` | nobody. The worker reads `max_tokens` / `max_completion_tokens` / `max_output_tokens` (`server.py:7226`, `7425`, `7484`); `maxTokens` in Rust is only a STATUS field (`compat/mod.rs:423`) | **WIRED TO NOTHING - name mismatch** |
| Thinking level | `thinking` | `prompt.rs:934-962` maps it to `reasoning_effort`, which the worker reads (`SHARED_KEYS`, `server.py:7844`) | **REAL** |
| Stop strings | `stop` | forwarded untouched; the worker honours `stop` | **REAL** |
| System instructions | `system` (from the store) | folded into frame 0 after `--- USER DIRECTIVES ---` (`prepare_prompt`) | **PROMPT** |
| Content safety / bypass mode | `bypass_mode`, `stealth_override` | `prompt.rs:bypass_mode` -> a prefilled assistant turn (`prefill_text`) plus a 14-id `logit_bias` clamp on refusal openers, only on the embedded backend | **PROMPT + partial REAL**: the clamp is a genuine `logit_bias`, but it is a prompt-shaping trick over three decode steps, not a refusal filter |
| Media resolution | `mediaResolution` (envelope) / `media` (store) | no reader in Rust, none in the worker | **STORED ONLY** |
| Run mode (auto/manual/plan) | not sent | `storage.rs:1346` validates `mode`; no reader anywhere (`get("mode")` matches only unrelated JSON) | **STORED ONLY** |
| Safety grid (harassment / hate / explicit / dangerous) | `safety` (sent in the envelope) | `storage.rs:1417` validates and stores it; nothing reads it and nothing forwards it | **STORED ONLY** |
| Load profile (max/background) | not sent | read at launch by `compat/storage.rs:load_profile` - the only run-store key the engine itself consumes | **REAL** (process priority/affinity, not a llama.cpp parameter) |
| Reply language switch | `strict_english` | frame-0 sentence `STRICT_ENGLISH_OVERRIDE` (`prompt.rs:1037`) AND, since Step 1, the vocabulary mask | **PROMPT + REAL (new)** - see section 4 for the trap this switch carries |

Sampling that is NOT in the drawer but IS real: the launch config's `sampling` block
(`temperature`, `top_p`, `top_k`, `min_p`, `seed`, penalties) is validated with ranges in
`engine/budget.rs:103-108`, stored in the run config, reported by `launch_view`/`compat/mod.rs:873`,
and consumed by the worker as defaults for requests that send none (`server.py:4595`). So the
engine-level min-p and top-k are live; the DRAWER's min-p and top-k are not. A person moving the
slider sees the number painted back and nothing else - which is exactly the kind of gap this audit
exists to name.

---

## 3. App Settings

`app_settings_save` accepts exactly four booleans and refuses anything else - a good gate, and the
reason the list is short.

| Switch | Who reads it | Verdict |
| --- | --- | --- |
| `autoStart` | `engine::auto_start_enabled` -> the window-open hook (`prompt.rs:2426`) and `lifecycle_flags`; also printed by every status body | **REAL** |
| `autoStopOnClose` | no reader anywhere in `src-tauri/src` (only written and echoed) | **STORED ONLY** |
| `memories` | no reader. The memory index is gated by the per-request `memoriesEnabled` key (`prompt.rs:1694`), which the UI keeps separately as the `memoriesOn` UI pref | **STORED ONLY** (two spellings of one intent, neither joined) |
| `telemetry` | no reader. The telemetry bundle is built unconditionally (`compat/mod.rs:451`, `compat/telemetry.rs`); the screen's own show/hide state is the `telemetryShown` UI pref | **STORED ONLY** |

The Settings screen currently POSTS only `autoStart` (`inspector.js:176`), so the other three fields
are dead weight on disk: written by an older screen, returned by `GET /api/app-settings`, and read by
nothing.

---

## 4. The reply-language switch, and why Step 1 did not arm the ASCII ceiling with it

`Release/ui/src/state.js:149` reads `uiPref('strictEnglishOn', true)`: **the switch defaults ON.**
Until today it only drove a sentence in frame 0 (`STRICT_ENGLISH_OVERRIDE`), so the default cost one
line of prompt. Had Step 1 mapped `strict_english: true` to the ASCII-ceiling mask, every install
would have started banning every token with a byte above 0x7F - which is every Cyrillic token - on a
person who never asked for it. This product answers in Russian on request (its own shipped directive
says so, `estimate_tokens` weights Cyrillic separately, and the refusal-starter list is bilingual),
so that mapping would have been a silent censorship switch behind a caption.

The decision recorded in `vocab_mask::mode_of`:

- the explicit string `reply_language: "strict_english"` arms the ASCII ceiling;
- the explicit string `reply_language: "block_cjk"`, or the legacy boolean `strict_english: true`,
  arms `block_cjk` - CJK ideographs banned, Cyrillic and English untouched, which is today's behavior
  with the actual complaint finally enforced;
- an unrecognised word is `off`. A typo in a setting must not censor a vocabulary.

`strict_english` additionally relaxes to `block_cjk` whenever a path this session works on is not
ASCII-only: `vocab_mask_body` checks the release folder and the files this process handed the agent
(`state.watched`), and `resolve_mode` downgrades with a named note (`NOTE_RELAXED`) in the runtime
log. A Cyrillic workspace path or a Cyrillic file name IS the byte range the strict mode bans, so the
strict ceiling and a coding task on such a path cannot both be honoured; CJK stays banned and only the
ceiling lifts.

Follow-up that Step 7A owns (deliberately not done here, because it is a UI change): the one switch
has to become a three-state control (`off` / `block_cjk` / `strict_english`) writing
`reply_language`, and the strict state should be joined to the language of the conversation, not to
the file system alone. Until then the strict ceiling is reachable by the string only, and this report
says so rather than implying the switch does it.

---

## 5. `cache_prompt` and a mode change

`prepare_prompt` sets `cache_prompt: true` on every chat body (`prompt.rs:1760`), and frame 0 is
byte-stable by design so the engine's prefix cache hits.

What the mask does and does not do to that:

- A `logit_bias` map is applied at sampling time and is NOT part of the prefix-cache key. There is no
  mechanism by which a stale bias can ride in the KV prefix into the next turn, and this report does
  not claim one.
- What DOES move is frame 0: the `STRICT_ENGLISH_OVERRIDE` sentence is inside the pinned directive, so
  switching reply-language modes changes the token prefix the cache is keyed on.
- Therefore `vocab_mask::apply` records the mode per vocabulary file and, on the one request where the
  mode (or the file) changed, stamps `cache_prompt: false` for that turn and logs the mask's numbers
  once. It is the belt-and-braces half: it guarantees the switching turn never reuses a prefix built
  under the previous rules, whatever the engine's cache key happens to include.

Proven by `a_mode_change_skips_the_prompt_cache_once`: first turn against a vocabulary = switched +
`false`; same mode again = not switched + `true` left alone; different mode = switched + `false`
again. A mask that refused to send (oversized list, external backend) leaves `cache_prompt` untouched,
because the request did not change.

---

## 6. Gaps found, for the next steps (nothing here was fixed in Step 1)

1. **Drawer min-p / top-k / max-tokens are dead letters.** `minP`, `topK`, `maxTokens` reach neither
   the worker nor the engine. One rename in `chatSettingsEnvelope()` (or a rename in `prepare_prompt`,
   which is the layer that already renames `thinking` to `reasoning_effort`) makes all three real.
   Step 7A should do the rename, not a new caption.
2. **Three App Settings switches are stored-only** (`autoStopOnClose`, `memories`, `telemetry`) and the
   Settings screen does not even write two of them. Either join them to their real consumers
   (`memories` -> `memoriesEnabled`; `telemetry` -> the telemetry bundle) or stop storing them.
3. **`mode` and `media` in the run store are stored-only.** `media` at least has an obvious owner (the
   vision pass and the screenshot downscale); `mode` has no owner at all in this tree.
4. **One switch, two meanings.** Section 4: the reply-language control needs three states and the
   `reply_language` key, and the strict state needs a language signal, not just a path test.
5. **Warm the mask at Load** so the first message of a session does not pay the header walk
   (about 0.25 s at 248 320 entries, measured by extrapolation). It also takes the only slow file read
   off the request path: `mask_for` holds its cache lock while it reads, so two concurrent first
   requests serialize behind one header walk. Correct, bounded, and worth removing anyway.
6. **Measure the installed pack's banned count** on a machine that may open it, against `BIAS_ID_CAP`.
   If it exceeds the cap, the feature needs a sampler slot or a banned-token file - and that decision
   belongs in a step that can change the launch, not in a request path.
7. **Report the mask on a screen.** The numbers exist (`VocabMask::report()`), and today they only
   reach the runtime log on a mode switch. A door or a line in the monitor would let a person see
   "4 213 of 248 320 tokens banned, mode block_cjk" instead of taking it on trust.
8. **The managed roles are unmasked, by the envelope's design.** `roles.rs:194-207` builds its own
   request body (and speaks the worker's own snake_case: `top_k`, `max_tokens`), carries no
   reply-language key, and so arrives with no mode to honour. A CJK answer from a role is the same
   complaint as from the chat. The fix is for `roles::ask` to inherit the person's reply-language
   choice into the body it builds, not for the mask to guess one.
9. **The three-token S-PRO probe is unmasked.** `probe_body` writes its own `logit_bias` and posts
   directly; only the continuation (which goes through `chat_forward`) is masked. The exposure is
   three tokens of a prefilled turn landing in the prompt, not in the answer - small, but it is a hole
   and it should be closed by unioning the mask into `probe_body` the same way `inject` already unions.

---

## 7. Test inventory for Step 1

`src-tauri/src/engine/vocab_mask.rs`, `mod tests` (17 tests, all offline, all inside `%TEMP%`, no
weights, no engine, no network):

- GPT-2 inverse: the named mappings (`U+0120` space, `U+010A` newline), the span edges, the 68th
  shifted byte, a value outside the map, plus a 256-byte round-trip sweep against an independently
  written forward map.
- Byte-level dispatch: the piece for one ideograph is remapped BEFORE any UTF-8 is read, and the
  native reading of the same piece is asserted to be the wrong answer.
- SentencePiece: `U+2581` becomes a space, the letters keep their own bytes, Russian survives
  `block_cjk` and is caught by `strict_english`; the marker is refused by the byte-level reader.
- Byte fallback: `<0x90>` decodes to one byte; malformed spellings are refused.
- `block_cjk`: all eight range endpoints banned; kana, Hangul, Russian, English, digits and
  punctuation kept; raw single bytes and half a character kept; `off` bans nothing.
- `strict_english`: any byte >= 0x80 banned, ASCII kept, and always a superset of the CJK list.
- Special-token preservation: a staged vocabulary whose control / user-defined / byte entries are
  spelled with an ideograph bans only the NORMAL one.
- Codec dispatch: the same bytes in a `gpt2` and in a `llama` vocabulary classify differently, on files.
- Cache: an unchanged file answers from the same `Arc`; a rewritten file (new stamp) rebuilds.
- Refusals: a non-GGUF file, a truncated header and a folder yield no mask.
- Wire: endpoint-to-shape mapping, object and array forms, union with a caller's own `logit_bias` in
  both shapes and across shapes, idempotency, and a non-object body left alone.
- External gate: `local = false` sends no `logit_bias` at all and names the reason.
- `cache_prompt`: switch / no-switch / switch again (section 5).
- Relaxation: strict + non-ASCII workspace runs as `block_cjk`, keeps the ideograph ban, and reports
  `NOTE_RELAXED`; the other combinations are unchanged.
- Envelope reading: both spellings, the case-insensitive word forms, the default-on boolean mapping to
  `block_cjk` (asserted explicitly, with the reason in the assertion message), an unknown word off.
- Scale: 40 000 entries read, counted, cached and serialized with the bounds and timings in section
  1.3. **This test earned its place**: the first version of the reader assumed `Read::read` always
  fills the buffer it is handed, which a `BufReader` does not do at a buffer boundary, and it failed
  on entry 4 459. The fix is `read_exact`, in this module and in the shared `gguf` field readers.
- Cap: a banned list one id over `BIAS_ID_CAP` is counted honestly, sent not at all, and leaves
  `cache_prompt` alone.

Shared-code change worth flagging to reviewers: `src-tauri/src/engine/gguf.rs`'s field readers
(`gguf_u32`, `gguf_u64`, `gguf_string`, `gguf_advance`, `gguf_skip`, `gguf_skip_array`) are now
generic over the source and read through `read_exact`. `gguf_meta` still passes a bare `File`, so its
behavior is unchanged; the vocabulary walk passes a `BufReader`, which is where the 5x came from.
The whole suite (762 tests, 745 of them pre-existing) passes on that change.

Run it with:

```
cd src-tauri
cargo test --offline -j 2
cargo build --release -j 2
```

Stability note, stated rather than buried: `cargo test --offline -j 2` was run nine times after this
commit. Eight runs reported 762 passed / 0 failed. ONE run reported a single failing test whose name
the capture filter hid, and it has not reproduced in the eight runs since, two of which used the same
capture. The new vocabulary tests are the newest writers into `%TEMP%` (two of them stage headers of
about a megabyte), so they are the first place to look if it appears again; nothing was ever observed
failing inside `engine::vocab_mask`. "Eight of nine runs were green" is what was seen, and that is what
is written here.

Encoding note, because the house rule is ASCII-only (CJK count 0): `vocab_mask.rs`, the `gguf.rs` and
`mod.rs` edits and this file are pure ASCII with no BOM, and the Cyrillic a test needs appears only as
`\u{...}` escapes. `prompt.rs` carries 76 non-ASCII characters from before this pass - the Cyrillic
refusal openers in `REFUSAL_STARTERS` and their comment - and Step 1 added none; `git diff` over this
commit reports zero added non-ASCII lines.
