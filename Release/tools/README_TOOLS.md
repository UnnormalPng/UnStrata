# Modular tools: drop a folder in, the tool exists

A modular tool is **one folder** under `Release\tools\`:

```
Release\tools\
  my_tool\
    tool.json        <- the manifest, required
    my_tool.exe      <- whatever the manifest points at
```

Installing a tool is creating that folder. Nothing in Rust, the UI or a config file has to change, and
nothing has to be rebuilt. The host reads the folder on every question it is asked about tools, so a
folder that appeared after the window opened is there the next time the list is read - the
**Reload Tools** button in App settings -> Tools reads it again immediately.

A folder with no `tool.json` is not a tool and is ignored. A folder whose manifest cannot be read is
**reported**, with the parser's own sentence, in `GET /api/tools/modular` (`rejected`) and in the plate
under the tool list. A typo in a key name is refused rather than ignored, because a manifest that
silently loses its `timeout_ms` is worse than one that refuses to load.

## The manifest

`tool.json`, UTF-8, one object. Every key this host knows:

| key | type | default | what it does |
| --- | --- | --- | --- |
| `id` | string | required | lowercase `[a-z0-9_-]`, at most 64 chars, and it **must equal the folder name**. It is the name the model calls and the key the switch is stored under. |
| `name` | string | the id | what the plate and the model read. |
| `description` | string | empty | what the tool is for. This is the only thing the model has to decide on - write it for the model. |
| `runtime` | string | required | `executable` or `http`. There is no other adapter: this release runs no interpreter of any kind, so a `python` manifest is refused at the scan by name. |
| `entrypoint` | string | empty | executable: the program, inside the folder or an absolute file on this machine. http: the loopback URL. |
| `command` | string | empty | executable only: an alternative spelling of `entrypoint`, so a manifest can read like a command line. |
| `args` | array of strings | `[]` | fixed arguments put before the JSON pipe. At most 64 entries, 4000 characters each. |
| `working_dir` | string | the tool folder | a **subfolder of the tool folder** to run in. An absolute path or a `..` is refused. |
| `timeout_ms` | integer | 30000 | 250 to 600000. A child that outruns it is killed and its whole job dies with it. |
| `enabled` | boolean | true | the author's default. The person's switch in App settings -> Tools wins over it. |
| `approval_required` | boolean | false | when true, the host refuses a call that carries no approval (see below). |
| `parameters` | object | `{ "type": "object", "properties": {} }` | the JSON Schema of the arguments object. Must say `"type": "object"`. |
| `method` | string | `POST` | http only: `POST` or `GET`. |
| `headers` | object | `{}` | http only: static request headers. `host`, `content-length` and `transfer-encoding` are refused - they belong to this host. |

Unknown keys are refused by name. So is a `runtime` this host cannot run, an `id` containing a
separator (`../bin`), an `entrypoint` written as an absolute path, a `working_dir` that leaves the
folder, a timeout outside the band, and an http tool pointed at anything but `127.0.0.1`, `localhost`
or `[::1]`. A modular tool is local by definition; a manifest that wants the internet should be a
built-in.

## The pipe

For `executable` the host starts the program in the tool's folder, writes **one JSON object on stdin**
(the arguments the caller sent, exactly), closes stdin, and reads **one JSON object on stdout**. Nothing
else may be written to stdout - a stray banner turns a working tool into `bad_output`, and the host will
show you the bytes it got instead.

```
in   {"text": "one two three"}      <- the "args" object of the call, as JSON
out  {"ok": true, "words": 3}       <- your answer, as JSON
```

Rules worth following:

- exit `0` means the answer is good. A non-zero exit is reported as a failure **with** your JSON beside
  it, so answer first and exit non-zero second.
- a real failure goes to stderr **and** as `{"ok": false, "error": "..."}` on stdout.
- stdout and stderr are capped at 200 000 characters each; a bigger answer wants a file path in the
  result, not more bytes.
- arguments are capped at 512 KiB. A tool that needs more wants a path.
- write UTF-8. PowerShell escapes non-ASCII to `\uXXXX` on its own, which is still valid JSON.

For `http` the same arguments object is the **request body**, posted once to your loopback URL, and
the response body is read as the answer object. One attempt, no retry, cut at the same `timeout_ms`.

## No interpreter ships with this release

The Python runtime and the bundled interpreter are gone (Stage 1): this release raises no interpreter
of any kind, so a manifest naming `runtime: "python"` is refused at the scan with the sentence
"runtime \"python\" has no adapter; this host runs executable, http". Weight downloads run through the
release's own native resumable stream, and every tool that needs to compute is a native program or a
loopback webhook.

## Switches, approval and where they are stored

`enabled` in the manifest is the author's default. The switch in **App settings -> Tools** is the
person's answer, written to `Release\data\modular_tools.json`:

```json
{ "disabled": ["my_tool"], "chat_grants": ["dangerous_tool"] }
```

The manifest is never rewritten, so updating a folder keeps its defaults and a person's switches
survive it.

`approval_required: true` means the host refuses a call that does not carry `approval: true`, and
refuses it **before anything is started** - the answer says `status: "approval_required"` and nothing
ran. Approval is a gesture in this window, never a dialog in the middle of a run (a blocking dialog
parks the renderer and the run stops reading its own stream). There are two gestures:

- **Test Run** in App settings -> Tools: you pressed the button, that one call carries the approval.
- **Allow in chat** on the tool's row: you said this tool may be called by the model, and every chat
  call to it carries the approval from then on. Turn it off and the refusal comes back.

A grant is refused for a tool that never asked for one, so the list stays a list of real doors.

## The doors

| door | body | answer |
| --- | --- | --- |
| `GET /api/tools/modular` | - | every folder, its switches, badge, timeout, schema and command, plus `rejected` |
| `POST /api/tools/modular/reload` | `{}` | the same read, after re-reading the disk |
| `POST /api/tools/modular/run` | `{"id","args","approval"?}` | the call: real `stdin`, `stdout`, `stderr`, exit code, duration, and `result` |
| `POST /api/tools/modular/toggle` | `{"id","enabled"}` | the switch |
| `POST /api/tools/modular/grant` | `{"id","allowed"}` | the approval answer, or a refusal naming why |

All five sit behind the same origin firewall as `/api/tools/execute`: a page this app did not serve
cannot ask for a process to start.

## No reference tools ship with this release

The two demo folders that used to ship here (`word_counter`, the Python pipe example, and `host_clock`,
the PowerShell native-CLI example) are gone with Stage 1: this release runs no interpreter, and a demo
that needs one is a refusal, not a tool. The folder above the guide is the specification: drop a folder
in and the tool exists.

## Checking a tool you wrote

The loader's own rules are the tests, and the tests read the shipped folders:

```
cd Release
.\unstrata.exe                # App settings -> Tools: the row says ready, or says why not
```

or from the build:

```
cd src-tauri
cargo test --offline -j 2
```

`cargo test` fails if a shipped manifest drifts from the parser, if a `working_dir` could escape its
folder, if a timeout were not enforced, or if a child process were left alive after its cut.
