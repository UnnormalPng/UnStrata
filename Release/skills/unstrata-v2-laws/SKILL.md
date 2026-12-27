# UnStrata_V2 host laws
This skill describes the rules this window enforces, read from the code, not invented.
triggers: unstrata, laws, engine, weights, port

Opening unstrata.exe never raises llama-server.exe and never loads weights. Weights move only
on an explicit action: a Load press on the Models screen, POST /api/engine/start, or a chat
message sent while the engine is Stopped  -  that message raises the engine itself, reports the
worker's real loading stages in the chat, and is forwarded once 8080 answers. A raise that is
refused names the real numbers; it never pretends the load succeeded.

The interface listens on 127.0.0.1:47931, its own port. Nothing this window sends leaves
its own loopback ports: 47931 UI, 47932 and 47933 voice, 47936 web search, 47937 command
runner, 8080 engine. No request is ever forwarded to another port on this machine.

The engine, when it is raised at all, listens on 127.0.0.1:8080 inside this app's own
Win32 Job Object; closing that job ends llama-server.exe and any child processes in one
kernel call. The app itself lives in a shelter job with no kill-on-close flag, so the
death of a foreign process never takes the window down.

A Load is refused when free RAM is below required_free_gib, which hardware.rs computes as
os_reserve_gib(total RAM) + 4.0 GiB at the moment of the press (32 GiB total: os_reserve
7.5 GiB, so 11.5 GiB free is required). The refusal names both real numbers instead of
pretending the load succeeded.
