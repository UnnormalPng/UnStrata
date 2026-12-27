# UnStrata

UnStrata is a native Rust/Tauri v2 desktop host and headless proxy daemon for local inference on
Windows. The UI does not load model weights itself; the host raises a separate `llama-server`
process with hardware-aware VRAM and Windows commit budgeting.

## Prerequisites

- Windows 10/11 x64 and the WebView2 Runtime.
- Rust 1.78 or newer (the crate declares `rust-version = "1.78"`) and the Tauri v2 build dependencies
  from `src-tauri/Cargo.toml`.
- PowerShell 5.1 or newer for the repository scripts.
- Node.js only for the optional JavaScript/UI test scripts. The shipped UI is plain HTML, CSS and
  JavaScript in `Release/ui/`; there is no npm package or frontend build step in this repository.
- `llama-server` and its GPU runtime are **not committed**. Install an engine channel from the Models
  or Updates UI, or use `scripts/bootstrap_tools.ps1` as the manual fallback. Engine files belong in
  `Release/engine/` (including channel subfolders), and the other external tools belong in
  `Release/bin/`. The script's `llama-server` entry is a placeholder: pin and verify the intended
  release before using that fallback. A CUDA engine also needs a compatible NVIDIA driver/CUDA runtime;
  a CPU engine can be used without a GPU. Model weights belong in the ignored `Release/models/` location.

## Build and test

Run these commands from the repository root in PowerShell:

```powershell
cargo check --manifest-path src-tauri/Cargo.toml
cargo build --release --manifest-path src-tauri/Cargo.toml

# Use an isolated band for the benchmark tests; do not use port 8080.
$env:UNSTRATA_V2_ENGINE_PORT_BASE = '27000'
cargo test --manifest-path src-tauri/Cargo.toml
```

The release executable is written under `src-tauri/target/release/`. The UI needs no npm install or
bundle step. The mock engine example is built by the mock pipeline tests before it is used.

For only the offline pack-benchmark tests, use the same isolated port setting:

```powershell
$env:UNSTRATA_V2_ENGINE_PORT_BASE = '27000'
cargo test --manifest-path src-tauri/Cargo.toml engine::pack_bench
```

`UNSTRATA_V2_ENGINE_PORT_BASE` is required by the benchmark port-band validator. The live
`live_pack_bench_harness` test is `#[ignore]` and additionally requires `UNSTRATA_BENCH_BIN` and
`UNSTRATA_BENCH_MODEL`; it is not part of the normal test run and no live benchmark is needed for the
unit tests above.

## Load modes

The following are single-run measurements on an RTX 4060 Ti 16 GiB, `llama-server` build 13024, with
a 35B MoE Q6_K_XL model, `ctx=32768`, `-np 1`, `-fa on`, Q8 KV, `--no-warmup`, and `max_tokens=128`.
They are directional guidance, not universal constants (`n=1`).

| `--load-mode` | Load (s) | VRAM delta (GiB) | Commit delta (GiB) | Prompt / token generation (t/s) |
| --- | ---: | ---: | ---: | ---: |
| `mmap` | 9.6 | 14.03 | 15.73 | 139.3 / 34.3 |
| `none` | 9.5 | 14.04 | 30.15 | 203.6 / 31.6 |
| `mlock` | 28.1 | 14.04 | 30.38 | 188.9 / 33.9 |

On that run, `none` improved prompt processing by 46.2% over `mmap`, while token generation was 7.9%
lower. Switching from `mlock` to `none` reduced load time by 2.96x with nearly identical commit use.
For the measured CPU-expert case (`-ot \.ffn_.*_exps\.=CPU -ngl 999 -fit off --load-mode none`), load
was 6.5 s, VRAM delta was 3.36 GiB, commit delta was 30.41 GiB, and prompt/token generation was
149.0 / 26.1 t/s.

## Fit and commit behavior

- With `--fit on` and no explicit `-ngl` or managed offload split, the planner leaves `-ngl` unset so
  `llama-server` can size the launch itself. On Windows/WDDM, VRAM allocations are backed 1:1 in OS Commit; the pre-spawn
  guard prices that backing as well as private host allocations.
- On engines with modern `--load-mode` support, automatic `--load-mode none` is considered when the
  weights fit free RAM. If its commit requirement does not fit but `mmap` does, the host logs the two
  requirements and falls back to `mmap`. An explicit user `none` is never silently changed; an
  insufficient commit is refused with needed and available GiB.
- Custom and per-model profile overrides are applied before the final commit calculation. CPU tensor
  overrides, `--fit off`, cache-ram changes, KV types, and projector placement are therefore priced from
  the argv that will actually be spawned.

## External tools and notices

External binaries keep their own licenses: [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) in
`Release/engine/`, [whisper.cpp](https://github.com/ggerganov/whisper.cpp) (MIT) and
[ripgrep](https://github.com/BurntSushi/ripgrep) (MIT/Unlicense) in `Release/bin/`. Bundled front-end
assets and Rust dependencies also retain their upstream licenses. See `THIRD_PARTY_NOTICES.md` and
`Release/bin/THIRD-PARTY-NOTICES.txt` for the detailed notices.

## License

This project is licensed under the **Mozilla Public License 2.0 (MPL-2.0)**. See [LICENSE](LICENSE).
Third-party components are not relicensed by this license.
