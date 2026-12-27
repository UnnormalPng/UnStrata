# Third-Party Notices

UnStrata_V2 is released under the Mozilla Public License Version 2.0 (see `LICENSE`). The
components listed below are **not** UnStrata code: each
keeps its own upstream license, which governs that component on its own. The full license text of
each project ships with that project's source and is available from the listed upstream repository.

This file covers the third-party material that ships inside the release tree. The bundled
binaries under `Release/bin/` are itemized separately in `Release/bin/THIRD-PARTY-NOTICES.txt`.

## Front-end assets

### KaTeX

- Files: `Release/ui/assets/katex-Dl3zUnAN.js`, `Release/ui/assets/katex-DKXwt1Yq.css`, and the
  19 `KaTeX_*.woff2` face files in `Release/ui/assets/`.
- Version: 0.19.0 - the exact figure the bundle itself carries: the shipped `katex-Dl3zUnAN.js`
  exports its version as the string constant `0.19.0`, and the hashed file names are the Vite-era
  build output of that release. No dependency was added to record it; the figure is read from the
  artifact that ships.
- Upstream: https://github.com/KaTeX/KaTeX
- License: MIT for the JavaScript and CSS; SIL Open Font License 1.1 (OFL) for the 19 `KaTeX_*.woff2`
  face files.

### Bundled images

- `Release/ui/assets/backdrop-smoke.png` - REMOVED in the Wave 8 cleanup pass.
  The orphaned grayscale backdrop no longer ships: no live rule, import or page
  references it (the Deep-hardening Stage 7 audit recorded it as orphaned and this
  cleanup dropped it). The KaTeX bundle is the only content the assets folder carries.

### Fonts

- **Inter** - `Release/ui/fonts/Inter-VariableFont_opsz,wght.ttf`,
  `Release/ui/fonts/Inter-Italic-VariableFont_opsz,wght.ttf`
  - Upstream: https://github.com/rsheffer/inter-font
  - License: SIL Open Font License 1.1 (OFL).
- **Open Sans** - `Release/ui/fonts/OpenSans-VariableFont_wdth,wght.ttf`,
  `Release/ui/fonts/OpenSans-Italic-VariableFont_wdth,wght.ttf`
  - Upstream: https://github.com/googlefonts/opensans
  - License: SIL Open Font License 1.1 (OFL).

- The OFL-licensed faces (Inter and Open Sans) are covered by the SIL Open Font License 1.1, whose full
  text ships in `Release/ui/fonts/OFL.txt` alongside the face files.

## Rust crates (direct dependencies)

| Crate | Version | License |
| --- | --- | --- |
| tauri | 2.12.5 | MIT / Apache-2.0 |
| serde | 1.0.229 | MIT / Apache-2.0 |
| serde_json | 1.0.154 | MIT / Apache-2.0 |
| tokio | 1.54.1 | MIT / Apache-2.0 |
| reqwest | 0.12.28 | MIT / Apache-2.0 |
| futures | 0.3.34 | MIT / Apache-2.0 |
| hyper | 1.12.0 | MIT / Apache-2.0 |
| hyper-util | 0.1.21 | MIT / Apache-2.0 |
| http-body-util | 0.1.5 | MIT / Apache-2.0 |
| socket2 | 0.6.5 | MIT / Apache-2.0 |
| flate2 | 1.1.10 | MIT / Apache-2.0 |
| tauri-build | 2.7.4 | MIT / Apache-2.0 (build dependency) |

Transitive dependencies keep their own licenses; they are available from the crates.io registry
and each project's upstream repository.

## External tools (downloaded at install time)

The binaries below are not committed to the repository. They are downloaded into `Release/bin/`
and `Release/engine/` by `scripts/bootstrap_tools.ps1`; see that script for the pinned versions and
download URLs.

| Tool | Upstream | License | Location |
| --- | --- | --- | --- |
| llama-server.exe (llama.cpp) | https://github.com/ggml-org/llama.cpp | MIT | Release/engine/ |
| whisper-cli.exe, whisper.dll (whisper.cpp) | https://github.com/ggerganov/whisper.cpp | MIT | Release/bin/ |
| rg.exe (ripgrep) | https://github.com/BurntSushi/ripgrep | MIT / Unlicense | Release/bin/ |
| ggml.dll + ggml-*.dll (ggml) | https://github.com/ggml-org/ggml | MIT | Release/bin/ |

The bundled Python distribution and every package under `Release/python/Lib/site-packages` keep
their own licenses, which ship beside them in that tree (`dist-info/licenses` or a `LICENSE` file of
the package). Nothing in this tree is relicensed by the UnStrata license.
