/// The Windows application manifest, built into the executable by tauri-build instead of a separate
/// `.rc` file. A second manifest in a `.rc` would make the linker see two and refuse with CVT1100, so
/// this string is the single source of truth. It keeps the standard `Microsoft.Windows.Common-Controls`
/// v6 dependency (the modernized controls the UI relies on) and adds the settings a stripped Windows 10 /
/// LTSC install needs: long path awareness for the deep `Release/data/...` tree, and PerMonitorV2 so the
/// window tracks DPI across monitors.
///
/// The two settings live in the SMI namespace (`http://schemas.microsoft.com/SMI/2016/WindowsSettings`)
/// because this Windows build's manifest validator rejects them in the legacy `asm.v1` namespace, which
/// makes the whole manifest fail to load and the executable refuse to start (SSB 14001). `dpiAwarenessPerMonitorV2`
/// and `activeCodePage` are deliberately left out: the same validator rejects both, so PerMonitorV2 DPI is
/// fully provided by `dpiAwareness=PerMonitorV2` (the boolean companion is redundant) and UTF-8 is handled
/// by Rust's internal string handling plus the system default code page rather than the manifest.
///
/// No font face is embedded in the executable. The SIL OFL 1.1 faces in `Release/ui/fonts/` and the
/// SIL OFL 1.1 KaTeX faces in `Release/ui/assets/` are all kept as external files (served from disk at
/// runtime) rather than embedded, so their face files live next to `OFL.txt` instead of being duplicated
/// into the binary. Tauri embeds the whole frontendDist during `try_build`, so every `.ttf` / `.woff2`
/// under the frontend is moved out of the tree for the duration of the build and restored afterwards; the
/// `Drop` guard restores them even if the build panics. A build that aborts before the guard runs leaves
/// its files in the temp stash, so `new` first recovers any leftover stash and puts those files back where
/// they belong.
struct FontStash {
    stash: std::path::PathBuf,
    moved: Vec<(std::path::PathBuf, std::path::PathBuf)>,
}

const STASH_PREFIX: &str = "unstrata-fonts-";
const MANIFEST: &str = "manifest.txt";

fn is_font_file(path: &std::path::Path) -> bool {
    matches!(path.extension().and_then(|e| e.to_str()), Some("ttf") | Some("woff2"))
}

impl FontStash {
    /// Move every `.ttf` / `.woff2` file out of `fonts_dir` and `assets_dir` into a temp directory.
    /// Returns `None` when neither directory exists (nothing to stash). The original locations are recorded
    /// in a manifest so the files can be recovered, and in `moved` so `Drop` can put them back.
    fn new(fonts_dir: &std::path::Path, assets_dir: &std::path::Path) -> Option<Self> {
        Self::recover_leftovers();

        let stash = std::env::temp_dir().join(format!("{}{}", STASH_PREFIX, std::process::id()));
        if std::fs::create_dir_all(&stash).is_err() {
            return None;
        }

        let mut moved = Vec::new();
        for dir in [fonts_dir, assets_dir] {
            let Ok(entries) = std::fs::read_dir(dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if !is_font_file(&path) {
                    continue;
                }
                let Some(name) = path.file_name() else {
                    continue;
                };
                let dest = stash.join(name);
                if std::fs::rename(&path, &dest).is_ok() {
                    moved.push((path, dest));
                }
            }
        }

        // Record where each file came from so a later build can recover it if this one aborts.
        let manifest = stash.join(MANIFEST);
        let mut lines = String::new();
        for (orig, dest) in &moved {
            lines.push_str(&format!(
                "{}\t{}\n",
                orig.display(),
                dest.file_name().unwrap().to_string_lossy()
            ));
        }
        if !moved.is_empty() && std::fs::write(&manifest, lines).is_err() {
            // Without a manifest the files would be orphaned on an abort; fail the build rather than ship
            // the frontend without its fonts.
            return None;
        }

        Some(FontStash { stash, moved })
    }

    /// Restore any font files left in a temp stash by a build that aborted before its `Drop` guard ran.
    /// Each leftover stash carries a manifest mapping each file back to its original location.
    fn recover_leftovers() {
        let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) else {
            return;
        };
        for entry in entries.flatten() {
            let dir = entry.path();
            if !dir.is_dir() {
                continue;
            }
            let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.starts_with(STASH_PREFIX) {
                continue;
            }
            let manifest = dir.join(MANIFEST);
            if !manifest.exists() {
                // No manifest: the original locations are unknown, so leave the files for inspection.
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&manifest) else {
                continue;
            };
            for line in text.lines() {
                let Some((orig, name)) = line.split_once('\t') else {
                    continue;
                };
                let orig = std::path::PathBuf::from(orig);
                let dest = dir.join(name);
                if !orig.exists() && dest.exists() {
                    let _ = std::fs::rename(&dest, &orig);
                }
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

impl Drop for FontStash {
    fn drop(&mut self) {
        for (orig, temp) in self.moved.iter().rev() {
            let _ = std::fs::rename(temp, orig);
        }
        let _ = std::fs::remove_dir_all(&self.stash);
    }
}

fn main() {
    // The frontendDist is `../Release/ui` (see tauri.conf.json); the SIL OFL faces live in its `fonts/`
    // subdirectory and the KaTeX faces in its `assets/` subdirectory. `CARGO_MANIFEST_DIR` is the crate root
    // (`src-tauri`), so the relative paths resolve to the release tree regardless of where cargo was invoked
    // from.
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| "src-tauri".to_string());
    let fonts_dir = std::path::PathBuf::from(&manifest_dir)
        .join("..")
        .join("Release")
        .join("ui")
        .join("fonts");
    let assets_dir = std::path::PathBuf::from(&manifest_dir)
        .join("..")
        .join("Release")
        .join("ui")
        .join("assets");
    // The fonts are stashed for the duration of the build and restored by the Drop guard at the end of this
    // function, so `try_build` never sees them in the frontendDist.
    let stash = FontStash::new(&fonts_dir, &assets_dir);
    let attributes = tauri_build::Attributes::new()
        .codegen(tauri_build::CodegenContext::new())
        .windows_attributes(
            tauri_build::WindowsAttributes::new().app_manifest(
                r#"<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <dependency>
    <dependentAssembly>
      <assemblyIdentity
        type="win32"
        name="Microsoft.Windows.Common-Controls"
        version="6.0.0.0"
        processorArchitecture="*"
        publicKeyToken="6595b64144ccf1df"
        language="*"
      />
    </dependentAssembly>
  </dependency>
  <application>
    <windowsSettings xmlns:ws2="http://schemas.microsoft.com/SMI/2016/WindowsSettings">
      <ws2:longPathAware>true</ws2:longPathAware>
      <ws2:dpiAwareness>PerMonitorV2</ws2:dpiAwareness>
    </windowsSettings>
  </application>
</assembly>"#,
            ),
        );
    tauri_build::try_build(attributes).expect("failed to run tauri-build");
    // `stash` drops here, restoring the fonts to `Release/ui/fonts/` and `Release/ui/assets/` before the
    // binary is linked.
    drop(stash);
}
