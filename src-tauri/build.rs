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
/// into the binary. Tauri embeds the whole frontendDist during `try_build`, so the build copies the UI
/// tree to a temporary directory and moves `.ttf` / `.woff2` files only inside that copy. The original
/// Release/ tree is never moved, deleted or restored. Failed temporary stashes are left for inspection.
struct FontStash {
    stash: std::path::PathBuf,
}

const STASH_PREFIX: &str = "unstrata-fonts-";
const MANIFEST: &str = "manifest.txt";

fn is_font_file(path: &std::path::Path) -> bool {
    matches!(path.extension().and_then(|e| e.to_str()), Some("ttf") | Some("woff2"))
}

fn restore_moved(moved: &[(std::path::PathBuf, std::path::PathBuf)]) -> bool {
    let mut all_restored = true;
    for (orig, temp) in moved.iter().rev() {
        if temp.exists() && std::fs::rename(temp, orig).is_err() {
            all_restored = false;
        }
    }
    all_restored
}

fn manifest_lines(
    stash: &std::path::Path,
    moved: &[(std::path::PathBuf, std::path::PathBuf)],
) -> Option<String> {
    let mut lines = String::new();
    for (orig, dest) in moved {
        let orig = orig.to_str()?;
        let relative = dest.strip_prefix(stash).ok()?.to_str()?;
        if orig.chars().any(|c| matches!(c, '\t' | '\r' | '\n'))
            || relative.chars().any(|c| matches!(c, '\t' | '\r' | '\n'))
        {
            return None;
        }
        lines.push_str(orig);
        lines.push('\t');
        lines.push_str(&relative.replace('\\', "/"));
        lines.push('\n');
    }
    Some(lines)
}

fn fail_and_restore(
    stash: &std::path::Path,
    moved: &[(std::path::PathBuf, std::path::PathBuf)],
    message: String,
) -> ! {
    if restore_moved(moved) {
        let _ = std::fs::remove_dir_all(stash);
    } else if let Some(lines) = manifest_lines(stash, moved) {
        // Keep a recovery manifest whenever a transient lock prevented a full restore.
        let _ = std::fs::write(stash.join(MANIFEST), lines);
    }
    panic!("{message}");
}

impl FontStash {
    /// Move every `.ttf` / `.woff2` file out of `fonts_dir` and `assets_dir` into a temp directory.
    /// Returns `None` when neither directory exists (nothing to stash). The original locations are recorded
    /// in a manifest so the files can be recovered, and in `moved` so `Drop` can put them back.
    fn new(fonts_dir: &std::path::Path, assets_dir: &std::path::Path) -> Option<Self> {
        let stash = std::env::temp_dir().join(format!("{}{}", STASH_PREFIX, std::process::id()));
        if stash.exists() {
            panic!("font stash still exists after recovery; refusing to reuse it");
        }
        if let Err(error) = std::fs::create_dir_all(&stash) {
            panic!("could not create font stash: {error}");
        }
        // Namespaces prevent equal font names in fonts/ and assets/ from colliding.
        for namespace in ["fonts", "assets"] {
            if let Err(error) = std::fs::create_dir_all(stash.join(namespace)) {
                let _ = std::fs::remove_dir_all(&stash);
                panic!("could not create font stash namespace: {error}");
            }
        }

        let mut moved = Vec::new();
        for (dir, namespace) in [(fonts_dir, "fonts"), (assets_dir, "assets")] {
            let entries = match std::fs::read_dir(dir) {
                Ok(entries) => entries,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => fail_and_restore(&stash, &moved, format!("could not read font directory: {error}")),
            };
            for entry in entries {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(error) => fail_and_restore(&stash, &moved, format!("could not inspect font directory: {error}")),
                };
                let path = entry.path();
                if !is_font_file(&path) {
                    continue;
                }
                let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                    fail_and_restore(&stash, &moved, String::from("font filename is not valid UTF-8"));
                };
                let dest = stash.join(namespace).join(name);
                if let Err(error) = std::fs::rename(&path, &dest) {
                    fail_and_restore(&stash, &moved, format!("could not stash font file: {error}"));
                }
                moved.push((path, dest));
            }
        }

        if moved.is_empty() {
            let _ = std::fs::remove_dir_all(&stash);
            return None;
        }
        // Record namespace-qualified relative paths so recovery works for both new and legacy manifests.
        let Some(lines) = manifest_lines(&stash, &moved) else {
            fail_and_restore(&stash, &moved, String::from("font stash manifest path is not representable"));
        };
        if let Err(error) = std::fs::write(stash.join(MANIFEST), lines) {
            fail_and_restore(&stash, &moved, format!("could not write font stash manifest: {error}"));
        }

        Some(FontStash { stash })
    }

}

impl Drop for FontStash {
    fn drop(&mut self) {
        // The UI copy remains under OUT_DIR for rustc. Discard only the stashed copies; Release/ is untouched.
        let _ = std::fs::remove_dir_all(&self.stash);
    }
}

struct TempUiCopy {
    path: std::path::PathBuf,
}

fn copy_ui_tree(source: &std::path::Path, destination: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(destination)?;
    for entry in std::fs::read_dir(source)? {
        let entry = entry?;
        let target = destination.join(entry.file_name());
        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("refusing to copy a symbolic link: {}", entry.path().display()),
            ));
        }
        if file_type.is_dir() {
            copy_ui_tree(&entry.path(), &target)?;
        } else if file_type.is_file() {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

impl TempUiCopy {
    fn new(source: &std::path::Path) -> Result<Self, String> {
        let out_dir = std::env::var("OUT_DIR")
            .map_err(|_| String::from("OUT_DIR is required for the temporary UI copy"))?;
        let path = std::path::PathBuf::from(out_dir).join("ui-copy");
        if path.exists() {
            std::fs::remove_dir_all(&path)
                .map_err(|error| format!("could not clear the previous UI copy: {error}"))?;
        }
        if let Err(error) = copy_ui_tree(source, &path) {
            let _ = std::fs::remove_dir_all(&path);
            return Err(format!("could not copy the UI tree: {error}"));
        }
        Ok(Self { path })
    }
}

struct TauriConfigOverride {
    original: Option<String>,
}

impl TauriConfigOverride {
    fn new(ui_path: &std::path::Path) -> Result<Self, String> {
        let original = std::env::var("TAURI_CONFIG").ok();
        let mut config = match original.as_deref() {
            Some(raw) => serde_json::from_str::<serde_json::Value>(raw)
                .map_err(|error| format!("TAURI_CONFIG is not valid JSON: {error}"))?,
            None => serde_json::json!({}),
        };
        if !config.is_object() {
            return Err(String::from("TAURI_CONFIG must be a JSON object"));
        }
        let mut build = config.get("build").cloned().unwrap_or_else(|| serde_json::json!({}));
        if !build.is_object() {
            return Err(String::from("TAURI_CONFIG build must be a JSON object"));
        }
        let manifest_dir = std::path::PathBuf::from(
            std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| "src-tauri".to_string()),
        )
        .canonicalize()
        .map_err(|error| format!("could not resolve the crate directory: {error}"))?;
        let ui_path = ui_path
            .canonicalize()
            .map_err(|error| format!("could not resolve the temporary UI path: {error}"))?;
        let ui_text = ui_path
            .strip_prefix(&manifest_dir)
            .ok()
            .and_then(|path| path.to_str())
            .ok_or_else(|| String::from("the temporary UI path must be inside the crate directory"))?
            .replace('\\', "/");
        build["frontendDist"] = serde_json::Value::String(ui_text);
        config["build"] = build;
        std::env::set_var("TAURI_CONFIG", config.to_string());
        Ok(Self { original })
    }
}

impl Drop for TauriConfigOverride {
    fn drop(&mut self) {
        match &self.original {
            Some(raw) => std::env::set_var("TAURI_CONFIG", raw),
            None => std::env::remove_var("TAURI_CONFIG"),
        }
    }
}

fn main() {
    // Never move or delete anything in Release/. Tauri reads a temporary copy of the UI tree, and the
    // font stash operates only inside that copy. The original TAURI_CONFIG is restored on every exit.
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| "src-tauri".to_string());
    let release_ui = std::path::PathBuf::from(&manifest_dir)
        .join("..")
        .join("Release")
        .join("ui")
        .canonicalize()
        .unwrap_or_else(|error| panic!("could not resolve Release/ui: {error}"));
    println!("cargo:rerun-if-changed={}", release_ui.display());
    let temp_ui = TempUiCopy::new(&release_ui).unwrap_or_else(|error| panic!("{error}"));
    let _config_override = TauriConfigOverride::new(&temp_ui.path)
        .unwrap_or_else(|error| panic!("{error}"));
    let fonts_dir = temp_ui.path.join("fonts");
    let assets_dir = temp_ui.path.join("assets");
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
    // Link the compiled Win32 manifest/resource library into debug lib test executables as well;
    // tauri-build emits `rustc-link-arg-bins` only, which left lib test runners on comctl32 v5.82 (0xc0000139).
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && std::env::var("PROFILE").as_deref() == Ok("debug")
    {
        if let Ok(out_dir) = std::env::var("OUT_DIR") {
            let res_lib = std::path::PathBuf::from(out_dir).join("resource.lib");
            if res_lib.is_file() {
                println!("cargo:rustc-link-arg={}", res_lib.display());
            }
        }
    }
    // Keep the UI copy under OUT_DIR for rustc. Discard only the font stash; Release/ is never written.
    drop(stash);
    drop(temp_ui);
}
