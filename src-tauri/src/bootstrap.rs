//! The one-click bootstrap for the external tools this release does not commit (see
//! `scripts/bootstrap_tools.ps1`): `whisper-cli.exe` and `rg.exe` as verified downloads into
//! `Release/bin/`, and `llama-server.exe` through the channel updater (`engine::updater`).
//! Every download is checked by size and by SHA-256 before any byte may reach the release folders,
//! so a truncated or tampered stream can never be installed. No new dependency: the blocking
//! reqwest client is the same one the updater uses, and the hash helper comes from `engine::moe_plan`.
//! There is no Python launcher among them any more: weight downloads run through this release's
//! own native resumable stream (`download.rs`), so `uv.exe` is not a tool of this release.

use crate::engine::updater::{extract_zip_to_dir, validate_download_file};
use serde_json::Value;
use std::io::Write as _;
use std::path::Path;

/// One tool the bootstrap can install on demand. The URL, the size and the SHA-256 are pinned to the
/// same release asset `scripts/bootstrap_tools.ps1` installs, so the two doors never drift apart.
pub(crate) struct BootstrapTool {
    pub name: String,
    pub url: String,
    pub sha256: String,
    pub size: u64,
    /// The file names that must end up in `dir` after the install.
    pub targets: Vec<String>,
    /// Whether the download is a ZIP archive that holds the targets (as opposed to one raw file).
    pub is_zip: bool,
    /// The target folder, relative to the release root (`bin`).
    pub dir: String,
}

/// The bootstrap tools, in the order the diagnostics card lists them.
pub(crate) fn bootstrap_tools() -> Vec<BootstrapTool> {
    vec![
        BootstrapTool {
            name: "whisper-cli".into(),
            url: "https://github.com/ggerganov/whisper.cpp/releases/download/b5454/whisper-bin-x64.zip".into(),
            sha256: "6ba69e3482d7826214f90a6a9c84ca07782aec1e1d0c6a7c30c994fd5d816ccb".into(),
            size: 9_168_428,
            targets: vec!["whisper-cli.exe".into(), "whisper.dll".into()],
            is_zip: true,
            dir: "bin".into(),
        },
        BootstrapTool {
            name: "rg".into(),
            url: "https://github.com/BurntSushi/ripgrep/releases/download/15.0.0/ripgrep-15.0.0-x86_64-pc-windows-msvc.zip".into(),
            sha256: "21a98bf42c4da97ca543c010e764cc6dec8b9b7538d05f8d21874016385e0860".into(),
            size: 1_805_250,
            targets: vec!["rg.exe".into()],
            is_zip: true,
            dir: "bin".into(),
        },
    ]
}

/// Look up a bootstrap tool by the name the diagnostics card sends.
pub(crate) fn tool_by_name(name: &str) -> Option<BootstrapTool> {
    bootstrap_tools().into_iter().find(|t| t.name == name)
}

/// The blocking HTTP client the bootstrap uses from its `spawn_blocking` thread. A generous timeout
/// so a large archive can finish without hanging the install.
fn http_client() -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(900))
        .redirect(crate::net_guards::SafeUrl::https_redirect_policy(5))
        .build()
        .map_err(|e| format!("could not construct HTTP client: {e}"))
}

/// A per-process counter so concurrent installs (and the parallel test threads) never share a
/// staging file: the download stub and the extraction folder are both named with it.
static STAGING_COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn staging_name(kind: &str, tool: &BootstrapTool) -> std::path::PathBuf {
    let n = STAGING_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    std::env::temp_dir().join(format!("unstrata_bootstrap_{kind}_{}_{}_{n}", std::process::id(), tool.name))
}

/// The local half of a bootstrap install: given already-downloaded bytes, verify them (size +
/// SHA-256) and place the tool's targets in the release folder. This is the part that touches the
/// disk and is pinned by the offline tests; the download itself lives in `install_bootstrap_tool`.
/// The verifier is file-based (it streams), so the small archive is staged to a temp file first.
pub(crate) fn install_bootstrap_bytes(exe_dir: &Path, tool: &BootstrapTool, bytes: &[u8]) -> Result<Value, String> {
    let (stage_zip, mut file) = crate::compat::create_unique_temp_file(&std::env::temp_dir(), "unstrata_bootstrap_dl")
        .map_err(|e| format!("cannot stage the bootstrap download: {e}"))?;
    let write_result = std::io::Write::write_all(&mut file, bytes).and_then(|_| file.sync_all());
    drop(file);
    if let Err(err) = write_result {
        let _ = std::fs::remove_file(&stage_zip);
        return Err(format!("cannot stage {}: {err}", stage_zip.display()));
    }
    let outcome = install_bootstrap_staged(exe_dir, tool, &stage_zip);
    let _ = std::fs::remove_file(&stage_zip);
    outcome
}

fn copy_install_file(source: &Path, destination: &Path) -> Result<(), String> {
    if crate::path_gate::path_has_reparse_point(destination, true) {
        return Err(format!("the install target is a reparse point: {}", destination.display()));
    }
    let parent = destination.parent().ok_or_else(|| format!("the install target has no parent: {}", destination.display()))?;
    let name = destination.file_name().map(|value| value.to_string_lossy().to_string()).unwrap_or_else(|| String::from("target"));
    let (tmp, mut output) = crate::compat::create_unique_temp_file(parent, &format!("{name}.install"))
        .map_err(|e| format!("cannot create an install fragment for {}: {e}", destination.display()))?;
    let mut input = match std::fs::File::open(source) {
        Ok(input) => input,
        Err(err) => {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("cannot read {}: {err}", source.display()));
        }
    };
    let copy_result = std::io::copy(&mut input, &mut output)
        .and_then(|_| output.flush())
        .and_then(|_| output.sync_all());
    drop(output);
    drop(input);
    if let Err(err) = copy_result {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot copy {}: {err}", destination.display()));
    }
    let (rename_result, _) = crate::compat::rename_over(&tmp, destination);
    if let Err(err) = rename_result {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot install {}: {err}", destination.display()));
    }
    Ok(())
}

fn install_bootstrap_staged(exe_dir: &Path, tool: &BootstrapTool, stage_zip: &Path) -> Result<Value, String> {
    // The two independent checks before any byte may reach the release folder.
    validate_download_file(stage_zip, tool.size, &tool.sha256).map_err(|e| format!("verification failed: {e}"))?;
    if tool.targets.is_empty() {
        return Err(format!("bootstrap tool {} declares no targets", tool.name));
    }
    let dir = exe_dir.join(&tool.dir);
    if tool.is_zip {
        let staging = staging_name("staging", tool);
        if crate::path_gate::path_has_reparse_point(&staging, true) {
            return Err(format!("the bootstrap staging path is a reparse point: {}", staging.display()));
        }
        std::fs::create_dir(&staging).map_err(|e| format!("cannot create {}: {e}", staging.display()))?;
        let install_res = (|| -> Result<(), String> {
            let entries = extract_zip_to_dir(stage_zip, &staging).map_err(|e| format!("extract failed: {e}"))?;
            for target in tool.targets.iter() {
                // Find the target anywhere inside the archive (the zip may nest it under a folder).
                let found = entries.iter().find(|name| name.split('/').last() == Some(target.as_str()));
                let Some(found) = found else {
                    return Err(format!("the archive does not contain {}", target));
                };
                let src = staging.join(found);
                let destination = dir.join(target);
                crate::download::prepare_download_target(exe_dir, &destination, true)
                    .map_err(|e| format!("cannot install {}: {e}", target))?;
                copy_install_file(&src, &destination).map_err(|e| format!("cannot install {}: {e}", target))?;
            }
            Ok(())
        })();
        if crate::download::reject_download_reparse_components(&staging).is_ok() {
            let _ = std::fs::remove_dir_all(&staging);
        }
        install_res?;
    } else {
        let target = &tool.targets[0];
        let destination = dir.join(target);
        crate::download::prepare_download_target(exe_dir, &destination, true)
            .map_err(|e| format!("cannot install {}: {e}", target))?;
        copy_install_file(stage_zip, &destination)
            .map_err(|e| format!("cannot install {}: {e}", target))?;
    }
    Ok(serde_json::json!({
        "ok": true,
        "tool": tool.name,
        "targets": tool.targets,
        "note": "installed and verified",
    }))
}

/// Download one tool's archive, verify it (size + SHA-256) and install its targets. This is the entry
/// point the API calls inside a `spawn_blocking` task; it never touches anything outside `Release/bin/`.
pub(crate) fn install_bootstrap_tool(exe_dir: &Path, tool_name: &str) -> Result<Value, String> {
    let tool = tool_by_name(tool_name).ok_or_else(|| format!("{} is not a bootstrap tool", tool_name))?;
    // All targets already on disk: nothing to download.
    if tool.targets.iter().all(|t| exe_dir.join(&tool.dir).join(t).is_file()) {
        return Ok(serde_json::json!({
            "ok": true,
            "tool": tool.name,
            "note": "already installed",
        }));
    }
    if tool.size == 0 {
        return Err(format!("download of {} refused: pinned size is missing", tool.name));
    }
    let safe_url = crate::net_guards::SafeUrl::parse_https(&tool.url)?;
    let client = http_client()?;
    let resp = client.get(safe_url.as_str()).send().map_err(|e| format!("download failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("download of {} failed with {}", tool.name, resp.status()));
    }
    if let Some(len) = resp.content_length() {
        if len > tool.size {
            return Err(format!("download of {} refused: declared size {len} exceeds pinned {}", tool.name, tool.size));
        }
    }
    let bytes = crate::net_guards::bounded_io::read_to_vec_capped(resp, tool.size)
        .map_err(|e| format!("download failed: {e}"))?;
    install_bootstrap_bytes(exe_dir, &tool, &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::moe_plan::sha256_hex;
    use crate::engine::updater::one_entry_zip;
    use std::fs;

    /// A unique temp root per test: cargo test runs the tests on parallel threads, so a shared
    /// directory would let one test wipe another's files mid-flight.
    static TEST_COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    fn temp_root() -> std::path::PathBuf {
        let base = std::env::temp_dir().join("unstrata-bootstrap");
        let n = TEST_COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let dir = base.join(format!("{}-{}", std::process::id(), n));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_tool(sha256: &str, targets: &[&str]) -> BootstrapTool {
        BootstrapTool {
            name: "fake".into(),
            url: "https://example.com/x".into(),
            sha256: sha256.into(),
            size: 0,
            targets: targets.iter().map(|t| t.to_string()).collect(),
            is_zip: true,
            dir: "bin".into(),
        }
    }

    /// The tool table pins the same assets the script installs.
    #[test]
    fn bootstrap_tools_table_is_pinned() {
        assert_eq!(bootstrap_tools().len(), 2);
        let rg = tool_by_name("rg").expect("rg is a bootstrap tool");
        assert_eq!(rg.sha256, "21a98bf42c4da97ca543c010e764cc6dec8b9b7538d05f8d21874016385e0860");
        assert_eq!(rg.size, 1_805_250);
        assert_eq!(rg.targets, vec!["rg.exe"]);
        let whisper = tool_by_name("whisper-cli").expect("whisper-cli is a bootstrap tool");
        assert_eq!(whisper.targets, vec!["whisper-cli.exe", "whisper.dll"]);
        assert!(tool_by_name("uv").is_none(), "the Python launcher is no longer a tool of this release");
        assert!(tool_by_name("nope").is_none(), "an unknown tool is not in the table");
    }

    /// A verified archive is extracted and its targets copied into the bin folder.
    #[test]
    fn install_copies_targets_from_a_verified_zip() {
        let dir = temp_root();
        // Build a minimal one-entry stored ZIP around the target name.
        let zip = one_entry_zip("rg.exe", b"fake-rg");
        let tool = test_tool(&sha256_hex(&zip), &["rg.exe"]);
        let tool = BootstrapTool { size: zip.len() as u64, ..tool };
        let view = install_bootstrap_bytes(&dir, &tool, &zip).expect("a verified zip installs");
        assert_eq!(view["ok"].as_bool(), Some(true));
        assert_eq!(fs::read(dir.join("bin").join("rg.exe")).unwrap(), b"fake-rg");
        fs::remove_dir_all(&dir).ok();
    }

    /// A wrong hash is refused before anything is written to disk.
    #[test]
    fn install_refuses_a_hash_mismatch() {
        let dir = temp_root();
        let zip = one_entry_zip("rg.exe", b"fake-rg");
        let tool = test_tool("0000000000000000000000000000000000000000000000000000000000000000", &["rg.exe"]);
        let tool = BootstrapTool { size: zip.len() as u64, ..tool };
        let result = install_bootstrap_bytes(&dir, &tool, &zip);
        assert!(result.is_err(), "a wrong hash is rejected");
        assert!(!dir.join("bin").join("rg.exe").exists(), "nothing was written for a failed verification");
        fs::remove_dir_all(&dir).ok();
    }

    /// An archive that lacks one of the declared targets is refused and leaves nothing behind.
    #[test]
    fn install_refuses_an_archive_without_a_target() {
        let dir = temp_root();
        let zip = one_entry_zip("other.exe", b"fake");
        let tool = test_tool(&sha256_hex(&zip), &["rg.exe"]);
        let tool = BootstrapTool { size: zip.len() as u64, ..tool };
        let result = install_bootstrap_bytes(&dir, &tool, &zip);
        assert!(result.is_err(), "a missing target is rejected");
        assert!(!dir.join("bin").join("rg.exe").exists(), "nothing was written for a failed install");
        fs::remove_dir_all(&dir).ok();
    }
}
