//! Central path policy for agent, attachment and host file doors.
//!
//! The gate works on path components, never on a raw string prefix. Windows verbatim disk paths are
//! normalized before comparison; UNC, device and GlobalRoot paths are refused. Existing links are
//! inspected with symlink_metadata so a dangling link cannot disappear from the walk.

use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessMode {
    Read,
    Write,
    Delete,
    List,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    Workspace,
    Attachment,
    Audio,
    Model,
    Vault,
    #[allow(dead_code)]
    Themes,
    Staged,
    Data,
}

#[derive(Debug, Clone)]
pub struct PathGate {
    root: PathBuf,
    scope: Scope,
    data_dir: Option<PathBuf>,
    allow_external: bool,
    require_relative: bool,
}

impl PathGate {
    pub fn new(root: &Path, scope: Scope) -> Self {
        let allow_external = matches!(scope, Scope::Attachment | Scope::Audio);
        PathGate {
            root: root.to_path_buf(),
            scope,
            data_dir: None,
            allow_external,
            require_relative: false,
        }
    }

    pub fn with_data_dir(mut self, data_dir: &Path) -> Self {
        self.data_dir = Some(data_dir.to_path_buf());
        self
    }

    pub fn allow_external(mut self, allowed: bool) -> Self {
        self.allow_external = allowed;
        self
    }

    pub fn require_relative(mut self, required: bool) -> Self {
        self.require_relative = required;
        self
    }

    pub fn canonical_root(&self) -> Result<PathBuf, String> {
        canonical_directory(&self.root)
    }

    pub fn resolve(&self, raw: &str, mode: AccessMode) -> Result<PathBuf, String> {
        let must_exist = mode != AccessMode::Write;
        self.resolve_with(raw, mode, must_exist)
    }

    pub fn resolve_with(&self, raw: &str, mode: AccessMode, must_exist: bool) -> Result<PathBuf, String> {
        if raw.is_empty() {
            return Err(String::from("an empty path is not a file target"));
        }
        let input = normalize_input(raw)?;
        self.check_scope_shape(raw, &input)?;
        let root = self.canonical_root()?;
        if self.require_relative && input.absolute {
            return Err(String::from("an absolute path is not allowed in this scope"));
        }
        let candidate = if input.absolute {
            PathBuf::from(&input.text)
        } else {
            root.join(&input.text)
        };
        let candidate = normalize_canonical_path(&candidate)?;
        if matches!(mode, AccessMode::Write | AccessMode::Delete) {
            if path_has_reparse_point(&self.root, true) || path_has_reparse_point(&candidate, !must_exist) {
                return Err(String::from("a write or delete cannot cross a symlink or reparse point"));
            }
            if paths_contained(&root, &candidate) && path_keys_equal(&root, &candidate) {
                return Err(String::from("the scope root itself cannot be written or deleted"));
            }
        }
        let candidate = if input.absolute && !self.allow_external {
            match path_key_suffix(&self.root, &candidate) {
                Some(parts) => root.join(parts.iter().collect::<PathBuf>()),
                None => candidate,
            }
        } else {
            candidate
        };
        let candidate = normalize_canonical_path(&candidate)?;
        if !self.allow_external && !paths_contained(&root, &candidate) {
            return Err(String::from("the path is outside the tool scope root"));
        }
        self.check_protected(&candidate, mode, &root)?;
        let resolved = resolve_candidate(&candidate, &root, self.allow_external, must_exist)?;
        self.check_protected(&resolved, mode, &root)?;
        check_target_type(&resolved, mode, must_exist)?;
        Ok(resolved)
    }

    pub fn resolve_pair(
        &self,
        source: &str,
        destination: &str,
        source_mode: AccessMode,
    ) -> Result<(PathBuf, PathBuf), String> {
        if !matches!(source_mode, AccessMode::Read | AccessMode::Delete) {
            return Err(String::from("a multi-path source must be Read or Delete"));
        }
        let source_path = self.resolve(source, source_mode)?;
        let destination_path = self.resolve(destination, AccessMode::Write)?;
        Ok((source_path, destination_path))
    }

    pub fn resolve_vault(&self, category: &str, name: &str, mode: AccessMode) -> Result<PathBuf, String> {
        if self.scope != Scope::Vault {
            return Err(String::from("resolve_vault requires the Vault scope"));
        }
        validate_single_segment(category, None)?;
        validate_single_segment(name, None)?;
        if category.starts_with('.') || name.starts_with('.') {
            return Err(String::from("vault labels may not start with a dot"));
        }
        let relative = format!("{category}/{name}.md");
        self.resolve(&relative, mode)
    }

    pub fn filter_entry(&self, entry: &Path, mode: AccessMode) -> bool {
        self.resolve(&entry.to_string_lossy(), mode).is_ok()
    }
}

struct NormalizedInput {
    text: String,
    absolute: bool,
}

fn normalize_input(raw: &str) -> Result<NormalizedInput, String> {
    if raw.is_empty() {
        return Err(String::from("the path is empty"));
    }
    if raw.chars().any(|ch| (ch as u32) < 0x20 || ch as u32 == 0x7f) {
        return Err(String::from("control characters are not allowed in a path"));
    }
    let mut text = raw.to_string();
    let lower = text.to_ascii_lowercase();
    if lower.starts_with(r"\\.\") || lower.starts_with(r"\\?\globalroot") {
        return Err(String::from("raw device and GlobalRoot paths are refused"));
    }
    if lower.starts_with(r"\\?\unc\") {
        return Err(String::from("UNC paths are refused"));
    }
    if text.starts_with(r"\\?\") {
        let rest = text[4..].to_string();
        let rest_lower = rest.to_ascii_lowercase();
        if rest_lower.starts_with("unc\\") || rest_lower.starts_with("globalroot") {
            return Err(String::from("UNC and GlobalRoot paths are refused"));
        }
        if !has_drive_prefix(&rest) {
            return Err(String::from("a verbatim path must name a drive"));
        }
        text = rest;
    } else if text.starts_with("\\\\") {
        return Err(String::from("UNC paths are refused"));
    }
    if text.starts_with('\\') && !text.starts_with("\\\\") {
        return Err(String::from("a rooted path without a drive is refused"));
    }
    if has_drive_prefix(&text) {
        let bytes = text.as_bytes();
        if bytes.len() == 2 || (bytes[2] != b'\\' && bytes[2] != b'/') {
            return Err(String::from("drive-relative paths are refused"));
        }
        if !cfg!(target_os = "windows") {
            return Err(String::from("Windows drive paths require Windows"));
        }
    }
    if cfg!(target_os = "windows") && text.starts_with('/') {
        return Err(String::from("a rooted path without a drive is refused"));
    }
    let components: Vec<&str> = text.split(|ch| ch == '/' || ch == '\\').collect();
    for (index, component) in components.iter().enumerate() {
        if component.is_empty() || *component == "." {
            continue;
        }
        if *component == ".." {
            return Err(String::from("dot-dot parent traversal components are refused"));
        }
        let drive = index == 0 && has_drive_prefix(component);
        if !drive && component.contains(':') {
            return Err(String::from("alternate data streams are refused"));
        }
        if component.ends_with(' ') || component.ends_with('.') {
            return Err(String::from("trailing dots and spaces are refused"));
        }
        let stem = component.split('.').next().unwrap_or("").trim_end_matches(|ch| ch == ' ' || ch == '.');
        if is_reserved_name(stem) {
            return Err(String::from("a Windows reserved device name is refused"));
        }
    }
    let separator = std::path::MAIN_SEPARATOR.to_string();
    let normalized = text.replace('/', &separator).replace('\\', &separator);
    let absolute = Path::new(&normalized).is_absolute() || (cfg!(target_os = "windows") && has_drive_prefix(&normalized));
    Ok(NormalizedInput { text: normalized, absolute })
}

fn has_drive_prefix(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn is_reserved_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    if matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL") {
        return true;
    }
    for family in ["COM", "LPT"] {
        if upper.len() == 4 && upper.starts_with(family) {
            if let Some(last) = upper.as_bytes().get(3) {
                if (b'1'..=b'9').contains(last) {
                    return true;
                }
            }
        }
    }
    false
}

fn validate_single_segment(raw: &str, extension: Option<&str>) -> Result<(), String> {
    if raw.is_empty() || raw.contains('/') || raw.contains('\\') || raw.contains(':') {
        return Err(String::from("only one plain file name is allowed in this scope"));
    }
    normalize_input(raw)?;
    if let Some(wanted) = extension {
        let actual = Path::new(raw).extension().and_then(|value| value.to_str()).unwrap_or("");
        if !actual.eq_ignore_ascii_case(wanted) {
            return Err(String::from("the file extension is not allowed in this scope"));
        }
    }
    Ok(())
}

impl PathGate {
    fn check_scope_shape(&self, raw: &str, input: &NormalizedInput) -> Result<(), String> {
        match self.scope {
            Scope::Themes => validate_single_segment(raw, Some("css")),
            Scope::Staged if !input.absolute => validate_single_segment(raw, None),
            Scope::Model => {
                let actual = Path::new(&input.text).extension().and_then(|value| value.to_str()).unwrap_or("");
                if !actual.eq_ignore_ascii_case("gguf") {
                    return Err(String::from("only a .gguf model file is allowed in this scope"));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn check_protected(&self, path: &Path, mode: AccessMode, root: &Path) -> Result<(), String> {
        if is_global_security_path(path) {
            return Err(String::from("a host security data file is refused"));
        }
        if self.scope == Scope::Workspace && paths_contained(root, path) {
            let root_parts = path_key(root);
            let candidate_parts = path_key(path);
            if candidate_parts.len() > root_parts.len() {
                for component in &candidate_parts[root_parts.len()..] {
                    if matches_mode(mode, [AccessMode::Write, AccessMode::Delete])
                        && (component.eq_ignore_ascii_case(".unstrata") || component.eq_ignore_ascii_case(".git"))
                    {
                        return Err(String::from("host state and version-control metadata cannot be modified"));
                    }
                }
            }
        }
        if let Some(data_dir) = self.data_dir.as_deref() {
            if paths_contained(data_dir, path) {
                check_data_runtime_file(path, mode)?;
                if self.scope == Scope::Workspace && path_keys_equal(data_dir, root) {
                    return Err(String::from("the data directory cannot be used as a workspace scope"));
                }
            }
        }
        if forbidden_system_path(path) {
            return Err(String::from("an operating-system or credential directory is refused"));
        }
        Ok(())
    }
}

fn matches_mode(mode: AccessMode, wanted: impl IntoIterator<Item = AccessMode>) -> bool {
    wanted.into_iter().any(|item| item == mode)
}

fn is_global_security_path(path: &Path) -> bool {
    for component in path.components() {
        let Component::Normal(name) = component else { continue };
        let Some(name) = name.to_str() else { continue };
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".dpapi")
            || lower == ".unstrata.lock"
            || lower == "modules-state.json"
            || lower.starts_with("boot_token")
            || matches!(lower.as_str(), "provider_keys.dpapi" | "provider_keys.json" | "provider_keys.enc" | "provider_keys.bin")
        {
            return true;
        }
    }
    false
}

fn check_data_runtime_file(path: &Path, _mode: AccessMode) -> Result<(), String> {
    let Some(name) = path.file_name().and_then(|value| value.to_str()) else { return Ok(()) };
    let lower = name.to_ascii_lowercase();
    if lower == "provider_keys.rs" {
        return Ok(());
    }
    if lower == "unstratad.log" || (lower.starts_with("modules-state.") && lower.ends_with(".tmp")) {
        return Err(String::from("the host runtime log or in-flight registry file is refused"));
    }
    let secret = lower.contains("lock")
        || lower.contains("token")
        || lower.contains("key")
        || lower.contains("registry")
        || lower.ends_with(".dpapi")
        || lower.ends_with(".enc")
        || lower.ends_with(".bin");
    if secret {
        return Err(String::from("a host runtime secret or registry file is refused"));
    }
    Ok(())
}

fn forbidden_system_path(path: &Path) -> bool {
    let mut protected = Vec::new();
    for name in ["SystemRoot", "windir"] {
        if let Ok(value) = std::env::var(name) {
            if !value.trim().is_empty() {
                protected.push(PathBuf::from(value));
            }
        }
    }
    if protected.is_empty() {
        protected.push(PathBuf::from(r"C:\Windows"));
    }
    for name in ["ProgramW6432", "ProgramFiles", "ProgramFiles(x86)", "ProgramData"] {
        if let Ok(value) = std::env::var(name) {
            if !value.trim().is_empty() {
                protected.push(PathBuf::from(value));
            }
        }
    }
    if protected.iter().any(|dir| paths_contained(dir, path)) {
        return true;
    }
    for component in path.components() {
        let Component::Normal(name) = component else { continue };
        let lower = name.to_string_lossy().to_ascii_lowercase();
        if matches!(lower.as_str(), "system32" | ".ssh" | ".aws" | ".gnupg" | ".kube") {
            return true;
        }
    }
    false
}

fn canonical_directory(root: &Path) -> Result<PathBuf, String> {
    let real = match std::fs::canonicalize(root) {
        Ok(real) => normalize_canonical_path(&real)?,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            let (ancestor, tail) = deepest_existing_ancestor(root)?;
            let mut resolved = std::fs::canonicalize(&ancestor)
                .map_err(|ancestor_err| format!("the scope root ancestor cannot be canonicalized: {ancestor_err}"))?;
            resolved = normalize_canonical_path(&resolved)?;
            for name in tail.iter().rev() {
                resolved.push(name);
            }
            normalize_canonical_path(&resolved)?
        }
        Err(err) => return Err(format!("the scope root cannot be canonicalized: {err}")),
    };
    if real.exists() && !real.is_dir() {
        return Err(String::from("the scope root is not a directory"));
    }
    let volume = volume_root(&real);
    inspect_chain(&real, &volume, true)?;
    Ok(real)
}

fn normalize_canonical_path(path: &Path) -> Result<PathBuf, String> {
    let text = path.to_string_lossy().to_string();
    let lower = text.to_ascii_lowercase();
    if lower.starts_with(r"\\.\") || lower.starts_with(r"\\?\globalroot") || lower.starts_with(r"\\?\unc\") {
        return Err(String::from("a device, UNC or GlobalRoot canonical path is refused"));
    }
    if text.starts_with("\\\\") && !text.starts_with(r"\\?\") {
        return Err(String::from("a UNC canonical path is refused"));
    }
    if let Some(rest) = text.strip_prefix(r"\\?\") {
        if !has_drive_prefix(rest) {
            return Err(String::from("a verbatim canonical path must name a drive"));
        }
    }
    Ok(path.to_path_buf())
}

fn path_key(path: &Path) -> Vec<String> {
    let Ok(normalized) = normalize_canonical_path(path) else { return Vec::new() };
    let mut text = normalized.to_string_lossy().to_string();
    if let Some(rest) = text.strip_prefix(r"\\?\") {
        text = rest.to_string();
    }
    let windows = cfg!(target_os = "windows");
    let mut parts = Vec::new();
    if text.starts_with('/') || text.starts_with('\\') {
        parts.push(if windows { String::from("\\") } else { String::from("/") });
    }
    for part in text.split(|ch| ch == '/' || ch == '\\') {
        if part.is_empty() || part == "." {
            continue;
        }
        let part = if windows { part.to_ascii_lowercase() } else { part.to_string() };
        parts.push(part);
    }
    parts
}

fn path_keys_equal(left: &Path, right: &Path) -> bool {
    let left = path_key(left);
    let right = path_key(right);
    !left.is_empty() && left == right
}

pub fn paths_contained(root: &Path, candidate: &Path) -> bool {
    let root = path_key(root);
    let candidate = path_key(candidate);
    !root.is_empty() && candidate.len() >= root.len() && candidate[..root.len()] == root[..]
}

fn path_key_suffix(root: &Path, candidate: &Path) -> Option<Vec<String>> {
    let root = path_key(root);
    let candidate = path_key(candidate);
    if root.is_empty() || candidate.len() < root.len() || candidate[..root.len()] != root[..] {
        return None;
    }
    Some(candidate[root.len()..].to_vec())
}

fn volume_root(path: &Path) -> PathBuf {
    let mut root = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => root.push(component.as_os_str()),
            _ => break,
        }
    }
    if root.as_os_str().is_empty() {
        PathBuf::from(std::path::MAIN_SEPARATOR.to_string())
    } else {
        root
    }
}

fn is_volume_root(path: &Path) -> bool {
    let parts = path_key(path);
    parts.len() == 1 && (parts[0].ends_with(':') || parts[0] == "/" || parts[0] == "\\")
}

#[cfg(target_os = "windows")]
mod windows_reparse {
    use super::Path;
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;

    const OPEN_EXISTING: u32 = 3;
    const SHARE_ALL: u32 = 0x0000_0007;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_ATTRIBUTE_TAG_INFO: u32 = 9;
    const IO_REPARSE_TAG_CLOUD: u32 = 0x9000_001A;
    const IO_REPARSE_TAG_CLOUD_FILTER: u32 = 0x9000_001B;
    const IO_REPARSE_TAG_CLOUD_PLACEHOLDER: u32 = 0x9000_001C;

    #[repr(C)]
    struct AttributeTagInfo {
        attributes: u32,
        reparse_tag: u32,
    }
    const _: () = assert!(std::mem::size_of::<AttributeTagInfo>() == 8);

    extern "system" {
        fn GetFileInformationByHandleEx(
            handle: *mut c_void,
            info_class: u32,
            info: *mut c_void,
            buffer_size: u32,
        ) -> i32;
    }

    struct OwnedHandle(*mut c_void);

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 as isize != -1 {
                unsafe {
                    crate::win_ffi::CloseHandle(self.0);
                }
            }
        }
    }

    pub fn tag(path: &Path) -> Result<Option<u32>, String> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let handle = unsafe {
            crate::win_ffi::CreateFileW(
                wide.as_ptr(),
                0,
                SHARE_ALL,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS,
                std::ptr::null_mut(),
            )
        };
        if handle.is_null() || handle as isize == -1 {
            return Err(String::from("the reparse point could not be opened for tag inspection"));
        }
        let _guard = OwnedHandle(handle);
        let mut info: AttributeTagInfo = unsafe { std::mem::zeroed() };
        let ok = unsafe {
            GetFileInformationByHandleEx(
                handle,
                FILE_ATTRIBUTE_TAG_INFO,
                &mut info as *mut AttributeTagInfo as *mut c_void,
                std::mem::size_of::<AttributeTagInfo>() as u32,
            )
        };
        if ok == 0 {
            return Err(String::from("the reparse point tag could not be read; the path is refused"));
        }
        Ok(Some(info.reparse_tag))
    }

    pub fn is_cloud(tag: Option<u32>) -> bool {
        tag == Some(IO_REPARSE_TAG_CLOUD)
            || tag == Some(IO_REPARSE_TAG_CLOUD_FILTER)
            || tag == Some(IO_REPARSE_TAG_CLOUD_PLACEHOLDER)
    }
}

#[cfg(not(target_os = "windows"))]
mod windows_reparse {
    use super::Path;

    pub fn tag(_path: &Path) -> Result<Option<u32>, String> {
        Ok(None)
    }

    pub fn is_cloud(_tag: Option<u32>) -> bool {
        false
    }
}

fn inspect_chain(path: &Path, containment_root: &Path, allow_missing: bool) -> Result<(), String> {
    let mut current = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => {
                current.push(component.as_os_str());
                continue;
            }
            Component::CurDir => {}
            Component::ParentDir => return Err(String::from("a parent component reached the reparse walk")),
            Component::Normal(name) => current.push(name),
        }
        if current.as_os_str().is_empty() {
            continue;
        }
        match std::fs::symlink_metadata(&current) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || has_reparse_attribute(&meta) || crate::win::is_reparse_point(&current) {
                    let tag = windows_reparse::tag(&current)?;
                    if windows_reparse::is_cloud(tag) && paths_contained(containment_root, &current) {
                        continue;
                    }
                    let target = std::fs::canonicalize(&current)
                        .map_err(|err| format!("a reparse point cannot be resolved safely: {err}"))?;
                    let target = normalize_canonical_path(&target)?;
                    if !paths_contained(containment_root, &target) {
                        return Err(String::from("a symlink or junction escapes the allowed root"));
                    }
                }
            }
            Err(err) if allow_missing && err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(format!("a path component could not be inspected: {err}")),
        }
    }
    Ok(())
}

#[cfg(target_os = "windows")]
fn has_reparse_attribute(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(not(target_os = "windows"))]
fn has_reparse_attribute(_meta: &std::fs::Metadata) -> bool {
    false
}

fn resolve_candidate(candidate: &Path, root: &Path, external: bool, must_exist: bool) -> Result<PathBuf, String> {
    match std::fs::symlink_metadata(candidate) {
        Ok(_) => {
            let real = std::fs::canonicalize(candidate).map_err(|err| format!("the target cannot be canonicalized: {err}"))?;
            let real = normalize_canonical_path(&real)?;
            let containment = if external { volume_root(candidate) } else { root.to_path_buf() };
            inspect_chain(candidate, &containment, false)?;
            if !paths_contained(&containment, &real) {
                return Err(String::from("the canonical target escapes the allowed root"));
            }
            Ok(real)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound && !must_exist => {
            let (ancestor, tail) = deepest_existing_ancestor(candidate)?;
            let ancestor_real = std::fs::canonicalize(&ancestor).map_err(|err| format!("the existing ancestor cannot be canonicalized: {err}"))?;
            let ancestor_real = normalize_canonical_path(&ancestor_real)?;
            let containment = if external { volume_root(candidate) } else { root.to_path_buf() };
            inspect_chain(&ancestor, &containment, false)?;
            let mut resolved = ancestor_real;
            for name in tail.iter().rev() {
                resolved.push(name);
            }
            let resolved = normalize_canonical_path(&resolved)?;
            if !paths_contained(&containment, &resolved) {
                return Err(String::from("a new target escapes the allowed root"));
            }
            inspect_chain(&resolved, &containment, true)?;
            Ok(resolved)
        }
        Err(err) => Err(format!("the target cannot be inspected: {err}")),
    }
}

fn deepest_existing_ancestor(path: &Path) -> Result<(PathBuf, Vec<OsString>), String> {
    let mut ancestor = path.to_path_buf();
    let mut tail = Vec::new();
    loop {
        match std::fs::symlink_metadata(&ancestor) {
            Ok(_) => return Ok((ancestor, tail)),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let name = ancestor.file_name().ok_or_else(|| String::from("the path has no existing ancestor"))?;
                tail.push(name.to_os_string());
                ancestor = ancestor.parent().ok_or_else(|| String::from("the path has no existing ancestor"))?.to_path_buf();
            }
            Err(err) => return Err(format!("an ancestor cannot be inspected: {err}")),
        }
    }
}

fn check_target_type(path: &Path, mode: AccessMode, must_exist: bool) -> Result<(), String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            match mode {
                AccessMode::List if !meta.is_dir() => Err(String::from("a directory listing needs a directory")),
                AccessMode::List => Ok(()),
                _ if !meta.is_file() => Err(String::from("a file operation needs a regular file")),
                _ => Ok(()),
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound && !must_exist => Ok(()),
        Err(err) => Err(format!("the resolved target cannot be inspected: {err}")),
    }
}

pub fn validate_shape(raw: &str) -> Result<(), String> {
    if raw.is_empty() {
        return Ok(());
    }
    normalize_input(raw).map(|_| ())
}

pub fn validate_workspace_root(raw: &str, data_dir: Option<&Path>) -> Result<PathBuf, String> {
    if raw.is_empty() {
        return Err(String::from("the workspace root must not be empty"));
    }
    let input = normalize_input(raw)?;
    if !input.absolute {
        return Err(String::from("the workspace root must be absolute"));
    }
    if !Path::new(&input.text).is_dir() {
        return Err(format!("the workspace root {raw} is missing; a folder that exists on this disk is required"));
    }
    let mut gate = PathGate::new(Path::new(&input.text), Scope::Workspace);
    if let Some(data_dir) = data_dir {
        gate = gate.with_data_dir(data_dir);
    }
    let chosen = gate.resolve(raw, AccessMode::List)?;
    if is_volume_root(&chosen) {
        return Err(String::from("a drive root cannot be a workspace"));
    }
    if let Some(data_dir) = data_dir {
        if path_keys_equal(data_dir, &chosen) {
            return Err(String::from("the data directory cannot be a workspace"));
        }
    }
    Ok(chosen)
}

pub fn validate_tools_cwd(root: &Path, cwd: Option<&str>, allow_any: bool, data_dir: Option<&Path>) -> Result<PathBuf, String> {
    let mut gate = PathGate::new(root, Scope::Workspace).allow_external(allow_any);
    if let Some(data_dir) = data_dir {
        gate = gate.with_data_dir(data_dir);
    }
    let root_real = gate.canonical_root()?;
    let default_raw = root_real.to_string_lossy().to_string();
    let raw = match cwd {
        Some(value) if !value.is_empty() => value,
        _ => default_raw.as_str(),
    };
    let chosen = gate.resolve(raw, AccessMode::List)?;
    if is_volume_root(&chosen) {
        return Err(String::from("a drive root cannot be a tool working directory"));
    }
    if let Some(data_dir) = data_dir {
        if paths_contained(data_dir, &chosen) {
            return Err(String::from("the data directory cannot be a tool working directory"));
        }
    }
    Ok(chosen)
}

pub fn path_has_reparse_point(path: &Path, allow_missing: bool) -> bool {
    fn walk(path: &Path, current: &mut PathBuf, allow_missing: bool) -> bool {
        for component in path.components() {
            match component {
                Component::Prefix(_) | Component::RootDir => {
                    current.push(component.as_os_str());
                    continue;
                }
                Component::CurDir => {}
                Component::ParentDir => return true,
                Component::Normal(name) => current.push(name),
            }
            if current.as_os_str().is_empty() {
                continue;
            }
            match std::fs::symlink_metadata(&current) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() || has_reparse_attribute(&meta) || crate::win::is_reparse_point(&current) {
                        return true;
                    }
                }
                Err(err) if allow_missing && err.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => return true,
            }
        }
        false
    }
    walk(path, &mut PathBuf::new(), allow_missing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            let serial = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!("unstrata-path-gate-{tag}-{}-{serial}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).expect("scratch root");
            Scratch(root)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn file(path: &Path) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("parent");
        }
        std::fs::write(path, b"fixture").expect("fixture");
    }

    fn text(path: &Path) -> String {
        path.to_string_lossy().to_string()
    }

    #[test]
    fn workspace_reads_writes_and_new_nested_targets_are_supported() {
        let scratch = Scratch::new("workspace");
        let root = scratch.path().join("root");
        let data = scratch.path().join("data");
        std::fs::create_dir_all(&root).expect("root");
        std::fs::create_dir_all(&data).expect("data");
        file(&root.join("existing.txt"));
        let gate = PathGate::new(&root, Scope::Workspace).with_data_dir(&data);
        assert!(gate.resolve("existing.txt", AccessMode::Read).is_ok());
        assert!(gate.resolve("nested/deep/new.txt", AccessMode::Write).is_ok());
        assert!(gate.resolve(&text(&root.join("absolute.txt")), AccessMode::Write).is_ok());
        #[cfg(target_os = "windows")]
        {
            let verbatim = format!(r"\\?\{}", root.join("existing.txt").display());
            assert!(gate.resolve(&verbatim, AccessMode::Read).is_ok());
        }
    }

    #[test]
    fn prefix_collision_traversal_and_root_writes_are_denied() {
        let scratch = Scratch::new("containment");
        let root = scratch.path().join("root");
        let evil = scratch.path().join("root_evil");
        std::fs::create_dir_all(&root).expect("root");
        std::fs::create_dir_all(&evil).expect("evil");
        file(&evil.join("secret.txt"));
        let gate = PathGate::new(&root, Scope::Workspace);
        assert!(gate.resolve(&text(&evil.join("secret.txt")), AccessMode::Read).is_err());
        for raw in ["../outside.txt", "sub/../../outside.txt", "sub\\..\\outside.txt"] {
            assert!(gate.resolve(raw, AccessMode::Read).is_err(), "{raw}");
        }
        for raw in [".", "", &text(&root)] {
            assert!(gate.resolve(raw, AccessMode::Write).is_err(), "{raw}");
            assert!(gate.resolve(raw, AccessMode::Delete).is_err(), "{raw}");
        }
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_device_stream_and_reserved_name_attacks_are_denied() {
        let scratch = Scratch::new("windows-shapes");
        let gate = PathGate::new(scratch.path(), Scope::Workspace);
        for raw in [
            "C:foo.txt",
            "\\foo.txt",
            "notes.txt:hidden",
            "a.txt::$DATA",
            "CON",
            "CON .txt",
            "nul.md",
            "sub/COM1",
            "file.",
            "dir ",
            r"\\.\C:\Windows",
            r"\\server\share\a",
            r"\\?\GlobalRoot\Device\Harddisk0",
            r"\\?\UNC\server\share\a",
        ] {
            assert!(gate.resolve(raw, AccessMode::Write).is_err(), "{raw}");
        }
        assert!(validate_shape(r"C:\Release\src\main.rs").is_ok());
    }

    #[test]
    fn protected_names_are_case_insensitive_and_source_keys_are_allowed() {
        let scratch = Scratch::new("protected");
        let root = scratch.path().join("root");
        let data = scratch.path().join("data");
        std::fs::create_dir_all(&root).expect("root");
        std::fs::create_dir_all(&data).expect("data");
        file(&root.join(".unstrata/spec.md"));
        file(&root.join(".GIT/Hooks/pre-commit"));
        file(&root.join("provider_keys.dpapi"));
        file(&root.join(".unstrata.lock"));
        file(&root.join("Modules-State.json"));
        file(&root.join("boot_token.txt"));
        file(&root.join("src/provider_keys.rs"));
        file(&data.join("unstratad.log"));
        file(&data.join("session-token.json"));
        file(&data.join("registry.json"));
        let gate = PathGate::new(&root, Scope::Workspace).with_data_dir(&data);
        assert!(gate.resolve(".UnStRaTa/PLAN.JSON", AccessMode::Write).is_err());
        assert!(gate.resolve(".UnStRaTa/PLAN.JSON", AccessMode::Delete).is_err());
        assert!(gate.resolve(".unstrata/spec.md", AccessMode::Read).is_ok());
        assert!(gate.resolve(".GIT/Hooks/pre-commit", AccessMode::Write).is_err());
        assert!(gate.resolve(".GIT/Hooks/pre-commit", AccessMode::Delete).is_err());
        for raw in ["provider_keys.dpapi", ".unstrata.lock", "Modules-State.json", "modules-state.json", "boot_token.txt"] {
            for mode in [AccessMode::Read, AccessMode::Write, AccessMode::Delete, AccessMode::List] {
                assert!(gate.resolve(raw, mode).is_err(), "{raw} {mode:?}");
            }
        }
        let data_gate = PathGate::new(&data, Scope::Data).with_data_dir(&data);
        assert!(data_gate.resolve(&text(&data.join("unstratad.log")), AccessMode::Read).is_err());
        assert!(data_gate.resolve(&text(&data.join("unstratad.log")), AccessMode::Write).is_err());
        let in_flight = text(&data.join("modules-state.json.123.4.tmp"));
        assert!(data_gate.resolve(&in_flight, AccessMode::Read).is_err());
        let token = text(&data.join("session-token.json"));
        let registry = text(&data.join("registry.json"));
        for raw in [token.as_str(), registry.as_str()] {
            for mode in [AccessMode::Read, AccessMode::Write, AccessMode::Delete, AccessMode::List] {
                assert!(data_gate.resolve(raw, mode).is_err(), "{raw} {mode:?}");
            }
        }
        assert!(gate.resolve("src/provider_keys.rs", AccessMode::Read).is_ok());
    }

    #[test]
    fn multi_path_operations_validate_both_sides() {
        let scratch = Scratch::new("pair");
        let root = scratch.path().join("root");
        std::fs::create_dir_all(&root).expect("root");
        file(&root.join("a.txt"));
        file(&root.join("provider_keys.dpapi"));
        let gate = PathGate::new(&root, Scope::Workspace);
        assert!(gate.resolve_pair("a.txt", ".unstrata/plan.json", AccessMode::Delete).is_err());
        assert!(gate.resolve_pair("provider_keys.dpapi", "out.txt", AccessMode::Read).is_err());
        assert!(gate.resolve_pair("a.txt", "b.txt", AccessMode::Delete).is_ok());
    }

    #[test]
    fn tools_cwd_rejects_system_data_and_traversal_scopes() {
        let scratch = Scratch::new("cwd");
        let root = scratch.path().join("root");
        let data = scratch.path().join("data");
        std::fs::create_dir_all(root.join("src")).expect("src");
        std::fs::create_dir_all(&data).expect("data");
        assert!(crate::path_gate::validate_tools_cwd(&root, Some("src"), false, Some(&data)).is_ok());
        assert!(crate::path_gate::validate_tools_cwd(&root, Some("..\\outside"), false, Some(&data)).is_err());
        assert!(crate::path_gate::validate_tools_cwd(&root, Some(&text(&data)), false, Some(&data)).is_err());
        #[cfg(target_os = "windows")]
        {
            assert!(crate::path_gate::validate_tools_cwd(&root, Some("C:\\"), false, Some(&data)).is_err());
            assert!(crate::path_gate::validate_tools_cwd(&root, Some("C:\\Windows\\System32"), true, Some(&data)).is_err());
        }
    }

    #[test]
    fn attachment_audio_and_model_scopes_keep_their_exceptions() {
        let scratch = Scratch::new("readers");
        let exe = scratch.path().join("Release");
        let data = scratch.path().join("data");
        let outside = scratch.path().join("outside");
        std::fs::create_dir_all(&exe).expect("exe");
        std::fs::create_dir_all(&data).expect("data");
        std::fs::create_dir_all(&outside).expect("outside");
        file(&outside.join("user.txt"));
        file(&outside.join("recording.wav"));
        file(&outside.join("model.gguf"));
        file(&outside.join("provider_keys.dpapi"));
        let attachment = PathGate::new(&exe, Scope::Attachment).with_data_dir(&data);
        assert!(attachment.resolve(&text(&outside.join("user.txt")), AccessMode::Read).is_ok());
        assert!(attachment.resolve(&text(&outside.join("provider_keys.dpapi")), AccessMode::Read).is_err());
        assert!(attachment.resolve(&text(&outside.join(".unstrata.lock")), AccessMode::Read).is_err());
        assert!(attachment.resolve(r"\\.\C:\Windows", AccessMode::Read).is_err());
        assert!(attachment.resolve("notes.txt:hidden", AccessMode::Read).is_err());
        let audio = PathGate::new(&exe, Scope::Audio).with_data_dir(&data);
        assert!(audio.resolve(&text(&outside.join("recording.wav")), AccessMode::Read).is_ok());
        assert!(audio.resolve(&text(&outside.join("provider_keys.dpapi")), AccessMode::Read).is_err());
        let models = exe.join("models");
        std::fs::create_dir_all(&models).expect("models");
        file(&models.join("model.gguf"));
        let model = PathGate::new(&models, Scope::Model).with_data_dir(&data);
        assert!(model.resolve("model.gguf", AccessMode::Read).is_ok());
        assert!(model.resolve(&text(&outside.join("model.gguf")), AccessMode::Read).is_err());
        assert!(model.resolve(&text(&outside.join("user.txt")), AccessMode::Read).is_err());
    }

    #[test]
    fn scoped_theme_staged_and_vault_validators_reject_escapes() {
        let scratch = Scratch::new("scopes");
        let themes = scratch.path().join("themes");
        let staged = scratch.path().join("staged");
        let data = scratch.path().join("data");
        let vault = data.join("vault");
        std::fs::create_dir_all(&themes).expect("themes");
        std::fs::create_dir_all(&staged).expect("staged");
        std::fs::create_dir_all(&data).expect("data");
        let theme_gate = PathGate::new(&themes, Scope::Themes);
        assert!(theme_gate.resolve("dark.css", AccessMode::Write).is_ok());
        assert!(theme_gate.resolve("DARK.CSS", AccessMode::Write).is_ok());
        assert!(theme_gate.resolve("../x.css", AccessMode::Write).is_err());
        assert!(theme_gate.resolve("evil.js", AccessMode::Write).is_err());
        let staged_gate = PathGate::new(&staged, Scope::Staged);
        assert!(staged_gate.resolve("file.txt", AccessMode::Write).is_ok());
        assert!(staged_gate.resolve("../escape.txt", AccessMode::Write).is_err());
        assert!(staged_gate.resolve(&text(&scratch.path().join("escape.txt")), AccessMode::Read).is_err());
        let vault_gate = PathGate::new(&vault, Scope::Vault).with_data_dir(&data);
        assert!(vault_gate.resolve_vault("notes", "note", AccessMode::Write).is_ok());
        assert!(vault_gate.resolve_vault("../escape", "note", AccessMode::Read).is_err());
        assert!(vault_gate.resolve_vault("notes", "../note", AccessMode::Read).is_err());
    }

    #[test]
    fn escaping_and_dangling_symlinks_are_denied_without_a_shell() {
        let scratch = Scratch::new("symlink");
        let root = scratch.path().join("root");
        let outside = scratch.path().join("outside");
        std::fs::create_dir_all(&root).expect("root");
        std::fs::create_dir_all(&outside).expect("outside");
        file(&outside.join("secret.txt"));
        let link = root.join("link");
        let dangling = root.join("dangling");
        #[cfg(target_os = "windows")]
        let created = std::os::windows::fs::symlink_dir(&outside, &link)
            .and_then(|_| std::os::windows::fs::symlink_file(root.join("missing-target"), &dangling));
        #[cfg(not(target_os = "windows"))]
        let created = std::os::unix::fs::symlink(&outside, &link)
            .and_then(|_| std::os::unix::fs::symlink(root.join("missing-target"), &dangling));
        if let Err(err) = created {
            if err.raw_os_error() == Some(1314) {
                eprintln!("symlink creation skipped: Windows privilege 1314");
                file(&root.join("plain.txt"));
                assert!(!path_has_reparse_point(&root.join("plain.txt"), false));
                assert!(!path_has_reparse_point(&root.join("missing.txt"), true));
                assert!(path_has_reparse_point(&root.join(".."), false));
                assert!(validate_shape("link/../escape").is_err());
                return;
            }
            panic!("symlink creation failed: {err}");
        }
        let gate = PathGate::new(&root, Scope::Workspace);
        assert!(gate.resolve("link/new.txt", AccessMode::Write).is_err());
        assert!(gate.resolve("dangling/new.txt", AccessMode::Write).is_err());
        assert!(path_has_reparse_point(&link, false));
    }

    #[test]
    fn engine_weight_http_fallback_is_confined_to_model_roots() {
        let scratch = Scratch::new("engine-weight");
        let exe = scratch.path().join("Release");
        let data = scratch.path().join("data");
        let models = exe.join("models");
        let outside = scratch.path().join("outside");
        std::fs::create_dir_all(&models).expect("models");
        std::fs::create_dir_all(&outside).expect("outside");
        file(&models.join("inside.gguf"));
        file(&outside.join("outside.gguf"));
        file(&outside.join("provider_keys.dpapi"));
        let state = crate::AppState::new(exe, data);
        assert!(crate::api::resolve_engine_weights(&state, &text(&models.join("inside.gguf"))).is_some());
        assert!(crate::api::resolve_engine_weights(&state, &text(&outside.join("outside.gguf"))).is_none());
        assert!(crate::api::resolve_engine_weights(&state, &text(&outside.join("provider_keys.dpapi"))).is_none());
    }

    #[test]
    fn plan_mode_allowlist_and_schema_order_are_strict() {
        for allowed in ["read_slice", "fast_search", "web_search", "compute_verify"] {
            assert!(crate::api::tools::is_tool_allowed_in_plan_mode(allowed));
        }
        for denied in ["write_file", "multi_edit", "execute_command", "vault_write", "synthetic_unknown", "edit_file", "bash", "shell", " MULTI_EDIT ", "mcp.demo", "modular:demo"] {
            assert!(!crate::api::tools::is_tool_allowed_in_plan_mode(denied));
        }
        assert!(crate::api::tools::is_tool_allowed_in_plan_mode("read_file"));
        assert!(crate::api::tools::is_tool_allowed_in_plan_mode(" READ_SLICE "));
        assert_eq!(
            crate::api::tools::plan_mode_request_tool("POST", "/api/mcp/servers/probe", br#"{"id":"demo"}"#).as_deref(),
            Some("mcp.*")
        );
        assert!(crate::api::tools::plan_mode_request_tool("POST", "/api/tools/modular/toggle", br#"{"id":"demo"}"#).is_some());
        let ai_vault = crate::api::tools::plan_mode_request_tool("POST", "/api/vault/write", br#"{"tool":"vault_write"}"#)
            .expect("AI vault mutation is mapped");
        assert!(!crate::api::tools::is_tool_allowed_in_plan_mode(&ai_vault));
        assert!(crate::api::tools::plan_mode_request_tool(
            "POST",
            "/api/vault/write",
            br#"{"category":"notes","name":"note","body":"human edit"}"#,
        )
        .is_none(), "human vault clicks are not AI tool calls");
        let mut object = serde_json::Map::new();
        object.insert(
            String::from("tools"),
            serde_json::Value::Array(vec![
                serde_json::json!({"function":{"name":"write_file"}}),
                serde_json::json!({"function":{"name":"web_search"}}),
                serde_json::json!({"function":{"name":"read_slice"}}),
            ]),
        );
        crate::api::tools::prune_plan_mode_tools(&mut object);
        let names: Vec<String> = object["tools"]
            .as_array()
            .expect("tools")
            .iter()
            .map(|entry| entry["function"]["name"].as_str().unwrap_or("").to_string())
            .collect();
        assert_eq!(names, vec![String::from("read_slice"), String::from("web_search")]);
    }
}
