//! Themes: a folder of files, one JSON document per theme, in the schema this build defines.
//!
//! A theme lives in `ui/themes/<id>.json`. It names itself (`id`, `name`), says which scheme it
//! belongs to (`base`: dark or light), says whether this release owns it (`readonly`), and carries
//! three blocks: the flat colour set (`colors`), the glass layer (`glass`) and the ambient layer
//! (`ambient`, whose `gradients` hold up to eight stops). Every optional field and every optional
//! block has a default, so a partial file still reads; a file whose values are outside the ranges
//! this window can paint is skipped rather than half-applied, because a half-painted canvas is
//! worse than a theme nobody is offered.
//!
//! The id is the file name, so a folder entry whose declared id does not match its own stem is not
//! a theme. The three ids this release ships are reserved: no request may overwrite or delete them.
//!
//! The chosen id is stored on the host in the same preference file as the typefaces (./prefs.rs),
//! so the scheme survives a wiped browser cache and a second profile. If that file no longer exists
//! on disk, the choice falls back to `amoled-black` rather than naming a theme nobody ships.
//!
//! Every function here takes the folder it works on (`themes_dir: &Path`) instead of reaching for
//! the exe's own path, so the whole module can be exercised against a folder in the temp dir.

use super::prefs;
use super::{ok, Reply};
use crate::AppState;
use hyper::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::json;
use serde_json::Value;
use std::path::Path;
use std::path::PathBuf;

/// The ids this release ships. A request may neither overwrite nor delete a theme carrying one.
pub const RESERVED_IDS: [&str; 3] = ["amoled-black", "amoled-white", "espresso"];

/// Windows reserves these names in every folder, so a theme file named one of them cannot be
/// created or removed here even when the folder does not hold it.
const DOS_NAMES: [&str; 22] = [
    "con",
    "prn",
    "aux",
    "nul",
    "com1",
    "com2",
    "com3",
    "com4",
    "com5",
    "com6",
    "com7",
    "com8",
    "com9",
    "lpt1",
    "lpt2",
    "lpt3",
    "lpt4",
    "lpt5",
    "lpt6",
    "lpt7",
    "lpt8",
    "lpt9",
];

/// The longest id this door accepts, and the shortest. An id is also the file name, so both bounds
/// keep the folder readable.
const ID_MIN: usize = 1;
const ID_MAX: usize = 64;

/// The longest display name a switcher can paint in one row.
const NAME_MAX: usize = 80;

/// How many gradient stops the ambient layer can hold. More than this is a canvas this window
/// would composite without a plan for it.
const MAX_GRADIENTS: usize = 8;

/// The scheme a theme belongs to. A theme declares one; nothing else is a scheme.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Base {
    Dark,
    Light,
}

impl Default for Base {
    fn default() -> Self {
        Base::Dark
    }
}

/// How the ambient layer moves. `solid` paints no gradient at all, `static` paints the stops without
/// animating them, `live` drifts them on `speed_sec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AmbientMode {
    Solid,
    Static,
    Live,
}

impl Default for AmbientMode {
    fn default() -> Self {
        AmbientMode::Solid
    }
}

/// The flat colour set. `bg` and `accent` are the two a window cannot paint without; the rest are
/// optional and default to absent, so a theme that declares only two still reads.
#[derive(Clone, Debug, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct Colors {
    pub bg: String,
    pub accent: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface2: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ink: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line: Option<String>,
}

/// The glass layer: how much the surface behind a floating card is blurred, and how opaque the
/// card's own plate is.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct Glass {
    pub blur_px: u8,
    pub surface_alpha: f32,
}

impl Default for Glass {
    fn default() -> Self {
        Glass {
            blur_px: 12,
            surface_alpha: 0.85,
        }
    }
}

/// One ambient stop: a soft colour laid at a point, at a size, with a weight. Coordinates and sizes
/// are percentages of the canvas, so a stop may sit partly outside the window on purpose.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct GradientStop {
    pub color: String,
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub alpha: f32,
}

impl Default for GradientStop {
    fn default() -> Self {
        GradientStop {
            color: String::new(),
            x: 50.0,
            y: 50.0,
            size: 60.0,
            alpha: 0.35,
        }
    }
}

/// The ambient layer. `pause_on_infer` holds the drift still while the model is answering, so a
/// moving canvas never competes with the text being read.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct Ambient {
    pub mode: AmbientMode,
    pub speed_sec: u16,
    pub intensity: u8,
    pub pause_on_infer: bool,
    pub gradients: Vec<GradientStop>,
}

impl Default for Ambient {
    fn default() -> Self {
        Ambient {
            mode: AmbientMode::Solid,
            speed_sec: 24,
            intensity: 40,
            pause_on_infer: true,
            gradients: Vec::new(),
        }
    }
}

/// One theme document. Every field defaults, so a file that declares two colours and nothing else
/// is still a theme; nothing here is required by the deserializer, and nothing here can panic.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct Theme {
    pub id: String,
    pub name: String,
    pub base: Base,
    pub readonly: bool,
    pub note: String,
    pub colors: Colors,
    pub glass: Glass,
    pub ambient: Ambient,
}

impl Default for Theme {
    fn default() -> Self {
        Theme {
            id: String::new(),
            name: String::new(),
            base: Base::Dark,
            readonly: false,
            note: String::new(),
            colors: Colors::default(),
            glass: Glass::default(),
            ambient: Ambient::default(),
        }
    }
}

/// The theme as the wire answers it: the schema's own field names, in the schema's own order.
fn as_value(theme: &Theme) -> Value {
    serde_json::to_value(theme).unwrap_or(Value::Null)
}

/// A colour is six hex digits behind a hash, and nothing else. The check is on bytes: a multibyte
/// character, a stray semicolon or a CSS fragment cannot pass, and none of them can panic here.
fn hex_color(s: &str) -> bool {
    s.len() == 7 && s.as_bytes()[0] == b'#' && s.as_bytes()[1..].iter().all(|b| b.is_ascii_hexdigit())
}

/// A theme id: `[a-z0-9_-]`, `ID_MIN..=ID_MAX` long. The bounds and the alphabet together rule out
/// `..`, `/`, `\`, an empty id and any path a request could smuggle into a file name.
pub fn id_is_clean(id: &str) -> bool {
    let bytes = id.as_bytes();
    bytes.len() >= ID_MIN
        && bytes.len() <= ID_MAX
        && bytes
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_' || *b == b'-')
}

/// Whether a name is one Windows will not let a folder hold. The comparison is case-insensitive,
/// because the reservation is: `CON`, `Con` and `con` are all refused.
fn is_dos_name(id: &str) -> bool {
    DOS_NAMES.contains(&id.to_ascii_lowercase().as_str())
}

/// Whether this id belongs to the release rather than to a person.
pub fn is_reserved(id: &str) -> bool {
    RESERVED_IDS.contains(&id)
}

/// A number that can be painted: finite, and inside the range the layer accepts.
fn in_range(value: f32, low: f32, high: f32) -> bool {
    value.is_finite() && value >= low && value <= high
}

/// The whole document, checked field by field. The reason names the field that failed, so a person
/// editing a file can see which line to fix.
pub fn validate(theme: &Theme) -> Result<(), String> {
    if !id_is_clean(&theme.id) {
        return Err(format!(
            "the theme id must be {ID_MIN}..={ID_MAX} characters of a-z, 0-9, '_' or '-'; \"{}\" is not one",
            theme.id
        ));
    }
    if is_dos_name(&theme.id) {
        return Err(format!("the theme id \"{}\" is a name Windows reserves in every folder", theme.id));
    }
    let name = theme.name.trim();
    if name.is_empty() {
        return Err("a theme must declare a name".to_string());
    }
    if name.chars().count() > NAME_MAX {
        return Err(format!("a theme name is longer than {NAME_MAX} characters"));
    }
    if !hex_color(&theme.colors.bg) {
        return Err(format!("colors.bg must be #RRGGBB; \"{}\" is not", theme.colors.bg));
    }
    if !hex_color(&theme.colors.accent) {
        return Err(format!("colors.accent must be #RRGGBB; \"{}\" is not", theme.colors.accent));
    }
    for (field, value) in [
        ("colors.surface", &theme.colors.surface),
        ("colors.surface2", &theme.colors.surface2),
        ("colors.ink", &theme.colors.ink),
        ("colors.line", &theme.colors.line),
    ] {
        if let Some(value) = value {
            if !hex_color(value) {
                return Err(format!("{field} must be #RRGGBB when it is declared; \"{value}\" is not"));
            }
        }
    }
    if theme.glass.blur_px > 24 {
        return Err(format!("glass.blur_px must be 0..=24; {} is not", theme.glass.blur_px));
    }
    if !in_range(theme.glass.surface_alpha, 0.25, 1.0) {
        return Err(format!(
            "glass.surface_alpha must be a finite number from 0.25 to 1.0; {} is not",
            theme.glass.surface_alpha
        ));
    }
    if theme.ambient.speed_sec < 10 || theme.ambient.speed_sec > 60 {
        return Err(format!(
            "ambient.speed_sec must be 10..=60; {} is not",
            theme.ambient.speed_sec
        ));
    }
    if theme.ambient.intensity > 100 {
        return Err(format!("ambient.intensity must be 0..=100; {} is not", theme.ambient.intensity));
    }
    if theme.ambient.gradients.len() > MAX_GRADIENTS {
        return Err(format!(
            "ambient.gradients holds {} stops; this window paints at most {MAX_GRADIENTS}",
            theme.ambient.gradients.len()
        ));
    }
    for (index, stop) in theme.ambient.gradients.iter().enumerate() {
        if !hex_color(&stop.color) {
            return Err(format!(
                "ambient.gradients[{index}].color must be #RRGGBB; \"{}\" is not",
                stop.color
            ));
        }
        if !in_range(stop.x, -50.0, 150.0) {
            return Err(format!(
                "ambient.gradients[{index}].x must be a finite number from -50 to 150; {} is not",
                stop.x
            ));
        }
        if !in_range(stop.y, -50.0, 150.0) {
            return Err(format!(
                "ambient.gradients[{index}].y must be a finite number from -50 to 150; {} is not",
                stop.y
            ));
        }
        if !in_range(stop.size, 5.0, 200.0) {
            return Err(format!(
                "ambient.gradients[{index}].size must be a finite number from 5 to 200; {} is not",
                stop.size
            ));
        }
        if !in_range(stop.alpha, 0.0, 1.0) {
            return Err(format!(
                "ambient.gradients[{index}].alpha must be a finite number from 0 to 1; {} is not",
                stop.alpha
            ));
        }
    }
    Ok(())
}

/// Read one file into a theme. A file that is not JSON, declares an id that is not its own stem, or
/// holds a value outside the ranges is `None`: the folder is read as it is, and a broken file is
/// left out rather than half-painted.
pub fn read_theme(path: &Path) -> Option<Theme> {
    let text = std::fs::read_to_string(path).ok()?;
    let theme: Theme = serde_json::from_str(&text).ok()?;
    // The file name is the id. A file whose declared id is not its own stem is not this door's theme,
    // and deleting by id would leave it behind, so it is skipped.
    let stem = path.file_name().map(|n| n.to_string_lossy().to_string())?;
    if stem.strip_suffix(".json") != Some(theme.id.as_str()) {
        return None;
    }
    validate(&theme).ok()?;
    Some(theme)
}

/// The themes the folder holds right now, in the order the switcher paints them: the three built-in
/// themes first in their fixed order, then the custom ones by display name and then by id. A missing
/// folder is an empty list, not an error.
pub fn list(themes_dir: &Path) -> Vec<Theme> {
    let mut found: Vec<Theme> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(themes_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() || !path.file_name().map(|n| n.to_string_lossy().ends_with(".json")).unwrap_or(false) {
                continue;
            }
            if let Some(theme) = read_theme(&path) {
                found.push(theme);
            }
        }
    }
    let mut ordered: Vec<Theme> = Vec::new();
    for id in RESERVED_IDS {
        if let Some(theme) = found.iter().find(|theme| theme.id == id) {
            ordered.push(theme.clone());
        }
    }
    let mut custom: Vec<Theme> = found
        .into_iter()
        .filter(|theme| !is_reserved(&theme.id))
        .collect();
    custom.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.id.cmp(&b.id)));
    ordered.extend(custom);
    ordered
}

/// One theme by id, straight from its own file.
pub fn find(themes_dir: &Path, id: &str) -> Option<Theme> {
    read_theme(&themes_dir.join(format!("{id}.json")))
}

/// The folder this build ships its themes in. Next to the UI it lives, so a person can add a file
/// without touching the source tree.
pub fn themes_dir(state: &AppState) -> PathBuf {
    crate::ui_root(&state.exe_dir).join("themes")
}

/// The id this window is meant to paint: the stored one while its file still exists, otherwise
/// `amoled-black` when the folder holds it, otherwise the folder's first theme. A theme file that was
/// deleted does not leave the window asking for colours nothing declares.
///
/// The stored key is `active_theme`; `theme` is the key an older build wrote, and is still read so a
/// choice made before this schema landed survives the update. An older build stored the display name
/// as well as the id, so a stored value that is not an id is matched against the folder's names.
pub fn active_id(themes_dir: &Path, state: &AppState) -> String {
    let stored = prefs::read(state);
    let wanted = stored
        .get("active_theme")
        .and_then(Value::as_str)
        .or_else(|| stored.get("theme").and_then(Value::as_str))
        .unwrap_or("");
    if !wanted.is_empty() {
        if find(themes_dir, wanted).is_some() {
            return wanted.to_string();
        }
        if let Some(theme) = list(themes_dir)
            .into_iter()
            .find(|theme| theme.name.eq_ignore_ascii_case(wanted))
        {
            return theme.id;
        }
    }
    if find(themes_dir, "amoled-black").is_some() {
        return String::from("amoled-black");
    }
    list(themes_dir)
        .first()
        .map(|theme| theme.id.clone())
        .unwrap_or_default()
}

/// The theme this window is meant to paint, whole.
pub fn active(themes_dir: &Path, state: &AppState) -> Option<Theme> {
    find(themes_dir, &active_id(themes_dir, state))
}

fn bad(reason: &str) -> Reply {
    Reply::Json(json!({ "error": String::from(reason) }), StatusCode::BAD_REQUEST)
}

fn denied(reason: &str) -> Reply {
    Reply::Json(
        json!({ "error": String::from(reason), "status": 403u16 }),
        StatusCode::FORBIDDEN,
    )
}

fn gone(reason: &str) -> Reply {
    Reply::Json(
        json!({ "error": String::from(reason), "status": 404u16 }),
        StatusCode::NOT_FOUND,
    )
}

/// The `GET /api/themes` catalog and the `POST /api/themes` write door were retired in Batch 2 with
/// their routes. The window reads the same folder through `/api/palette` and edits it through the POST
/// on that name, so one catalog and one writer are enough for a shelf nobody scripts by hand.
///
/// `DELETE /api/themes/{id}` stays: it is the only door that takes a custom theme back out of the
/// folder, and it enforces the same three refusals the writer used to - built-in ids, ids Windows
/// reserves, and names that are not names at all.

/// `DELETE /api/themes/{id}` - remove one custom theme file. A built-in id is refused with 403; a
/// name Windows reserves is refused with 400; a theme the folder does not hold answers 404 and
/// removes nothing.
pub fn delete(id: &str, themes_dir: &Path) -> Reply {
    if is_reserved(id) {
        return denied(&format!("\"{id}\" is a theme this release ships; it cannot be deleted"));
    }
    if !id_is_clean(id) {
        return bad(&format!("the theme id must be {ID_MIN}..={ID_MAX} characters of a-z, 0-9, '_' or '-'; \"{id}\" is not one"));
    }
    if is_dos_name(id) {
        return bad(&format!("the theme id \"{id}\" is a name Windows reserves in every folder"));
    }
    let path = themes_dir.join(format!("{id}.json"));
    if !path.is_file() {
        return gone(&format!("this host has no theme file named \"{id}\""));
    }
    if let Err(reason) = std::fs::remove_file(&path) {
        return bad(&format!("the theme file could not be removed: {reason}"));
    }
    ok(json!({ "ok": true, "id": String::from(id) }))
}

/// `GET /api/palette` - the same catalog under the name the shipped switcher already asks. `chosen`
/// and `active_theme` are the id to paint; `active` is that theme whole, in the new schema.
pub fn themes(state: &AppState) -> Reply {
    let dir = themes_dir(state);
    let themes = list(&dir);
    let chosen = active_id(&dir, state);
    ok(json!({
        "items": themes.iter().map(|theme| as_value(theme)).collect::<Vec<Value>>(),
        "chosen": chosen,
        "active_theme": chosen,
        "active": active(&dir, state).map(|theme| as_value(&theme)).unwrap_or(Value::Null),
        "dir": dir.to_string_lossy(),
        "note": if themes.is_empty() {
            "the themes folder holds no theme file, so the window paints the scheme contract of its sheets"
        } else {
            "the themes folder is read on every ask; a file dropped in is offered on the next ask"
        },
    }))
}

/// `POST /api/palette` - store the choice. Only a theme the folder actually holds is written, so a
/// stale id cannot leave the window asking for colours nothing declares.
pub fn theme_save(body: Value, themes_dir: &Path, state: &AppState) -> Reply {
    let id = body["id"].as_str().map(str::trim).unwrap_or("");
    let theme = match find(themes_dir, id) {
        Some(theme) => theme,
        None => {
            let reason = if list(themes_dir).is_empty() {
                String::from("this host has no theme file to choose from")
            } else {
                format!("this host has no theme named \"{id}\"")
            };
            return bad(&reason);
        }
    };
    if let Err(reason) = prefs::merge_write(state, &json!({ "active_theme": theme.id.clone() })) {
        return bad(&reason);
    }
    ok(json!({
        "ok": true,
        "theme": as_value(&theme),
        "chosen": theme.id.clone(),
        "active_theme": theme.id,
    }))
}
