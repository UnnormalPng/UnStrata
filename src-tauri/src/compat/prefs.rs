//! The UI's own preferences, one file on the host: `ui_prefs.json` in the data folder.
//!
//! The typefaces and the scheme are the two things this window remembers. They used to live in browser
//! storage, so a second profile or a wiped cache forgot them, and two layers wrote two files. Here one
//! file holds both, and every writer merges into it instead of replacing it - a font choice must not
//! erase the scheme, and a scheme choice must not erase the fonts.

use super::{ok, refused, Reply};
use crate::AppState;
use serde_json::{json, Map, Value};
use std::path::PathBuf;

pub fn prefs_path(state: &AppState) -> PathBuf {
    state.data_dir.join("ui_prefs.json")
}

/// One writer at a time, and a reader that never reads a half-written file.
///
/// WHY a lock on a small file: `merge_write` is a read-modify-write, and the settings pane can ask for
/// three of them inside one frame - a person who drags the weight dial, then the size dial, then presses
/// Italic sends three POSTs before the first answer lands. `std::fs::write` is `open(TRUNCATE)` plus a
/// write, so two of those calls interleave: one pane's choice is lost, and the bytes left behind can be
/// an object followed by the tail of another - JSON no parser reads. The host then "recovers" by treating
/// the file as empty, which is a silent way of forgetting everything three panes had stored. The guard is
/// held across the read, the merge and the write, so the second writer starts from the first one's answer
/// rather than from the file as it was before it. Held briefly, on one small file, and never across a
/// network call or an engine call, so it cannot be the lock a request waits on.
static PREFS_WRITE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Take the file lock. A poisoned lock means a writer panicked mid-write, which the panic hook already
/// logged; the file itself is still a file, so the door carries on rather than refusing every later
/// choice for the rest of the window's life.
fn prefs_guard() -> std::sync::MutexGuard<'static, ()> {
    PREFS_WRITE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The file as it sits on disk. A missing or broken file is an empty object, never an error: a window
/// that has no stored preference still paints the defaults the host offers.
pub fn read(state: &AppState) -> Value {
    // Read under the same lock a write holds: an answer assembled between `TRUNCATE` and the bytes
    // landing would read as an empty preference, and the pane that asked would paint defaults over the
    // person's own choices for the rest of the session.
    let _held = prefs_guard();
    let text = std::fs::read_to_string(prefs_path(state)).unwrap_or_default();
    match serde_json::from_str::<Value>(&text) {
        Ok(value) if value.is_object() => {
            // The chosen engine base is the engine's fact to hold, not this file's: hand it over on
            // every read so a window that boots cold raises the tree where the last one left it.
            adopt_engine_port(&value);
            value
        }
        _ => Value::Object(Default::default()),
    }
}

/// Merge a patch into the stored object and write it back. Keys the patch does not name keep their
/// value, so two panes can write one file without stepping on each other. A file that is present but
/// unreadable is NOT an empty preference: this door would otherwise rewrite the shared file from
/// scratch and erase the theme id and the typefaces the other doors keep in it, so it refuses instead.
pub fn merge_write(state: &AppState, patch: &Value) -> Result<Value, String> {
    // The whole read-merge-write is one step: see `PREFS_WRITE`.
    let _held = prefs_guard();
    let path = prefs_path(state);
    let mut stored: Value = if path.is_file() {
        match std::fs::read_to_string(&path) {
            Ok(text) => match serde_json::from_str::<Value>(&text) {
                Ok(value) if value.is_object() => value,
                _ => Value::Object(Default::default()),
            },
            Err(why) => return Err(format!("the preference file exists but could not be read: {why}")),
        }
    } else {
        // No file yet: starting from nothing is the only thing this door may do, because there is no
        // other pane's choice in it to keep.
        Value::Object(Default::default())
    };
    if let Some(target) = stored.as_object_mut() {
        if let Some(patch) = patch.as_object() {
            for (key, value) in patch {
                target.insert(key.clone(), value.clone());
            }
        }
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|err| format!("the host's data folder could not be created: {err}"))?;
    }
    // A file that cannot be serialized is refused, never written: an empty body here would replace the
    // whole preference file and drop every choice all three panes had stored.
    let text = serde_json::to_string_pretty(&stored).map_err(|err| format!("the preference could not be serialized: {err}"))?;
    std::fs::write(&path, text).map_err(|err| format!("the preference could not be written: {err}"))?;
    adopt_engine_port(&stored);
    Ok(stored)
}

/// The choices this window remembers: how it paints (the view) and how it asks (the run). Everything
/// else in the file belongs to another owner - the theme id is written by ./themes.rs, the typefaces by
/// ./fonts.rs - and the launch arguments live with the engine in `engine_config.json` - so this door
/// never touches them.
const UI_KEYS: [&str; 58] = [
    "uiZoom",
    // Phase UI-1: the monochrome scheme - `dark` or `light`. The window paints its first frame from
    // the browser cache (`unstrata.scheme.v1`) so the canvas never waits on the host, but this file
    // is the record: a port change or a second profile reads the same choice back.
    "scheme",
    // The Workstation Theme Studio: the palette the root carries, and the two family memories the
    // header's quick toggle restores. All three are names the token ladder in ./tokens.css declares
    // (THEME_IDS is the one band), so a cold restart boots into the exact theme this window left.
    "theme",
    "lastDarkTheme",
    "lastLightTheme",
    "logsFollow",
    "timeFormat",
    "pins",
    "recentShown",
    "includeNotes",
    "soundOn",
    "soundProfile",
    "soundVolume",
    "bypassMode",
    "strictEnglishOn",
    // Step 7A: the Reply Language word the run column paints - `block_cjk`, `strict_english` or
    // `off` - exactly the spellings engine/vocab_mask.rs parses. The legacy `strictEnglishOn`
    // boolean above stays for older readers; the run envelope now names the word itself.
    "replyLanguage",
    "contentSafetyOn",
    "renderMode",
    "sessionOpen",
    "openNote",
    "toolPermissions",
    "drawerWidth",
    "sidebarWidth",
    "railMode",
    "shortcuts",
    "diffOpen",
    "audioInputId",
    "audioOutputId",
    "audioInputLabel",
    "audioOutputLabel",
    "visionFallbackMode",
    "mtpMode",
    "allowSubagents",
    "desktopControlEnabled",
    "desktopAllowedApps",
    // The four type choices of the Appearance pane. Which FACE the window paints is owned by
    // ./fonts.rs (its own roles, in the same file); these four are how that face is set down - the
    // weight on the axis, the sloped or upright cut, the body size the type ladder is built around
    // and the leading it breathes with. They are view choices, so they live here and nowhere in
    // browser storage: a window that remembered its type only in a cache would lose it on a wipe.
    "fontWeight",
    "fontStyle",
    "fontSize",
    "lineHeight",
    // Step 7A: the base of the engine port band, chosen on the Models screen and read when the
    // tree is raised. The host owns the figure so a second window, a restart or a wiped cache all
    // raise on the same port the person picked.
    "enginePort",
    // Step 3.1: how the llama-server channel is picked on the Models screen. `auto` lets the router
    // read the weights and the GPU and choose the channel; `manual` runs strictly the chosen channel.
    "engineRouteMode",
    // Step 3.1: the channel the person chose in manual mode - one of the five engine channels, or
    // absent when the route is auto. The host owns the word so a second window or a restart raises the
    // same channel the person picked.
    "manualEngineChannel",
    // Step 5: how a message sent while an answer is being written is handled - `wait`, `after` or
    // `live` - exactly the spellings the composer and agent runner act on. The default (`after`)
    // lives with the reader, not here: an absent key paints the shipped choice.
    "whileWriting",
    // Step 3.2: the global thinking/loop preferences the smart auto-matcher resolves per model. The
    // level is a ladder rank (0..5), the budget a token count (0 = auto), the loop passes a count
    // (0 = default) and the KV mode one of the three loop modes. The host owns these so a second
    // window or a restart keeps the person's choice; the effective value is resolved in memory per
    // model, never written back (see engine/matcher.rs).
    "preferredThinkingLevel",
    "preferredThinkingBudget",
    "preferredLoopPasses",
    "preferredLoopKvMode",
    // Phase 3.5: the id of the saved system-instruction preset the window has selected. It is a
    // filename stem under data/instructions, so it carries the same strict shape as `sessionOpen`:
    // bounded, and free of the path separators that could escape the folder. The host owns it so a
    // second window or a restart keeps the person's preset; the prompt layer resolves it to text.
    "activeInstructionId",
    // The window shape the Models screen's calculator and Model setup price with, the KV format the
    // price preview charges, the computer-use mode the launch budget reads and the picture-reading
    // switch. All four are asks the host acts on, so they live in this file and nowhere in browser
    // storage: a restart, a second window or a wiped cache keeps the person's own window.
    "calcContext",
    "calcKv",
    "computerUseMode",
    "readPictures",
    // Block 2's response / stall timeout: the seconds a turn may stay silent before the watch cuts
    // it (0 = off). The settings pane writes it on every change, so without this key the door
    // refused the write and the field always read back the default - the one number the watch
    // reads had no home. The band below is exactly the pane's own clamp.
    "stallTimeoutS",
    // Upstream inference budgets. Unlike `stallTimeoutS`, these are read by the host for every
    // inference request. Zero disables only the wall-clock budget; Stop remains independent.
    "responseTimeoutSec",
    "streamIdleTimeoutSec",
    /* The fold state of the dense parameter groups: which collapsible sections the person has
       folded, keyed by section name. An object of booleans - an empty object is a real answer
       (every section open). The host owns it so a second window or a restart keeps the fold the
       person left the screen with. */
    "foldedSections",
    /* The Monitor chart gear menu's own state: smoothing on or off, the time window in samples,
       and which series are visible. One object with a fixed shape, validated at the door. */
    "chartOptions",
    /* The chat's reading width: "standard" keeps the measure the layout audit pins, "wide" opens
       the bubble caps for people who read across the full column. The pair is validated at the
       door, so the file only ever carries a measure a painter reads. */
    "chatReadingWidth",
];

pub const DEFAULT_RESPONSE_TIMEOUT_SEC: u64 = 300;
pub const DEFAULT_STREAM_IDLE_TIMEOUT_SEC: u64 = 120;

/// Resolve one stored timeout without trusting a malformed preference file. Missing and invalid
/// values use the canonical default; zero is the explicit unlimited setting.
pub fn timeout_seconds(stored: &Value, key: &str, default: u64) -> u64 {
    match stored.get(key).and_then(Value::as_u64) {
        Some(seconds) if seconds == 0 || (5..=3600).contains(&seconds) => seconds,
        _ => default,
    }
}

/// The time formats this release paints; anything else is a format no painter knows how to draw.
const TIME_FORMATS: [&str; 3] = ["time_day_month_sec", "full_iso", "time_sec"];

/// The cuts of a face this release can paint: upright or sloped. A family without an italic file simply
/// paints the sloped choice with the engine's own synthesis, which is what a browser does anyway - the
/// band here is only about refusing a word no painter reads.
const FONT_STYLES: [&str; 2] = ["normal", "italic"];

/// The Workstation Theme Studio's presets: the two canonical pure-achromatic palettes and the five
/// curated workstation themes ./tokens.css declares a ladder for. A theme id outside this band names
/// a palette no rule paints, so it is refused rather than stored.
const THEME_IDS: [&str; 2] = ["oled-black", "pure-white"];
/* Night Stage C: the studio retired five palettes (Graphite, Warm Paper, Emerald, Amber, Nordic
   Ice). A stored or written id from that set lands on the canonical side it lived in on both the
   read and the write, so the file never keeps a name the token ladder no longer declares and no
   window ever drops a preference it left behind. */
const RETIRED_THEMES: [(&str, &str); 5] = [
    ("graphite", "oled-black"),
    ("warm-paper", "pure-white"),
    ("emerald", "oled-black"),
    ("amber", "oled-black"),
    ("nordic-ice", "oled-black"),
];
fn migrate_theme_id(id: &str) -> String {
    for (from, to) in RETIRED_THEMES {
        if from == id {
            return (*to).to_string();
        }
    }
    id.to_string()
}
fn theme_key_ok(id: &str) -> bool {
    THEME_IDS.contains(&id) || RETIRED_THEMES.iter().any(|(from, _)| *from == id)
}

/// The run-side choices, each one a name the wire builder already understands. A mode outside these
/// lists is a mode no request can be assembled from, so it is refused rather than passed through.
const BYPASS_MODES: [&str; 3] = ["off", "stealth_code", "stealth_list"];

/// How this window is painted. `gpu` is the shipped answer and the one Microsoft's WebView2 performance
/// guidance asks for; `cpu` is the person's own fallback, which the sheet reads to drop the three
/// full-height glass convolutions (`html[data-render="cpu"]`) when a driver or a remote session paints
/// better without them. A mode outside these two names is a mode no painter reads, so it is refused.
const RENDER_MODES: [&str; 2] = ["gpu", "cpu"];

/// The tool families the transport gates. A switch for a family outside this list is a switch no
/// request path reads, so storing it would be a promise the wire cannot keep.
const TOOL_GATE_KINDS: [&str; 3] = ["shell", "web", "docs"];

/// How an attached picture is understood. `auto` lets the vision projector answer when one is paired
/// with the weights and falls back to the text X-Ray when none is; `xray` always reads the picture as
/// structure in words; `mmproj` only ever sends the pixels to a projector and refuses when there is
/// none. A name outside these three is a mode no request can be assembled from.
const VISION_MODES: [&str; 3] = ["auto", "xray", "mmproj"];

/// How much one turn may speculate. `auto` picks the best mode the binary and the weights verify
/// they can run; `on` asks for the widest band that verification allows; `off` forbids speculation
/// outright, which is what a user who watched a garbled tool call reaches for. A name outside these
/// three is a mode neither the router nor the engine launch can assemble, so it is refused.
const MTP_MODES: [&str; 3] = ["auto", "on", "off"];

/// The Reply Language words (Step 7A). These are the spellings `engine/vocab_mask.rs` parses into a
/// `ReplyMode`; a word outside the three arms nothing the host can enforce, so it is refused here
/// rather than parked in the file as a promise the mask would quietly drop.
const REPLY_LANGUAGES: [&str; 3] = ["block_cjk", "strict_english", "off"];

/// The ways a message sent while an answer is being written is handled (Step 5). `wait` keeps the
/// composer locked until the current assistant turn finishes; `after` queues the message and sends it
/// as soon as the turn completes; `live` interrupts the stream, normalizes the interrupted assistant
/// message, and sends immediately. The default (`after`) lives with the reader, so an absent key is
/// not a wrong value. A word outside these three is a mode no runner acts on, so it is refused rather
/// than stored as a promise the wire cannot keep.
const WHILE_WRITING_MODES: [&str; 3] = ["wait", "after", "live"];

/// How the llama-server channel is picked on the Models screen (Step 3.1). `auto` lets the router read
/// the weights and the GPU and choose the channel; `manual` runs strictly the chosen channel. A word
/// outside these two is a route no launch path reads, so it is refused rather than stored as a promise
/// the router cannot keep.
const ENGINE_ROUTE_MODES: [&str; 2] = ["auto", "manual"];

/// The band of a chosen engine base port (Step 7A). Below 1024 the OS hands out ephemeral client
/// ports and the choice would collide with ordinary traffic; above 65 472 the 64-port claim hunt
/// (engine::ENGINE_PORT_BAND_WIDTH) would run past the usable range. And the port the UnStrata
/// UI/API host binds is refused outright: two services on one loopback port is not a race to be
/// won, it is a refusal written at the door. `crate::api_port()` is the live figure, so an operator
/// who moved the UI port with `UNSTRATA_V2_UI_PORT` is protected there too, not only at :47931.
const ENGINE_PORT_MIN: u64 = 1024;
const ENGINE_PORT_MAX: u64 = 65_472;

fn engine_port_ok(port: u64) -> bool {
    port >= ENGINE_PORT_MIN && port <= ENGINE_PORT_MAX && port != u64::from(crate::api_port())
}

/// Hand a stored `enginePort` to the engine layer, which raises the tree from it on the next
/// start/restart. A value that no longer validates (the UI port moved under it, say) is not pushed
/// through: the engine then answers its own shipped base, which is the honest fallback.
fn adopt_engine_port(stored: &Value) {
    if let Some(port) = stored.get("enginePort").and_then(Value::as_u64) {
        if engine_port_ok(port) {
            crate::engine::set_preferred_engine_port(port as u16);
        }
    }
}

/// The series the Monitor throughput chart draws, so the gear menu can only store toggles for
/// series a painter actually paints: the decode curve and the prefill curve, the two lines the
/// chart carries.
const CHART_SERIES: [&str; 2] = ["decode", "prefill"];

/// The width bands the two draggable columns paint. A width outside a band is a column no layout can
/// place, so it is refused rather than clamped: the window would otherwise paint a rail it cannot draw.
const DRAWER_BAND: (f64, f64) = (260.0, 520.0);
const SIDEBAR_BAND: (f64, f64) = (220.0, 340.0);

/// The bound on an audio device name. enumerateDevices hands back opaque ids that can run long (a WebRTC
/// label plus a counter), and the label is whatever the machine calls the device; both are kept to a
/// length so a page cannot park megabytes in the prefs file, and neither may carry a null byte, which
/// would survive JSON and reach the DOM later. "default" names the machine's own choice.
const DEVICE_NAME_MAX: usize = 320;

fn device_name_ok(text: &str) -> bool {
    text.len() <= DEVICE_NAME_MAX && !text.contains('\u{0}')
}

/// Whether a stored name carries a path separator. Names in the prefs file are ids, never paths:
// a separator would be a fact no loader can resolve, and it is refused here rather than carried
// into the DOM the settings page reads back.
fn path_shaped(name: &str) -> bool {
    name.as_bytes().iter().any(|byte| *byte == b'/' || *byte == 92)
}

/// The bound on one executable stem in the desktop allowlist (Phase 6B). A process name is compared
/// against what Win32 reports for a window, so it gets the shape that comparison can ever match: short,
/// separator-free, and built from letters, digits, dot, dash and underscore only. WHY this door checks it
/// at all: an entry nothing could ever report would let the guard answer "not in the list" forever, and a
/// silent mismatch is a promise the request cannot keep.
const PROCESS_NAME_MAX: usize = 64;

fn process_name_ok(name: &str) -> bool {
    if name.is_empty() || name.len() > PROCESS_NAME_MAX || path_shaped(name) {
        return false;
    }
    let mut letters = 0usize;
    for ch in name.chars() {
        let shape = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-';
        if !shape {
            return false;
        }
        if (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') {
            letters += 1usize;
        }
    }
    letters > 0usize
}

/// The allowlist as one comma-separated string, the shape the settings page writes. Every part must be a
/// name the guard could match; an empty string is not this helper's answer - it means "use the defaults",
/// which lives with the door that reads the key.
fn process_list_ok(text: &str) -> bool {
    text.split(",").all(|part| process_name_ok(part.trim()))
}

/// Whether a value is the shape this door can store. A zoom outside the range the window can paint, a
/// volume outside the slider, or a pin list holding non-strings is refused rather than trusted.
fn acceptable(key: &str, value: &Value) -> bool {
    match key {
        "uiZoom" => value.as_f64().is_some_and(|n| (0.8..=1.3).contains(&n)),
        // Phase UI-1: the scheme is one of the two family names the monochrome ladder in tokens.css
        // declares. Anything else is refused, so the file never carries a scheme no rule reads.
        "scheme" => value.as_str().is_some_and(|id| id == "dark" || id == "light"),
        // The Workstation Theme Studio: the palette the root carries, and the two family memories the
        // header's quick toggle restores. Canonical ids land as written; a retired id lands at the
        // door and migrates on the write, so the file never carries a name no ladder paints.
        "theme" => value.as_str().is_some_and(theme_key_ok),
        "lastDarkTheme" => value.as_str().is_some_and(theme_key_ok),
        "lastLightTheme" => value.as_str().is_some_and(theme_key_ok),
        // The weight a face is set to. 300-700 is the range the shipped variable files carry an axis
        // across (Light through Bold), so a value inside it is a real cut of the ink and not a request
        // for the engine to fake: below 300 the digits thin into the glass, above 700 a 13 px label
        // closes up into a bar.
        "fontWeight" => value.as_f64().is_some_and(|n| (300.0..=700.0).contains(&n)),
        "fontStyle" => value.as_str().is_some_and(|style| FONT_STYLES.contains(&style)),
        // The body size the type ladder is built around. 11 px is the smallest size this release's
        // caption token already sits at, 20 px is the largest size a settings card can hold a row at
        // before the window stops fitting the screen it is on.
        "fontSize" => value.as_f64().is_some_and(|n| (11.0..=20.0).contains(&n)),
        // Leading as a multiple of the size, so one number answers both. Below 1.1 the lines of a
        // paragraph touch; above 2.2 a chat transcript costs more scrolling than a long answer is worth.
        "lineHeight" => value.as_f64().is_some_and(|n| (1.1..=2.2).contains(&n)),
        "drawerWidth" => value
            .as_f64()
            .is_some_and(|n| n >= DRAWER_BAND.0 && n <= DRAWER_BAND.1),
        "sidebarWidth" => value
            .as_f64()
            .is_some_and(|n| n >= SIDEBAR_BAND.0 && n <= SIDEBAR_BAND.1),
        "railMode" => value.is_boolean(),
        // Which diff cards a transcript has open, keyed by the short signature of the message it sits
        // under. A card is a view state, so only the open flag travels; the words stay in the session.
        "diffOpen" => value.as_object().is_some_and(|map| {
            map.len() <= 200
                && map
                    .iter()
                    .all(|(sig, open)| sig.len() <= 24 && open.is_boolean())
        }),
        "shortcuts" => value.as_object().is_some_and(|map| {
            map.iter().all(|(id, chord)| {
                id.len() <= 40
                    && match chord {
                        Value::Null => true,
                        Value::Object(chord) => {
                            chord.get("key").and_then(Value::as_str).is_some()
                                && ["mod", "shift", "alt"]
                                    .iter()
                                    .all(|flag| chord.get(*flag).is_some_and(Value::is_boolean))
                        }
                        _ => false,
                    }
            })
        }),
        "soundVolume" => value.as_f64().is_some_and(|n| (0.0..=200.0).contains(&n)),
        "logsFollow" | "recentShown" | "includeNotes" | "soundOn" | "strictEnglishOn" | "contentSafetyOn" => {
            value.is_boolean()
        }
        "timeFormat" => value.as_str().is_some_and(|id| TIME_FORMATS.contains(&id)),
        "bypassMode" => value.as_str().is_some_and(|id| BYPASS_MODES.contains(&id)),
        // The paint fallback: `gpu` (default, hardware) or `cpu` (the sheet drops the glass
        // convolutions). Anything else is refused, so a typo never leaves the window in a mode no
        // rule of the stylesheet reads.
        "renderMode" => value.as_str().is_some_and(|id| RENDER_MODES.contains(&id)),
        // The chat this window last opened: an id, never a path. An empty string clears the choice, so a
        // boot after "New chat" opens the newest chat the host lists instead of one that no longer exists.
        "sessionOpen" => value
            .as_str()
            .is_some_and(|id| id.len() <= 64 && !id.contains('\\') && !id.contains('/')),
        "openNote" => value.is_null() || value.as_object().is_some_and(|note| {
            let label = |key: &str| note.get(key).and_then(Value::as_str).is_some_and(|text| {
                !text.is_empty() && text.len() <= 96 && !text.contains('/') && !text.contains('\\')
            });
            label("category") && label("name")
        }),
        // Phase 3.5: the saved-instruction preset id. It is a filename stem, so it is rejected if it
        // could escape data/instructions - the same shape check the storage layer applies to the
        // id it writes. A null or empty value clears the selection back to no preset.
        "activeInstructionId" => value.is_null()
            || value
                .as_str()
                .is_some_and(|id| id.len() <= 64 && !id.contains("..") && !id.contains('\\') && !id.contains('/')),
        "soundProfile" => value
            .as_str()
            .is_some_and(|id| !id.is_empty() && !id.contains('\\') && !id.contains('/')),
        // The audio devices this window plays through, as the page's enumerateDevices reported them. An
        // id is opaque and can be long, so it gets a length bound rather than a shape; "default" clears
        // the choice back to whatever the machine already plays through.
        "audioInputId" | "audioOutputId" => value
            .as_str()
            .is_some_and(|id| !id.is_empty() && device_name_ok(id)),
        "audioInputLabel" | "audioOutputLabel" => value
            .as_str()
            .is_some_and(|label| device_name_ok(label)),
        "visionFallbackMode" => value.as_str().is_some_and(|mode| VISION_MODES.contains(&mode)),
        // Speculation is a run-side choice both the router and the engine launch read, so it stores
        // only as one of the three names; `allowSubagents` is a policy switch and stores as a plain
        // boolean - its default (absent means false) lives with the door that reads it, not here.
        "mtpMode" => value.as_str().is_some_and(|mode| MTP_MODES.contains(&mode)),
        "allowSubagents" => value.is_boolean(),
        // Step 7A: the Reply Language word and the engine base port. The word is refused unless a
        // mask in engine/vocab_mask.rs acts on it; the port is refused outside the band a claim
        // hunt can walk, and refused outright when it names the port this host itself binds.
        "replyLanguage" => value.as_str().is_some_and(|word| REPLY_LANGUAGES.contains(&word)),
        "enginePort" => value.as_u64().is_some_and(engine_port_ok),
        // Step 3.1: the engine route mode and the manual channel. The mode is one of the two words the
        // router reads; the channel is one of the five engine channels, referenced from engine so that
        // single list stays the source of truth. Both are refused outside their sets, so a stored value
        // the router cannot act on never lands in the file.
        "engineRouteMode" => value.as_str().is_some_and(|mode| ENGINE_ROUTE_MODES.contains(&mode)),
        "manualEngineChannel" => value.as_str().is_some_and(|ch| crate::engine::ENGINE_CHANNELS.contains(&ch)),
        // Step 5: the while-writing mode. Only the three names the composer and runner act on are
        // stored; anything else is a promise no request path can keep, so it is refused at the door.
        "whileWriting" => value.as_str().is_some_and(|mode| WHILE_WRITING_MODES.contains(&mode)),
        "pins" => value
            .as_array()
            .is_some_and(|list| list.iter().all(|item| item.is_string())),
        // The families this window lets the agent use. An empty list is a real answer - every tool off  - 
        // and a name outside the gated families is refused, because no door reads such a switch.
        "toolPermissions" => value.as_array().is_some_and(|list| {
            list.iter().all(|item| {
                item.as_str()
                    .is_some_and(|kind| TOOL_GATE_KINDS.contains(&kind))
            })
        }),
        // The desktop switch and its allowlist (Phase 6B). Off is the default, so the key stores only a
        // plain boolean; the list may be one comma-separated string or an array of executable stems, and
        // every member must be a name the guard could ever match against what Win32 reports for a window.
        "desktopControlEnabled" => value.is_boolean(),
        "desktopAllowedApps" => value.as_str().is_some_and(process_list_ok) || value.as_array().is_some_and(|list| list.iter().all(|item| item.as_str().is_some_and(process_name_ok))),
        // The smart auto-matcher's global preferences (Phase 3.2). The thinking level is a ladder rank
        // (0..5), the budget a non-negative token count (0 = auto), the loop passes a non-negative
        // count (0 = default) and the KV mode one of the three loop modes. A value outside these bands
        // is refused so the file only ever carries what the resolver understands.
        "preferredThinkingLevel" => value.as_u64().is_some_and(|v| v <= 5),
        "preferredThinkingBudget" => value.as_u64().is_some_and(|v| v <= 262144),
        "preferredLoopPasses" => value.as_u64().is_some_and(|v| v <= 64),
        "preferredLoopKvMode" => value.as_str().is_some_and(|m| matches!(m, "per_loop" | "last_loop" | "shared")),
        // The calculator's window: the same band the moe-plan door prices (512..1 048 576 tokens),
        // so a stored figure is always a figure the dry run can answer. The KV format is one of the
        // three the price preview spells, the computer-use mode one of the two the launch budget
        // reads, and the picture switch a plain boolean.
        "calcContext" => value.as_u64().is_some_and(|v| (512..=1_048_576).contains(&v)),
        "calcKv" => value.as_str().is_some_and(|k| matches!(k, "f16" | "q8_0" | "q4_0")),
        "computerUseMode" => value.as_str().is_some_and(|m| m == "save_work" || m == "full_performance"),
        "readPictures" => value.is_boolean(),
        // The reading width is one of the two names the Appearance pane offers; a word outside the
        // pair is a measure no painter reads, so the door refuses it rather than storing it.
        "chatReadingWidth" => value.as_str().is_some_and(|v| v == "standard" || v == "wide"),
        // The stall timeout: the settings pane clamps its own field to 0..600 seconds (0 = the watch
        // off), so the stored figure is always a figure the watch in core.js can act on. A value
        // outside the band is refused rather than clamped at the door.
        "stallTimeoutS" => value.as_f64().is_some_and(|n| (0.0..=600.0).contains(&n)),
        // Inference budgets accept integer seconds only. Zero is off; every non-zero value must
        // be in the same bounded band as the CLI and the settings inputs.
        "responseTimeoutSec" | "streamIdleTimeoutSec" => {
            value.as_u64().is_some_and(|seconds| seconds == 0 || (5..=3600).contains(&seconds))
        }
        /* The fold table: an object whose every key is a bounded, separator-free section name and
           whose every value is a plain boolean. A smuggled key could never reach a painter, and a
           value no fold can act on is refused rather than stored. */
        "foldedSections" => value.as_object().is_some_and(|map| {
            map.iter().all(|(name, on)| {
                !name.is_empty()
                    && name.len() <= 64
                    && !name.contains('/')
                    && !name.contains('\\')
                    && !name.contains(':')
                    && !name.contains('.')
                    && on.is_boolean()
            })
        }),
        /* The chart gear menu: smoothing a boolean, the window a sample count inside the band the
           chart draws, and the series table an object of booleans over the known series names. */
        "chartOptions" => value.as_object().is_some_and(|map| {
            map.get("smooth").is_none_or(|v| v.is_boolean())
                && map.get("window").is_none_or(|v| v.as_u64().is_some_and(|n| (20..=2000).contains(&n)))
                && map.get("series").is_none_or(|v| v.as_object().is_some_and(|series| {
                    series.iter().all(|(name, on)| CHART_SERIES.contains(&name.as_str()) && on.is_boolean())
                }))
                && map.len() <= 3
        }),
        _ => false,
    }
}

/// The stored view choices, and nothing else from the file. A key nobody has chosen yet is simply
/// absent: the window paints its own default for it, so the answer never carries a fake value.
pub fn ui_view(state: &AppState) -> Reply {
    ok(ui_view_body(&read(state)))
}

/// Merge a patch of view choices into the shared preference file. An unknown key or a value of the
/// wrong shape is refused with the key named, so a stale request cannot write a fact no painter reads.
pub fn ui_save(body: Value, state: &AppState) -> Reply {
    let patch = match body.as_object() {
        Some(patch) => patch,
        None => return refused("the body must be an object of view choices"),
    };
    let mut merged = Map::new();
    for (key, value) in patch {
        if !UI_KEYS.contains(&key.as_str()) {
            return refused(&format!("this host stores no choice called \"{key}\""));
        }
        if !acceptable(key, value) {
            return refused(&format!("\"{key}\" was not a value this host can store"));
        }
        /* Night Stage C: a retired palette id migrates on the write, so the file converges on the
           two names the token ladder declares and no window ever reads a name back that no rule
           paints. */
        let stored_value = match key.as_str() {
            "theme" | "lastDarkTheme" | "lastLightTheme" => {
                Value::String(migrate_theme_id(value.as_str().unwrap_or_default()))
            }
            _ => value.clone(),
        };
        merged.insert(key.clone(), stored_value);
    }
    match merge_write(state, &Value::Object(merged)) {
        Ok(stored) => ok(json!({ "ok": true, "ui": ui_view_body(&stored) })),
        Err(reason) => refused(&reason),
    }
}

/// The view keys of a stored object, as a plain value. `ui_view` answers through this so the door and
/// the write report the same shape.
fn ui_view_body(stored: &Value) -> Value {
    let mut out = Map::new();
    for key in UI_KEYS {
        if let Some(value) = stored.get(key) {
            /* Night Stage C: a file written by an older window can still carry a retired palette
               name; the view migrates it on the read so every consumer sees the canonical side. */
            let out_value = match key {
                "theme" | "lastDarkTheme" | "lastLightTheme" => {
                    Value::String(migrate_theme_id(value.as_str().unwrap_or_default()))
                }
                _ => value.clone(),
            };
            out.insert(key.to_string(), out_value);
        }
    }
    Value::Object(out)
}

#[cfg(test)]
mod shape_guards {
    use super::{acceptable, merge_write, prefs_path, read, ui_save, DRAWER_BAND, SIDEBAR_BAND, THEME_IDS};
    use crate::compat::Reply;
    use crate::AppState;
    use std::fs::{create_dir_all, remove_dir_all, write};

    /// The bands are the widths this window can place, so their edges belong to them and a step outside
    /// is refused rather than clamped: a rail the layout cannot draw would otherwise be stored forever.
    #[test]
    fn a_dragged_column_is_refused_outside_the_band_it_can_be_painted_in() {
        assert!(acceptable("drawerWidth", &serde_json::json!(DRAWER_BAND.0)), "the narrow edge is paintable");
        assert!(acceptable("drawerWidth", &serde_json::json!(DRAWER_BAND.1)), "the wide edge is paintable too");
        let just_wide = DRAWER_BAND.1 + 0.5;
        assert!(!acceptable("drawerWidth", &serde_json::json!(just_wide)), "a column past the band is refused, not clamped");
        assert!(acceptable("sidebarWidth", &serde_json::json!(SIDEBAR_BAND.1)), "the other rail keeps its own edges");
        let just_narrow = SIDEBAR_BAND.0 - 0.5;
        assert!(!acceptable("sidebarWidth", &serde_json::json!(just_narrow)), "and refuses its own outside step");
        assert!(acceptable("uiZoom", &serde_json::json!(1.3)), "the top of the zoom the window can paint is stored");
        let beyond_top = 1.3 + 0.05;
        assert!(!acceptable("uiZoom", &serde_json::json!(beyond_top)), "one step above it is refused");
    }

    /// The four type dials answer for the face this window paints, so a value no painter can draw is
    /// refused at the door instead of being parked in the file every later window reads: a weight the
    /// shipped variable files carry no cut for, a word that names no cut at all, a size no settings card
    /// can hold a row at, a leading that lets the lines of a paragraph touch.
    #[test]
    fn a_type_choice_is_refused_outside_the_range_the_window_can_draw() {
        assert!(acceptable("fontWeight", &serde_json::json!(300)), "Light is the thin edge of the axes the files carry");
        assert!(acceptable("fontWeight", &serde_json::json!(700)), "and Bold the thick edge");
        assert!(!acceptable("fontWeight", &serde_json::json!(250)), "a weight below the axis is refused, not synthesised");
        assert!(!acceptable("fontWeight", &serde_json::json!("bold")), "and a weight is a number, never a word");
        assert!(acceptable("fontStyle", &serde_json::json!("italic")), "the sloped cut is a word this sheet reads");
        assert!(acceptable("fontStyle", &serde_json::json!("normal")), "and so is the upright one");
        assert!(!acceptable("fontStyle", &serde_json::json!("oblique")), "a cut no file carries is refused");
        assert!(acceptable("fontSize", &serde_json::json!(13)), "the shipped body size sits inside its band");
        assert!(!acceptable("fontSize", &serde_json::json!(9)), "a size under the ladder's own floor is refused");
        assert!(acceptable("lineHeight", &serde_json::json!(1.45)), "the token leading is inside its band");
        assert!(!acceptable("lineHeight", &serde_json::json!(0.9)), "lines that would overlap are refused");
        let dir = std::env::temp_dir().join(format!("unstrata-prefs-type-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(&state.data_dir).expect("data folder");
        write(&prefs_path(&state), &serde_json::json!({ "activeTheme": "liquid-glass" }).to_string()).expect("seed written");
        let patch = serde_json::json!({ "fontWeight": 600, "fontStyle": "italic", "fontSize": 15, "lineHeight": 1.6 });
        let stored = match merge_write(&state, &patch) {
            Ok(stored) => stored,
            Err(reason) => panic!("four type choices a window can paint land together: {reason}"),
        };
        assert_eq!(stored["fontWeight"].as_f64(), Some(600.0), "the weight is kept as the number it arrived as");
        assert_eq!(stored["fontStyle"].as_str(), Some("italic"), "the cut as the word it arrived as");
        assert_eq!(stored["fontSize"].as_f64(), Some(15.0), "the size as the number it arrived as");
        assert_eq!(stored["lineHeight"].as_f64(), Some(1.6), "and the leading as the number it arrived as");
        assert_eq!(stored["activeTheme"].as_str(), Some("liquid-glass"), "and the theme id in the same file survived them");
        let _ = remove_dir_all(&dir);
    }

    /// The Appearance pane can ask for three choices inside one frame - the weight dial dragged, the size
    /// dial dragged, Italic pressed - and the host answers each POST on its own connection. Without the file
    /// lock, two read-modify-writes interleave: one choice is lost, and the bytes left behind can be one
    /// object followed by the tail of another. The host hides that by reading the file as empty, so the
    /// failure is silent - which is exactly why it is pinned here instead of trusted.
    #[test]
    fn choices_asked_in_one_frame_all_land_in_one_object() {
        let dir = std::env::temp_dir().join(format!("unstrata-prefs-burst-{}", std::process::id()));
        let state = std::sync::Arc::new(AppState::new(dir.clone(), dir.join("data")));
        create_dir_all(&state.data_dir).expect("data folder");
        let asks = [
            serde_json::json!({ "fontWeight": 700 }),
            serde_json::json!({ "fontStyle": "italic" }),
            serde_json::json!({ "fontSize": 17 }),
            serde_json::json!({ "lineHeight": 1.6 }),
            serde_json::json!({ "railMode": true }),
        ];
        let mut workers = Vec::new();
        for ask in asks {
            let held = std::sync::Arc::clone(&state);
            workers.push(std::thread::spawn(move || merge_write(&held, &ask).is_ok()));
        }
        let answers: Vec<bool> = workers.into_iter().map(|worker| worker.join().unwrap_or(false)).collect();
        assert!(answers.iter().all(|ok| *ok), "every write of the burst was accepted");
        let text = std::fs::read_to_string(prefs_path(&state)).expect("the file is where the door says it is");
        let parsed: serde_json::Value = serde_json::from_str(&text)
            .unwrap_or_else(|why| panic!("the burst left one JSON object, not interleaved halves: {why}\n{text}"));
        for key in ["fontWeight", "fontStyle", "fontSize", "lineHeight", "railMode"] {
            assert!(parsed.get(key).is_some(), "{key} survived the burst");
        }
        assert_eq!(read(&state)["fontWeight"].as_f64(), Some(700.0), "and the reader sees the choice the pane made");
        let _ = remove_dir_all(&dir);
    }

    /// A list carries its members' kind with it: an empty one is a real answer, while a member of the
    /// wrong kind names a switch no door reads and storing it would be a promise the wire cannot keep.
    #[test]
    fn a_list_refuses_the_member_that_is_not_one_of_its_kind() {
        assert!(acceptable("pins", &serde_json::json!([])), "an empty pin list is a real answer");
        let bad_pins = serde_json::json!(["chat-1", 7]);
        assert!(!acceptable("pins", &bad_pins), "a number among the pins is refused");
        assert!(acceptable("toolPermissions", &serde_json::json!([])), "every tool off is a real answer");
        let bad_tools = serde_json::json!(["shell", "photos"]);
        assert!(!acceptable("toolPermissions", &bad_tools), "a family no door reads is refused");
    }

    /// The smart auto-matcher's global preferences (Phase 3.2): the thinking level is a ladder rank
    /// (0..5), the budget a non-negative token count (0 = auto, capped at 256k), the loop passes a
    /// non-negative count (0 = default, capped at 64), and the KV mode one of the three loop modes. A
    /// value outside these bands is refused at the door so the file only ever carries what the resolver
    /// understands, and a valid set lands and persists.
    #[test]
    fn the_auto_matcher_preferences_are_stored_within_their_bands() {
        assert!(acceptable("preferredThinkingLevel", &serde_json::json!(0)), "no reasoning is a valid rank");
        assert!(acceptable("preferredThinkingLevel", &serde_json::json!(5)), "the top of the ladder is stored");
        assert!(!acceptable("preferredThinkingLevel", &serde_json::json!(6)), "a rank past xhigh is refused");
        assert!(!acceptable("preferredThinkingLevel", &serde_json::json!("high")), "the level is a rank, not a word");
        assert!(acceptable("preferredThinkingBudget", &serde_json::json!(0)), "an auto budget is the zero value");
        assert!(acceptable("preferredThinkingBudget", &serde_json::json!(262144)), "the budget ceiling is stored");
        assert!(!acceptable("preferredThinkingBudget", &serde_json::json!(262145)), "one token past the ceiling is refused");
        assert!(acceptable("preferredLoopPasses", &serde_json::json!(0)), "no loop preference is a valid count");
        assert!(acceptable("preferredLoopPasses", &serde_json::json!(64)), "the pass ceiling is stored");
        assert!(!acceptable("preferredLoopPasses", &serde_json::json!(65)), "one pass past the ceiling is refused");
        assert!(acceptable("preferredLoopKvMode", &serde_json::json!("per_loop")), "per-loop KV is a valid mode");
        assert!(acceptable("preferredLoopKvMode", &serde_json::json!("last_loop")), "last-loop KV is a valid mode");
        assert!(acceptable("preferredLoopKvMode", &serde_json::json!("shared")), "shared KV is a valid mode");
        assert!(!acceptable("preferredLoopKvMode", &serde_json::json!("bogus")), "a mode the resolver never reads is refused");

        // The door itself: a full set of the four lands and persists; a single out-of-band value is
        // refused by name and writes nothing.
        let dir = std::env::temp_dir().join(format!("unstrata-prefs-matcher-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let good = serde_json::json!({
            "preferredThinkingLevel": 5,
            "preferredThinkingBudget": 0,
            "preferredLoopPasses": 10,
            "preferredLoopKvMode": "per_loop",
        });
        let Reply::Json(stored, hyper::StatusCode::OK) = ui_save(good, &state) else { panic!("the four matcher preferences land together") };
        assert_eq!(stored["ok"], true, "the write reports ok");
        assert_eq!(stored["ui"]["preferredThinkingLevel"].as_u64(), Some(5), "the level rank is kept");
        assert_eq!(stored["ui"]["preferredLoopPasses"].as_u64(), Some(10), "the pass count is kept");
        assert_eq!(stored["ui"]["preferredLoopKvMode"].as_str(), Some("per_loop"), "the KV mode is kept");

        let bad = serde_json::json!({ "preferredThinkingLevel": 6 });
        let Reply::Json(reason, hyper::StatusCode::BAD_REQUEST) = ui_save(bad, &state) else { panic!("a rank past the ladder is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("preferredThinkingLevel"), "the refusal names the key");
        assert_eq!(read(&state)["preferredThinkingLevel"].as_u64(), Some(5), "a refused write changed nothing");
        let _ = remove_dir_all(&dir);
    }

    /// The four window-shape keys the Models screen prices with: a context inside the band the
    /// moe-plan door answers, a KV format the preview spells, a computer-use mode the launch reads
    /// and a plain boolean switch. A figure outside them is refused at the door, so the file only
    /// ever carries what the dry run can price.
    #[test]
    fn the_window_shape_keys_are_stored_within_the_bands_the_dry_run_answers() {
        assert!(acceptable("calcContext", &serde_json::json!(512)), "the narrow edge is a real window");
        assert!(acceptable("calcContext", &serde_json::json!(1_048_576)), "the wide edge is the one the calculator allows");
        assert!(!acceptable("calcContext", &serde_json::json!(511)), "a window under the band is refused");
        assert!(!acceptable("calcContext", &serde_json::json!(1_048_577)), "a window over the band is refused");
        assert!(!acceptable("calcContext", &serde_json::json!("32768")), "the window is a number, never a word");
        assert!(acceptable("calcKv", &serde_json::json!("q8_0")), "the middle format is stored");
        assert!(!acceptable("calcKv", &serde_json::json!("auto")), "the preview ladder has no Auto row");
        assert!(acceptable("computerUseMode", &serde_json::json!("full_performance")), "the loud mode is stored");
        assert!(!acceptable("computerUseMode", &serde_json::json!("turbo")), "a mode no launch reads is refused");
        assert!(acceptable("readPictures", &serde_json::json!(true)), "the switch stores its shape");
        assert!(!acceptable("readPictures", &serde_json::json!("on")), "a word is not a switch");

        // The door itself: the four land together, and one bad figure is refused by name.
        let dir = std::env::temp_dir().join(format!("unstrata-prefs-window-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let good = serde_json::json!({ "calcContext": 65536, "calcKv": "q4_0", "computerUseMode": "save_work", "readPictures": true });
        let Reply::Json(stored, hyper::StatusCode::OK) = ui_save(good, &state) else { panic!("the four window asks land together") };
        assert_eq!(stored["ui"]["calcContext"].as_u64(), Some(65536));
        assert_eq!(stored["ui"]["calcKv"].as_str(), Some("q4_0"));
        assert_eq!(stored["ui"]["computerUseMode"].as_str(), Some("save_work"));
        assert_eq!(stored["ui"]["readPictures"].as_bool(), Some(true));
        let bad = serde_json::json!({ "calcContext": 99 });
        let Reply::Json(reason, hyper::StatusCode::BAD_REQUEST) = ui_save(bad, &state) else { panic!("a window under the band is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("calcContext"), "the refusal names the key");
        assert_eq!(read(&state)["calcContext"].as_u64(), Some(65536), "a refused write changed nothing");
        let _ = remove_dir_all(&dir);
    }

    /// The stall timeout (Block 2) stores only as the seconds band the settings pane clamps its own
    /// field to: 0 turns the watch off, 600 is the top of the pane, and anything outside - or a word
    /// where the watch needs a number - is refused at the door, so the file only ever carries a
    /// figure the watch in core.js can act on.
    #[test]
    fn the_stall_timeout_stores_only_within_the_band_the_watch_reads() {
        assert!(acceptable("stallTimeoutS", &serde_json::json!(0)), "zero is the watch off");
        assert!(acceptable("stallTimeoutS", &serde_json::json!(30)), "the pane's floor is a real answer");
        assert!(acceptable("stallTimeoutS", &serde_json::json!(45)), "a figure inside the band is stored");
        assert!(acceptable("stallTimeoutS", &serde_json::json!(600)), "the top of the pane is stored");
        assert!(!acceptable("stallTimeoutS", &serde_json::json!(-1)), "a negative band is refused");
        assert!(!acceptable("stallTimeoutS", &serde_json::json!(601)), "a second past the pane is refused");
        assert!(!acceptable("stallTimeoutS", &serde_json::json!("45")), "the watch needs a number, never a word");
        assert!(!acceptable("stallTimeoutS", &serde_json::json!(null)), "an absent figure is not stored as one");

        // The door itself: the figure lands, and a refused write changes nothing.
        let dir = std::env::temp_dir().join(format!("unstrata-prefs-stall-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let good = serde_json::json!({ "stallTimeoutS": 45 });
        let Reply::Json(stored, hyper::StatusCode::OK) = ui_save(good, &state) else { panic!("the stall figure lands") };
        assert_eq!(stored["ui"]["stallTimeoutS"].as_f64(), Some(45.0));
        assert_eq!(read(&state)["stallTimeoutS"].as_f64(), Some(45.0), "the file carries what the door stored");
        let bad = serde_json::json!({ "stallTimeoutS": 900 });
        let Reply::Json(reason, hyper::StatusCode::BAD_REQUEST) = ui_save(bad, &state) else { panic!("a second past the pane is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("stallTimeoutS"), "the refusal names the key");
        assert_eq!(read(&state)["stallTimeoutS"].as_f64(), Some(45.0), "a refused write changed nothing");
        let _ = remove_dir_all(&dir);
    }

    #[test]
    fn inference_timeout_prefs_have_defaults_off_and_strict_validation() {
        use super::{
            timeout_seconds, DEFAULT_RESPONSE_TIMEOUT_SEC, DEFAULT_STREAM_IDLE_TIMEOUT_SEC,
        };
        assert_eq!(DEFAULT_RESPONSE_TIMEOUT_SEC, 300);
        assert_eq!(DEFAULT_STREAM_IDLE_TIMEOUT_SEC, 120);
        let empty = serde_json::json!({});
        assert_eq!(timeout_seconds(&empty, "responseTimeoutSec", DEFAULT_RESPONSE_TIMEOUT_SEC), 300);
        assert_eq!(timeout_seconds(&empty, "streamIdleTimeoutSec", DEFAULT_STREAM_IDLE_TIMEOUT_SEC), 120);
        let stored = serde_json::json!({ "responseTimeoutSec": 0, "streamIdleTimeoutSec": 600 });
        assert_eq!(timeout_seconds(&stored, "responseTimeoutSec", 300), 0);
        assert_eq!(timeout_seconds(&stored, "streamIdleTimeoutSec", 120), 600);
        for key in ["responseTimeoutSec", "streamIdleTimeoutSec"] {
            assert!(acceptable(key, &serde_json::json!(0)));
            assert!(acceptable(key, &serde_json::json!(5)));
            assert!(acceptable(key, &serde_json::json!(3600)));
            assert!(!acceptable(key, &serde_json::json!(-1)));
            assert!(!acceptable(key, &serde_json::json!(1)));
            assert!(!acceptable(key, &serde_json::json!(3601)));
            assert!(!acceptable(key, &serde_json::json!(5.5)));
            assert!(!acceptable(key, &serde_json::json!(f64::NAN)));
            assert!(!acceptable(key, &serde_json::json!("off")));
        }
        let invalid = serde_json::json!({ "responseTimeoutSec": 3601 });
        assert_eq!(timeout_seconds(&invalid, "responseTimeoutSec", 300), 300);
    }

    /// One file holds three panes' choices. A view write has to merge into it: the theme id and the
    /// typefaces belong to other doors, and an untouched choice keeps exactly its own value.
    #[test]
    fn a_view_write_keeps_the_keys_another_pane_owns_in_the_same_file() {
        let dir = std::env::temp_dir().join(format!("unstrata-prefs-merge-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let seed = serde_json::json!({ "activeTheme": "espresso", "code": "console", "uiZoom": 1.0 });
        write(&prefs_path(&state), &seed.to_string()).expect("seed written");
        let patch = serde_json::json!({ "railMode": true });
        let stored = match merge_write(&state, &patch) {
            Ok(stored) => stored,
            Err(reason) => panic!("a view choice this host can store lands: {reason}"),
        };
        assert_eq!(stored["activeTheme"].as_str(), Some("espresso"), "the theme id survived the view write");
        assert_eq!(stored["code"].as_str(), Some("console"), "so did the typeface of another door");
        assert_eq!(stored["railMode"].as_bool(), Some(true), "and the new choice landed beside them");
        let reread = read(&state);
        assert_eq!(reread["activeTheme"].as_str(), Some("espresso"), "the file on disk still carries them");
        assert_eq!(reread["uiZoom"].as_f64(), Some(1.0), "an untouched choice keeps its value exactly");
        let _ = remove_dir_all(&dir);
    }

    /// The chosen audio devices are stored within their bound: an id the page reported lands, "default"
    /// clears the choice back to the machine's own, and an over-length or null-byte-carrying name is
    /// refused rather than parked in the file the settings modal reads back.
    #[test]
    fn a_chosen_audio_device_lands_within_its_bound() {
        assert!(acceptable("audioInputId", &serde_json::json!("default")), "\"default\" is a real choice");
        let long_id = "d".repeat(super::DEVICE_NAME_MAX + 1);
        assert!(!acceptable("audioInputId", &serde_json::json!(long_id)), "an id past the bound is refused");
        assert!(!acceptable("audioOutputLabel", &serde_json::json!("head\u{0}set")), "a null byte in a label is refused");
        let dir = std::env::temp_dir().join(format!("unstrata-prefs-audio-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let patch = serde_json::json!({ "audioInputId": "default", "audioOutputId": "hw:out-1", "audioInputLabel": "", "audioOutputLabel": "Speakers" });
        let stored = match merge_write(&state, &patch) {
            Ok(stored) => stored,
            Err(reason) => panic!("a device choice this host can store lands: {reason}"),
        };
        assert_eq!(stored["audioInputId"].as_str(), Some("default"), "the cleared input survives");
        assert_eq!(stored["audioOutputLabel"].as_str(), Some("Speakers"), "so does the label of the chosen output");
        let reread = read(&state);
        assert_eq!(reread["audioOutputId"].as_str(), Some("hw:out-1"), "the file on disk carries the id back");
        let _ = remove_dir_all(&dir);
    }

    /// The picture-reading mode is stored only as one of the sets the reader walks.
    #[test]
    fn the_vision_mode_is_stored_within_its_set() {
        for mode in super::VISION_MODES {
            assert!(acceptable("visionFallbackMode", &serde_json::json!(mode)), "an allowed mode is stored");
        }
        assert!(!acceptable("visionFallbackMode", &serde_json::json!("off")), "a mode no reader acts on is refused");
        let dir = std::env::temp_dir().join(format!("unstrata-prefs-vision-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let patch = serde_json::json!({ "visionFallbackMode": "xray" });
        let stored = match merge_write(&state, &patch) {
            Ok(stored) => stored,
            Err(reason) => panic!("a choice this host can store lands: {reason}"),
        };
        assert_eq!(stored["visionFallbackMode"].as_str(), Some("xray"), "the mode name lands");
        let reread = read(&state);
        assert_eq!(reread["visionFallbackMode"].as_str(), Some("xray"), "the file on disk carries the mode back");
        let _ = remove_dir_all(&dir);
    }

    /// The run-side speculation switch stores only as one of the three names this host can act on,
    /// and the subagent policy switch stores only as a boolean.
    #[test]
    fn the_speculation_and_subagent_switches_store_within_their_shapes() {
        for mode in super::MTP_MODES {
            assert!(acceptable("mtpMode", &serde_json::json!(mode)), "an allowed speculation mode is stored");
        }
        assert!(!acceptable("mtpMode", &serde_json::json!("always")), "a mode neither door assembles is refused");
        assert!(acceptable("allowSubagents", &serde_json::json!(false)), "the policy switch stores its default off");
        assert!(!acceptable("allowSubagents", &serde_json::json!("off")), "a word is not a boolean");
        let dir = std::env::temp_dir().join(format!("unstrata-prefs-mtp-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let patch = serde_json::json!({ "mtpMode": "auto", "allowSubagents": false });
        let stored = match merge_write(&state, &patch) {
            Ok(stored) => stored,
            Err(reason) => panic!("a choice this host can store lands: {reason}"),
        };
        assert_eq!(stored["mtpMode"].as_str(), Some("auto"), "the mode lands as written");
        assert_eq!(stored["allowSubagents"].as_bool(), Some(false), "so does the policy switch");
        let reread = read(&state);
        assert_eq!(reread["mtpMode"].as_str(), Some("auto"), "the file on disk carries the mode back");
        let _ = remove_dir_all(&dir);
    }

    /// The while-writing mode (Step 5) stores only as one of the three names the composer and runner
    /// act on: `wait`, `after`, `live`. A word outside the set is refused, because no runner can act
    /// on it, and the round trip proves the file carries it back.
    #[test]
    fn the_while_writing_mode_is_stored_within_its_three_names() {
        for mode in super::WHILE_WRITING_MODES {
            assert!(acceptable("whileWriting", &serde_json::json!(mode)), "an allowed while-writing mode is stored");
        }
        assert!(!acceptable("whileWriting", &serde_json::json!("now")), "a word no runner acts on is refused");
        assert!(!acceptable("whileWriting", &serde_json::json!(true)), "a boolean is not a mode name");
        let dir = std::env::temp_dir().join(format!("unstrata-prefs-whilewriting-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let patch = serde_json::json!({ "whileWriting": "live" });
        let stored = match merge_write(&state, &patch) {
            Ok(stored) => stored,
            Err(reason) => panic!("a while-writing mode this host can store lands: {reason}"),
        };
        assert_eq!(stored["whileWriting"].as_str(), Some("live"), "the mode lands as written");
        let reread = read(&state);
        assert_eq!(reread["whileWriting"].as_str(), Some("live"), "the file on disk carries the mode back");
        let _ = remove_dir_all(&dir);
    }

    /// Phase UI-1: the monochrome scheme rides this door beside every other view choice. The two names
    /// the palette ladder declares land and persist; anything else is refused by name, and a scheme
    /// write never erases the type dials the Appearance pane keeps in the same file.
    #[test]
    fn the_scheme_lands_and_a_foreign_name_is_refused() {
        assert!(acceptable("scheme", &serde_json::json!("dark")), "the dark canvas is a real scheme");
        assert!(acceptable("scheme", &serde_json::json!("light")), "the light canvas is a real scheme");
        assert!(!acceptable("scheme", &serde_json::json!("neon")), "a scheme no ladder declares is refused");
        assert!(!acceptable("scheme", &serde_json::json!(true)), "a boolean is not a scheme name");
        let dir = std::env::temp_dir().join(format!("unstrata-prefs-scheme-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let patch = serde_json::json!({ "scheme": "light", "fontSize": 14.0 });
        let stored = match merge_write(&state, &patch) {
            Ok(stored) => stored,
            Err(reason) => panic!("a scheme the ladder declares lands: {reason}"),
        };
        assert_eq!(stored["scheme"].as_str(), Some("light"), "the scheme lands as written");
        assert_eq!(stored["fontSize"].as_f64(), Some(14.0), "the scheme write keeps the type dial beside it");
        let reread = read(&state);
        assert_eq!(reread["scheme"].as_str(), Some("light"), "the file on disk carries the scheme back");
        let refused = ui_save(serde_json::json!({ "scheme": "neon" }), &state);
        assert!(matches!(refused, Reply::Json(_, hyper::StatusCode::BAD_REQUEST)),
            "a foreign scheme name is refused at the door");
        assert_eq!(read(&state)["scheme"].as_str(), Some("light"), "the refusal leaves the stored scheme untouched");
        let _ = remove_dir_all(&dir);
    }

    /// The Workstation Theme Studio: all seven preset ids land and persist through the same file, and
    /// an id no ladder declares is refused by name. The two family memories ride beside them, so the
    /// quick toggle restores the exact theme each side of the canvas left off on.
    #[test]
    fn the_theme_ids_land_and_a_foreign_palette_is_refused() {
        for id in THEME_IDS {
            assert!(acceptable("theme", &serde_json::json!(id)), "the palette {id} is a real theme");
        }
        assert!(!acceptable("theme", &serde_json::json!("neon")), "a palette no ladder declares is refused");
        assert!(!acceptable("theme", &serde_json::json!(true)), "a boolean is not a palette name");
        /* Night Stage C: a retired id lands at the door; the write migrates it to the side it lived
           in, and the view carries the migrated name back. */
        assert!(acceptable("lastDarkTheme", &serde_json::json!("emerald")), "the retired dark memory lands at the door");
        assert!(acceptable("lastLightTheme", &serde_json::json!("warm-paper")), "the retired light memory lands at the door");
        assert!(!acceptable("lastDarkTheme", &serde_json::json!("neon")), "a foreign memory is refused");
        let dir = std::env::temp_dir().join(format!("unstrata-prefs-theme-{}", std::process::id()));
        let state = AppState::new(dir.clone(), dir.join("data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let landed = ui_save(serde_json::json!({
            "scheme": "dark",
            "theme": "emerald",
            "lastDarkTheme": "amber",
            "lastLightTheme": "warm-paper",
            "fontSize": 14.0
        }), &state);
        let Reply::Json(landed, status) = landed else {
            panic!("the door answers json for the studio's keys");
        };
        assert_eq!(status, hyper::StatusCode::OK, "the retired ids land through the save door");
        assert_eq!(landed["ui"]["theme"].as_str(), Some("oled-black"), "a retired dark palette migrates to the dark side");
        assert_eq!(landed["ui"]["lastDarkTheme"].as_str(), Some("oled-black"), "the dark memory migrates beside it");
        assert_eq!(landed["ui"]["lastLightTheme"].as_str(), Some("pure-white"), "the light memory migrates to the light side");
        assert_eq!(landed["ui"]["fontSize"].as_f64(), Some(14.0), "the theme write keeps the type dial beside it");
        let reread = read(&state);
        assert_eq!(reread["theme"].as_str(), Some("oled-black"), "the file on disk carries the migrated id");
        let landed2 = ui_save(serde_json::json!({ "theme": "nordic-ice", "lastDarkTheme": "emerald" }), &state);
        let Reply::Json(landed2, status2) = landed2 else {
            panic!("the door answers json for the studio's keys");
        };
        assert_eq!(status2, hyper::StatusCode::OK, "the second retired write lands too");
        assert_eq!(landed2["ui"]["theme"].as_str(), Some("oled-black"), "the view body carries the migrated palette back");
        assert_eq!(landed2["ui"]["lastDarkTheme"].as_str(), Some("oled-black"), "the view body carries the migrated memory back");
        let refused = ui_save(serde_json::json!({ "theme": "neon" }), &state);
        assert!(matches!(refused, Reply::Json(_, hyper::StatusCode::BAD_REQUEST)),
            "a foreign palette name is refused at the door");
        assert_eq!(read(&state)["theme"].as_str(), Some("oled-black"), "the refusal leaves the stored palette untouched");
        let _ = remove_dir_all(&dir);
    }
}
