//! The document's typefaces, owned by the host.
//!
//! Before this file the stacks lived in the UI: a name was written into a child selector, into a code
//! block, into the root's inline style, and a chosen face was kept in browser storage, so the next
//! launch forgot it. Here the host keeps the list of stacks, the choice, and the resolved stack for each
//! role. The UI asks `/api/fonts`, paints what came back, and writes its choice with
//! `POST /api/fonts`; nothing in a sheet names a family.

use super::prefs;
use super::{ok, refused, Reply};
use crate::AppState;
use serde_json::json;
use serde_json::Value;

/// The three roles the document paints: the interface, the transcript, and code inside the transcript.
const ROLES: [&str; 3] = ["ui", "chat", "code"];

/// A stack is a fallback chain, never one family. A machine without the first face still gets a real
/// typeface instead of the browser's default, so no choice here can leave the app unpainted.
fn options() -> Vec<Value> {
    vec![
        json!({ "id": "system", "name": "System", "kind": "text",
            "stack": "system-ui, \"Segoe UI Variable\", \"Segoe UI\", sans-serif" }),
        json!({ "id": "grotesk", "name": "Grotesk", "kind": "text",
            "stack": "\"Inter\", \"Open Sans\", \"Segoe UI Variable\", system-ui, sans-serif" }),
        json!({ "id": "serif", "name": "Serif", "kind": "text",
            "stack": "\"Iowan Old Style\", Georgia, \"Times New Roman\", serif" }),
        json!({ "id": "mono", "name": "Mono", "kind": "code",
            "stack": "\"JetBrains Mono\", \"Cascadia Code\", \"Fira Code\", Consolas, monospace" }),
        json!({ "id": "console", "name": "Console", "kind": "code",
            "stack": "Consolas, \"Cascadia Mono\", \"Courier New\", monospace" }),
    ]
}

fn default_for(role: &str) -> String {
    match role {
        "code" => "mono",
        "chat" => "system",
        _ => "grotesk",
    }
    .to_string()
}

/// A role only accepts stacks of its own kind: code faces are not for prose, prose faces are not for code.
fn accepts(role: &str, id: &str) -> bool {
    let want = if role == "code" { "code" } else { "text" };
    options().iter().any(|o| o["id"].as_str() == Some(id) && o["kind"].as_str() == Some(want))
}

/// The arbitrary family name used by the theme engine is a CSS word, not a declaration.
fn family_safe(raw: &str) -> bool {
    let text = raw.trim();
    !text.is_empty()
        && text.len() <= 64
        && text.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
        && text.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '.' | '_' | '-'))
}

fn stack_of(id: &str) -> String {
    options()
        .iter()
        .find(|o| o["id"].as_str() == Some(id))
        .and_then(|o| o["stack"].as_str())
        .unwrap_or("")
        .to_string()
}

/// The stored choice, with every role resolved to a known id. A file written by an older build, or a
/// name this host does not offer, falls back to that role's default rather than painting nothing. The
/// file itself keeps whatever else it holds - the scheme lives in the same file (./prefs.rs).
fn read_prefs(state: &AppState) -> Value {
    let stored = prefs::read(state);
    let chosen = |role: &str| -> String {
        stored[role]
            .as_str()
            .filter(|id| accepts(role, id))
            .map(String::from)
            .unwrap_or_else(|| default_for(role))
    };
    let family = stored["family"]
        .as_str()
        .map(str::trim)
        .filter(|name| family_safe(name))
        .unwrap_or("Inter")
        .to_string();
    json!({ "ui": chosen("ui"), "chat": chosen("chat"), "code": chosen("code"), "family": family })
}

fn stacks_of(prefs: &Value) -> Value {
    json!({
        "ui": stack_of(prefs["ui"].as_str().unwrap_or("")),
        "chat": stack_of(prefs["chat"].as_str().unwrap_or("")),
        "code": stack_of(prefs["code"].as_str().unwrap_or("")),
    })
}

/// The faces this release carries as FILES, in the two folders a face may come from.
///
/// `main.rs::ui_root` is the one rule for where the document lives - `UNSTRATA_V2_UI` when a verification
/// run names it, the `ui` folder beside the executable otherwise - and this reads that same folder, so a
/// face dropped into `Release\ui\fonts` is offered without anyone editing a list. The second folder is
/// `Release\data\fonts`: the faces the IMPORTED person added through Appearance, which `api/fonts.rs`
/// wrote and serves at `/api/fonts/{file}` because the data folder is outside the document root and the
/// static server must not reach it.
///
/// Each answer carries the file name, the URL an `@font-face` loads it under, and which folder it came
/// from; the family the UI registers is derived from the name, because the file name is the only spelling
/// this release controls. The data folder wins on a name both folders hold, because that is the face the
/// window actually paints.
fn local_faces(exe_dir: &std::path::Path, data_dir: &std::path::Path) -> Vec<Value> {
    let root = match std::env::var_os("UNSTRATA_V2_UI") {
        Some(named) => std::path::PathBuf::from(named),
        None => exe_dir.join("ui"),
    };
    let mut faces: Vec<Value> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for (dir, url_prefix, from) in [
        (data_dir.join("fonts"), "/api/fonts/", "imported"),
        (root.join("fonts"), "/fonts/", "shipped"),
    ] {
        let Ok(entries) = std::fs::read_dir(dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let ext = match path.extension().and_then(|e| e.to_str()) {
                Some(ext) => ext.to_ascii_lowercase(),
                None => continue,
            };
            if ext != "ttf" && ext != "otf" && ext != "woff" && ext != "woff2" {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
            // One entry per name, and the person's own copy of it: two pills spelling the same family
            // would be the dedupe bug returning through a different door.
            if seen.iter().any(|held| held == name) {
                continue;
            }
            seen.push(name.to_string());
            // The URL is a route this process answers, never a path on disk.
            faces.push(json!({ "file": name, "url": format!("{url_prefix}{name}"), "from": from }));
        }
    }
    faces.sort_by(|a, b| a["file"].as_str().unwrap_or("").cmp(b["file"].as_str().unwrap_or("")));
    faces
}

/// `GET /api/fonts` - the list the switcher renders, the stored choice, and the stacks it paints with.
pub fn fonts(state: &AppState) -> Reply {
    let prefs = read_prefs(state);
    ok(json!({
        "fonts": options(),
        "roles": ROLES,
        "ui": prefs,
        "family": prefs["family"].clone(),
        "stacks": stacks_of(&prefs),
        // The faces this release ships as files. `./src/fonts.js` registers each one as an @font-face and
        // hands the names to ./theme.js, so Appearance offers them beside Inter and Open Sans.
        "local": local_faces(&state.exe_dir, &state.data_dir),
        "note": "The host owns the stacks; the UI paints what this answer names.",
    }))
}

/// `POST /api/fonts` - store the choice. Only a role this host offers is written; anything else is
/// refused, so a stale request cannot leave the document unpainted. The write merges into the shared
/// preference file, so storing a face never erases the scheme stored beside it.
pub fn fonts_save(body: Value, state: &AppState) -> Reply {
    let patch = match body.as_object() {
        Some(patch) => patch,
        None => return refused("the body must be an object of role choices"),
    };
    let mut prefs = read_prefs(state);
    for (key, value) in patch {
        if key == "family" {
            let Some(name) = value.as_str().map(str::trim).filter(|name| family_safe(name)) else {
                return refused("the family choice must be a bounded ASCII family name");
            };
            prefs["family"] = json!(name);
            continue;
        }
        if !ROLES.contains(&key.as_str()) {
            return refused(&format!("this host paints no role called \"{key}\""));
        }
        let id = match value.as_str() {
            Some(id) => id,
            None => return refused(&format!("the choice for the {key} role must name a face this host offers")),
        };
        if !accepts(key, id) {
            return refused(&format!("this host does not offer \"{id}\" for the {key} role"));
        }
        prefs[key] = json!(id);
    }
    if let Err(reason) = prefs::merge_write(state, &prefs) {
        return refused(&reason);
    }
    // The answer resolves the choice the same way `GET /api/fonts` does: a face another door left in the
    // file that this release no longer offers has no stack of its own, so naming it without resolving would
    // hand the switcher a face it cannot paint beside an empty stack.
    let chosen = read_prefs(state);
    ok(json!({ "ok": true, "ui": chosen, "stacks": stacks_of(&chosen) }))
}

#[cfg(test)]
mod face_guards {
    use super::{default_for, fonts_save, local_faces, read_prefs, stack_of, stacks_of, Reply, Value};
    use super::prefs;
    use crate::AppState;
    use hyper::StatusCode;

    /// A face the person imported through Appearance lands in the data folder, which the static server
    /// cannot reach, so the switcher has to name the API door that serves it - and name it ONCE. Two
    /// entries spelling one file name would put two pills of one family back into the very pane this
    /// release just deduped, and a name holding both would make the pill lie about which file it paints.
    #[test]
    fn an_imported_face_is_offered_at_the_door_that_serves_it_and_only_once() {
        let root = std::env::temp_dir().join(format!("unstrata-face-list-{}", std::process::id()));
        let state = AppState::new(root.clone(), root.join("data"));
        let data_fonts = crate::api::fonts::font_dir(&state);
        assert_eq!(data_fonts, state.data_dir.join("fonts"), "the import folder is the data folder's own");
        std::fs::create_dir_all(&data_fonts).expect("the data font folder");
        std::fs::create_dir_all(root.join("ui").join("fonts")).expect("the shipped font folder of this stand");
        std::fs::write(data_fonts.join("Zeta.ttf"), b"\x00\x01\x00\x00imported").expect("an imported face");
        std::fs::write(root.join("ui").join("fonts").join("Zeta.ttf"), b"\x00\x01\x00\x00shipped").expect("a shipped twin");
        std::fs::write(root.join("ui").join("fonts").join("Alpha.woff2"), b"wOF2").expect("a shipped face");
        std::fs::write(data_fonts.join("notes.txt"), b"a note, not a face").expect("a non-font");
        let faces = local_faces(&state.exe_dir, &state.data_dir);
        let named: Vec<&Value> = faces.iter().filter(|face| face["file"].as_str() == Some("Zeta.ttf")).collect();
        assert_eq!(named.len(), 1, "one file name is one pill, whichever folder holds a copy of it");
        assert_eq!(named[0]["url"].as_str(), Some("/api/fonts/Zeta.ttf"), "the person's own copy is served by the door that reads the data folder");
        assert_eq!(named[0]["from"].as_str(), Some("imported"), "and the pane can say where it came from");
        assert!(faces.iter().all(|face| face["file"].as_str().unwrap_or("").ends_with(".ttf")
            || face["file"].as_str().unwrap_or("").ends_with(".otf")
            || face["file"].as_str().unwrap_or("").ends_with(".woff")
            || face["file"].as_str().unwrap_or("").ends_with(".woff2")), "a text file in the font folder is never offered as a face");
        if std::env::var_os("UNSTRATA_V2_UI").is_none() {
            let shipped = faces.iter().find(|face| face["file"].as_str() == Some("Alpha.woff2"));
            assert_eq!(shipped.and_then(|face| face["url"].as_str()), Some("/fonts/Alpha.woff2"), "a shipped face keeps the url the static server already answers");
            assert_eq!(shipped.and_then(|face| face["from"].as_str()), Some("shipped"), "and is named as shipped");
            let files: Vec<&str> = faces.iter().map(|face| face["file"].as_str().unwrap_or("")).collect();
            let mut sorted = files.clone();
            sorted.sort_unstable();
            assert_eq!(files, sorted, "the pills come in one order, so the pane does not reshuffle between visits");
        }
        let _ = std::fs::remove_dir_all(&root);
    }
    use std::fs::create_dir_all;

    /// A role only takes faces of its own kind, and the refusal names both the face and the role so a
    /// switcher that offers one list can say which half it got wrong.
    #[test]
    fn a_face_of_the_wrong_kind_is_refused_for_both_halves_of_the_pair() {
        let state = AppState::new(std::env::temp_dir().join("unstrata-faces-a"), std::env::temp_dir().join("unstrata-faces-a-data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let code_face = serde_json::json!({ "chat": "mono" });
        match fonts_save(code_face, &state) {
            Reply::Json(_, status) => assert_eq!(status, StatusCode::BAD_REQUEST, "a code face is not for prose"),
            _ => panic!("a refused face answers as a refusal, not as an unloaded reply"),
        }
        let prose_face = serde_json::json!({ "code": "serif" });
        match fonts_save(prose_face, &state) {
            Reply::Json(found, status) => {
                assert_eq!(status, StatusCode::BAD_REQUEST, "a prose face is not for code");
                let reason = found["error"].as_str().unwrap_or("");
                assert!(reason.contains("serif") && reason.contains("code"), "the refusal names the face and the role it was refused for");
            }
            _ => panic!("a refused face answers as a refusal, not as an unloaded reply"),
        }
    }

    /// A key that is not one of the three roles used to be ignored quietly: the request answered ok while
    /// nothing was stored, so a typo'd switcher believed it had chosen a face.
    #[test]
    fn a_role_this_host_does_not_paint_is_refused_and_names_the_key_it_refused() {
        let state = AppState::new(std::env::temp_dir().join("unstrata-faces-b"), std::env::temp_dir().join("unstrata-faces-b-data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let typo = serde_json::json!({ "uii": "grotesk" });
        match fonts_save(typo, &state) {
            Reply::Json(found, status) => {
                assert_eq!(status, StatusCode::BAD_REQUEST, "an unknown role is refused, not ignored");
                let reason = found["error"].as_str().unwrap_or("");
                assert!(reason.contains("uii"), "the refusal names the key it refused");
            }
            _ => panic!("an unknown role answers as a refusal, not as an unloaded reply"),
        }
        let number_choice = serde_json::json!({ "code": 7 });
        match fonts_save(number_choice, &state) {
            Reply::Json(_, status) => assert_eq!(status, StatusCode::BAD_REQUEST, "a role's choice must name a face"),
            _ => panic!("a non-string choice answers as a refusal, not as an unloaded reply"),
        }
    }

    /// A file written by an older build can hold a face this release no longer offers. The answer has to
    /// resolve it: the named face and the stack painted for it come from one resolution, so the switcher
    /// never sees a face with no stack beside it.
    #[test]
    fn a_stored_face_the_release_no_longer_offers_falls_back_without_losing_its_stack() {
        let root = std::env::temp_dir().join(format!("unstrata-faces-{}", std::process::id()));
        let state = AppState::new(root.clone(), root.join("data"));
        create_dir_all(&state.data_dir).expect("data folder");
        let seed = serde_json::json!({ "code": "bespoke-face" });
        match prefs::merge_write(&state, &seed) {
            Ok(_) => {},
            Err(reason) => panic!("a file this host can write lands: {reason}"),
        }
        let chosen = read_prefs(&state);
        assert_eq!(chosen["code"].as_str(), Some(default_for("code")).as_deref(), "the stale face falls back to the role default");
        let stacks = stacks_of(&chosen);
        assert_eq!(stacks["code"].as_str().unwrap_or(""), stack_of(&default_for("code")), "and the stack beside it is that default's real stack, not an empty one");
        let _ = std::fs::remove_dir_all(&root);
    }
}
