//! Extended CLI command handlers (Wave 1: engine, packs, presets, updates, directive, bridge).

use super::{err_text, split_first_word, truncate_chars, write_pref_patch, Role, SessionCtx};
use reqwest::StatusCode;
use serde_json::{json, Value};

const VISION_MODES: [&str; 3] = ["auto", "xray", "mmproj"];
const MTP_MODES: [&str; 3] = ["auto", "on", "off"];

pub(super) fn pct_encode(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

pub(super) fn parse_value_loose(raw: &str) -> Value {
    let s = raw.trim();
    serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.to_string()))
}

fn parse_host_port(base_url: &str) -> (String, u16) {
    let stripped = base_url
        .strip_prefix("http://")
        .or_else(|| base_url.strip_prefix("https://"))
        .unwrap_or(base_url);
    let authority = stripped.split('/').next().unwrap_or(stripped);
    if let Some((h, p)) = authority.rsplit_once(':') {
        if let Ok(port) = p.parse::<u16>() {
            let host = if h.is_empty() { "127.0.0.1" } else { h };
            return (host.to_string(), port);
        }
    }
    (String::from("127.0.0.1"), crate::api_port())
}

async fn decode_response(resp: reqwest::Response) -> Result<(StatusCode, Value), String> {
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    let val = serde_json::from_str::<Value>(&text)
        .unwrap_or_else(|_| json!({ "raw": truncate_chars(&text, 4000) }));
    Ok((status, val))
}

pub(super) async fn api_get(ctx: &SessionCtx, path: &str) -> Result<(StatusCode, Value), String> {
    ctx.http_get(path).await
}

pub(super) async fn api_post(
    ctx: &SessionCtx,
    path: &str,
    body: &Value,
) -> Result<(StatusCode, Value), String> {
    ctx.http_post(path, body).await
}

async fn api_delete(
    ctx: &SessionCtx,
    path: &str,
    body: Option<&Value>,
) -> Result<(StatusCode, Value), String> {
    let url = format!("{}{path}", ctx.base_url);
    let req = ctx.client.delete(&url);
    let req = match body {
        Some(v) => req.json(v),
        None => req,
    };
    let resp = ctx.auth(req).send().await.map_err(|e| e.to_string())?;
    decode_response(resp).await
}

fn sanitize_json_display(value: &Value) -> Value {
    match value {
        Value::String(text) => Value::String(super::term::sanitize_terminal_text(text)),
        Value::Array(items) => Value::Array(items.iter().map(sanitize_json_display).collect()),
        Value::Object(map) => {
            let mut clean = serde_json::Map::new();
            for (key, value) in map {
                clean.insert(super::term::sanitize_terminal_text(key), sanitize_json_display(value));
            }
            Value::Object(clean)
        }
        other => other.clone(),
    }
}

pub(super) fn print_api_result(
    ctx: &SessionCtx,
    title: &str,
    res: Result<(StatusCode, Value), String>,
) {
    let t = ctx.theme;
    let clean_title = super::term::sanitize_terminal_text(title);
    match res {
        Ok((st, val)) if st.is_success() => {
            let display = sanitize_json_display(&val);
            let pretty = serde_json::to_string_pretty(&display).unwrap_or_else(|_| display.to_string());
            let clipped = truncate_chars(&pretty, 12_000);
            let rows: Vec<String> = clipped.lines().map(String::from).collect();
            print!("{}", t.box_card(&clean_title, &rows));
        }
        Ok((st, val)) => {
            println!(
                "{}",
                t.paint(Role::Err, &format!("{clean_title}: HTTP {st} {}", err_text(&val)))
            );
        }
        Err(err) => println!(
            "{}",
            t.paint(Role::Err, &format!("{clean_title}: {}", super::term::sanitize_terminal_text(&err)))
        ),
    }
}

pub(super) fn print_engine_ext_help(ctx: &SessionCtx) {
    let t = ctx.theme;
    let rows = vec![
        String::from("  /engine [status|start|stop|restart|logs [n]|channels|route]"),
        String::from("  /engine config [show | set <k> <v> | json <obj>]"),
        String::from("  /engine profile <model>         Full GGUF ModelProfile (MoE/MTP/Loop/PLE)"),
        String::from("  /engine moe-plan <model> [ctx] [kv]  Dry-run offload plan"),
        String::from("  /engine presets [list|save <json>|apply <id>|delete <id>]"),
        String::from("  /engine model-preset <model> <json>  Save per-model launch preset"),
        String::from("  /engine packs [list|install|select|pin|channel|remove|probe|profile|custom|bench]"),
        String::from("  /engine kind [label]            Show/select managed engine kind"),
        String::from("  /engine ladder rollback         Roll back auto-ladder context step"),
        String::from("  /engine load [model] | unload   Explicit runtime load / unload"),
        String::from("  /engine reset | self-test       Hard reset or synthetic bench (<2s)"),
        String::from("  /engine fetch-models [endpoint] Query external provider model list"),
        String::from("  /engine updater [latest|progress|install <ch>|delete <ch>]"),
        String::from("  /engine updates [check|apply|progress]  App self-update"),
        String::from("  /engine reap-strays             Reap orphaned local llama-server trees"),
        String::from("  /engine ctx-refusals [clear]    Inspect/clear ctx probe refusal cache"),
        String::from("  /engine bridge <cline|opencode|claude-code>"),
    ];
    print!("{}", t.box_card("Engine Extended", &rows));
}

pub(super) async fn handle_engine_ext(ctx: &mut SessionCtx, rest: &str) -> bool {
    let (sub, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match sub {
        "help" | "-h" | "--help" => {
            print_engine_ext_help(ctx);
            true
        }
        "config" => {
            handle_engine_config(ctx, tail).await;
            true
        }
        "profile" => {
            if tail.is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /engine profile <model-path-or-name>"));
            } else {
                let res = api_post(ctx, "/api/engine/model-profile", &json!({ "model": tail })).await;
                print_api_result(ctx, "Model Profile", res);
            }
            true
        }
        "moe-plan" | "moe" => {
            handle_moe_plan(ctx, tail).await;
            true
        }
        "presets" | "preset" => {
            handle_presets(ctx, tail).await;
            true
        }
        "model-preset" => {
            let (model, raw_json) = split_first_word(tail);
            if model.is_empty() || raw_json.trim().is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /engine model-preset <model> <json-object>"));
            } else {
                match serde_json::from_str::<Value>(raw_json.trim()) {
                    Ok(set) => {
                        let res = api_post(ctx, "/api/models/preset/save", &json!({ "model": model, "set": set })).await;
                        print_api_result(ctx, "Model Preset Save", res);
                    }
                    Err(e) => println!("{}", ctx.theme.paint(Role::Err, &format!("invalid JSON: {e}"))),
                }
            }
            true
        }
        "packs" | "pack" => {
            handle_packs(ctx, tail).await;
            true
        }
        "kind" => {
            let res = if tail.is_empty() || tail == "show" {
                api_get(ctx, "/api/engine/kind").await
            } else {
                api_post(ctx, "/api/engine/kind", &json!({ "engine": tail })).await
            };
            print_api_result(ctx, "Engine Kind", res);
            true
        }
        "ladder" => {
            if tail == "rollback" {
                let res = api_post(ctx, "/api/engine/ladder/rollback", &json!({})).await;
                print_api_result(ctx, "Ladder Rollback", res);
            } else {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /engine ladder rollback"));
            }
            true
        }
        "reset" => {
            let res = api_post(ctx, "/api/engine/reset", &json!({})).await;
            print_api_result(ctx, "Engine Reset", res);
            true
        }
        "self-test" | "selftest" => {
            let res = api_post(ctx, "/api/engine/self-test", &json!({})).await;
            print_api_result(ctx, "Engine Self-Test", res);
            true
        }
        "unload" => {
            let res = api_post(ctx, "/api/models/unload", &json!({})).await;
            print_api_result(ctx, "Model Unload", res);
            true
        }
        "load" => {
            let body = if tail.is_empty() { json!({}) } else { json!({ "model": tail }) };
            let res = api_post(ctx, "/api/runtime/load", &body).await;
            print_api_result(ctx, "Runtime Load", res);
            true
        }
        "fetch-models" => {
            let body = if tail.is_empty() { json!({}) } else { json!({ "endpoint": tail }) };
            let res = api_post(ctx, "/api/engine/fetch_models", &body).await;
            print_api_result(ctx, "External Models", res);
            true
        }
        "updater" => {
            handle_updater(ctx, tail).await;
            true
        }
        "updates" => {
            handle_updates(ctx, tail).await;
            true
        }
        "reap-strays" => {
            if let Some(state) = &ctx.embedded_state {
                let reaped = crate::engine::reap_owned_strays(&state.exe_dir, &state.data_dir);
                if reaped.is_empty() {
                    println!("{}", ctx.theme.paint(Role::Ok, "no orphaned llama-server processes found"));
                } else {
                    for line in reaped {
                        println!("  {line}");
                    }
                }
            } else {
                println!("{}", ctx.theme.paint(Role::Err, "reap-strays is only available in local embedded mode"));
            }
            true
        }
        "ctx-refusals" => {
            if tail == "clear" {
                crate::engine::clear_ctx_probe_cache();
                println!("{}", ctx.theme.paint(Role::Ok, "cleared ctx probe refusal cache"));
            } else {
                let list = crate::engine::ctx_probe_refusals();
                if list.is_empty() {
                    println!("{}", ctx.theme.paint(Role::Steel, "(no cached ctx probe refusals)"));
                } else {
                    for (url, code) in list {
                        println!("  HTTP {code}  {url}");
                    }
                }
            }
            true
        }
        "bridge" => {
            handle_bridge(ctx, tail);
            true
        }
        _ => false,
    }
}

async fn handle_engine_config(ctx: &SessionCtx, tail: &str) {
    if tail.is_empty() || tail == "show" {
        print_api_result(ctx, "Engine Config", api_get(ctx, "/api/engine/config").await);
        return;
    }
    let (op, rest) = split_first_word(tail);
    let rest = rest.trim();
    match op {
        "set" => {
            let (k, v) = split_first_word(rest);
            if k.is_empty() || v.trim().is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /engine config set <key> <value>"));
                return;
            }
            let body = json!({ "set": { k: parse_value_loose(v) } });
            print_api_result(ctx, "Engine Config Set", api_post(ctx, "/api/engine/config", &body).await);
        }
        "json" => match serde_json::from_str::<Value>(rest) {
            Ok(obj) if obj.is_object() => {
                print_api_result(ctx, "Engine Config Set", api_post(ctx, "/api/engine/config", &json!({ "set": obj })).await);
            }
            Ok(_) => println!("{}", ctx.theme.paint(Role::Err, "expected a JSON object")),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &format!("invalid JSON: {e}"))),
        },
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /engine config [show | set <k> <v> | json <obj>]")),
    }
}

async fn handle_moe_plan(ctx: &SessionCtx, tail: &str) {
    if tail.is_empty() {
        println!("{}", ctx.theme.paint(Role::Err, "usage: /engine moe-plan <model> [context] [kv]"));
        return;
    }
    let (model, rest) = split_first_word(tail);
    let rest = rest.trim();
    let res = if rest.is_empty() {
        api_get(ctx, &format!("/api/engine/moe-plan?model={}", pct_encode(model))).await
    } else {
        let mut parts = rest.split_whitespace();
        let mut body = json!({ "model": model });
        if let Some(c) = parts.next() {
            if let Ok(n) = c.parse::<u64>() {
                body["context"] = json!(n);
            }
        }
        if let Some(kv) = parts.next() {
            body["kv"] = json!(kv);
        }
        api_post(ctx, "/api/engine/moe-plan", &body).await
    };
    print_api_result(ctx, "MoE Plan", res);
}

async fn handle_presets(ctx: &SessionCtx, tail: &str) {
    if tail.is_empty() || tail == "list" || tail == "show" {
        print_api_result(ctx, "Engine Presets", api_get(ctx, "/api/engine/presets").await);
        return;
    }
    let (op, rest) = split_first_word(tail);
    let rest = rest.trim();
    match op {
        "apply" if !rest.is_empty() => {
            print_api_result(ctx, "Preset Apply", api_post(ctx, "/api/engine/presets/apply", &json!({ "id": rest })).await);
        }
        "delete" | "rm" if !rest.is_empty() => {
            print_api_result(ctx, "Preset Delete", api_post(ctx, "/api/engine/presets/delete", &json!({ "id": rest })).await);
        }
        "save" if !rest.is_empty() => match serde_json::from_str::<Value>(rest) {
            Ok(v) => print_api_result(ctx, "Preset Save", api_post(ctx, "/api/engine/presets/save", &v).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &format!("invalid JSON: {e}"))),
        },
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /engine presets [list|save <json>|apply <id>|delete <id>]")),
    }
}

fn pack_bench_run_body(rest: &str) -> Result<Value, String> {
    let raw = rest.trim().strip_prefix("run").unwrap_or(rest.trim()).trim();
    if raw.starts_with("json ") || raw.starts_with('{') {
        let raw = raw.strip_prefix("json ").unwrap_or(raw);
        let body: Value = serde_json::from_str(raw).map_err(|e| format!("invalid benchmark JSON: {e}"))?;
        if !body.is_object() {
            return Err(String::from("benchmark request must be a JSON object"));
        }
        if body["binary"].as_str().unwrap_or("").trim().is_empty()
            || body["model"].as_str().unwrap_or("").trim().is_empty()
        {
            return Err(String::from("benchmark JSON needs non-empty binary and model fields"));
        }
        return Ok(body);
    }
    let mut parts = raw.split_whitespace();
    let binary = parts.next().ok_or_else(|| String::from("usage: /engine packs bench run <binary> <model> [model_arch]"))?;
    let model = parts.next().ok_or_else(|| String::from("usage: /engine packs bench run <binary> <model> [model_arch]"))?;
    let mut body = json!({ "binary": binary, "model": model });
    if let Some(arch) = parts.next() {
        body["model_arch"] = json!(arch);
    }
    if parts.next().is_some() {
        return Err(String::from("usage: /engine packs bench run <binary> <model> [model_arch]"));
    }
    Ok(body)
}

async fn handle_packs(ctx: &SessionCtx, tail: &str) {
    if tail.is_empty() || tail == "list" || tail == "show" {
        print_api_result(ctx, "Engine Packs", api_get(ctx, "/api/engine/packs").await);
        return;
    }
    let (op, rest) = split_first_word(tail);
    let args: Vec<&str> = rest.split_whitespace().collect();
    match op {
        "install" if !args.is_empty() => {
            let mut body = json!({
                "engineId": args[0],
                "channel": args.get(1).copied().unwrap_or("stable"),
            });
            if let Some(v) = args.get(2) {
                body["version"] = json!(v);
            }
            print_api_result(ctx, "Pack Install", api_post(ctx, "/api/engine/packs/install", &body).await);
        }
        "select" if !args.is_empty() => {
            let mut body = json!({ "engineId": args[0] });
            if let Some(v) = args.get(1) {
                body["version"] = json!(v);
            }
            print_api_result(ctx, "Pack Select", api_post(ctx, "/api/engine/packs/select", &body).await);
        }
        "pin" if args.len() >= 2 => {
            print_api_result(ctx, "Pack Pin", api_post(ctx, "/api/engine/packs/pin", &json!({ "engineId": args[0], "version": args[1] })).await);
        }
        "channel" if args.len() >= 2 => {
            print_api_result(ctx, "Pack Channel", api_post(ctx, "/api/engine/packs/channel", &json!({ "engineId": args[0], "channel": args[1] })).await);
        }
        "remove" | "rm" if args.len() >= 2 => {
            let body = json!({ "engineId": args[0], "version": args[1] });
            print_api_result(ctx, "Pack Remove", api_delete(ctx, "/api/engine/packs/remove", Some(&body)).await);
        }
        "probe" if !args.is_empty() => {
            let mut body = json!({ "engineId": args[0] });
            if let Some(v) = args.get(1) {
                body["version"] = json!(v);
            }
            print_api_result(ctx, "Pack Probe", api_post(ctx, "/api/engine/packs/probe", &body).await);
        }
        "profile" => {
            let (model, raw_json) = split_first_word(rest);
            if model.is_empty() || raw_json.trim().is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /engine packs profile <model> <json-object>"));
                return;
            }
            match serde_json::from_str::<Value>(raw_json.trim()) {
                Ok(set) => print_api_result(ctx, "Pack Model Profile", api_post(ctx, "/api/engine/packs/profile", &json!({ "model": model, "set": set })).await),
                Err(e) => println!("{}", ctx.theme.paint(Role::Err, &format!("invalid JSON: {e}"))),
            }
        }
        "custom" => {
            let (sub, p) = split_first_word(rest);
            match sub {
                "register" | "add" if !p.trim().is_empty() => {
                    print_api_result(ctx, "Custom Binary Register", api_post(ctx, "/api/engine/packs/custom/register", &json!({ "path": p.trim() })).await);
                }
                "remove" | "rm" | "clear" => {
                    print_api_result(ctx, "Custom Binary Remove", api_delete(ctx, "/api/engine/packs/custom", None).await);
                }
                _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /engine packs custom <register <path> | remove>")),
            }
        }
        "bench" => match args.first().copied() {
            Some("run") => match pack_bench_run_body(rest) {
                Ok(body) => print_api_result(ctx, "Pack Bench", api_post(ctx, "/api/packs/bench", &body).await),
                Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
            },
            _ => {
                let sha = args.first().copied().unwrap_or("");
                let arch = args.get(1).copied().unwrap_or("");
                let path = format!(
                    "/api/packs/bench?binarySha256={}&modelArch={}",
                    pct_encode(sha),
                    pct_encode(arch)
                );
                print_api_result(ctx, "Pack Bench View", api_get(ctx, &path).await);
            }
        },
        _ => {
            println!("{}", ctx.theme.paint(Role::Err, "usage: /engine packs [list|install <id> [ch] [ver]|select <id> [ver]|pin <id> <ver>|channel <id> <ch>|remove <id> <ver>|probe <id> [ver]|profile <m> <json>|custom register|remove|bench run <binary> <model> [arch]|bench <sha> <arch>]"));
        }
    }
}

pub(super) async fn handle_updater(ctx: &SessionCtx, tail: &str) {
    let (op, arg) = split_first_word(tail.trim());
    let arg = arg.trim();
    match op {
        "" | "latest" | "show" => {
            print_api_result(ctx, "Engine Updater Latest", api_get(ctx, "/api/engine/updater/latest").await);
        }
        "progress" | "status" => {
            print_api_result(ctx, "Engine Updater Progress", api_get(ctx, "/api/engine/updater/progress").await);
        }
        "install" if !arg.is_empty() => {
            print_api_result(ctx, "Engine Updater Install", api_post(ctx, "/api/engine/updater/install", &json!({ "channel": arg })).await);
        }
        "delete" | "rm" if !arg.is_empty() => {
            print_api_result(ctx, "Engine Updater Delete", api_post(ctx, "/api/engine/updater/delete", &json!({ "channel": arg })).await);
        }
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /engine updater [latest|progress|install <channel>|delete <channel>]")),
    }
}

pub(super) async fn handle_updates(ctx: &SessionCtx, tail: &str) {
    match tail.trim() {
        "" | "check" => print_api_result(ctx, "App Updates Check", api_get(ctx, "/api/updates/check").await),
        "apply" => print_api_result(ctx, "App Updates Apply", api_post(ctx, "/api/updates/apply", &json!({})).await),
        "progress" | "status" => print_api_result(ctx, "App Updates Progress", api_get(ctx, "/api/updates/progress").await),
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /updates [check|apply|progress]")),
    }
}

pub(super) async fn handle_directive(ctx: &SessionCtx, tail: &str) {
    let t = tail.trim();
    if t.is_empty() || t == "show" {
        print_api_result(ctx, "System Directive", api_get(ctx, "/api/directive").await);
        return;
    }
    let (op, text) = split_first_word(t);
    match op {
        "clear" => {
            print_api_result(ctx, "Directive Clear", api_post(ctx, "/api/directive", &json!({ "text": "" })).await);
        }
        "set" => {
            print_api_result(ctx, "Directive Set", api_post(ctx, "/api/directive", &json!({ "text": text })).await);
        }
        _ => {
            print_api_result(ctx, "Directive Set", api_post(ctx, "/api/directive", &json!({ "text": t })).await);
        }
    }
}

pub(super) async fn handle_app_settings(ctx: &SessionCtx, tail: &str) {
    let t = tail.trim();
    if t.is_empty() || t == "show" {
        print_api_result(ctx, "App Settings", api_get(ctx, "/api/app-settings").await);
        return;
    }
    let (op, rest) = split_first_word(t);
    match op {
        "json" => match serde_json::from_str::<Value>(rest.trim()) {
            Ok(v) if v.is_object() => {
                print_api_result(ctx, "App Settings Save", api_post(ctx, "/api/app-settings", &v).await);
            }
            Ok(_) => println!("{}", ctx.theme.paint(Role::Err, "expected a JSON object")),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &format!("invalid JSON: {e}"))),
        },
        key => {
            let val = rest.trim();
            if val.is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /config app-settings [show | <key> <value> | json <obj>]"));
                return;
            }
            let mut merged = match api_get(ctx, "/api/app-settings").await {
                Ok((st, v)) if st.is_success() && v.is_object() => v,
                _ => json!({}),
            };
            if let Some(obj) = merged.as_object_mut() {
                obj.insert(key.to_string(), parse_value_loose(val));
            }
            print_api_result(ctx, "App Settings Save", api_post(ctx, "/api/app-settings", &merged).await);
        }
    }
}

pub(super) async fn handle_pref_key(ctx: &mut SessionCtx, key: &str, val: &str) {
    let t = ctx.theme;
    match key {
        "vision-fallback" => {
            if !VISION_MODES.contains(&val) {
                println!("{}", t.paint(Role::Err, "usage: /config vision-fallback <auto|xray|mmproj>"));
                return;
            }
            match write_pref_patch(ctx, &json!({ "visionFallbackMode": val })).await {
                Ok(()) => println!("{}", t.paint(Role::Ok, &format!("visionFallbackMode = {val}"))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "mtp" => {
            if !MTP_MODES.contains(&val) {
                println!("{}", t.paint(Role::Err, "usage: /config mtp <auto|on|off>"));
                return;
            }
            match write_pref_patch(ctx, &json!({ "mtpMode": val })).await {
                Ok(()) => println!("{}", t.paint(Role::Ok, &format!("mtpMode = {val}"))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        "subagents" => {
            let enabled = match val.to_ascii_lowercase().as_str() {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                _ => {
                    println!("{}", t.paint(Role::Err, "usage: /config subagents <on|off>"));
                    return;
                }
            };
            match write_pref_patch(ctx, &json!({ "allowSubagents": enabled })).await {
                Ok(()) => println!("{}", t.paint(Role::Ok, &format!("allowSubagents = {enabled}"))),
                Err(err) => println!("{}", t.paint(Role::Err, &err)),
            }
        }
        _ => {}
    }
}

pub(super) fn handle_bridge(ctx: &SessionCtx, tail: &str) {
    let t = ctx.theme;
    let client = tail.trim();
    if client.is_empty() || matches!(client, "help" | "-h" | "--help") {
        println!("{}", t.paint(Role::Err, "usage: /bridge <cline|opencode|claude-code>"));
        return;
    }
    let (host, port) = parse_host_port(&ctx.base_url);
    match crate::headless::client_config_snippet(client, &host, port) {
        Ok(snippet) => {
            let rows: Vec<String> = snippet.lines().map(String::from).collect();
            print!("{}", t.box_card(&format!("Bridge: {client}"), &rows));
        }
        Err(err) => println!("{}", t.paint(Role::Err, &err)),
    }
}
#[cfg(test)]
mod tests {
    use super::pack_bench_run_body;
    use serde_json::json;

    #[test]
    fn benchmark_run_body_requires_binary_and_model() {
        let body = pack_bench_run_body("run C:/engine.exe C:/model.gguf qwen4exp").expect("benchmark body");
        assert_eq!(body, json!({
            "binary": "C:/engine.exe",
            "model": "C:/model.gguf",
            "model_arch": "qwen4exp"
        }));
        assert!(pack_bench_run_body("run").is_err());
        assert!(pack_bench_run_body("run C:/engine.exe").is_err());
    }

    #[test]
    fn benchmark_run_body_accepts_json_object() {
        let body = pack_bench_run_body("run json {\"binary\":\"engine.exe\",\"model\":\"model.gguf\"}").expect("json body");
        assert_eq!(body["binary"], "engine.exe");
        assert_eq!(body["model"], "model.gguf");
        assert!(pack_bench_run_body("run json []").is_err());
        assert!(pack_bench_run_body("run json {\"binary\":\"engine.exe\"}").is_err());
    }
}
