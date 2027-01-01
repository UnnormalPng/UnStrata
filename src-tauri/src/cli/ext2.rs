//! Extended CLI command handlers (Waves 2 & 3: remote models, workspaces, projects, checkpoints,
//! memories, instructions, schemas, tasks, vault ext, MCP, modules, modular tools, roles,
//! web/research ext, extract, voice, vision, desktop, diagnostics, serving, jobs, native).

use super::ext::{api_get, api_post, pct_encode, print_api_result};
use super::{err_text, split_first_word, truncate_chars, Role, SessionCtx};
use serde_json::{json, Value};
use std::time::Duration;

fn parse_json_obj(raw: &str) -> Result<Value, String> {
    let v: Value = serde_json::from_str(raw.trim()).map_err(|e| format!("invalid JSON: {e}"))?;
    if !v.is_object() {
        return Err(String::from("expected a JSON object"));
    }
    Ok(v)
}

fn parse_bool_word(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "1" | "yes" | "enable" => Some(true),
        "off" | "false" | "0" | "no" | "disable" => Some(false),
        _ => None,
    }
}

pub(super) fn print_all_ext_help(ctx: &SessionCtx) {
    let rows = vec![
        String::from("  /models [catalog|search <q>|remote <repo>|check <path>|pull <repo> <file>|status <repo> <file>|preset <m> <json>|unload|settings|local|dir [set <p>]]"),
        String::from("  /workspace | /cd [show|list|pick|clear|<path>]"),
        String::from("  /project [list|save <json>]"),
        String::from("  /checkpoint [list|diff <id> [path]|restore <id> [what]|prune [beforeMs]]"),
        String::from("  /memory [list|save <json>]"),
        String::from("  /instructions [list|save <id> <name> <incMem:true|false> <text>|save-json <json>|delete <id>]"),
        String::from("  /schema [list|save <id> <name> <schema-json>|save-json <json>|delete <id>]"),
        String::from("  /tasks [list|save <json>]   |   /turn-versions [list|save <json>]"),
        String::from("  /note [rename <cat> <n> <new>|verify <cat> <n>|delta <cat> <n>|touch <cat> <n>|links|manifest|toggle <cat> <n> <line> [expect]|toggle json <obj>]"),
        String::from("  /mcp [list|add <json>|update <json>|toggle <id> <on|off>|remove <id>|probe <id>]"),
        String::from("  /modules [list|state <id> <action>|install <json>|verify <id> [ver]|remove <id> [ver]]"),
        String::from("  /modular [list|reload|run <id> [args-json] [approve]|run-json <json>|toggle <id> <on|off>|toggle json <obj>|grant <json>]"),
        String::from("  /role [list|ask <planner|coder|critic> <task>|ask-json <json>|run <lang> <code>]"),
        String::from("  /web [search <q>|read <url>|open <url>|crawl <url> [depth] [pages]]"),
        String::from("  /research resume <session_id> <job_id>"),
        String::from("  /extract <path> [fps] [vision_mode] | json <obj>"),
        String::from("  /voice [status|transcribe <audio-path>]"),
        String::from("  /vision [config [set <json>]|inspect <x> <y> [r]|inspect json <obj>|ask <prompt>|ask json <obj>|ui-map|zoom <json>]"),
        String::from("  /desktop [status [sid tid]|inspect [win]|observe [win] [max]|act <focus|key|type|click|json> ...|action <json>]"),
        String::from("  /sys [hw|diag|metrics|drives|bench-disk <drive>|bug-report [out.md]|compaction|watch [secs]]"),
        String::from("  /serving [status|providers|agent-tools|pending|runtime|control]"),
        String::from("  /jobs [poll <id|json>|kill <id|json>]   |   /static-check <path|json>"),
        String::from("  /native [window|diff <json>|logs|tune|settings|models-settings|local|local-add <json>|local-inspect <json>|local-browse <json>|local-preview <json>|engine-export]"),
        String::from("  /updates [check|apply|progress]   /directive [show|set <t>|clear]   /bridge <cline|opencode|claude-code>"),
    ];
    print!("{}", ctx.theme.box_card("Extended CLI Commands (Waves 1-3)", &rows));
}

pub(super) async fn handle_models_ext(ctx: &SessionCtx, sub: &str, arg: &str) -> bool {
    let t = ctx.theme;
    match sub {
        "catalog" => {
            print_api_result(ctx, "Models Catalog", api_get(ctx, "/api/models/catalog").await);
            true
        }
        "search" => {
            if arg.is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /models search <query>"));
            } else {
                print_api_result(ctx, "HF GGUF Search", api_post(ctx, "/api/models/remote/search", &json!({ "q": arg })).await);
            }
            true
        }
        "remote" | "inspect" => {
            if arg.is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /models remote <owner/repo>"));
            } else {
                print_api_result(ctx, "HF Remote Repo", api_post(ctx, "/api/models/remote", &json!({ "repo": arg })).await);
            }
            true
        }
        "check" => {
            if arg.is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /models check <path-or-name>"));
            } else {
                print_api_result(ctx, "Remote Check", api_post(ctx, "/api/models/remote/check", &json!({ "path": arg })).await);
            }
            true
        }
        "pull" | "download" => {
            let trimmed = arg.trim();
            if trimmed.starts_with("json ") || trimmed.starts_with('{') {
                let raw = trimmed.strip_prefix("json ").unwrap_or(trimmed);
                match parse_json_obj(raw) {
                    Ok(body) => print_api_result(ctx, "Model Download", api_post(ctx, "/api/models/remote/download", &body).await),
                    Err(e) => println!("{}", t.paint(Role::Err, &e)),
                }
            } else {
                let (repo, file) = split_first_word(trimmed);
                if repo.is_empty() || file.trim().is_empty() {
                    println!("{}", t.paint(Role::Err, "usage: /models pull <repo> <file> | json <obj>"));
                } else {
                    let body = json!({ "repo": repo, "file": file.trim() });
                    print_api_result(ctx, "Model Download", api_post(ctx, "/api/models/remote/download", &body).await);
                }
            }
            true
        }
        "status" | "download-status" => {
            let (repo, file) = split_first_word(arg);
            if repo.is_empty() || file.trim().is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /models status <repo> <file>"));
            } else {
                let body = json!({ "repo": repo, "file": file.trim() });
                print_api_result(ctx, "Download Status", api_post(ctx, "/api/models/remote/download/status", &body).await);
            }
            true
        }
        "preset" => {
            let (model, raw_json) = split_first_word(arg);
            if model.is_empty() || raw_json.trim().is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /models preset <model> <json-object>"));
            } else {
                match parse_json_obj(raw_json) {
                    Ok(set) => print_api_result(ctx, "Model Preset Save", api_post(ctx, "/api/models/preset/save", &json!({ "model": model, "set": set })).await),
                    Err(e) => println!("{}", t.paint(Role::Err, &e)),
                }
            }
            true
        }
        "unload" => {
            print_api_result(ctx, "Model Unload", api_post(ctx, "/api/models/unload", &json!({})).await);
            true
        }
        "settings" => {
            print_api_result(ctx, "Models Settings", api_get(ctx, "/api/models/settings").await);
            true
        }
        "local" => {
            print_api_result(ctx, "Local Models", api_get(ctx, "/api/local-models").await);
            true
        }
        "dir" => {
            let (op, path) = split_first_word(arg);
            if op == "set" && !path.trim().is_empty() {
                print_api_result(ctx, "Models Directory Set", api_post(ctx, "/api/storage/models-directory", &json!({ "path": path.trim() })).await);
            } else {
                print_api_result(ctx, "Models Directory", api_get(ctx, "/api/storage/models-directory").await);
            }
            true
        }
        _ => false,
    }
}

pub(super) async fn handle_workspace(ctx: &SessionCtx, rest: &str) {
    let t = rest.trim();
    match t {
        "" | "show" => print_api_result(ctx, "Workspace", api_get(ctx, "/api/workspace").await),
        "list" => print_api_result(ctx, "Workspaces", api_get(ctx, "/api/workspaces").await),
        "pick" => print_api_result(ctx, "Workspace Pick", api_post(ctx, "/api/workspace/pick", &json!({})).await),
        "clear" | "reset" => print_api_result(ctx, "Workspace Clear", api_post(ctx, "/api/workspace", &json!({ "path": "" })).await),
        _ => {
            let (op, tail) = split_first_word(t);
            let target = if op == "set" && !tail.trim().is_empty() { tail.trim() } else { t };
            let target = target.trim_matches('"');
            print_api_result(ctx, "Workspace Set", api_post(ctx, "/api/workspace", &json!({ "path": target })).await);
        }
    }
}

pub(super) async fn handle_projects(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    match op {
        "" | "list" | "show" => print_api_result(ctx, "Projects", api_get(ctx, "/api/projects").await),
        "save" | "json" if !tail.trim().is_empty() => match parse_json_obj(tail) {
            Ok(body) => print_api_result(ctx, "Project Save", api_post(ctx, "/api/projects", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
        },
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /project [list|save <json>]")),
    }
}

pub(super) async fn handle_checkpoints(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match op {
        "" | "list" | "show" => print_api_result(ctx, "Checkpoints", api_get(ctx, "/api/checkpoints").await),
        "diff" => {
            let (id, path) = split_first_word(tail);
            if id.is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /checkpoint diff <id> [path]"));
            } else {
                let body = json!({ "id": id, "path": path.trim() });
                print_api_result(ctx, "Checkpoint Diff", api_post(ctx, "/api/checkpoints/diff", &body).await);
            }
        }
        "restore" => {
            let (id, what) = split_first_word(tail);
            if id.is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /checkpoint restore <id> [files|...]"));
            } else {
                let what = if what.trim().is_empty() { "files" } else { what.trim() };
                let body = json!({ "id": id, "what": what });
                print_api_result(ctx, "Checkpoint Restore", api_post(ctx, "/api/checkpoints/restore", &body).await);
            }
        }
        "prune" => {
            let before_ms = tail.parse::<u64>().unwrap_or(0);
            print_api_result(ctx, "Checkpoint Prune", api_post(ctx, "/api/checkpoints/prune", &json!({ "beforeMs": before_ms })).await);
        }
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /checkpoint [list|diff <id> [path]|restore <id> [what]|prune [beforeMs]]")),
    }
}

pub(super) async fn handle_memories(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    match op {
        "" | "list" | "show" => print_api_result(ctx, "Memories", api_get(ctx, "/api/memories").await),
        "save" | "json" if !tail.trim().is_empty() => match parse_json_obj(tail) {
            Ok(body) => print_api_result(ctx, "Memory Save", api_post(ctx, "/api/memories/save", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
        },
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /memory [list|save <json>]")),
    }
}

pub(super) async fn handle_instructions(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match op {
        "" | "list" | "show" => print_api_result(ctx, "Instructions", api_get(ctx, "/api/instructions").await),
        "save-json" if !tail.is_empty() => match parse_json_obj(tail) {
            Ok(body) => print_api_result(ctx, "Instruction Save", api_post(ctx, "/api/instructions/save", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
        },
        "save" => {
            let (id, r1) = split_first_word(tail);
            let (name, r2) = split_first_word(r1);
            let (inc_s, text) = split_first_word(r2);
            let Some(include_memories) = parse_bool_word(inc_s) else {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /instructions save <id> <name> <true|false> <text> | save-json <json>"));
                return;
            };
            if id.is_empty() || name.is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /instructions save <id> <name> <true|false> <text>"));
                return;
            }
            let body = json!({ "id": id, "name": name, "include_memories": include_memories, "text": text });
            print_api_result(ctx, "Instruction Save", api_post(ctx, "/api/instructions/save", &body).await);
        }
        "delete" | "rm" if !tail.is_empty() => {
            print_api_result(ctx, "Instruction Delete", api_post(ctx, "/api/instructions/delete", &json!({ "id": tail })).await);
        }
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /instructions [list|save <id> <name> <true|false> <text>|save-json <json>|delete <id>]")),
    }
}

pub(super) async fn handle_schemas(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match op {
        "" | "list" | "show" => print_api_result(ctx, "Schemas", api_get(ctx, "/api/schemas").await),
        "save-json" if !tail.is_empty() => match parse_json_obj(tail) {
            Ok(body) => print_api_result(ctx, "Schema Save", api_post(ctx, "/api/schemas/save", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
        },
        "save" => {
            let (id, r1) = split_first_word(tail);
            let (name, schema_raw) = split_first_word(r1);
            if id.is_empty() || name.is_empty() || schema_raw.trim().is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /schema save <id> <name> <schema-json> | save-json <json>"));
                return;
            }
            match parse_json_obj(schema_raw) {
                Ok(schema) => {
                    let body = json!({ "id": id, "name": name, "schema": schema });
                    print_api_result(ctx, "Schema Save", api_post(ctx, "/api/schemas/save", &body).await);
                }
                Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
            }
        }
        "delete" | "rm" if !tail.is_empty() => {
            print_api_result(ctx, "Schema Delete", api_post(ctx, "/api/schemas/delete", &json!({ "id": tail })).await);
        }
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /schema [list|save <id> <name> <schema-json>|save-json <json>|delete <id>]")),
    }
}

pub(super) async fn handle_tasks(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    match op {
        "" | "list" | "show" => print_api_result(ctx, "Tasks", api_get(ctx, "/api/tasks").await),
        "save" | "json" if !tail.trim().is_empty() => match serde_json::from_str::<Value>(tail.trim()) {
            Ok(body) => print_api_result(ctx, "Tasks Save", api_post(ctx, "/api/tasks/save", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &format!("invalid JSON: {e}"))),
        },
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /tasks [list|save <json>]")),
    }
}

pub(super) async fn handle_turn_versions(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    match op {
        "" | "list" | "show" => print_api_result(ctx, "Turn Versions", api_get(ctx, "/api/turn/versions").await),
        "save" | "json" if !tail.trim().is_empty() => match serde_json::from_str::<Value>(tail.trim()) {
            Ok(body) => print_api_result(ctx, "Turn Versions Save", api_post(ctx, "/api/turn/versions/save", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &format!("invalid JSON: {e}"))),
        },
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /turn-versions [list|save <json>]")),
    }
}

pub(super) async fn handle_note_ext(ctx: &SessionCtx, rest: &str) -> bool {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match op {
        "rename" => {
            let (cat, r1) = split_first_word(tail);
            let (name, new_name) = split_first_word(r1);
            if cat.is_empty() || name.is_empty() || new_name.trim().is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /note rename <category> <name> <newName>"));
            } else {
                let body = json!({ "category": cat, "name": name, "newName": new_name.trim() });
                print_api_result(ctx, "Vault Rename", api_post(ctx, "/api/vault/rename", &body).await);
            }
            true
        }
        "verify" | "delta" | "touch" => {
            let (cat, name) = split_first_word(tail);
            if cat.is_empty() || name.trim().is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, &format!("usage: /note {op} <category> <name>")));
            } else {
                let path = format!("/api/vault/{op}");
                let body = json!({ "category": cat, "name": name.trim() });
                print_api_result(ctx, &format!("Vault {op}"), api_post(ctx, &path, &body).await);
            }
            true
        }
        "links" => {
            print_api_result(ctx, "Vault Links", api_post(ctx, "/api/vault/links", &json!({})).await);
            true
        }
        "manifest" => {
            print_api_result(ctx, "Vault Manifest", api_post(ctx, "/api/vault/manifest", &json!({})).await);
            true
        }
        "toggle" => {
            if tail.starts_with("json ") || tail.starts_with('{') {
                let raw = tail.strip_prefix("json ").unwrap_or(tail);
                match parse_json_obj(raw) {
                    Ok(body) => print_api_result(ctx, "Vault Toggle", api_post(ctx, "/api/vault/toggle", &body).await),
                    Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
                }
            } else {
                let (cat, r1) = split_first_word(tail);
                let (name, r2) = split_first_word(r1);
                let (line_s, expect) = split_first_word(r2);
                match line_s.parse::<u64>() {
                    Ok(line) if !cat.is_empty() && !name.is_empty() => {
                        let mut body = json!({ "category": cat, "name": name, "line": line });
                        if !expect.trim().is_empty() {
                            body["expect"] = json!(expect.trim_start());
                        }
                        print_api_result(ctx, "Vault Toggle", api_post(ctx, "/api/vault/toggle", &body).await);
                    }
                    _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /note toggle <category> <name> <line> [expect] | json <obj>")),
                }
            }
            true
        }
        _ => false,
    }
}

pub(super) async fn handle_mcp(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match op {
        "" | "list" | "show" => print_api_result(ctx, "MCP Servers", api_get(ctx, "/api/mcp/servers").await),
        "add" if !tail.is_empty() => match parse_json_obj(tail) {
            Ok(body) => print_api_result(ctx, "MCP Add", api_post(ctx, "/api/mcp/servers", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
        },
        "update" if !tail.is_empty() => match parse_json_obj(tail) {
            Ok(body) => print_api_result(ctx, "MCP Update", api_post(ctx, "/api/mcp/servers/update", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
        },
        "toggle" => {
            let (id, state_s) = split_first_word(tail);
            match parse_bool_word(state_s) {
                Some(enabled) if !id.is_empty() => {
                    print_api_result(ctx, "MCP Toggle", api_post(ctx, "/api/mcp/servers/toggle", &json!({ "id": id, "enabled": enabled })).await);
                }
                _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /mcp toggle <id> <on|off>")),
            }
        }
        "remove" | "rm" if !tail.is_empty() => {
            print_api_result(ctx, "MCP Remove", api_post(ctx, "/api/mcp/servers/remove", &json!({ "id": tail })).await);
        }
        "probe" if !tail.is_empty() => {
            print_api_result(ctx, "MCP Probe", api_post(ctx, "/api/mcp/servers/probe", &json!({ "id": tail })).await);
        }
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /mcp [list|add <json>|update <json>|toggle <id> <on|off>|remove <id>|probe <id>]")),
    }
}

pub(super) async fn handle_modules(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match op {
        "" | "list" | "show" => print_api_result(ctx, "Modules", api_get(ctx, "/api/modules").await),
        "state" => {
            let (id, action) = split_first_word(tail);
            if id.is_empty() || action.trim().is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /modules state <id> <action>"));
            } else {
                print_api_result(ctx, "Module State", api_post(ctx, "/api/modules/state", &json!({ "id": id, "action": action.trim() })).await);
            }
        }
        "install" if !tail.is_empty() => match parse_json_obj(tail) {
            Ok(body) => print_api_result(ctx, "Runtime Install", api_post(ctx, "/api/modules/runtime/install", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
        },
        "verify" | "remove" | "rm" if !tail.is_empty() => {
            let (id, ver) = split_first_word(tail);
            let mut body = json!({ "id": id });
            if !ver.trim().is_empty() {
                body["version"] = json!(ver.trim());
            }
            let route = if op == "verify" {
                "/api/modules/runtime/verify"
            } else {
                "/api/modules/runtime/remove"
            };
            print_api_result(ctx, &format!("Runtime {op}"), api_post(ctx, route, &body).await);
        }
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /modules [list|state <id> <action>|install <json>|verify <id> [ver]|remove <id> [ver]]")),
    }
}

pub(super) async fn handle_modular(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match op {
        "" | "list" | "show" => print_api_result(ctx, "Modular Tools", api_get(ctx, "/api/tools/modular").await),
        "reload" => print_api_result(ctx, "Modular Reload", api_post(ctx, "/api/tools/modular/reload", &json!({})).await),
        "run-json" if !tail.is_empty() => match parse_json_obj(tail) {
            Ok(body) => print_api_result(ctx, "Modular Run", api_post(ctx, "/api/tools/modular/run", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
        },
        "run" if !tail.is_empty() => {
            let (id, r1) = split_first_word(tail);
            let r1 = r1.trim();
            let (args_raw, approval) = if let Some(stripped) = r1.strip_suffix(" approve") {
                (stripped.trim(), true)
            } else if r1 == "approve" {
                ("{}", true)
            } else if r1.is_empty() {
                ("{}", false)
            } else {
                (r1, false)
            };
            match serde_json::from_str::<Value>(args_raw) {
                Ok(args) => {
                    if approval {
                        match api_post(ctx, "/api/tools/modular/grant", &json!({ "id": id, "allowed": true })).await {
                            Ok((st, val)) if st.is_success() && val.get("ok").and_then(Value::as_bool) == Some(true) => {}
                            Ok((st, val)) => {
                                print_api_result(ctx, "Modular Grant", Ok((st, val)));
                                return;
                            }
                            Err(err) => {
                                println!("{}", ctx.theme.paint(Role::Err, &format!("could not record approval: {err}")));
                                return;
                            }
                        }
                    }
                    let body = json!({ "id": id, "args": args });
                    print_api_result(ctx, "Modular Run", api_post(ctx, "/api/tools/modular/run", &body).await);
                }
                Err(e) => println!("{}", ctx.theme.paint(Role::Err, &format!("invalid args JSON: {e}"))),
            }
        }
        "toggle" => {
            if tail.starts_with("json ") || tail.starts_with('{') {
                let raw = tail.strip_prefix("json ").unwrap_or(tail);
                match parse_json_obj(raw) {
                    Ok(body) => print_api_result(ctx, "Modular Toggle", api_post(ctx, "/api/tools/modular/toggle", &body).await),
                    Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
                }
            } else {
                let (id, state_s) = split_first_word(tail);
                match parse_bool_word(state_s) {
                    Some(enabled) if !id.is_empty() => {
                        print_api_result(ctx, "Modular Toggle", api_post(ctx, "/api/tools/modular/toggle", &json!({ "id": id, "enabled": enabled })).await);
                    }
                    _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /modular toggle <id> <on|off> | json <obj>")),
                }
            }
        }
        "grant" if !tail.is_empty() => match parse_json_obj(tail) {
            Ok(body) => print_api_result(ctx, "Modular Grant", api_post(ctx, "/api/tools/modular/grant", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
        },
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /modular [list|reload|run <id> [args-json] [approve]|run-json <json>|toggle <id> <on|off>|grant <json>] (approve records a grant before run)")),
    }
}

pub(super) async fn handle_roles(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match op {
        "" | "list" | "show" => print_api_result(ctx, "Roles", api_get(ctx, "/api/roles").await),
        "ask-json" if !tail.is_empty() => match parse_json_obj(tail) {
            Ok(body) => print_api_result(ctx, "Role Ask", api_post(ctx, "/api/roles/ask", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
        },
        "ask" => {
            let (role, task) = split_first_word(tail);
            if role.is_empty() || task.trim().is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /role ask <planner|coder|critic> <task>"));
            } else {
                print_api_result(ctx, "Role Ask", api_post(ctx, "/api/roles/ask", &json!({ "role": role, "task": task.trim() })).await);
            }
        }
        "run" => {
            let (lang, code) = split_first_word(tail);
            if lang.is_empty() || code.trim().is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /role run <language> <code>"));
            } else {
                print_api_result(ctx, "Role Sandbox Run", api_post(ctx, "/api/roles/run", &json!({ "language": lang, "code": code })).await);
            }
        }
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /role [list|ask <planner|coder|critic> <task>|ask-json <json>|run <lang> <code>]")),
    }
}

pub(super) async fn handle_web_ext(ctx: &SessionCtx, rest: &str) -> bool {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match op {
        "search" => {
            if tail.is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /web search <query>"));
            } else {
                print_api_result(ctx, "Web Search", api_post(ctx, "/api/web/search", &json!({ "query": tail })).await);
            }
            true
        }
        "read" => {
            if tail.is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /web read <url>"));
            } else {
                print_api_result(ctx, "Web Read Page", api_post(ctx, "/api/web/read_page", &json!({ "url": tail })).await);
            }
            true
        }
        "open" => {
            if tail.is_empty() {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /web open <url>"));
            } else {
                print_api_result(ctx, "Web Open Link", api_post(ctx, "/api/web/open_link", &json!({ "url": tail })).await);
            }
            true
        }
        "crawl" => {
            let mut parts = tail.split_whitespace();
            let Some(url) = parts.next() else {
                println!("{}", ctx.theme.paint(Role::Err, "usage: /web crawl <url> [depth] [max_pages]"));
                return true;
            };
            let mut body = json!({ "url": url });
            if let Some(d) = parts.next().and_then(|s| s.parse::<u64>().ok()) {
                body["max_depth"] = json!(d);
            }
            if let Some(p) = parts.next().and_then(|s| s.parse::<u64>().ok()) {
                body["max_pages"] = json!(p);
            }
            print_api_result(ctx, "Web Crawl", api_post(ctx, "/api/web/crawl", &body).await);
            true
        }
        _ => false,
    }
}

pub(super) async fn handle_research_ext(ctx: &SessionCtx, rest: &str) -> bool {
    let (op, tail) = split_first_word(rest.trim());
    if op != "resume" {
        return false;
    }
    let (sid, jid) = split_first_word(tail);
    if sid.is_empty() || jid.trim().is_empty() {
        println!("{}", ctx.theme.paint(Role::Err, "usage: /research resume <session_id> <job_id>"));
    } else {
        let body = json!({ "session_id": sid, "job_id": jid.trim() });
        print_api_result(ctx, "Research Resume", api_post(ctx, "/api/research/resume", &body).await);
    }
    true
}

fn extract_body(rest: &str) -> Value {
    let (path, rest) = split_first_word(rest);
    let mut body = json!({ "path": path.trim_matches('"') });
    let mut parts = rest.split_whitespace();
    if let Some(fps) = parts.next() {
        body["video_fps"] = json!(fps);
    }
    if let Some(mode) = parts.next() {
        body["vision_fallback_mode"] = json!(mode);
    }
    body
}

pub(super) async fn handle_extract(ctx: &SessionCtx, rest: &str) {
    let t = rest.trim();
    if t.is_empty() {
        println!("{}", ctx.theme.paint(Role::Err, "usage: /extract <path> [fps] [vision_fallback_mode] | json <obj>"));
        return;
    }
    if t.starts_with("json ") || t.starts_with('{') {
        let raw = t.strip_prefix("json ").unwrap_or(t);
        match parse_json_obj(raw) {
            Ok(body) => print_api_result(ctx, "Extract", api_post(ctx, "/api/extract", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
        }
        return;
    }
    let body = extract_body(t);
    print_api_result(ctx, "Extract", api_post(ctx, "/api/extract", &body).await);
}

pub(super) async fn handle_voice(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    match op {
        "" | "status" | "availability" => {
            print_api_result(ctx, "Voice Availability", api_get(ctx, "/api/voice/availability").await);
        }
        "transcribe" if !tail.trim().is_empty() => {
            let p = tail.trim().trim_matches('"');
            print_api_result(ctx, "Voice Transcribe", api_post(ctx, "/api/voice/transcribe", &json!({ "path": p })).await);
        }
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /voice [status|transcribe <audio-path>]")),
    }
}

pub(super) async fn handle_vision(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match op {
        "" | "config" => {
            let (sub, raw) = split_first_word(tail);
            if matches!(sub, "set" | "json") && !raw.trim().is_empty() {
                match parse_json_obj(raw) {
                    Ok(body) => print_api_result(ctx, "Vision Config Save", api_post(ctx, "/api/vision/config", &body).await),
                    Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
                }
            } else {
                print_api_result(ctx, "Vision Config", api_get(ctx, "/api/vision/config").await);
            }
        }
        "inspect" => {
            if tail.starts_with("json ") || tail.starts_with('{') {
                let raw = tail.strip_prefix("json ").unwrap_or(tail);
                match parse_json_obj(raw) {
                    Ok(body) => print_api_result(ctx, "Vision Inspect", api_post(ctx, "/api/vision/inspect", &body).await),
                    Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
                }
            } else {
                let mut parts = tail.split_whitespace();
                let body = match (parts.next().and_then(|s| s.parse::<i64>().ok()), parts.next().and_then(|s| s.parse::<i64>().ok())) {
                    (Some(x), Some(y)) => {
                        let r = parts.next().and_then(|s| s.parse::<i64>().ok()).unwrap_or(1);
                        json!({ "sample_points": [{ "x": x, "y": y, "radius": r }] })
                    }
                    _ => json!({}),
                };
                print_api_result(ctx, "Vision Inspect", api_post(ctx, "/api/vision/inspect", &body).await);
            }
        }
        "ask" => {
            if tail.starts_with("json ") || tail.starts_with('{') {
                let raw = tail.strip_prefix("json ").unwrap_or(tail);
                match parse_json_obj(raw) {
                    Ok(body) => print_api_result(ctx, "Vision Ask", api_post(ctx, "/api/vision/ask", &body).await),
                    Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
                }
            } else {
                let prompt = if tail.is_empty() { "Describe what is on screen." } else { tail };
                print_api_result(ctx, "Vision Ask", api_post(ctx, "/api/vision/ask", &json!({ "prompt": prompt })).await);
            }
        }
        "ui-map" => print_api_result(ctx, "Vision UI Map", api_post(ctx, "/api/vision/ui-map", &json!({})).await),
        "zoom" => {
            let raw = if tail.is_empty() { "{}" } else { tail };
            match parse_json_obj(raw) {
                Ok(body) => print_api_result(ctx, "Vision UI Zoom", api_post(ctx, "/api/vision/ui-zoom", &body).await),
                Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
            }
        }
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /vision [config [set <json>]|inspect <x> <y> [r]|inspect json <obj>|ask <prompt>|ui-map|zoom <json>]")),
    }
}

fn desktop_act_body(mut body: Value, session_id: &str, turn_id: &str) -> Result<Value, String> {
    let has_session = body
        .get("sessionId")
        .or_else(|| body.get("session_id"))
        .and_then(Value::as_str)
        .is_some_and(|value| !value.trim().is_empty());
    let has_turn = body
        .get("turnId")
        .or_else(|| body.get("turn_id"))
        .or_else(|| body.get("turn"))
        .and_then(Value::as_str)
        .is_some_and(|value| !value.trim().is_empty());
    if !has_session || !has_turn {
        if turn_id.is_empty() {
            return Err(String::from("desktop act needs an open turn; run a prompt or use json with sessionId and turnId"));
        }
        if !has_session {
            body["sessionId"] = json!(session_id);
        }
        if !has_turn {
            body["turnId"] = json!(turn_id);
        }
    }
    Ok(body)
}

pub(super) async fn handle_desktop(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match op {
        "" | "status" => {
            let (sid, tid) = split_first_word(tail);
            let path = if !sid.is_empty() {
                format!("/api/desktop/status?sessionId={}&turnId={}", pct_encode(sid), pct_encode(tid.trim()))
            } else {
                String::from("/api/desktop/status")
            };
            print_api_result(ctx, "Desktop Status", api_get(ctx, &path).await);
        }
        "inspect" => {
            let body = if tail.is_empty() { json!({}) } else { json!({ "window": tail }) };
            print_api_result(ctx, "Desktop Inspect", api_post(ctx, "/api/desktop/inspect", &body).await);
        }
        "observe" => {
            if tail.starts_with('{') {
                match parse_json_obj(tail) {
                    Ok(body) => print_api_result(ctx, "Desktop Observe", api_post(ctx, "/api/desktop/observe", &body).await),
                    Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
                }
            } else {
                let mut body = json!({});
                let mut parts: Vec<&str> = tail.split_whitespace().collect();
                if let Some(last) = parts.last() {
                    if let Ok(n) = last.parse::<u64>() {
                        body["maxElements"] = json!(n);
                        parts.pop();
                    }
                }
                let win = parts.join(" ");
                if !win.is_empty() {
                    body["window"] = json!(win);
                }
                print_api_result(ctx, "Desktop Observe", api_post(ctx, "/api/desktop/observe", &body).await);
            }
        }
        "act" => {
            let (sub, arg) = split_first_word(tail);
            let body_res = match sub {
                "json" => parse_json_obj(arg),
                s if s.starts_with('{') => parse_json_obj(tail),
                "focus" if !arg.trim().is_empty() => Ok(json!({ "action": "focus_window", "window": arg.trim() })),
                "key" if !arg.trim().is_empty() => Ok(json!({ "action": "press_key", "key": arg.trim() })),
                "type" if !arg.is_empty() => Ok(json!({ "action": "type_text", "text": arg })),
                "click" if !arg.trim().is_empty() => Ok(json!({ "action": "click", "handle": arg.trim() })),
                _ => Err(String::from("usage: /desktop act <focus <win>|key <combo>|type <text>|click <handle>|json <obj>>")),
            };
            let body_res = body_res.and_then(|body| desktop_act_body(body, &ctx.session_id, &ctx.turn_id));
            match body_res {
                Ok(body) => print_api_result(ctx, "Desktop Act", api_post(ctx, "/api/desktop/act", &body).await),
                Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
            }
        }
        "action" if !tail.is_empty() => match parse_json_obj(tail) {
            Ok(body) => print_api_result(ctx, "Desktop Action", api_post(ctx, "/api/desktop/action", &body).await),
            Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
        },
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /desktop [status [sid tid]|inspect [win]|observe [win] [max]|act ...|action <json>]")),
    }
}

pub(super) async fn handle_sys_ext(ctx: &SessionCtx, rest: &str) {
    let t = ctx.theme;
    let (op, arg) = split_first_word(rest.trim());
    let arg = arg.trim();
    match op {
        "hw" | "hardware" => print_api_result(ctx, "Hardware", api_get(ctx, "/api/hardware").await),
        "diag" | "diagnostics" => print_api_result(ctx, "Diagnostics", api_get(ctx, "/api/diagnostics").await),
        "metrics" => print_api_result(ctx, "Engine Metrics", api_get(ctx, "/api/engine/metrics").await),
        "drives" => print_api_result(ctx, "Disk Drives", api_get(ctx, "/api/disk/drives").await),
        "bench-disk" => {
            if arg.is_empty() {
                println!("{}", t.paint(Role::Err, "usage: /sys bench-disk <drive>"));
            } else {
                print_api_result(ctx, "Disk Benchmark", api_post(ctx, "/api/disk/benchmark", &json!({ "drive": arg })).await);
            }
        }
        "bug-report" => match api_get(ctx, "/api/bug-report").await {
            Ok((st, val)) if st.is_success() => {
                let md = val["markdown"].as_str().unwrap_or("");
                if !arg.is_empty() {
                    let target = arg.trim_matches('"');
                    let display_target = super::term::sanitize_terminal_text(target);
                    match std::fs::write(target, md) {
                        Ok(()) => println!("{}", t.paint(Role::Ok, &format!("saved bug report -> {display_target} ({} bytes)", md.len()))),
                        Err(e) => println!("{}", t.paint(Role::Err, &format!("write {display_target}: {}", super::term::sanitize_terminal_text(&e.to_string())))),
                    }
                } else {
                    let display_md = super::term::sanitize_terminal_text(md);
                    let rows: Vec<String> = truncate_chars(&display_md, 12_000).lines().map(String::from).collect();
                    print!("{}", t.box_card("Bug Report", &rows));
                }
            }
            other => print_api_result(ctx, "Bug Report", other),
        },
        "compaction" => print_api_result(ctx, "Last Compaction", api_get(ctx, "/api/chat/last-compaction").await),
        "watch" => {
            let secs = arg.parse::<u64>().unwrap_or(5).clamp(1, 60);
            for i in 1..=secs {
                match api_get(ctx, "/api/engine/metrics").await {
                    Ok((st, val)) if st.is_success() => {
                        let line = truncate_chars(&val.to_string(), 160);
                        println!("  [{i}/{secs}] {line}");
                    }
                    Ok((st, val)) => println!("  [{i}/{secs}] HTTP {st} {}", err_text(&val)),
                    Err(e) => println!("  [{i}/{secs}] {e}"),
                }
                if i < secs {
                    tokio::time::sleep(Duration::from_secs(1)).await;
                }
            }
        }
        _ => println!("{}", t.paint(Role::Err, "usage: /sys [hw|diag|metrics|drives|bench-disk <drive>|bug-report [out.md]|compaction|watch [secs]]")),
    }
}

pub(super) async fn handle_serving(ctx: &SessionCtx, rest: &str) {
    match rest.trim() {
        "" | "status" => print_api_result(ctx, "Serving", api_get(ctx, "/api/serving").await),
        "providers" => print_api_result(ctx, "Model Providers", api_get(ctx, "/api/model-providers").await),
        "agent-tools" | "tools" => print_api_result(ctx, "Agent Tools", api_get(ctx, "/api/agent/tools").await),
        "pending" => print_api_result(ctx, "Agent Pending", api_get(ctx, "/api/agent/pending").await),
        "runtime" => print_api_result(ctx, "Runtime", api_get(ctx, "/api/runtime").await),
        "control" => print_api_result(ctx, "Control Status", api_get(ctx, "/api/control/status").await),
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /serving [status|providers|agent-tools|pending|runtime|control]")),
    }
}

pub(super) async fn handle_jobs(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    let route = match op {
        "poll" => "/api/tools/job_poll",
        "kill" => "/api/tools/job_kill",
        _ => {
            println!("{}", ctx.theme.paint(Role::Err, "usage: /jobs <poll|kill> <job_id|json>"));
            return;
        }
    };
    if tail.is_empty() {
        println!("{}", ctx.theme.paint(Role::Err, &format!("usage: /jobs {op} <job_id|json>")));
        return;
    }
    let body = if tail.starts_with("json ") || tail.starts_with('{') {
        match parse_json_obj(tail.strip_prefix("json ").unwrap_or(tail)) {
            Ok(v) => v,
            Err(e) => {
                println!("{}", ctx.theme.paint(Role::Err, &e));
                return;
            }
        }
    } else {
        json!({ "job_id": tail })
    };
    print_api_result(ctx, &format!("Job {op}"), api_post(ctx, route, &body).await);
}

pub(super) async fn handle_static_check(ctx: &SessionCtx, rest: &str) {
    let tail = rest.trim();
    if tail.is_empty() {
        println!("{}", ctx.theme.paint(Role::Err, "usage: /static-check <path|json>"));
        return;
    }
    let body = if tail.starts_with("json ") || tail.starts_with('{') {
        match parse_json_obj(tail.strip_prefix("json ").unwrap_or(tail)) {
            Ok(v) => v,
            Err(e) => {
                println!("{}", ctx.theme.paint(Role::Err, &e));
                return;
            }
        }
    } else {
        json!({ "path": tail.trim_matches('"') })
    };
    print_api_result(ctx, "Static Check", api_post(ctx, "/api/tools/static_check", &body).await);
}

pub(super) async fn handle_native(ctx: &SessionCtx, rest: &str) {
    let (op, tail) = split_first_word(rest.trim());
    let tail = tail.trim();
    match op {
        "" | "window" => print_api_result(ctx, "Native Window", api_get(ctx, "/api/native/window").await),
        "logs" => print_api_result(ctx, "Native Logs", api_get(ctx, "/api/native/logs").await),
        "tune" => print_api_result(ctx, "Native Tune Effective", api_get(ctx, "/api/native/tune/effective").await),
        "settings" => print_api_result(ctx, "Native Settings", api_get(ctx, "/api/native/settings").await),
        "models-settings" => print_api_result(ctx, "Models Settings", api_get(ctx, "/api/models/settings").await),
        "local" => print_api_result(ctx, "Local Models", api_get(ctx, "/api/local-models").await),
        "engine-export" => print_api_result(ctx, "Engine Export", api_get(ctx, "/api/engine/export").await),
        "diff" | "local-add" | "local-inspect" | "local-browse" | "local-preview" => {
            let route = match op {
                "diff" => "/api/native/diff",
                "local-add" => "/api/local-models",
                "local-inspect" => "/api/local-models/inspect",
                "local-browse" => "/api/local-models/browse",
                _ => "/api/native/local/preview",
            };
            let raw = if tail.is_empty() { "{}" } else { tail };
            match parse_json_obj(raw) {
                Ok(body) => print_api_result(ctx, &format!("Native {op}"), api_post(ctx, route, &body).await),
                Err(e) => println!("{}", ctx.theme.paint(Role::Err, &e)),
            }
        }
        _ => println!("{}", ctx.theme.paint(Role::Err, "usage: /native [window|diff <json>|logs|tune|settings|models-settings|local|local-add <json>|local-inspect <json>|local-browse <json>|local-preview <json>|engine-export]")),
    }
}
#[cfg(test)]
mod tests {
    use super::{desktop_act_body, extract_body, split_first_word};
    use serde_json::json;

    #[test]
    fn desktop_act_adds_current_turn_context() {
        let body = desktop_act_body(
            json!({ "action": "click", "handle": "[e1]" }),
            "cli-1",
            "turn-2",
        ).expect("desktop body");
        assert_eq!(body["sessionId"], "cli-1");
        assert_eq!(body["turnId"], "turn-2");
        assert_eq!(body["action"], "click");
    }

    #[test]
    fn desktop_act_preserves_explicit_turn_context() {
        let body = desktop_act_body(
            json!({ "action": "type_text", "text": "hello", "sessionId": "other", "turnId": "turn-9" }),
            "cli-1",
            "turn-2",
        ).expect("desktop body");
        assert_eq!(body["sessionId"], "other");
        assert_eq!(body["turnId"], "turn-9");
    }

    #[test]
    fn desktop_act_requires_an_open_turn() {
        assert!(desktop_act_body(json!({ "action": "click" }), "cli-1", "").is_err());
    }

    #[test]
    fn extract_body_keeps_fps_as_a_cache_key_string() {
        let body = extract_body("clip.mp4 2.5 xray");
        assert_eq!(body["path"], "clip.mp4");
        assert_eq!(body["video_fps"], "2.5");
        assert_eq!(body["vision_fallback_mode"], "xray");
    }

    #[test]
    fn note_toggle_expected_text_drops_separator_whitespace() {
        let (_, r2) = split_first_word("name 12 - [ ] task");
        let (line, expect) = split_first_word(r2);
        assert_eq!(line, "12");
        assert_eq!(expect.trim_start(), "- [ ] task");
    }
}
