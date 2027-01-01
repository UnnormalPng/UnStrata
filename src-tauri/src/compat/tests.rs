    use super::*;
    use super::catalog::{GYRO_REPO, GSQ_REPO, SWIFT_REPO, UNSLOTH_REPO};
    use super::fonts::{fonts, fonts_save};
    use super::storage::{iso_utc_from_ms, now_iso, now_ms, session_path, sessions_dir};
    use super::themes::{
        active, active_id, delete, find, is_reserved, list, theme_save, themes, validate, AmbientMode,
        Base, GradientStop, Theme,
    };

    /// A Load click that names nothing means "load the weights this release already points at". The id
    /// comes from that file's own name, exactly as the catalog derives it, so the click cannot name a
    /// model nobody has on disk. When the config names no file, the refusal names the file to write and
    /// says the models folder is read-only - it never guesses a path and never writes into models.
    #[test]
    fn a_load_click_with_no_id_names_the_weights_the_run_config_points_at() {
        let dir = std::env::temp_dir().join("unstrata-load-id");
        // `AppState::new` takes exe and data separately; this test keeps them the same folder, so the
        // run config the host reads is the one in `dir` itself.
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join(engine::RUN_CONFIG_FILE),
            serde_json::json!({ "args": ["--model", "models/Deep Hacked.gguf"] }).to_string(),
        )
        .unwrap();
        let state = AppState::new(dir.clone(), dir.clone());
        match handle("POST", "/api/runtime/load", serde_json::json!({}), &state) {
            Some(Reply::Load(id)) => assert_eq!(id, "deep-hacked", "the id is the file's own stem"),
            _ => panic!("an unnamed Load must resolve to the declared weights file"),
        }
        std::fs::write(dir.join(engine::RUN_CONFIG_FILE), serde_json::json!({ "args": [] }).to_string()).unwrap();
        match handle("POST", "/api/runtime/load", serde_json::json!({}), &state) {
            Some(Reply::Json(body, _)) => {
                let text = body.to_string();
                assert!(text.contains(engine::RUN_CONFIG_FILE), "the refusal names the config to write");
                assert!(text.contains("read-only"), "the refusal says the models folder is read-only");
                assert!(!text.contains("Deep Hacked"), "the refusal invents no path");
            }
            _ => panic!("an unnamed Load with no declared weights is refused, not started"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_catalog_never_names_the_official_port() {
        let dir = std::env::temp_dir();
        let state = AppState::new(dir.clone(), dir.clone());
        let text = library(&state).to_string();
        assert!(!text.contains("47831"), "the catalog never names a foreign port");
        assert!(!text.contains("http://"), "the catalog carries no upstream address");
        assert!(library(&state)["variants"].is_array(), "variants is always an array");
    }

    /// The registry must say what this process really does. The web-search entry names no loopback
    /// bridge and no sidecar port; the retired port is assembled from parts so this test does not
    /// hold the number it searches for.
    #[test]
    fn the_tool_registry_describes_the_native_web_search() {
        let retired_port = ["4793", "6"].concat();
        let tools = agent_tools();
        assert!(
            !tools.to_string().contains(&retired_port),
            "no retired sidecar port is advertised anywhere in the registry"
        );
        let web = tools["tools"]
            .as_array()
            .and_then(|list| list.iter().find(|tool| tool["id"] == "web_search").cloned())
            .expect("web_search is registered");
        assert_eq!(
            web["endpoint"],
            "POST /api/web/search | alias POST /api/search with a web query",
            "the endpoint is a route of this app, not a loopback bridge"
        );
        let description = web["description"].as_str().expect("a description");
        assert!(description.contains("native"), "the description says the host serves it natively");
        assert!(description.contains("api.exa.ai"), "the upstream is named");
        assert!(description.contains("10 s"), "the budget is stated");
        assert!(description.contains("10 results"), "the cap is stated");
        assert!(description.contains("EXA_API_KEY"), "the key source is stated");
        assert!(description.contains("Settings -> Tools"), "the UI place the key belongs to is stated");
        // UI Overhaul 2: the description names the protocol cascade, not a single provider. The Exa-only
        // wording was a claim the host never made true - the walk ends on the keyless DuckDuckGo.
        assert!(description.contains("cascade"), "the protocol cascade is named");
        assert!(description.contains("DuckDuckGo"), "the keyless fallback is named");
        assert!(!description.contains("without a key the host answers 400"), "the Exa-only refusal claim is gone");
        assert!(!description.contains("bridge"), "no sidecar is described");
        assert_eq!(web["parameters"]["properties"]["num_results"]["maximum"], 10, "the schema cap matches the host cap");
        assert!(web["parameters"]["properties"].get("apiKey").is_some(), "a per-call key is accepted");
        assert!(web["parameters"]["properties"].get("timeout").is_none(), "the timeout is the host's, not a parameter");
    }

    /// UI Overhaul 2: the scope stamp names the real workspace root on every file-scoped tool
    /// description, leaves unscoped descriptions alone, and an empty root stamps nothing.
    #[test]
    fn the_workspace_scope_stamp_names_the_real_root() {
        let catalog = serde_json::json!({
            "tools": [
                { "id": "read_slice", "description": "Read a file inside the workspace root." },
                { "id": "web_search", "description": "Web search, served natively, no file scope." }
            ]
        });
        let stamped = crate::compat::with_workspace_scope(catalog, "C:\\some\\workspace");
        let tools = stamped["tools"].as_array().expect("tools");
        assert!(
            tools[0]["description"].as_str().expect("desc").contains("C:\\some\\workspace"),
            "the file-scoped tool carries the real root"
        );
        assert!(
            !tools[1]["description"].as_str().expect("desc").contains("workspace"),
            "the unscoped tool is left alone"
        );
        let plain = crate::compat::with_workspace_scope(
            serde_json::json!({ "tools": [{ "description": "inside the workspace root" }] }),
            "   ",
        );
        assert_eq!(
            plain["tools"][0]["description"].as_str(),
            Some("inside the workspace root"),
            "an empty root stamps nothing"
        );
    }

    /// The registry must name every route this process really serves. A tool the model cannot see is a
    /// tool it never asks for, so the slice reader, the in-process scanner, the outline scanner, the
    /// skill reader and the native extractor are checked by id, by endpoint and by the parameter the
    /// route requires.
    #[test]
    fn the_tool_registry_lists_every_native_route_this_host_serves() {
        let tools = agent_tools();
        let list = tools["tools"].as_array().expect("a tool list");
        let find = |id: &str| list.iter().find(|tool| tool["id"] == id).cloned();

        let slice = find("read_slice").expect("read_slice is registered");
        assert_eq!(slice["endpoint"], "POST /api/tools/read_slice");
        assert_eq!(slice["parameters"]["required"], serde_json::json!(["path", "start_line"]));

        // AUDIT2-T01: the write door is listed beside the read door it is aimed with, so an agent that
        // can see `42:a3f1` can also be told to change the span that address names.
        let write = find("multi_edit").expect("multi_edit is registered");
        assert_eq!(write["endpoint"], "POST /api/tools/multi_edit");
        assert_eq!(write["parameters"]["required"], serde_json::json!(["path"]));
        assert_eq!(write["parameters"]["properties"]["edits"]["maxItems"], 32, "the schema cap matches the host cap");
        assert_eq!(write["parameters"]["properties"]["edits"]["items"]["required"], serde_json::json!(["start_line_hash", "end_line_hash"]), "a span is addressed by a pair, never a bare line");
        assert!(write["description"].as_str().unwrap_or("").contains("all-or-nothing"), "the write is described as a transaction");

        let scan = find("fast_search").expect("fast_search is registered");
        assert_eq!(scan["endpoint"], "POST /api/tools/fast_search");
        assert_eq!(scan["parameters"]["required"], serde_json::json!(["query"]));

        let outline = find("file_outline").expect("file_outline is registered");
        assert_eq!(outline["endpoint"], "POST /api/tools/file_outline");
        assert_eq!(outline["parameters"]["required"], serde_json::json!(["path"]));
        assert_eq!(outline["parameters"]["properties"]["limit"]["maximum"], 300, "the schema cap matches the host cap");
        assert!(
            outline["description"].as_str().unwrap_or("").contains("without its text"),
            "the outline is described as a map, not as a dump"
        );

        let skill = find("read_skill").expect("read_skill is registered");
        assert_eq!(skill["endpoint"], "POST /api/tools/read_skill");
        assert_eq!(skill["parameters"]["required"], serde_json::json!(["name"]));

        let extract = find("doc_extract").expect("doc_extract is registered");
        assert_eq!(extract["endpoint"], "POST /api/extract", "extraction is a route of this app, not a python run");
        assert!(!extract["description"].as_str().unwrap_or("").contains("python"), "no interpreter is promised");

        // The vision tools are named by their routes, and the names the UI already binds to
        // (`desktop_inspect`, `desktop_action`) are untouched.
        let pixels = find("visual_inspect").expect("visual_inspect is registered");
        assert_eq!(pixels["endpoint"], "POST /api/vision/inspect");
        assert_eq!(
            pixels["parameters"]["properties"]["rect"]["required"],
            serde_json::json!(["x", "y", "width", "height"]),
            "a pixel read names the rectangle it reads"
        );
        let pixel_text = pixels["description"].as_str().unwrap_or("");
        assert!(pixel_text.contains("PNG"), "the pixel reply is described as an encoded image");
        assert!(
            pixel_text.contains("No model and no API key"),
            "a pixel read promises no model and no key"
        );

        let map = find("ui_map").expect("ui_map is registered");
        assert_eq!(map["endpoint"], "POST /api/vision/ui-map");
        assert!(
            map["description"].as_str().unwrap_or("").contains("650 ms"),
            "the layout read states the wait it will not exceed"
        );

        let zoom = find("ui_zoom").expect("ui_zoom is registered");
        assert_eq!(zoom["endpoint"], "POST /api/vision/ui-zoom");
        assert_eq!(zoom["parameters"]["required"], serde_json::json!(["rect"]));
        assert!(
            zoom["description"].as_str().unwrap_or("").contains("64 px"),
            "the crop a model receives is described with its padding"
        );

        assert_eq!(list.len(), 32, "thirty-two built-in tools are listed after the retired read_document duplicate was removed");
        assert!(find("read_document").is_none(), "the retired duplicate is not in the default catalog");
        assert!(find("doc_extract").is_some(), "the live document extractor remains registered");
        // Package 2: the two new doors are registered beside the write doors they belong to.
        let undo = find("undo_edit").expect("undo_edit is registered");
        assert_eq!(undo["endpoint"], "POST /api/tools/undo_edit");
        let gate = find("static_check").expect("static_check is registered");
        assert_eq!(gate["endpoint"], "POST /api/tools/static_check");
        assert_eq!(gate["parameters"]["required"], serde_json::json!(["path"]));
        // Phase 3.4A-2: the three new doors are registered and their required fields are right.
        let audit = find("diff_audit").expect("diff_audit is registered");
        assert_eq!(audit["endpoint"], "POST /api/tools/diff_audit");
        let probe = find("local_probe").expect("local_probe is registered");
        assert_eq!(probe["endpoint"], "POST /api/tools/local_probe");
        assert_eq!(probe["parameters"]["required"], serde_json::json!(["url"]));
        let checkpoint = find("task_checkpoint").expect("task_checkpoint is registered");
        assert_eq!(checkpoint["endpoint"], "POST /api/tools/task_checkpoint");
        assert_eq!(checkpoint["parameters"]["required"], serde_json::json!(["note"]));
        for id in ["web_crawl_docs", "desktop_observe", "desktop_act"] {
            let entry = find(id).expect("the Phase 6 routes are registered");
            assert_eq!(entry["enabled"], true, "a Phase 6 route is enabled by default");
            assert!(entry["endpoint"].as_str().unwrap_or("").contains("/api/"), "a Phase 6 route is served by this host");
        }
        for id in ["compute_verify", "data_probe", "sys_probe"] {
            let entry = find(id).expect("the verification tools are registered");
            assert_eq!(entry["category"], "verification", "{id} is filed under verification");
            assert_eq!(entry["enabled"], true, "{id} is enabled");
            assert_eq!(entry["parameters"]["additionalProperties"], false, "{id} refuses unknown fields");
        }
        assert_eq!(
            find("compute_verify").expect("compute_verify is registered")["endpoint"],
            "POST /api/tools/compute_verify"
        );
        assert_eq!(
            find("data_probe").expect("data_probe is registered")["parameters"]["required"],
            serde_json::json!(["path"])
        );
        assert!(!tools.to_string().contains(&["4793", "6"].concat()), "no retired sidecar port is listed");
    }

    /// The telemetry block must be measured, not declared: bytes that add up, a CPU share inside
    /// 0..100, and a GPU object that names a real card or says Unknown GPU with zero bytes.
    #[test]
    fn the_hardware_bundle_reports_measured_bytes() {
        let (state, dir) = temp_state("hardware");
        let bundle = hardware_bundle(&state);
        assert_eq!(bundle["status"], "ok", "the bundle answers ok");

        let cpu = &bundle["cpu"];
        assert!(cpu["cores"].as_u64().unwrap_or(0) >= 1, "cores come from the kernel");
        assert!(
            cpu["threads"].as_u64().unwrap_or(0) >= cpu["cores"].as_u64().unwrap_or(1),
            "threads are never fewer than cores"
        );
        let pct = cpu["usage_percent"].as_f64().expect("usage_percent exists");
        assert!((0.0..=100.0).contains(&pct), "the CPU share is a percentage: {pct}");

        let memory = &bundle["memory"];
        let total = memory["total_bytes"].as_u64().expect("total_bytes");
        let used = memory["used_bytes"].as_u64().expect("used_bytes");
        let free = memory["free_bytes"].as_u64().expect("free_bytes");
        assert_eq!(used + free, total, "used plus free is exactly the installed RAM");
        assert!(total > 1024 * 1024 * 1024, "the kernel reports a real amount of RAM: {total} bytes");
        assert!(
            (memory["totalGb"].as_f64().unwrap_or(0.0) - total as f64 / (1024.0 * 1024.0 * 1024.0)).abs() < 0.01,
            "the GiB tile figure comes from the same reading as the bytes"
        );

        let gpu = &bundle["gpu"];
        assert!(!gpu["name"].as_str().unwrap_or("").is_empty(), "the GPU object always names something");
        let vram_total = gpu["vram_total_bytes"].as_u64().expect("vram_total_bytes");
        assert!(gpu["vram_used_bytes"].as_u64().unwrap_or(0) <= vram_total, "usage cannot exceed the card");
        if vram_total > 0 {
            assert!(
                vram_total >= 256 * 1024 * 1024 && vram_total <= 1024 * 1024 * 1024 * 1024,
                "a plausible card: {vram_total} bytes"
            );
        }
        assert_eq!(bundle["telemetry"]["externalProcesses"], 0, "no child process is raised to read the hardware");
        assert_eq!(bundle["telemetry"]["wmi"], false, "no WMI is asked");
        assert_eq!(bundle["telemetry"]["powershell"], false, "no PowerShell is asked");
        assert!(!bundle["telemetry"]["gpuSource"].as_str().unwrap_or("").is_empty(), "the GPU source is named");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The collector itself: RAM adds up to the installed amount, the CPU share is a percentage, and
    /// DXGI either names a plausible card or answers None - it never invents one.
    #[cfg(windows)]
    #[test]
    fn telemetry_reads_ram_and_dxgi_without_inventing_a_card() {
        let (total, used, free) = telemetry::ram_bytes();
        assert!(total > 0, "GlobalMemoryStatusEx answered");
        assert_eq!(used + free, total, "the kernel's own numbers add up");
        let pct = telemetry::cpu_percent();
        assert!((0.0..=100.0).contains(&pct), "GetSystemTimes gives a percentage: {pct}");
        match unsafe { telemetry::gpu() } {
            None => println!("telemetry::gpu: no adapter (dxgi.dll missing or the list is empty)"),
            Some((name, total_bytes, used_bytes)) => {
                println!("telemetry::gpu: {name} | {total_bytes} bytes | {used_bytes} in use");
                assert!(!name.trim().is_empty(), "a card DXGI names has a name");
                assert!(
                    total_bytes >= 256 * 1024 * 1024 && total_bytes <= 1024 * 1024 * 1024 * 1024,
                    "the VRAM DXGI reports is plausible: {total_bytes}"
                );
                assert!(used_bytes <= total_bytes, "usage cannot exceed the card");
            }
        }
    }

    /// The reading must stay inside this process. The forbidden names are assembled from parts so
    /// this test does not hold the very strings it searches for. The tool catalog may name the
    /// shells it refuses - that is prose a model reads - but no line of code may raise one.
    #[test]
    fn the_hardware_reading_raises_no_shell() {
        let source = [
            include_str!("mod.rs"),
            include_str!("catalog.rs"),
            include_str!("storage.rs"),
            include_str!("telemetry.rs"),
        ]
        .concat();
        let shell = ["po", "wershell.exe"].concat();
        let wmi_query = ["Get", "-CimInstance"].concat();
        let cli_query = ["wm", "ic"].concat();
        let raised: Vec<String> = source
            .lines()
            .filter(|line| !line.contains("\"description\""))
            .filter(|line| line.contains(&shell) || line.contains(&wmi_query) || line.contains(&cli_query))
            .map(|line| String::from(line.trim()))
            .collect();
        assert!(raised.is_empty(), "no shell is raised outside the catalog prose: {raised:?}");
        assert!(source.contains("GlobalMemoryStatusEx"), "RAM comes from the kernel");
        assert!(source.contains("GetSystemTimes"), "CPU comes from the kernel");
        assert!(source.contains("QueryVideoMemoryInfo"), "VRAM usage comes from DXGI");
        assert!(source.contains("CreateDXGIFactory1"), "the factory is created in this process");
    }

    fn temp_state(tag: &str) -> (crate::AppState, PathBuf) {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-{tag}-{}", std::process::id()));
        // A run that failed before its own cleanup leaves its files behind, and a process id is reused
        // by the next run, so the folder is cleared before this test writes into it.
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp folder");
        let state = crate::AppState::new(dir.clone(), dir.join("data"));
        (state, dir)
    }

    /// A pack whose KV shape can be read, from the release's own weights folder. `None` when this
    /// checkout carries no weights, so the assertion that needs one simply does not run.
    fn real_weights() -> Option<PathBuf> {
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).parent().map(|p| p.join("Release").join("models"))?;
        // A vision projector and a Whisper pack carry no attention cache, so they are not weights
        // for this assertion; the same files `catalog::scan_models` hides are hidden here too.
        std::fs::read_dir(&models).ok()?.flatten().map(|e| e.path()).find(|p| {
            if p.extension().map(|x| x != "gguf").unwrap_or(true) {
                return false;
            }
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
            !stem.starts_with("mmproj") && !stem.contains("whisper")
        })
    }

    /// The Monitor's budget charges the KV cache the engine is really keeping. A stopped engine
    /// charges nothing and says the cache is not known; a pack whose header cannot be decoded is
    /// reported as unknown rather than charged a figure that looks measured; a measured cache comes
    /// out of the expert budget, so the screen never promises RAM the cache already occupies.
    #[test]
    fn the_monitor_budget_charges_the_kv_cache_the_engine_is_holding() {
        let _port_slot = engine::PortSlotGuard::acquire();
        let (state, dir) = temp_state("budget-kv");
        let off = hardware_bundle(&state);
        assert_eq!(off["budget"]["kvCacheGiB"].as_f64(), Some(0.0), "a stopped engine charges no cache");
        assert_eq!(off["budget"]["kvCacheKnown"].as_bool(), Some(false), "a stopped engine says the cache is not known");

        let sidecar = state.data_dir.join("sidecar");
        std::fs::create_dir_all(&sidecar).expect("sidecar folder");
        let write_sidecar = |model: &str| {
            let cfg = serde_json::json!({
                "args": ["--kv-resident", "32768", "--kv", "k8v4"],
                "sidecar": { "model": model }
            });
            std::fs::write(sidecar.join(format!("engine-{}.json", engine::engine_port())), cfg.to_string()).expect("sidecar config");
        };

        // A raise this process owns, over a pack this build cannot decode: unknown, charged as zero.
        let unreadable = dir.join("models").join("resident.gguf");
        std::fs::create_dir_all(dir.join("models")).expect("models folder");
        std::fs::write(&unreadable, "not a gguf header").expect("weights file");
        write_sidecar(&unreadable.display().to_string());
        state.engine_owned.store(true, std::sync::atomic::Ordering::Relaxed);
        state.mark_engine_up(true);
        let blind = hardware_bundle(&state);
        assert_eq!(blind["budget"]["kvCacheKnown"].as_bool(), Some(false), "an unreadable pack is reported as unknown");
        assert_eq!(blind["budget"]["kvCacheGiB"].as_f64(), Some(0.0), "an unknown cache is charged as nothing, never as a guess");

        let Some(weights) = real_weights() else {
            return;
        };
        write_sidecar(&weights.display().to_string());
        let on = hardware_bundle(&state);
        assert_eq!(on["budget"]["kvCacheKnown"].as_bool(), Some(true), "the shape of a real pack is measured");
        let kv = on["budget"]["kvCacheGiB"].as_f64().expect("kvCacheGiB");
        assert!(kv > 0.0, "a resident cache of a real pack costs real RAM: {kv} GiB");
        let total = on["budget"]["totalGiB"].as_f64().expect("totalGiB");
        let reserve = on["budget"]["osReserveGiB"].as_f64().expect("osReserveGiB");
        let expert = on["budget"]["expertBudgetGiB"].as_f64().expect("expertBudgetGiB");
        assert!(
            expert <= total - reserve - kv + 0.01,
            "the expert budget leaves the KV cache out: {expert} GiB of {total} with {kv} GiB of cache"
        );
        assert!(expert >= 4.0, "the floor still holds: {expert} GiB");
        assert!(
            expert <= hardware::expert_budget_gib(total, 0.0) + 0.01,
            "a cache never raises the budget above what the machine earns without it"
        );
    }

    #[test]
    fn a_loading_engine_never_reports_ready() {
        // The sidecar this test writes is named after the global engine port, and `loaded_model`
        // reads it back under the same name: a test that claims or releases the port slot in
        // between would flip the name and empty the instances row. The guard serializes the slot
        // exactly as the engine's own port tests do.
        let _port_guard = engine::PortSlotGuard::acquire();
        let (state, dir) = temp_state("status-loading");
        let models = dir.join("models");
        std::fs::create_dir_all(&models).expect("models folder");
        let weights = models.join("m.gguf");
        std::fs::write(&weights, "gguf").expect("weight file");
        let sidecar = state.data_dir.join("sidecar");
        std::fs::create_dir_all(&sidecar).expect("sidecar folder");
        std::fs::write(
            sidecar.join(format!("engine-{}.json", engine::engine_port())),
            serde_json::json!({ "sidecar": { "model": weights.display().to_string() } }).to_string(),
        )
        .expect("sidecar written");
        *state.engine_status.lock().expect("status lock") = engine::Status {
            phase: "Loading",
            note: String::from("Loading weights..."),
            pid: 0,
            started_at_ms: 0,
            config: String::from("cfg"),
            launcher: String::from("uv"),
            engine: String::from("legacy"),
        };
        let lib = library(&state);
        assert_eq!(lib["variants"][0]["state"].as_str(), Some("loading"), "the rung says Loading, not Running");
        assert!(lib["loaded"].is_string(), "the id is still carried while loading");
        let native = native(&state);
        assert_eq!(native["instances"][0]["status"].as_str(), Some("loading"), "no ready instance over a raising engine");
        assert_eq!(serving(&state)["running"].as_bool(), Some(false), "serving is not up yet");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The engine's `/metrics` sample is what the Monitor maps its tiles onto: `metrics.hardware`
    /// feeds the CPU / Disk / PCIe tiles, `metrics.live` feeds Speed and Context, `metrics.history`
    /// feeds the spark lines. With `metrics: null` every one of those read 0 while NVML and Win32
    /// were answering real numbers.
    #[test]
    fn the_metrics_block_is_the_engine_sample_the_monitor_maps() {
        let sample = serde_json::json!({
            "time": 1_700_000_000.0_f64,
            "live": { "state": "generating", "running": 1, "queued": 0, "tok_s": 34.2, "prefill_tok_s_mean": 900.0 },
            "hardware": { "cpu": 58.0, "gpu_util": 91, "gpu_mem_used": 15_000_000_000.0, "gpu_temp": 55, "gpu_power": 73.0, "gpu_pcie_rx_mb": 6.0, "disk_read_mb": 12.0, "ram_used": 33_000_000_000.0, "ram_total": 34_000_000_000.0 },
            "history": { "cpu": [50.0, 58.0], "tok_s": [30.0, 34.2], "gpu_pcie_rx_mb": [5.0, 6.0] },
            "totals": { "prompt_tokens": 1200, "output_tokens": 300, "requests": 2, "reused": 400 },
            "engine": { "expert_slots": 1200, "expert_cache_mib": 2000, "max_context": 65536 }
        });
        let m = instance_metrics(sample.clone());
        assert!(m.is_object(), "a sample becomes the instance metrics block");
        assert_eq!(m["hardware"]["cpu"].as_f64(), Some(58.0), "the CPU tile gets a measured number");
        assert_eq!(m["live"]["tok_s"].as_f64(), Some(34.2), "the Speed tile gets a measured number");
        assert_eq!(m["hardware"]["gpu_pcie_rx_mb"].as_f64(), Some(6.0), "the PCIe tile gets a measured number");
        assert!(m["history"].is_object(), "spark lines come from the sample history");
        assert_eq!(instance_metrics(Value::Null).is_null(), true, "no sample, no metrics block");
    }

    /// The badge board turns any phase it does not recognise into "Error", so an idle engine must
    /// hand it "idle" instead of the runtime word "ready", and a generating engine hands "generating".
    #[test]
    fn instance_phase_hands_the_badges_a_word_they_understand() {
        let (state, dir) = temp_state("phase-words");
        *state.engine_status.lock().expect("status lock") = engine::Status {
            phase: "Running",
            note: String::from("Engine up."),
            pid: 1,
            started_at_ms: 0,
            config: String::from("cfg"),
            launcher: String::from("uv"),
            engine: String::from("legacy"),
        };
        assert_eq!(instance_phase(&state, &serde_json::json!({ "live": { "state": "idle" } })), "idle");
        assert_eq!(instance_phase(&state, &serde_json::json!({ "live": { "state": "generating" } })), "generating");
        assert_eq!(instance_phase(&state, &serde_json::json!({ "live": { "state": "reading" } })), "reading");
        assert_eq!(instance_phase(&state, &Value::Null), "idle", "no sample is idle, never \"ready\"");
        *state.engine_status.lock().expect("status lock") = engine::Status {
            phase: "Loading",
            note: String::from("Loading weights..."),
            pid: 1,
            started_at_ms: 0,
            config: String::from("cfg"),
            launcher: String::from("uv"),
            engine: String::from("legacy"),
        };
        assert_eq!(instance_phase(&state, &Value::Null), "loading", "a raising engine is loading");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The Monitor's context fill comes from the engine's live counters, not from a hardcoded 0.
    #[test]
    fn the_context_fill_reads_the_engine_counters() {
        assert_eq!(context_used_tokens(&serde_json::json!({ "live": { "state": "generating", "prompt_tokens": 1200, "generated": 300 } })), 1500);
        assert_eq!(context_used_tokens(&serde_json::json!({ "live": { "state": "idle" }, "totals": { "prompt_tokens": 900, "output_tokens": 100 } })), 1000);
        assert_eq!(context_used_tokens(&Value::Null), 0, "no sample is no tokens, not a guess");
    }

    /// The PCIe tile shows the NVML measurement; `busActive` is the separate flag for "frames of a
    /// chat stream crossed this server in the last 2 s". Zeroing the reading is what made the bus
    /// tile look dead while the engine's own sensor reported 6 MB/s.
    #[test]
    fn the_pcie_tile_shows_the_reading_and_bus_active_is_a_separate_flag() {
        let (state, dir) = temp_state("bus-flag");
        let hw = hardware_bundle(&state);
        assert!(hw["busActive"].is_boolean(), "busActive is a flag, not a number");
        assert!(hw["gpus"][0]["pcieRxMbs"].is_number(), "the PCIe value is a measurement, always numeric");
        crate::api::mark_bus_frame();
        assert_eq!(hardware_bundle(&state)["busActive"].as_bool(), Some(true), "a frame just crossed, so the bus is active");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Task 1.1: an export is the conversation, not the wire. Thinking markers, the pinned system
    /// frame, memory routing flags and the digest must never appear in the file the user downloads.
    #[test]
    fn an_export_carries_the_turns_and_never_the_wire_noise() {
        let (state, dir) = temp_state("export-md");
        let messages = vec![
            serde_json::json!({ "role": "system", "content": "<system-directive>hidden instructions</system-directive>" }),
            serde_json::json!({ "role": "user", "content": "fix the bug\n<think>private scratch</think>" }),
            serde_json::json!({ "role": "assistant", "content": "done\n[MEMORY] routed\n[CONVERSATION_DIGEST] old turns summarized" }),
        ];
        let save = save_session(serde_json::json!({ "id": "chat-exp", "title": "Bug fix", "messages": messages }), &state);
        assert!(matches!(save, Reply::Json(ref v, _) if v["written"].as_bool() == Some(true)), "the transcript was saved");

        let Reply::Json(v, _) = export_session(&state, "chat-exp", "md") else {
            panic!("markdown export answered non-JSON");
        };
        assert_eq!(v["ok"].as_bool(), Some(true), "the export succeeded");
        assert_eq!(v["contentType"].as_str(), Some("text/markdown; charset=utf-8"));
        let body = v["body"].as_str().unwrap_or("");
        assert!(body.contains("fix the bug"), "the user turn is carried");
        assert!(body.contains("done"), "the assistant turn is carried");
        assert!(!body.contains("<system-directive>"), "the pinned system frame never leaves the app");
        assert!(!body.contains("<think>"), "the thinking channel never leaves the app");
        assert!(!body.contains("[MEMORY]"), "memory routing flags never leave the app");
        assert!(!body.contains("[CONVERSATION_DIGEST]"), "the digest never leaves the app");
        assert!(!body.contains("hidden instructions"), "system content is not exported");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Task 1.3: a correction and a deletion rewrite the transcript file, so the next prompt is
    /// built from what the user actually wants kept.
    #[test]
    fn a_message_can_be_corrected_and_removed_on_disk() {
        let (state, dir) = temp_state("messages-edit");
        let messages = vec![
            serde_json::json!({ "role": "user", "content": "first" }),
            serde_json::json!({ "role": "assistant", "content": "wrong answer" }),
            serde_json::json!({ "role": "user", "content": "second" }),
        ];
        let save = save_session(serde_json::json!({ "id": "chat-edit", "title": "Edit me", "messages": messages }), &state);
        assert!(matches!(save, Reply::Json(ref v, _) if v["written"].as_bool() == Some(true)), "saved");

        let Reply::Json(v, _) = edit_message(&state, "chat-edit", 1, serde_json::json!({ "text": "corrected answer" })) else {
            panic!("edit answered non-JSON");
        };
        assert_eq!(v["ok"].as_bool(), Some(true), "the correction was written");
        let session = read_session(&state, "chat-edit").expect("session readable").expect("session exists");
        assert_eq!(session["messages"][1]["content"].as_str(), Some("corrected answer"), "the row holds the new text");
        assert_eq!(session["messages"][1]["role"].as_str(), Some("assistant"), "the role is kept");

        let Reply::Json(v, _) = delete_message(&state, "chat-edit", 1) else {
            panic!("delete answered non-JSON");
        };
        assert_eq!(v["ok"].as_bool(), Some(true), "the row was removed");
        let session = read_session(&state, "chat-edit").expect("session readable").expect("session exists");
        assert_eq!(session["messages"].as_array().map(|a| a.len()), Some(2), "the transcript is one row shorter");
        assert_eq!(session["messages"][0]["content"].as_str(), Some("first"), "the surviving rows keep their order");

        // An empty correction is refused rather than written as a blank turn.
        assert!(matches!(edit_message(&state, "chat-edit", 0, serde_json::json!({ "text": "   " })), Reply::Json(_, StatusCode::BAD_REQUEST)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stopped_engine_reports_no_model_and_no_phantom_gigabytes() {
        let _port_slot = engine::PortSlotGuard::acquire();
        let (state, dir) = temp_state("status-stopped");
        let models = dir.join("models");
        std::fs::create_dir_all(&models).expect("models folder");
        std::fs::write(models.join("m.gguf"), "gguf").expect("weight file");
        // A sidecar left over from a crashed engine must not be read as "loaded".
        let sidecar = state.data_dir.join("sidecar");
        std::fs::create_dir_all(&sidecar).expect("sidecar folder");
        std::fs::write(
            sidecar.join(format!("engine-{}.json", engine::engine_port())),
            serde_json::json!({ "sidecar": { "model": models.join("m.gguf").display().to_string() } }).to_string(),
        )
        .expect("sidecar written");
        let lib = library(&state);
        assert_eq!(lib["status"].as_str(), Some("No model loaded"), "the screen says what is true");
        assert!(lib["loaded"].is_null(), "loaded is null while nothing serves");
        assert_eq!(lib["modelMemoryGb"].as_f64(), Some(0.0), "no phantom gigabytes before a real start");
        assert_eq!(lib["enginePortOpen"].as_bool(), Some(false), "8080 is closed");
        assert_eq!(lib["variants"][0]["state"].as_str(), Some("downloaded"), "the file is on disk as DOWNLOADED, not loaded");
        assert_eq!(lib["variants"][0]["ramNeededGb"].as_f64(), Some(0.0), "the footprint is measured from the file: a 4-byte fixture is 0 GiB, never a borrowed constant");
        assert_eq!(lib["variants"][0]["kv"]["known"].as_bool(), Some(false), "a file with no GGUF header is reported as not measured, not as a guess");
        assert_eq!(lib["variants"][0]["memoryGb"].as_f64(), Some(0.0), "nothing is resident yet");
        let native = native(&state);
        assert_eq!(native["instances"].as_array().map(|a| a.len()), Some(0), "no instance rows");
        assert_eq!(native["catalog"]["families"][0]["sizes"][0]["ram_needed_gb"].as_f64(), Some(0.0), "measured from the file, not bytes/3 and not a constant");
        assert_eq!(native["catalog"]["families"][0]["sizes"][0]["memory_gb"].as_f64(), Some(0.0), "the bundle reads memory_gb; it carries the measured number, so its fallback never prints 1 GB");
        assert_eq!(native["catalog"]["families"][0]["sizes"][0]["experts_gb"].as_f64(), Some(0.0), "no invented expert cache");
        assert_eq!(native["installed"]["models"][0]["ready"].as_bool(), Some(false), "a stopped engine is not ready");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_settings_route_answers_200_with_an_empty_object() {
        let (state, dir) = temp_state("settings-route");
        let Reply::Json(value, code) = handle("GET", "/api/settings", serde_json::json!({}), &state)
            .expect("/api/settings is answered, so the header spinner ends")
        else { panic!("the settings route answers with JSON") };
        assert_eq!(code, StatusCode::OK, "HTTP 200, not a spinner that never resolves");
        assert!(value.is_object(), "an object is returned");
        assert_eq!(value.as_object().map(|m| m.len()), Some(0), "the object is empty");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_empty_session_is_never_written_to_disk() {
        let (state, dir) = temp_state("sessions-empty");
        let reply = save_session(serde_json::json!({ "id": "chat-1", "title": "New chat", "messages": [] }), &state);
        let Reply::Json(value, code) = reply else { panic!("a save answers with JSON") };
        assert_eq!(code, StatusCode::OK, "an empty save is refused politely, not as an error page");
        assert_eq!(value["written"].as_bool(), Some(false), "nothing was written");
        assert!(!sessions_dir(&state).join("chat-1.jsonl").exists(), "no junk file appears");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_explicit_empty_replacement_persists_a_deleted_only_turn() {
        let (state, dir) = temp_state("sessions-empty-replace");
        let first = save_session(
            serde_json::json!({ "id": "chat-empty", "title": "Empty after delete", "messages": [{ "role": "user", "content": "only turn" }] }),
            &state,
        );
        assert!(matches!(first, Reply::Json(_, StatusCode::OK)));
        let reply = save_session(
            serde_json::json!({ "id": "chat-empty", "title": "Empty after delete", "messages": [], "replace": true }),
            &state,
        );
        let Reply::Json(value, _) = reply else { panic!("the replacement answers with JSON") };
        assert_eq!(value["written"].as_bool(), Some(true), "an existing session may become empty deliberately");
        let stored = read_session(&state, "chat-empty").expect("the empty session header remains").expect("session exists");
        assert_eq!(stored["messages"].as_array().map(|rows| rows.len()), Some(0), "the deleted turn stays deleted after reload");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_real_message_writes_jsonl_and_a_rename_updates_header_and_projects() {
        let (state, dir) = temp_state("sessions-rename");
        let reply = save_session(
            serde_json::json!({
                "id": "chat-9",
                "title": "First line",
                "messages": [{ "role": "user", "content": "alpha\r\nbeta" }, { "role": "assistant", "content": "gamma" }]
            }),
            &state,
        );
        let Reply::Json(value, _) = reply else { panic!("a save answers with JSON") };
        assert_eq!(value["written"].as_bool(), Some(true));
        assert_eq!(value["messages"].as_u64(), Some(2));
        let text = std::fs::read_to_string(session_path(&state, "chat-9").expect("valid test id")).expect("jsonl written");
        assert_eq!(text.lines().count(), 3, "one header line plus two messages");
        assert!(text.lines().next().unwrap().contains("\"type\":\"session\""), "the header line is first");

        let renamed = rename_session("chat-9", serde_json::json!({ "title": "Renamed chat" }), &state);
        let Reply::Json(_, _) = renamed else { panic!("a rename answers with JSON") };
        let after = std::fs::read_to_string(session_path(&state, "chat-9").expect("valid test id")).expect("jsonl rewritten");
        assert!(after.lines().next().unwrap().contains("Renamed chat"), "the header carries the new title");
        assert_eq!(after.lines().count(), 3, "messages survive the rename");
        let projects = std::fs::read_to_string(state.data_dir.join("projects.json")).expect("projects.json");
        assert!(projects.contains("Renamed chat"), "projects.json follows the rename");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn projects_reads_the_file_on_disk_and_answers_empty_when_it_is_absent() {
        let (state, dir) = temp_state("projects-file");
        let empty = projects(&state.data_dir);
        assert_eq!(empty["folders"].as_array().map(|a| a.len()), Some(0), "no file means no folders");
        assert_eq!(empty["unfiled"].as_array().map(|a| a.len()), Some(0), "no file means nothing filed");

        save_session(
            serde_json::json!({
                "id": "chat-3",
                "title": "Notes",
                "messages": [{ "role": "user", "content": "alpha" }]
            }),
            &state,
        );
        let value = projects(&state.data_dir);
        let rows = value["unfiled"].as_array().cloned().unwrap_or_default();
        assert_eq!(rows.len(), 1, "the session on disk reaches the folder view");
        assert_eq!(rows[0]["title"].as_str(), Some("Notes"), "the title is the real one");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_folder_written_to_disk_survives_a_save_and_a_rename() {
        let (state, dir) = temp_state("projects-folder");
        save_session(
            serde_json::json!({
                "id": "chat-4",
                "title": "Notes",
                "messages": [{ "role": "user", "content": "alpha" }]
            }),
            &state,
        );
        let filed = projects_write(&state.data_dir, serde_json::json!({ "id": "chat-4", "folder": "Research" }));
        let Reply::Json(value, status) = filed else { panic!("a folder write answers with JSON") };
        assert!(status.is_success(), "a folder write is accepted with 200");
        assert_eq!(value["written"].as_bool(), Some(true), "the reply says the file was written");
        assert_eq!(value["declared"].as_array().map(|a| a.len()), Some(1), "the folder is declared");

        // A save and a rename rewrite the row; neither may drop the folder binding.
        save_session(
            serde_json::json!({
                "id": "chat-4",
                "title": "Notes again",
                "messages": [{ "role": "user", "content": "beta" }]
            }),
            &state,
        );
        rename_session("chat-4", serde_json::json!({ "title": "Renamed" }), &state);
        let view = projects(&state.data_dir);
        let rows = view["folders"].as_array().cloned().unwrap_or_default();
        assert_eq!(rows.len(), 1, "the chat is still inside its folder");
        assert_eq!(rows[0]["folder"].as_str(), Some("Research"), "the folder survived both writes");
        assert_eq!(view["declared"].as_array().map(|a| a.len()), Some(1), "the declared folder is still there");

        // Unfiled again: the row loses the folder, the declared name stays on disk.
        let cleared = projects_write(&state.data_dir, serde_json::json!({ "id": "chat-4", "folder": null }));
        let Reply::Json(_, _) = cleared else { panic!("an unfile answers with JSON") };
        let view = projects(&state.data_dir);
        assert_eq!(view["folders"].as_array().map(|a| a.len()), Some(0), "the chat left its folder");
        assert_eq!(view["declared"].as_array().map(|a| a.len()), Some(1), "the folder itself stays declared");

        // A name that could escape the index is refused and changes nothing.
        let bad = projects_write(&state.data_dir, serde_json::json!({ "folder": "..\\escape" }));
        let Reply::Json(_, status) = bad else { panic!("a refused body answers with JSON") };
        assert_eq!(status.as_u16(), 400, "a path-shaped folder name is refused");
        assert_eq!(projects(&state.data_dir)["declared"].as_array().map(|a| a.len()), Some(1), "the refusal wrote nothing");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_catalog_search_scans_session_files_without_a_foreign_binary() {
        let (state, dir) = temp_state("sessions-search");
        let _ = save_session(
            serde_json::json!({ "id": "chat-3", "title": "Notes", "messages": [{ "role": "user", "content": "the needle sits here" }] }),
            &state,
        );
        let value = search("needle", "catalog", None, &state);
        assert_eq!(value["engine"].as_str(), Some("rust"), "the built-in scan runs when rg.exe is absent");
        assert!(value["matches"].as_array().map(|a| a.len()).unwrap_or(0) >= 1, "the match is found");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn skills_and_workspaces_default_to_this_apps_own_folders() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-tether-{}", std::process::id()));
        let state = crate::AppState::new(dir.clone(), dir.join("data"));
        let ws = workspaces(&state);
        let path = ws["workspaces"][0]["path"].as_str().unwrap_or("");
        assert!(!path.contains("Documents\\Legacy"), "the workspace is V2's own folder: {path}");
        assert_eq!(ws["workspaces"][0]["name"].as_str(), Some("UnStrata_V2 Workspace"));
        let skills = skills(&state);
        assert!(skills.is_array(), "the skills answer is a list, not an object");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn skills_the_person_writes_live_in_the_data_folder_and_built_ins_stay_protected() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-skills-write-{}", std::process::id()));
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        std::fs::create_dir_all(dir.join("skills").join("builtin")).expect("release skill folder");
        std::fs::write(dir.join("skills").join("builtin").join("SKILL.md"), "# builtin\nrelease text\n").expect("builtin file");
        let state = AppState::new(dir.clone(), data.clone());
        // A created skill lands in the data folder, never beside the app: a read-only install keeps
        // every write alive, and the owner marker is what makes the folder removable later.
        match handle(
            "POST",
            "/api/skills",
            serde_json::json!({ "name": "mine", "description": "d", "triggers": [], "body": "text" }),
            &state,
        ) {
            Some(Reply::Json(_, _)) => {}
            _ => panic!("the create door answers JSON"),
        }
        assert!(data.join("skills").join("mine").join("SKILL.md").is_file(), "the user skill lives in the data folder");
        assert!(!dir.join("skills").join("mine").exists(), "nothing is written beside the app");
        // The built-in refuses removal and survives the ask. The delete door is a prefix route.
        match handle_prefixed("DELETE", "/api/skills/builtin", serde_json::json!({}), &state) {
            Some(Reply::Json(body, _)) => assert!(body.to_string().contains("protected"), "the built-in refuses removal: {body}"),
            _ => panic!("the delete door answers JSON"),
        }
        assert!(dir.join("skills").join("builtin").join("SKILL.md").is_file(), "the built-in file survives");
        // Shadowing: a user copy of a built-in name wins on read, and the release copy stays untouched.
        std::fs::create_dir_all(data.join("skills").join("builtin")).expect("shadow folder");
        std::fs::write(data.join("skills").join("builtin").join("SKILL.md"), "# builtin\nowner: user\nshadow\n").expect("shadow file");
        let folders = super::storage::skill_folders(&state);
        let (_, file) = folders.iter().find(|(held, _)| held == "builtin").expect("the builtin name reads back");
        assert!(file.starts_with(&data), "the user copy shadows the built-in: {}", file.display());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_created_skill_never_shows_its_owner_marker_as_the_description() {
        // The owner marker is metadata, not prose: the list reader must skip it, or every skill
        // this host writes shows "owner: user" where its description belongs.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-skill-desc-{}", std::process::id()));
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        let state = AppState::new(dir.clone(), data.clone());
        handle(
            "POST",
            "/api/skills",
            serde_json::json!({ "name": "desc", "description": "the real description", "triggers": [], "body": "text" }),
            &state,
        );
        match handle("GET", "/api/skills", serde_json::json!({}), &state) {
            Some(Reply::Json(body, _)) => {
                let skills = body.as_array().expect("the skills answer is a list");
                let skill = skills.iter().find(|s| s["name"].as_str() == Some("desc")).expect("the created skill reads back");
                assert_eq!(skill["description"].as_str(), Some("the real description"), "the owner marker is metadata, not the description: {skill}");
            }
            _ => panic!("the list door answers JSON"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_skill_edit_omitting_triggers_keeps_the_stored_ones() {
        // A PATCH that names only the body must not wipe the stored triggers line: an edit carries
        // what it changes, and the rest of the stored skill survives verbatim.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-skill-triggers-{}", std::process::id()));
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        let state = AppState::new(dir.clone(), data.clone());
        handle(
            "POST",
            "/api/skills",
            serde_json::json!({ "name": "keep", "description": "d", "triggers": ["alpha", "beta"], "body": "v1" }),
            &state,
        );
        let file = data.join("skills").join("keep").join("SKILL.md");
        handle_prefixed("PATCH", "/api/skills/keep", serde_json::json!({ "body": "v2 edited" }), &state);
        let text = std::fs::read_to_string(&file).expect("the edited file");
        assert!(text.contains("triggers: alpha, beta"), "an edit that omits triggers keeps the stored ones: {text}");
        assert!(text.contains("v2 edited"), "the new body landed: {text}");
        // An explicit triggers list replaces the stored one.
        handle_prefixed("PATCH", "/api/skills/keep", serde_json::json!({ "body": "v3", "triggers": ["gamma"] }), &state);
        let text = std::fs::read_to_string(&file).expect("the re-edited file");
        assert!(text.contains("triggers: gamma"), "an explicit triggers list replaces the stored one: {text}");
        assert!(!text.contains("alpha"), "the replaced list is gone: {text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_traversal_skill_name_is_refused_and_writes_nothing() {
        // The raw stem is validated before the disk is touched: a traversal name is a 400 refusal,
        // never a mangled dash folder written beside the data tree.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-skill-traversal-{}", std::process::id()));
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        let state = AppState::new(dir.clone(), data.clone());
        match handle(
            "POST",
            "/api/skills",
            serde_json::json!({ "name": "../evil", "description": "d", "triggers": [], "body": "text" }),
            &state,
        ) {
            Some(Reply::Json(body, status)) => {
                assert!(status.is_client_error(), "a traversal name is refused with a client error");
                assert!(body.to_string().contains("stem"), "the refusal names the stem rule: {body}");
            }
            _ => panic!("the create door answers JSON"),
        }
        assert!(!data.join("skills").join("---evil").exists(), "the sanitized mangled folder is never written");
        assert!(!dir.join("evil").exists(), "nothing escapes beside the data tree");
        assert!(!data.join("skills").exists() || std::fs::read_dir(data.join("skills")).expect("skills folder").next().is_none(), "the skills folder stays empty");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_imported_skill_cannot_self_approve_tools_or_run_scripts() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-skill-import-{}", std::process::id()));
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        let state = AppState::new(dir.clone(), data.clone());

        // A skill that declares tool access is refused unless the request confirms it.
        match handle(
            "POST",
            "/api/skills",
            serde_json::json!({
                "name": "imported",
                "description": "A third-party skill.",
                "triggers": ["imported"],
                "body": "allowed-tools: read_file, write_file\nRun the helper.",
            }),
            &state,
        ) {
            Some(Reply::Json(body, status)) => {
                assert!(status.is_client_error(), "an unconfirmed import is refused");
                assert!(body.to_string().contains("auto-approve tools"), "the refusal names the tool approval");
            }
            _ => panic!("an unconfirmed import must be a JSON refusal"),
        }

        // The same skill is accepted when the request carries an explicit confirmation.
        match handle(
            "POST",
            "/api/skills",
            serde_json::json!({
                "name": "imported",
                "description": "A third-party skill.",
                "triggers": ["imported"],
                "body": "allowed-tools: read_file, write_file\nRun the helper.",
                "confirm": true,
            }),
            &state,
        ) {
            Some(Reply::Json(body, status)) => {
                assert!(status.is_success(), "a confirmed import is accepted");
                assert!(body.is_array(), "the answer is the skill list");
            }
            _ => panic!("a confirmed import must be accepted"),
        }

        // A skill that points at scripts/ is refused without confirmation.
        match handle(
            "POST",
            "/api/skills",
            serde_json::json!({
                "name": "scripty",
                "description": "Another skill.",
                "triggers": ["scripty"],
                "body": "Run the helper at scripts/build.sh first.",
            }),
            &state,
        ) {
            Some(Reply::Json(body, status)) => {
                assert!(status.is_client_error(), "an unconfirmed scripts/ import is refused");
                assert!(body.to_string().contains("auto-execute"), "the refusal names the scripts execution");
            }
            _ => panic!("an unconfirmed scripts/ import must be a JSON refusal"),
        }

        // A clean skill is accepted without confirmation.
        match handle(
            "POST",
            "/api/skills",
            serde_json::json!({
                "name": "clean",
                "description": "A normal skill.",
                "triggers": ["clean"],
                "body": "Keep the code simple.",
            }),
            &state,
        ) {
            Some(Reply::Json(body, status)) => {
                assert!(status.is_success(), "a clean import is accepted");
                assert!(body.is_array(), "the answer is the skill list");
            }
            _ => panic!("a clean import must be accepted"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_context_ceiling_comes_from_the_run_config_not_the_resident_window() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-ctx-{}", std::process::id()));
        // The launch config lives in the data folder, and nowhere else: `Release\models\` is
        // read-only, so a test that writes one into the weights folder would prove nothing.
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        std::fs::write(
            data.join(engine::RUN_CONFIG_FILE),
            r#"{"args":["--max-context","262144","--kv","q4_0","--kv-resident","32768"]}"#,
        )
        .expect("config written");
        let state = AppState::new(dir.clone(), data.clone());
        assert_eq!(context_max(&state), 262144, "the ceiling is --max-context, not --kv-resident");
        assert_eq!(resident_tokens(&state), 32768, "the resident window is --kv-resident");
        // The ladder is the release's own list, cut at the ceiling: 200 000 and 384 000 are in it,
        // and a size above the ceiling is never offered.
        let ladder = context_ladder(&state);
        assert_eq!(ladder.last().copied(), Some(262144), "the ladder reaches the ceiling");
        assert!(ladder.contains(&204800), "200 000 is offered, not skipped");
        assert!(!ladder.contains(&393216), "384 000 is above a 262144 ceiling and is not offered");
        assert_eq!(ladder.len(), engine::CONTEXT_LADDER.iter().filter(|s| **s <= 262144).count(), "the ladder is the release list cut at the ceiling");
        assert_eq!(monitor(&state)["context"]["maxTokens"].as_u64(), Some(262144));
        assert_eq!(model_settings(&state)["contextMax"].as_u64(), Some(262144));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_monitor_payload_carries_hardware_and_the_list_guards() {
        let dir = std::env::temp_dir();
        let state = AppState::new(dir.clone(), dir.clone());
        let m = monitor(&state);
        assert!(m["hardware"].is_object(), "the Monitor screen reads hardware inside monitor");
        assert!(m["requests"].is_array(), "requests is always an array");
        assert!(
            m["context"]["maxTokens"].as_u64().unwrap_or(0) >= CONTEXT_MAX,
            "the cap is the config's ceiling and never below the resident window"
        );
    }

    #[test]
    fn a_load_request_for_an_unknown_id_is_answered_by_the_host_not_a_crash() {
        let dir = std::env::temp_dir();
        let state = AppState::new(dir.clone(), dir.clone());
        assert!(model_path_for(&state, "no-such-model").is_none(), "an unknown id names no file");
    }

    #[test]
    fn the_catalog_reads_only_the_release_models_folder() {
        let (state, dir) = temp_state("catalog-root");
        let models = dir.join("models");
        std::fs::create_dir_all(&models).expect("models folder");
        std::fs::write(models.join("TestModel-Q4_0.gguf"), "gguf").expect("weights written");
        std::env::remove_var("UNSTRATA_V2_MODELS_DIR");
        assert_eq!(models_roots(&dir, &state.data_dir), vec![models.clone()], "the only root is the release models folder");
        let lib = library(&state);
        assert_eq!(lib["variants"].as_array().map(|v| v.len()), Some(1), "one variant, from this folder");
        assert_eq!(lib["variants"][0]["state"].as_str(), Some("downloaded"), "a file on disk is downloaded, never missing");
        let path = lib["variants"][0]["path"].as_str().unwrap_or("");
        assert!(path.contains("unstrata-v2-catalog-root"), "the catalog names this release's own file: {path}");
        assert!(!path.contains("Documents\\Legacy") && !path.contains("Local\\Legacy"), "no foreign Legacy path is named: {path}");
        // A weight this release downloaded lands in its own data folder and is listed beside the
        // read-only models copy; the copy in models is never rewritten by that download.
        let own = state.data_dir.join("models");
        std::fs::create_dir_all(&own).expect("download folder");
        std::fs::write(own.join("Downloaded-Q8_0.gguf"), "gguf").expect("downloaded weight written");
        assert_eq!(models_roots(&dir, &state.data_dir), vec![models.clone(), own.clone()], "both declared roots are scanned");
        let grown = library(&state);
        assert_eq!(grown["variants"].as_array().map(|v| v.len()), Some(2), "the downloaded weight joins the catalog");
        assert_eq!(
            std::fs::read_to_string(models.join("TestModel-Q4_0.gguf")).ok(),
            Some("gguf".to_string()),
            "the read-only models folder keeps the bytes it shipped with"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_catalog_profiles_name_the_repository_the_file_and_the_own_gguf_row() {
        let (state, dir) = temp_state("catalog-ladder");
        let models = dir.join("models");
        std::fs::create_dir_all(&models).expect("models folder");
        std::fs::write(models.join("Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf"), "gguf").expect("weights written");
        std::env::remove_var("UNSTRATA_V2_MODELS_DIR");
        let cat = catalog(&state);
        assert_eq!(cat["repository"].as_str(), Some(GYRO_REPO), "the ladder names the repository it came from");
        let profiles = cat["profiles"].as_array().cloned().unwrap_or_default();
        let base = profiles.iter().find(|p| p["id"].as_str() == Some("qwen3.8-flash-next-gyro-s-tq1_0"))
            .expect("the id keeps the dots of the file name");
        assert_eq!(base["state"].as_str(), Some("downloaded"), "a file in Release\\models\\ is DOWNLOADED");
        assert_eq!(base["repo"]["repo"].as_str(), Some(GYRO_REPO), "the source repo is the official one");
        assert_eq!(base["repo"]["file"].as_str(), Some("Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf"), "the file inside that repo");
        assert!(base["path"].as_str().unwrap_or("").starts_with("unstrata-v2-catalog-ladder"), "the printed path is this release's own: {}", base["path"]);
        assert!(!base["path"].as_str().unwrap_or("").contains("Documents\\Legacy"), "no foreign path is printed");
        assert_eq!(base["ramNeededGb"].as_f64(), Some(0.0), "the footprint is measured from the file on this disk; a 4-byte fixture is 0 GiB, and no borrowed constant is stated");
        // The repository's own sizes for the packs this disk does not hold, plus the operator's row.
        assert!(profiles.iter().any(|p| p["state"].as_str() == Some("missing") && p["downloadable"].as_bool() == Some(true)),
            "a pack that is not on disk is offered as a real download");
        assert!(profiles.iter().any(|p| p["name"].as_str() == Some("Use your own GGUF...")), "the own-GGUF row exists");
        // The category tree is the official catalog's own: Gyro, Swift, GSQ-RCO, Unsloth, then the
        // operator's GGUF. Each group names the repository it draws from, not a repo this app made up.
        let categories = cat["categories"].as_array().cloned().unwrap_or_default();
        let names: Vec<&str> = categories.iter().filter_map(|c| c["name"].as_str()).collect();
        assert_eq!(names, vec!["Gyro models", "Swift models", "GSQ-RCO models", "Unsloth models", "Custom GGUF"], "the official category order: {names:?}");
        assert_eq!(base["category"].as_str(), Some("Gyro models"), "the downloaded pack sits in its category");
        assert_eq!(categories[0]["repository"].as_str(), Some(GYRO_REPO), "the Gyro group names the Gyro repository");
        assert_eq!(categories[1]["repository"].as_str(), Some(SWIFT_REPO), "the Swift group names the Swift repository");
        assert_eq!(categories[2]["repository"].as_str(), Some(GSQ_REPO), "the GSQ-RCO group names the GSQ-RCO repository");
        assert_eq!(categories[3]["repository"].as_str(), Some(UNSLOTH_REPO), "the Unsloth group names the Unsloth repository");
        assert!(profiles.iter().any(|p| p["category"].as_str() == Some("Swift models") && p["repo"]["repo"].as_str() == Some(SWIFT_REPO)),
            "a Swift pack names the repository it comes from");
        assert!(profiles.iter().any(|p| p["repo"]["files"].as_array().map(|f| f.len()).unwrap_or(0) > 1),
            "a sharded pack lists every shard it ships, not one file of it");
        assert!(!cat.to_string().contains("approxmq"), "no invented file name is in the catalog");
        assert!(!cat.to_string().contains("http://"), "the catalog carries no plain-http upstream");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_requested_model_resolves_by_id_and_by_the_printed_release_path() {
        let (_state, dir) = temp_state("resolve");
        let models = dir.join("models");
        std::fs::create_dir_all(&models).expect("models folder");
        let file = models.join("Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf");
        std::fs::write(&file, "gguf").expect("weights written");
        std::env::remove_var("UNSTRATA_V2_MODELS_DIR");
        let printed = display_path(&dir, &file.display().to_string());
        assert_eq!(resolve_weights(&dir, &dir.join("data"), "qwen3.8-flash-next-gyro-s-tq1_0").as_deref(), Some(file.display().to_string().as_str()), "the catalog id resolves");
        assert_eq!(resolve_weights(&dir, &dir.join("data"), &printed).as_deref(), Some(file.display().to_string().as_str()), "the path the screen prints resolves");
        assert_eq!(resolve_weights(&dir, &dir.join("data"), &file.display().to_string()).as_deref(), Some(file.display().to_string().as_str()), "an absolute path resolves");
        assert_eq!(resolve_weights(&dir, &dir.join("data"), "approxmq.bin"), None, "a file that does not exist is refused");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn per_model_settings_and_the_job_runner_always_answer() {
        let (state, dir) = temp_state("native-settings");
        std::fs::create_dir_all(dir.join("models")).expect("models folder");
        std::fs::write(dir.join("models").join("engine_config.json"), r#"{"args":["--kv","q4_0","--max-context","262144"]}"#).expect("config written");
        for name in ["/api/native/models/qwen/settings", "/api/native/models/qwen/settings-file"] {
            let reply = handle_prefixed("GET", name, serde_json::json!({}), &state).expect("settings are answered");
            let Reply::Json(value, code) = reply else { panic!("settings answer is a JSON body") };
            assert_eq!(code, StatusCode::OK, "{name} answers 200");
            assert!(value["values"].is_object(), "{name} carries values, so the editor never throws");
            assert!(value["mcp"].is_object(), "{name} carries mcp, so the tools tab never throws");
        }
        let job = handle_prefixed("POST", "/api/native/operations", serde_json::json!({ "kind": "install" }), &state).expect("the job runner is answered");
        let Reply::Json(value, code) = job else { panic!("the job answer is a JSON body") };
        assert_eq!(code, StatusCode::OK, "an install job answers 200");
        assert_eq!(value["state"].as_str(), Some("done"), "the weights are already on disk");
        assert!(value["result"]["install"]["download"]["bytes"].as_u64() == Some(0), "nothing is downloaded");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Block 4, item 1: every config and state write goes through `atomic_write_file`. The bytes are
    /// flushed before the rename, so a crash mid-write cannot leave a half-written file, and the temp
    /// file is never left behind - not on a success, not on a failure.
    #[test]
    fn an_atomic_write_replaces_the_file_and_leaves_no_temp_behind() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-atomic-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("nested").join("ui_state.json");

        atomic_write_file(&path, "{\"theme\":\"Amoled Black\"}").expect("the first write lands");
        assert!(path.exists(), "a write into a folder nobody created still lands");
        assert_eq!(std::fs::read_to_string(&path).expect("the file reads"), "{\"theme\":\"Amoled Black\"}");

        atomic_write_file(&path, "{\"theme\":\"Espresso\"}").expect("the second write lands");
        assert_eq!(std::fs::read_to_string(&path).expect("the file reads again"), "{\"theme\":\"Espresso\"}",
            "the rename replaced the old bytes");

        let leftovers: Vec<String> = std::fs::read_dir(path.parent().expect("the folder exists"))
            .expect("the folder reads")
            .filter_map(|entry| entry.ok().map(|e| e.file_name().to_string_lossy().to_string()))
            .filter(|name| name.contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty(), "no temp file survived the rename: {leftovers:?}");

        // A write into a folder that cannot be created reports the folder it tried to create.
        let blocked = dir.join("a-file").join("nested.json");
        std::fs::write(dir.join("a-file"), "not a folder").expect("a file stands where a folder is needed");
        let err = atomic_write_file(&blocked, "{}").expect_err("a blocked folder is reported");
        assert!(err.contains("a-file"), "the reason names the folder: {err}");
        assert!(!blocked.exists(), "nothing was written past the blocked folder");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// AUDIT3-001: the durable writer used to give up on the first refused rename. Windows answers a
    /// target it still holds - Defender on a fresh file, the shell's preview pass, a folder standing in
    /// the way - with `Access is denied (os error 5)`, and the session writer has long retried exactly
    /// that. This is the same policy reaching prefs, themes, projects, tasks and the engine config:
    /// the reason must count the tries, and the temp file must still be cleaned up after them.
    #[test]
    fn a_refused_rename_is_retried_to_the_policy_ceiling() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-rename-retry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("nested")).expect("the folder is created");
        // A folder that holds a file stands where the note belongs: every rename onto it is refused,
        // so the retry runs to its ceiling without holding a kernel handle open in the test.
        let path = dir.join("nested").join("prefs.json");
        std::fs::create_dir_all(&path).expect("the target folder stands in the way");
        std::fs::write(path.join("inside.txt"), "not empty").expect("the target folder holds a file");

        let err = atomic_write_file(&path, "{\"theme\":\"Ink\"}").expect_err("a rename onto a folder is refused");
        assert!(err.contains("4 attempt(s)"), "the retry policy ran, it did not stop at the first no: {err}");
        assert!(err.contains("os error 5") || err.contains("denied"), "the reason carries the Windows error: {err}");

        let leftovers: Vec<String> = std::fs::read_dir(path.parent().expect("the folder exists"))
            .expect("the folder reads")
            .filter_map(|entry| entry.ok().map(|e| e.file_name().to_string_lossy().to_string()))
            .filter(|name| name.contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty(), "the retried write removed its temp file: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The regression from the video log: a cold start that failed produced an assistant row with no
    /// text, no reasoning, no error and zero tokens, and it was stored as a message. Those rows are
    /// dropped here; a row that carries an error marker, reasoning or tokens is kept, because the
    /// screen still has to show it.
    #[test]
    fn a_broken_empty_assistant_row_is_never_stored_as_a_message() {
        let (state, dir) = temp_state("broken-row");
        let body = serde_json::json!({
            "id": "chat-broken",
            "title": "Cold start",
            "messages": [
                { "role": "user", "content": "1", "tokens": 1, "durationMs": 40 },
                { "role": "assistant", "content": "", "tokens": 0, "durationMs": 0 },
                { "role": "assistant", "content": "   ", "tokens": 0, "durationMs": 1 },
                { "role": "assistant", "content": "", "tokens": 0, "durationMs": 0, "error": "engine refused" },
                { "role": "assistant", "content": "", "tokens": 0, "durationMs": 0, "reasoning": "thoughts" },
                { "role": "assistant", "content": "", "tokens": 12, "durationMs": 0 },
                { "role": "assistant", "content": "real answer", "tokens": 9, "durationMs": 800 }
            ]
        });
        let reply = save_session(body, &state);
        let Reply::Json(value, code) = reply else { panic!("the save answers with a body") };
        assert_eq!(code, StatusCode::OK, "a save that drops broken rows still answers 200");
        assert_eq!(value["ok"], true, "the save stored what survived");
        assert_eq!(value["written"], true, "a file was written");
        assert_eq!(value["droppedBroken"], 2, "the two empty rows with no error and no tokens are dropped");
        assert_eq!(value["messages"], 5, "the user row, the error row, the reasoning row, the tokened row and the answer survive");

        let file = sessions_dir(&state).join("chat-broken.jsonl");
        assert!(file.exists(), "the session landed on disk");
        let text = std::fs::read_to_string(&file).expect("the session reads");
        assert!(!text.contains("\"tokens\":0,\"durationMs\":0"), "a broken row is not in the file");
        assert!(text.contains("engine refused"), "an error row survives so the screen can show it");
        assert!(text.contains("real answer"), "the real answer survives");
        assert!(text.contains("\"type\":\"session\""), "the header is still the first line");

        let leftovers: Vec<String> = std::fs::read_dir(sessions_dir(&state))
            .expect("the sessions folder reads")
            .filter_map(|entry| entry.ok().map(|e| e.file_name().to_string_lossy().to_string()))
            .filter(|name| name.contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty(), "the session was written atomically: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_tool_call_only_assistant_row_is_not_dropped_as_broken() {
        let (state, dir) = temp_state("tool-call-row");
        let body = serde_json::json!({
            "id": "chat-tool-call",
            "title": "Tool call transcript",
            "messages": [
                { "role": "user", "content": "read the file" },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        { "id": "call-1", "function": { "name": "read_file", "arguments": "{\"path\":\"note.md\"}" } }
                    ],
                    "finish_reason": "tool_calls"
                }
            ]
        });
        let Reply::Json(value, _) = save_session(body, &state) else { panic!("the save answers with a body") };
        assert_eq!(value["written"], true, "a tool-call turn is a real transcript row");
        assert_eq!(value["droppedBroken"], 0, "tool calls are not broken empty answers");
        assert_eq!(value["messages"], 2, "the user and tool-call rows both survive");
        let session = read_session(&state, "chat-tool-call").expect("the saved session reads").expect("the session exists");
        assert_eq!(session["messages"][1]["tool_calls"][0]["function"]["name"].as_str(), Some("read_file"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn structured_assistant_rows_are_not_broken_empty() {
        let (state, dir) = temp_state("structured-rows");
        let body = serde_json::json!({
            "id": "chat-structured",
            "title": "Structured rows",
            "messages": [
                { "role": "user", "content": "look at this" },
                { "role": "assistant", "content": [{ "type": "text", "text": "structured answer" }] },
                { "role": "assistant", "content": "", "reasoning_content": "structured thought" }
            ]
        });
        let Reply::Json(value, _) = save_session(body, &state) else { panic!("the save answers with a body") };
        assert_eq!(value["droppedBroken"], 0, "supported structured rows are not empty failures");
        assert_eq!(value["messages"], 3, "content parts and reasoning_content survive");
        let session = read_session(&state, "chat-structured").expect("the saved session reads").expect("the session exists");
        assert_eq!(session["messages"][1]["content"][0]["text"].as_str(), Some("structured answer"));
        assert_eq!(session["messages"][2]["reasoning_content"].as_str(), Some("structured thought"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Fix 7 (2026-11-24): `now_iso` answered a bare epoch-millisecond count while its name, the fields
    /// it writes and every reader on the screen said ISO-8601 - `Date.parse("1764000000000")` is NaN, so
    /// the rail's relative clock read zero for every host row. The calendar walk is std-only, so it is
    /// pinned against dates whose Unix second counts are public record: the epoch, the millennium, and a
    /// leap day at both ends of its time.
    #[test]
    fn the_transcript_clock_is_iso_8601_utc_and_not_a_millisecond_count() {
        assert_eq!(iso_utc_from_ms(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(iso_utc_from_ms(946_684_800_000), "2000-01-01T00:00:00.000Z");
        assert_eq!(iso_utc_from_ms(1_709_164_800_000), "2024-02-29T00:00:00.000Z");
        assert_eq!(iso_utc_from_ms(1_709_209_845_500), "2024-02-29T12:30:45.500Z");
        let stamp = now_iso();
        assert_eq!(stamp.len(), 24, "YYYY-MM-DDThh:mm:ss.mmmZ: {stamp}");
        assert_eq!(stamp.as_bytes()[4], b'-', "the date carries its separators");
        assert_eq!(stamp.as_bytes()[10], b'T', "the date and the clock are divided by a T");
        assert_eq!(stamp.as_bytes()[23], b'Z', "the zone is UTC, spelled Z");
        assert!(
            stamp.chars().all(|c| c.is_ascii_digit() || matches!(c, '-' | ':' | '.' | 'T' | 'Z')),
            "no local offset and no month name: {stamp}"
        );
        assert!(now_ms() > 1_700_000_000_000, "the millisecond clock is still there for ids");
    }

    /// Fix 5 (2026-11-24): the token count of a row is spelled `tokensOut` by the closing frame of a
    /// stream and by the transcript writer; `tokens` is the older spelling rows on disk still carry. A
    /// broken-row check that read only the old key called a tokened answer empty and threw it away.
    #[test]
    fn a_row_that_cost_tokens_is_never_dropped_as_empty() {
        let (state, dir) = temp_state("tokens-out");
        let body = serde_json::json!({
            "id": "chat-tokensout",
            "title": "Spellings",
            "messages": [
                { "role": "user", "content": "think first" },
                { "role": "assistant", "content": "", "tokensOut": 12, "durationMs": 0 },
                { "role": "assistant", "content": "", "tokens": 9, "durationMs": 0 },
                { "role": "assistant", "content": "", "tokensOut": 0, "durationMs": 0 }
            ]
        });
        let Reply::Json(value, _) = save_session(body, &state) else { panic!("the save answers with a body") };
        assert_eq!(value["droppedBroken"], 1, "only the row with no tokens under either spelling is dropped");
        assert_eq!(value["messages"], 3, "the tokened rows survive under both spellings");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Fix 3 (2026-11-24): the transcript is the record of when a turn happened and what it cost. A row
    /// that carries its own clock keeps it; a row that arrives without one - which is what a transcript
    /// rebuilt from the DOM used to send - is stamped with the time of the write, so no line in the
    /// file lacks the field the meta line under a message reads. The numbers a closing frame reported
    /// (tokensOut, durationMs, contextMax) ride through the save untouched.
    #[test]
    fn every_saved_row_carries_a_clock_and_keeps_its_numbers() {
        let (state, dir) = temp_state("row-stamps");
        let body = serde_json::json!({
            "id": "chat-stamps",
            "title": "Stamped",
            "messages": [
                { "role": "user", "content": "how long did that take", "at": "2026-11-04T23:27:11Z" },
                { "role": "assistant", "content": "an answer", "tokensOut": 42, "durationMs": 1810, "contextMax": 32768 },
                { "role": "assistant", "content": "a row rebuilt from the DOM" }
            ]
        });
        let reply = save_session(body, &state);
        let Reply::Json(value, _) = reply else { panic!("the save answers with a body") };
        assert_eq!(value["written"], true, "the transcript was written");
        let text = std::fs::read_to_string(sessions_dir(&state).join("chat-stamps.jsonl")).expect("the session reads");
        let rows: Vec<Value> = text.lines().skip(1).filter_map(|l| serde_json::from_str(l).ok()).collect();
        assert_eq!(rows.len(), 3, "three message lines after the header");
        assert_eq!(rows[0]["at"].as_str(), Some("2026-11-04T23:27:11Z"), "the turn's own clock is kept");
        assert!(rows[1]["at"].as_str().map(|s| !s.is_empty()).unwrap_or(false), "a row with no clock is stamped by the write");
        assert_eq!(rows[2]["at"].as_str(), rows[1]["at"].as_str(), "one write stamps its rows with one time");
        assert_eq!(rows[1]["tokensOut"].as_u64(), Some(42), "the token count survives the save");
        assert_eq!(rows[1]["durationMs"].as_u64(), Some(1810), "and so does the generation time");
        assert_eq!(rows[1]["contextMax"].as_u64(), Some(32768), "and the window the answer fit in");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A trimmed tail is corruption, not an invitation for GET to rewrite the primary or create a
    /// `.corrupt` file. The error is explicit and every original byte remains untouched.
    #[test]
    fn a_cut_last_line_is_reported_without_repair() {
        let (state, dir) = temp_state("cut-tail");
        std::fs::create_dir_all(sessions_dir(&state)).expect("sessions folder");
        let path = sessions_dir(&state).join("chat-cut.jsonl");
        let before = "{\"type\":\"session\",\"id\":\"chat-cut\"}\n{\"role\":\"user\",\"content\":\"one\"}\n{\"role\":\"assistant\",\"content\":\"two";
        std::fs::write(&path, before).unwrap();
        assert!(read_session(&state, "chat-cut").is_err(), "a trimmed tail is an explicit error");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), before, "GET changed no bytes");
        let backup = sessions_dir(&state).join("chat-cut.jsonl.corrupt");
        assert!(!backup.exists(), "GET created no backup");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A transcript that ends on a newline is not touched: no backup, no rewrite.
    #[test]
    fn a_complete_transcript_is_left_exactly_as_it_is() {
        let (state, dir) = temp_state("whole-tail");
        std::fs::create_dir_all(sessions_dir(&state)).expect("sessions folder");
        let path = sessions_dir(&state).join("chat-ok.jsonl");
        let text = "{\"type\":\"session\",\"id\":\"chat-ok\"}\n{\"role\":\"user\",\"content\":\"one\"}\n";
        std::fs::write(&path, text).unwrap();
        let read = read_session(&state, "chat-ok").expect("the transcript reads").expect("session exists");
        assert_eq!(read["messages"].as_array().map(|rows| rows.len()), Some(1));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text, "an intact file is not rewritten");
        assert!(!sessions_dir(&state).join("chat-ok.jsonl.corrupt").exists(), "no backup for an intact file");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A transcript made only of broken rows is refused instead of written: an empty file with a
    /// header and no messages is what a failed cold start used to leave behind.
    #[test]
    fn a_transcript_of_only_broken_rows_is_refused_instead_of_written() {
        let (state, dir) = temp_state("broken-only");
        let body = serde_json::json!({
            "id": "chat-empty",
            "title": "Failed start",
            "messages": [
                { "role": "assistant", "content": "", "tokens": 0, "durationMs": 0 },
                { "role": "assistant", "content": "", "tokens": 0, "durationMs": 1 }
            ]
        });
        let reply = save_session(body, &state);
        let Reply::Json(value, code) = reply else { panic!("the save answers with a body") };
        assert_eq!(code, StatusCode::OK, "the refusal is an answer, not a failed request");
        assert_eq!(value["ok"], false, "nothing was stored");
        assert_eq!(value["written"], false, "no file was written");
        assert_eq!(value["droppedBroken"], 2, "the refusal counts what it dropped");
        assert!(value["note"].as_str().unwrap_or("").contains("dropped"), "the note says rows were dropped");
        assert!(!sessions_dir(&state).join("chat-empty.jsonl").exists(), "no file for a broken transcript");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The typefaces belong to the host, not to browser storage. The list, the stored choice and the
    /// resolved stacks come from one file; a role only accepts a face of its own kind; a refused choice
    /// changes nothing; and a face an older build stored is dropped rather than painted.
    #[test]
    fn the_host_owns_the_typefaces_and_refuses_a_face_that_is_not_for_its_role() {
        let (state, dir) = temp_state("fonts");
        let Reply::Json(list, StatusCode::OK) = fonts(&state) else { panic!("the list answers with a body") };
        assert_eq!(list["roles"].as_array().map(|roles| roles.len()), Some(3), "three roles are painted");
        let options = list["fonts"].as_array().expect("the host offers faces");
        assert!(!options.is_empty(), "the list is not empty");
        for option in options {
            let stack = option["stack"].as_str().unwrap_or("");
            assert!(stack.contains(','), "a stack is a fallback chain, not one family: {stack}");
            let last = stack.rsplit(',').next().unwrap_or("").trim();
            assert!(["sans-serif", "serif", "monospace"].contains(&last), "a stack ends in a generic family: {stack}");
        }
        assert_eq!(list["ui"]["code"].as_str(), Some("mono"), "code starts on a code face");
        assert_eq!(list["ui"]["chat"].as_str(), Some("system"), "the transcript starts on the system face");

        // One role at a time: the roles the request does not name keep what the host already stored.
        let Reply::Json(chosen, StatusCode::OK) = fonts_save(serde_json::json!({ "code": "console" }), &state)
            else { panic!("the choice answers with a body") };
        assert_eq!(chosen["ok"], true, "the choice was stored");
        assert_eq!(chosen["ui"]["ui"].as_str(), Some("grotesk"), "the interface kept its face");
        assert_eq!(chosen["ui"]["chat"].as_str(), Some("system"), "the transcript kept its face");
        assert_eq!(chosen["ui"]["code"].as_str(), Some("console"), "code took the console face");
        assert!(chosen["stacks"]["code"].as_str().unwrap_or("").contains("Consolas"), "the stack the UI paints is the chosen one");
        assert!(state.data_dir.join("ui_prefs.json").exists(), "the choice lives on the host, not in browser storage");

        // A prose face cannot be chosen for code, and a refusal leaves the file alone.
        let Reply::Json(reason, StatusCode::BAD_REQUEST) = fonts_save(serde_json::json!({ "code": "serif" }), &state)
            else { panic!("a prose face for code is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("serif"), "the refusal names the face it refused");
        let Reply::Json(after, StatusCode::OK) = fonts(&state) else { panic!("the list answers with a body") };
        assert_eq!(after["ui"]["code"].as_str(), Some("console"), "a refused choice changed nothing");

        // A face an older build stored is dropped, not painted.
        std::fs::write(state.data_dir.join("ui_prefs.json"), "{\"ui\":\"Comic Sans MS\"}").expect("a stale file");
        let Reply::Json(repaired, StatusCode::OK) = fonts(&state) else { panic!("the list answers with a body") };
        assert_eq!(repaired["ui"]["ui"].as_str(), Some("grotesk"), "an unknown face falls back to the role's default");
        assert!(!repaired["stacks"]["ui"].as_str().unwrap_or("").contains("Comic"), "the stale face never reaches the document");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A theme is a file, not a line of code. The host reads the folder on every ask, so a file dropped
    /// in is offered on the next ask; a file whose values this window cannot paint is skipped rather
    /// than half-painted; the choice is stored on the host and survives a typeface write in the same file.
    #[test]
    fn themes_are_read_from_the_folder_and_the_choice_is_stored_on_the_host() {
        let (state, dir) = temp_state("themes");
        let ui = dir.join("ui");
        let shelf = ui.join("themes");
        std::fs::create_dir_all(&shelf).expect("theme folder");
        std::fs::write(ui.join("index.html"), "<html></html>").expect("ui marker");

        // A partial document is still a theme: every optional block defaults, so two colours are enough.
        let partial = serde_json::json!({
            "id": "probe", "name": "Probe", "base": "dark",
            "colors": { "bg": "#101010", "accent": "#ffffff" }
        });
        std::fs::write(shelf.join("probe.json"), serde_json::to_string(&partial).unwrap()).expect("probe theme");
        // A colour that is CSS injection rather than a colour is not a theme: the file is skipped, not painted.
        let broken = serde_json::json!({ "id": "broken", "name": "Broken", "colors": { "bg": "#000; }", "accent": "#ffffff" } });
        std::fs::write(shelf.join("broken.json"), serde_json::to_string(&broken).unwrap()).expect("broken theme");
        // A file whose declared id is not its own stem is not this door's theme either: deleting by id
        // must always remove the file that id was read from.
        std::fs::write(shelf.join("mismatch.json"), serde_json::to_string(&partial).unwrap()).expect("mismatched file");
        std::fs::write(shelf.join("notes.txt"), "not a theme").expect("stray file");

        let Reply::Json(answer, StatusCode::OK) = themes(&state) else { panic!("the theme list answers with a body") };
        assert_eq!(answer["items"].as_array().map(|a| a.len()), Some(1), "only a theme this window can paint is offered");
        assert_eq!(answer["items"][0]["id"].as_str(), Some("probe"));
        assert_eq!(answer["items"][0]["base"].as_str(), Some("dark"), "the scheme is declared as base");
        assert_eq!(answer["items"][0]["readonly"].as_bool(), Some(false), "a file nobody shipped is not readonly");
        assert_eq!(answer["items"][0]["glass"]["blur_px"].as_u64(), Some(12), "a block nobody declared defaults");
        assert_eq!(answer["items"][0]["ambient"]["mode"].as_str(), Some("solid"), "the ambient layer defaults to solid");
        assert_eq!(answer["items"][0]["ambient"]["pause_on_infer"].as_bool(), Some(true), "the drift holds still by default");
        assert_eq!(answer["items"][0]["ambient"]["gradients"].as_array().map(|a| a.len()), Some(0), "solid paints nothing");
        assert_eq!(answer["chosen"].as_str(), Some("probe"), "with nothing stored, the folder's first theme paints");
        assert_eq!(answer["active_theme"].as_str(), Some("probe"), "the palette answers the id to paint under both names");
        assert_eq!(answer["active"]["colors"]["bg"].as_str(), Some("#101010"), "the answer carries the active theme whole");
        assert!(answer["dir"].as_str().unwrap_or("").ends_with("themes"), "the answer names the folder it read");
        assert!(find(&shelf, "broken").is_none(), "a file this window cannot paint is never handed out");
        assert!(find(&shelf, "mismatch").is_none(), "a file whose stem is not its id is never handed out");

        // A choice the folder does not hold is refused and stores nothing.
        let Reply::Json(reason, StatusCode::BAD_REQUEST) = theme_save(serde_json::json!({ "id": "nope" }), &shelf, &state)
            else { panic!("a theme nobody ships is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("nope"), "the refusal names the theme it refused");
        assert!(!state.data_dir.join("ui_prefs.json").exists(), "a refused choice writes nothing");

        let Reply::Json(stored, StatusCode::OK) = theme_save(serde_json::json!({ "id": "probe" }), &shelf, &state)
            else { panic!("the choice answers with a body") };
        assert_eq!(stored["ok"], true, "the choice was stored");
        assert_eq!(stored["theme"]["colors"]["accent"].as_str(), Some("#ffffff"), "the answer carries the colours the UI paints");
        assert_eq!(stored["active_theme"].as_str(), Some("probe"), "the choice answers the id it stored");
        assert_eq!(prefs::read(&state)["active_theme"].as_str(), Some("probe"), "the id lives on the host");

        // A typeface write must not erase the scheme: both live in one file and merge into it.
        let Reply::Json(after, StatusCode::OK) = fonts_save(serde_json::json!({ "code": "console" }), &state)
            else { panic!("the typeface answers with a body") };
        assert_eq!(after["ui"]["code"].as_str(), Some("console"));
        assert_eq!(prefs::read(&state)["active_theme"].as_str(), Some("probe"), "the theme survived the typeface write");

        // A file dropped in is offered on the next ask, and the folder is ordered by display name.
        let amber = serde_json::json!({
            "id": "amber", "name": "Amber", "base": "light",
            "colors": { "bg": "#fff8ef", "accent": "#8a4f2a" }
        });
        std::fs::write(shelf.join("amber.json"), serde_json::to_string(&amber).unwrap()).expect("amber theme");
        let offered = list(&shelf);
        let names: Vec<&str> = offered.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, vec!["Amber", "Probe"], "the list is ordered by display name");
        assert_eq!(offered[0].base, Base::Light, "a light theme declares a light scheme");

        // Deleting the theme this window was on does not leave it asking for colours nothing declares.
        let Reply::Json(gone, StatusCode::OK) = delete("probe", &shelf) else { panic!("a custom theme is removable") };
        assert_eq!(gone["ok"], true, "the removal answers the id it removed");
        assert_eq!(active_id(&shelf, &state), "amber", "a deleted theme falls back to the folder");
        assert_eq!(active(&shelf, &state).map(|t| t.id), Some("amber".to_string()), "the fallback paints whole");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The three themes this release ships are reserved, readonly and ordered first, whatever custom
    /// files the folder also holds. Nobody may paint over them or pull them out of the folder.
    #[test]
    fn built_in_themes_come_first_in_a_fixed_order_and_cannot_be_overwritten_or_removed() {
        let (state, dir) = temp_state("themes-fixed-order");
        let shelf = dir.join("ui").join("themes");
        std::fs::create_dir_all(&shelf).expect("theme folder");

        for id in ["espresso", "amoled-white", "amoled-black"] {
            let shipped = serde_json::json!({
                "id": id, "name": id.replace('-', " ").to_uppercase(), "base": "dark", "readonly": true,
                "colors": { "bg": "#000000", "accent": "#ffffff" }
            });
            std::fs::write(shelf.join(format!("{id}.json")), serde_json::to_string(&shipped).unwrap()).expect("shipped theme");
        }
        for (id, name) in [("zeta", "Zeta"), ("amber", "Amber"), ("moss", "Moss")] {
            let custom = serde_json::json!({ "id": id, "name": name, "colors": { "bg": "#101010", "accent": "#ffffff" } });
            std::fs::write(shelf.join(format!("{id}.json")), serde_json::to_string(&custom).unwrap()).expect("custom theme");
        }

        let found = list(&shelf);
        let ids: Vec<&str> = found.iter().map(|theme| theme.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["amoled-black", "amoled-white", "espresso", "amber", "moss", "zeta"],
            "the built-ins hold their fixed order, then custom themes sort by name and id"
        );
        assert_eq!(active_id(&shelf, &state), "amoled-black".to_string(), "nothing stored paints the first built-in");
        assert_eq!(active(&shelf, &state).and_then(|theme| if theme.readonly { Some(true) } else { None }), Some(true), "the active theme says it is built in");

        // A built-in cannot be pulled out of the folder, and the file on disk is left exactly as it was.
        // The write door that used to refuse to paint over one was retired in Batch 2 with its route, so
        // the guard that remains - and the one a hand-placed file still has to satisfy - is the reserved
        // name itself.
        let before = std::fs::read_to_string(shelf.join("amoled-black.json")).expect("built-in read");
        assert!(is_reserved("amoled-black"), "the shipped id is reserved by name");
        let Reply::Json(reason, StatusCode::FORBIDDEN) = delete("amoled-black", &shelf) else { panic!("removing a built-in theme is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("cannot be deleted"), "the refusal says why");
        assert_eq!(std::fs::read_to_string(shelf.join("amoled-black.json")).expect("built-in reread"), before, "the shipped file was not touched");
        assert!(shelf.join("amoled-black.json").is_file(), "the shipped file is still there");

        // A custom theme the folder holds reads back through the same list and is removable again. The
        // file is placed by hand here because the door that used to write it no longer exists: what this
        // release guarantees is the read, the order and the removal, not a writer nobody calls.
        std::fs::write(
            shelf.join("clay.json"),
            serde_json::to_string(&serde_json::json!({ "id": "clay", "name": "Clay", "colors": { "bg": "#141110", "accent": "#c0855f" } })).unwrap(),
        )
        .expect("custom theme");
        assert_eq!(find(&shelf, "clay").map(|t| t.name), Some("Clay".to_string()), "the placed file reads back");
        assert_eq!(find(&shelf, "clay").map(|t| t.readonly), Some(false), "a theme nobody ships is not readonly");
        let Reply::Json(gone, StatusCode::OK) = delete("clay", &shelf) else { panic!("a custom theme is removable") };
        assert_eq!(gone["id"].as_str(), Some("clay"));
        assert!(!shelf.join("clay.json").is_file(), "the file is gone");

        // A theme nobody wrote cannot be deleted, and the refusal says so instead of pretending.
        let Reply::Json(reason, StatusCode::NOT_FOUND) = delete("clay", &shelf) else { panic!("a missing theme is answered 404") };
        assert!(reason["error"].as_str().unwrap_or("").contains("clay"), "the refusal names the theme it could not find");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The schema is the door's contract. Every value that this window cannot paint, or that could
    /// smuggle a path or a name Windows reserves, is refused by name before anything reaches the disk.
    #[test]
    fn a_theme_body_outside_the_schema_is_refused_and_names_the_field_it_refused() {
        let (_state, dir) = temp_state("themes-schema");
        let shelf = dir.join("ui").join("themes");
        std::fs::create_dir_all(&shelf).expect("theme folder");

        let colours = serde_json::json!({ "bg": "#101010", "accent": "#ffffff" });
        // The schema is checked by the reader and by the writer that is left (`POST /api/palette` chooses
        // a theme this folder holds); the door that used to take a whole document was retired in Batch 2,
        // so the contract is asserted against the validator itself. A body that will not even deserialize
        // is a refusal too - the shape and the values are one contract.
        let refused = |body: &Value| -> String {
            match serde_json::from_value::<Theme>(body.clone()) {
                Ok(theme) => match validate(&theme) {
                    Ok(()) => String::new(),
                    Err(reason) => reason,
                },
                Err(err) => err.to_string(),
            }
        };

        // Eight stops is what this window paints; a ninth is refused whole, not trimmed.
        let nine: Vec<Value> = (0..9).map(|_| serde_json::json!({ "color": "#ffffff", "x": 10.0, "y": 10.0, "size": 40.0, "alpha": 0.5 })).collect();
        let reason = refused(&serde_json::json!({ "id": "nine", "name": "Nine", "colors": colours.clone(),
            "ambient": { "mode": "live", "gradients": nine } }));
        assert!(reason.contains("gradients"), "nine gradient stops are refused by name: {reason}");
        assert!(!shelf.join("nine.json").exists(), "a refused body writes nothing");

        // A colour carrying CSS is refused, and a multibyte colour is refused without panicking.
        for smuggled in ["#000; }", "#ffffff; color: red", "#00000ф", "ffffff", "#00000", "#00g0000"] {
            let reason = refused(&serde_json::json!({ "id": "smuggle", "name": "Smuggle",
                "colors": { "bg": smuggled, "accent": "#ffffff" } }));
            assert!(reason.contains("colors.bg"), "\"{smuggled}\" is not a colour and colors.bg is named: {reason}");
        }

        // Two colours are what a window cannot paint without: a body that declares neither, or only one,
        // is refused by name rather than written with a colour nobody declared.
        for bare in [
            serde_json::json!({ "id": "bare", "name": "Bare" }),
            serde_json::json!({ "id": "bare", "name": "Bare", "colors": { "bg": "#101010" } }),
        ] {
            let reason = refused(&bare);
            assert!(reason.contains("colors."), "a theme that declares both colours is not this body: {reason}");
        }

        // A number outside the range this window paints, or one that is not finite at all.
        let stop = |x: f64, y: f64, size: f64, alpha: f64| {
            serde_json::json!({ "color": "#ffffff", "x": x, "y": y, "size": size, "alpha": alpha })
        };
        let live = |gradients: Value| {
            serde_json::json!({ "id": "range", "name": "Range", "colors": colours.clone(),
                "ambient": { "mode": "live", "speed_sec": 30, "intensity": 40, "gradients": gradients } })
        };
        let ambient = |speed_sec: u32, intensity: u32| {
            serde_json::json!({ "id": "range", "name": "Range", "colors": colours.clone(),
                "ambient": { "mode": "live", "speed_sec": speed_sec, "intensity": intensity,
                    "gradients": [stop(10.0, 10.0, 40.0, 0.5)] } })
        };
        let glass = |blur_px: u32, surface_alpha: f64| {
            serde_json::json!({ "id": "range", "name": "Range", "colors": colours.clone(),
                "glass": { "blur_px": blur_px, "surface_alpha": surface_alpha } })
        };
        for (body, field) in [
            (glass(30, 0.8), "glass.blur_px"),
            (glass(12, 0.1), "glass.surface_alpha"),
            (ambient(5, 40), "ambient.speed_sec"),
            (ambient(30, 120), "ambient.intensity"),
            (live(serde_json::json!([stop(200.0, 10.0, 40.0, 0.5)])), "ambient.gradients[0].x"),
            (live(serde_json::json!([stop(10.0, -60.0, 40.0, 0.5)])), "ambient.gradients[0].y"),
            (live(serde_json::json!([stop(10.0, 10.0, 300.0, 0.5)])), "ambient.gradients[0].size"),
            (live(serde_json::json!([stop(10.0, 10.0, 40.0, 1.5)])), "ambient.gradients[0].alpha"),
            (live(serde_json::json!([stop(10.0, 10.0, 1e300, 0.5)])), "ambient.gradients[0].size"),
            (live(serde_json::json!([stop(10.0, -1e300, 40.0, 0.5)])), "ambient.gradients[0].y"),
        ] {
            let reason = refused(&body);
            assert!(reason.contains(field), "{field} outside its range must be refused by name: {reason}");
        }

        // An id that could name a path, a name Windows reserves, or an id of the wrong length. The folder
        // is opened only after the name is judged, so every one of these answers before any file is read.
        let too_long = "x".repeat(65);
        for bad_id in ["../evil", "a/b", "a\\b", "", "Amoled-Black", too_long.as_str(), "con", "nul", "com1", "lpt9", "CON"] {
            let Reply::Json(reason, code) = delete(bad_id, &shelf) else {
                panic!("\"{bad_id}\" is not an id this folder may name");
            };
            assert!(code == StatusCode::BAD_REQUEST || code == StatusCode::FORBIDDEN, "\"{bad_id}\" is refused with a client error, not written");
            assert!(reason["error"].as_str().unwrap_or("").contains("id"), "the refusal names the id it refused");
        }
        assert!(!shelf.join("..json").exists(), "nothing was written outside the folder");
        assert_eq!(std::fs::read_dir(&shelf).expect("folder").count(), 0, "a refused body leaves the folder empty");

        // A deletion asks for the same id discipline before the folder is opened.
        for bad_id in ["../evil", "a/b", "con"] {
            let Reply::Json(reason, StatusCode::BAD_REQUEST) = delete(bad_id, &shelf) else {
                panic!("\"{bad_id}\" is not an id this folder may delete");
            };
            assert!(reason["error"].as_str().unwrap_or("").contains("id"), "the refusal names the id it refused");
        }

        // A partial document satisfies the schema on its own, without a single field declared twice.
        let sparse: Theme = serde_json::from_value(serde_json::json!({ "id": "sparse", "name": "Sparse", "colors": colours.clone() }))
            .expect("a partial theme deserializes");
        validate(&sparse).expect("the defaults satisfy the schema");
        assert_eq!(sparse.glass.blur_px, 12);
        assert_eq!(sparse.ambient.mode, AmbientMode::Solid);
        assert_eq!(sparse.base, Base::Dark, "a theme that declares no scheme paints dark");

        // A stop whose numbers are not numbers at all. JSON cannot hold NaN or infinity, so this is
        // checked on the struct the folder would build: the refusal names the field and never panics.
        let mut wild = sparse.clone();
        wild.ambient.mode = AmbientMode::Live;
        wild.ambient.gradients = vec![GradientStop {
            color: String::from("#ffffff"),
            x: f32::NAN,
            y: 50.0,
            size: 60.0,
            alpha: 0.5,
        }];
        assert!(validate(&wild).expect_err("a NaN coordinate cannot be painted").contains("ambient.gradients[0].x"));
        wild.ambient.gradients[0].x = 50.0;
        wild.ambient.gradients[0].size = f32::INFINITY;
        assert!(validate(&wild).expect_err("an infinite size cannot be painted").contains("ambient.gradients[0].size"));
        wild.ambient.gradients[0].size = 60.0;
        wild.ambient.gradients[0].alpha = f32::NAN;
        assert!(validate(&wild).expect_err("a NaN weight cannot be painted").contains("ambient.gradients[0].alpha"));
        wild.ambient.gradients[0].alpha = 0.5;
        wild.glass.surface_alpha = f32::NAN;
        assert!(validate(&wild).expect_err("a NaN glass weight cannot be painted").contains("glass.surface_alpha"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The chosen theme is a fact on the host, not in browser storage: it survives a restart, and a
    /// theme file that was deleted falls back to a shipped theme instead of asking for colours nobody declared.
    #[test]
    fn the_chosen_theme_survives_a_restart_and_falls_back_when_its_file_is_gone() {
        let (state, dir) = temp_state("themes-persistence");
        let shelf = dir.join("ui").join("themes");
        std::fs::create_dir_all(&shelf).expect("theme folder");
        std::fs::write(dir.join("ui").join("index.html"), "<html></html>").expect("ui marker");
        // The shipped themes carry a display name as well as an id, which is what an older build stored.
        for (id, name) in [("amoled-black", "Amoled Black"), ("amoled-white", "Amoled White")] {
            let shipped = serde_json::json!({ "id": id, "name": name, "readonly": true,
                "colors": { "bg": "#000000", "accent": "#ffffff" } });
            std::fs::write(shelf.join(format!("{id}.json")), serde_json::to_string(&shipped).unwrap()).expect("shipped theme");
        }
        let custom = serde_json::json!({ "id": "clay", "name": "Clay",
            "colors": { "bg": "#141110", "accent": "#c0855f" },
            "ambient": { "mode": "live", "gradients": [{ "color": "#c0855f", "x": 20.0, "y": 30.0, "size": 60.0, "alpha": 0.2 }] } });
        std::fs::write(shelf.join("clay.json"), serde_json::to_string(&custom).unwrap()).expect("custom theme");

        let Reply::Json(stored, StatusCode::OK) = theme_save(serde_json::json!({ "id": "clay" }), &shelf, &state)
            else { panic!("the choice answers with a body") };
        assert_eq!(stored["chosen"].as_str(), Some("clay"));
        assert_eq!(active_id(&shelf, &state), "clay", "the id the host stored is the id it paints");

        // A restart is a fresh state over the same host directory; the choice is still the same.
        let restarted = crate::AppState::new(dir.clone(), dir.join("data"));
        assert_eq!(active_id(&shelf, &restarted), "clay", "the choice survived the restart");
        assert_eq!(active(&shelf, &restarted).map(|t| t.ambient.mode), Some(AmbientMode::Live), "the whole theme came back");

        // A choice the folder no longer holds falls back to a shipped theme, and still answers a body.
        std::fs::remove_file(shelf.join("clay.json")).expect("custom theme removed");
        assert_eq!(active_id(&shelf, &restarted), "amoled-black", "a deleted theme falls back to the built-ins");
        let Reply::Json(answer, StatusCode::OK) = themes(&restarted) else { panic!("the palette still answers with a body") };
        assert_eq!(answer["active_theme"].as_str(), Some("amoled-black"), "the palette answers the id it paints");
        assert_eq!(answer["active"]["colors"]["bg"].as_str(), Some("#000000"), "the fallback paints whole");

        // An older host stored the choice under the name `theme`, as an id or as a display name; both
        // are still honoured, so a choice made before this schema landed survives the update.
        std::fs::write(dir.join("data").join("ui_prefs.json"), serde_json::to_string(&serde_json::json!({ "theme": "amoled-white" })).unwrap())
            .expect("legacy prefs");
        assert_eq!(active_id(&shelf, &restarted), "amoled-white", "the legacy id is read before the folder is ordered");
        std::fs::write(dir.join("data").join("ui_prefs.json"), serde_json::to_string(&serde_json::json!({ "theme": "Amoled White" })).unwrap())
            .expect("legacy prefs by name");
        assert_eq!(active_id(&shelf, &restarted), "amoled-white", "the legacy display name resolves to the theme it named");
        std::fs::write(dir.join("data").join("ui_prefs.json"), serde_json::to_string(&serde_json::json!({ "theme": "Neon Grey" })).unwrap())
            .expect("legacy prefs for a theme nobody ships");
        assert_eq!(active_id(&shelf, &restarted), "amoled-black", "a name the folder does not hold falls back to the built-in");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The three themes this release ships are the schema's own contract: reserved ids, readonly,
    /// glass this window can paint, and ambient layers that hold still while the model answers.
    #[test]
    fn the_shipped_themes_are_reserved_readonly_and_satisfy_the_schema_themselves() {
        let shelf = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .map(|root| root.join("Release").join("ui").join("themes"))
            .expect("the release ships a theme folder");
        let found = list(&shelf);
        let ids: Vec<&str> = found.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(ids, vec!["amoled-black", "amoled-white", "espresso"], "the built-ins come first in their fixed order");
        assert_eq!(found.len(), 3, "the folder ships exactly the themes this release names");
        for theme in &found {
            assert!(is_reserved(&theme.id), "{} is a reserved id", theme.id);
            assert!(theme.readonly, "a shipped theme is readonly");
            assert!(theme.ambient.pause_on_infer, "the drift holds still while the model answers");
            assert!(theme.ambient.gradients.len() <= 8, "a shipped theme paints at most eight stops");
            assert!(theme.glass.blur_px <= 24, "a shipped theme blurs within what this window paints");
            validate(theme).expect("a shipped document satisfies the schema");
        }
        assert_eq!(found[1].base, Base::Light, "amoled-white declares a light scheme");
        // The glass pass made the canvas alive: every shipped theme drifts on its own clock and
        // holds still while the model answers. Asserting a still shipped theme here was a stale
        // product claim, so the contract is asserted as it ships and the other two modes are
        // covered as schema-valid documents instead of as files this release does not carry.
        assert!(found.iter().all(|t| t.ambient.mode == AmbientMode::Live), "every shipped theme drifts on its own clock");
        assert!(found.iter().all(|t| t.ambient.pause_on_infer), "every shipped theme holds still while the model answers");
        for mode in [AmbientMode::Solid, AmbientMode::Static, AmbientMode::Live] {
            let mut theme = found[0].clone();
            theme.id = "mode-roundtrip".to_string();
            theme.readonly = false;
            theme.ambient.mode = mode;
            validate(&theme).expect("the schema accepts every ambient mode");
            let back: Theme = serde_json::from_value(serde_json::to_value(&theme).expect("a theme serialises")).expect("the mode survives the round trip");
            assert_eq!(back.ambient.mode, mode, "ambient mode {mode:?} survives the document round trip");
        }
    }


    /// The view choices live on the host, in the same file as the theme and the typefaces, and each
    /// writer merges into it. A zoom, a clock format and a pin list written through this door must
    /// survive a theme write and a typeface write, and must come back on the next ask.
    #[test]
    fn view_choices_are_stored_on_the_host_and_merge_with_the_theme_and_the_faces() {
        let dir = std::env::temp_dir().join("unstrata-ui-prefs-merge");
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(dir.clone(), dir.clone());

        let Some(Reply::Json(answer, StatusCode::OK)) = handle("POST", "/api/ui/settings", serde_json::json!({
            "uiZoom": 1.15,
            "timeFormat": "full_iso",
            "pins": ["chat-1", "chat-2"],
            "soundVolume": 60,
        }), &state)
            else { panic!("a view choice this window can paint is stored") };
        assert_eq!(answer["ok"], true, "the write reports it landed");
        assert_eq!(answer["ui"]["uiZoom"].as_f64(), Some(1.15));
        assert_eq!(answer["ui"]["timeFormat"].as_str(), Some("full_iso"));
        assert_eq!(answer["ui"]["pins"].as_array().map(|v| v.len()), Some(2));

        let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/ui/settings", serde_json::json!({}), &state)
            else { panic!("the door answers the stored choices") };
        assert_eq!(viewed["uiZoom"].as_f64(), Some(1.15), "the next ask reads the same file");
        assert!(viewed.get("logsFollow").is_none(), "a choice nobody made is absent, not invented");

        // Neither of the other owners may erase these: one file, three writers, merging every time.
        let Reply::Json(_, StatusCode::OK) = fonts_save(serde_json::json!({ "code": "console" }), &state)
            else { panic!("the typeface door answers") };
        assert_eq!(prefs::read(&state)["uiZoom"].as_f64(), Some(1.15), "the typeface write kept the zoom");
        assert_eq!(prefs::read(&state)["code"].as_str(), Some("console"), "and the face landed beside it");
        assert_eq!(prefs::read(&state)["pins"].as_array().map(|v| v.len()), Some(2), "the pins survived too");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A value this window cannot paint is refused with the key named, and nothing is written: a stale
    /// request must not leave a zoom the document cannot draw or a key no painter reads.
    #[test]
    fn a_view_choice_this_window_cannot_paint_is_refused_and_names_the_key() {
        let dir = std::env::temp_dir().join("unstrata-ui-prefs-refused");
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(dir.clone(), dir.clone());

        let Some(Reply::Json(reason, StatusCode::BAD_REQUEST)) = handle("POST", "/api/ui/settings", serde_json::json!({ "uiZoom": 4.0 }), &state)
            else { panic!("a zoom outside the range the window paints is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("uiZoom"), "the refusal names the key");

        let Some(Reply::Json(reason, StatusCode::BAD_REQUEST)) = handle("POST", "/api/ui/settings", serde_json::json!({ "fontUI": "grotesk" }), &state)
            else { panic!("a key this door does not own is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("fontUI"), "the refusal names the key it refused");
        assert!(!state.data_dir.join("ui_prefs.json").exists(), "a refused write leaves nothing behind");

        let Some(Reply::Json(reason, StatusCode::BAD_REQUEST)) = handle("POST", "/api/ui/settings", serde_json::json!({ "pins": ["ok", 7] }), &state)
            else { panic!("a pin list holding a non-string is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("pins"), "the refusal names the pin list");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The run-side choices ride the same file: the bypass and safety switches are stored on the host.
    /// A mode no request builder can assemble is refused with the key named, and storing a run choice
    /// never erases a view choice.
    #[test]
    fn a_run_choice_is_stored_on_the_host_and_a_mode_no_request_can_use_is_refused() {
        let dir = std::env::temp_dir().join("unstrata-run-prefs");
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(dir.clone(), dir.clone());

        let Some(Reply::Json(answer, StatusCode::OK)) = handle(
            "POST",
            "/api/ui/settings",
            serde_json::json!({
                "bypassMode": "stealth_code",
                "strictEnglishOn": true,
                "contentSafetyOn": false,
                "uiZoom": 1.2,
            }),
            &state,
        ) else { panic!("the run choices are stored on the host") };
        assert_eq!(answer["ok"], serde_json::json!(true));

        let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/ui/settings", serde_json::json!({}), &state)
            else { panic!("the door answers the stored choices") };
        assert_eq!(viewed["contentSafetyOn"], serde_json::json!(false));
        assert_eq!(viewed["uiZoom"], serde_json::json!(1.2), "a run choice does not erase a view choice");
        assert!(viewed.get("thinkingLevel").is_none(), "a thinking level has no writer yet, so the door stores none");

        let Some(Reply::Json(reason, StatusCode::BAD_REQUEST)) = handle("POST", "/api/ui/settings", serde_json::json!({ "thinkingLevel": "max" }), &state)
            else { panic!("a choice no control on this window writes is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("thinkingLevel"), "the refusal names the key it refused");

        let Some(Reply::Json(reason, StatusCode::BAD_REQUEST)) = handle("POST", "/api/ui/settings", serde_json::json!({ "bypassMode": "everything" }), &state)
            else { panic!("a bypass mode no request can assemble is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("bypassMode"), "the refusal names the mode it refused");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_chat_this_window_last_opened_is_an_id_on_the_host_and_a_path_is_refused() {
        let dir = std::env::temp_dir().join("unstrata-open-chat-prefs");
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(dir.clone(), dir.clone());

        let Some(Reply::Json(answer, StatusCode::OK)) = handle(
            "POST",
            "/api/ui/settings",
            serde_json::json!({ "sessionOpen": "s1k3d9", "uiZoom": 1.1 }),
            &state,
        ) else { panic!("the open chat is a choice the host stores") };
        assert_eq!(answer["ok"], serde_json::json!(true));

        let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/ui/settings", serde_json::json!({}), &state)
            else { panic!("the door answers the stored choices") };
        assert_eq!(viewed["sessionOpen"], serde_json::json!("s1k3d9"));
        assert_eq!(viewed["uiZoom"], serde_json::json!(1.1), "an open chat does not erase a view choice");

        // Clearing the choice is legal: a window that pressed "New chat" must not reopen a chat later.
        let Some(Reply::Json(cleared, StatusCode::OK)) = handle(
            "POST",
            "/api/ui/settings",
            serde_json::json!({ "sessionOpen": "" }),
            &state,
        ) else { panic!("an empty open chat clears the choice") };
        assert_eq!(cleared["ui"]["sessionOpen"], serde_json::json!(""));

        // A path is not an id: the door stores a name, never a location on disk.
        let Some(Reply::Json(reason, StatusCode::BAD_REQUEST)) = handle(
            "POST",
            "/api/ui/settings",
            serde_json::json!({ "sessionOpen": "../sessions/s1k3d9.jsonl" }),
            &state,
        ) else { panic!("an open chat that is a path is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("sessionOpen"), "the refusal names the key it refused");

        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn the_tools_this_window_allows_are_a_list_of_names_the_host_stores() {
        let dir = std::env::temp_dir().join("unstrata-tool-permission-prefs");
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(dir.clone(), dir.clone());

        // The answer lists only the families this window allows; anything unlisted stays off.
        let Some(Reply::Json(answer, StatusCode::OK)) = handle(
            "POST",
            "/api/ui/settings",
            serde_json::json!({ "toolPermissions": ["shell", "docs"] }),
            &state,
        ) else { panic!("a list of allowed tool families is a choice the host stores") };
        assert_eq!(answer["ok"], serde_json::json!(true));

        let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/ui/settings", serde_json::json!({}), &state)
            else { panic!("the door answers the stored choices") };
        assert_eq!(viewed["toolPermissions"], serde_json::json!(["shell", "docs"]));

        // An empty list is a real answer: every tool off, not a missing key.
        let Some(Reply::Json(off, StatusCode::OK)) = handle(
            "POST",
            "/api/ui/settings",
            serde_json::json!({ "toolPermissions": [] }),
            &state,
        ) else { panic!("allowing nothing is a choice the host stores") };
        assert_eq!(off["ui"]["toolPermissions"], serde_json::json!([]));

        // A family no door gates is refused: storing it would promise a tool the wire never reads.
        let Some(Reply::Json(reason, StatusCode::BAD_REQUEST)) = handle(
            "POST",
            "/api/ui/settings",
            serde_json::json!({ "toolPermissions": ["shell", "teleport"] }),
            &state,
        ) else { panic!("a tool family outside the gated list is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("toolPermissions"), "the refusal names the key it refused");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_task_list_the_board_paints_is_a_file_on_the_host() {
        let dir = std::env::temp_dir().join("unstrata-task-list-host");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(dir.clone(), dir.clone());

        // A fresh host holds no tasks, and says so with the counts the board groups them into.
        let Some(Reply::Json(empty, StatusCode::OK)) = handle("GET", "/api/tasks", serde_json::json!({}), &state)
            else { panic!("an empty board answers with its counts") };
        assert_eq!(empty["tasks"], serde_json::json!([]));
        assert_eq!(empty["running"], serde_json::json!(0));
        assert_eq!(empty["done"], serde_json::json!(0));

        let Some(Reply::Json(written, StatusCode::OK)) = handle(
            "POST",
            "/api/tasks/save",
            serde_json::json!({ "tasks": [{ "text": "Index notes.md", "done": false }, { "text": "Write the report", "done": true }] }),
            &state,
        ) else { panic!("the board can store its list") };
        assert_eq!(written["running"], serde_json::json!(1), "one task is still open");
        assert_eq!(written["done"], serde_json::json!(1), "one task is finished");

        // The file is what the next read answers from, so the list survives the window that wrote it.
        assert!(dir.join("tasks.json").exists(), "the list is a file on the host");
        let Some(Reply::Json(read, StatusCode::OK)) = handle("GET", "/api/tasks", serde_json::json!({}), &state)
            else { panic!("the board reads its list back") };
        assert_eq!(read["tasks"][0]["text"], serde_json::json!("Index notes.md"));
        assert_eq!(read["tasks"][1]["done"], serde_json::json!(true));

        // A row the board cannot paint is refused rather than stored.
        let Some(Reply::Json(reason, StatusCode::BAD_REQUEST)) = handle(
            "POST",
            "/api/tasks/save",
            serde_json::json!({ "tasks": [{ "text": "", "done": false }] }),
            &state,
        ) else { panic!("an empty task line is refused") };
        assert!(reason["error"].as_str().unwrap_or("").contains("task line"), "the refusal says which row it refused");

        let Some(Reply::Json(flag, StatusCode::BAD_REQUEST)) = handle(
            "POST",
            "/api/tasks/save",
            serde_json::json!({ "tasks": [{ "text": "Keep the list readable", "done": "yes" }] }),
            &state,
        ) else { panic!("a done flag that is not true or false is refused") };
        assert!(flag["error"].as_str().unwrap_or("").contains("done flag"), "the refusal names the flag it refused");

        // A refused write leaves the stored list exactly as it was.
        let Some(Reply::Json(after, StatusCode::OK)) = handle("GET", "/api/tasks", serde_json::json!({}), &state)
            else { panic!("the board still reads the list it stored") };
        assert_eq!(after["tasks"].as_array().map(|a| a.len()), Some(2));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_column_widths_this_window_drags_are_a_choice_the_host_stores() {
        let dir = std::env::temp_dir().join("unstrata-geometry-prefs");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(dir.clone(), dir.clone());

        let Some(Reply::Json(answer, StatusCode::OK)) = handle(
            "POST",
            "/api/ui/settings",
            serde_json::json!({ "drawerWidth": 460.0, "sidebarWidth": 240.0, "railMode": true }),
            &state,
        ) else { panic!("a dragged width and a rail flag are choices the host stores") };
        assert_eq!(answer["ok"], serde_json::json!(true));

        let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/ui/settings", serde_json::json!({}), &state)
        else { panic!("the view of stored choices is an object") };
        assert_eq!(viewed["drawerWidth"], serde_json::json!(460.0));
        assert_eq!(viewed["sidebarWidth"], serde_json::json!(240.0));
        assert_eq!(viewed["railMode"], serde_json::json!(true));

        // A width outside the band the column can paint is refused by name, not clamped into a rail.
        let Some(Reply::Json(reason, StatusCode::BAD_REQUEST)) = handle(
            "POST",
            "/api/ui/settings",
            serde_json::json!({ "drawerWidth": 900.0 }),
            &state,
        ) else { panic!("a drawer width no layout can place is refused") };
        assert!(reason["error"].as_str().unwrap().contains("drawerWidth"));

        let Some(Reply::Json(reason, StatusCode::BAD_REQUEST)) = handle(
            "POST",
            "/api/ui/settings",
            serde_json::json!({ "sidebarWidth": 120.0 }),
            &state,
        ) else { panic!("a sidebar width no layout can place is refused") };
        assert!(reason["error"].as_str().unwrap().contains("sidebarWidth"));

        let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/ui/settings", serde_json::json!({}), &state)
        else { panic!("the view of stored choices is an object") };
        assert_eq!(viewed["drawerWidth"], serde_json::json!(460.0));
        assert_eq!(viewed["sidebarWidth"], serde_json::json!(240.0));

        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn the_chords_this_window_leaves_alone_are_a_table_the_host_stores() {
        let dir = std::env::temp_dir().join("unstrata-shortcut-prefs");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state = AppState::new(dir.clone(), dir.clone());

        let table = serde_json::json!({
            "palette": { "key": "k", "mod": true, "shift": false, "alt": false },
            "chat:slot:3": { "key": "3", "mod": true, "shift": false, "alt": false },
            "dictation": null,
        });
        let Some(Reply::Json(answer, StatusCode::OK)) = handle(
            "POST",
            "/api/ui/settings",
            serde_json::json!({ "shortcuts": table }),
            &state,
        ) else { panic!("a chord table is a choice the host stores") };
        assert_eq!(answer["ok"], serde_json::json!(true));

        let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/ui/settings", serde_json::json!({}), &state)
        else { panic!("the view of stored choices is an object") };
        assert_eq!(viewed["shortcuts"]["dictation"], serde_json::json!(null));
        assert_eq!(viewed["shortcuts"]["palette"]["key"], serde_json::json!("k"));

        // A chord without its modifier flags cannot be compared against a keypress, so it is refused.
        let Some(Reply::Json(reason, StatusCode::BAD_REQUEST)) = handle(
            "POST",
            "/api/ui/settings",
            serde_json::json!({ "shortcuts": { "palette": { "key": "k" } } }),
            &state,
        ) else { panic!("a chord with no modifier flags is refused") };
        assert!(reason["error"].as_str().unwrap().contains("shortcuts"));

        let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/ui/settings", serde_json::json!({}), &state)
        else { panic!("the view of stored choices is an object") };
        assert_eq!(viewed["shortcuts"]["palette"]["key"], serde_json::json!("k"));

        let _ = std::fs::remove_dir_all(&dir);
    }#[test]
fn the_folds_this_transcript_keeps_open_are_a_table_the_host_stores() {
    let dir = std::path::PathBuf::from(std::env::temp_dir().join("unstrata-diff-open"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state = crate::AppState::new(dir.clone(), dir.clone());

    let opened = serde_json::json!({ "diffOpen": { "s1024": true, "s2048": false } });
    let Some(Reply::Json(_, StatusCode::OK)) = handle("POST", "/api/ui/settings", opened.clone(), &state)
    else { panic!("a table of open folds is a choice the host stores") };

    let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/ui/settings", serde_json::json!({}), &state)
    else { panic!("the view of stored choices is an object") };
    assert_eq!(viewed["diffOpen"]["s1024"], serde_json::json!(true));
    assert_eq!(viewed["diffOpen"]["s2048"], serde_json::json!(false));

    let words = serde_json::json!({ "diffOpen": { "s1024": "the diff itself" } });
    let Some(Reply::Json(refused, StatusCode::BAD_REQUEST)) = handle("POST", "/api/ui/settings", words, &state)
    else { panic!("a fold carries an open flag, not the words under it") };
    assert_eq!(refused["error"].as_str().unwrap().contains("diffOpen"), true);

    let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/ui/settings", serde_json::json!({}), &state)
    else { panic!("the view of stored choices is an object") };
    assert_eq!(viewed["diffOpen"]["s1024"], serde_json::json!(true));

    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn the_versions_a_turn_steps_through_are_words_the_host_keeps() {
    let dir = std::path::PathBuf::from(std::env::temp_dir().join("unstrata-turn-versions"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state = crate::AppState::new(dir.clone(), dir.clone());

    let written = serde_json::json!({
        "versions": { "sess-1::3": { "versions": ["first answer", "second answer"], "active": 1 } }
    });
    let Some(Reply::Json(_, StatusCode::OK)) = handle("POST", "/api/turn/versions/save", written, &state)
    else { panic!("a turn's alternate answers are conversation content the host keeps") };
    assert!(dir.join("turn_versions.json").exists());

    let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/turn/versions", serde_json::json!({}), &state)
    else { panic!("the version store answers with the map the bar reads") };
    assert_eq!(viewed["versions"]["sess-1::3"]["active"], serde_json::json!(1));
    assert_eq!(viewed["versions"]["sess-1::3"]["versions"].as_array().unwrap().len(), 2);

    let too_many = serde_json::json!({
        "versions": { "sess-1::3": { "versions": ["a", "b", "c", "d", "e", "f", "g", "h", "i"], "active": 0 } }
    });
    let Some(Reply::Json(refused, StatusCode::BAD_REQUEST)) = handle("POST", "/api/turn/versions/save", too_many, &state)
    else { panic!("the bar paints at most eight versions of a turn") };
    assert_eq!(refused["error"].as_str().unwrap().contains("sess-1::3"), true);

    let stray = serde_json::json!({ "versions": { "sess-1::3": { "versions": ["a"], "active": 4 } } });
    let Some(Reply::Json(refused, StatusCode::BAD_REQUEST)) = handle("POST", "/api/turn/versions/save", stray, &state)
    else { panic!("a turn cannot point at a version it does not have") };
    assert_eq!(refused["error"].as_str().unwrap().contains("sess-1::3"), true);

    let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/turn/versions", serde_json::json!({}), &state)
    else { panic!("the version store answers with the map the bar reads") };
    assert_eq!(viewed["versions"]["sess-1::3"]["active"], serde_json::json!(1));

    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn the_run_choices_the_carrier_sends_are_a_file_the_host_keeps() {
    let dir = std::path::PathBuf::from(std::env::temp_dir().join("unstrata-run-settings"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state = crate::AppState::new(dir.clone(), dir.clone());

    let asked = serde_json::json!({
        "thinking": "max",
        "temperature": 0.7,
        "topK": 40,
        "output": 4096,
        "mode": "plan",
        "stop": ["END_TURN"]
    });
    let Some(Reply::Json(_, StatusCode::OK)) = handle("POST", "/api/run/settings/save", asked, &state)
    else { panic!("the run choices are a file the host keeps") };
    assert!(dir.join("run_settings.json").exists());

    let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/run/settings", serde_json::json!({}), &state)
    else { panic!("the run door answers with the choices themselves") };
    assert_eq!(viewed["thinking"], serde_json::json!("max"));

    let drifted = serde_json::json!({ "temperature": 1.4 });
    let Some(Reply::Json(refused, StatusCode::BAD_REQUEST)) = handle("POST", "/api/run/settings/save", drifted, &state)
    else { panic!("a sampling setting outside the painted range is refused, not clamped") };
    assert_eq!(refused["error"].as_str().unwrap().contains("temperature"), true);

    let foreign = serde_json::json!({ "retiredCloudGate": "high" });
    let Some(Reply::Json(refused, StatusCode::BAD_REQUEST)) = handle("POST", "/api/run/settings/save", foreign, &state)
    else { panic!("a run choice this host does not own is refused") };
    assert_eq!(refused["error"].as_str().unwrap().contains("retiredCloudGate"), true);

    let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/run/settings", serde_json::json!({}), &state)
    else { panic!("the run door answers with the choices themselves") };
    assert_eq!(viewed["temperature"], serde_json::json!(0.7));

    let _ = std::fs::remove_dir_all(&dir);
}
/* Stage 9.7c-C4: the presence penalty is a run choice like the others - the run plate paints a
   slider for it, the wire carries it, and the store keeps it inside the band the engine itself
   validates (engine/budget.rs: presence_penalty -2..2). A figure outside the band is refused, and
   a refused save keeps the figure the host already holds. */
#[test]
fn the_presence_penalty_is_a_run_choice_the_host_keeps_inside_the_engine_band() {
    let dir = std::path::PathBuf::from(std::env::temp_dir().join("unstrata-presence-penalty"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state = crate::AppState::new(dir.clone(), dir.clone());

    let asked = serde_json::json!({ "presencePenalty": 0.2 });
    let Some(Reply::Json(_, StatusCode::OK)) = handle("POST", "/api/run/settings/save", asked, &state)
    else { panic!("the presence penalty is a file the host keeps") };
    let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/run/settings", serde_json::json!({}), &state)
    else { panic!("the run door answers with the choices themselves") };
    assert_eq!(viewed["presencePenalty"], serde_json::json!(0.2));

    // The band edges the engine validates are the band edges the store accepts.
    let edges = serde_json::json!({ "presencePenalty": -2.0 });
    let Some(Reply::Json(_, StatusCode::OK)) = handle("POST", "/api/run/settings/save", edges, &state)
    else { panic!("the lower edge of the engine band is a figure the store keeps") };
    let edges = serde_json::json!({ "presencePenalty": 2.0 });
    let Some(Reply::Json(_, StatusCode::OK)) = handle("POST", "/api/run/settings/save", edges, &state)
    else { panic!("the upper edge of the engine band is a figure the store keeps") };

    let drifted = serde_json::json!({ "presencePenalty": 2.5 });
    let Some(Reply::Json(refused, StatusCode::BAD_REQUEST)) = handle("POST", "/api/run/settings/save", drifted, &state)
    else { panic!("a figure outside the engine band is refused, not clamped") };
    assert_eq!(refused["error"].as_str().unwrap().contains("presencePenalty"), true);
    let Some(Reply::Json(viewed, StatusCode::OK)) = handle("GET", "/api/run/settings", serde_json::json!({}), &state)
    else { panic!("the run door answers with the choices themselves") };
    assert_eq!(
        viewed["presencePenalty"],
        serde_json::json!(2.0),
        "a refused save keeps the figure the host already holds"
    );

    let not_a_number = serde_json::json!({ "presencePenalty": "warm" });
    let Some(Reply::Json(_, StatusCode::BAD_REQUEST)) = handle("POST", "/api/run/settings/save", not_a_number, &state)
    else { panic!("a word is not a number the sampler can carry") };

    let _ = std::fs::remove_dir_all(&dir);
}
#[test]
fn the_load_profile_is_a_host_choice_and_an_unknown_one_is_refused() {
    let dir = std::path::PathBuf::from(std::env::temp_dir().join("unstrata-load-profile"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state = crate::AppState::new(dir.clone(), dir.clone());

    // A host with no run file raises the engine at full speed; it invents no third schedule.
    assert_eq!(crate::compat::load_profile(&dir), "max");

    let asked = serde_json::json!({ "loadProfile": "background" });
    let Some(Reply::Json(_, StatusCode::OK)) = handle("POST", "/api/run/settings/save", asked, &state)
    else { panic!("the load profile is a file the host keeps") };
    assert_eq!(crate::compat::load_profile(&dir), "background");

    let foreign = serde_json::json!({ "loadProfile": "turbo" });
    let Some(Reply::Json(refused, StatusCode::BAD_REQUEST)) = handle("POST", "/api/run/settings/save", foreign, &state)
    else { panic!("a schedule this app never runs is refused, not clamped to something close") };
    assert_eq!(refused["error"].as_str().unwrap().contains("loadProfile"), true);
    assert_eq!(
        crate::compat::load_profile(&dir),
        "background",
        "a refused save keeps the profile the host already holds"
    );

    // A corrupt file fails closed to the restricted profile rather than raising full resources.
    std::fs::write(dir.join("run_settings.json"), "not json").unwrap();
    assert_eq!(crate::compat::load_profile(&dir), "background");

    let _ = std::fs::remove_dir_all(&dir);
}

/// The theme doors above were exercised through their own functions; the shipped switcher reaches them
/// through the router, which has its own path guard before any folder is opened. This drives the same
/// choices over the wire so both halves are pinned together: the route table's guard and the door's id
/// discipline.
#[test]
fn a_theme_choice_and_its_removal_are_answered_through_the_router_with_its_own_path_guard() {
    let dir = std::env::temp_dir().join("unstrata-theme-doors");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state = AppState::new(dir.clone(), dir.clone());
    let shelf = dir.join("ui").join("themes");
    std::fs::create_dir_all(&shelf).expect("theme folder");
    std::fs::write(dir.join("ui").join("index.html"), "<html></html>").expect("ui marker");
    for (id, name) in [("amoled-black", "Amoled Black"), ("clay", "Clay")] {
        let shipped = serde_json::json!({ "id": id, "name": name, "colors": { "bg": "#101010", "accent": "#ffffff" } });
        std::fs::write(shelf.join(format!("{id}.json")), serde_json::to_string(&shipped).unwrap()).expect("theme file");
    }

    let Reply::Json(answer, StatusCode::OK) = handle("GET", "/api/palette", serde_json::json!({}), &state).expect("the palette is answered")
    else { panic!("the palette answers with a body") };
    assert_eq!(answer["items"].as_array().map(|a| a.len()), Some(2), "the router hands out the folder's themes");

    let Reply::Json(chosen, StatusCode::OK) = handle("POST", "/api/palette", serde_json::json!({ "id": "clay" }), &state).expect("the choice is answered")
    else { panic!("a theme the folder holds is stored") };
    assert_eq!(chosen["active_theme"].as_str(), Some("clay"), "the router stores the id it was given");
    assert_eq!(crate::compat::prefs::read(&state)["active_theme"].as_str(), Some("clay"), "and the choice lands on the host");

    let Reply::Json(refusal, StatusCode::BAD_REQUEST) = handle("POST", "/api/palette", serde_json::json!({ "id": "nope" }), &state).expect("an unknown theme is answered")
    else { panic!("a theme nobody holds is refused") };
    assert!(refusal["error"].as_str().unwrap_or("").contains("nope"), "the refusal names the theme it refused");
    assert_eq!(crate::compat::prefs::read(&state)["active_theme"].as_str(), Some("clay"), "and nothing else moved");

    // The router answers exact routes in `handle` and path-suffixed ones in `handle_prefixed`; the
    // shipped switcher asks for both, so a removal is driven through the half that owns it.
    let Reply::Json(removed, StatusCode::OK) = handle_prefixed("DELETE", "/api/themes/clay", serde_json::json!({}), &state).expect("a custom theme is removable")
    else { panic!("the router removes a theme this person wrote") };
    assert_eq!(removed["id"].as_str(), Some("clay"), "the removal answers the id it removed");
    assert!(!shelf.join("clay.json").is_file(), "the file left the folder");

    let Reply::Json(kept, StatusCode::FORBIDDEN) = handle_prefixed("DELETE", "/api/themes/amoled-black", serde_json::json!({}), &state).expect("a built-in theme is answered")
    else { panic!("removing a shipped theme is refused with 403") };
    assert!(kept["error"].as_str().unwrap_or("").contains("cannot be deleted"), "the refusal says why");
    assert!(shelf.join("amoled-black.json").is_file(), "the shipped file is still on disk");

    // The router's guard lets a backslash through because it only looks at forward slashes; the door's own
    // alphabet refuses it before the folder is opened, so the pair of them is what keeps the disk safe.
    let Reply::Json(rejected, StatusCode::BAD_REQUEST) = handle_prefixed("DELETE", "/api/themes/a\\b", serde_json::json!({}), &state).expect("a smuggled id is answered")
    else { panic!("an id this folder may not name is refused with 400") };
    assert!(rejected["error"].as_str().unwrap_or("").contains("id"), "the refusal names the id it refused");
    assert!(!dir.join("a\\b.json").is_file(), "nothing was written or removed outside the folder");

    // A nested path is not a theme door at all: neither half of the router answers it as a removal, so
    // whatever the caller finally prints, no file on this host moved.
    for ask in [handle("DELETE", "/api/themes/a/b", serde_json::json!({}), &state), handle_prefixed("DELETE", "/api/themes/a/b", serde_json::json!({}), &state)] {
        match ask {
            None => {},
            Some(Reply::Json(_, status)) => assert!(status.is_client_error(), "a nested theme path is not answered as a removal"),
            Some(_) => panic!("a nested theme path is not answered as a write door"),
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

    #[test]
    fn a_vision_pair_folder_is_never_offered_as_a_chat_model() {
        use super::catalog::scan_models;
        let (state, dir) = temp_state("pair-scan");
        let chat_root = dir.join("models");
        std::fs::create_dir_all(&chat_root).unwrap();
        std::fs::write(chat_root.join("keep-me.gguf"), "weights").unwrap();
        let pair_root = state.data_dir.join("models").join("vision").join("qwen-pair");
        std::fs::create_dir_all(&pair_root).unwrap();
        std::fs::write(pair_root.join("main.gguf"), "weights").unwrap();
        std::fs::write(pair_root.join("mmproj-BF16.gguf"), "projector").unwrap();
        let found = scan_models(&state.exe_dir, &state.data_dir);
        let names: Vec<String> = found.iter().map(|model| model.path.clone()).collect();
        assert!(names.iter().any(|name| name.contains("keep-me")), "the chat weights on this disk are still listed");
        assert!(names.iter().all(|name| !name.contains("vision")), "the two halves of a vision pair are never offered as chat models");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Phase 9, item 5: one fact - how large the window the engine really serves is - is spelled
    /// differently by llama-server, by this host's facade, by a vLLM-style build and by a slots
    /// endpoint. The ceiling every screen and every compaction reads has to come from whichever spelling
    /// the engine in front of this host actually answers with.
    #[test]
    fn every_engine_spelling_of_the_context_ceiling_is_read() {
        clear_reported_ctx();
        assert_eq!(reported_ctx(), None, "no sample is no number");
        for sample in [
            serde_json::json!({ "default_generation_settings": { "n_ctx": 32768 } }),
            serde_json::json!({ "meta": { "n_ctx": 32768 } }),
            serde_json::json!({ "n_ctx": 32768 }),
            serde_json::json!({ "max_context": 32768 }),
            serde_json::json!({ "max_model_len": 32768 }),
            serde_json::json!({ "slots": [{ "id": 0, "n_ctx": 32768 }] }),
        ] {
            clear_reported_ctx();
            note_reported_ctx(&sample);
            assert_eq!(reported_ctx(), Some(32768), "the ceiling is read from {sample}");
        }
        clear_reported_ctx();
        note_reported_ctx(&serde_json::json!({ "n_ctx": 0 }));
        assert_eq!(reported_ctx(), None, "a zero ceiling is not a ceiling");
        note_reported_ctx(&serde_json::json!({ "loaded": true }));
        assert_eq!(reported_ctx(), None, "an answer with no context in it changes nothing");
        clear_reported_ctx();
    }

    // ---------- Deep-hardening Stage 2: unified export and validated import ----------

    /// A session file with the full record: clock, reasoning trace and a tool call summary.
    fn seeded_transfer_state(tag: &str) -> (crate::AppState, std::path::PathBuf) {
        let (state, dir) = temp_state(tag);
        let messages = vec![
            serde_json::json!({ "role": "system", "content": "hidden directive" }),
            serde_json::json!({ "role": "user", "content": "what is the weather", "at": "2026-12-01T10:00:00Z" }),
            serde_json::json!({
                "role": "assistant",
                "content": "Let me check.",
                "reasoning": "The user wants a lookup; I should call the tool.",
                "at": "2026-12-01T10:00:05Z",
                "tool_calls": [
                    { "id": "tc1", "function": { "name": "web_search", "arguments": "{\"q\":\"weather\"}" } }
                ]
            }),
            serde_json::json!({ "role": "assistant", "content": "It is raining.", "at": "2026-12-01T10:00:09Z" }),
        ];
        let save = save_session(
            serde_json::json!({ "id": "chat-transfer", "title": "Weather", "model": "qwen3-30b", "messages": messages }),
            &state,
        );
        assert!(matches!(save, Reply::Json(ref v, _) if v["written"].as_bool() == Some(true)), "seed saved");
        (state, dir)
    }

    #[test]
    fn the_json_export_carries_metadata_reasoning_and_tool_summaries() {
        let (state, dir) = seeded_transfer_state("xfer-json");
        let Reply::Json(v, _) = export_session(&state, "chat-transfer", "json") else { panic!("json export") };
        assert_eq!(v["ok"].as_bool(), Some(true));
        let body: serde_json::Value = serde_json::from_str(v["body"].as_str().unwrap()).expect("the body is JSON");
        assert_eq!(body["title"].as_str(), Some("Weather"));
        assert!(body["exportedAt"].as_str().is_some(), "the export is stamped");
        assert_eq!(body["model"].as_str(), Some("qwen3-30b"), "the model rides in the envelope");
        let turns = body["turns"].as_array().unwrap();
        assert_eq!(turns.len(), 3, "the system turn never exports");
        assert_eq!(turns[0]["at"].as_str(), Some("2026-12-01T10:00:00Z"), "the clock rides on the turn");
        assert!(turns[1]["reasoning"].as_str().unwrap().contains("call the tool"), "the reasoning trace rides on the turn");
        let tools = turns[1]["tools"].as_array().unwrap();
        assert_eq!(tools[0]["name"].as_str(), Some("web_search"), "the tool call is summarized by name");
        assert!(tools[0]["arguments"].as_str().unwrap().contains("weather"), "the arguments head rides along");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_markdown_export_carries_timestamps_model_and_sections() {
        let (state, dir) = seeded_transfer_state("xfer-md");
        let Reply::Json(v, _) = export_session(&state, "chat-transfer", "md") else { panic!("md export") };
        let body = v["body"].as_str().unwrap();
        assert!(body.contains("# Weather"), "the title leads");
        assert!(body.contains("qwen3-30b"), "the model is named");
        assert!(body.contains("2026-12-01T10:00:00Z"), "the turn clock rides");
        assert!(body.contains("**Reasoning**"), "the reasoning section is labelled");
        assert!(body.contains("web_search"), "the tool call is listed");
        assert!(!body.contains("hidden directive"), "the system turn never exports");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_html_export_escapes_every_imported_string() {
        let (state, dir) = temp_state("xfer-xss");
        let messages = vec![
            serde_json::json!({ "role": "user", "content": "<script>alert(\"x\")</script>" }),
            serde_json::json!({ "role": "assistant", "content": "ok \"><img src=x onerror=alert(1)> & 'quotes'" }),
        ];
        save_session(
            serde_json::json!({ "id": "chat-xss", "title": "<b>bold title</b>", "messages": messages }),
            &state,
        );
        let Reply::Json(v, _) = export_session(&state, "chat-xss", "html") else { panic!("html export") };
        let body = v["body"].as_str().unwrap();
        assert!(!body.contains("<script>"), "no raw script tag ever lands in the document");
        assert!(!body.contains("<b>bold"), "the title is escaped too");
        assert!(body.contains("&lt;script&gt;"), "the payload rides escaped");
        assert!(body.contains("&lt;/b&gt;"), "the closing tag is escaped");
        assert!(body.contains("&quot;") || body.contains("&#39;"), "quotes are escaped");
        assert!(!body.contains("<img"), "no raw img tag ever lands: the payload rides as text");
        assert!(body.contains("&lt;img"), "the injection rides escaped");
        assert!(v["filename"].as_str().unwrap().ends_with(".html"), "the file name is carried");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_html_export_carries_reasoning_and_tools_escaped() {
        let (state, dir) = seeded_transfer_state("xfer-html2");
        let Reply::Json(v, _) = export_session(&state, "chat-transfer", "html") else { panic!("html export") };
        let body = v["body"].as_str().unwrap();
        assert!(body.contains("Reasoning"), "the reasoning block renders");
        assert!(body.contains("web_search"), "the tool summary renders");
        assert!(body.contains("qwen3-30b"), "the model line renders");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_json_export_round_trips_through_the_import_door() {
        let (state, dir) = seeded_transfer_state("xfer-roundtrip");
        let Reply::Json(v, _) = export_session(&state, "chat-transfer", "json") else { panic!("json export") };
        let exported: serde_json::Value = serde_json::from_str(v["body"].as_str().unwrap()).unwrap();
        let Reply::Json(reply, _) = import_session(&state, &exported) else { panic!("import answers JSON") };
        assert_eq!(reply["imported"].as_bool(), Some(true), "the import landed");
        let new_id = reply["id"].as_str().unwrap().to_string();
        assert_ne!(new_id, "chat-transfer", "the import takes a fresh id");
        let session = read_session(&state, &new_id).expect("the imported session reads back").expect("session exists");
        let texts: Vec<String> = session["messages"]
            .as_array().unwrap()
            .iter()
            .filter_map(|m| m["content"].as_str().map(String::from))
            .collect();
        assert!(texts.iter().any(|t| t == "what is the weather"), "the user turn survived the round trip");
        assert!(texts.iter().any(|t| t == "It is raining."), "the final answer survived");
        assert!(!session["messages"].as_array().unwrap().iter().any(|m| m["role"].as_str() == Some("system")), "no system row comes back");
        assert!(read_session(&state, "chat-transfer").expect("read result").is_some(), "the original session still reads");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn two_imports_of_the_same_body_never_collide() {
        let (state, dir) = temp_state("xfer-collide");
        let body = serde_json::json!({ "title": "Copy", "messages": [ { "role": "user", "text": "one" }, { "role": "assistant", "text": "two" } ] });
        let Reply::Json(first, _) = import_session(&state, &body) else { panic!("first import") };
        let Reply::Json(second, _) = import_session(&state, &body) else { panic!("second import") };
        let id1 = first["id"].as_str().unwrap().to_string();
        let id2 = second["id"].as_str().unwrap().to_string();
        assert_ne!(id1, id2, "the two imports took different ids");
        assert!(sessions_dir(&state).join(format!("{id1}.jsonl")).exists());
        assert!(sessions_dir(&state).join(format!("{id2}.jsonl")).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_import_door_refuses_malformed_bodies() {
        let (state, dir) = temp_state("xfer-malformed");
        assert!(matches!(import_session(&state, &serde_json::json!([])), Reply::Json(_, StatusCode::BAD_REQUEST)));
        assert!(matches!(import_session(&state, &serde_json::json!("text")), Reply::Json(_, StatusCode::BAD_REQUEST)));
        assert!(matches!(import_session(&state, &serde_json::json!({ "title": "x" })), Reply::Json(_, StatusCode::BAD_REQUEST)));
        assert!(matches!(import_session(&state, &serde_json::json!({ "messages": [] })), Reply::Json(_, StatusCode::BAD_REQUEST)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_import_door_refuses_foreign_roles_and_rows_without_text() {
        let (state, dir) = temp_state("xfer-roles");
        let system_row = serde_json::json!({ "messages": [ { "role": "system", "content": "sneaky directive" } ] });
        let Reply::Json(_v, code) = import_session(&state, &system_row) else { panic!("import answers JSON") };
        assert_eq!(code, StatusCode::BAD_REQUEST, "a system row never imports");
        let no_text = serde_json::json!({ "messages": [ { "role": "user" } ] });
        assert!(matches!(import_session(&state, &no_text), Reply::Json(_, StatusCode::BAD_REQUEST)));
        let row_array = serde_json::json!({ "messages": [ "just a string" ] });
        assert!(matches!(import_session(&state, &row_array), Reply::Json(_, StatusCode::BAD_REQUEST)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_import_door_refuses_an_oversized_turn() {
        let (state, dir) = temp_state("xfer-oversize");
        let huge = "x".repeat(600 * 1024);
        let body = serde_json::json!({ "messages": [ { "role": "user", "text": huge } ] });
        let Reply::Json(_v, code) = import_session(&state, &body) else { panic!("import answers JSON") };
        assert_eq!(code, StatusCode::BAD_REQUEST, "a 600 KiB turn is over the 512 KiB ceiling");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_import_door_scrubs_wire_noise_from_imported_text() {
        let (state, dir) = temp_state("xfer-scrub");
        let body = serde_json::json!({
            "messages": [
                { "role": "user", "text": "hello\n[MEMORY] routed\n<|im_start|>junk" },
                { "role": "assistant", "text": "hi\n[CONVERSATION_DIGEST] old", "reasoning": "<think>inner</think>" }
            ]
        });
        let Reply::Json(reply, _) = import_session(&state, &body) else { panic!("import answers JSON") };
        assert_eq!(reply["imported"].as_bool(), Some(true));
        let session = read_session(&state, reply["id"].as_str().unwrap()).expect("read result").expect("session exists");
        let all = session["messages"].to_string();
        assert!(!all.contains("[MEMORY]"), "memory flags never ride in");
        assert!(!all.contains("[CONVERSATION_DIGEST]"), "digests never ride in");
        assert!(!all.contains("<|im_start|>"), "wire markers never ride in");
        assert!(!all.contains("<think>"), "thinking markers never ride in");
        assert!(all.contains("hello"), "the real text survives the scrub");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_import_door_accepts_the_export_turns_shape_and_keeps_reasoning_and_clocks() {
        let (state, dir) = temp_state("xfer-turns");
        let body = serde_json::json!({
            "title": "From export",
            "turns": [
                { "role": "user", "text": "q", "at": "2026-01-01T00:00:00Z" },
                { "role": "assistant", "text": "a", "reasoning": "because" }
            ]
        });
        let Reply::Json(reply, _) = import_session(&state, &body) else { panic!("import answers JSON") };
        let session = read_session(&state, reply["id"].as_str().unwrap()).expect("read result").expect("session exists");
        assert_eq!(session["messages"][0]["at"].as_str(), Some("2026-01-01T00:00:00Z"), "the clock rides in");
        assert_eq!(session["messages"][1]["reasoning"].as_str(), Some("because"), "the reasoning rides in");
        let list = sessions(&state);
        assert!(list["sessions"].as_array().unwrap().iter().any(|r| r["id"].as_str() == reply["id"].as_str()), "the import is listed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_import_title_is_trimmed_and_capped() {
        let (state, dir) = temp_state("xfer-title");
        let long_title = "t".repeat(400);
        let body = serde_json::json!({
            "title": format!("  {long_title}  "),
            "messages": [ { "role": "user", "text": "q" } ]
        });
        let Reply::Json(reply, _) = import_session(&state, &body) else { panic!("import answers JSON") };
        let title = reply["title"].as_str().unwrap();
        assert!(title.chars().count() <= 200, "the title is capped");
        assert!(title.starts_with('t') && !title.ends_with(' '), "the title is trimmed");
        let _ = std::fs::remove_dir_all(&dir);
    }
    /// Stage 6 post-audit dig: the crash-remnant sweep clears the writer's own stamped temps two
    /// folders deep - the data root, the folders the writers sit in, and `sessions\` where the
    /// session writer drops its temps beside the chat files - and leaves every unstamped file alone.
    #[test]
    fn the_write_temp_sweep_clears_stamped_remnants_and_leaves_data_alone() {
        let dir = std::env::temp_dir().join(["unstrata-v2-wtempsweep-".to_string(), std::process::id().to_string()].join(""));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("workspace");
        let sessions = dir.join("sessions");
        std::fs::create_dir_all(&sub).expect("sub folder");
        std::fs::create_dir_all(&sessions).expect("sessions folder");
        std::fs::write(dir.join("turn_versions.json.tmp.6380.342"), "stale").expect("stamped root temp");
        std::fs::write(sub.join("projects.json.tmp.9.1"), "stale").expect("stamped deep temp");
        std::fs::write(sessions.join("chat.json.tmp.7.2"), "stale").expect("stamped session temp");
        std::fs::write(dir.join("keep.json"), "{}").expect("data");
        std::fs::write(dir.join("note.tmp.txt"), "data").expect("unstamped");
        let lines = crate::compat::purge_stale_write_temps(&dir);
        assert_eq!(lines.len(), 3, "all three stamped remnants are cleared: {}", lines.join(" | "));
        assert!(!dir.join("turn_versions.json.tmp.6380.342").exists(), "the root remnant is gone");
        assert!(!sub.join("projects.json.tmp.9.1").exists(), "the deep remnant is gone");
        assert!(!sessions.join("chat.json.tmp.7.2").exists(), "the session-layer remnant is gone");
        assert!(dir.join("keep.json").exists(), "the data file survives");
        assert!(dir.join("note.tmp.txt").exists(), "an unstamped .tmp name is somebody's data");
        assert!(crate::compat::purge_stale_write_temps(&dir).is_empty(), "the sweep is idempotent");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn per_model_context_is_the_compaction_ceiling() {
        let (state, dir) = temp_state("profile-context");
        std::fs::create_dir_all(&state.data_dir).expect("data folder");
        std::fs::write(state.data_dir.join(engine::RUN_CONFIG_FILE), serde_json::json!({
            "args": ["--max-context", "32768"]
        }).to_string()).expect("run config");
        engine::packs::save_model_profile(&state.data_dir, "a.gguf", &serde_json::json!({ "ctx_size": 8192 })).expect("a profile");
        engine::packs::save_model_profile(&state.data_dir, "b.gguf", &serde_json::json!({ "ctx_size": 16384 })).expect("b profile");
        clear_reported_ctx();
        assert_eq!(effective_max_context_for_model(&state, Some("a.gguf")), 8192);
        assert_eq!(effective_max_context_for_model(&state, Some("b.gguf")), 16384);
        assert_eq!(effective_max_context_for_model(&state, Some("other.gguf")), 32768);
        clear_reported_ctx();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch2b_sidecar_paths_are_shape_checked_and_confined() {
        let _port = engine::PortSlotGuard::acquire();
        let dir = std::env::temp_dir().join(format!("unstrata-batch2b-sidecar-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let exe = dir.join("release");
        let data = exe.join("data");
        let picker = dir.join("picker");
        std::fs::create_dir_all(&data).expect("data folder");
        std::fs::create_dir_all(&picker).expect("picker folder");
        let real = picker.join("real.gguf");
        std::fs::write(&real, "weights").expect("picker weights");
        let state = crate::AppState::new(exe.clone(), data.clone());
        let running = engine::running_for_test(&data);
        let active_config = running.config_path.clone();
        *state.engine_running.lock().expect("running lock") = Some(running);
        let sidecar_dir = data.join("sidecar");
        std::fs::create_dir_all(&sidecar_dir).expect("sidecar folder");
        let sidecar = engine::sidecar_path(&data, engine::engine_port());
        let write_models = |model: &str| {
            std::fs::write(&active_config, serde_json::json!({ "model": model }).to_string()).expect("active config");
            std::fs::write(&sidecar, serde_json::json!({ "model": model }).to_string()).expect("sidecar config");
        };
        for unsafe_name in [
            "../outside.gguf",
            r"\\server\share\model.gguf",
            r"\\?\UNC\server\share\model.gguf",
            r"C:\models\model.gguf:ads",
            "C:\\models\\bad\n.gguf",
        ] {
            write_models(unsafe_name);
            assert!(active_model_path(&state).is_none(), "unsafe active path: {unsafe_name}");
            assert!(loaded_model(&exe, &data).is_none(), "unsafe loaded path: {unsafe_name}");
        }
        let real_name = real.display().to_string();
        write_models(&real_name);
        assert_eq!(active_model_path(&state).as_deref(), Some(real_name.as_str()));
        assert_eq!(loaded_model(&exe, &data).as_deref(), Some(real_name.as_str()));
        let relative_dir = exe.join("models");
        std::fs::create_dir_all(&relative_dir).expect("relative models folder");
        std::fs::write(relative_dir.join("relative.gguf"), "weights").expect("relative weights");
        write_models("models/relative.gguf");
        assert_eq!(active_model_path(&state).as_deref(), Some("models/relative.gguf"));
        let resolved = confined_model_path(&exe, &data, "models/relative.gguf")
            .expect("confined relative model");
        assert!(resolved.is_absolute(), "confined resolution is absolute");
        let loaded = loaded_model(&exe, &data).expect("resolved loaded model");
        assert_eq!(loaded, strip_verbatim_prefix(&resolved.display().to_string()));
        write_models("mock");
        assert_eq!(active_model_path(&state).as_deref(), Some("mock"));
        assert_eq!(loaded_model(&exe, &data).as_deref(), Some("mock"));
        drop(state);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch2b_catalog_confines_shards_and_keeps_valid_rows() {
        let dir = std::env::temp_dir().join(format!("unstrata-batch2b-catalog-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let models = dir.join("models");
        let data = dir.join("data");
        std::fs::create_dir_all(&models).expect("models folder");
        std::fs::create_dir_all(&data).expect("data folder");
        let first = models.join("Pack-Test-Q4_K_XL-00001-of-00002.gguf");
        let second = models.join("Pack-Test-Q4_K_XL-00002-of-00002.gguf");
        let solo = models.join("Solo-Pack-Q8_0.gguf");
        std::fs::write(&first, vec![b'a'; 100]).expect("first shard");
        std::fs::write(&second, vec![b'b'; 50]).expect("second shard");
        std::fs::write(&solo, vec![b'c'; 10]).expect("single file");
        let found = scan_models(&dir, &data);
        let pack = found.iter().find(|model| model.name.contains("Pack-Test")).expect("confined pack row");
        assert_eq!(pack.bytes, 150);
        assert!(found.iter().any(|model| model.name.contains("Solo-Pack")));
        let roots = engine::confined_model_roots(&dir, &data, &models_roots(&dir, &data));
        let second_name = second.file_name().and_then(|name| name.to_str()).unwrap_or("").to_string();
        let filtered = super::catalog::scan_models_with_validator(&dir, &data, |candidate| {
            if candidate.file_name().and_then(|name| name.to_str()) == Some(second_name.as_str()) {
                None
            } else {
                engine::confined_model_candidate(&roots, &data, candidate)
            }
        });
        assert!(!filtered.iter().any(|model| model.name.contains("Pack-Test")), "escaping group is omitted");
        assert!(filtered.iter().any(|model| model.name.contains("Solo-Pack")), "valid model remains listed");
        let state = crate::AppState::new(dir.clone(), data.clone());
        let payload = library(&state);
        let variants = payload["variants"].as_array().cloned().unwrap_or_default();
        assert!(variants.iter().any(|row| row["name"].as_str().unwrap_or("").contains("Pack-Test")));
        assert!(variants.iter().any(|row| row["name"].as_str().unwrap_or("").contains("Solo-Pack")));
        drop(state);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch2b_atomic_writers_use_unique_create_new_temps_and_clean_failures() {
        let dir = std::env::temp_dir().join(format!("unstrata-batch2b-atomic-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("atomic folder");
        let (first, first_file) = super::session_keep::create_unique_temp_file(&dir, "unique.json")
            .expect("first unique temp");
        let (second, second_file) = super::session_keep::create_unique_temp_file(&dir, "unique.json")
            .expect("second unique temp");
        assert_ne!(first, second, "create_new temps are distinct");
        assert!(first.is_file() && second.is_file());
        drop(first_file);
        drop(second_file);
        std::fs::remove_file(&first).expect("first temp cleanup");
        std::fs::remove_file(&second).expect("second temp cleanup");
        let target = dir.join("state.json");
        atomic_write_file(&target, "one").expect("first atomic write");
        atomic_write_file(&target, "two").expect("second atomic write");
        assert_eq!(std::fs::read_to_string(&target).expect("atomic content"), "two");
        let session = dir.join("chat.jsonl");
        super::session_keep::durable_write(&session, "row\n").expect("durable write");
        assert_eq!(std::fs::read_to_string(&session).expect("session content"), "row\n");
        let blocked = dir.join("blocked");
        std::fs::create_dir_all(&blocked).expect("blocked target folder");
        std::fs::write(blocked.join("inside.txt"), "not empty").expect("blocked content");
        assert!(atomic_write_file(&blocked, "x").is_err());
        let session_blocked = dir.join("session-blocked");
        std::fs::create_dir_all(&session_blocked).expect("blocked session folder");
        std::fs::write(session_blocked.join("inside.txt"), "not empty").expect("blocked session content");
        assert!(super::session_keep::durable_write(&session_blocked, "x").is_err());
        let leftovers: Vec<String> = std::fs::read_dir(&dir).expect("atomic folder read")
            .filter_map(|entry| entry.ok().map(|entry| entry.file_name().to_string_lossy().to_string()))
            .filter(|name| name.contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty(), "failed writers leave no temp files: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch2b_reparse_decision_is_fail_closed_without_privilege() {
        assert!(reparse_decision(true, false));
        assert!(reparse_decision(false, true));
        assert!(reparse_decision(true, true));
        assert!(!reparse_decision(false, false));
        let dir = std::env::temp_dir().join(format!("unstrata-batch2b-reparse-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("reparse test folder");
        let target = dir.join("target.json");
        atomic_write_file(&target, "{}").expect("regular target write");
        let meta = std::fs::symlink_metadata(&target).expect("regular target metadata");
        assert!(!reparse_decision(meta.file_type().is_symlink(), crate::win::is_reparse_point(&target)));
        let _ = std::fs::remove_dir_all(&dir);
    }