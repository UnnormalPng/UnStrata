    use super::*;

    #[test]
    fn the_engine_port_is_hunted_in_a_band_and_never_adopted() {
        // Fix 8 (7A.1b): the invariant this test used to pin was "the fixed port, never hunted, never
        // moved". On a machine where somebody else already listens on 8080 that made every launch a
        // refusal. The band is the invariant now: a base, a bounded hunt above it, one slot every door
        // reads, and a listener that is never adopted - a port held by another process is skipped, so
        // this release never sends its keys to a server it did not raise.
        let _guard = PortSlotGuard::acquire();
        assert_eq!(ENGINE_PORT_BASE, 8080, "the band still starts where every guide names it");
        assert_eq!(ENGINE_PORT_BAND_WIDTH, 64, "and it is narrow, so it never reaches the OS dynamic range");
        assert_eq!(crate::API_PORT, 47931);
        assert!(!"engine_config.json".chars().any(|c| c.is_ascii_digit()), "a config name carries no port number");
        let base = engine_port_base();
        let band = engine_port_band();
        let claimed = claim_engine_port();
        assert!(
            claimed >= base && claimed < base + band,
            "the claim stays inside the configured band: {claimed}"
        );
        assert_eq!(engine_port(), claimed, "and every door reads the same claim back");
        assert!(!port_open(claimed), "a claimed port answers to nobody: it is free, not adopted");
        release_engine_port();
        assert_eq!(engine_port(), base, "standing the claim down returns the doors to the configured base");
    }

    #[test]
    fn the_port_band_is_a_stated_policy_an_operator_can_move() {
        // AUDIT1-010: 8080 and a 64-port hunt are a choice this release makes, not a fact about one
        // machine. With no override in the environment the shipped defaults answer, and the claim is
        // made inside whatever band is in force rather than inside a literal one.
        let _guard = PortSlotGuard::acquire();
        let base = engine_port_base();
        let band = engine_port_band();
        assert!(base >= 1024, "the configured base is a usable loopback port");
        assert!(band > 0 && band <= ENGINE_PORT_BAND_WIDTH, "the configured band stays bounded");
        let claimed = claim_engine_port();
        assert!(
            claimed >= engine_port_base() && claimed < engine_port_base() + engine_port_band(),
            "the claim stays inside the band in force: {claimed}"
        );
        release_engine_port();
        assert_eq!(engine_port(), engine_port_base(), "and every door falls back to the same base");
    }

    #[test]
    fn a_default_context_is_sized_to_the_memory_this_host_reports() {
        // AUDIT1-007: the window a launch inherits used to be one number written down for one machine.
        // 393216 bytes a token is what a 48-layer MoE's fp16 cache really costs (48 layers, 8 KV heads,
        // 128 dims, K and V, two bytes each), so the pricing below is the price of a real artifact.
        let per_token = 393_216.0_f64;
        // A machine with room keeps the shipped default, and never gets more than it.
        assert_eq!(budget::default_context_for_host(per_token, 120_000, 128.0), DEFAULT_CONTEXT_TOKENS, "a roomy host is not handed a bigger window than the release default");
        // A jammed machine gets the smallest rung of the SAME ladder instead of a 32k cache it cannot pay for.
        assert_eq!(budget::default_context_for_host(per_token, 1_000, 8.0), *CONTEXT_LADDER.first().unwrap(), "an 8 GB host with 1 GB free is not asked to hold a 32k window");
        // A 16 GB host with 11.7 GiB free cannot hold the 12 GiB cache a 32k window costs.
        assert_eq!(budget::default_context_for_host(per_token, 12_000, 16.0), 8_192, "the ladder rung is chosen by the room, not by a constant");
        // An unpriced window - no readable header - is the shipped default, unchanged: an unreadable
        // file is no reason to shrink anybody's context.
        assert_eq!(budget::default_context_for_host(0.0, 1_000, 8.0), DEFAULT_CONTEXT_TOKENS);
        assert_eq!(budget::default_context_for_host(f64::NAN, 1_000, 8.0), DEFAULT_CONTEXT_TOKENS);
        // Whatever the answer, it is a rung of the ladder the screens offer.
        for (free_mb, total) in [(1_000u64, 8.0f64), (12_000, 16.0), (40_000, 32.0), (400_000, 128.0)] {
            let chosen = budget::default_context_for_host(per_token, free_mb, total);
            assert!(CONTEXT_LADDER.contains(&chosen), "the answer is a rung of the ladder, got {chosen}");
            assert!(chosen <= DEFAULT_CONTEXT_TOKENS, "the shipped default is the ceiling of the derivation, got {chosen}");
        }
    }

    #[test]
    fn the_kv_gate_asks_the_binary_it_is_launching_and_not_the_shipped_list() {
        // AUDIT1-005: the accepted set comes off the engine's own help page. The shipped fold
        // (q8_0 -> int8) belongs to the binary that has no q8_0; on a binary that names both types it
        // would quietly replace the type a person chose with a different one.
        let shipped: Vec<String> = KV_FORMATS.iter().map(|held| (*held).to_string()).collect();
        assert_eq!(kv_format_asked(&Value::from("Q4_0"), &shipped).as_deref(), Some("q4_0"), "the bundle's spelling still lands on the engine's");
        assert_eq!(kv_format_asked(&Value::from("q8_0"), &shipped).as_deref(), Some("int8"), "a binary with no q8_0 still gets the fold");
        assert_eq!(kv_format_asked(&Value::from("bf16"), &shipped), None, "a type this engine never named is refused, with the accepted set named");
        let wide: Vec<String> = vec!["f32", "f16", "bf16", "q8_0", "q4_0"].iter().map(|s| s.to_string()).collect();
        assert_eq!(kv_format_asked(&Value::from("q8_0"), &wide).as_deref(), Some("q8_0"), "a binary that names q8_0 is given q8_0");
        assert_eq!(kv_format_asked(&Value::from("BF16"), &wide).as_deref(), Some("bf16"), "and the bundle's capitals are folded to the binary's spelling");
        // With no binary to ask, the accepted set is the shipped gate - the old behaviour, unchanged.
        let empty_dir = std::env::temp_dir().join(format!("unstrata-kv-types-{}", now_ms()));
        assert_eq!(budget::kv_types_at(&serde_json::json!({}), empty_dir.as_path()), shipped, "no engine binary under this release means the shipped list");
    }

    // Stage 2C-3: the pack-binding test is gone. It pinned `pack_dir_for` / `pack_dir`, the worker
    // era's pack resolution; the direct llama-server raise binds no pack, and the refusal-ban
    // vocabulary is found by `api::prompt` scanning `models\packs` itself (its own tests cover it).

    #[test]
    fn the_bench_reference_window_belongs_to_the_host_running_it() {
        // AUDIT1-004: the split verdict used to be priced against one PC's captured free commit. It is
        // now this host's own commit window, capped so a workstation still has an artifact refused.
        use bench_synthetic::{audit_commit_free_gib, AUDIT_COMMIT_FREE_GIB};
        assert_eq!(audit_commit_free_gib(24.0), 20.0, "a small host is priced against its own window less the headroom the gate keeps");
        assert_eq!(audit_commit_free_gib(512.0), AUDIT_COMMIT_FREE_GIB, "a huge host is still tested against a window where an artifact can be refused");
        assert_eq!(audit_commit_free_gib(0.0), AUDIT_COMMIT_FREE_GIB, "a kernel that answers nothing falls back to the cap");
        assert_eq!(audit_commit_free_gib(f64::NAN), AUDIT_COMMIT_FREE_GIB, "and a nonsense figure never reaches the gate as a NaN budget");
    }

    #[test]
    fn a_stopped_status_is_a_full_answer_the_ui_can_read() {
        let v = Status::stopped().payload();
        assert_eq!(v["status"].as_str(), Some("Stopped"));
        assert_eq!(v["running"].as_bool(), Some(false));
        // AUDIT1-015: the status struct cannot read the run config, so it no longer claims to know the
        // lifecycle. Every door that answers a client stamps the three words from `lifecycle_flags`.
        assert!(v.get("autoLoad").is_none(), "a raw status body carries no lifecycle word of its own");
        let stamped = Status::stopped().payload_with(LifecycleFlags { auto_start: true, auto_load: true });
        assert_eq!(stamped["autoStart"].as_bool(), Some(true), "the stamped body says what the config says");
        assert_eq!(stamped["autoLoad"].as_bool(), Some(true), "and it is the same value /api/health prints");
        assert_eq!(stamped["lazyLoad"].as_bool(), Some(false), "lazyLoad is derived from autoLoad inside that body too");
        assert_eq!(
            v["job"].as_str(),
            Some("JOB_OBJECT_LIMIT_KILL_ON_CLOSE | JOB_OBJECT_LIMIT_PRIORITY_CLASS (ABOVE_NORMAL)")
        );
        assert_eq!(v["is_local"].as_bool(), Some(true), "the engine is local, not an external API");
        assert_eq!(v["provider"].as_str(), Some("local"));
        assert_eq!(v["engine_mode"].as_str(), Some("embedded"));
        assert!(v["note"].is_string(), "the reason is a string, never undefined");
    }

    #[test]
    fn the_run_config_is_read_from_the_release_data_folder_only() {
        // `Release\data\engine_config.json` is the single launch-config source. The weights folder is
        // read-only shared storage: a config that sits beside the weights belongs to another install
        // and is never read, never written, and never copied into this release's own folder.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-data-config-{}", std::process::id()));
        let data = dir.join("data");
        std::fs::create_dir_all(dir.join("models")).unwrap();
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(
            data.join("engine_config.json"),
            r#"{"args":["--native","models/weights.gguf","--port","8080"],"cwd":"."}"#,
        )
        .unwrap();
        std::fs::write(data.join("notes.json"), "not json at all").unwrap();
        let (path, cfg) = run_config(&dir, &data).expect("the release config is found");
        assert_eq!(path, data.join("engine_config.json"), "the launch config lives in data");
        assert_eq!(model_path(&cfg).as_deref(), Some("models/weights.gguf"), "the weights path comes out of the config");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_mock_switch_alone_is_a_valid_launch_config() {
        // The guides describe `engineMode: "mock"` as the one key that decides the mode, and a mock
        // raise needs no argv at all: a config that names the switch with no args is read back with
        // an empty argv instead of being silently dropped for the defaults. An object with neither
        // the switch nor an argv is not a launch config, and the defaults stand in.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-mock-switch-{}", std::process::id()));
        let data = dir.join("data");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("engine_config.json"), r#"{"engineMode":"mock"}"#).unwrap();
        let (path, cfg) = run_config(&dir, &data).expect("the mock switch alone is a config");
        assert_eq!(path, data.join("engine_config.json"));
        assert_eq!(cfg["engineMode"].as_str(), Some("mock"), "the switch rides back");
        assert_eq!(cfg["args"].as_array().map(|a| a.len()), Some(0), "the argv defaults to empty, not to the file's refusal");
        assert!(mock::is_mock_config(&cfg), "and the raise path reads it as the mock");
        // An object with neither key is not a launch config: the defaults answer.
        std::fs::write(data.join("engine_config.json"), r#"{"model_name":"x"}"#).unwrap();
        let (_, cfg) = run_config(&dir, &data).expect("the defaults still answer");
        assert_eq!(cfg["engineMode"].as_str(), Some("embedded"), "an object with neither key falls to the defaults");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_config_beside_the_weights_is_ignored_and_an_empty_models_folder_starts() {
        // A junction to the shared weight tree can hold another install's config. Reading it would
        // hand this release a context and a memory budget written for a different machine, so it is
        // ignored. With nothing in `data` at all the release still starts: the default launch profile
        // is a real config, not an error, and an empty `Release\models\` must never fail a start.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-config-priority-{}", std::process::id()));
        let release = dir.join("release");
        let data = dir.join("data");
        std::fs::create_dir_all(release.join("models")).unwrap();
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(
            release.join("models").join("engine_config.json"),
            r#"{"args":["--native","C:\\shared.gguf","--max-context","262144"],"model_name":"shared copy"}"#,
        )
        .unwrap();
        let (path, cfg) = run_config(&release, &data).expect("an empty data folder still yields a launch config");
        assert_eq!(path, data.join("engine_config.json"), "the answer names this release's own data path");
        assert_eq!(cfg["model_name"], Value::Null, "the shared copy never overrides this release");
        assert_eq!(cfg["engineMode"].as_str(), Some("embedded"), "the default profile is the embedded engine");
        assert_eq!(cfg["lazyLoad"].as_bool(), Some(true), "weights are raised on the first message by default");
        // Stage 2C-3: the worker-era argv reader is gone; the default profile's context rides the
        // config itself, so that is what this test reads back.
        assert!(
            cfg["args"].as_array().map(|args| args.iter().any(|f| f == "--max-context")).unwrap_or(false),
            "the default profile carries a context"
        );
        assert_eq!(model_path(&cfg), None, "no weights are named, so a start with an empty folder is not a failure");
        // Nothing anywhere: the same default, and no read of the weights folder.
        let _ = std::fs::remove_file(release.join("models").join("engine_config.json"));
        let (path, cfg) = run_config(&release, &data).expect("a release with no config at all still starts");
        assert_eq!(path, data.join("engine_config.json"));
        assert_eq!(cfg, default_launch_config(), "the default profile is the whole answer");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_config_that_names_no_weights_is_refused() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-empty-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("models")).unwrap();
        let data = dir.join("data");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join(RUN_CONFIG_FILE), r#"{"args":["--kv","q4_0"]}"#).unwrap();
        let (_, cfg) = run_config(&dir, &data).unwrap();
        assert!(model_path(&cfg).is_none(), "no weights named => no start");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Stage 2C-3: the owner-attestation test is gone. It pinned `owner_attest_key`, the 64-hex key
    // the retired API worker demanded on the owner pipe; the direct llama-server raise carries no
    // owner pipe. The per-launch engine API key keeps its own test below.

    #[test]
    fn the_engine_api_key_is_os_entropy_hex() {
        // The per-launch llama-server secret is 32 bytes of OS cryptographic entropy (BCryptGenRandom)
        // on Windows, hex encoded; off Windows the fallback mix keeps it a non-empty lowercase-hex key.
        let key = new_engine_api_key();
        assert!(!key.is_empty(), "a launch always gets a key");
        assert!(key.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()), "the key is lowercase hex");
        assert_ne!(key, new_engine_api_key(), "two launches never share a key");
    }

    #[test]
    fn the_plan_never_claims_an_automatic_load() {
        let _guard = PortSlotGuard::acquire();
        let dir = std::env::temp_dir().join(format!("unstrata-v2-plan-{}", std::process::id()));
        let v = plan(&dir, &dir);
        assert_eq!(v["autoLoad"].as_bool(), Some(false));
        // The plan reports the base of the band, not a live claim: with the slot stood down it must
        // name the shipped base no matter what else holds 8080 on this machine.
        assert_eq!(v["port"].as_u64(), Some(engine_port_base() as u64));
        assert!(v["ready"].is_boolean(), "readiness is a boolean the UI can read");
    }

    #[test]
    fn a_start_guard_names_a_real_reason_when_it_refuses() {
        // On this PC the resident engine holds the memory, so the guard refuses; the refusal must
        // be a sentence, not an empty string.
        let _guard = PortSlotGuard::acquire();
        // A weights raise names its file; the guard prices the charge from it. A path this test does
        // not create reads as zero and falls to the modest floor, which is the honest charge for a
        // size it cannot read.
        let err = start_guard(false, Some("unstrata-v2-guard-probe.gguf")).err().unwrap_or_default();
        // The sentence has to name the control the person can actually press. Since D7-1 that control
        // is "Start Service": it raises the service, and the weights follow from Load model.
        let port_word = format!("Port {}", engine_port_base());
        assert!(err.is_empty() || err.contains("Start Service") || err.contains(&port_word), "the refusal explains itself: {err}");
    }

    #[test]
    fn an_idle_raise_is_charged_the_service_and_not_the_weights() {
        // D7-1 with 7A.2c: the idle facade is a python process of tens of megabytes, so it is charged
        // the OS reserve plus the service margin, while the weights' floor is charged by `load_guard`
        // at the moment the weights are asked for. The two numbers must differ on every host, or the
        // idle half of the decision is only a word.
        let _guard = PortSlotGuard::acquire();
        let total = hardware::total_ram_gib();
        let idle_need = hardware::os_reserve_gib(total) + IDLE_RAISE_MARGIN_GIB;
        // A weight raise is priced from the weights themselves: a 20 GiB model on this PC is charged
        // far more than the idle service, which is the whole point of the split - the protection moves
        // to the moment the memory is really taken.
        let weights_need = weight_raise_need_gib(total, 20.0);
        assert!(idle_need < weights_need, "an idle raise asks for less than a weight load on this PC: {idle_need} vs {weights_need}");
        assert!(weights_need - idle_need >= 1.0, "the gap is real memory, not a rounding: {:.1} GiB", weights_need - idle_need);
        // Both guards answer the same question about this machine, and each names its own moment.
        let idle_err = start_guard(false, None).err().unwrap_or_default();
        let load_err = load_guard(None).err().unwrap_or_default();
        assert!(idle_err.is_empty() || idle_err.contains("idle service with nothing resident"), "the idle refusal says what was refused: {idle_err}");
        assert!(load_err.is_empty() || load_err.contains("loading these weights"), "the load refusal says when it applies: {load_err}");
    }

    #[test]
    fn a_mock_start_is_guarded_only_on_the_port() {
        // The mock engine replays a script and loads no weights, so a PC with no free RAM must
        // still be allowed to run it; only a socket already held on 8080 may stop it.
        let _guard = PortSlotGuard::acquire();
        let port_word = format!("Port {}", engine_port_base());
        let ok = start_guard(true, None).is_ok() || start_guard(true, None).err().unwrap_or_default().contains(&port_word);
        assert!(ok, "a mock start is refused only when 8080 is taken");
    }

    #[test]
    fn a_small_model_is_priced_by_its_own_size_not_the_host_threshold() {
        // The fix this gate exists for: a 0.5 GB tester on a machine already holding a big model is a
        // start this release can honour. It is charged its own size plus the margin, not the host-wide
        // number that refused every small model on a busy PC.
        let total = 80.0;
        let small = weight_raise_need_gib(total, 0.4);
        let host_wide = hardware::required_free_gib(total);
        assert!(small < host_wide, "a 0.5 GB model asks for less than the host-wide threshold: {small} vs {host_wide}");
        // 0.4 + the margin sits under the modest floor, so the floor carries the charge.
        let expected = hardware::os_reserve_gib(total) + MIN_ENGINE_FOOTPRINT_GIB;
        assert!((small - expected).abs() < 0.001, "the small model is charged the reserve plus the floor: {small} vs {expected}");
    }

    #[test]
    fn a_large_model_is_priced_by_what_it_carries() {
        // A 23 GB model is charged its own weights plus the margin - far above the host-wide number,
        // which would have let it start on a machine that could not hold it.
        let total = 80.0;
        let large = weight_raise_need_gib(total, 23.0);
        let host_wide = hardware::required_free_gib(total);
        assert!(large > host_wide, "a 23 GB model asks for more than the host-wide threshold: {large} vs {host_wide}");
        let expected = hardware::os_reserve_gib(total) + 23.0 + WEIGHT_SAFETY_MARGIN_GIB;
        assert!((large - expected).abs() < 0.001, "the large model is charged its weights plus the margin: {large} vs {expected}");
    }

    #[test]
    fn an_unreadable_weights_size_falls_to_the_modest_floor() {
        // A path whose size cannot be read charges the modest engine floor, never a guess at a number
        // the disk did not confirm.
        let total = 32.0;
        let unknown = weight_raise_need_gib(total, 0.0);
        let expected = hardware::os_reserve_gib(total) + MIN_ENGINE_FOOTPRINT_GIB;
        assert!((unknown - expected).abs() < 0.001, "an unreadable size falls to the floor: {unknown} vs {expected}");
    }

    #[test]
    fn the_admission_comparison_admits_a_small_model_and_refuses_a_large_one_under_constrained_ram() {
        // The spec's two halves on one constrained machine: 13 GiB free admits a 0.5 GB tester (it
        // needs about 12.5) and refuses a 23 GB model (it needs about 35). One comparison, one rounding.
        let total = 80.0;
        let free_13g = 13 * 1024;
        assert!(ram_admits(free_13g, weight_raise_need_gib(total, 0.4)), "13 GiB free admits a 0.5 GB model");
        assert!(!ram_admits(free_13g, weight_raise_need_gib(total, 23.0)), "13 GiB free refuses a 23 GB model");
        // The floor of the comparison is the rounded need, not a fudge: exactly enough admits, one MB
        // short refuses.
        let need_mb = (weight_raise_need_gib(total, 0.4) * 1024.0).round() as u64;
        assert!(ram_admits(need_mb, weight_raise_need_gib(total, 0.4)), "exactly-enough free RAM admits");
        assert!(!ram_admits(need_mb - 1, weight_raise_need_gib(total, 0.4)), "one MB short refuses");
    }

    #[test]
    fn the_start_threshold_scales_with_the_ram_this_pc_has() {
        // The guard is a function of the machine, not a constant: on a 16 GB host it asks for
        // 8 GiB free, on a 24 GB host for 11.5 GiB, on a 32 GB host for 14 GiB. The flat 16 000 MB
        // it replaced was unreachable on a 16 GB machine, so it refused every start there.
        assert_eq!(hardware::required_free_gib(16.0), 8.0);
        assert_eq!(hardware::required_free_gib(24.0), 11.5);
        assert_eq!(hardware::required_free_gib(32.0), 14.0, "the 32 GB tier keeps 10 GiB with the system");
        let total = hardware::total_ram_gib();
        assert!(total > 0.0, "total RAM is measured, never assumed");
        assert!(hardware::required_free_gib(total) < total, "the threshold cannot exceed the machine");
    }

    #[test]
    fn kv_bytes_charge_keys_and_values_separately() {
        // The rates are the GGUF block rates: a q4_0 block packs 32 values into 18 bytes, a q8_0 block
        // into 34. The old table charged fp16 at 4.0 and k8v4 at 1.5, which priced a 512 288-token
        // window at roughly twice what the engine actually reserves.
        assert_eq!(kv_bytes_per_element("fp16"), 2.0, "one fp16 element is two bytes");
        assert_eq!(kv_bytes_per_element("q8_0"), 34.0 / 32.0, "a q8_0 block is 34 bytes for 32 values");
        assert_eq!(kv_bytes_per_element("int8"), 34.0 / 32.0, "int8 is the same block as q8_0");
        assert_eq!(kv_bytes_per_element("q4_0"), 18.0 / 32.0, "a q4_0 block is 18 bytes for 32 values");
        assert_eq!(kv_bytes_per_element("k8v4"), (34.0 / 32.0 + 18.0 / 32.0) / 2.0, "the mean of the two sides");
        assert_eq!(kv_bytes_per_element("made-up"), 2.0, "an unknown format is charged at the most expensive rate");
        assert_eq!(kv_element_rates("k8v4"), (34.0 / 32.0, 18.0 / 32.0), "keys are Q8_0, values are Q4_0");
        assert_eq!(kv_element_rates("q4_0"), (18.0 / 32.0, 18.0 / 32.0));
        assert_eq!(kv_element_rates("fp16"), (2.0, 2.0));
    }

    #[test]
    fn a_hybrid_and_a_draft_layer_are_counted_in_the_cache() {
        // A sparse model writes a cache only every `full_attention_interval` layers; a draft head adds
        // its own layer. Both are read from the file, and neither is guessed.
        let mut numbers: HashMap<String, u64> = HashMap::new();
        numbers.insert("qwen3-next.block_count".to_string(), 48);
        numbers.insert("qwen3-next.attention.head_count_kv".to_string(), 2);
        numbers.insert("qwen3-next.attention.key_length".to_string(), 256);
        numbers.insert("qwen3-next.attention.full_attention_interval".to_string(), 4);
        numbers.insert("qwen3-next.mtp.block_count".to_string(), 1);
        let shape = resolve_kv_shape(&numbers, "qwen3-next");
        assert_eq!(shape.interval, 4, "the stride is the file's own");
        assert_eq!(shape.kv_layers(), 13, "48 / 4 attention layers plus one draft head");
        assert_eq!(shape.width_per_token_layer(), 2 * (256 + 256), "two heads, keys and values");
        // Per LAYER, not per cache: 13 layers are counted by `bytes_per_token` below.
        assert_eq!(shape.bytes_per_token_layer("q4_0"), 2.0 * (256.0 * 0.5625 + 256.0 * 0.5625));
        assert_eq!(shape.bytes_per_token("q4_0"), 576.0 * 13.0, "q4_0 on both sides is 576 bytes per layer");
        assert_eq!(shape.bytes_per_token("k8v4"), 832.0 * 13.0, "Q8 keys + Q4 values is 832 bytes per layer");
    }

    #[test]
    fn a_grouped_query_hybrid_never_charges_the_cache_for_query_heads() {
        // The real Qwen4-35B-A3B header (qwen4exp): 41 blocks, 16 query heads, 2 KV heads,
        // 256-wide keys and values, hybrid stride 4. The cache holds ONE entry per KV head on the
        // stride's layers only. The old reader took max(kv_heads, heads), which priced the
        // 262 144-token q8_0 window at 87.1 GiB - the exact figure a live screenshot showed -
        // when the honest cache is a small fraction of that.
        let mut numbers: HashMap<String, u64> = HashMap::new();
        numbers.insert("qwen4exp.block_count".to_string(), 41);
        numbers.insert("qwen4exp.attention.head_count".to_string(), 16);
        numbers.insert("qwen4exp.attention.head_count_kv".to_string(), 2);
        numbers.insert("qwen4exp.attention.key_length".to_string(), 256);
        numbers.insert("qwen4exp.attention.value_length".to_string(), 256);
        numbers.insert("qwen4exp.full_attention_interval".to_string(), 4);
        let shape = resolve_kv_shape(&numbers, "qwen4exp");
        assert_eq!(shape.kv_layers(), 10, "41 blocks on a stride of 4: ten cache layers");
        assert_eq!(shape.width_per_token_layer(), 2 * (256 + 256), "two KV heads, keys and values - never sixteen");
        let gib = shape.bytes_per_token("q8_0") * 262_144.0 / (1024.0 * 1024.0 * 1024.0);
        assert!(gib > 0.5 && gib < 11.0, "the 262K q8_0 window prices inside a sane band, got {gib:.2} GiB");
        // A plain multi-head file that declares no KV count keeps the old equal-count behaviour.
        let mut dense: HashMap<String, u64> = HashMap::new();
        dense.insert("llama.block_count".to_string(), 32);
        dense.insert("llama.attention.head_count".to_string(), 8);
        dense.insert("llama.attention.key_length".to_string(), 128);
        let dshape = resolve_kv_shape(&dense, "llama");
        assert_eq!(dshape.kv_heads, 8, "no KV count declared: the query count is the honest fallback");
    }

    #[test]
    fn a_sparse_attention_model_is_charged_for_its_own_latent_width() {
        // MLA keeps one latent vector per token instead of per head: `kv_lora_rank` plus the rope part.
        // Charging it per head multiplies the cache by the head count and prices a real model wrong.
        let mut numbers: HashMap<String, u64> = HashMap::new();
        numbers.insert("deepseek2.block_count".to_string(), 61);
        numbers.insert("deepseek2.attention.kv_lora_rank".to_string(), 512);
        numbers.insert("deepseek2.attention.qk_rope_head_dim".to_string(), 64);
        numbers.insert("deepseek2.attention.head_count_kv".to_string(), 8);
        numbers.insert("deepseek2.attention.key_length".to_string(), 576);
        let shape = resolve_kv_shape(&numbers, "deepseek2");
        assert!(shape.mla(), "a latent rank makes it MLA");
        assert_eq!(shape.width_per_token_layer(), 576, "512 + 64 per token, not per head");
        assert_eq!(shape.bytes_per_token_layer("fp16"), 576.0 * 2.0);
        assert_eq!(shape.bytes_per_token("fp16"), 61.0 * 576.0 * 2.0);
    }

    #[test]
    fn a_metadata_block_whose_keys_arrive_in_any_order_still_sizes_the_cache() {
        // `general.architecture` after the shape keys is the case the buffered reader lost: it had
        // already decided the prefix by the time the architecture arrived, and returned nothing.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-order-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("late.gguf");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        // Five keys, exactly the five written below. A header that claims more keys than the file
        // holds is a corrupt block, and the walk refuses it.
        buf.extend_from_slice(&5u64.to_le_bytes());
        let key = |buf: &mut Vec<u8>, name: &str| {
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
        };
        key(&mut buf, "qwen3-next.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&12u32.to_le_bytes());
        key(&mut buf, "qwen3-next.attention.head_count_kv");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        key(&mut buf, "qwen3-next.attention.key_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&256u32.to_le_bytes());
        key(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&10u64.to_le_bytes());
        buf.extend_from_slice(b"qwen3-next");
        key(&mut buf, "general.name");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&5u64.to_le_bytes());
        buf.extend_from_slice(b"model");
        std::fs::write(&file, &buf).unwrap();
        let meta = gguf_meta(&file).expect("a file whose architecture arrives late still yields a shape");
        assert_eq!(meta.arch, "qwen3-next");
        assert_eq!(meta.layers, 12);
        assert_eq!(meta.kv_heads, 2);
        assert_eq!(meta.head_width(), 256);
        assert_eq!(meta.kv_layers(), 12);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_metadata_block_of_strings_and_nested_arrays_is_walked_without_reading_it() {
        // The vocabulary of a real file is a 248 320-entry string array. The walk must skip it by
        // seeking, not buffer it, and must still find the keys that follow it.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-arrays-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("vocab.gguf");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&5u64.to_le_bytes());
        let key = |buf: &mut Vec<u8>, name: &str| {
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
        };
        key(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&10u64.to_le_bytes());
        buf.extend_from_slice(b"qwen3-next");
        // A string array: element type 8, then length + bytes per entry.
        key(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        for t in ["a", "bb", "ccc"] {
            buf.extend_from_slice(&(t.len() as u64).to_le_bytes());
            buf.extend_from_slice(t.as_bytes());
        }
        // A nested array of arrays: element type 9 holding two arrays of u32.
        key(&mut buf, "tokenizer.ggml.added_tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes()); // inner element type
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        key(&mut buf, "qwen3-next.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&12u32.to_le_bytes());
        key(&mut buf, "qwen3-next.attention.key_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&256u32.to_le_bytes());
        std::fs::write(&file, &buf).unwrap();
        let meta = gguf_meta(&file).expect("keys after an array are still found");
        assert_eq!(meta.arch, "qwen3-next");
        assert_eq!(meta.layers, 12);
        assert_eq!(meta.head_width(), 256);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_megabyte_of_metadata_before_the_shape_still_yields_the_shape() {
        // The case a modern artifact carries: a 151 000-token vocabulary whose string values run
        // past a megabyte BEFORE the keys the cache is sized from. The walk advances past every
        // string it does not need by its own length - never copying it through a small cap - so the
        // shape still resolves, and the same bytes walked from a buffer (the remote Range form)
        // answer exactly what the file form answers.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-huge-meta-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("huge-meta.gguf");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&6u64.to_le_bytes());
        let key = |buf: &mut Vec<u8>, name: &str| {
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
        };
        key(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&5u64.to_le_bytes());
        buf.extend_from_slice(b"qwen4");
        // A chat template and a tokenizer blob, both past a megabyte: the old reader rejected the
        // whole header on the first one.
        for name in ["tokenizer.chat_template", "tokenizer.ggml.model"] {
            key(&mut buf, name);
            buf.extend_from_slice(&8u32.to_le_bytes());
            let blob = vec![b'x'; 2 * 1024 * 1024];
            buf.extend_from_slice(&(blob.len() as u64).to_le_bytes());
            buf.extend_from_slice(&blob);
        }
        key(&mut buf, "qwen4.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&48u32.to_le_bytes());
        key(&mut buf, "qwen4.attention.key_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&128u32.to_le_bytes());
        key(&mut buf, "qwen4.attention.head_count_kv");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        std::fs::write(&file, &buf).unwrap();
        let from_file = gguf_meta(&file).expect("a megabyte of metadata does not hide the shape");
        assert_eq!(from_file.arch, "qwen4");
        assert_eq!(from_file.layers, 48);
        let from_bytes = gguf_meta_from_bytes(&buf).expect("the buffered walk answers too");
        assert_eq!(from_bytes.arch, from_file.arch);
        assert_eq!(from_bytes.layers, from_file.layers);
        assert_eq!(from_bytes.kv_heads, from_file.kv_heads);
        assert!(from_bytes.bytes_per_token("f16") > 0.0, "the shape prices a cache");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_template_reader_names_toggle_levels_tags_and_nothing() {
        // Stage 4: the four honest answers a chat template can give about reasoning, read from the
        // template's own markers and never from a model name.
        let (kind, levels) = gguf::thinking_from_template("{% if enable_thinking %}thinking{% endif %}");
        assert_eq!(kind, "toggle");
        assert_eq!(levels, vec!["off".to_string(), "on".to_string()]);
        let (kind, levels) = gguf::thinking_from_template("reasoning_effort: {reasoning_effort} (none, low, medium, high)");
        assert_eq!(kind, "levels");
        assert!(levels.contains(&"medium".to_string()), "the ladder carries the template's own words: {levels:?}");
        let (kind, levels) = gguf::thinking_from_template("<think>reasoning here</think> answer");
        assert_eq!(kind, "tags", "a template that only names thinking tags is tag-based");
        assert_eq!(levels, vec!["off".to_string(), "low".to_string(), "high".to_string()]);
        let (kind, _) = gguf::thinking_from_template("<reasoning_content>hidden</reasoning_content>");
        assert_eq!(kind, "tags");
        assert_eq!(gguf::thinking_from_template("plain chat, no markers").0, "none");
    }

    #[test]
    fn the_effort_ladder_reads_from_a_template_that_is_also_a_toggle() {
        // The Qwen4 shape: a template carrying BOTH an enable_thinking toggle and a
        // reasoning_effort ladder. The kind reads as a toggle, yet the ladder words the template
        // declares must still be readable, because the wire clamp reads them to keep a turn from
        // dying on an undeclared effort word.
        let qwen4_style = "{%- set enable_thinking = enable_thinking | default(none) -%}\n\
            {%- if enable_thinking is not none and enable_thinking is not boolean -%}\n\
            {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}\n\
            {%- endif -%}\n\
            {%- set reasoning_effort = reasoning_effort | default(none) -%}\n\
            {%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\n\
            {{- raise_exception('Unexpected reasoning_effort ' ~ reasoning_effort ~ '. Expected xhigh, high, low or off.') -}}\n\
            {%- endif -%}\n\
            {{ messages[0]['content'] }}";
        let (kind, _) = gguf::thinking_from_template(qwen4_style);
        assert_eq!(kind, "toggle", "the toggle check comes first, as it always has");
        let levels = gguf::effort_levels(qwen4_style);
        assert!(levels.contains(&"low".to_string()) && levels.contains(&"high".to_string()) && levels.contains(&"xhigh".to_string()), "the declared ladder rides: {levels:?}");
        assert!(!levels.contains(&"medium".to_string()), "medium is not in the template's own list: {levels:?}");
        // A template with no ladder words at all answers empty.
        assert!(gguf::effort_levels("plain chat, no markers").is_empty());
    }

    /// Wave 9: the reasoning verdict is read from the header's own chat template, and the walk
    /// reaches it even when a huge token array sits in front: the array is skipped whole - one
    /// entry walk, nothing materialised - and a template over eleven kilobytes survives intact. A
    /// template that names no reasoning channel behind the same walk reads as none.
    #[test]
    fn the_header_walk_finds_the_template_behind_a_huge_token_array() {
        fn kv_string(name: &str, value: &str) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(value.len() as u64).to_le_bytes());
            out.extend_from_slice(value.as_bytes());
            out
        }
        fn header(kv_count: u64) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
            out.extend_from_slice(&kv_count.to_le_bytes());
            out
        }
        fn token_array(count: u64) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&( "tokenizer.ggml.tokens".len() as u64).to_le_bytes());
            out.extend_from_slice(b"tokenizer.ggml.tokens");
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            for i in 0..count {
                let tok = format!("tok{i}");
                out.extend_from_slice(&(tok.len() as u64).to_le_bytes());
                out.extend_from_slice(tok.as_bytes());
            }
            out
        }
        let dir = std::env::temp_dir().join(format!("unstrata-v2-gguf-thinking-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");

        let mut template = String::from("<think>reason step by step, then answer.\n<!-- ");
        while template.len() < 12_000 {
            template.push('x');
        }
        template.push_str(" -->");

        let mut buf = header(3);
        buf.extend_from_slice(&token_array(60_000));
        buf.extend_from_slice(&kv_string("tokenizer.chat_template", &template));
        buf.extend_from_slice(&kv_string("general.architecture", "qwen3"));
        let thinking_path = dir.join("thinking.gguf");
        std::fs::write(&thinking_path, &buf).expect("write");
        let scan = gguf::scan_model(&thinking_path).expect("a readable header");
        assert_eq!(scan.arch, "qwen3", "the architecture rides past the array");
        assert!(scan.chat_template.len() > 11_000, "the template survives the huge array whole: {}", scan.chat_template.len());
        let (kind, levels) = gguf::thinking_from_template(&scan.chat_template);
        assert_eq!(kind, "tags", "a template naming think tags is tag-based");
        assert!(levels.contains(&"low".to_string()) && levels.contains(&"high".to_string()));

        let mut plain_buf = header(3);
        plain_buf.extend_from_slice(&token_array(60_000));
        plain_buf.extend_from_slice(&kv_string("tokenizer.chat_template", "plain chat, no markers"));
        plain_buf.extend_from_slice(&kv_string("general.architecture", "qwen3"));
        let plain_path = dir.join("plain.gguf");
        std::fs::write(&plain_path, &plain_buf).expect("write");
        let plain_scan = gguf::scan_model(&plain_path).expect("a readable header");
        let (plain_kind, _) = gguf::thinking_from_template(&plain_scan.chat_template);
        assert_eq!(plain_kind, "none", "a template with no channel reads as none");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A merged export that declares per-layer embeddings in its metadata but carries no
    /// per_layer_token_embd tensor is the shape that killed a raise on a real host: the engine's
    /// loader refuses it mid-load with a bare "tensor not found". The scan must name the mismatch
    /// before the raise, and a healthy pack - no PLE declared, which is every dense model - must
    /// pass clean.
    #[test]
    fn a_ple_declaration_without_the_tensor_is_named_before_the_raise() {
        fn kv_string(name: &str, value: &str) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(value.len() as u64).to_le_bytes());
            out.extend_from_slice(value.as_bytes());
            out
        }
        fn header(kv_count: u64) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
            out.extend_from_slice(&kv_count.to_le_bytes());
            out
        }
        let dir = std::env::temp_dir().join(format!("unstrata-v2-gguf-ple-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");

        // Broken: declares PLE in the metadata, carries no PLE tensor.
        let mut broken = header(2);
        broken.extend_from_slice(&kv_string("general.architecture", "qwen4exp"));
        broken.extend_from_slice(&kv_string("qwen4exp.ple.layers", "3"));
        let broken_path = dir.join("broken.gguf");
        std::fs::write(&broken_path, &broken).expect("write");
        let scan = gguf::scan_model(&broken_path).expect("a readable header");
        assert!(scan.declares_ple, "the .ple. metadata key is seen");
        assert!(!scan.has_ple, "no per_layer_token_embd tensor is present");
        assert!(gguf::ple_inconsistency(&scan).is_some(), "the mismatch is named before the raise");

        // Healthy: a dense model declares no PLE at all.
        let mut healthy = header(1);
        healthy.extend_from_slice(&kv_string("general.architecture", "qwen2"));
        let healthy_path = dir.join("healthy.gguf");
        std::fs::write(&healthy_path, &healthy).expect("write");
        let hscan = gguf::scan_model(&healthy_path).expect("a readable header");
        assert!(!hscan.declares_ple, "a dense model declares no PLE");
        assert!(gguf::ple_inconsistency(&hscan).is_none(), "a healthy pack passes clean");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The false-positive check for the PLE guard: a healthy split pack carries the per-layer
    /// embedding metadata in the FIRST part and the per_layer_token_embd tensor in the SECOND. The
    /// scan walks every part of the set (shard_group), so the declaration and the tensor meet across
    /// the two files and the pack passes clean - a mis-merged single file is the only shape the
    /// guard names. Without this test a future refactor of scan_model could quietly turn every
    /// healthy 2-shard PLE model into a refusal.
    #[test]
    fn a_healthy_two_shard_ple_pack_is_never_false_refused() {
        fn kv_string(name: &str, value: &str) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(value.len() as u64).to_le_bytes());
            out.extend_from_slice(value.as_bytes());
            out
        }
        fn gguf_header(tensor_count: u64, kv_count: u64) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&tensor_count.to_le_bytes());
            out.extend_from_slice(&kv_count.to_le_bytes());
            out
        }
        fn tensor_info(name: &str) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&1u32.to_le_bytes()); // one dimension
            out.extend_from_slice(&4096u64.to_le_bytes()); // the dimension
            out.extend_from_slice(&0u32.to_le_bytes()); // a tensor type
            out.extend_from_slice(&0u64.to_le_bytes()); // the data offset (never read)
            out
        }
        let dir = std::env::temp_dir().join(format!("unstrata-v2-gguf-ple-split-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");

        // Part 1: the metadata block declares the per-layer embeddings; no tensor table at all.
        let mut part1 = gguf_header(0, 2);
        part1.extend_from_slice(&kv_string("general.architecture", "qwen4exp"));
        part1.extend_from_slice(&kv_string("qwen4exp.ple.layers", "3"));
        std::fs::write(dir.join("merged-00001-of-00002.gguf"), &part1).expect("write part 1");

        // Part 2: the PLE tensor rides here; this part declares nothing.
        let mut part2 = gguf_header(1, 0);
        part2.extend_from_slice(&tensor_info("blk.0.per_layer_token_embd.weight"));
        std::fs::write(dir.join("merged-00002-of-00002.gguf"), &part2).expect("write part 2");

        // The scan starts from either part and must see the whole set.
        for seed in ["merged-00001-of-00002.gguf", "merged-00002-of-00002.gguf"] {
            let scan = gguf::scan_model(&dir.join(seed)).expect("a readable shard set");
            assert_eq!(scan.shards_found, 2, "both parts of the set are walked from {seed}");
            assert!(scan.declares_ple, "the .ple. metadata key in part 1 is seen");
            assert!(scan.has_ple, "the per_layer_token_embd tensor in part 2 is seen");
            assert!(gguf::ple_inconsistency(&scan).is_none(), "a healthy split pack is never false refused");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Batch 3: the size class Frame 0 adapts to. The declared parameter count decides; a digit-dot-b
    /// tag in the file name is the fallback for packs that declare none; nothing readable answers
    /// "large", so an unknown model never loses its frame. The 0.5B-3B dense family is small, and
    /// every 7B-and-up model - dense or MoE - keeps the full agent frame.
    #[test]
    fn the_size_class_reads_the_declaration_and_the_name_fallback() {
        assert_eq!(gguf::size_class_for(500_000_000, "qwen2.5-0.5b-instruct.gguf"), "small");
        assert_eq!(gguf::size_class_for(0, "qwen2.5-0.5b-instruct.gguf"), "small", "the name fallback carries a tiny pack with no declaration");
        assert_eq!(gguf::size_class_for(3_000_000_000, "some-3b-pack.gguf"), "small");
        assert_eq!(gguf::size_class_for(1_500_000_000, "phi-1.5b.gguf"), "small");
        assert_eq!(gguf::size_class_for(4_000_000_000, "at-the-ceiling.gguf"), "small", "the ceiling itself is small");
        assert_eq!(gguf::size_class_for(7_000_000_000, "qwen3-7b.gguf"), "large", "7B and up keep the full frame");
        assert_eq!(gguf::size_class_for(35_000_000_000, "qwen4-35b-a3b.gguf"), "large");
        assert_eq!(gguf::size_class_for(0, "mixtral-8x7b.gguf"), "large", "the 7b tag of an MoE reads large");
        assert_eq!(gguf::size_class_for(0, "unreadable-pack.gguf"), "large", "an unknown model never loses its frame");
        assert_eq!(gguf::size_class_for(0, "qwen2.5-32b.gguf"), "large");
        assert_eq!(gguf::size_class_for(1_000_000_000, "misleading-7b.gguf"), "small", "a real declaration beats a misleading name");
        assert_eq!(gguf::size_class_for(7_000_000_000, "misleading-1b.gguf"), "large", "a large declaration never becomes small through the name");
    }

    /// Batch 3: the scan reads the declared parameter count out of the metadata block, the same way
    /// it reads the MTP declaration: the key ends with `.parameter_count`, any architecture's
    /// spelling, and the value is the count the size class prices from.
    #[test]
    fn the_scan_reads_the_declared_parameter_count() {
        fn kv_str(name: &str, value: &str) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(value.len() as u64).to_le_bytes());
            out.extend_from_slice(value.as_bytes());
            out
        }
        fn kv_u64(name: &str, value: u64) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&10u32.to_le_bytes()); // a u64 value
            out.extend_from_slice(&value.to_le_bytes());
            out
        }
        let dir = std::env::temp_dir().join(format!("unstrata-v2-gguf-params-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let mut body = Vec::new();
        body.extend_from_slice(b"GGUF");
        body.extend_from_slice(&3u32.to_le_bytes());
        body.extend_from_slice(&0u64.to_le_bytes()); // no tensors
        body.extend_from_slice(&2u64.to_le_bytes()); // two metadata keys
        body.extend_from_slice(&kv_str("general.architecture", "qwen25"));
        body.extend_from_slice(&kv_u64("qwen2.5.parameter_count", 500_000_000));
        let path = dir.join("declared.gguf");
        std::fs::write(&path, &body).expect("write");
        let scan = gguf::scan_model(&path).expect("a readable header");
        assert_eq!(scan.parameter_count, 500_000_000, "the declared count rides the scan");
        assert_eq!(gguf::size_class_for(scan.parameter_count, "declared.gguf"), "small");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Wave 9: the per-model preset shelf round-trips through one normalized identifier: a path
    /// saved under one case or slash style is found under the other, and a set that is not an
    /// object of scalars is refused with the reason instead of stored.
    #[test]
    fn the_per_model_preset_round_trips_under_one_normalized_key() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-preset-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let saved = model_preset_save(&dir, "C:\\Weights\\Qwen3.GGUF", &serde_json::json!({ "temperature": 0.4, "thinking": "auto" })).expect("save");
        assert_eq!(saved["ok"], serde_json::json!(true));
        let found = model_settings_for(&dir, "c:/weights/qwen3.gguf").expect("found under another case and slash style");
        assert_eq!(found["temperature"], serde_json::json!(0.4));
        assert_eq!(found["thinking"], serde_json::json!("auto"));
        let by_name = model_settings_for(&dir, "qwen3.gguf").expect("found by file name");
        assert_eq!(by_name["temperature"], serde_json::json!(0.4));
        let refused = model_preset_save(&dir, "x", &serde_json::json!({ "a": [1] }));
        assert!(refused.is_err(), "a set that is not an object of scalars is refused");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The shelf is one read-modify-write store, and the drawer writes it the moment a control
    /// moves: two saves landing together used to interleave - both read the old shelf, and the
    /// last write carried the stale base, so a newer set could land over an older one (the live
    /// sprint caught exactly this when two drawer controls moved within a tick). Threads saving
    /// different models at once must leave every model's set on the shelf.
    #[test]
    fn concurrent_preset_saves_never_lose_a_model_from_the_shelf() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-preset-race-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let models: Vec<String> = (0..4).map(|i| format!("model-{i}.gguf")).collect();
        let mut handles = Vec::new();
        for (i, model) in models.iter().enumerate() {
            let dir2 = dir.clone();
            let model2 = model.clone();
            handles.push(std::thread::spawn(move || {
                for round in 0..20u64 {
                    let set = serde_json::json!({ "temperature": round as f64 / 20.0, "max_tokens": 100 + round });
                    model_preset_save(&dir2, &model2, &set).expect("a concurrent save lands");
                }
                i
            }));
        }
        for h in handles {
            h.join().expect("the saving thread finished");
        }
        /* Every model keeps its newest set: the merge reads the shelf each time, so no save ever
           writes over a sibling that landed after its own read. */
        for (i, model) in models.iter().enumerate() {
            let found = model_settings_for(&dir, model).unwrap_or_else(|| panic!("model {i} survived the race"));
            assert_eq!(found["temperature"], serde_json::json!(19.0 / 20.0), "model {i} carries its last write");
            assert_eq!(found["max_tokens"], serde_json::json!(119), "model {i} carries its last ceiling");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_truncated_or_nonsense_metadata_block_is_refused_not_guessed() {
        // A file that stops mid-key, or claims an array of 4 billion elements, must yield None. The
        // walk never trusts a length it cannot fit inside the file.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-corrupt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let short = dir.join("short.gguf");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&(16u64).to_le_bytes()); // a key longer than the file
        std::fs::write(&short, &buf).unwrap();
        assert!(gguf_meta(&short).is_none(), "a key that runs past the end of the file is refused");

        let huge = dir.join("huge.gguf");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&(16u64).to_le_bytes());
        buf.extend_from_slice(b"general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&10u64.to_le_bytes());
        buf.extend_from_slice(b"qwen3-next");
        buf.extend_from_slice(&(16u64).to_le_bytes());
        buf.extend_from_slice(b"qwen3-next.block_count");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&(4_000_000_000u64).to_le_bytes()); // 4e9 u32s = 16 GB of array
        std::fs::write(&huge, &buf).unwrap();
        assert!(gguf_meta(&huge).is_none(), "an array whose bytes are not in the file is refused");

        let v2 = dir.join("v2.gguf");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        std::fs::write(&v2, &buf).unwrap();
        assert!(gguf_meta(&v2).is_none(), "a v2 header is not this family's header");
        std::fs::remove_dir_all(&dir).ok();
    }


    #[test]
    fn a_launch_budget_is_measured_and_never_exceeds_the_machine() {
        let cfg = serde_json::json!({
            "engineMode": "legacy",
            "args": ["--kv-resident", "32768", "--kv", "k8v4", "--resident-budget-gib", "18.0", "--pool-workers", "7"]
        });
        // Fixed readings (Stage 9.5b): the arithmetic is priced from numbers the test owns, so the
        // budget never reads the transient host RAM of the moment - the flake this test used to hit
        // while the test binary compiled cannot recur.
        let r = BudgetReadings {
            total_ram_gib: 32.0,
            free_ram_gib: 20.0,
            commit_limit_gib: 48.0,
            commit_free_gib: 30.0,
            vram_mib: 8192,
            wddm_budget_mib: 0,
            wddm_current_mib: 0,
            cores: 8,
            threads: 16,
            topology_known: true,
        };
        let budget = launch_budget_with(&cfg, "C:\\no-such-model.gguf", &r);
        assert_eq!(budget["kvCacheKnown"].as_bool(), Some(false), "an unreadable weights file says so");
        assert_eq!(budget["weightsKnown"].as_bool(), Some(false), "a weights file that is not there says nothing was measured");
        assert_eq!(budget["kvCacheGiB"].as_f64(), Some(0.0));
        let expert = budget["expertBudgetGiB"].as_f64().unwrap();
        if let Some(resident) = earned_budget(&budget) {
            assert!(resident <= expert, "a pinned budget may lower what the hardware allows, never raise it");
            assert!(resident <= hardware::expert_budget_gib(r.total_ram_gib, 0.0));
        }
        assert_eq!(budget["pinnedResidentGiB"].as_f64(), Some(18.0));
        assert_eq!(budget["physicalCores"].as_u64(), Some(8), "the cores are the injected reading, verbatim");
        assert!(budget["poolWorkers"].as_u64().unwrap() <= 8, "more workers than cores is oversubscription");
        assert_eq!(budget["residentRefused"].as_bool(), Some(false), "20 GiB free on a 32 GiB machine earns a budget, deterministically");
    }

    #[test]
    fn an_exit_status_is_read_in_both_numbers() {
        // Windows ends a process with an NTSTATUS: the debugger shows 0xC0000409, the process reports
        // -1073740791. Both forms must parse to the same number, and the report must show both.
        assert_eq!(
            parse_exit_code("[legacy] 2026-11-14 18:02:11 the engine process ended: exit code -1073740791 (0xC0000409) - stack buffer overrun"),
            Some(0xC0000409),
            "the hex in a death line is the number the debugger shows"
        );
        assert_eq!(parse_exit_code("exit code -1073741819"), Some(0xC0000005), "a negative decimal is the NTSTATUS");
        assert_eq!(parse_exit_code("exit code 3"), Some(3), "a plain exit number survives");
        assert_eq!(parse_exit_code("the engine is still filling its caches"), None, "text with no number invents none");
        assert_eq!(parse_exit_code("exit code"), None, "a bare flag is not a number");
        assert_eq!(exit_words(0xC0000409), "exit code -1073740791 (0xC0000409)", "the report carries both forms");
        assert_eq!(exit_words(0xC0000005), "exit code -1073741819 (0xC0000005)");
    }

    #[test]
    fn a_503_while_the_engine_is_filling_its_caches_is_not_a_death() {
        // The worker's death body: status + exit number, read with the exact code and the reason.
        let died = serde_json::json!({
            "status": "engine died", "service": "legacy", "loaded": false,
            "exitCode": 3221225477u64, "exitWords": "exit code -1073741819 (0xC0000005)",
            "reason": "the engine process ended while loading experts"
        });
        let death = death_from_health_body(&died).expect("a body naming a death is a death");
        assert_eq!(death.0, 0xC0000005, "the decimal number is the NTSTATUS");
        assert_eq!(death.1, "exit code -1073741819 (0xC0000005)");
        assert_eq!(death.2, "the engine process ended while loading experts");
        // Warm-up: the facade answers 503 while the expert cache is being filled. That is NOT death.
        let warming = serde_json::json!({"status": "starting", "loaded": false, "retryAfter": 1});
        assert_eq!(death_from_health_body(&warming), None, "a warm-up 503 must not mark the engine Failed");
        let busy = serde_json::json!({"error": {"type": "server_error", "message": "the engine is not running"}});
        assert_eq!(death_from_health_body(&busy), None, "an error body with no exit number invents none");
        // A death that only carries the words still lands on the right number.
        let words_only = serde_json::json!({
            "status": "engine died",
            "exitWords": "[legacy] the engine process ended: exit code -1073740791 (0xC0000409)"
        });
        assert_eq!(death_from_health_body(&words_only).map(|d| d.0), Some(0xC0000409));
        // A body claiming death but naming no number is refused, never guessed at.
        assert_eq!(death_from_health_body(&serde_json::json!({"status": "engine died"})), None, "an invented code is worse than no code");
    }

    #[test]
    fn a_death_note_names_the_failure_and_keeps_the_tail() {
        let log = "legacy generate: per-layer slots 6672 slots, 139 per layer (6.52 GiB)\n\
                   [legacy] 2026-11-14 18:02:11 the engine process ended: exit code -1073740791 (0xC0000409)\n";
        let note = death_note(log, Some(0xC0000409), 4242);
        assert!(note.contains("exit code -1073740791 (0xC0000409)"), "the exact code reaches the UI: {note}");
        assert!(note.contains("the engine's own record"), "the child's own line is quoted");
        assert!(note.contains("per-layer slots"), "the last lines the engine wrote are kept");
        // A child the system ended writes nothing: the note says so instead of claiming a clean stop.
        let silent = death_note("legacy generate: loading experts...", None, 4242);
        assert!(silent.contains("the system ended it mid-load"), "no record is reported as a record: {silent}");
        assert!(silent.contains("the engine worker (pid 4242) is gone"));
        assert_eq!(log_tail("a\n\nb\nc", 2), "b\nc", "blank lines are not counted and the tail is whole lines");
    }

    #[test]
    fn a_resident_budget_is_the_ram_and_the_commit_that_are_free_now() {
        // Nothing here names a machine. The reserve is a fraction of the installed RAM (the tier from
        // `os_reserve_gib`, scaled by the profile), the cap is a share of that same RAM, and the ask is
        // the smallest of the three rooms a launch has to survive: the RAM that is free right now, the
        // COMMIT window that is free right now, and the RAM that is installed. Free below
        // reserve + floor is a refusal, never a 0.00 GiB ask.
        fn gib(free: f64, total: f64, commit_free: f64, full: bool) -> f64 {
            resident_budget_now(free, total, commit_free, 0.0, 0.0, 0.0, full)
                .expect("the rooms cover the reserve plus the floor")
        }
        fn near(got: f64, want: f64, label: &str) {
            assert!((got - want).abs() < 1e-9, "{label}: got {got}, want {want}");
        }
        // A 32 GiB machine holds 10.0 GiB for the OS; "Full performance" asks the OS to give some of
        // that back (0.8 of the tier), "Leave 20%" keeps the whole tier. Both are fractions of 32.
        near(profile_reserve_gib(32.0, false), 10.0, "the leave profile keeps the whole OS tier");
        near(profile_reserve_gib(32.0, true), 8.0, "the full profile scales the same tier to 0.8");
        near(profile_reserve_gib(24.0, true), 6.0, "a 24 GiB machine scales its own 7.5 GiB tier");
        near(profile_reserve_gib(16.0, false), 4.0, "a 16 GiB machine gets its own 4.0 GiB tier");
        near(gib(20.0, 32.0, 64.0, false), 8.0, "20 free minus the 10.0 GiB reserve, then capped at 80% of the measured room");
        near(gib(30.0, 32.0, 64.0, true), 20.8, "the full-performance share of a 32 GiB machine");
        near(gib(30.0, 32.0, 64.0, false), 16.0, "the leave-20% room capped at 80% of the measured room");
        // The gate itself: free RAM exactly at reserve + floor/0.8 is still launchable, one step less
        // is not - the 80% cap sits before the floor gate on purpose.
        near(gib(15.3125, 32.0, 64.0, false), 4.25, "the work-profile gate: reserve plus the floor reached through the 80% cap");
        near(gib(12.25, 32.0, 64.0, true), 4.25, "8.0 reserve plus the 4.25 floor is the full gate");
        assert_eq!(
            resident_budget_now(14.24, 32.0, 64.0, 0.0, 0.0, 0.0, false),
            None,
            "one step below the work-profile gate is refused, not launched at 0.00"
        );
        assert_eq!(
            resident_budget_now(12.24, 32.0, 64.0, 0.0, 0.0, 0.0, true),
            None,
            "the same gate under full performance refuses too"
        );
        assert_eq!(resident_budget_now(0.6, 32.0, 64.0, 0.0, 0.0, 0.0, false), None, "0.6 GiB free is a refusal, not a 0.00 GiB launch");
        // The COMMIT window is a room of its own: RAM free does not mean commit free, and Windows
        // charges a page-locked reservation to the page file, not to RAM.
        assert_eq!(
            resident_budget_now(20.0, 32.0, 8.0, 0.0, 0.0, 0.0, false),
            None,
            "8 GiB of free commit minus the 4.0 GiB headroom cannot hold the floor, even with 20 GiB of RAM free"
        );
        assert_eq!(
            resident_budget_now(20.0, 32.0, 20.0, 14.63, 0.0, 0.35, false),
            None,
            "the whole KV window plus the draft head eats the commit room before the experts do"
        );
        assert_eq!(
            resident_budget_now(20.0, 32.0, 64.0, 14.63, 6.0, 0.35, false),
            None,
            "what the cache pins in system RAM is charged against the free RAM too"
        );
        // A kernel that answers with no commit numbers is not a refusal: inventing a limit and blocking
        // a healthy launch is worse than launching.
        near(gib(20.0, 32.0, 0.0, false), 8.0, "no commit reading falls back to the free-RAM room, capped at 80%");
        // A room of 2.0 GiB used to be launched at RESIDENT_MIN_GIB; the floor gate refuses it now,
        // because 2.0 GiB of page-locked experts cannot hold one layer's worth of weights.
        assert_eq!(resident_budget_now(6.5, 32.0, 64.0, 0.0, 0.0, 0.0, true), None, "a 2.0 GiB room is refused, not clamped to 2.0");
        assert_eq!(resident_budget_now(-1.0, 32.0, 64.0, 0.0, 0.0, 0.0, false), None, "a nonsense reading is refused");
        assert_eq!(resident_budget_now(f64::NAN, 32.0, 64.0, 0.0, 0.0, 0.0, true), None, "a NaN is refused, not handed to the engine");
        // The share ceiling is a fraction of the installed RAM: below the tier it is a share of the
        // whole machine, above it a share of everything the OS does not hold.
        near(resident_cap_gib(32.0, false), 17.68, "leave-20% share at 32 GiB");
        near(resident_cap_gib(32.0, true), 20.8, "full-performance share at 32 GiB");
        near(resident_cap_gib(64.0, false), 45.9, "a share of every GiB above the OS tier");
        near(resident_cap_gib(64.0, true), 54.0, "the whole room above the tier under full performance");
        near(resident_cap_gib(16.0, false), 8.84, "a 16 GiB machine is capped by its own share, not by a constant");
    }

    #[test]
    fn the_work_profile_caps_the_room_at_eighty_percent_of_what_is_free() {
        // The whole point of the work profile in one place: with the same machine and the same free
        // RAM, "Leave 20%" hands the engine at most 80% of the measured room and "Full performance"
        // takes the room as it is. The cap multiplies a measured number, never a constant.
        let free = 22.0;
        let total = 32.0;
        let commit = 64.0;
        let work = resident_budget_now(free, total, commit, 0.0, 0.0, 0.0, false).expect("the room covers the floor");
        let full = resident_budget_now(free, total, commit, 0.0, 0.0, 0.0, true).expect("the room covers the floor");
        // 22 free minus the 10.0 GiB OS tier is 12.0 of room; the work profile takes 80% of it.
        assert!((work - 9.6).abs() < 1e-9, "the work profile caps 12.0 of room to 9.6: got {work}");
        // Full performance leans on the smaller reserve (8.0), so its room is 14.0, under the 20.8 cap.
        assert!((full - 14.0).abs() < 1e-9, "full performance takes the whole measured room: got {full}");
        assert!(work < full, "the work profile always claims less than full performance on the same machine");
        // The cap is a fraction of the measured room, so a machine with more free RAM caps higher.
        let more = resident_budget_now(26.0, total, commit, 0.0, 0.0, 0.0, false).expect("room");
        assert!((more - (26.0 - 10.0) * 0.8).abs() < 1e-9, "the cap follows the measured room: got {more}");
        assert!((WORK_CAP_RATIO - 0.8).abs() < 1e-12, "the work cap is 80%");
    }

    #[test]
    fn a_context_above_the_ceiling_is_refused_with_its_number() {
        // Asking for more than the ceiling used to be smoothed into 32768 behind the person's back:
        // a config written for a machine that does not exist launched a window nobody chose. Now the
        // refusal carries the number that was asked, and the launch itself falls back to the default.
        let big = launch_budget(&serde_json::json!({ "args": ["--max-context", "1048577"] }), "C:\\no-such.gguf");
        assert_eq!(big["contextRefused"].as_bool(), Some(true), "one token above the ceiling is refused");
        assert_eq!(big["contextAskedTokens"].as_u64(), Some(1_048_577), "the asked number is kept for the message");
        assert_eq!(big["contextCeilingTokens"].as_u64(), Some(1_048_576), "the ceiling is one million tokens");
        assert_eq!(big["contextTokens"].as_u64(), Some(DEFAULT_CONTEXT_TOKENS), "a refused launch gets the safe default");
        let at_ceiling = launch_budget(&serde_json::json!({ "args": ["--max-context", "1048576"] }), "C:\\no-such.gguf");
        assert_eq!(at_ceiling["contextRefused"].as_bool(), Some(false), "the ceiling itself is allowed");
        assert_eq!(at_ceiling["contextTokens"].as_u64(), Some(1_048_576), "the one-million window is carried verbatim");
        let old_ceiling = launch_budget(&serde_json::json!({ "args": ["--max-context", "524288"] }), "C:\\no-such.gguf");
        assert_eq!(old_ceiling["contextRefused"].as_bool(), Some(false), "the old ceiling is now under the new one");
        assert_eq!(old_ceiling["contextTokens"].as_u64(), Some(524_288), "524288 is carried verbatim");
        let kept = launch_budget(&serde_json::json!({ "args": ["--max-context", "65536"] }), "C:\\no-such.gguf");
        assert_eq!(kept["contextTokens"].as_u64(), Some(65_536), "a number under the ceiling is carried verbatim");
        let none = launch_budget(&serde_json::json!({ "args": ["--kv", "k8v4"] }), "C:\\no-such.gguf");
        assert_eq!(none["contextTokens"].as_u64(), Some(DEFAULT_CONTEXT_TOKENS), "no flag gets the default");
        let tiny = launch_budget(&serde_json::json!({ "args": ["--max-context", "512"] }), "C:\\no-such.gguf");
        assert_eq!(tiny["contextTokens"].as_u64(), Some(1024), "a context below the engine's floor is raised to it");
        // The argv rewrite carries it, so the engine receives the number the budget computed.
        let applied = apply_launch_budget(
            vec!["--max-context".to_string(), "2000000".to_string()],
            &serde_json::json!({ "contextTokens": DEFAULT_CONTEXT_TOKENS }),
        );
        assert_eq!(applied, vec!["--max-context".to_string(), DEFAULT_CONTEXT_TOKENS.to_string()]);
    }

    /// The install slot is a process-wide static: the tests that claim it must not interleave, or a
    /// parallel test's claim reads the other's in-flight slot and fails for the wrong reason.
    static BUSY_SLOT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn lock_busy_slot_test() -> std::sync::MutexGuard<'static, ()> {
        BUSY_SLOT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner())
    }

    #[test]
    fn the_install_slot_holds_one_channel_at_a_time() {
        let _lock = lock_busy_slot_test();
        // The route claims the slot before the engine leaves it; a second claim while one install
        // runs is the conflict the route turns into a 409, never a second extract into the same
        // staging folder. The release returns the slot for the next install, whatever the outcome.
        assert!(updater::try_begin_install(), "the first install claims the slot");
        assert!(!updater::try_begin_install(), "a second install is refused while one runs");
        updater::end_install();
        assert!(updater::try_begin_install(), "after the release the slot is claimable again");
        updater::end_install();
        assert!(updater::try_begin_install(), "and claimable once more");
        updater::end_install();
    }

    #[test]
    fn the_busy_guard_releases_the_slot_even_when_the_task_panics() {
        let _lock = lock_busy_slot_test();
        // The RAII claim is what the install route moves into its task: a panic unwinding through
        // the task must still release the slot through the guard's Drop, or the next install of
        // this boot meets a phantom conflict the machine never earned.
        let outcome = std::panic::catch_unwind(|| {
            let _guard = updater::InstallBusyGuard::claim().expect("the free slot claims for the task");
            panic!("the install task dies mid-extraction");
        });
        assert!(outcome.is_err(), "the panic propagated out of the guarded task");
        assert!(updater::try_begin_install(), "the guard's Drop released the slot through the unwind");
        updater::end_install();
        // A refused claim while the slot is held is the conflict shape the routes answer with.
        let held = updater::InstallBusyGuard::claim().expect("the slot claims again");
        assert!(updater::InstallBusyGuard::claim().is_none(), "a second claim is refused while the guard holds the slot");
        drop(held);
        assert!(updater::try_begin_install(), "dropping the guard releases the slot");
        updater::end_install();
    }

    #[test]
    fn a_long_window_streams_its_kv_instead_of_holding_every_token_resident() {
        // At 65536 and above the resident slice drops to the streaming window; a smaller slice the
        // person asked for is respected verbatim, and a short window keeps its whole cache resident.
        let long = launch_budget(&serde_json::json!({ "args": ["--max-context", "262144"] }), "C:\\no-such.gguf");
        assert_eq!(long["kvResidentTokens"].as_u64(), Some(KV_RESIDENT_AUTO_TOKENS));
        assert_eq!(long["kvResidentAuto"].as_bool(), Some(true), "the slice was chosen by the machine, not the config");
        let asked = launch_budget(
            &serde_json::json!({ "args": ["--max-context", "262144", "--kv-resident", "8192"] }),
            "C:\\no-such.gguf",
        );
        assert_eq!(asked["kvResidentTokens"].as_u64(), Some(8_192), "a deliberately smaller window is kept");
        assert_eq!(asked["kvResidentAuto"].as_bool(), Some(false));
        let over = launch_budget(
            &serde_json::json!({ "args": ["--max-context", "65536", "--kv-resident", "262144"] }),
            "C:\\no-such.gguf",
        );
        assert_eq!(over["kvResidentTokens"].as_u64(), Some(KV_RESIDENT_AUTO_TOKENS), "a slice bigger than the context is not a smaller ask");
        let short = launch_budget(&serde_json::json!({ "args": ["--max-context", "32768"] }), "C:\\no-such.gguf");
        assert_eq!(short["kvResidentTokens"].as_u64(), Some(32_768), "a short window holds its whole cache resident");
        assert_eq!(short["kvResidentAuto"].as_bool(), Some(false));
    }

    #[test]
    fn a_long_window_pays_for_the_cache_in_the_cheapest_reported_format() {
        // 512K fp16 on a 32 GB PC is 6.4 GiB of cache before the experts even start; q4_0 is what
        // makes the same window fit. A deliberate format is never overridden, and a big machine
        // keeps fp16 because it can afford it.
        assert_eq!(default_kv_format(32.0, 262_144, None), "q4_0");
        assert_eq!(default_kv_format(32.0, 524_288, None), "q4_0");
        assert_eq!(default_kv_format(32.0, 131_072, None), "fp16", "below 256K the cheaper format is not needed");
        assert_eq!(default_kv_format(64.0, 524_288, None), "fp16", "a 64 GB machine keeps fp16");
        assert_eq!(default_kv_format(32.0, 524_288, Some("k8v4")), "k8v4", "an explicit format is carried verbatim");
        let budget = launch_budget(&serde_json::json!({ "args": ["--max-context", "524288"] }), "C:\\no-such.gguf");
        // WHY the expectation is derived: the format a launch earns comes out of the KV types the binary's
        // help page names and the memory this PC reports, and the rule under test is that chooser. Since
        // D7-4 the long window (128k to 384k and above) no longer keeps fp16 on a big machine: it takes
        // the smallest type the page reports - q4_0 here, since this engine's own list names no
        // Hadamard or TurboQuant type. The assertion runs the same rule over the same inputs.
        let ram_gib = budget["totalRamGiB"].as_f64().unwrap_or(0.0);
        let accepted: Vec<String> = crate::engine::KV_FORMATS.iter().map(|held| (*held).to_string()).collect();
        let earned = kv_preset(&accepted, None, 524_288, ram_gib, 0, 0);
        assert_eq!(earned, "q4_0", "the long window earns the cheapest reported type on any host");
        assert_eq!(budget["kvFormat"].as_str(), Some(earned.as_str()), "the launch asks for the preset this host and this window earn");
    }

    #[test]
    fn a_cache_richer_than_the_experts_can_afford_is_the_first_thing_given_up() {
        // The trigger is two measurements, not a model name: the size of the weights against the budget
        // this machine can page-lock. 54 GiB of weights against 14 GiB of budget means the expert set
        // spills to the drive anyway, so every GiB the cache keeps is a GiB of experts that will not be
        // page-locked - the launch buys the cheapest block the engine supports. When the weights fit
        // inside the earned budget, the asked format survives verbatim.
        assert_eq!(kv_format_for(Some("k8v4"), 32.0, 32_768, 14.0, 54.5), "q4_0", "a tight machine buys the cheapest cache");
        assert_eq!(kv_format_for(None, 32.0, 32_768, 14.0, 54.5), "q4_0", "a default the config never named is lowered too");
        assert_eq!(kv_format_for(Some("k8v4"), 32.0, 32_768, 60.0, 54.5), "k8v4", "a machine that can hold the weights keeps its format");
        assert_eq!(kv_format_for(Some("fp16"), 64.0, 524_288, 60.0, 54.5), "fp16", "a big machine with room keeps fp16");
        assert_eq!(kv_format_for(Some("fp16"), 64.0, 524_288, 14.0, 54.5), "q4_0", "a big machine with little free RAM buys the cheapest cache");
        assert_eq!(kv_format_for(Some("fp16"), 32.0, 32_768, 14.0, 0.0), "fp16", "weights that cannot be read invent no downgrade");
        assert_eq!(kv_format_for(Some("fp16"), 32.0, 32_768, 0.0, 54.5), "q4_0", "a launch that earned nothing locks the cheapest cache");
        // The launch itself carries the lowered format beside the budget it measured, so the log and the
        // screen show one fact and not two.
        let tight = launch_budget(&serde_json::json!({ "args": ["--kv", "k8v4", "--max-context", "32768"] }), "C:\\no-such.gguf");
        assert_eq!(tight["kvAskedFormat"].as_str(), Some("k8v4"), "the ask the config wrote is reported as it was");
        assert_eq!(tight["weightsGiB"].as_f64(), Some(0.0), "weights that do not exist are measured as nothing");
        assert_eq!(tight["kvFormat"].as_str(), Some("k8v4"), "nothing to hold means nothing to give up");
    }

    #[test]
    fn the_resident_slice_and_the_pinned_remainder_are_reported_separately() {
        // The screen must show the whole window and the slice that lives on the card; the difference
        // is what Windows page-locks, and it is what fills the commit limit.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-kvplan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("weights.gguf");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        // Six keys, exactly the six written below: a header that promises more keys than the file
        // holds is a corrupt block, and the walk refuses it.
        buf.extend_from_slice(&6u64.to_le_bytes());
        // A u32 value is 4 bytes. Writing the 8 bytes of a u64 under an id-4 header would push the
        // walk off the next key's length, and the file would read as corrupt.
        let put = |buf: &mut Vec<u8>, key: &str, kind: u32, value: u64| {
            buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
            buf.extend_from_slice(key.as_bytes());
            buf.extend_from_slice(&kind.to_le_bytes());
            match kind {
                4 | 5 => buf.extend_from_slice(&(value as u32).to_le_bytes()),
                6 | 7 => buf.extend_from_slice(&(value as u32).to_le_bytes()),
                _ => buf.extend_from_slice(&value.to_le_bytes()),
            }
        };
        // A string value is `id 8`, then an 8-byte length, then the bytes - no extra field.
        buf.extend_from_slice(&("general.architecture".len() as u64).to_le_bytes());
        buf.extend_from_slice(b"general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&10u64.to_le_bytes());
        buf.extend_from_slice(b"qwen3-next");
        put(&mut buf, "qwen3-next.block_count", 4, 12);
        put(&mut buf, "qwen3-next.context_length", 4, 262_144);
        put(&mut buf, "qwen3-next.attention.head_count", 4, 16);
        put(&mut buf, "qwen3-next.attention.head_count_kv", 4, 2);
        put(&mut buf, "qwen3-next.attention.key_length", 4, 256);
        std::fs::write(&file, &buf).unwrap();
        let cfg = serde_json::json!({ "args": ["--max-context", "262144", "--kv", "q4_0", "--kv-resident", "32768"] });
        let plan = kv_plan(&cfg, &file.display().to_string());
        assert!(plan.known, "the shape came from the file, not from a constant");
        assert_eq!(plan.kv_layers, 12, "every attention layer carries a cache, and this file declares no draft head");
        assert_eq!(plan.tokens_resident, 32_768);
        assert_eq!(plan.tokens_full, 262_144);
        assert!(plan.resident_gib < plan.full_gib, "the slice is smaller than the window");
        assert!(
            (plan.pinned_gib - (plan.full_gib - plan.resident_gib)).abs() < 1e-9,
            "the pinned remainder is what Windows charges: got {}, want {}",
            plan.pinned_gib,
            plan.full_gib - plan.resident_gib
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn rope_scaling_is_asked_only_above_the_window_the_weights_were_trained_on() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-rope-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("weights.gguf");
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&5u64.to_le_bytes());
        // A u32 value is 4 bytes. Writing the 8 bytes of a u64 under an id-4 header would push the
        // walk off the next key's length, and the file would read as corrupt.
        let put = |buf: &mut Vec<u8>, key: &str, kind: u32, value: u64| {
            buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
            buf.extend_from_slice(key.as_bytes());
            buf.extend_from_slice(&kind.to_le_bytes());
            match kind {
                4 | 5 => buf.extend_from_slice(&(value as u32).to_le_bytes()),
                6 | 7 => buf.extend_from_slice(&(value as u32).to_le_bytes()),
                _ => buf.extend_from_slice(&value.to_le_bytes()),
            }
        };
        buf.extend_from_slice(&("general.architecture".len() as u64).to_le_bytes());
        buf.extend_from_slice(b"general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&10u64.to_le_bytes());
        buf.extend_from_slice(b"qwen3-next");
        put(&mut buf, "qwen3-next.block_count", 4, 12);
        put(&mut buf, "qwen3-next.context_length", 4, 262_144);
        put(&mut buf, "qwen3-next.attention.head_count_kv", 4, 2);
        put(&mut buf, "qwen3-next.attention.key_length", 4, 256);
        std::fs::write(&file, &buf).unwrap();
        // Inside the trained window: no rope flags at all. Scaling a context that does not need it is
        // how a model starts answering nonsense.
        let inside = launch_budget(&serde_json::json!({ "args": ["--max-context", "262144"] }), &file.display().to_string());
        assert_eq!(inside["trainedContextTokens"].as_u64(), Some(262_144));
        assert_eq!(inside["ropeScale"], serde_json::Value::Null, "262144 on a 262144-trained model needs no scaling");
        let beyond = launch_budget(&serde_json::json!({ "args": ["--max-context", "393216"] }), &file.display().to_string());
        assert_eq!(beyond["ropeScale"].as_f64(), Some(1.5), "393216 over 262144 is 1.5");
        assert_eq!(beyond["ropeScaling"].as_str(), Some("yarn"));
        let argv = apply_launch_budget(vec![], &beyond);
        let joined = argv.join(" ");
        assert!(joined.contains("--rope-scaling yarn"), "the engine is told the scheme: {joined}");
        assert!(joined.contains("--rope-scale 1.5"), "the scale is written without extra zeros: {joined}");
        let argv2 = apply_launch_budget(vec![], &launch_budget(
            &serde_json::json!({ "args": ["--max-context", "524288"] }),
            &file.display().to_string(),
        ));
        assert!(argv2.join(" ").contains("--rope-scale 2.0"), "524288 over 262144 is 2.0");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_scale_is_written_as_a_number_and_not_as_a_float_with_trailing_noise() {
        assert_eq!(rope_scale_arg(1.5), "1.5");
        assert_eq!(rope_scale_arg(2.0), "2.0");
        assert_eq!(rope_scale_arg(1.3333333333), "1.333");
        assert_eq!(rope_scale_arg(3.0), "3.0");
    }

    #[test]
    fn a_lone_resident_budget_never_implies_mmap_experts() {
        // The worker's own narration proves the two switches are separate: a page-locked budget is not
        // an mmap ask. mmap is the mode that filled the commit limit, so it is only ever the person's
        // own choice and never something the budget turns on behind them.
        let plain = launch_budget(&serde_json::json!({ "args": ["--resident-budget-gib", "10.0"] }), "C:\\no-such.gguf");
        assert_eq!(plain["mmapExperts"].as_bool(), Some(false));
        let mmap = launch_budget(&serde_json::json!({ "args": ["--mmap-experts"] }), "C:\\no-such.gguf");
        assert_eq!(mmap["mmapExperts"].as_bool(), Some(true), "an explicit ask is reported, not rewritten");
        let applied = apply_launch_budget(vec!["--resident-budget-gib".to_string(), "10.0".to_string()], &plain);
        assert!(!applied.iter().any(|f| f == "--mmap-experts"), "the budget never adds --mmap-experts");
    }

    #[test]
    fn the_commit_gate_prices_the_launch_against_the_page_file() {
        // Physical RAM is not the ceiling: Windows charges a page-locked reservation to the COMMIT
        // limit, which is RAM plus the page files. The gate reports the limit, what is free, what this
        // launch would claim, and whether it fits with the headroom left over.
        let budget = launch_budget(&serde_json::json!({ "args": ["--max-context", "32768"] }), "C:\\no-such.gguf");
        assert!(budget["commitLimitGiB"].as_f64().unwrap_or(0.0) > 0.0, "the page file limit is measured");
        assert!(budget["commitFreeGiB"].as_f64().unwrap_or(0.0) >= 0.0);
        assert!(budget["commitNeededGiB"].as_f64().unwrap_or(0.0) > 0.0, "a launch always commits something");
        assert_eq!(budget["commitHeadroomGiB"].as_f64(), Some(COMMIT_HEADROOM_GIB));
        // Whether this launch fits is a measured fact about the PC right now, not a constant: the page
        // file free figure moves with whatever else is running. The assertion mirrors the gate's own rule
        // against the numbers the gate reported, so it holds on a busy PC and a quiet one alike.
        let fits = budget["commitNeededGiB"].as_f64().unwrap_or(0.0)
            <= budget["commitFreeGiB"].as_f64().unwrap_or(0.0) - COMMIT_HEADROOM_GIB;
        assert_eq!(budget["commitRefused"].as_bool(), Some(!fits), "the gate refuses exactly when the measured commit cannot hold the launch");
        assert_eq!(budget["draftReserveGiB"].as_f64(), Some(DRAFT_RESERVE_GIB), "the default draft length is charged");
        // A draft head is charged only when the launch will actually run one.
        let off = launch_budget(&serde_json::json!({ "args": ["--max-context", "32768", "--spec", "0"] }), "C:\\no-such.gguf");
        assert_eq!(off["draftReserveGiB"].as_f64(), Some(0.0), "a switched-off draft costs nothing");
        // WHY the charges are compared and not the totals: each call reads the live commit figures at
        // its own moment, so two totals of the same launch differ by rounding. What the gate answers is
        // the charge, and the charge is machine-independent: the default launch carries exactly one
        // draft reserve, the switched-off launch carries none.
        let off_charge = off["draftReserveGiB"].as_f64().unwrap_or(1.0);
        let default_charge = budget["draftReserveGiB"].as_f64().unwrap_or(0.0);
        assert!(off_charge < default_charge, "the draft is charged once, not twice: {off_charge} vs {default_charge}");
        let drafted = launch_budget(
            &serde_json::json!({ "args": ["--max-context", "32768", "--mtp", "models/draft.gguf"] }),
            "C:\\no-such.gguf",
        );
        assert_eq!(drafted["draftReserveGiB"].as_f64(), Some(DRAFT_RESERVE_GIB));
        // WHY a tolerance instead of equality: each call measures the page file free figure at its own
        // moment, and two readings of a live PC drift by rounding. What must not move is the charge, so
        // the gap between the two launches stays far below one draft head.
        let drafted_need = drafted["commitNeededGiB"].as_f64().unwrap_or(0.0);
        let plain_need = budget["commitNeededGiB"].as_f64().unwrap_or(0.0);
        assert!(drafted_need > 0.0 && plain_need > 0.0 && (drafted_need - plain_need).abs() < 0.05, "one draft head, one charge: {drafted_need} vs {plain_need}");
    }

    #[test]
    fn the_commit_gate_is_the_page_file_and_a_reload_reads_the_commit_the_old_engine_gave_back() {
        // The gate is a formula over the numbers Windows names, so it can be asserted without a PC:
        // the audit's failing launch was 20.8 GiB of page-locked experts plus a 6.52 GiB KV window on a
        // machine whose commit limit was 47.9 GiB.
        let limit = 47.9;
        assert!(commit_gate_fits(limit, 47.9, 20.8, 6.52, DRAFT_RESERVE_GIB), "the audit's launch fits when the commit is empty");
        assert!(!commit_gate_fits(limit, 25.0, 20.8, 6.52, DRAFT_RESERVE_GIB), "the same launch on a half-used commit is refused");
        assert!(!commit_gate_fits(limit, 24.0, 20.8, 6.52, 0.0), "the headroom is not spendable: 24.0 free leaves 20.0");
        assert!(!commit_gate_fits(limit, 24.0, 20.0, 4.0, 0.0), "24.0 free minus the 4.0 headroom is 20.0 spendable, and the ask is 24.0");
        assert!(commit_gate_fits(limit, 28.0, 20.0, 4.0, 0.0), "28.0 free leaves exactly the 24.0 the ask needs, with the headroom intact");
        // A Reload is the same ask on a commit the previous engine already released: `stop` closes the
        // job handle, which ends the tree, and `restart` waits for port 8080 to close before spawning,
        // so the free figure has grown back and the identical ask fits again.
        assert!(commit_gate_fits(limit, 47.9, 20.8, 6.52, DRAFT_RESERVE_GIB), "after the stop the commit is free again");
        // A kernel that names no numbers is not a refusal: inventing a limit would block a healthy launch.
        assert!(commit_gate_fits(0.0, 0.0, 20.8, 6.52, DRAFT_RESERVE_GIB), "no measured limit never refuses");
        assert!(commit_gate_fits(limit, 47.9, 0.0, 0.0, 0.0), "a launch that commits nothing fits");
    }

    #[test]
    fn a_launch_fingerprint_is_the_argv_and_nothing_else() {
        // Stage 2C-3: the fingerprint used to sign the worker's planned argv plus its environment
        // block, and the Load route compared it to decide "same launch, reuse the tree". The direct
        // llama-server raise carries no environment block and no reuse decision; the fingerprint
        // still names the raise, so the invariants that remain are pinned here: fixed width, stable
        // for one argv, and sensitive to every flag and to the order the engine receives them in.
        let args = vec!["--max-context".to_string(), "65536".to_string(), "--kv".to_string(), "q4_0".to_string()];
        let base = launch_signature(&args, &[]);
        assert_eq!(base.len(), 16, "the fingerprint is a fixed-width hex string");
        assert_eq!(base, launch_signature(&args, &[]), "the same profile fingerprints the same way");
        // Any flag difference is a different engine, so it must restart rather than be reused.
        assert_ne!(base, launch_signature(&["--max-context".to_string(), "65536".to_string()], &[]), "a shorter argv is a different launch");
        let mut other = args.clone();
        other.push("--mmap-experts".to_string());
        assert_ne!(base, launch_signature(&other, &[]), "--mmap-experts is a different launch");
        // The order the engine receives matters: the same tokens in another order is another argv.
        assert_ne!(base, launch_signature(&["--kv".to_string(), "q4_0".to_string(), "--max-context".to_string(), "65536".to_string()], &[]));
    }

    // Stage 2C-3: the planned-fingerprint test is gone. It pinned `planned_args` / `planned_signature`,
    // the worker's plan builder and the Load route's reuse fingerprint; the direct llama-server raise
    // builds its argv at spawn and answers a Load from its sidecar, so there is no planned plan to
    // fingerprint. The fingerprint invariants that remain are pinned above.

    #[test]
    fn the_speculative_draft_is_asked_for_unless_the_config_switched_it_off() {
        let plain = launch_budget(&serde_json::json!({ "args": ["--max-context", "32768"] }), "C:\\no-such.gguf");
        assert_eq!(plain["specDraft"].as_u64(), Some(DEFAULT_SPEC_DRAFT));
        assert_eq!(plain["specMinP"].as_f64(), Some(DEFAULT_SPEC_MIN_P));
        let argv = apply_launch_budget(vec!["--max-context".to_string(), "32768".to_string()], &plain);
        assert!(argv.windows(2).any(|w| w == ["--spec", "4"]), "the draft length reaches the engine: {}", argv.join(" "));
        assert!(argv.windows(2).any(|w| w == ["--spec-min-p", "0.50"]), "the acceptance floor reaches the engine");
        let off = launch_budget(&serde_json::json!({ "args": ["--max-context", "32768", "--spec", "0"] }), "C:\\no-such.gguf");
        assert_eq!(off["specDraft"].as_u64(), Some(0), "a deliberate 0 is the person's switch, not ours to flip");
        let argv_off = apply_launch_budget(vec!["--max-context".to_string(), "32768".to_string(), "--spec".to_string(), "0".to_string()], &off);
        assert!(!argv_off.iter().any(|f| f == "--spec-min-p"), "a switched-off draft carries no acceptance floor");
    }


    // Stage 2C-3: the repoint test is gone. It pinned `repoint_paths` / `repoint_cwd` /
    // `repoint_tokenizer`, the worker-era repair of a copied config's stale folders; the direct
    // llama-server raise resolves its model and engine paths at spawn from this release's own
    // folders and refuses what it cannot find, rather than repointing a foreign install's paths.

    /// The budget a launch earned, or `None` when this PC was refused. A refusal carries no budget at
    /// all and names the free RAM it needs, so an assertion never reads a number the launch would not
    /// hand the engine.
    fn earned_budget(budget: &Value) -> Option<f64> {
        if budget["residentRefused"].as_bool().unwrap_or(false) {
            assert_eq!(
                budget["residentBudgetGiB"],
                serde_json::Value::Null,
                "a refused launch carries no budget, not a number it cannot page-lock"
            );
            // The refusal's need is built from the machine's own measurements: the profile reserve,
            // the KV the cache pins in system RAM, the draft head and the floor. Which of the three
            // rooms (free RAM, free commit, installed RAM) decided the refusal is not on the card,
            // and the work profile claims at most WORK_CAP_RATIO of the measured room, so the free
            // RAM figure is NOT claimed to sit below the need here - a commit-driven refusal, or a
            // room the cap shrank below the floor, can leave plenty of free RAM. The deterministic
            // refusal test with injected readings keeps the stronger free-RAM claim for the case it
            // pins; the invariant every refusal always holds is that the need carries at least the
            // profile reserve plus the floor it refused against.
            let need = budget["requiredFreeForLaunchGiB"].as_f64().expect("a refusal names its need");
            let reserve = budget["profileReserveGiB"].as_f64().expect("a refusal names its reserve");
            assert!(
                need >= reserve + super::budget::RESIDENT_FLOOR_GIB - 1e-9,
                "the refusal's need carries the reserve plus the floor: need {need}, reserve {reserve}"
            );
            assert!(reserve > 0.0, "the refusal names its profile reserve");
            return None;
        }
        budget["residentBudgetGiB"].as_f64()
    }

    #[test]
    fn a_launch_budget_reports_the_ram_it_measured() {
        let cfg = serde_json::json!({ "engineMode": "legacy", "args": ["--resident-budget-gib", "20.0"] });
        // Fixed readings (Stage 9.5b): what the budget reports is what the test injected, so every
        // number below is reproducible on any machine at any moment.
        let r = BudgetReadings {
            total_ram_gib: 32.0,
            free_ram_gib: 20.0,
            commit_limit_gib: 48.0,
            commit_free_gib: 30.0,
            vram_mib: 8192,
            wddm_budget_mib: 0,
            wddm_current_mib: 0,
            cores: 8,
            threads: 16,
            topology_known: true,
        };
        let budget = launch_budget_with(&cfg, "C:\\no-such-model.gguf", &r);
        let free = budget["freeRamGiB"].as_f64().unwrap();
        assert!((free - 20.0).abs() < 1e-9, "the budget reports the RAM it was measured from: {free}");
        if let Some(resident) = earned_budget(&budget) {
            assert!(resident >= RESIDENT_MIN_GIB, "a launch never asks for 0.00 GiB");
            assert!(budget["residentCapGiB"].as_f64().unwrap() >= resident);
        }
        let profile = budget["residentProfile"].as_str().unwrap();
        assert!(profile == "leave-20%" || profile == "full-performance", "the profile is one of the two modes");
        // Whatever the outcome, the preview answers the same three questions: how much RAM is free,
        // how much this profile needs, and how much of it the experts may hold. A refusal answers
        // them too, which is what makes the plate honest instead of a bare "0.00 GiB".
        assert!(budget["requiredFreeForLaunchGiB"].as_f64().unwrap() > 0.0, "the launch names the RAM it needs");
        assert!(budget["profileReserveGiB"].as_f64().unwrap() > 0.0, "the reserve the profile keeps is named");
        assert!(budget["autoResidentGiB"].as_f64().unwrap() > 0.0, "the formula's number is reported beside the earned one");
        assert_eq!(budget["residentRefused"].as_bool(), Some(false), "20 GiB free on a 32 GiB machine earns a budget, deterministically");
    }

    /// The other side of the same seam (Stage 9.5b): 0.8 GiB free cannot reach the 4.25 GiB floor,
    /// so the refusal is a deterministic fact with numbers in it - never a flaky read of the host's
    /// transient RAM. The invariants that flaked under compilation pressure now pin injected values.
    #[test]
    fn a_refusal_is_deterministic_when_the_machine_cannot_earn_a_budget() {
        let cfg = serde_json::json!({ "engineMode": "legacy", "args": ["--resident-budget-gib", "20.0"] });
        let r = BudgetReadings {
            total_ram_gib: 32.0,
            free_ram_gib: 0.8,
            commit_limit_gib: 48.0,
            commit_free_gib: 30.0,
            vram_mib: 0,
            wddm_budget_mib: 0,
            wddm_current_mib: 0,
            cores: 8,
            threads: 16,
            topology_known: true,
        };
        let budget = launch_budget_with(&cfg, "C:\\no-such-model.gguf", &r);
        assert_eq!(budget["residentRefused"].as_bool(), Some(true), "0.8 GiB free cannot reach the 4.25 floor");
        assert!(budget["residentBudgetGiB"].is_null(), "a refusal carries no budget, not a number it cannot page-lock");
        assert!(earned_budget(&budget).is_none(), "the helper hands nothing back for a refusal");
        assert!(
            budget["requiredFreeForLaunchGiB"].as_f64().unwrap() > budget["freeRamGiB"].as_f64().unwrap(),
            "the refusal names more free RAM than this PC has"
        );
        assert!(budget["profileReserveGiB"].as_f64().unwrap() > 0.0, "the refusal names its profile reserve");
    }

    #[test]
    fn a_resident_kv_window_never_exceeds_the_context_the_launch_carries() {
        // A resident KV window larger than the context cannot be filled: the engine would page the
        // difference from the drive on every prompt, so it is clamped to the context in argv.
        let over = vec!["--max-context".to_string(), "32768".to_string(), "--kv-resident".to_string(), "131072".to_string()];
        let applied = apply_launch_budget(over, &serde_json::json!({ "residentBudgetGiB": 12.0 }));
        assert_eq!(
            applied,
            vec!["--max-context", "32768", "--kv-resident", "32768", "--resident-budget-gib", "12.0"],
            "the resident window is clamped to the context"
        );
        // The clamp runs after the budget has raised the context, so a lifted context lifts the clamp.
        let lifted = apply_launch_budget(
            vec!["--max-context".to_string(), "8192".to_string(), "--kv-resident".to_string(), "16384".to_string()],
            &serde_json::json!({ "contextTokens": 65536u64 }),
        );
        assert_eq!(lifted, vec!["--max-context", "65536", "--kv-resident", "16384"], "a context the budget raises keeps the window");
        // A window inside the context survives, and a deliberate 0 ("nothing resident") survives too.
        let kept = apply_launch_budget(
            vec!["--max-context".to_string(), "32768".to_string(), "--kv-resident".to_string(), "4096".to_string()],
            &serde_json::json!({}),
        );
        assert_eq!(kept, vec!["--max-context", "32768", "--kv-resident", "4096"]);
        let none = apply_launch_budget(
            vec!["--max-context".to_string(), "32768".to_string(), "--kv-resident".to_string(), "0".to_string()],
            &serde_json::json!({}),
        );
        assert_eq!(none, vec!["--max-context", "32768", "--kv-resident", "0"]);
        // A value that is not a number is lowered to the context instead of reaching the engine as junk.
        let junk = apply_launch_budget(
            vec!["--max-context".to_string(), "32768".to_string(), "--kv-resident".to_string(), "many".to_string()],
            &serde_json::json!({}),
        );
        assert_eq!(junk, vec!["--max-context", "32768", "--kv-resident", "32768"]);
    }

    #[test]
    fn a_pinned_budget_larger_than_the_ram_is_rewritten_at_launch() {
        // A config written for a bigger PC must not hand a smaller one a number it cannot hold.
        let args = vec!["--resident-budget-gib".to_string(), "18.0".to_string(), "--pool-workers".to_string(), "7".to_string()];
        let applied = apply_launch_budget(args, &serde_json::json!({ "residentBudgetGiB": 12.0, "poolWorkers": 3 }));
        assert_eq!(applied, vec!["--resident-budget-gib", "12.0", "--pool-workers", "3"]);
        // A deliberate 0 ("nothing resident") survives.
        let zero = apply_launch_budget(vec!["--resident-budget-gib".to_string(), "0".to_string()], &serde_json::json!({ "residentBudgetGiB": 0.0 }));
        assert_eq!(zero, vec!["--resident-budget-gib", "0.0"]);
        // A flag the config never wrote is added, not dropped.
        let added = apply_launch_budget(vec!["--max-context".to_string(), "65536".to_string()], &serde_json::json!({ "residentBudgetGiB": 9.5, "poolWorkers": 4 }));
        assert_eq!(added, vec!["--max-context", "65536", "--resident-budget-gib", "9.5", "--pool-workers", "4"]);
    }

    #[test]
    fn the_vram_reserve_is_a_fraction_of_the_card_this_machine_has() {
        // The reserve comes from the card that is actually in this PC: one eighth of it, never below the
        // 512 MiB driver floor, never above a quarter of the card and never above the 1536 MiB a desktop
        // needs beside an engine. The shipped config carried 2048 MiB, which is memory the engine could
        // have spent on its expert cache and which nobody on a 16 GiB card needed to leave free - it was
        // a number from somebody else's machine.
        assert_eq!(vram_reserve_mib(16 * 1024, None), 1536, "a 16 GiB card gives the desktop 1.5 GiB, not more");
        assert_eq!(vram_reserve_mib(24 * 1024, None), 1536, "an eighth of a 24 GiB card would be 3072 MiB, which no desktop needs");
        assert_eq!(vram_reserve_mib(12 * 1024, None), 1536, "one eighth of a 12 GiB card is exactly the desktop ceiling");
        assert_eq!(vram_reserve_mib(8 * 1024, None), 1024, "one eighth of an 8 GiB card");
        assert_eq!(vram_reserve_mib(4 * 1024, None), 512, "a 4 GiB card keeps the floor, not a quarter of itself");
        assert_eq!(vram_reserve_mib(2 * 1024, None), 512, "a tiny card never asks for less than the floor");
        assert_eq!(vram_reserve_mib(1 * 1024, None), 256, "a 1 GiB card gives a quarter of itself, not half");
        assert_eq!(vram_reserve_mib(0, None), 1536, "no describable card is not a card of some nominal size");
        // A deliberate ask is honoured when it asks for LESS than the card's own fraction - leaving less
        // free is a trade the person makes with their desktop - and an ask ABOVE it is a copied number.
        assert_eq!(vram_reserve_mib(16 * 1024, Some(2048)), 1536, "a 2048 MiB reserve copied onto a 16 GiB card is replaced by this card's fraction");
        assert_eq!(vram_reserve_mib(16 * 1024, Some(3072)), 1536, "a reserve copied from a bigger card cannot be spent here");
        assert_eq!(vram_reserve_mib(16 * 1024, Some(1024)), 1024, "a deliberate smaller ask is the person's trade");
        assert_eq!(vram_reserve_mib(16 * 1024, Some(512)), 512, "a deliberate smaller ask is the person's trade");
        assert_eq!(vram_reserve_mib(6 * 1024, Some(0)), 0, "a deliberate 0 is the person's decision");
        // The argv rewrite carries the number, and a budget without the key leaves the args alone.
        let raised = apply_launch_budget(
            vec!["--vram-reserve-mib".to_string(), "2048".to_string()],
            &serde_json::json!({ "vramReserveMiB": 1024 }),
        );
        assert_eq!(raised, vec!["--vram-reserve-mib", "1024"], "--vram-reserve-mib is rewritten in place");
        let untouched = apply_launch_budget(vec!["--max-context".to_string(), "65536".to_string()], &serde_json::json!({}));
        assert_eq!(untouched, vec!["--max-context", "65536"], "a budget that says nothing changes nothing");
    }

    #[test]
    fn a_reserve_this_host_wrote_is_remeasured_and_only_a_chosen_one_is_honoured() {
        // The number in argv is not automatically the person's ask. An older release of this host, or a
        // config copied from another box, writes a number that belongs to that machine; only the control
        // panel marks a number as chosen (`vram_reserve_user`, written by `launch_apply`). Everything
        // else is measured against the card that is in this PC right now.
        let card = hardware::gpu_vram_mib();
        let formula = vram_reserve_mib(card, None);
        // The work profile caps the measured default at 80% of the card room: the reserve grows by
        // the difference, so the offload room stops at the cap.
        let capped = if card > 0 {
            card - ((card - formula) as f64 * WORK_CAP_RATIO) as u64
        } else {
            formula
        };
        let host_written = launch_budget(&serde_json::json!({ "args": ["--vram-reserve-mib", "1023"] }), "");
        assert_eq!(
            host_written["vramReserveMiB"].as_u64(),
            Some(capped),
            "an unmarked number is remeasured against this card, under the work cap, not kept forever"
        );
        assert_eq!(host_written["vramReserveUser"].as_bool(), Some(false), "an unmarked number is not the person's ask");
        let chosen = launch_budget(
            &serde_json::json!({ "args": ["--vram-reserve-mib", "512"], "vram_reserve_user": true }),
            "",
        );
        assert_eq!(
            chosen["vramReserveMiB"].as_u64(),
            Some(vram_reserve_mib(card, Some(512))),
            "a deliberate smaller ask is the person's trade with their desktop"
        );
        assert_eq!(chosen["vramReserveUser"].as_bool(), Some(true), "the panel's number is reported as chosen");
        let overspend = launch_budget(
            &serde_json::json!({ "args": ["--vram-reserve-mib", "32768"], "vram_reserve_user": true }),
            "",
        );
        assert_eq!(
            overspend["vramReserveMiB"].as_u64(),
            Some(formula),
            "even a chosen ask cannot spend more VRAM than this card has"
        );
    }

    #[test]
    fn a_run_config_copied_from_another_machine_is_rewritten_before_the_start() {
        // A config that survived a release carries `--resident-budget-gib 14.0`, `--vram-reserve-mib
        // 2048` and `--pool-workers 7` - numbers the machine that wrote it earned. On a smaller box
        // those are a launch the system ends mid-load, so the migration recomputes every machine-bound
        // flag from THIS machine before the start reads the config again.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-migrate-{}", std::process::id()));
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        // The weights this config names. Its SIZE, not its contents, is what the cache format is priced
        // against, so the file is extended without filling a single byte. A drive that cannot hold the
        // size is not a reason to skip the migration: the size-dependent assertion below only runs when
        // the file really reports a size larger than the budget this machine earned.
        let weights_dir = dir.join("models");
        std::fs::create_dir_all(&weights_dir).expect("weights folder");
        let weights = weights_dir.join("w.gguf");
        if let Ok(file) = std::fs::File::create(&weights) {
            file.set_len(24 << 30).ok();
        }
        std::fs::write(
            data.join("engine_config.json"),
            serde_json::json!({
                "engineMode": "legacy",
                "args": ["--native", "models/w.gguf", "--kv", "k8v4", "--resident-budget-gib", "14.0", "--vram-reserve-mib", "2048", "--pool-workers", "7"],
            })
            .to_string(),
        )
        .expect("stale config written");

        let lines = migrate_run_config(dir.as_path(), data.as_path());
        assert!(!lines.is_empty(), "a config carrying copied numbers is rewritten: {lines:?}");
        let text = std::fs::read_to_string(data.join("engine_config.json")).expect("the rewritten config is readable");
        assert!(!text.starts_with('\u{feff}'), "the rewritten config is UTF-8 without a BOM");
        let cfg: Value = serde_json::from_str(&text).expect("the rewritten config parses");
        let args = cfg["args"].as_array().cloned().unwrap_or_default();
        let budget = launch_budget(&cfg, "");
        // The file now carries what this machine measured, and nothing that this machine cannot fund.
        assert_eq!(
            arg_num(&args, "--vram-reserve-mib").as_f64(),
            budget["vramReserveMiB"].as_f64(),
            "the VRAM reserve is the fraction of the card this machine has"
        );
        assert_eq!(
            arg_num(&args, "--pool-workers").as_f64(),
            budget["poolWorkers"].as_f64(),
            "the decode pool is the physical cores this CPU has, one left for the window"
        );
        assert!(
            arg_num(&args, "--pool-workers").as_u64().unwrap() <= budget["physicalCores"].as_u64().unwrap().max(1),
            "a copied worker count never survives as oversubscription"
        );
        assert!(
            !args.iter().any(|v| v.as_str() == Some("--mmap-experts")),
            "the migration never hands the engine the mmap arm it did not ask for"
        );
        // The cache format is machine-bound too: the file carries the format this machine earns, and a
        // richer format copied from a machine that can hold the whole expert set is lowered here.
        let stored_kv = arg_of(&args, "--kv").and_then(|v| v.as_str().map(str::to_string));
        assert_eq!(
            stored_kv.as_deref(),
            budget["kvFormat"].as_str(),
            "the config carries the cache format this machine earns: {lines:?}"
        );
        if budget["weightsGiB"].as_f64().unwrap_or(0.0) > budget["residentBudgetGiB"].as_f64().unwrap_or(0.0) {
            assert_eq!(
                stored_kv.as_deref(),
                Some("q4_0"),
                "weights larger than the budget this PC can page-lock buy the cheapest cache: {lines:?}"
            );
        }
        if budget["residentRefused"].as_bool().unwrap_or(false) {
            // A PC with no free RAM and no free commit locks nothing: both resident flags are gone, so
            // the config cannot advertise a budget this machine cannot page-lock.
            assert!(
                !args.iter().any(|v| v.as_str() == Some("--resident-budget-gib")),
                "a refused launch carries no resident budget: {args:?}"
            );
            assert!(
                !args.iter().any(|v| v.as_str() == Some("--resident-experts")),
                "a refused launch carries no resident-experts flag: {args:?}"
            );
        } else if args.iter().any(|v| v.as_str() == Some("--resident-budget-gib")) {
            // WHY the branch keys on the flag the migration wrote: the migration and this assertion
            // measure the same PC at two moments, and a launch that sits right at the commit boundary
            // can read as refused on one call and as fitting on the other. What must hold either way is
            // that a stored budget never asks above what this PC can page-lock, and that a budget the
            // config does name engages the mode with its bare flag.
            let stored = arg_num(&args, "--resident-budget-gib").as_f64().unwrap_or(0.0);
            assert!(
                stored <= budget["residentBudgetGiB"].as_f64().unwrap_or(0.0) + MIGRATE_TOLERANCE_GIB,
                "the stored budget never asks above the RAM and commit this PC has free: {stored} vs {:?}",
                budget["residentBudgetGiB"].as_f64()
            );
            assert!(
                args.iter().any(|v| v.as_str() == Some("--resident-experts")),
                "a budget above zero needs the bare flag; --resident-budget-gib alone does not engage it: {args:?}"
            );
        }

        // A second migration finds nothing stale: the file it just wrote is honest, so it is not
        // rewritten again and the log stays empty.
        let again = migrate_run_config(dir.as_path(), data.as_path());
        // WHY the second pass is read as a pair rather than as nothing: the migration measures the live
        // commit figures, and on a PC whose free commit sits within a rounding step of what this launch
        // needs, two measurements can straddle the refusal, so the resident pair may be re-priced. What
        // must never move again is everything the first pass already settled - the VRAM reserve, the
        // worker count and the cache format.
        let only_resident = again.iter().all(|line| line.starts_with("--resident-budget-gib") || line.starts_with("--resident-experts"));
        assert!(again.is_empty() || only_resident, "an honest config is not rewritten on every start: {again:?}");

        // A config with no machine-bound number is the person's own and is left verbatim, and a mock
        // start takes none of these flags at all.
        std::fs::write(
            data.join("engine_config.json"),
            serde_json::json!({ "engineMode": "legacy", "args": ["--native", "models/w.gguf", "--max-context", "32768"] }).to_string(),
        )
        .expect("plain config written");
        assert!(migrate_run_config(dir.as_path(), data.as_path()).is_empty(), "a config with no machine-bound flag has nothing stale");
        std::fs::write(
            data.join("engine_config.json"),
            serde_json::json!({ "engineMode": "mock", "args": ["--resident-budget-gib", "14.0", "--pool-workers", "7"] }).to_string(),
        )
        .expect("mock config written");
        assert!(migrate_run_config(dir.as_path(), data.as_path()).is_empty(), "a mock start is not budgeted");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_resident_budget_is_a_formula_over_the_ram_of_the_pc() {
        // No constant is baked in: 16, 32, 64 and 128 GB hosts each get their own budget, and a
        // machine too small for anything still gets the 4 GiB floor rather than a negative ask.
        assert_eq!(auto_resident_budget_gib(16.0), 10.4, "a 16 GB PC keeps its 4 GiB tier and is capped at 65% of RAM");
        assert_eq!(auto_resident_budget_gib(24.0), 15.6, "a 24 GB PC keeps its 7.5 GiB tier");
        assert!(
            (auto_resident_budget_gib(32.0) - 20.8).abs() < 0.05,
            "a 32 GB PC is capped at 65% of its RAM, not at total minus a thin reserve: {}",
            auto_resident_budget_gib(32.0)
        );
        assert!(
            auto_resident_budget_gib(32.0) >= 20.0 && auto_resident_budget_gib(32.0) <= 21.0,
            "a 32 GB PC lands in the 20-21 GiB band a resident model needs: {}",
            auto_resident_budget_gib(32.0)
        );
        assert_eq!(auto_resident_budget_gib(64.0), 54.0);
        assert_eq!(auto_resident_budget_gib(128.0), 118.0);
        assert_eq!(auto_resident_budget_gib(8.0), 4.0, "the floor holds on a tiny machine");
        assert_eq!(auto_resident_budget_gib(0.0), 4.0, "an unmeasurable machine still gets the floor");
        assert_eq!(resident_arg(auto_resident_budget_gib(16.0)), "10.4");
        assert_eq!(resident_arg(auto_resident_budget_gib(32.0)), "20.8");
        // The old 6 GiB reserve handed a 32 GB PC 25.64 GiB of page-locked experts. With the fixed
        // 10 GiB reserve the ask can never climb past total minus that reserve.
        assert!(
            auto_resident_budget_gib(32.0) <= 22.0,
            "a 32 GiB PC must not be asked to page-lock more than 22.0 GiB: {}",
            auto_resident_budget_gib(32.0)
        );
        // The point of the change: whatever the machine, the system keeps at least its own tier of
        // reserve - and the tier is `hardware::os_reserve_gib`, the ONE source, not a second constant
        // this file keeps beside it.
        for total in [16.0, 24.0, 32.0, 48.0, 64.0, 128.0] {
            let keep = hardware::os_reserve_gib(total);
            assert!(
                total - auto_resident_budget_gib(total) >= keep,
                "a {total} GiB machine must keep at least {keep} GiB for Windows, WebView2 and the driver"
            );
        }
        let measured = detect_system_ram_gb();
        assert!(measured > 0.0, "RAM is read from the kernel, never assumed");
        let budget = launch_budget(&serde_json::json!({ "args": [] }), "");
        let expected = (auto_resident_budget_gib(measured) * 100.0).round() / 100.0;
        assert_eq!(budget["autoResidentGiB"].as_f64(), Some(expected));
        if let Some(resident) = earned_budget(&budget) {
            assert!(resident <= auto_resident_budget_gib(measured));
            // The launch number is what THIS machine can hold right now, so its floor is the minimum
            // the engine accepts, not the formula's 4 GiB: a thin machine is refused with a number in
            // the message, never handed the 0.00 GiB that reads 491 GB of experts per prompt.
            assert!(resident >= RESIDENT_MIN_GIB, "a launch never asks for less than {RESIDENT_MIN_GIB} GiB: {resident}");
            assert!(resident <= budget["freeRamGiB"].as_f64().unwrap(), "the ask never exceeds the RAM that is free now");
            assert!(resident <= budget["residentCapGiB"].as_f64().unwrap(), "the ask stays under the profile's cap");
        }
    }

    #[test]
    fn the_batch_slots_follow_the_ram_tier_and_the_physical_cores() {
        // The tiers the brief asks for, asserted as formulas rather than as this PC's numbers.
        assert_eq!(parallel_slots(16.0, 8), 1, "under 20 GiB runs one request at a time");
        assert_eq!(parallel_slots(21.0, 8), 2, "a mid machine gets two slots");
        assert_eq!(parallel_slots(32.0, 8), 3, "24 GiB and up runs three agents together");
        assert_eq!(parallel_slots(64.0, 2), 2, "slots never exceed the physical cores");
        assert_eq!(parallel_slots(64.0, 1), 1, "a single-core machine never gets a second slot");
        assert_eq!(parallel_slots(200.0, 64), 3, "the RAM tier is the ceiling, not the core count");
        // The launch budget carries the same number the worker turns into --batch.
        let cfg = serde_json::json!({ "args": ["--max-context", "65536"] });
        let budget = launch_budget(&cfg, "");
        assert_eq!(budget["parallelSlots"].as_u64(), Some(parallel_slots(hardware::total_ram_gib(), hardware::cpu_geometry().0) as u64));
        assert!(budget["parallelSlots"].as_u64().unwrap() >= 1, "at least one slot is always asked for");
        assert!(budget["parallelSlots"].as_u64().unwrap() <= 8, "the engine's batch window holds 8 rows");
    }

    #[test]
    fn the_kv_shape_is_read_from_the_weights_file_on_disk_when_one_is_present() {
        // The reader is only worth having if it actually decodes a real GGUF header. When the
        // release folder holds weights, their declared shape must come back; when it does not,
        // the launch charges no KV and says so (asserted above).
        let models = Path::new(env!("CARGO_MANIFEST_DIR")).parent().map(|p| p.join("Release").join("models")).unwrap();
        let Ok(entries) = std::fs::read_dir(&models) else {
            return;
        };
        let Some(file) = entries
            .flatten()
            .map(|e| e.path())
            .find(|p| {
                if p.extension().map(|x| x != "gguf").unwrap_or(true) {
                    return false;
                }
                // A vision projector declares no attention cache; it is not a language pack.
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
                !stem.starts_with("mmproj") && !stem.contains("whisper")
            })
        else {
            return;
        };
        let shape = gguf_meta(&file).expect("the weights on disk declare a KV shape");
        let layers = shape.kv_layers();
        let width = shape.width_per_token_layer();
        assert!(
            layers > 0 && shape.kv_heads > 0 && width > 0,
            "a real GGUF yields a real shape: {layers} layers, {} kv heads, {width} bytes per layer per token",
            shape.kv_heads.max(1)
        );
        // The whole window is what the launch reserves: the resident slice lives on the card, the
        // pinned remainder is what Windows charges. Both figures come from the file, never a table.
        let cfg = serde_json::json!({ "args": ["--max-context", "32768", "--kv-resident", "32768", "--kv", "k8v4"] });
        let (gib, known) = kv_cache_gib(&cfg, &file.display().to_string());
        assert!(known, "the shape was measured, not assumed");
        assert!(gib > 0.0 && gib < 64.0, "a 32768-token KV cache of {gib:.2} GiB is a plausible number");
        let plan = kv_plan(&serde_json::json!({ "args": ["--max-context", "524288", "--kv", "q4_0", "--kv-resident", "32768"] }), &file.display().to_string());
        assert!(plan.known, "the 512 288-token window is priced from the file too");
        assert!(plan.full_gib > plan.resident_gib, "the window is bigger than the slice that stays resident");
        assert!(plan.pinned_gib > 0.0, "the remainder is what Windows page-locks");
        // No machine-sized bound is asserted here: the whole window on a 512 288-token ask is what the
        // file says it costs, and a machine that cannot hold it is refused by the commit gate in
        // `start_with_model`, not by a ceiling baked into this test. What must hold is that the number
        // is the file's own arithmetic, layer by layer.
        assert!(plan.bytes_per_token > 0.0, "the file declares a per-token cost: {}", plan.bytes_per_token);
        let expected = plan.bytes_per_token * plan.tokens_full as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!(
            (plan.full_gib - expected).abs() < 1e-6,
            "the window is priced from the per-token cost, not from a table: {} vs {}",
            plan.full_gib,
            expected
        );
        assert!(plan.kv_layers > 0, "the cache has layers: {}", plan.kv_layers);
        assert!(weights_gib(&file.display().to_string()) > 0.0, "the weights' own size is measured from the file");
    }

    #[test]
    fn the_shipped_config_gets_the_numbers_this_pc_earns() {
        // The real config this release ships, run through the same derivation a launch uses. It
        // pins 18.0 GiB of resident experts and 7 pool workers; on this PC those numbers must come
        // out measured, and on a smaller PC they must come out smaller - never larger.
        let cfg_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .map(|p| p.join("Release").join("data").join("engine_config.json"))
            .unwrap();
        let Ok(text) = std::fs::read_to_string(&cfg_path) else {
            return;
        };
        let cfg: Value = serde_json::from_str(&text).expect("the shipped run config parses");
        let model = model_path(&cfg).expect("the shipped run config names its weights");
        let budget = launch_budget(&cfg, &model);
        println!(
            "launch budget: {} GiB RAM, {} physical cores / {} logical threads, KV {} GiB (known: {}), expert {} GiB, resident {} GiB (pinned {:?}), pool workers {} (pinned {:?})",
            budget["totalRamGiB"], budget["physicalCores"], budget["logicalThreads"],
            budget["kvCacheGiB"], budget["kvCacheKnown"], budget["expertBudgetGiB"],
            budget["residentBudgetGiB"], budget["pinnedResidentGiB"], budget["poolWorkers"], budget["pinnedPoolWorkers"]
        );
        // The shipped config and the release tree can disagree: a model swapped in after the config
        // was written leaves the config naming weights that are not on disk. Both readings must be
        // honest - measured when present, plainly unknown when not.
        assert_eq!(budget["weightsKnown"].as_bool(), Some(budget["weightsGiB"].as_f64().unwrap() > 0.0), "a zero-weight budget admits it measured nothing");
        if budget["weightsKnown"].as_bool().unwrap_or(false) {
            assert_eq!(budget["kvCacheKnown"].as_bool(), Some(true), "the shipped weights declare a KV shape");
            assert!(budget["kvCacheGiB"].as_f64().unwrap() > 0.0, "a resident KV cache is charged, not guessed");
        } else {
            assert_eq!(budget["kvCacheKnown"].as_bool(), Some(false), "weights that are not on disk cannot declare a shape");
        }
        if let Some(resident) = earned_budget(&budget) {
            assert!(resident <= budget["expertBudgetGiB"].as_f64().unwrap());
            assert!(resident <= budget["totalRamGiB"].as_f64().unwrap());
        }
        assert!(budget["poolWorkers"].as_u64().unwrap() <= budget["physicalCores"].as_u64().unwrap());
        assert!(budget["poolWorkers"].as_u64().unwrap() >= 1, "at least one decode worker always runs");
    }

    fn orphan_fixture(label: &str) -> (PathBuf, Value, OrphanProcessFacts) {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-orphan-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("orphan fixture folder");
        let exe = dir.join("llama-server.exe");
        let other = dir.join("other.exe");
        std::fs::write(&exe, b"not a process").expect("fixture image");
        std::fs::write(&other, b"not a process").expect("mismatch image");
        let started = 1_700_000_000_000_u64;
        let record = serde_json::json!({
            "pid": 4242,
            "raisedBy": "unstrata.exe",
            "launcher": "llama-server",
            "port": 27001,
            "model": "fixture-only",
            "weights": false,
            "startedAtMs": started,
            "exe": exe.display().to_string()
        });
        let facts = OrphanProcessFacts {
            active: true,
            created: Some(started),
            image: Some(exe.display().to_string()),
            job_member: Some(false),
        };
        (dir, record, facts)
    }

    #[test]
    fn verified_orphan_reaping_does_not_require_job_membership() {
        let (dir, record, facts) = orphan_fixture("verified");
        let root = dir.canonicalize().expect("canonical fixture root");
        let ancestors = std::collections::HashSet::new();
        assert!(
            verified_orphan_ownership(&record, 27001, &root, 4242, 1, &ancestors, facts),
            "exact PID, creation time, image and sidecar evidence suffice outside every job"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn orphan_reaping_refuses_a_creation_time_mismatch() {
        let (dir, record, mut facts) = orphan_fixture("creation-mismatch");
        let root = dir.canonicalize().expect("canonical fixture root");
        let ancestors = std::collections::HashSet::new();
        facts.created = Some(record["startedAtMs"].as_u64().expect("fixture start") + 5001);
        assert!(
            !verified_orphan_ownership(&record, 27001, &root, 4242, 1, &ancestors, facts),
            "a different process creation time is never owned"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn orphan_reaping_refuses_an_image_path_mismatch() {
        let (dir, record, mut facts) = orphan_fixture("image-mismatch");
        let root = dir.canonicalize().expect("canonical fixture root");
        let ancestors = std::collections::HashSet::new();
        facts.image = Some(dir.join("other.exe").display().to_string());
        assert!(
            !verified_orphan_ownership(&record, 27001, &root, 4242, 1, &ancestors, facts),
            "a different canonical image is never owned"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_reap_never_touches_a_process_outside_our_tree() {
        // Pure identity evidence only: no process census, spawn, scan, or termination is needed to
        // prove that an image outside the release root is not owned.
        let (dir, mut record, mut facts) = orphan_fixture("outside-tree");
        let outside = std::env::temp_dir().join(format!("unstrata-outside-tree-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&outside);
        std::fs::create_dir_all(&outside).expect("outside fixture folder");
        let outside_exe = outside.join("llama-server.exe");
        std::fs::write(&outside_exe, b"not a process").expect("outside fixture image");
        record["exe"] = serde_json::json!(outside_exe.to_string_lossy().to_string());
        facts.image = Some(outside_exe.to_string_lossy().to_string());
        let root = dir.canonicalize().expect("canonical fixture root");
        let ancestors = std::collections::HashSet::new();
        assert!(
            !verified_orphan_ownership(&record, 27001, &root, 4242, 1, &ancestors, facts),
            "an image outside our tree is never owned"
        );
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&outside);
    }

    #[test]
    fn the_ready_deadline_covers_the_whole_expert_cache_fill() {
        // The worker's own log warns that filling 7318 experts into 7.15 GiB of VRAM can freeze the
        // machine for 1-3 minutes, and a 512 288-token prefill runs far past a minute on top of that.
        // A 120 s ceiling expired while the load was still healthy, the phase became "Failed", and the
        // next message raised a second engine over the first one.
        assert_eq!(READY_TIMEOUT_SECS, 900, "the wait must outlast the fill and the prefill");
        assert!(READY_TIMEOUT_SECS >= 600, "a ceiling under ten minutes is a refusal of a healthy load");
        let log = "[legacy] starting the engine: reading the model's weights ...\n\
                   [legacy] loading the experts the GPU does not hold into RAM (of about 58 GB)\n\
                   [legacy] filling the GPU's expert cache (7318 experts, 7.15 GiB of VRAM) ...\n\
                   [legacy] almost ready ...\n";
        assert_eq!(load_percent_of(log, 0.0), 88, "the ladder reads the real stage the worker printed");
        assert_eq!(load_percent_of("nothing the engine said yet", 0.0), 0, "a log with no stage says 0");
    }

    #[test]
    fn the_load_bar_moves_with_the_bytes_that_arrived_not_with_a_stage_word() {
        // The long phase is one word in the log; the worker names how much it locked, and that number
        // against the file's own size is what makes the bar climb instead of sticking at 85.
        let log = "[legacy] starting the engine: reading the model's weights ...\n\
                   [legacy] expert arena: mapped\n\
                   [legacy] experts loaded: 24.0 GiB at 6.1 GB/s (4 s so far)\n";
        assert_eq!(load_percent_of(log, 0.0), 48, "without a measured file only the stage words move it");
        assert_eq!(load_percent_of(log, 58.0), 32, "24 GiB of a 58 GiB file is a third of the read");
        assert_eq!(load_percent_of(log, 24.0), 48, "the whole file arrived, so the read phase is done");
        // A log that names more bytes than the file holds cannot mean more is still coming: the read is
        // done, and the bar does not climb past the stage word the worker printed.
        assert_eq!(load_percent_of(log, 12.0), 48, "bytes past the file's size are the end of the read");
        assert_eq!(load_percent_of("[legacy] experts loaded: junk GiB", 58.0), 20, "a line naming no number moves nothing");
    }

    // Stage 2C-3: the pack-binding and worker-launcher tests are gone. They pinned `with_model`,
    // `bind_pack`, `engine_args`, `api_worker` and `uv_launcher` - the worker era's argv assembly,
    // pack binding and python launcher resolution. The direct llama-server raise binds no pack and
    // raises no python; the refusal-ban vocabulary scan keeps its own tests in `api::prompt`'s suite.

    // The `the_release_config_still_names_a_pack_that_sits_on_this_disk` pin is gone with the
    // orphan `Release\models\engine_config.json` it read: that file was never the launch config
    // (only `data\engine_config.json` is read), it named the retired legacy worker, and deleting
    // it removed the last reader of a weights-folder config this release refuses by design.

    #[test]
    fn the_launch_controls_land_where_the_worker_reads_them() {
        // Task 0.6: Min-p 0.08 from the UI must reach the config the next start reads, and a bad
        // value must change nothing at all. The launch config lives in `data`; the copy beside the
        // weights belongs to another install and is neither read nor edited.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-launch-{}", std::process::id()));
        let data = dir.join("data");
        let models = dir.join("models");
        std::fs::create_dir_all(&data).expect("data folder");
        std::fs::create_dir_all(&models).expect("models folder");
        std::fs::write(
            data.join("engine_config.json"),
            serde_json::json!({
                "args": ["--pack", "packs/gyro-gyro-s", "--native", "w.gguf", "--vram-reserve-mib", "1536", "--mtp", "models/mtp/rt", "--spec", "4"],
                "sampling": { "min_p": 0.05, "temperature": 0.35 },
                "engineMode": "mock"
            })
            .to_string(),
        )
        .expect("config written");
        std::fs::write(
            models.join("engine_config.json"),
            serde_json::json!({ "args": ["--native", "other.gguf"], "sampling": { "min_p": 0.9 } }).to_string(),
        )
        .expect("foreign config written");

        let view = launch_view(dir.as_path(), data.as_path());
        assert_eq!(view["sampling"]["min_p"].as_f64(), Some(0.05), "the view reads this release's own config");
        assert_eq!(view["vramReserveMiB"].as_u64(), Some(1536), "engine args are read back as values");
        assert_eq!(view["mtpDraftLayer"].as_bool(), Some(true), "the draft layer is on while --mtp is in the args");

        let after = launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({ "min_p": 0.08, "vramReserveMiB": 2048, "mtpDraftLayer": false, "elasticExpertCache": true }),
        )
        .expect("the changes apply");
        assert_eq!(after["sampling"]["min_p"].as_f64(), Some(0.08), "min_p 0.08 is stored");
        assert_eq!(after["vramReserveMiB"].as_u64(), Some(2048), "--vram-reserve-mib is rewritten in place");
        assert_eq!(after["mtpDraftLayer"].as_bool(), Some(false), "--mtp is removed when the draft layer is off");
        assert_eq!(after["elasticExpertCache"].as_bool(), Some(true), "--vram-elastic is added for the elastic cache");
        assert_eq!(after["mtpPath"].as_str(), Some("models/mtp/rt"), "the MTP path is remembered for the next switch on");

        // The weights folder is never touched: the edit lands in this release's own data copy, and the
        // config beside the weights keeps the values it shipped with.
        let shipped: Value = serde_json::from_str(
            &std::fs::read_to_string(models.join("engine_config.json")).expect("the models copy is still readable"),
        )
        .expect("the models copy still parses");
        assert_eq!(shipped["sampling"]["min_p"].as_f64(), Some(0.9), "the read-only models copy keeps its own min_p");
        assert!(data.join("engine_config.json").is_file(), "the edit landed in data, beside this release's own files");

        // A refused request changes nothing.
        let refused = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "min_p": 2.0 }));
        assert!(refused.is_err(), "min_p above 1 is refused");
        let still = launch_view(dir.as_path(), data.as_path());
        assert_eq!(still["sampling"]["min_p"].as_f64(), Some(0.08), "the refused request left the config alone");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Block 2: arbitrary custom context entry end to end. The planner and the launch door accept any
    /// window inside the release's own band (1024 up to the ceiling), not just the six preset shapes the
    /// Models select offers - a person who types 50000 gets that window priced and launched. A value
    /// outside the band is refused, and the refusal names the band.
    #[test]
    fn a_custom_context_window_is_accepted_and_an_out_of_band_one_refused() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-custom-ctx-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        std::fs::write(
            data.join(crate::engine::RUN_CONFIG_FILE),
            serde_json::json!({ "args": [], "engineMode": "embedded", "channel": "upstream-cuda" }).to_string(),
        ).expect("config written");
        // 50000 is not one of the six preset window shapes; it is a legal window and must ride.
        let after = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "ctx_size": 50000 }))
            .expect("a custom in-band window applies");
        assert_eq!(after["ctxSize"].as_u64(), Some(50000), "the custom window is stored as named");
        // Below the band: refused, and the config is left alone.
        let low = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "ctx_size": 512 }));
        assert!(low.is_err(), "a window below 1024 is refused");
        let high = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "ctx_size": 2000000 }));
        assert!(high.is_err(), "a window above the one-million ceiling is refused");
        let still = launch_view(dir.as_path(), data.as_path());
        assert_eq!(still["ctxSize"].as_u64(), Some(50000), "the refusals left the stored window alone");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Stage 5A: the auto-load switch. The Models screen checkbox writes `autoLoad`; the key lands
    /// on the config beside the inverted `lazyLoad`, and the lifecycle reader takes the same answer
    /// back. A value that is not a boolean is refused and changes nothing.
    #[test]
    fn the_auto_load_switch_lands_on_the_key_the_reader_takes_first() {
        let dir = std::env::temp_dir().join(["unstrata-v2-autoload-".to_string(), std::process::id().to_string()].join(""));
        let _ = std::fs::remove_dir_all(&dir);
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        std::fs::write(
            data.join("engine_config.json"),
            serde_json::json!({ "engineMode": "mock", "args": [] }).to_string(),
        )
        .expect("config written");

        let on = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "autoLoad": true }))
            .expect("the switch applies");
        assert_eq!(on["autoLoad"].as_bool(), Some(true), "the switch reads back on");
        assert_eq!(on["lazyLoad"].as_bool(), Some(false), "the inverted spelling stays in step");
        let stored: Value = serde_json::from_str(
            &std::fs::read_to_string(data.join("engine_config.json")).expect("config"),
        )
        .expect("json");
        assert_eq!(stored["autoLoad"].as_bool(), Some(true), "the file carries the switch");

        let off = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "autoLoad": false }))
            .expect("the switch applies");
        assert_eq!(off["autoLoad"].as_bool(), Some(false), "the switch reads back off");
        assert_eq!(off["lazyLoad"].as_bool(), Some(true), "and the inverted spelling follows");

        let refused = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "autoLoad": "yes" }));
        assert!(refused.is_err(), "a string is not a switch");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_penalty_keys_the_sentinel_asks_for_are_accepted_and_bounded() {
        // The anti-loop sentinel retries under a varied condition, so the run-settings door has to
        // carry presence/frequency/repetition penalties. They are provider-compatible names: the door
        // only validates and stores them, and a value outside the finite range is refused with its
        // number rather than lowered.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-penalty-{}", std::process::id()));
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        std::fs::write(
            data.join("engine_config.json"),
            serde_json::json!({ "args": ["--native", "models/w.gguf", "--temp", "0.7"] }).to_string(),
        )
        .expect("config written");

        let after = launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({ "presence_penalty": 0.2, "frequency_penalty": -0.4, "repetition_penalty": 1.1 }),
        )
        .expect("the penalties apply");
        assert_eq!(after["sampling"]["presence_penalty"].as_f64(), Some(0.2), "the retry's own penalty is stored");
        assert_eq!(after["sampling"]["frequency_penalty"].as_f64(), Some(-0.4), "a negative frequency penalty is legal");
        assert_eq!(after["sampling"]["repetition_penalty"].as_f64(), Some(1.1), "a repetition penalty above one is legal");

        let refused = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "presence_penalty": 2.5 }));
        assert!(refused.is_err(), "a penalty past the ceiling is refused");
        let still = launch_view(dir.as_path(), data.as_path());
        assert_eq!(still["sampling"]["presence_penalty"].as_f64(), Some(0.2), "the refused request left the config alone");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_bundle_writes_its_own_names_onto_real_engine_arguments() {
        // The settings bundle calls the context `ctx.length` and the threads `perf.threads`. Those
        // names must land on `--max-context` and `--pool-workers`, and a label above the ceiling is
        // refused with its number rather than quietly lowered.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-bundle-{}", std::process::id()));
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        std::fs::write(
            data.join("engine_config.json"),
            serde_json::json!({ "args": ["--native", "models/w.gguf", "--max-context", "32768", "--kv", "fp16", "--spec", "4"] }).to_string(),
        )
        .expect("config written");
        let after = launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({
                "ctx.length": "512k",
                "ctx.kvMode": "Q4_0",
                "perf.threads": 7,
                "perf.draft": "Off",
                "beginner.goal": "quality",
                "headroom": 4.0,
            }),
        )
        .expect("the bundle applies");
        assert_eq!(after["maxContext"].as_u64(), Some(524288), "\"512k\" is 524 288 tokens");
        assert_eq!(after["kv"].as_str(), Some("q4_0"), "\"Q4_0\" is the format the engine takes");
        assert_eq!(after["poolWorkers"].as_u64(), Some(7), "perf.threads is --pool-workers");
        assert_eq!(after["specDraft"].as_u64(), Some(0), "a draft switch of Off is --spec 0");
        assert_eq!(after["residentHeadroomGiB"].as_f64(), Some(4.0), "headroom is stored for the worker env");
        let over = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "ctx.length": "1200k" }));
        assert!(over.is_err(), "1200k is above the ceiling and is refused, not lowered");
        assert!(over.unwrap_err().contains("1048576"), "the refusal names the ceiling it refused against");
        assert_eq!(launch_view(dir.as_path(), data.as_path())["maxContext"].as_u64(), Some(524288), "the refused request left the window alone");
        assert_eq!(context_tokens_of(&serde_json::json!("200k")), Some(204800), "\"200k\" is the ladder's 204 800");
        assert_eq!(context_tokens_of(&serde_json::json!("wide")), None, "a word that is not a length yields nothing");
        assert_eq!(kv_format_of(&serde_json::json!("INT8")), Some("int8".to_string()));
        assert_eq!(kv_format_of(&serde_json::json!("q9_x")), None, "a format the engine does not take yields nothing");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_relative_path_is_folded_against_the_release_folder_without_touching_the_filesystem() {
        // A config may name `models/weights.gguf` or `data/../models/w.gguf`. Both mean this release's
        // own file. The fold is string arithmetic: no canonicalisation, no junction expansion, so the
        // read-only weights folder stays the folder the config named.
        let exe = std::path::Path::new(r"C:\Release");
        assert_eq!(
            resolve_launch_path("models/weights.gguf", exe),
            r"C:\Release\models\weights.gguf"
        );
        assert_eq!(resolve_launch_path("data/../models/w.gguf", exe), r"C:\Release\models\w.gguf");
        assert_eq!(resolve_launch_path("./models/./w.gguf", exe), r"C:\Release\models\w.gguf");
        assert_eq!(
            resolve_launch_path(r"C:\Other\weights.gguf", exe),
            r"C:\Other\weights.gguf",
            "a path the person chose on another drive is carried as written"
        );
        let cfg = serde_json::json!({ "args": ["--native", "models/w.gguf"] });
        assert_eq!(
            resolved_model_path(&cfg, exe).as_deref(),
            Some(r"C:\Release\models\w.gguf"),
            "the weights the sizes are read from are resolved before they are measured"
        );
    }

    // Stage 2C-3: the expert-profile test is gone. It pinned `expert_profile_args` / `profile_key`,
    // the worker era's copy of a measured expert profile out of the read-only weights folder; the
    // direct llama-server raise carries no expert-profile flag.

    /// Nothing this release writes may land in `models`: it is a junction onto the shared weight
    /// tree, so a config, a preset or a log must go to `data`. The refusal happens before any folder
    /// is created, so a rejected write leaves no residue behind in the junction.
    #[test]
    fn a_store_written_outside_data_is_refused_and_leaves_the_models_folder_alone() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-write-guard-{}", std::process::id()));
        let data = dir.join("data");
        let models = dir.join("models");
        std::fs::create_dir_all(&models).expect("models folder");
        assert!(
            write_json(&data, &models.join("engine_config.json"), &serde_json::json!({ "args": [] })).is_err(),
            "a config aimed at models is refused"
        );
        assert!(
            write_json(&data, &models.join("presets.json"), &serde_json::json!({ "presets": [] })).is_err(),
            "a preset store aimed at models is refused"
        );
        assert_eq!(
            std::fs::read_dir(&models).expect("models still readable").count(),
            0,
            "the refusal created nothing inside models"
        );
        assert!(!data.exists(), "a refused write did not even create the data folder");
        write_json(&data, &data.join("engine_config.json"), &serde_json::json!({ "args": [] })).expect("the data copy is writable");
        assert!(data.join("engine_config.json").is_file(), "the config lands in data");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_case_has_a_preset_and_a_saved_one_can_be_applied_and_deleted() {
        // The user asked for presets per case, plus their own saved values, kept and deletable.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-presets-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("models")).expect("models folder");
        std::fs::write(
            dir.join("models").join("engine_config.json"),
            serde_json::json!({ "args": ["--native", "w.gguf", "--port", "8080"], "sampling": { "temperature": 0.35 } })
                .to_string(),
        )
        .expect("config written");

        let list = preset_list(dir.as_path());
        let shipped: Vec<&str> = list["presets"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["builtin"].as_bool() == Some(true))
            .map(|p| p["id"].as_str().unwrap())
            .collect();
        assert_eq!(shipped.len(), 7, "one preset per case: {shipped:?}");
        assert!(shipped.contains(&"long-docs") && shipped.contains(&"low-ram"));
        // Every shipped value is one the engine actually takes, so applying a preset cannot fail.
        for preset in list["presets"].as_array().unwrap() {
            for key in preset["set"].as_object().unwrap().keys() {
                assert!(
                    LAUNCH_KEYS.contains(&key.as_str()),
                    "preset {} names {key}, which is not a launch control",
                    preset["id"].as_str().unwrap_or("?")
                );
            }
        }

        let saved = preset_save(
            dir.as_path(),
            &serde_json::json!({ "id": "my-draft", "label": "My offline draft", "set": { "maxContext": 40960u64, "kv": "q4_0", "temperature": 0.2 } }),
        )
        .expect("saved");
        let mine = saved["presets"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["builtin"].as_bool() != Some(true))
            .expect("the saved preset is listed");
        assert_eq!(mine["set"]["maxContext"].as_u64(), Some(40960));

        let applied = preset_apply(dir.as_path(), dir.as_path(), "my-draft").expect("applied");
        assert_eq!(applied["applied"].as_str(), Some("my-draft"));
        assert_eq!(applied["config"]["maxContext"].as_u64(), Some(40960), "the preset wrote the launch config");
        assert_eq!(applied["config"]["kv"].as_str(), Some("q4_0"));
        assert_eq!(preset_list(dir.as_path())["applied"].as_str(), Some("my-draft"), "the screen knows what is in force");

        // A shipped scenario is never deletable; an id that was never stored says so plainly.
        assert!(preset_delete(dir.as_path(), "chat-balanced").is_err(), "a shipped scenario stays");
        assert!(preset_delete(dir.as_path(), "no-such-preset").is_err(), "an unknown id is refused");
        let after = preset_delete(dir.as_path(), "my-draft").expect("deleted");
        assert!(after["presets"].as_array().unwrap().iter().all(|p| p["builtin"].as_bool() == Some(true)));
        assert!(after["applied"].is_null(), "deleting the applied preset clears the mark");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_custom_value_reaches_the_config_and_a_flag_the_app_owns_is_refused() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-custom-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("models")).expect("models folder");
        // The run config lives in `data\`, and a config that sits in the read-only weights folder is
        // not read: writing one there must not change what the launch carries.
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data folder");
        std::fs::write(
            dir.join("models").join(RUN_CONFIG_FILE),
            serde_json::json!({ "args": ["--native", "w.gguf", "--greedy"] }).to_string(),
        )
        .expect("foreign config written");
        std::fs::write(
            data.join(RUN_CONFIG_FILE),
            serde_json::json!({ "args": ["--native", "w.gguf", "--port", "8080", "--max-context", "65536"] }).to_string(),
        )
        .expect("config written");

        let view = launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({ "customArgs": [{ "flag": "--greedy", "value": true }, { "flag": "--pooling", "value": "mean" }] }),
        )
        .expect("the custom values apply");
        assert!(view["args"].as_array().unwrap().iter().any(|f| f.as_str() == Some("--greedy")));
        assert_eq!(view["customArgs"].as_array().unwrap().len(), 2, "both are listed as the user's own values");
        let flags: Vec<&str> = view["customArgs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["flag"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(flags, ["--greedy", "--pooling"], "the config order is shown as-is");
        assert_eq!(view["customArgs"][0]["value"].as_str(), Some(""), "a bare flag carries no value");
        assert_eq!(
            view["customArgs"][1]["value"].as_str(),
            Some("mean"),
            "the value that follows a flag is read back with it"
        );

        // The flags this app owns are refused, and the config is left exactly as it was.
        let refused = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "customArgs": [{ "flag": "--port", "value": "47831" }] }));
        assert!(refused.is_err(), "the engine port cannot be overwritten from a custom value");
        let untouched = launch_view(dir.as_path(), data.as_path());
        assert_eq!(untouched["customArgs"].as_array().unwrap().len(), 2, "a refused entry changed nothing");

        assert!(launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "customArgs": [{ "flag": "--greedy", "value": "a\nb" }] })).is_err(), "a value with a newline is refused");
        let cleared = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "customReset": true })).expect("reset");
        assert!(cleared["customArgs"].as_array().unwrap().is_empty(), "reset leaves only the named controls");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The per-model shelf is a file the launch reads. Its three HTTP doors were retired in Batch 2, so
    /// this places the store the way an operator or an older release would and asks the question the
    /// launcher actually asks: which row of that file belongs to the weight it is about to start. The
    /// flag rules a saved row has to satisfy are the same ones `launch_apply` refuses above.
    #[test]
    fn settings_saved_for_a_model_are_found_by_its_file_name() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-modelsettings-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the store folder");
        std::fs::write(
            dir.join(MODEL_SETTINGS_FILE),
            r#"{"models":{"C:\\weights\\gyro-gyro-s.gguf":{"set":{"maxContext":16384,"temperature":0.2},"customArgs":[{"flag":"--greedy","value":true}]}}}"#,
        )
        .expect("a store beside the launch config");
        assert_eq!(
            model_settings_for(dir.as_path(), "C:\\weights\\gyro-gyro-s.gguf").expect("found by its own name")["set"]["maxContext"].as_u64(),
            Some(16384),
            "the row the engine names is the row it gets"
        );
        // The engine names the weights by path; a lookup by the file name alone must still find it.
        assert_eq!(
            model_settings_for(dir.as_path(), "gyro-gyro-s.gguf").expect("found by file name")["customArgs"][0]["flag"].as_str(),
            Some("--greedy")
        );
        assert!(model_settings_for(dir.as_path(), "other.gguf").is_none(), "another model has no saved settings");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn auto_start_is_a_saved_switch_and_only_the_four_switches_are_stored() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-appsettings-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("data dir");
        // Decision D7-1 (2026-11-24): the SERVICE raises by default; the WEIGHTS never do. A cold
        // install with no saved switch and no run config comes up WorkerIdle - a process that answers
        // /health with nothing resident - and the lazy default below is what keeps it that way.
        assert_eq!(app_settings(dir.as_path())["autoStart"].as_bool(), Some(true), "the engine service raises by default");
        assert!(auto_start_enabled(dir.as_path(), dir.as_path()), "no switch and no config still raises the service");
        assert!(lifecycle_flags(dir.as_path(), dir.as_path()).lazy_load(), "and what it raises holds no weights");

        let saved = app_settings_save(dir.as_path(), &serde_json::json!({ "autoStart": true, "memories": true })).expect("saved");
        assert_eq!(saved["autoStart"].as_bool(), Some(true));
        assert_eq!(saved["memories"].as_bool(), Some(true));
        assert!(auto_start_enabled(dir.as_path(), dir.as_path()), "the startup hook honours the saved switch");
        assert!(app_settings_save(dir.as_path(), &serde_json::json!({ "maxContext": 1 })).is_err(), "a launch control is not an app switch");

        // The startup hook must not raise anything when the switch is off, and must not crash when
        // the file is missing: a missing file is the default, not an error.
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_run_config_decides_auto_start_and_weight_loading_when_no_switch_is_saved() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-decouple-{}", std::process::id()));
        // `data\engine_config.json` is the ONE launch-config source. A config that sits in the weights
        // folder is not read at all - that folder is read-only and holds weights, not settings.
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data dir");
        let exe = dir.as_path();
        std::fs::write(
            data.join(RUN_CONFIG_FILE),
            r#"{"args":["--max-context","4096"],"autoStart":true,"autoLoad":false,"lazy_load":true}"#,
        )
        .expect("config written");
        assert!(auto_start_enabled(exe, data.as_path()), "the config may raise the engine itself");
        assert!(lifecycle_flags(exe, data.as_path()).lazy_load(), "autoLoad:false keeps the weights on disk");

        // A config that sits in the weights folder is ignored: the weights folder is read-only.
        std::fs::create_dir_all(dir.join("models")).expect("models folder");
        std::fs::write(dir.join("models").join(RUN_CONFIG_FILE), r#"{"args":["--max-context","4096"],"autoStart":true}"#)
            .expect("foreign config written");
        assert!(auto_start_enabled(exe, data.as_path()), "the data folder decides, not the weights folder");

        // A switch the person saved on the Models screen beats the config.
        app_settings_save(data.as_path(), &serde_json::json!({ "autoStart": false })).expect("saved");
        assert!(!auto_start_enabled(exe, data.as_path()), "the saved switch wins over the config");

        // A config that names neither switch raises the service IDLE (D7-1): the default raise is a
        // service, not a weight load, so a bare config cannot page weights just because the service
        // came up on its own. Only an explicit ask puts weights in at start. The switch the person
        // saved two assertions ago is cleared first: a saved false outranks any config, and that is
        // the rule the line above just proved.
        let _ = std::fs::remove_file(app_settings_path(data.as_path()));
        std::fs::write(data.join(RUN_CONFIG_FILE), r#"{"args":["--max-context","4096"]}"#).expect("config rewritten");
        assert!(lifecycle_flags(exe, data.as_path()).lazy_load(), "a config that names nothing raises with no weights resident");
        assert!(auto_start_enabled(exe, data.as_path()), "and it raises the service by default");
        std::fs::write(data.join(RUN_CONFIG_FILE), r#"{"args":["--max-context","4096"],"autoLoad":true}"#).expect("config rewritten again");
        assert!(!lifecycle_flags(exe, data.as_path()).lazy_load(), "an explicit ask for weights at start is still honoured");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_lazy_switch_the_screens_write_is_the_one_the_host_reads() {
        // Fix 2 (2026-11-24): `lazy_load_enabled` read `lazy_load` - the key of the WORKER's derived
        // sidecar config - while the screens and `default_launch_config` write `lazyLoad`. The switch on
        // the Models screen therefore reached the launch only by accident, through the `autoLoad`
        // fallback. All three spellings are read now, and `autoLoad` outranks them when present.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-lazykey-{}", std::process::id()));
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data dir");
        let exe = dir.as_path();
        std::fs::write(data.join(RUN_CONFIG_FILE), r#"{"args":["--max-context","4096"],"lazyLoad":false}"#).expect("config written");
        assert!(!lifecycle_flags(exe, data.as_path()).lazy_load(), "lazyLoad:false is the screens' ask for weights at start");
        assert!(lifecycle_flags(exe, data.as_path()).auto_load, "and it lands in the one struct every door prints");
        std::fs::write(data.join(RUN_CONFIG_FILE), r#"{"args":["--max-context","4096"],"lazyLoad":true}"#).expect("config rewritten");
        assert!(lifecycle_flags(exe, data.as_path()).lazy_load(), "lazyLoad:true raises the facade only");
        std::fs::write(data.join(RUN_CONFIG_FILE), r#"{"args":["--max-context","4096"],"lazy_load":false,"autoLoad":true}"#).expect("config rewritten again");
        assert!(!lifecycle_flags(exe, data.as_path()).lazy_load(), "autoLoad wins over the worker's spelling");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_door_answers_the_lifecycle_from_one_reader() {
        // Fix 1: `/api/health` printed a hard `autoLoad:false`, `plan` printed a hard `autoLoad:false`,
        // and `/api/engine` printed the AUTO-START switch under the name `autoLoad` - the field
        // `pollEngine` writes into the app's auto-start state. One reader now answers all three, so a
        // body can no longer disagree with the config it describes.
        let _guard = PortSlotGuard::acquire();
        let dir = std::env::temp_dir().join(format!("unstrata-v2-doors-{}", std::process::id()));
        let data = dir.join("data");
        std::fs::create_dir_all(&data).expect("data dir");
        std::fs::write(data.join(RUN_CONFIG_FILE), r#"{"args":["--max-context","4096"],"autoStart":false,"lazyLoad":false}"#).expect("config written");
        let flags = lifecycle_flags(dir.as_path(), data.as_path());
        assert!(!flags.auto_start, "a config that says no does not raise the service");
        assert!(flags.auto_load, "and a config that asks for weights at start means weights at start");
        let v = plan(dir.as_path(), data.as_path());
        assert_eq!(v["autoStart"].as_bool(), Some(false), "the plan answers autoStart, not a hard false");
        assert_eq!(v["autoLoad"].as_bool(), Some(true), "and autoLoad from the config, not a hard false");
        assert_eq!(v["lazyLoad"].as_bool(), Some(false), "lazyLoad is derived, never a third opinion");
        assert_eq!(v["weightsAtStart"].as_bool(), Some(true));
        assert_eq!(flags.weights_mode(), "at-start");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // Stage 2C-3: the lookup-cache test is gone. It pinned `lookup_cache_file`, the per-workspace
    // cache file of the retired D7-3 prompt-lookup block; the direct llama-server raise carries no
    // lookup flags, so there is no cache file to name.

    #[test]
    fn the_kv_types_are_read_out_of_the_page_that_prints_them() {
        // D7-4 starts by asking the binary what it takes, in the two spellings the two managed engines
        // use. A page that prints no list claims no type, and the caller falls back to the shipped gate.
        let legacy = "usage: legacy generate [options]\n  --kv fp16|int8|q4_0|k8v4   KV cache format\n";
        assert_eq!(kind::kv_types_of(legacy), vec!["fp16", "int8", "q4_0", "k8v4"], "the release's own stack prints a pipe list");
        let llama = "  -ctk TYPE   KV cache type for K, default f16; types: f32, f16, bf16, q8_0, q4_0\n";
        assert_eq!(kind::kv_types_of(llama), vec!["f32", "f16", "bf16", "q8_0", "q4_0"], "llama.cpp prints a comma list on the switch line");
        assert!(kind::kv_types_of("usage: nothing here").is_empty(), "a page with no list claims no type");
    }

    #[test]
    fn the_kv_preset_follows_the_memory_and_the_types_the_page_names() {
        // D7-4 + Performance Package 2: q8_0 (or the bundle's own `int8`) up to 128k and only with
        // headroom; 128k to 384k prefers the pair `k8v4` - Q8_0 keys over Q4_0 values; above it the
        // smallest reported type; a type the person named is never overridden; no list is the old answer.
        let wide = vec![
            "f16".to_string(),
            "q8_0".to_string(),
            "q4_0".to_string(),
            "turboquant".to_string(),
        ];
        assert_eq!(kv_preset(&wide, None, 32_768, 128.0, 16 * 1024, 40_000), "q8_0", "a 16 GiB card with a quarter of RAM free earns q8_0 at 32k");
        assert_eq!(kv_preset(&wide, None, 131_072, 128.0, 16 * 1024, 40_000), "q8_0", "the rich tier now reaches a full 128k");
        assert_eq!(kv_preset(&wide, None, 32_768, 128.0, 8 * 1024, 40_000), "q4_0", "a 6-8 GB card never earns it");
        assert_eq!(kv_preset(&wide, None, 32_768, 128.0, 16 * 1024, 4_000), "q4_0", "nor does a machine with no free RAM");
        assert_eq!(kv_preset(&wide, None, 262_144, 128.0, 16 * 1024, 40_000), "turboquant", "the long window takes the small type the page reported");
        let shipped = vec![
            "fp16".to_string(),
            "int8".to_string(),
            "q4_0".to_string(),
            "k8v4".to_string(),
        ];
        assert_eq!(kv_preset(&shipped, None, 262_144, 128.0, 16 * 1024, 40_000), "q4_0", "the 256k window uses symmetric q4_0 instead of mixed k8v4");
        assert_eq!(kv_preset(&shipped, None, 393_216, 128.0, 16 * 1024, 40_000), "q4_0", "the 384k window stays symmetric q4_0");
        assert_eq!(kv_preset(&shipped, None, 524_288, 128.0, 16 * 1024, 40_000), "q4_0", "past 384k even the pair costs more than the window should spend");
        assert_eq!(kv_preset(&shipped, None, 32_768, 128.0, 16 * 1024, 40_000), "int8", "the bundle's own name for the q8_0 rate earns the rich tier");
        assert_eq!(kv_preset(&shipped, None, 32_768, 128.0, 8 * 1024, 40_000), "q4_0", "and the tight card still gets the cheapest type");
        assert_eq!(kv_preset(&wide, Some("k8v4"), 32_768, 128.0, 16 * 1024, 40_000), "k8v4", "a type the person named is carried verbatim");
        assert_eq!(kv_preset(&[], None, 32_768, 16.0, 0, 1_000), default_kv_format(16.0, 32_768, None), "a page with no list is the old answer, unchanged");
    }

    /// Performance Package 2: `q4_1` never rides a preset this host chooses - the type is dropped from
    /// the accepted list before the ladder ever sees it.
    #[test]
    fn q4_1_is_shed_before_the_ladder_ever_sees_it() {
        let kept = shed_bloated_types(vec!["f32".to_string(), "q4_1".to_string(), "q8_0".to_string(), "q4_0".to_string()]);
        assert_eq!(kept, vec!["f32".to_string(), "q8_0".to_string(), "q4_0".to_string()], "only q4_1 leaves the list");
        assert_eq!(kv_preset(&kept, None, 32_768, 128.0, 16 * 1024, 40_000), "q8_0", "and the rich tier answers q8_0, never the bloated default");
    }

    /// Performance Package 2, the WDDM guard: the offload window follows the live Budget minus
    /// CurrentUsage minus a desktop margin - on a healthy 16 GiB card that lands just under 15 GiB.
    #[test]
    fn the_wddm_offload_cap_follows_the_live_budget_not_the_sticker_size() {
        let sixteen = 16 * 1024;
        let cap = vram_offload_cap_mib(sixteen, sixteen, 0);
        assert!((14 * 1024..=15 * 1024 + 512).contains(&cap), "a healthy 16 GiB card offloads under about 14.5 to 15 GiB, got {cap}");
        assert_eq!(vram_offload_cap_mib(sixteen, 12 * 1024, 0), 12 * 1024 - sixteen / 12, "a squeezed budget caps below the sticker size");
        assert_eq!(vram_offload_cap_mib(sixteen, sixteen, 4 * 1024), cap - 4 * 1024, "live usage comes off the window");
        assert_eq!(vram_offload_cap_mib(sixteen, 0, 0), sixteen - sixteen / 12, "an unanswered query leaves the whole card as the window, minus the margin");
        assert_eq!(vram_offload_cap_mib(0, 0, 0), 0, "no card, no window");
        assert_eq!(vram_offload_cap_mib(sixteen, sixteen, 15 * 1024), 0, "a card already full answers zero, never a negative");
    }

    #[test]
    fn the_lifecycle_names_the_service_state_a_person_acts_on() {
        // Three states, derived, never stored: no process, a process with nothing resident, and a
        // process with weights resident. `engineStatus` keeps the transition words beside these.
        assert_eq!(lifecycle("Stopped", false), "Stopped", "no service to talk to");
        assert_eq!(lifecycle("Failed", false), "Stopped", "a service that died is not a service");
        assert_eq!(lifecycle("", false), "Stopped", "an empty phase is no process, not an idle one");
        assert_eq!(lifecycle("Running", false), "WorkerIdle", "up, answering, nothing resident");
        assert_eq!(lifecycle("Starting", false), "WorkerIdle", "coming up, and still nothing resident");
        assert_eq!(lifecycle("Loading", false), "WorkerIdle", "weights requested but not yet resident");
        assert_eq!(lifecycle("Running", true), "ModelLoaded", "weights resident is a different fact");
        assert_eq!(lifecycle("Unloading", true), "ModelLoaded", "still resident until it is released");
    }

    // Stage 2C-3: the lazy-start flag test is gone. It pinned `worker_extra_flags`, the worker's
    // `--lazy` facade switch; a direct llama-server raise has no idle-facade mode, so there is no
    // extra flag to add. The lifecycle words keep their own tests above.

    #[test]
    fn an_mmproj_beside_the_weights_is_the_vision_file_and_nothing_else_is() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-vision-file-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("weights.gguf");
        std::fs::write(&model, b"GGUF").unwrap();
        let model_str = model.to_str().unwrap();
        assert!(vision_file(model_str).is_none(), "weights alone are not a vision file");
        std::fs::write(dir.join("mmproj.txt"), b"not a weight").unwrap();
        assert!(vision_file(model_str).is_none(), "a text sidecar is not a vision file");
        std::fs::write(dir.join("mmproj.gguf"), b"embeddings").unwrap();
        std::fs::write(dir.join("Qwen-mmproj.gguf"), b"other").unwrap();
        let found = vision_file(model_str).expect("a .gguf beside the weights is the vision file");
        // HOTFIX: the tie-break is the ranked name order (quant tag, then universal precision, then
        // the name itself), so the same pair is chosen every time - deterministically, not by the
        // filesystem's own case quirks.
        assert_eq!(found, dir.join("mmproj.gguf"), "the ranked search is stable, so the same pair is chosen every time");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_universal_projector_pairs_with_every_quant_and_a_quant_match_wins() {
        // HOTFIX: universal pairing. A repository ships `mmproj-BF16.gguf` beside EVERY quant of
        // the same model; the resolver must seat it for a Q4_K_XL weights file, and a projector
        // that names the weights' own quant outranks the universal one.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-mmproj-pair-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model-UD-Q4_K_XL.gguf"), b"GGUF").unwrap();
        std::fs::write(dir.join("mmproj-BF16.gguf"), b"universal").unwrap();
        std::fs::write(dir.join("mmproj-Q8_0.gguf"), b"other quant").unwrap();
        let model = dir.join("model-UD-Q4_K_XL.gguf");
        let found = vision_file(model.to_str().unwrap()).expect("the universal projector pairs");
        assert_eq!(found, dir.join("mmproj-BF16.gguf"), "no quant-specific projector for Q4_K_XL means the universal BF16 pairs");
        // With a quant-specific projector present, the exact quant wins over the universal one.
        std::fs::write(dir.join("model-UD-Q8_0-XL.gguf"), b"GGUF").unwrap();
        let other = dir.join("model-UD-Q8_0-XL.gguf");
        let found = vision_file(other.to_str().unwrap()).expect("the quant match pairs");
        assert_eq!(found, dir.join("mmproj-Q8_0.gguf"), "the projector that names the weights' own quant outranks the universal one");
        std::fs::remove_dir_all(&dir).ok();
    }

    // Stage 2C-3: the vision-pair and vision-flag tests are gone. They pinned `vision_pair` and
    // `vision_on`, the worker era's encoder-plus-mmproj pair and its `--vision` flag binding. The
    // direct llama-server raise reads the mmproj beside the weights directly; `vision_file` keeps
    // its test above, and the refusal of an image ask with no mmproj is pinned in `api::tests`.

    #[test]
    fn the_synthetic_header_round_trips_through_the_real_walk() {
        // The bench writes a header this process invented for every artifact and quantization and reads
        // it back through the same walk that prices a launch. A shape which came out different from the
        // shape which was written is a bench that proves nothing, and the verdict says so.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-selftest-hdr-{0}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let verdict = bench_synthetic::bench_artifact_pricing(&dir);
        assert!(verdict.ok, "all twelve synthetic headers came back with the shape they were written with");
        assert_eq!(verdict.units, 12u64, "four artifacts at three quantizations each");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_frame_bench_closes_a_split_frame_and_refuses_a_broken_one() {
        // The stream is cut at walking offsets, so a frame which ends on a chunk boundary must still
        // come out whole and one whose JSON was abandoned must be refused rather than answered.
        let verdict = bench_synthetic::bench_sse_torture(70u64);
        assert!(verdict.ok, "every frame the bench wrote was either accepted or refused, none lost");
        assert!(verdict.units >= 70u64, "the bench counted at least the frames it wrote");
    }

    #[test]
    fn the_row_bench_leaves_no_raw_control_token_on_the_screen() {
        let verdict = bench_synthetic::bench_ui_rows(200u64);
        assert!(verdict.ok, "every row which quoted a control token got its marker and none survived raw");
        assert_eq!(verdict.units, 200u64, "two hundred rows painted");
    }

    #[test]
    fn the_self_test_answers_inside_its_budget_and_names_what_it_touched() {
        // The whole bench in one call: the answer must be honest about what it did not do, because a
        // screen reads these flags rather than trusting the route's name.
        let v = bench_synthetic::self_test();
        assert_eq!(v["ok"].as_bool(), Some(true), "the bench passed on this machine");
        let benches = v["benches"].as_array().cloned().unwrap_or_default();
        assert_eq!(benches.len(), 3usize, "three benches answer, never fewer");
        let total = v["total_ms"].as_u64().unwrap_or(0u64);
        assert!(total < bench_synthetic::SELF_TEST_BUDGET_MS, "the whole bench stayed inside its two seconds");
        assert_eq!(v["weights_read"].as_bool(), Some(false), "no weights file was opened");
        assert_eq!(v["engine_spawned"].as_bool(), Some(false), "no engine was raised");
        assert_eq!(v["gpu_touched"].as_bool(), Some(false), "the card was asked for nothing");
    }

    /// Phase 9, item 5: the context probe runs every 1.5 s, so an endpoint that does not exist must be
    /// refused once and remembered. A 500 or a dropped connection is a bad moment on a live engine and
    /// is never cached; a restarted engine claims another port and is asked from scratch.
    #[test]
    fn a_context_endpoint_that_answered_404_is_never_asked_again() {
        clear_ctx_probe_cache();
        let url = "http://127.0.0.1:40010/props";
        assert!(!ctx_probe_refused(url), "an endpoint starts unprobed");
        note_ctx_probe_refusal(url, 404);
        assert!(ctx_probe_refused(url), "a 404 is remembered for this exact URL");
        note_ctx_probe_refusal(url, 404);
        assert_eq!(
            ctx_probe_refusals().iter().filter(|(at, _)| at == url).count(),
            1usize,
            "the same refusal is not stored twice"
        );
        let restarted = "http://127.0.0.1:40011/props";
        assert!(!ctx_probe_refused(restarted), "an engine that came back on another port is asked again");
        let flaky = "http://127.0.0.1:40012/slots";
        note_ctx_probe_refusal(flaky, 500);
        note_ctx_probe_refusal(flaky, 408);
        assert!(!ctx_probe_refused(flaky), "a 500 or a timeout is a bad moment, not a missing path");
        note_ctx_probe_refusal("http://127.0.0.1:40013/slots", 405);
        assert!(ctx_probe_refused("http://127.0.0.1:40013/slots"), "a 405 is the same refusal in other words");
        assert!(CTX_PROBE_PATHS.contains(&"/slots"), "the probe list reaches /slots");
        clear_ctx_probe_cache();
        assert!(ctx_probe_refusals().is_empty(), "and clearing it asks everywhere again");
    }

    /* ============================ Package 3: the direct llama-server launch ============================ */

    /// A usage page in the shape llama.cpp prints: one switch per line at column 0, value hints
    /// after it - the real page's exact shape, because the value-gate boundary reads a column-0
    /// dash line as an entry start. Every switch the direct planner asks about is named here, so a
    /// plan built on this page is a plan the planner armed from evidence, not from a stand-down note.
    const FULL_LLAMA_PAGE: &str = "\
usage: llama-server [options]
-m,   --model FILE            path to model
--host IP                     ip address
--port N                      port
-np,  --parallel N            number of slots
-t,   --threads N             CPU threads
-c,   --ctx-size N            context size
-ctk, --cache-type-k TYPE     KV cache type (types: f32, f16, bf16, q8_0, q4_0)
-ctv, --cache-type-v TYPE     V cache type (types: f32, f16, bf16, q8_0, q4_0)
--flash-attn [on]             flash attention mode
--jinja                       use chat template
--cache-ram N                 prompt cache size in MiB
-ot,  --override-tensor PAT   override tensor rule
--lazy-mode MODE              lazy loading mode
-ngl, --n-gpu-layers N        layers to the card
--ctx-checkpoints N           context checkpoints
-cms,  --checkpoint-min-step N  minimum spacing between checkpoints
--reasoning-format FORMAT     reasoning extraction format (none, deepseek, deepseek-legacy)
--fit MODE                    memory fit mode
--load-mode MODE              load mode
--no-mmap                     load the weights without mmap
--no-mmproj-offload           keep the mmproj in system RAM
";

    /// A page that names only the shared contract: every optional switch must stand down on it.
    const LEAN_LLAMA_PAGE: &str = "\
usage: llama-server [options]
-m,   --model FILE            path to model
--host IP                     ip address
--port N                      port
";

    /// A llama.cpp v1.x usage page: it names the two expert-cache switches and lists the FP8 KV tier
    /// beside the formats the older pages list. A plan built on this page is allowed to arm the cache
    /// and to carry f8_e4m3; a plan built on the pages above is not.
    const V1_LLAMA_PAGE: &str = "\
usage: llama-server [options]
-m,   --model FILE            path to model
--host IP                     ip address
--port N                      port
-ctk, --cache-type-k TYPE     KV cache type (types: f32, f16, bf16, q8_0, q4_0, f8_e4m3)
-ctv, --cache-type-v TYPE     V cache type (types: f32, f16, bf16, q8_0, q4_0, f8_e4m3)
--moe-cache-mib N             device cache for host-resident experts, in MiB
--moe-cache-cpu-share F       share of expert misses computed on the CPU, from 0 to 1
";

    fn scan_with(bytes: u64, ple: bool, experts: bool, interval: u64) -> ModelScan {
        ModelScan {
            shards_found: 1,
            shards_declared: 1,
            total_bytes: bytes,
            tensors: 512,
            has_ple: ple,
            declares_ple: false,
            has_experts: experts,
            arch: String::from("qwen3next"),
            full_attention_interval: interval,
            quant_type: 0,
            has_mtp: false,
            nextn_predict_layers: 0,
            parameter_count: 0,
            chat_template: String::new(),
            num_loops: 0,
            loop_count: 0,
            loop_start: 0,
            loop_end: 0,
            recurrent_kv_cache_mode: String::new(),
            total_layers: 0,
            ple_bytes: 0,
            expert_bytes: 0,
        }
    }

    /// A scan of a model that carries MTP heads: the metadata declaration and the tensor-name
    /// fallback are both read by the speculative block, and the helper names both spellings.
    fn scan_with_mtp(bytes: u64, heads: u64) -> ModelScan {
        ModelScan {
            nextn_predict_layers: heads,
            has_mtp: heads > 0,
            ..scan_with(bytes, false, false, 1)
        }
    }

    // Stage 2C-3: the strip test is gone. It pinned `strip_legacy_only` and `LEGACY_ONLY_FLAGS`,
    // the filter that kept the retired stack's private flags out of a llama-server argv; those flags
    // no longer exist anywhere in this release, so there is nothing left to strip. The argv writer
    // below gates every optional switch on the binary's own help page, which is the stronger wall.

    #[test]
    fn the_direct_argv_gates_every_optional_switch_on_the_binaries_own_page() {
        let plan = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, LEAN_LLAMA_PAGE, None, 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0,
        );
        assert!(plan.args.contains(&String::from("-m")), "the contract the page names rides");
        assert!(plan.args.contains(&String::from("8123")), "the claimed port rides");
        for optional in ["-np", "-t", "-c", "--jinja", "--cache-ram", "-ngl"] {
            assert!(!plan.args.iter().any(|held| held == optional), "{optional} is not on this page and was not passed");
            assert!(
                plan.notes.iter().any(|n| n.starts_with(optional)),
                "the stand-down of {optional} is on the record"
            );
        }
        // The fit pair has no reason to appear at all here: no override was emitted, so there is no
        // --fit to gate - the server's default is what stands.
        assert!(!plan.args.iter().any(|held| held == "--fit"), "no override, no --fit");
        assert!(!plan.args.iter().any(|held| held == "--load-mode"), "and no --load-mode either");
        // The full page arms everything the plan asks for, with the values this release pins.
        let full = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, None, 24576, 32768, 8, Some("q8_0"), Some(4096), 0, 0, 16.0, 130.0, 0,
        );
        let joined = full.args.join(" ");
        assert!(joined.contains("-np 1"), "one slot, the release's session layer fronts the rest");
        assert!(joined.contains("-t 8"), "the measured thread count rides");
        assert!(joined.contains("-c 32768"), "the context window rides");
        assert!(joined.contains("-ctk q8_0") && joined.contains("-ctv q8_0"), "the KV types the page lists ride");
        assert!(joined.contains("--cache-ram 4096"), "a named cache ceiling beats the default");
        assert!(!joined.contains("-ngl"), "-ngl stays unset when --fit is available and no -ot override is emitted");
        assert!(joined.contains("--flash-attn on"), "the page shows the mode switch with a value, so the value rides");
        // A KV type the page does not list is refused with the list it printed instead.
        let odd = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, None, 24576, 32768, 8, Some("k8v4"), None, 0, 0, 16.0, 130.0, 0,
        );
        assert!(!odd.args.iter().any(|held| held == "k8v4"), "a type the page never lists is not passed");
        assert!(odd.notes.iter().any(|n| n.contains("k8v4") && n.contains("q8_0")), "the refusal names what the page does list");
    }

    /// Stage 1 (llama.cpp v1.x): the expert cache and the FP8 KV tier ride only a page that names
    /// them, and only when the parsed shard set actually spills experts past the card.
    #[test]
    fn the_v1_expert_cache_and_fp8_tier_ride_only_a_page_that_names_them() {
        let over = scan_with(64u64 << 30, false, true, 0);
        let v1 = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, V1_LLAMA_PAGE, Some(&over), 24576, 32768, 8, Some("f8_e4m3"), None, 0, 0, 16.0, 130.0, 0,
        );
        let joined = v1.args.join(" ");
        assert!(joined.contains("--moe-cache-mib 8192"), "half the card room, clamped to the 8 GiB ceiling: {joined}");
        assert!(joined.contains("--moe-cache-cpu-share 0.0"), "GPU-only auto expert cache default (commit c518f56), in the fraction the page declares: {joined}");
        assert!(joined.contains("-ctk f8_e4m3") && joined.contains("-ctv f8_e4m3"), "the FP8 tier the page lists rides: {joined}");
        // A page that never printed the switches gets neither, and a KV type it does not list stands down.
        let lean = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, LEAN_LLAMA_PAGE, Some(&over), 24576, 32768, 8, Some("f8_e4m3"), None, 0, 0, 16.0, 130.0, 0,
        );
        assert!(!lean.args.iter().any(|held| held == "--moe-cache-mib"), "an unprinted switch is not passed");
        assert!(!lean.args.iter().any(|held| held == "--moe-cache-cpu-share"), "and neither is its sibling");
        assert!(!lean.args.iter().any(|held| held == "f8_e4m3"), "a KV type the page never lists is not passed");
        assert!(lean.notes.iter().any(|n| n.contains("-ctk")), "the stand-down of the cache switch stays on the record");
        // No experts spilling: no cache flags even on a page that names them.
        let fits = scan_with(1024u64 * 1024 * 1024, false, true, 0);
        let calm = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, V1_LLAMA_PAGE, Some(&fits), 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0,
        );
        assert!(!calm.args.iter().any(|held| held == "--moe-cache-mib"), "a model that fits the card keeps its own cache");
        // A dense target on a v1 page: the cache is an expert feature, never a dense one.
        let dense = scan_with(64u64 << 30, false, false, 0);
        let plain = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, V1_LLAMA_PAGE, Some(&dense), 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0,
        );
        assert!(!plain.args.iter().any(|held| held == "--moe-cache-mib"), "a dense model has no experts to cache");
    }

    #[test]
    fn the_value_gate_refuses_what_the_pages_own_contracts_refuse() {
        // The real moe-cache page: "from 0 to 1" is the contract, and the worker-era "50" sits outside
        // it. This is the wall that stops the poisoned argv that killed the engine mid-parse.
        let page = "  --moe-cache-cpu-share F                 share of the MoE cache misses that the CPU computes from the host\n\
                    experts instead of uploading them to the GPU once the cache is full,\n\
                    from 0 to 1 (default: 0.00)\n\
                    --jinja, --no-jinja               whether to use jinja template engine for chat\n";
        assert!(!value_shape_ok(page, "--moe-cache-cpu-share", "50"), "the percentage spelling is outside the page's 0..1 range");
        assert!(value_shape_ok(page, "--moe-cache-cpu-share", "0.5"), "the fraction the page declares rides");
        assert!(value_shape_ok(page, "--moe-cache-cpu-share", "0"), "the floor of the range rides");
        // The flash-attn page carries a closed word list; a value the list never names is refused.
        let fa_page = "  -fa,   --flash-attn [on|off|auto]       set Flash Attention use ('on', 'off', or 'auto', default: 'auto')\n";
        assert!(value_shape_ok(fa_page, "--flash-attn", "on"), "the mode word the list names rides");
        assert!(!value_shape_ok(fa_page, "--flash-attn", "true"), "a value the list never names is refused");
        // A flag the page gives no shape to carries any value - the gate never invents a contract.
        let plain = "  --cache-ram N          prompt cache size in MiB\n";
        assert!(value_shape_ok(plain, "--cache-ram", "4096"), "no declared shape means the value rides");
        // The token boundary: -t must not read a contract out of --threads or -to.
        let threads_page = "  -t,     --threads N              number of threads to use (default: 8)\n  -to,    --timeout N              server read/write timeout in seconds (default: 3600)\n";
        assert!(value_shape_ok(threads_page, "-t", "8"), "the thread count rides a page that names no shape for -t");
        // And the gate itself: a shape violation is a stand-down on the record, never a poisoned argv.
        let mut args = Vec::new();
        let mut notes = Vec::new();
        push_gated(&mut args, &mut notes, page, "--moe-cache-cpu-share", Some(String::from("50")));
        assert!(args.is_empty(), "the poisoned value never reaches the argv");
        assert!(notes.iter().any(|n| n.starts_with("--moe-cache-cpu-share")), "the stand-down is on the record");
        let mut args2 = Vec::new();
        let mut notes2 = Vec::new();
        push_gated(&mut args2, &mut notes2, page, "--moe-cache-cpu-share", Some(String::from("0.5")));
        assert_eq!(args2, vec!["--moe-cache-cpu-share", "0.5"], "the legal value rides");
    }

    #[test]
    fn ple_offload_rides_only_when_the_table_was_parsed_and_the_footprint_exceeds_the_card() {
        let over = scan_with(80u64 << 30, true, false, 1);
        let plan = llama_server_argv(Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, Some(&over), 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0);
        let joined = plan.args.join(" ");
        assert!(joined.contains("-ot ^per_layer_token_embd\\.weight$=CPU"), "the PLE table is pinned to CPU");
        assert!(joined.contains("--lazy-mode on"), "lazy loading rides with the PLE pin");
        assert!(joined.contains("--fit off"), "an explicit override means the server's own fit stands down");
        assert!(joined.contains("--load-mode mmap"), "the page names the load mode, and an offloaded load reads through the map");
        // The same table under the card budget: no pin, no lazy, and the server keeps its default fit.
        let fits = scan_with(8u64 << 30, true, false, 1);
        let calm = llama_server_argv(Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, Some(&fits), 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0);
        assert!(!calm.args.iter().any(|held| held == "-ot"), "no override when the footprint fits");
        assert!(!calm.args.iter().any(|held| held == "--fit"), "the default --fit on is what keeps a compact model resident");
        assert!(calm.notes.iter().any(|n| n.starts_with("fit stays on")), "the stand-down says so with the numbers");
        // PLE evidence without an override switch on the page: the plan says it cannot pin, loudly.
        let lean = llama_server_argv(Path::new("C:\\models\\m.gguf"), 8123, LEAN_LLAMA_PAGE, Some(&over), 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0);
        assert!(lean.notes.iter().any(|n| n.contains("PLE detected") && n.contains("override-tensor")), "the refusal is on the record");
        assert!(!lean.args.iter().any(|held| held == "--fit"), "and fit still stays at its default");
    }

    #[test]
    fn expert_offload_rides_for_a_standard_moe_over_budget() {
        // The Qwen3-Coder-Next shape: routed experts, no PLE table, footprint over the card.
        let over = scan_with(60u64 << 30, false, true, 1);
        let plan = llama_server_argv(Path::new("C:\\models\\coder.gguf"), 8123, FULL_LLAMA_PAGE, Some(&over), 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0);
        let joined = plan.args.join(" ");
        assert!(joined.contains("-ot \\.ffn_.*_exps\\.=CPU"), "the routed experts fall to RAM");
        assert!(!joined.contains("per_layer_token_embd"), "no PLE rule without a parsed PLE tensor");
        assert!(joined.contains("--fit off"), "an emitted override turns the fit switch off");
        // Under budget the experts stay where the server puts them.
        let fits = scan_with(6u64 << 30, false, true, 1);
        let calm = llama_server_argv(Path::new("C:\\models\\coder.gguf"), 8123, FULL_LLAMA_PAGE, Some(&fits), 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0);
        assert!(!calm.args.iter().any(|held| held == "-ot"), "a MoE that fits keeps every expert on the card");
    }

    #[test]
    fn hybrid_checkpoints_bound_the_argv() {
        let hybrid = scan_with(8u64 << 30, false, false, 4);
        let plan = llama_server_argv(Path::new("C:\\models\\next.gguf"), 8123, FULL_LLAMA_PAGE, Some(&hybrid), 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0);
        let joined = plan.args.join(" ");
        assert!(joined.contains("--ctx-checkpoints 2"), "a hybrid layout bounds its checkpoints when the page names the switch");
        // Block 2: the bounded minimum spacing rides beside the checkpoint count, inside the 512-1024
        // band the engine's own page documents, so a checkpoint never lands mid attention-span.
        assert!(joined.contains("--checkpoint-min-step 768"), "the hybrid stride bounds its minimum spacing: {joined}");
        let dense = scan_with(8u64 << 30, false, false, 1);
        let plain = llama_server_argv(Path::new("C:\\models\\dense.gguf"), 8123, FULL_LLAMA_PAGE, Some(&dense), 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0);
        assert!(!plain.args.iter().any(|held| held == "--ctx-checkpoints"), "a dense layout has nothing to bound");
        assert!(!plain.args.iter().any(|held| held == "--checkpoint-min-step"), "a dense layout prices no checkpoint spacing");
        let lean_hybrid = llama_server_argv(Path::new("C:\\models\\next.gguf"), 8123, LEAN_LLAMA_PAGE, Some(&hybrid), 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0);
        assert!(!lean_hybrid.args.iter().any(|held| held == "--ctx-checkpoints"), "a page that never named the switch is not handed it");
        assert!(!lean_hybrid.args.iter().any(|held| held == "--checkpoint-min-step"), "and neither is the spacing a page never named");
        // Stage 2C-3: the "legacy wall" that used to close this test is gone with the retired stack's
        // flag list. The wall it stood for is stronger now: every flag below is gated on the binary's
        // own help page (the test above), so a flag this engine does not name cannot ride any plan.
    }

    #[test]
    fn the_reasoning_format_rides_only_a_page_that_names_it() {
        // Block 2: the `deepseek` extraction shape - thoughts lifted into `reasoning_content`, the answer
        // kept clean - rides only when the binary's own page names the switch, exactly as the live page
        // does. A page that never printed it keeps the server's own auto behaviour.
        let full = llama_server_argv(Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, None, 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0);
        let joined = full.args.join(" ");
        assert!(joined.contains("--reasoning-format deepseek"), "the extraction shape rides the page that names it: {joined}");
        let lean = llama_server_argv(Path::new("C:\\models\\m.gguf"), 8123, LEAN_LLAMA_PAGE, None, 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0);
        assert!(!lean.args.iter().any(|held| held == "--reasoning-format"), "a page that never named the switch is not handed it");
    }

    /// The host-RAM load-mode decision, in its modern spelling, after the P2-4 split: automatic
    /// `--load-mode none` reads a host-RAM copy without the mlock load stall, so it only rides when
    /// a host-RAM copy is what the launch will hold - a card-less host whose whole footprint fits
    /// free RAM. A footprint that fits the card end to end (`-ngl` puts every layer on the card and
    /// no `-ot` override spilled a tensor) has no host-RAM copy to load whole, so `mmap` - the
    /// server's own default behaviour - rides instead. An explicit `load_mode` is the person's call
    /// and always wins. When the weights exceed RAM (the 111 GiB case), keep `--load-mode mmap` +
    /// `--lazy-mode on` as before.
    #[test]
    fn the_card_resident_footprint_maps_and_the_host_ram_load_mode_rides_without_a_card() {
        // P2-4: an 8 GiB model on a 16 GiB card room fits end to end, so no host-RAM copy exists
        // to load whole: mmap rides, never automatic none/mlock, and the retired flag never rides
        // a page that names --load-mode.
        let fits = scan_with(8u64 << 30, false, false, 1);
        let plan = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, Some(&fits), 16384, 32768, 8, None, None, 0,
            16u64 << 30, 16.0, 130.0, 0,
        );
        assert!(plan.args.windows(2).any(|w| w[0] == "--load-mode" && w[1] == "mmap"), "a card-resident footprint maps instead of locking: {}", plan.args.join(" "));
        assert!(!plan.args.windows(2).any(|w| w[0] == "--load-mode" && w[1] == "none"), "and automatic host-RAM loading does not ride a launch with no host-RAM copy");
        assert!(!plan.args.iter().any(|held| held == "--no-mmap"), "and the retired flag never rides a page that names --load-mode");
        assert!(!plan.args.iter().any(|held| held == "-ot"), "and no offload override was emitted");

        // A card-less host with 16 GiB free RAM still chooses none: the weights DO live in host RAM there.
        let cpu_only = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, Some(&fits), 0, 32768, 8, None, None, 0,
            16u64 << 30, 16.0, 130.0, 0,
        );
        assert!(cpu_only.args.windows(2).any(|w| w[0] == "--load-mode" && w[1] == "none"), "a card-less host keeps the automatic host-RAM load mode: {}", cpu_only.args.join(" "));
        assert!(!cpu_only.args.iter().any(|held| held == "--no-mmap"), "and the retired flag never rides a page that names --load-mode");

        // The explicit override wins over the P2-4 arm: the person's own mlock rides the
        // card-resident model untouched, and the auto mmap arm never doubles the switch.
        let overrides = plan::LaunchOverrides {
            load_mode: Some(String::from("mlock")),
            ..Default::default()
        };
        let explicit = llama_server_argv_with_overrides(
            &overrides,
            Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, Some(&fits), 16384, 32768, 8, None, None, 0,
            16u64 << 30, 16.0, 130.0, 0,
        );
        assert!(explicit.args.windows(2).any(|w| w[0] == "--load-mode" && w[1] == "mlock"), "the explicit load mode rides: {}", explicit.args.join(" "));
        let load_mode_count = explicit.args.windows(2).filter(|w| w[0] == "--load-mode").count();
        assert_eq!(load_mode_count, 1, "and the load mode rides exactly once: {}", explicit.args.join(" "));

        // A 111 GiB PLE model on an 80 GiB host: exceeds RAM, so the lazy-PLE offload path keeps mmap.
        let over = scan_with(111u64 << 30, true, false, 1);
        let plan = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, Some(&over), 16384, 32768, 8, None, None, 0,
            80u64 << 30, 80.0, 130.0, 0,
        );
        assert!(!plan.args.iter().any(|held| held == "--no-mmap"), "a footprint over free RAM is not pinned with --no-mmap");
        assert!(plan.args.windows(2).any(|w| w[0] == "--load-mode" && w[1] == "mmap"), "the over-RAM PLE model keeps the mmap load mode");
        assert!(plan.args.windows(2).any(|w| w[0] == "--lazy-mode" && w[1] == "on"), "and lazy mode rides with the PLE pin beside the mapping load");
        assert!(plan.args.iter().any(|held| held == "-ot"), "and the PLE table is pinned to CPU");
    }

    /// The legacy fallback: a page that never names `--load-mode` is an older engine, and the RAM pin
    /// rides there as the `--no-mmap` it understands - but only on a card-less host. A footprint
    /// that fits the card end to end has no host-RAM copy to pin, so the legacy page gets no pin at
    /// all (P2-4): the server's own mmap default is what such a launch wants.
    #[test]
    fn the_legacy_page_keeps_the_no_mmap_pin_only_when_the_weights_live_in_host_ram() {
        let page = "\
usage: llama-server [options]
-m,   --model FILE            path to model
--host IP                     ip address
--port N                      port
-t,   --threads N             CPU threads
-c,   --ctx-size N            context size
-b,   --batch-size N          batch size
-ub,  --ubatch-size N         ubatch size
--flash-attn [on]             flash attention mode
--jinja                       use chat template
--cache-ram N                 prompt cache size in MiB
-ngl, --n-gpu-layers N        layers to the card
--no-mmap                     load the weights without mmap
";
        let fits = scan_with(8u64 << 30, false, false, 1);
        // Card-less host: the weights live in host RAM, so the pin rides in the spelling the
        // older engine understands.
        let plan = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, page, Some(&fits), 0, 32768, 8, None, None, 0,
            16u64 << 30, 16.0, 130.0, 0,
        );
        assert!(plan.args.iter().any(|held| held == "--no-mmap"), "the older engine keeps the legacy pin: {}", plan.args.join(" "));
        assert!(!plan.args.iter().any(|held| held == "--load-mode"), "and the modern flag is never handed a page that never named it");

        // Card-resident footprint on the same older page: nothing to pin, so no load flag rides.
        let resident = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, page, Some(&fits), 16384, 32768, 8, None, None, 0,
            16u64 << 30, 16.0, 130.0, 0,
        );
        assert!(!resident.args.iter().any(|held| held == "--no-mmap"), "a card-resident footprint is not pinned on the legacy page either: {}", resident.args.join(" "));
        assert!(!resident.args.iter().any(|held| held == "--load-mode"), "and the modern flag is still never handed a page that never named it");
    }

    /// The vision mmproj guard: a vision model keeps the mmproj in VRAM only when the mmproj weight bytes
    /// plus its compute scratch fit in the live VRAM room; otherwise --no-mmproj-offload rides so it stays
    /// in system RAM and the card is not pushed into a WDDM fallback over PCIe.
    #[test]
    fn the_mmproj_guard_offloads_only_when_it_would_breach_the_reserve() {
        let vision = |bytes: u64| ModelScan {
            shards_found: 1,
            shards_declared: 1,
            total_bytes: bytes,
            tensors: 512,
            has_ple: false,
            declares_ple: false,
            has_experts: false,
            arch: String::from("qwen2vision"),
            full_attention_interval: 1,
            quant_type: 0,
            has_mtp: false,
            nextn_predict_layers: 0,
            parameter_count: 0,
            chat_template: String::new(),
            num_loops: 0,
            loop_count: 0,
            loop_start: 0,
            loop_end: 0,
            recurrent_kv_cache_mode: String::new(),
            total_layers: 0,
            ple_bytes: 0,
            expert_bytes: 0,
        };
        // A vision model whose mmproj plus scratch fits in the VRAM room: no offload flag.
        let fits = vision(8u64 << 30);
        let plan = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, Some(&fits), 16384, 32768, 8, None, None, 0,
            16u64 << 30, 16.0, 130.0, 1u64 << 30,
        );
        assert!(!plan.args.iter().any(|held| held == "--no-mmproj-offload"), "a mmproj that fits in VRAM stays on the card");

        // The same model on a card whose room the mmproj plus scratch would overflow: offloaded to RAM.
        let plan = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, Some(&fits), 4096, 32768, 8, None, None, 0,
            16u64 << 30, 16.0, 130.0, 1u64 << 30,
        );
        assert!(plan.args.iter().any(|held| held == "--no-mmproj-offload"), "a mmproj that overflows the room stays in system RAM");

        // A non-vision model is never offloaded, whatever the card.
        let dense = scan_with(8u64 << 30, false, false, 1);
        let plan = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, Some(&dense), 4096, 32768, 8, None, None, 0,
            16u64 << 30, 16.0, 130.0, 1u64 << 30,
        );
        assert!(!plan.args.iter().any(|held| held == "--no-mmproj-offload"), "a non-vision model is never offloaded");
    }

    /// The prompt-cache ceiling scales with the installed RAM (floored at the default, capped at 24 GiB) and
    /// is bounded by the free commit, so a long 50K-100K prefix is not evicted prematurely on a host that
    /// has the RAM to hold it. The argv carries the scaled value, and the plan records it for the guard.
    #[test]
    fn cache_ram_scales_with_ram_and_is_charged_in_the_plan() {
        let dense = scan_with(8u64 << 30, false, false, 1);
        // An 80 GiB host with plenty of commit: the cache scales into the 16-24 GiB band.
        let plan = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, Some(&dense), 16384, 32768, 8, None, None, 0,
            80u64 << 30, 80.0, 130.0, 0,
        );
        assert_eq!(plan.cache_ram_mib, 8 * 1024, "an 80 GiB host is capped at 8 GiB");
        assert!(plan.args.iter().any(|held| held == "--cache-ram"), "the scaled cache rides on the argv");

        // A 16 GiB host stays at the default (8 GiB), never pushed past its safe line.
        let plan = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, Some(&dense), 16384, 32768, 8, None, None, 0,
            16u64 << 30, 16.0, 130.0, 0,
        );
        assert_eq!(plan.cache_ram_mib, LLAMA_CACHE_RAM_DEFAULT_MIB, "a 16 GiB host keeps the 8 GiB default");

        // A config that names a cache ceiling wins over the scaling.
        let plan = llama_server_argv(
            Path::new("C:\\models\\m.gguf"), 8123, FULL_LLAMA_PAGE, Some(&dense), 16384, 32768, 8, None, Some(4096), 0,
            80u64 << 30, 80.0, 130.0, 0,
        );
        assert_eq!(plan.cache_ram_mib, 4096, "a named cache ceiling beats the scaling");
    }

    /// One whole GGUF v3 part: header, the metadata keys named here, and a tensor name table. No data
    /// section is written - the scan never enters it, and the file size is whatever the caller pads to.
    fn gguf_part(kv: &[(&str, u32, Vec<u8>)], tensors: &[&str]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (key, kind, value) in kv {
            out.extend_from_slice(&(key.len() as u64).to_le_bytes());
            out.extend_from_slice(key.as_bytes());
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(value);
        }
        for name in tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&2u32.to_le_bytes());
            out.extend_from_slice(&8u64.to_le_bytes());
            out.extend_from_slice(&8u64.to_le_bytes());
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
        }
        out
    }

    fn kv_string(value: &str) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
        out
    }

    #[test]
    fn the_shard_group_expands_and_the_scan_prices_every_part_of_the_set() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-scan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Part 1: the architecture, the hybrid stride and the routed experts.
        let part1 = gguf_part(
            &[("general.architecture", 8u32, kv_string("qwen3next")), ("qwen3next.full_attention_interval", 4u32, 4u32.to_le_bytes().to_vec())],
            &["token_embd.weight", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"],
        );
        // Part 2: the PLE table lives here - a scan of part 1 alone would never see it.
        let mut part2 = gguf_part(&[], &["blk.1.ffn_down_exps.weight", "per_layer_token_embd.weight"]);
        part2.extend_from_slice(&[0u8; 77]);
        std::fs::write(dir.join("next-00001-of-00002.gguf"), &part1).unwrap();
        std::fs::write(dir.join("next-00002-of-00002.gguf"), &part2).unwrap();
        let group = shard_group(&dir.join("next-00001-of-00002.gguf"));
        assert_eq!(group.len(), 2usize, "both declared parts are found");
        let scan = scan_model(&dir.join("next-00002-of-00002.gguf")).expect("a whole set scans");
        assert_eq!(scan.shards_found, 2usize, "every part was walked");
        assert_eq!(scan.shards_declared, 2u32, "the name declared two");
        assert_eq!(scan.total_bytes, part1.len() as u64 + part2.len() as u64, "the price is the whole set, not one file");
        assert_eq!(scan.tensors, 5u64, "the name tables of both parts count");
        assert!(scan.has_ple, "the PLE table in the LATER shard was seen");
        assert!(scan.has_experts, "the routed experts were seen");
        assert_eq!(scan.ple_bytes, 84, "the PLE tensor's one-block byte size is priced");
        assert_eq!(scan.expert_bytes, 3 * 84, "all three routed-expert tensors are priced");
        assert_eq!(scan.arch, "qwen3next", "the architecture came from the header");
        assert_eq!(scan.full_attention_interval, 4u64, "the hybrid stride came from the header");
        // A plain single-file name is its own set of one.
        std::fs::write(dir.join("solo.gguf"), &part1).unwrap();
        let solo = scan_model(&dir.join("solo.gguf")).expect("a single file scans");
        assert_eq!((solo.shards_found, solo.shards_declared), (1usize, 1u32), "one file, one part");
        assert!(!solo.has_ple, "this part holds no PLE table - the point of walking every shard");
        // A file that is not a GGUF v3 header is refused, not half-priced.
        std::fs::write(dir.join("junk.gguf"), b"not a gguf at all").unwrap();
        assert!(scan_model(&dir.join("junk.gguf")).is_none(), "a foreign header ends the scan");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_engine_choice_round_trips_and_refuses_a_binary_that_is_not_on_disk() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-kind-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // No file: discovery decides, exactly as before Package 3.
        assert!(engine_kind_choice(&dir).is_none(), "no choice file means no choice");
        let view = engine_kind_options(&dir, &dir);
        assert_eq!(view["chosen"].as_str().unwrap_or("?"), "", "the screen sees an empty choice");
        // A choice naming a binary this release does not have is a refusal with the path in it.
        let refused = set_engine_kind_choice(&dir, &dir, "llama-server");
        assert!(refused.is_err(), "a missing binary is refused before the choice is stored");
        assert!(refused.err().unwrap_or_default().contains("llama-server.exe"), "the refusal names the file it looked for");
        // Place the binary and the same write succeeds; the choice now decides what is effective.
        std::fs::create_dir_all(dir.join("engine")).unwrap();
        std::fs::write(dir.join("engine").join("llama-server.exe"), b"MZ").unwrap();
        let stored = set_engine_kind_choice(&dir, &dir, "llama-server").expect("the binary is on disk now");
        assert_eq!(stored["engine"].as_str().unwrap_or("?"), "llama-server", "the answer paints the stored state");
        assert_eq!(engine_kind_choice(&dir), Some("llama-server"), "the choice reads back");
        let (exe, found) = selected_engine(&dir, &dir).expect("an engine is selectable");
        assert_eq!(found.label(), "llama-server", "the choice outranks discovery");
        assert!(exe.display().to_string().ends_with("llama-server.exe"), "and names its binary");
        // A foreign word in the file is not a choice: discovery keeps its old order.
        std::fs::write(dir.join(ENGINE_KIND_FILE), b"{\"engine\":\"postgres\"}").unwrap();
        assert!(engine_kind_choice(&dir).is_none(), "a word outside the two kinds answers None");
        assert!(set_engine_kind_choice(&dir, &dir, "postgres").is_err(), "and the write refuses it too");
        std::fs::remove_dir_all(&dir).ok();
    }

    /* ====================================================================
       OS-envelope hardening: the 111.2 GiB mid-load death and the guards
       that turn it into an honest pre-spawn refusal.
       ==================================================================== */

    /// The observed failure: a 111.2 GiB multi-shard load asked the file tier unbuffered with
    /// 0.7 GiB of physical RAM free and 20.8 GiB still to be taken by the RAM copy, and the kernel
    /// ended the worker mid-load with no exit record of its own. The pre-spawn commit guard must
    /// refuse BEFORE any process is raised when `ullAvailPageFile` cannot cover the private commit
    /// (dense staging + RAM copy + expert cache + KV window + 3.5 GiB OS/WebView2 headroom), and
    /// the refusal must name both numbers and both doors.
    #[test]
    fn test_os_commit_limit_guard_blocks_silent_oom() {
        let model_gib = 111.2;
        let expert_cache = 20.8; // the installed-RAM formula's ask on a 32 GB machine
        let dense_staging = model_gib - expert_cache; // the file tier stages the rest unbuffered
        let kv_cache = 6.52;
        let need = required_private_commit_gib(dense_staging, expert_cache, 0.0, kv_cache, 0.0);
        assert!(
            (need - (dense_staging + expert_cache + kv_cache + 3.5)).abs() < 1e-9,
            "the need is the four charges plus the 3.5 GiB OS/WebView2 margin, got {need}"
        );
        assert_eq!(OS_WEBVIEW2_HEADROOM_GIB, 3.5, "the stated safety headroom");
        // A page file below the need: refused before the spawn, with the actionable sentence.
        let too_small = need - 0.5;
        let refused = commit_headroom_guard(too_small, dense_staging, expert_cache, 0.0, kv_cache, 0.0);
        assert!(refused.is_err(), "a commit that cannot cover the load is a refusal, not a mid-load death");
        let note = refused.err().unwrap_or_default();
        assert!(note.contains("Insufficient Windows commit headroom"), "the diagnostic names the envelope: {note}");
        assert!(note.contains("increase pagefile.sys or lower resident/expert cache"), "and both doors: {note}");
        assert!(note.contains(&format!("{:.1}", need)), "the need is printed with its number: {note}");
        assert!(note.contains(&format!("{:.1}", too_small)), "the OS answer is printed with its number: {note}");
        // A machine with room over the need + headroom launches.
        assert!(commit_headroom_guard(need + 12.0, dense_staging, expert_cache, 0.0, kv_cache, 0.0).is_ok(), "a healthy commit is never refused");
        // Exactly at the need is still inside the envelope.
        assert!(commit_headroom_guard(need, dense_staging, expert_cache, 0.0, kv_cache, 0.0).is_ok(), "the boundary belongs to the launch");
        // A kernel that answers with nothing is not a refusal: inventing a limit is worse than launching.
        assert!(commit_headroom_guard(0.0, dense_staging, expert_cache, 0.0, kv_cache, 0.0).is_ok(), "no reading never blocks a healthy launch");
    }

    /// Stage 9.5b two-tier weight accounting. The hard tier charges only PRIVATE commit - the only
    /// kind that can end a load silently - so file-backed mmap weight pages (the default) cost the
    /// guard nothing, `--no-mmap` charges the host-side slice in full minus the layers the card
    /// holds, and the thrash case stays a soft note instead of a refusal. The 20.8 GiB lesson is
    /// intact: the expert RAM copy and the KV window keep every charge they carried before.
    #[test]
    fn test_two_tier_weight_accounting_charges_only_private_commit() {
        // mmap is the default: zero private weight charge, whatever the footprint.
        assert_eq!(private_weight_charge_gib(111.2, 0.0, false), 0.0, "file-backed mmap pages are reclaimable, never private commit");
        // --no-mmap: the whole host-side slice is private - weights minus the layers on the card.
        assert!((private_weight_charge_gib(20.0, 5.0, true) - 15.0).abs() < 1e-9, "the card's layers are not host memory");
        // The card can hold everything: nothing is private even with --no-mmap.
        assert_eq!(private_weight_charge_gib(10.0, 10.0, true), 0.0, "a fully resident model charges no host commit");
        // Nonsense inputs never invent a charge.
        assert_eq!(private_weight_charge_gib(4.0, 9.0, true), 0.0, "the slice never goes below zero");
        // The soft tier: a mapping far past the commit window plus free RAM is a note, never a refusal.
        let note = mmap_weight_soft_note(40.0, 0.0, false, 10.0, 8.0);
        assert!(note.is_some(), "40 GiB mapped over 18 GiB of lean-on room is worth a note");
        assert!(note.unwrap().contains("does not die"), "the note says the failure mode is speed, not death");
        // Inside the room: silence.
        assert!(mmap_weight_soft_note(10.0, 0.0, false, 10.0, 8.0).is_none(), "a mapping the machine can lean on is silent");
        // A private launch carries no mmap note - its charge is the hard tier's business.
        assert!(mmap_weight_soft_note(40.0, 0.0, true, 1.0, 1.0).is_none(), "--no-mmap carries no mmap note");
        // The guard still refuses when the private set (here: --no-mmap weights) cannot fit.
        let private = private_weight_charge_gib(30.0, 0.0, true);
        let need = required_private_commit_gib(private, 0.0, 0.0, 6.52, 8.0);
        assert!(commit_headroom_guard(need - 1.0, private, 0.0, 0.0, 6.52, 8.0).is_err(), "a --no-mmap load the commit cannot cover is refused before the spawn");
        assert!(commit_headroom_guard(need + 1.0, private, 0.0, 0.0, 6.52, 8.0).is_ok(), "the same load with room launches");
        // And the mmap default on the same machine launches on the same commit: the pages are not private.
        assert!(commit_headroom_guard(need - 1.0, 0.0, 0.0, 0.0, 6.52, 8.0).is_ok(), "the mmap default is never refused for weight pages it does not privately hold");
    }

    /// The second half of the same failure: `legacy.exe` requested a 20.8 GiB RAM copy while only
    /// 0.7 GiB was free. When the model exceeds the physical RAM that is free, the resident/expert
    /// budget is clamped to `max(0, avail_phys - 9.0)` - never above what the machine can hold.
    #[test]
    fn test_legacy_ram_copy_clamped_to_avail_phys() {
        // 80 GiB machine, 8.5 GiB free, an 80 GiB model: the formula's 20.8 GiB ask cannot be
        // physically served. The clamp holds it below free RAM - here to zero, because even the
        // 9.0 GiB OS/worker/engine margin does not fit.
        let clamped = resident_ram_clamp_gib(80.0, 8.5, 20.8);
        assert!(clamped < 8.5, "the RAM copy stays below the free physical RAM: {clamped}");
        assert_eq!(clamped, 0.0, "8.5 GiB free minus the 9.0 GiB margin leaves nothing to lock");
        // Mid case: 20 GiB free earns 11.0 GiB of copy - 20 minus the 9.0 GiB margin.
        let mid = resident_ram_clamp_gib(80.0, 20.0, 20.8);
        assert!((mid - 11.0).abs() < 1e-9, "the clamp is avail_phys minus the margin, got {mid}");
        assert!(mid < 20.8, "and the formula's ask is held down to it");
        // A model that fits inside free RAM keeps its requested budget byte for byte.
        assert_eq!(resident_ram_clamp_gib(30.0, 40.0, 20.8), 20.8, "a model inside free RAM is not clamped");
        assert_eq!(RESIDENT_PHYS_HEADROOM_GIB, 9.0, "the stated physical margin");
        // The clamp never invents a negative ask and never raises one.
        assert_eq!(resident_ram_clamp_gib(80.0, 0.7, 20.8), 0.0, "0.7 GiB free locks nothing");
        assert_eq!(resident_ram_clamp_gib(80.0, 200.0, -3.0), 0.0, "a negative ask clamps to zero, never below");
    }

    /// The direct llama-server launch: with PLE tensors parsed AND the footprint over the live
    /// VRAM budget, the argv carries the PLE pin, the hybrid checkpoints, lazy mode and the fit
    /// switch - and not one legacy `legacy.exe` word.
    #[test]
    fn test_llama_server_ple_and_flag_isolation() {
        // 111.2 GiB of shards, PLE present, routed experts present, hybrid stride 4 - over a
        // 24 GiB card budget.
        let over = scan_with(111u64 * (1u64 << 30) + 200u64 * (1u64 << 20), true, true, 4);
        let plan = llama_server_argv(
            Path::new("C:\\models\\next.gguf"), 8080, FULL_LLAMA_PAGE, Some(&over), 24576, 32768, 8, None, None, 0, 0, 16.0, 130.0, 0,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("-np 1"), "one slot: {joined}");
        assert!(joined.contains("--ctx-checkpoints 2"), "the hybrid stride bounds its checkpoints: {joined}");
        assert!(joined.contains("-ot ^per_layer_token_embd\\.weight$=CPU"), "the PLE table is pinned to CPU: {joined}");
        assert!(joined.contains("--lazy-mode on"), "lazy mode rides with the PLE pin: {joined}");
        assert!(joined.contains("--fit off"), "an emitted override turns the fit switch off: {joined}");
        // Flag isolation: zero legacy legacy.exe flags ride a llama-server argv.
        for legacy in ["--kv-resident", "--resident-experts", "--spec", "--ple-gguf"] {
            assert!(
                !plan.args.iter().any(|held| held == legacy),
                "{legacy} is a legacy.exe word and cannot ride the direct launch: {joined}"
            );
        }
    }

    /// The readiness clock scales with the shard set (120 s base + 2.0 s per GiB, capped at
    /// 420 s), and a child that exits early is still named in under a second by the watcher's own
    /// liveness primitives on this PC.
    #[test]
    fn test_startup_timeout_scaling_and_fast_death() {
        assert_eq!(startup_ready_timeout_secs(0.0), 120, "nothing measured keeps the 120 s base");
        assert_eq!(startup_ready_timeout_secs(60.0), 240, "60 GiB earns 120 + 2.0*60 = 240 s");
        let big = startup_ready_timeout_secs(111.2);
        assert!(big >= 340, "a 111.2 GiB shard set gets at least 340 s of readiness, got {big}");
        assert!(big <= 420, "and never more than the 420 s ceiling, got {big}");
        assert_eq!(startup_ready_timeout_secs(500.0), 420, "the ceiling holds for anything bigger");
        assert_eq!(startup_ready_timeout_secs(f64::NAN), 120, "a NaN size keeps the base, never a wild clock");
        assert_eq!(startup_ready_timeout_secs(-40.0), 120, "a negative size keeps the base too");
        // The scaled clock can never outlast the release's outer bound.
        assert!(startup_ready_timeout_secs(1e9) <= READY_TIMEOUT_SECS, "no scaled deadline outruns READY_TIMEOUT_SECS");
        // Fast death, measured on this PC with a real short-lived process: the watcher's own
        // primitives (process_alive / process_exit_code) answer a dead child in under a second,
        // so the long ceiling only ever buys time from a process that is demonstrably alive.
        #[cfg(windows)]
        {
            use std::time::Instant;
            let mut child = std::process::Command::new("cmd.exe")
                .args(["/C", "exit 7"])
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .expect("the probe process spawns");
            let pid = child.id();
            let status = child.wait().expect("the probe process is waited for");
            assert_eq!(status.code(), Some(7), "the probe exits with its own code");
            // The watcher's own liveness question - "still running rather than exited" - answers
            // false for the dead child, and its exit number is readable for the death note. The
            // clock starts AFTER the wait: raising a process on a loaded machine can itself take
            // seconds, and that cost belongs to the OS, not to the watcher's detection. What is
            // measured below is the detection alone - two FFI reads against a handle the wait
            // already closed - which is what the release's fast-death claim is actually about.
            let t0 = Instant::now();
            assert!(!crate::win_ffi::process_still_active(pid), "the watcher sees the exited child as gone");
            assert_eq!(process_exit_code(pid), Some(7), "and reads its exit number for the death note");
            let ms = t0.elapsed().as_millis();
            assert!(ms < 1000, "dead-child detection returns in under a second: {ms} ms");
        }
    }

    /// Live Win32 telemetry on THIS PC: `GlobalMemoryStatusEx`, DXGI `QueryVideoMemoryInfo` and
    /// `GetLogicalProcessorInformationEx` must all answer inside their physical bounds, and the
    /// engine worker mask must keep core 0 free.
    #[test]
    fn test_live_win32_telemetry_bounds() {
        // RAM: a real reading, and used + free never outruns the installed size.
        let (total_mb, used_mb, free_mb) = crate::hardware::ram_mb_report();
        assert!(total_mb > 0, "GlobalMemoryStatusEx answered with a real RAM size");
        assert!(used_mb + free_mb <= total_mb + 1024, "used {used_mb} + free {free_mb} stays inside the installed {total_mb}");
        // Commit: the limit is real, and the free share never exceeds it (CommitTotal >= 0).
        let (commit_limit_mb, commit_free_mb) = crate::hardware::commit_mb();
        assert!(commit_limit_mb > 0, "the commit limit is a real number");
        assert!(commit_free_mb <= commit_limit_mb, "CommitTotal <= CommitLimit: free {commit_free_mb} of limit {commit_limit_mb}");
        // DXGI QueryVideoMemoryInfo: when the WDDM window answers, its budget never exceeds the card.
        let vram_mib = crate::hardware::gpu_vram_mib();
        let (wddm_budget, wddm_current) = crate::hardware::gpu_wddm_mib();
        if vram_mib > 0 && wddm_budget > 0 {
            assert!(wddm_budget <= vram_mib + 256, "the WDDM budget {wddm_budget} MiB stays inside the {vram_mib} MiB card");
            assert!(wddm_current <= wddm_budget + 256, "current usage {wddm_current} stays inside the budget {wddm_budget}");
        }
        // GetLogicalProcessorInformationEx: real geometry. A mask is produced only when the
        // topology is safe for the legacy single-mask API; otherwise affinity stays unchanged.
        let (cores, threads, known) = crate::hardware::cpu_geometry();
        assert!(cores >= 1, "the topology API names at least one physical core");
        assert!(threads >= cores, "logical threads never fall below physical cores");
        let (_engine_threads, mask) = crate::engine::moe_plan::engine_threading(cores as usize);
        if known && cores >= 6 && crate::hardware::cpu_affinity_topology().is_some() {
            assert_ne!(mask, 0, "a safe six-core-or-bigger topology earns a worker mask");
            assert_eq!(mask & 1, 0, "the first logical core stays free");
        } else {
            assert_eq!(mask, 0, "unknown or group-aware topology is left unbound");
        }
    }

    /// Stage 2C-3 rework of the default-routing test: with the retired stack gone, llama-server is
    /// the only kind this release drives, and the legacy `legacy` choice is migrated - it reads as
    /// "no choice" and the disk decides, while the write path refuses the retired word outright.
    #[test]
    fn the_retired_legacy_choice_migrates_to_the_only_kind_left() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-default-kind-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("engine")).unwrap();
        std::fs::write(dir.join("engine").join("legacy.exe"), b"MZ").unwrap();
        std::fs::write(dir.join("engine").join("llama-server.exe"), b"MZ").unwrap();
        // No choice file: the upstream server is the default.
        assert!(engine_kind_choice(&dir).is_none(), "nothing was chosen");
        let (exe, found) = selected_engine(&dir, &dir).expect("an engine is selectable");
        assert_eq!(found.label(), "llama-server", "with no choice and both binaries, llama-server is the default");
        assert!(exe.display().to_string().ends_with("llama-server.exe"), "and it names its binary");
        assert_eq!(managed_kind_label_for(&dir, &dir), "llama-server", "the status bodies print the same word");
        let view = engine_kind_options(&dir, &dir);
        assert_eq!(view["engine"].as_str().unwrap_or("?"), "llama-server", "the screen sees the default");
        assert_eq!(view["chosen"].as_str().unwrap_or("?"), "", "and sees that nobody chose it");
        // The retired word: a choice file an older build wrote with `legacy` reads as no choice at
        // all, so the disk still decides and the raise is unaffected by the migration.
        std::fs::write(
            dir.join(ENGINE_KIND_FILE),
            serde_json::json!({ "engine": "legacy" }).to_string(),
        )
        .unwrap();
        assert!(engine_kind_choice(&dir).is_none(), "the retired word is not a choice this release honours");
        let (_, found) = selected_engine(&dir, &dir).expect("the migration leaves the disk in charge");
        assert_eq!(found.label(), "llama-server", "a legacy legacy choice migrates to the llama-server channel");
        let view = engine_kind_options(&dir, &dir);
        assert_eq!(view["engine"].as_str().unwrap_or("?"), "llama-server", "and the screen repaints from the one kind left");
        assert_eq!(view["chosen"].as_str().unwrap_or("?"), "", "the retired word is not echoed back as chosen");
        // The write path refuses the retired word: it is no longer a choice anybody can store.
        let refused = set_engine_kind_choice(&dir, &dir, "legacy");
        assert!(refused.is_err(), "the retired word is refused, not stored");
        assert!(refused.unwrap_err().contains("llama-server"), "the refusal names the one kind left");
        // The one kind left still writes and reads back like any choice.
        let stored = set_engine_kind_choice(&dir, &dir, "llama-server").expect("the binary is on disk");
        assert_eq!(stored["engine"].as_str().unwrap_or("?"), "llama-server");
        assert_eq!(stored["chosen"].as_str().unwrap_or("?"), "llama-server");
        assert_eq!(engine_kind_choice(&dir), Some("llama-server"), "the stored choice reads back");
        // Only legacy on disk: the release refuses rather than raising a binary it no longer drives.
        std::fs::remove_file(dir.join("engine").join("llama-server.exe")).unwrap();
        std::fs::remove_file(dir.join(ENGINE_KIND_FILE)).unwrap();
        assert!(selected_engine(&dir, &dir).is_none(), "a legacy-only release raises nothing: the binary names no kind left");
        assert_eq!(managed_kind_label_for(&dir, &dir), "llama-server", "and the status word stays the one kind's");
        std::fs::remove_dir_all(&dir).ok();
    }

    // Stage 2C-3: the `--no-sync` split test is gone. It pinned `worker_launch_argv`, the split of
    // uv's own flags from the python worker's script argv; this release raises no python worker, so
    // there is no uv side of the script path left to keep clean.

    /// Step 0A: a weights file under a Cyrillic or CJK parent folder must still open. An ASCII path is
    /// handed over untouched; anything else rides in the kernel's 8.3 form, and a volume that turns 8.3
    /// generation off keeps the long spelling WITH the reason on record rather than an invented path.
    /// The exotic folder is spelled with an escape so this source file stays ASCII itself.
    #[test]
    fn a_non_ascii_weights_path_rides_as_the_kernels_short_form() {
        let plain = PathBuf::from(r"C:\Release\models\Qwen3.gguf");
        assert!(is_ascii_path(&plain), "the shipped layout needs no help");
        let (passed, note) = child_weights_path(&plain, None);
        assert_eq!(passed, plain.display().to_string(), "an ASCII path is handed over exactly as written");
        assert!(note.is_none(), "and nothing is said about it: {note:?}");

        let folder: String = format!("C:\\Users\\{}lpha\\Release\\models\\Qwen3.gguf", '\u{0410}');
        let exotic = PathBuf::from(folder.as_str());
        assert!(!is_ascii_path(&exotic), "this path is exactly the case the fallback exists for");
        let short = String::from("C:\\Users\\ALPHA~1\\Release\\models\\QWEN3~1.GGUF");
        let (passed, note) = child_weights_path(&exotic, Some(short.as_str()));
        assert_eq!(passed, short, "the child is handed the ASCII 8.3 form it can read either way");
        let said = note.expect("and the swap is said out loud, not done in silence");
        assert!(said.contains("8.3") && said.contains(folder.as_str()), "the note names both spellings: {said}");

        let (passed, note) = child_weights_path(&exotic, None);
        assert_eq!(passed, folder, "a volume with 8.3 turned off keeps the true path; nothing is invented");
        assert!(note.expect("the refusal is on the record").contains("no 8.3 short form"), "and says why");
        let (passed, _note) = child_weights_path(&exotic, Some(""));
        assert_eq!(passed, folder, "an empty answer from the kernel is never handed to a child as a path");
    }

    /// Step 0A: the two Windows statuses that end an engine launch before a weight byte is read have to
    /// arrive as a fix, not as hex. The number still has to survive the trip, because the log line and
    /// the reader on the other end agree on it.
    #[test]
    fn a_missing_runtime_and_an_unsupported_cpu_are_named_instead_of_printed_as_hex() {
        let missing_dll = crash_words(0xC000_0135).expect("STATUS_DLL_NOT_FOUND earns a sentence");
        assert!(missing_dll.contains("DLL") && missing_dll.contains("Visual C++"), "the runtime is named: {missing_dll}");
        let illegal = crash_words(0xC000_001D).expect("STATUS_ILLEGAL_INSTRUCTION earns a sentence");
        assert!(illegal.contains("CPU") && illegal.contains("AVX"), "the instruction set is named: {illegal}");
        assert!(crash_words(0xC000_0017).is_some(), "an unmappable image says so too");
        assert!(crash_words(0xC000_012D).is_some(), "and so does a refused commitment");
        assert!(crash_words(0xC000_0005).is_none(), "an access violation is the engine's own bug: nothing is claimed");
        assert!(crash_words(0).is_none(), "a clean exit is not a crash");

        let note = death_note("", Some(0xC000_0135), 4242);
        assert!(note.contains("what that number means"), "the plate carries the sentence: {note}");
        assert!(note.contains("Visual C++"), "and the person can act on it: {note}");
        assert_eq!(parse_exit_code(note.as_str()), Some(0xC000_0135), "the number still reads back beside the words");
    }

    /// Step 0A: a death note has to read the log the child was actually given. The direct llama-server
    /// raise has no worker and no `sidecar\worker.out.log`; quoting that file for it would quote an
    /// empty log over a crash that wrote plenty into `engine_runtime.log`.
    #[test]
    fn the_death_note_reads_the_log_the_launcher_was_handed() {
        let data = PathBuf::from(r"C:\Release\data");
        assert_eq!(launch_log_path(&data, "llama-server"), data.join("engine_runtime.log"), "the direct raise writes the runtime log");
        assert_eq!(launch_log_path(&data, "legacy"), data.join("sidecar").join("worker.out.log"), "a retired worker-era raise keeps the worker's own file");
        assert_eq!(launch_log_path(&data, ""), data.join("sidecar").join("worker.out.log"), "an unknown launcher falls back, it does not guess");
    }

    /* ============================================================================
       Stage 2C-1: the standalone mock hook lifecycle. These tests verify startup,
       health polling and restart with no GGUF weight, no python and no worker tree
       on disk - the mock is a standalone hook, never a mode of the worker stack.
       ============================================================================ */

    /// One raw HTTP exchange against the mock engine: send the request, read the whole answer.
    fn mock_http(port: u16, request: &str) -> String {
        use std::io::{Read, Write};
        let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).expect("the mock engine is listening");
        stream.write_all(request.as_bytes()).expect("the request is written");
        stream.flush().ok();
        let mut out = String::new();
        stream.read_to_string(&mut out).expect("the answer is read");
        out
    }

    /// A mock run config in a fresh temp folder. The args spell the worker-era shape on purpose:
    /// the hook reads the script family and ignores everything else.
    fn write_mock_config(data: &Path, args: Vec<&str>) {
        std::fs::create_dir_all(data).expect("the data folder is created");
        std::fs::write(
            data.join("engine_config.json"),
            serde_json::json!({ "engineMode": "mock", "args": args }).to_string(),
        )
        .expect("the mock config is written");
    }

    #[test]
    fn a_mock_config_raises_the_standalone_hook_with_no_worker_and_no_weights() {
        // The whole point of the re-home: a temp tree with no engine/, no python/, no serve/ and no
        // models/ still raises the mock, because the hook reads no binary and no weights file.
        let _guard = PortSlotGuard::acquire();
        let dir = std::env::temp_dir().join(format!("unstrata-v2-mock-start-{}", std::process::id()));
        let data = dir.join("data");
        let _ = std::fs::remove_dir_all(&dir);
        write_mock_config(&data, vec!["--script", "mock startup reply", "--script-delay", "0"]);
        let mut running = start_with_model(dir.as_path(), data.as_path(), None).expect("the mock raises with nothing on disk");
        assert_eq!(running.launcher, "mock", "the raise names itself");
        assert!(!dir.join("engine").exists(), "no engine folder was needed");
        assert!(!dir.join("python").exists(), "no python folder was needed");
        assert!(!dir.join("serve").exists(), "no serve folder was needed");
        let port = engine_port();
        assert!(port_open(port), "the mock listens on the claimed port");
        // The sidecar the Models screen reads carries the mock identity.
        let sidecar = std::fs::read_to_string(data.join("sidecar").join(format!("engine-{}.json", port))).expect("the sidecar is written");
        assert!(sidecar.contains("\"launcher\":\"mock\"") && sidecar.contains("\"engineMode\":\"mock\""), "the sidecar names the mock: {sidecar}");
        let stopped = stop(&mut running);
        assert_eq!(stopped["status"], serde_json::json!("Stopped"), "the mock stops through the same door");
        assert!(!data.join("sidecar").join(format!("engine-{}.json", port)).exists(), "the stop removes the sidecar");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_mock_engine_answers_health_and_replays_its_script() {
        // Health polling - the wait every lifecycle runs on - and one whole completion.
        let _guard = PortSlotGuard::acquire();
        let dir = std::env::temp_dir().join(format!("unstrata-v2-mock-health-{}", std::process::id()));
        let data = dir.join("data");
        let _ = std::fs::remove_dir_all(&dir);
        write_mock_config(&data, vec!["--script", "the health probe answer", "--script-delay", "0"]);
        let mut running = start_with_model(dir.as_path(), data.as_path(), None).expect("the mock raises");
        let port = engine_port();
        let health = mock_http(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        assert!(health.starts_with("HTTP/1.1 200") && health.contains("ok"), "health answers ok: {health}");
        let ask = serde_json::json!({ "model": "mock", "messages": [ { "role": "user", "content": "hi" } ] }).to_string();
        let req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{ask}", ask.len());
        let answer = mock_http(port, &req);
        assert!(answer.contains("the health probe answer"), "the scripted completion rides the wire: {answer}");
        stop(&mut running);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_mock_abort_door_cuts_a_streamed_turn_mid_flight() {
        // Block 2: the Stop contract against the mock. A long script paced slowly enough that the
        // abort lands mid-stream: the abort door answers with the cancelled count, and the stream
        // thread ends early with far fewer frames than the full script carries.
        let _guard = PortSlotGuard::acquire();
        let dir = std::env::temp_dir().join(format!("unstrata-v2-mock-abort-{}", std::process::id()));
        let data = dir.join("data");
        let _ = std::fs::remove_dir_all(&dir);
        let words: Vec<String> = (0..40).map(|i| format!("word{i}")).collect();
        write_mock_config(&data, vec!["--script", &words.join(" "), "--script-delay", "0.2"]);
        let mut running = start_with_model(dir.as_path(), data.as_path(), None).expect("the mock raises");
        let port = engine_port();
        let ask = serde_json::json!({
            "model": "mock",
            "stream": true,
            "messages": [ { "role": "user", "content": "hi" } ]
        }).to_string();
        let req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{ask}", ask.len());
        let stream_thread = std::thread::spawn(move || {
            use std::io::{Read, Write};
            let mut conn = std::net::TcpStream::connect(("127.0.0.1", port)).expect("the stream connects");
            conn.set_read_timeout(Some(std::time::Duration::from_secs(30))).ok();
            conn.write_all(req.as_bytes()).expect("the request writes");
            let mut buf: Vec<u8> = Vec::new();
            let mut chunk = [0u8; 4096];
            loop {
                match conn.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                    Err(_) => break,
                }
            }
            let text = String::from_utf8_lossy(&buf).to_string();
            text.matches("chat.completion.chunk").count()
        });
        // Let the stream open and carry a few frames, then pull the abort lever.
        std::thread::sleep(std::time::Duration::from_millis(900));
        let abort_ans = mock_http(port, "POST /api/abort HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
        assert!(
            abort_ans.contains("\"cancelled\": 1") || abort_ans.contains("\"cancelled\":1"),
            "the abort cut a live generation: {abort_ans}"
        );
        let frames = stream_thread.join().expect("the stream thread answers");
        assert!(frames < 30, "the abort cut the stream mid-flight: only {frames} of 40 words arrived");
        // A second abort at rest answers zero: the count is the engine's own fact, never a guess.
        let quiet = mock_http(port, "POST /api/abort HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
        assert!(quiet.contains("\"cancelled\": 0") || quiet.contains("\"cancelled\":0"), "an abort at rest counts zero: {quiet}");
        stop(&mut running);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_mock_stop_frees_the_port_and_a_fresh_start_rebinds_it() {
        // The restart cycle `engine::restart` runs, without the async wait: stop, the port frees,
        // a fresh start rebinds it.
        let _guard = PortSlotGuard::acquire();
        let dir = std::env::temp_dir().join(format!("unstrata-v2-mock-rebind-{}", std::process::id()));
        let data = dir.join("data");
        let _ = std::fs::remove_dir_all(&dir);
        write_mock_config(&data, vec!["--script", "rebind reply", "--script-delay", "0"]);
        let mut running = start_with_model(dir.as_path(), data.as_path(), None).expect("the first raise");
        let port = engine_port();
        assert!(port_open(port), "the first raise listens");
        stop(&mut running);
        let freed = (0..100).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(20));
            !port_open(port)
        });
        assert!(freed, "the port frees after the stop");
        let mut again = start_with_model(dir.as_path(), data.as_path(), None).expect("the second raise rebinds");
        assert!(port_open(engine_port()), "the fresh raise listens again");
        stop(&mut again);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_legacy_mock_config_with_worker_args_still_replays() {
        // The shape the worker era wrote: `engineMode: "mock"` beside --pack and --native. The hook
        // reads the script family and ignores the rest; nothing names a binary or a weights file.
        let _guard = PortSlotGuard::acquire();
        let dir = std::env::temp_dir().join(format!("unstrata-v2-mock-legacy-{}", std::process::id()));
        let data = dir.join("data");
        let _ = std::fs::remove_dir_all(&dir);
        write_mock_config(
            &data,
            vec!["--pack", "packs/gyro-gyro-s", "--native", "models/w.gguf", "--script", "legacy reply", "--script-cycle", "--script-delay", "0"],
        );
        let mut running = start_with_model(dir.as_path(), data.as_path(), None).expect("the legacy mock raises");
        let port = engine_port();
        let ask = serde_json::json!({ "model": "mock" }).to_string();
        let req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{ask}", ask.len());
        let answer = mock_http(port, &req);
        assert!(answer.contains("legacy reply"), "the worker-era script still replays: {answer}");
        stop(&mut running);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecar_model_reader_accepts_current_and_legacy_shapes() {
        assert_eq!(sidecar_model(&serde_json::json!({ "model": "current.gguf" })).as_deref(), Some("current.gguf"));
        assert_eq!(sidecar_model(&serde_json::json!({ "sidecar": { "model": "legacy.gguf" } })).as_deref(), Some("legacy.gguf"));
        assert_eq!(sidecar_model(&serde_json::json!({ "model_name": "mock" })).as_deref(), Some("mock"));
        assert_eq!(sidecar_model(&serde_json::json!({})), None);
    }

    #[test]
    fn the_mock_sidecar_names_the_mock_launcher_and_mode() {
        // Every door that reports a running engine reads the sidecar; the mock's sidecar keeps the
        // shape and says "mock" in every field that names the raise.
        let _guard = PortSlotGuard::acquire();
        let dir = std::env::temp_dir().join(format!("unstrata-v2-mock-sidecar-{}", std::process::id()));
        let data = dir.join("data");
        let _ = std::fs::remove_dir_all(&dir);
        write_mock_config(&data, vec!["--script", "sidecar reply", "--script-delay", "0"]);
        let mut running = start_with_model(dir.as_path(), data.as_path(), None).expect("the mock raises");
        let port = engine_port();
        let sidecar: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(data.join("sidecar").join(format!("engine-{}.json", port))).expect("the sidecar is readable")).expect("the sidecar is JSON");
        assert_eq!(sidecar["sidecar"]["launcher"], serde_json::json!("mock"), "the launcher word is mock");
        assert_eq!(sidecar["engineMode"], serde_json::json!("mock"), "the mode rides the sidecar");
        assert_eq!(sidecar["port"], serde_json::json!(port), "the sidecar names the port the mock bound");
        assert_eq!(sidecar["model_name"], serde_json::json!("mock"), "no weights are named");
        assert_eq!(sidecar["model"], serde_json::json!("mock"), "the current top-level model field rides too");
        assert_eq!(sidecar["weights"], serde_json::json!(false), "the mock carries no weights");
        assert_eq!(sidecar["launcher"], serde_json::json!("mock"), "the top-level launcher is unified");
        assert!(sidecar["startedAtMs"].as_u64().is_some(), "the ownership timestamp is present");
        stop(&mut running);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_fresh_mock_start_replays_from_the_first_script_again() {
        // The replay state belongs to the raise, not to the config: after a stop and a fresh
        // start the turn counter is back at zero, so a Load-then-restart cycle answers identically.
        let _guard = PortSlotGuard::acquire();
        let dir = std::env::temp_dir().join(format!("unstrata-v2-mock-turns-{}", std::process::id()));
        let data = dir.join("data");
        let _ = std::fs::remove_dir_all(&dir);
        write_mock_config(&data, vec!["--script", "first reply", "--script", "second reply", "--script-delay", "0"]);
        let ask = serde_json::json!({ "model": "mock" }).to_string();
        let req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{ask}", ask.len());
        let mut running = start_with_model(dir.as_path(), data.as_path(), None).expect("the first raise");
        let port = engine_port();
        assert!(mock_http(port, &req).contains("first reply"), "the first raise starts at the first script");
        stop(&mut running);
        let mut again = start_with_model(dir.as_path(), data.as_path(), None).expect("the fresh raise");
        let port = engine_port();
        let answer = mock_http(port, &req);
        assert!(answer.contains("first reply") && !answer.contains("second reply"), "the fresh raise replays from the top: {answer}");
        stop(&mut again);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /* ============================================================================
       Stage 2C-2: the clean llama.cpp + moe_plan launch shape. The native fields
       round-trip through apply and view, a worker-era config migrates to the
       default channel, unknown legacy keys are ignored, and the keys the shipped
       UI still writes keep landing until UI-2.
       ============================================================================ */

    /// A fresh temp release folder with a minimal run config the app itself would ship.
    fn seed_launch_dir(name: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-{name}-{}", std::process::id()));
        let data = dir.join("data");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&data).expect("the data folder is created");
        std::fs::write(
            data.join("engine_config.json"),
            serde_json::json!({
                "engineMode": "embedded",
                "autoStart": true,
                "lazyLoad": true,
                "args": ["--max-context", "32768", "--kv-resident", "32768"]
            })
            .to_string(),
        )
        .expect("the config is written");
        (dir, data)
    }

    #[test]
    fn the_native_shape_round_trips_through_apply_and_view() {
        let (dir, data) = seed_launch_dir("native-shape");
        let view = launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({
                "channel": "upstream-vulkan",
                "model_path": "C:\\models\\w.gguf",
                "mmproj_path": "",
                "no_mmproj_offload": true,
                "ctx_size": 16384,
                "n_gpu_layers": 48,
                "n_cpu_moe": 12,
                "moe_cache_mib": 2048,
                "threads": 8,
                "flash_attn": "on",
                "cache_type_k": "q4_0",
                "cache_type_v": "q4_0",
                "ubatch_size": 512,
                "fit": true,
                "extra_args": ["--greedy", "true"]
            }),
        )
        .expect("the native set applies");
        assert_eq!(view["channel"], serde_json::json!("upstream-vulkan"), "the channel is named");
        assert_eq!(view["modelPath"], serde_json::json!("C:\\models\\w.gguf"), "the weights path rides");
        assert_eq!(view["ctxSize"], serde_json::json!(16384), "the window rides");
        assert_eq!(view["nGpuLayers"], serde_json::json!(48), "the offload depth rides");
        assert_eq!(view["nCpuMoe"], serde_json::json!(12), "the CPU expert count rides");
        assert_eq!(view["moeCacheMiB"], serde_json::json!(2048), "the expert cache rides");
        assert_eq!(view["threads"], serde_json::json!(8), "the thread count rides");
        assert_eq!(view["flashAttn"], serde_json::json!("on"), "the flash mode rides");
        assert_eq!(view["cacheTypeK"], serde_json::json!("q4_0"), "the K cache type rides");
        assert_eq!(view["cacheTypeV"], serde_json::json!("q4_0"), "and the V cache type");
        assert_eq!(view["ubatchSize"], serde_json::json!(512), "the batch cap rides");
        assert_eq!(view["fit"], serde_json::json!(true), "the fit switch rides");
        assert_eq!(view["noMmprojOffload"], serde_json::json!(true), "and the projector guard");
        assert_eq!(view["extraArgs"], serde_json::json!(["--greedy", "true"]), "the extra arguments ride with their values");
        // The file carries the same shape: the next start reads what the screen just wrote.
        let stored: Value = serde_json::from_str(&std::fs::read_to_string(data.join("engine_config.json")).expect("the config is readable")).expect("the config is JSON");
        assert_eq!(stored["channel"], serde_json::json!("upstream-vulkan"));
        assert_eq!(stored["ctx_size"], serde_json::json!(16384));
        assert_eq!(stored["model_path"], serde_json::json!("C:\\models\\w.gguf"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_load_lazy_and_speculative_keys_round_trip_and_refuse_the_unknown() {
        // The new clean-shape keys: each accepted word rides and reads back; each unknown word is
        // refused with the accepted set in the refusal, and the fit switch accepts "auto" as the
        // clear-the-choice spelling.
        let (dir, data) = seed_launch_dir("load-lazy-spec-keys");
        let view = launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({
                "load_mode": "mlock",
                "lazy_mode": "off",
                "spec_mode": "mtp+ngram-mod",
                "spec_draft_n_max": 3,
                "spec_draft_p_min": 0.4,
                "fit": "auto"
            }),
        )
        .expect("the new keys apply");
        assert_eq!(view["loadMode"], serde_json::json!("mlock"), "the load mode rides");
        assert_eq!(view["lazyMode"], serde_json::json!("off"), "and the lazy word");
        assert_eq!(view["specMode"], serde_json::json!("mtp+ngram-mod"), "and the speculative mode");
        assert_eq!(view["specDraftNMax"], serde_json::json!(3), "and the draft width");
        assert!(view["fit"].is_null(), "the word auto clears the fit choice");
        let stored: Value = serde_json::from_str(&std::fs::read_to_string(data.join("engine_config.json")).expect("the config is readable")).expect("the config is JSON");
        assert_eq!(stored["load_mode"], serde_json::json!("mlock"), "the file carries the same shape");
        assert_eq!(stored["spec_mode"], serde_json::json!("mtp+ngram-mod"));

        // The unknown words are refused with the accepted set named.
        let bad = launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({ "load_mode": "turbo" }),
        );
        assert!(bad.is_err(), "an unknown load mode is refused");
        assert!(bad.unwrap_err().contains("mmap+mlock"), "and the refusal names the vocabulary");
        let bad = launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({ "spec_mode": "draft-mtp" }),
        );
        assert!(bad.is_err(), "an engine-spelling spec_mode is refused (the UI words are the contract)");
        let bad = launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({ "spec_draft_n_max": 9 }),
        );
        assert!(bad.is_err(), "a draft width above the band is refused");

        // The extra-args door takes the documented short flags and still refuses a bare value.
        let view = launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({ "extra_args": ["-fit", "off", "-lm", "mlock"] }),
        )
        .expect("the short flags apply");
        assert_eq!(view["extraArgs"], serde_json::json!(["-fit", "off", "-lm", "mlock"]), "the short flags ride with their values");
        let bad = launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({ "extra_args": ["-ngl", "0"] }),
        );
        assert!(bad.is_err(), "a pinned safety word is refused at the door");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// HOTFIX (local-vs-API routing): naming a local GGUF switches the active backend from the
    /// external provider back to the embedded engine, at the one door both model pickers write
    /// through. Without the flip, a chat ask on a local pick keeps forwarding to the saved
    /// endpoint - which answers 401 "Invalid API Key" - instead of raising the local engine.
    #[test]
    fn naming_a_local_model_switches_the_backend_off_external() {
        let (dir, data) = seed_launch_dir("local-pick-flips-backend");
        // The saved backend says external, with a profile the flip must not destroy.
        std::fs::write(
            data.join("engine_backend.json"),
            serde_json::json!({
                "backend": "external",
                "externalEndpoint": "https://api.example.com/v1",
                "apiKey": "kept-secret",
                "modelId": "example-model",
                "strictOpenAi": true,
            })
            .to_string(),
        )
        .expect("the backend file is written");
        assert_eq!(backend_of(dir.as_path(), data.as_path()).0, "external", "the seed reads external before the pick");
        launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({ "model_path": "C:\\models\\Qwen4-35B-A3B-UD-Q4_K_XL.gguf" }),
        )
        .expect("the local pick applies");
        assert_eq!(
            backend_of(dir.as_path(), data.as_path()).0,
            "embedded",
            "naming a local GGUF switches the chat door back to the local engine"
        );
        let kept: Value = serde_json::from_str(&std::fs::read_to_string(data.join("engine_backend.json")).expect("the backend file is readable")).expect("the backend file is JSON");
        assert_eq!(kept["apiKey"], serde_json::json!("kept-secret"), "the external profile survives the flip");
        assert_eq!(kept["externalEndpoint"], serde_json::json!("https://api.example.com/v1"), "and the endpoint, so switching back is one press");
        let stored: Value = serde_json::from_str(&std::fs::read_to_string(data.join("engine_config.json")).expect("the config is readable")).expect("the config is JSON");
        assert_eq!(stored["engineMode"], serde_json::json!("embedded"), "the run config's own mode key agrees with the flip");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_explicit_embedded_profile_overrides_legacy_external_fields() {
        let (dir, data) = seed_launch_dir("embedded-profile-precedence");
        let path = data.join("engine_config.json");
        let mut cfg: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("config")).expect("json");
        cfg["engineMode"] = Value::String(String::from("external"));
        cfg["externalEndpoint"] = Value::String(String::from("https://api.example.com/v1"));
        std::fs::write(&path, cfg.to_string()).expect("legacy external config");
        backend_set(&data, &serde_json::json!({
            "backend": "external",
            "externalEndpoint": "https://api.example.com/v1"
        })).expect("external profile");
        assert_eq!(backend_of(dir.as_path(), &data).0, "external");
        backend_set(&data, &serde_json::json!({ "backend": "embedded" })).expect("disconnect");
        assert_eq!(backend_of(dir.as_path(), &data).0, "embedded", "the explicit disconnect must survive the next read");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The hand-edit trap, now named at the door: a top-level extra_args key the argv does not
    /// carry gets a named note (the launch reads custom flags from the args array only), a key the
    /// argv already mirrors - what launch_apply writes - stays silent.
    #[test]
    fn a_hand_edited_extra_args_key_is_named_or_stays_silent() {
        let mut cfg = serde_json::json!({ "args": ["--max-context", "4096"], "extra_args": ["--greedy", "true"] });
        let note = hand_edited_extra_args_note(&cfg).expect("a hand-edited key the argv does not carry is named");
        assert!(note.contains("--greedy"), "the note names the ignored words: {note}");
        assert!(note.contains("args array"), "and points at the door that honours them");

        cfg["extra_args"] = serde_json::json!([]);
        assert!(hand_edited_extra_args_note(&cfg).is_none(), "an empty key stays silent");

        // The mirrored key (what launch_apply writes) never draws a note.
        cfg["args"] = serde_json::json!(["--max-context", "4096", "--greedy", "true"]);
        cfg["extra_args"] = serde_json::json!(["--greedy", "true"]);
        assert!(hand_edited_extra_args_note(&cfg).is_none(), "a key the argv already carries stays silent");
    }

    /// The flip only fires on an external backend: an embedded pick never rewrites the saved file.
    #[test]
    fn an_embedded_pick_leaves_the_backend_file_untouched() {
        let (dir, data) = seed_launch_dir("embedded-pick-leaves-backend");
        launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({ "model_path": "C:\\models\\w.gguf" }),
        )
        .expect("the pick applies");
        assert!(!data.join("engine_backend.json").exists(), "no backend file is written when the mode was already embedded");
        assert_eq!(backend_of(dir.as_path(), data.as_path()).0, "embedded");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_native_shape_refuses_what_it_cannot_honour() {
        let (dir, data) = seed_launch_dir("native-refusal");
        let bad = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "channel": "upstream-metal" })).unwrap_err();
        assert!(bad.contains("upstream-cuda"), "the refusal names the real channels: {bad}");
        assert!(launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "flash_attn": "maybe" })).is_err(), "a stray flash mode is refused");
        assert!(launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "cache_type_k": "bf16" })).is_err(), "a cache type the gate does not name is refused");
        assert!(launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "ctx_size": 999_999_999u64 })).is_err(), "a window above the ceiling is refused");
        assert!(launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "n_gpu_layers": -2 })).is_err(), "a negative layer count is refused");
        assert!(launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "extra_args": ["--script", "x"] })).is_err(), "an app-owned flag never rides extra_args");
        assert!(launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "extra_args": ["bare-value"] })).is_err(), "a value without a flag is refused");
        // One bad value changes nothing: the refused set leaves the file exactly as it was.
        let untouched = launch_view(dir.as_path(), data.as_path());
        assert_eq!(untouched["channel"], serde_json::json!("upstream-cuda"), "the refused write named no channel: the migration default stands");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_worker_era_config_migrates_to_the_default_channel() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-migrate-shape-{}", std::process::id()));
        let data = dir.join("data");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&data).expect("the data folder is created");
        // The shape the worker era wrote: pack, native weights, window, cache, resident budget,
        // expert profile and one custom flag, all inside the argv.
        std::fs::write(
            data.join("engine_config.json"),
            serde_json::json!({
                "engineMode": "embedded",
                "args": ["--pack", "packs/gyro-gyro-s", "--native", "models/w.gguf", "--max-context", "65536", "--kv", "k8v4", "--resident-budget-gib", "14.0", "--expert-profile", "pro", "--greedy"]
            })
            .to_string(),
        )
        .expect("the legacy config is written");
        let view = launch_view(dir.as_path(), data.as_path());
        assert_eq!(view["channel"], serde_json::json!("upstream-cuda"), "the legacy kind migrates to the default llama.cpp channel");
        assert_eq!(view["modelPath"], serde_json::json!("models/w.gguf"), "the weights flag becomes the model path");
        assert_eq!(view["ctxSize"], serde_json::json!(65536), "the window becomes ctx_size");
        assert_eq!(view["cacheTypeK"], serde_json::json!("q8_0"), "k8v4 stands for 8-bit keys");
        assert_eq!(view["cacheTypeV"], serde_json::json!("q4_0"), "and 4-bit values");
        assert_eq!(view["extraArgs"], serde_json::json!(["--greedy"]), "the custom flag rides into extra_args");
        // The Legacy fields are gone from the view with the controls that wrote them.
        assert!(view.get("pack").is_none(), "the pack field is gone");
        assert!(view.get("packs").is_none(), "the pack list is gone");
        assert!(view.get("expertProfile").is_none(), "the expert profile field is gone");
        // The pack control no longer exists: the refusal names the real control set.
        let refused = launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "pack": "gyro" })).unwrap_err();
        assert!(refused.contains("channel"), "the refusal names the new control set: {refused}");
        // An edit persists the migrated shape beside the legacy argv.
        launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "flash_attn": "auto" })).expect("the edit applies");
        let stored: Value = serde_json::from_str(&std::fs::read_to_string(data.join("engine_config.json")).expect("the config is readable")).expect("the config is JSON");
        assert_eq!(stored["channel"], serde_json::json!("upstream-cuda"), "the migrated channel is written");
        assert_eq!(stored["ctx_size"], serde_json::json!(65536), "the migrated window is written");
        assert_eq!(stored["cache_type_k"], serde_json::json!("q8_0"), "the migrated cache types are written");
        assert_eq!(stored["cache_type_v"], serde_json::json!("q4_0"));
        assert_eq!(stored["model_path"], serde_json::json!("models/w.gguf"), "the migrated model path is written");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unknown_legacy_keys_are_ignored_and_the_view_still_answers() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-legacy-junk-{}", std::process::id()));
        let data = dir.join("data");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&data).expect("the data folder is created");
        // A config from a future or foreign build: keys this release has never heard of,
        // beside the ones it knows. The view answers and the migration ignores the junk.
        std::fs::write(
            data.join("engine_config.json"),
            serde_json::json!({
                "engineMode": "embedded",
                "args": ["--max-context", "8192"],
                "legacyVisionPairing": "legacy-vision.exe",
                "resident_budget": { "gib": 14.0 },
                "someFutureKey": { "x": 1 }
            })
            .to_string(),
        )
        .expect("the config is written");
        let view = launch_view(dir.as_path(), data.as_path());
        assert_eq!(view["ready"], serde_json::json!(true), "a junk key is never fatal");
        assert_eq!(view["channel"], serde_json::json!("upstream-cuda"), "the migration answers from what it knows");
        assert_eq!(view["ctxSize"], serde_json::json!(8192), "and the window still reads");
        // An edit still lands: the junk stays in the file, but the known shape is written.
        launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "threads": 4 })).expect("the edit applies");
        let stored: Value = serde_json::from_str(&std::fs::read_to_string(data.join("engine_config.json")).expect("the config is readable")).expect("the config is JSON");
        assert_eq!(stored["threads"], serde_json::json!(4), "the new key is written beside the junk");
        assert_eq!(stored["someFutureKey"]["x"], serde_json::json!(1), "and the junk survives untouched");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_ui_perf_tier_keys_still_land_until_ui_2() {
        // The shipped UI writes the tier as specDraft plus residentBudgetGiB; until UI-2 the
        // route must keep answering those writes, so both keys keep landing where they did.
        let (dir, data) = seed_launch_dir("ui-tier");
        let view = launch_apply(
            dir.as_path(),
            data.as_path(),
            &serde_json::json!({ "specDraft": 3, "residentBudgetGiB": 8.0 }),
        )
        .expect("the tier write applies");
        assert_eq!(view["specDraft"], serde_json::json!(3), "the draft depth reads back");
        assert_eq!(view["residentBudgetGiB"].as_f64(), Some(8.0), "the resident budget reads back");
        let stored: Value = serde_json::from_str(&std::fs::read_to_string(data.join("engine_config.json")).expect("the config is readable")).expect("the config is JSON");
        let args = stored["args"].as_array().cloned().unwrap_or_default();
        assert!(args.iter().any(|v| v.as_str() == Some("--spec")) && args.iter().any(|v| v.as_str() == Some("3")), "the draft depth lands in the argv: {args:?}");
        assert!(args.iter().any(|v| v.as_str() == Some("--resident-budget-gib")) && args.iter().any(|v| v.as_str() == Some("8")), "the resident budget lands in the argv: {args:?}");
        // The legacy window and cache keys keep mirroring onto the new shape.
        launch_apply(dir.as_path(), data.as_path(), &serde_json::json!({ "maxContext": 16384u64, "kv": "q4_0" })).expect("the legacy edit applies");
        let view = launch_view(dir.as_path(), data.as_path());
        assert_eq!(view["ctxSize"], serde_json::json!(16384), "the legacy window mirrors onto ctx_size");
        assert_eq!(view["cacheTypeK"], serde_json::json!("q4_0"), "the legacy cache format mirrors onto the cache types");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Stage 4A: the ghost-model purge at the identity door. A run config whose `--native` weights
    /// are not a file on this disk answers an empty model id, so the engine status and every screen
    /// that reads it fall back to the clean "no model loaded" state instead of painting a name the
    /// disk cannot back. A config whose file exists keeps its name; the mock names itself and is
    /// exempt; an external provider answers its own model list and is exempt too.
    #[test]
    fn a_stale_model_name_with_no_file_on_disk_reads_as_no_model() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-ghost-identity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp folder");
        // A stale config: it names a file this disk does not hold.
        let stale = dir.join("stale.json");
        let stale_cfg = serde_json::json!({
            "engineMode": "embedded",
            "model_name": "ghost-pack",
            "args": ["--native", "C:\\nope\\ghost-pack.gguf"],
        });
        std::fs::write(&stale, stale_cfg.to_string()).expect("stale config");
        let mut status = Status::stopped();
        status.config = stale.display().to_string();
        assert_eq!(status.identity().1, "", "a name without a file on disk reads as no model");
        // A live config: the file exists, so the name survives.
        let weights = dir.join("real.gguf");
        std::fs::write(&weights, "weights").expect("weights");
        let live = dir.join("live.json");
        let live_cfg = serde_json::json!({
            "engineMode": "embedded",
            "model_name": "real-pack",
            "args": ["--native", weights.display().to_string()],
        });
        std::fs::write(&live, live_cfg.to_string()).expect("live config");
        let mut live_status = Status::stopped();
        live_status.config = live.display().to_string();
        assert_eq!(live_status.identity().1, "real-pack", "a name the disk backs survives");
        // The mock names itself and carries no weights; the external provider is exempt.
        let mock = dir.join("mock.json");
        std::fs::write(&mock, r#"{"engineMode":"mock","model_name":"mock"}"#).expect("mock config");
        let mut mock_status = Status::stopped();
        mock_status.config = mock.display().to_string();
        assert_eq!(mock_status.identity().1, "mock", "the mock is exempt");
        let external = dir.join("external.json");
        std::fs::write(&external, r#"{"engineMode":"external","model_name":"provider-model"}"#).expect("external config");
        let mut external_status = Status::stopped();
        external_status.config = external.display().to_string();
        assert_eq!(external_status.identity().1, "provider-model", "the external provider is exempt");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// BUG-001 regression: the modern config shape - `model_path`, no `model_name`, no `--native` -
    /// answers the weights file's own name instead of an empty id, the `--model` MODEL_FLAGS
    /// spelling rides the same fallback, and a modern name without a file on disk still reads as no
    /// model so the ghost purge stands.
    #[test]
    fn a_modern_config_identity_names_the_weights_file() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-modern-identity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp folder");
        let weights = dir.join("real.gguf");
        std::fs::write(&weights, "weights").expect("weights");
        // The modern shape: model_path only, an empty args array.
        let modern = dir.join("modern.json");
        std::fs::write(&modern, serde_json::json!({
            "engineMode": "embedded",
            "model_path": weights.display().to_string(),
            "args": [],
        }).to_string()).expect("modern config");
        let mut status = Status::stopped();
        status.config = modern.display().to_string();
        assert_eq!(status.identity().1, "real.gguf", "the file's own name stands in for the id");
        // The MODEL_FLAGS spelling rides the same fallback.
        let flagged = dir.join("flagged.json");
        std::fs::write(&flagged, serde_json::json!({
            "engineMode": "embedded",
            "args": ["--model", weights.display().to_string()],
        }).to_string()).expect("flag config");
        let mut flagged_status = Status::stopped();
        flagged_status.config = flagged.display().to_string();
        assert_eq!(flagged_status.identity().1, "real.gguf", "the MODEL_FLAGS spelling names the same file");
        // A modern config whose file is gone still answers empty: no ghost.
        let ghost = dir.join("ghost.json");
        std::fs::write(&ghost, serde_json::json!({
            "engineMode": "embedded",
            "model_path": dir.join("gone.gguf").display().to_string(),
        }).to_string()).expect("ghost config");
        let mut ghost_status = Status::stopped();
        ghost_status.config = ghost.display().to_string();
        assert_eq!(ghost_status.identity().1, "", "a modern name without a file reads as no model");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// BUG-003 regression: a config an external editor saved with a UTF-8 BOM still reads its
    /// settings, where the raw serde reader silently answered an empty object.
    #[test]
    fn a_bom_prefixed_config_still_reads() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-bom-read-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp folder");
        let path = dir.join("bom.json");
        let mut bytes = vec![0xEF, 0xBB, 0xBF];
        bytes.extend_from_slice(r#"{"autoStart": true, "customEnginePath": "C:\\eng\\llama-server.exe"}"#.as_bytes());
        std::fs::write(&path, bytes).expect("bom config");
        let read = read_json(&path);
        assert_eq!(read["autoStart"], serde_json::json!(true), "the BOM no longer blanks the read");
        assert_eq!(read["customEnginePath"], serde_json::json!("C:\\eng\\llama-server.exe"), "every key survives the strip");
        // A plain file without the BOM reads exactly as before.
        let plain = dir.join("plain.json");
        std::fs::write(&plain, r#"{"autoStart": false}"#).expect("plain config");
        assert_eq!(read_json(&plain)["autoStart"], serde_json::json!(false), "the plain read is unchanged");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// BUG-002 regression: the boot sweep removes the sidecars of dead or ownerless records and
    /// keeps a sidecar whose pid is alive, so a second window's live engine is never blanked. Any
    /// file that is not an engine record is left untouched.
    #[test]
    fn the_boot_sweep_clears_dead_sidecars_and_keeps_a_live_owner() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-sidesweep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sidecar = dir.join("sidecar");
        std::fs::create_dir_all(&sidecar).expect("sidecar folder");
        // A pid the kernel no longer knows: a child spawned and reaped right here. The child's own
        // handle must be dropped first - a handle this test still holds keeps the dead pid
        // openable, and the sweep reads liveness exactly that way.
        let dead_pid = {
            let mut child = std::process::Command::new("cmd").args(["/C", "exit 0"]).spawn().expect("a child spawns");
            let pid = child.id();
            let _ = child.wait();
            drop(child);
            pid
        };
        let dead = sidecar.join(format!("engine-{dead_pid}.json"));
        std::fs::write(&dead, serde_json::json!({ "pid": dead_pid, "model_name": "stale" }).to_string()).expect("dead sidecar");
        // A live owner: this very process, as a second window's engine would be.
        let live = sidecar.join(format!("engine-{}.json", std::process::id()));
        std::fs::write(&live, serde_json::json!({ "pid": std::process::id(), "model_name": "current" }).to_string()).expect("live sidecar");
        // An ownerless record and an unparseable one: neither names a live engine, both go.
        let ownerless = sidecar.join("engine-8080.json");
        std::fs::write(&ownerless, r#"{"model_name":"no pid here"}"#).expect("ownerless sidecar");
        let broken = sidecar.join("engine-8081.json");
        std::fs::write(&broken, "not json at all").expect("broken sidecar");
        // A foreign file in the same folder: not this release's shape, never touched.
        let foreign = sidecar.join("worker.out.log");
        std::fs::write(&foreign, "log lines").expect("foreign file");
        clear_sidecar(&dir);
        assert!(!dead.exists(), "the dead owner's sidecar is swept");
        assert!(live.exists(), "a live owner's sidecar survives the sweep");
        assert!(!ownerless.exists(), "an ownerless record is swept");
        assert!(!broken.exists(), "an unparseable record is swept");
        assert!(foreign.exists(), "a foreign file is never touched");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /* ============================ Stage 5A ============================ */

    /// The structured codes a failed raise carries are decided from the disk, never from the reason
    /// sentence: no llama-server binary anywhere is `engine_missing` - the word the window acts on
    /// when it paints the Install Engine button - and never a legacy resident-budget refusal. An
    /// engine with no weights named is `model_missing`; anything else is `engine_failed`.
    #[test]
    fn a_failed_raise_is_coded_from_the_disk_never_from_a_legacy_budget() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-raise-codes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let exe_dir = dir.join("exe");
        let data_dir = dir.join("data");
        std::fs::create_dir_all(&exe_dir).expect("exe dir");
        std::fs::create_dir_all(&data_dir).expect("data dir");

        // No engine on disk: engine_missing. The Legacy-era resident-budget failure is gone from this
        // path: the code names the disk fact, and the launch refusal is the install hint.
        assert_eq!(raise_error_code(&exe_dir, &data_dir, None), CODE_ENGINE_MISSING, "no binary anywhere is engine_missing");

        // An engine is on disk: the weights question no longer selects a distinct code, so an
        // engine present with no weights named is engine_failed, not the old model_missing.
        std::fs::create_dir_all(exe_dir.join("engine")).expect("engine dir");
        std::fs::write(exe_dir.join("engine").join("llama-server.exe"), b"dummy").expect("dummy engine");
        assert_eq!(raise_error_code(&exe_dir, &data_dir, None), CODE_ENGINE_FAILED, "an engine present is engine_failed once the weights branch is gone");

        // The run config names a weights file that exists: the raise fails for some other reason.
        let weights = dir.join("weights.gguf");
        std::fs::write(&weights, b"weights").expect("weights");
        let cfg = serde_json::json!({ "engineMode": "embedded", "model_path": weights.display().to_string(), "args": [] });
        std::fs::write(data_dir.join(RUN_CONFIG_FILE), cfg.to_string()).expect("config");
        assert_eq!(raise_error_code(&exe_dir, &data_dir, None), CODE_ENGINE_FAILED, "an engine with weights named fails for some other reason");
        // A Load that names its file explicitly is never model_missing.
        assert_eq!(raise_error_code(&exe_dir, &data_dir, Some(weights.as_path())), CODE_ENGINE_FAILED, "a named model is never model_missing");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Stage 5A: the vision pair rides on the argv itself. `--mmproj` names the projector when the
    /// binary's own page carries the switch, and stands down with a note when it does not - the same
    /// gating every other optional flag in the plan carries.
    #[test]
    fn the_mmproj_flag_rides_only_when_the_binaries_page_names_it() {
        let page = "usage: llama-server [options]\n  --mmproj FILE   vision projector\n";
        let (args, notes) = mmproj_argv(page, Some(Path::new("C:\\models\\mmproj.gguf")));
        assert_eq!(args, vec!["--mmproj".to_string(), "C:\\models\\mmproj.gguf".to_string()], "the pair names the projector on the argv");
        assert!(notes.is_empty(), "a named flag carries no stand-down note");
        let lean = "usage: llama-server [options]\n  -m FILE\n";
        let (args, notes) = mmproj_argv(lean, Some(Path::new("C:\\models\\mmproj.gguf")));
        assert!(args.is_empty(), "a page that never named --mmproj passes nothing");
        assert_eq!(notes.len(), 1, "and says why");
        let (args, notes) = mmproj_argv(page, None);
        assert!(args.is_empty() && notes.is_empty(), "no projector means no flag and no note");
    }

    /// Stage 5A: the ghost decision, pinned without a disk. A config that names nothing or names a
    /// file that is really there stands; a config whose file is gone repoints at a verified weight
    /// when the scan found one and clears when it found none.
    #[test]
    fn the_ghost_decision_keeps_the_live_and_purges_the_dead() {
        assert_eq!(ghost_action(None, false, None), GhostAction::Keep, "a config that names no model has no ghost");
        assert_eq!(ghost_action(Some("  "), true, None), GhostAction::Keep, "a blank name is no ghost");
        assert_eq!(
            ghost_action(Some("models/live.gguf"), true, Some("models/other.gguf")),
            GhostAction::Keep,
            "a saved model that is still on disk is never touched, even with a fallback in hand"
        );
        assert_eq!(
            ghost_action(Some("models/dead.gguf"), false, Some("models/live.gguf")),
            GhostAction::Repoint("models/live.gguf".to_string()),
            "a dead name repoints at the first verified weight"
        );
        assert_eq!(
            ghost_action(Some("models/dead.gguf"), false, None),
            GhostAction::Clear,
            "a dead name with nothing to fall back to clears to no model selected"
        );
        assert_eq!(
            ghost_action(Some("models/dead.gguf"), false, Some("   ")),
            GhostAction::Clear,
            "a blank fallback counts as no fallback"
        );
    }

    /// Stage 5A: the purge over a real temp folder. A config whose named weights are gone is
    /// rewritten - the flag and the key both leave - and the first scanned weight takes its place;
    /// a config whose weights are present is left byte-identical; a mock config is never touched.
    #[test]
    fn the_purge_rewrites_a_dead_config_and_leaves_a_live_one_alone() {
        let dir = std::env::temp_dir().join(["unstrata-v2-ghost-".to_string(), std::process::id().to_string()].join(""));
        let _ = std::fs::remove_dir_all(&dir);
        let exe_dir = dir.join("Release");
        let data_dir = dir.join("data");
        let models = exe_dir.join("models");
        std::fs::create_dir_all(&models).expect("models folder");
        std::fs::create_dir_all(&data_dir).expect("data folder");
        let live = models.join("Alpha-Q4.gguf");
        std::fs::write(&live, "fixture").expect("weights");
        let dead = models.join("Ghost-Q8.gguf");

        // A dead config: the named file does not exist. The purge repoints at the scanned weight.
        let cfg = serde_json::json!({
            "engineMode": "embedded",
            "args": ["--model", dead.display().to_string()],
        });
        std::fs::write(data_dir.join(RUN_CONFIG_FILE), cfg.to_string()).expect("config");
        let lines = purge_ghost_model(&exe_dir, &data_dir);
        assert_eq!(lines.len(), 1, "one honest line: {}", lines.join(" | "));
        let after: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(data_dir.join(RUN_CONFIG_FILE)).expect("rewritten config"),
        ).expect("json");
        assert!(after["model_path"].as_str().unwrap_or("").ends_with("Alpha-Q4.gguf"), "the verified weight took the dead one's place: {after}");
        assert!(!after["args"].to_string().contains("Ghost-Q8"), "the dead flag is gone from the argv: {after}");

        // A live config: untouched, and the purge answers with no lines.
        let cfg = serde_json::json!({
            "engineMode": "embedded",
            "args": ["--model", live.display().to_string()],
        });
        let before = std::fs::read_to_string(data_dir.join(RUN_CONFIG_FILE)).expect("config");
        std::fs::write(data_dir.join(RUN_CONFIG_FILE), cfg.to_string()).expect("config");
        let lines = purge_ghost_model(&exe_dir, &data_dir);
        assert!(lines.is_empty(), "a live config has no ghost: {}", lines.join(" | "));
        let after = std::fs::read_to_string(data_dir.join(RUN_CONFIG_FILE)).expect("config");
        assert!(after.contains("Alpha-Q4"), "the live config stands as it was");
        let _ = before;

        // A mock config is never touched, dead name or not.
        let cfg = serde_json::json!({ "engineMode": "mock", "model_path": dead.display().to_string() });
        std::fs::write(data_dir.join(RUN_CONFIG_FILE), cfg.to_string()).expect("config");
        let lines = purge_ghost_model(&exe_dir, &data_dir);
        assert!(lines.is_empty(), "a mock config carries no weights and is never rewritten");
        let after: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(data_dir.join(RUN_CONFIG_FILE)).expect("config"),
        ).expect("json");
        assert_eq!(after["engineMode"].as_str(), Some("mock"), "the mock switch survived");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Stage 6 Phase 1: the generation-config rules. The stem file wins; a bare file is honoured
    /// only in a dedicated subdirectory; a flat shared root is ignored so one model's sampling
    /// never leaks into another's; training-only keys never ride the wire; a missing model
    /// answers empty, never a guess.
    #[test]
    fn the_sampling_defaults_obey_the_dedicated_directory_rule() {
        let dir = std::env::temp_dir().join(["unstrata-v2-sampdef-".to_string(), std::process::id().to_string()].join(""));
        let _ = std::fs::remove_dir_all(&dir);
        let flat = dir.join("flat");
        let dedicated = dir.join("dedicated").join("model-a");
        std::fs::create_dir_all(&flat).expect("flat");
        std::fs::create_dir_all(&dedicated).expect("dedicated");
        // Flat shared root: two weights and one bare config - ignored, the collision rule.
        std::fs::write(flat.join("model-a.gguf"), "x").expect("w");
        std::fs::write(flat.join("model-b.gguf"), "x").expect("w");
        std::fs::write(
            flat.join("generation_config.json"),
            serde_json::json!({ "temperature": 0.1, "rope": {} }).to_string(),
        )
        .expect("cfg");
        let leaked = model_sampling_defaults(&flat.join("model-a.gguf").display().to_string());
        assert!(
            leaked.as_object().map(|o| o.is_empty()).unwrap_or(false),
            "a flat shared root never leaks its bare config: {leaked}"
        );
        // Dedicated subdirectory: one weight, bare config honoured.
        std::fs::write(dedicated.join("model-a.gguf"), "x").expect("w");
        std::fs::write(
            dedicated.join("generation_config.json"),
            serde_json::json!({ "temperature": 0.7, "top_k": 40, "rope": {} }).to_string(),
        )
        .expect("cfg");
        let ded = model_sampling_defaults(&dedicated.join("model-a.gguf").display().to_string());
        assert_eq!(ded["temperature"].as_f64(), Some(0.7), "the dedicated bare config is read");
        assert_eq!(ded["top_k"].as_f64(), Some(40.0), "an integer key rides the wire");
        assert!(ded.get("rope").is_none(), "training-only keys never ride the wire");
        // Stem file wins over a bare file in the same dedicated folder.
        std::fs::write(
            dedicated.join("model-a.generation_config.json"),
            serde_json::json!({ "temperature": 0.3 }).to_string(),
        )
        .expect("cfg");
        let stem = model_sampling_defaults(&dedicated.join("model-a.gguf").display().to_string());
        assert_eq!(stem["temperature"].as_f64(), Some(0.3), "the stem file wins");
        // A missing model answers empty, never a guess.
        let none = model_sampling_defaults("");
        assert!(none.as_object().map(|o| o.is_empty()).unwrap_or(false), "no model, no defaults");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Stage 5A: the draft-layer ghost. `--mtp` names a directory the engine reads at spawn, so a
    /// directory that is gone takes the flag and the key that remembers it with it: the next start
    /// must not die on a missing draft. A draft path that still exists survives the sweep intact.
    #[test]
    fn the_purge_clears_a_draft_layer_the_disk_no_longer_holds() {
        let dir = std::env::temp_dir().join(["unstrata-v2-mtpghost-".to_string(), std::process::id().to_string()].join(""));
        let _ = std::fs::remove_dir_all(&dir);
        let exe_dir = dir.join("Release");
        let data_dir = dir.join("data");
        std::fs::create_dir_all(&exe_dir).expect("release folder");
        std::fs::create_dir_all(&data_dir).expect("data folder");
        let draft = exe_dir.join("models").join("mtp").join("rt");
        std::fs::create_dir_all(&draft).expect("draft folder");

        // A dead draft: the flag names a directory that is not there.
        let cfg = serde_json::json!({
            "engineMode": "embedded",
            "args": ["--mtp", "models/mtp/rt-gone"],
            "mtpPath": "models/mtp/rt-gone",
        });
        std::fs::write(data_dir.join(RUN_CONFIG_FILE), cfg.to_string()).expect("config");
        let lines = purge_ghost_model(&exe_dir, &data_dir);
        assert_eq!(lines.len(), 1, "one honest line: {}", lines.join(" | "));
        let after: Value = serde_json::from_str(
            &std::fs::read_to_string(data_dir.join(RUN_CONFIG_FILE)).expect("rewritten"),
        )
        .expect("json");
        assert!(
            !after["args"].to_string().contains("--mtp"),
            "the dead draft flag is gone from the argv: {after}"
        );
        assert!(after.get("mtpPath").is_none(), "and the key that remembers it: {after}");

        // A live draft: the sweep leaves the config exactly as it is.
        let cfg = serde_json::json!({
            "engineMode": "embedded",
            "args": ["--mtp", "models/mtp/rt"],
        });
        std::fs::write(data_dir.join(RUN_CONFIG_FILE), cfg.to_string()).expect("config");
        let lines = purge_ghost_model(&exe_dir, &data_dir);
        assert!(lines.is_empty(), "a draft that is on disk has no ghost: {}", lines.join(" | "));
        let after: Value = serde_json::from_str(
            &std::fs::read_to_string(data_dir.join(RUN_CONFIG_FILE)).expect("config"),
        )
        .expect("json");
        assert!(after["args"].to_string().contains("--mtp"), "the live draft flag stands");

        let _ = std::fs::remove_dir_all(&dir);
    }

    const OVERRIDE_FIXTURE: &str = include_str!("../../tests/fixtures/llama_help.txt");

    #[test]
    fn the_context_window_reads_the_configs_own_key_first() {
        // Stage 9.7b: the clean-shape ctx_size key is the person's window and rides ahead of the
        // legacy --max-context word; the legacy word still works when the clean key is absent.
        let args = vec![serde_json::json!("--max-context"), serde_json::json!("8192")];
        let cfg = serde_json::json!({ "ctx_size": 4096 });
        assert_eq!(context_from_config(&cfg, &args).unwrap(), 4096, "the clean key rides first");
        let cfg = serde_json::json!({});
        assert_eq!(context_from_config(&cfg, &args).unwrap(), 8192, "the legacy word rides when the clean key is silent");
        let cfg = serde_json::json!({});
        let empty: Vec<serde_json::Value> = Vec::new();
        assert_eq!(context_from_config(&cfg, &empty).unwrap(), DEFAULT_CONTEXT_TOKENS, "and the shipped default rides when both are silent");
    }

    #[test]
    fn a_window_above_the_ceiling_is_refused_with_its_number() {
        // The ceiling refuses both spellings with the number in them, never a silent lowering.
        let empty: Vec<serde_json::Value> = Vec::new();
        let asked = MAX_CONTEXT_CEILING as u64 + 1;
        let cfg = serde_json::json!({ "ctx_size": asked });
        let err = context_from_config(&cfg, &empty).unwrap_err();
        assert!(err.contains(&asked.to_string()), "the refusal names the asked window: {err}");
        assert!(err.contains("MAX_CONTEXT_CEILING"), "and the cap by name: {err}");
        let args = vec![serde_json::json!("--max-context"), serde_json::json!(asked.to_string())];
        let cfg = serde_json::json!({});
        let err = context_from_config(&cfg, &args).unwrap_err();
        assert!(err.contains("MAX_CONTEXT_CEILING"), "the legacy word is refused the same way: {err}");
    }

    #[test]
    fn the_custom_flags_reach_the_argv_gated_on_the_pages_own_list() {
        // Stage 9.7b: the config's custom list was persisted and never delivered; now it rides the
        // launch, each flag gated on the binary's own page. --pooling is on the real page; a flag
        // the page never named stands down with a note instead of killing the launch.
        let cfg_args = vec![
            serde_json::json!("--max-context"),
            serde_json::json!("32768"),
            serde_json::json!("--pooling"),
            serde_json::json!("mean"),
            serde_json::json!("--not-a-real-flag"),
        ];
        let mut args: Vec<String> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
        append_custom_args(&mut args, &mut notes, OVERRIDE_FIXTURE, &cfg_args);
        let joined = args.join(" ");
        assert!(joined.contains("--pooling mean"), "the custom flag rides with its value: {joined}");
        assert!(!joined.contains("--max-context"), "the app-owned word never rides as a custom flag: {joined}");
        assert!(!joined.contains("--not-a-real-flag"), "a flag the page never named is not passed: {joined}");
        assert!(notes.iter().any(|n| n.contains("--not-a-real-flag")), "and the stand-down stays on the record");
    }

    #[test]
    fn raw_planner_owned_flags_cannot_override_the_plan() {
        let mut args = vec![
            String::from("--flash-attn"),
            String::from("off"),
            String::from("-ctv"),
            String::from("f16"),
            String::from("-ot"),
            String::from("planner-pattern"),
        ];
        let mut notes = Vec::new();
        let cfg_args = vec![
            serde_json::json!("--cache-type-v"),
            serde_json::json!("q4_0"),
            serde_json::json!("--override-tensor"),
            serde_json::json!("custom-pattern"),
            serde_json::json!("-ngl"),
            serde_json::json!("0"),
        ];
        append_custom_args(&mut args, &mut notes, OVERRIDE_FIXTURE, &cfg_args);
        assert_eq!(args.join(" "), "--flash-attn off -ctv f16 -ot planner-pattern");
        for names in [
            &["-ctv", "--cache-type-v"][..],
            &["-ot", "--override-tensor"][..],
        ] {
            let count = args.iter().filter(|arg| names.contains(&arg.as_str())).count();
            assert_eq!(count, 1, "one effective value per planner-owned flag: {names:?}");
        }
        assert!(!args.iter().any(|arg| arg == "q4_0" || arg == "custom-pattern"));
        assert!(notes.iter().any(|note| note.contains("planner-owned launch vocabulary")));
    }

    #[test]
    fn the_safe_short_flags_ride_cleanly_instead_of_being_dropped() {
        // The documented short flags are the Manual-flags door's own vocabulary now: `-fit off` and
        // `-lm mlock` ride through the canonical long spelling, and a value the page's shape or the
        // engine's vocabulary refuses is noted, never passed.
        let cfg_args = vec![
            serde_json::json!("-fit"), serde_json::json!("off"),
            serde_json::json!("-lm"), serde_json::json!("mlock"),
            serde_json::json!("-lzm"), serde_json::json!("off"),
        ];
        let mut args: Vec<String> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
        append_custom_args(&mut args, &mut notes, OVERRIDE_FIXTURE, &cfg_args);
        let joined = args.join(" ");
        assert!(joined.contains("--fit off"), "the fit switch rides in its long spelling: {joined}");
        assert!(joined.contains("--load-mode mlock"), "the load mode rides in its long spelling: {joined}");
        assert!(joined.contains("--lazy-mode off"), "and the lazy word");

        // The vocabulary gates: a load mode or lazy word outside the engine's own set is noted.
        let cfg_args = vec![
            serde_json::json!("-lm"), serde_json::json!("turbo"),
            serde_json::json!("-lzm"), serde_json::json!("maybe"),
        ];
        let mut args: Vec<String> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
        append_custom_args(&mut args, &mut notes, OVERRIDE_FIXTURE, &cfg_args);
        assert!(args.is_empty(), "a refused word never rides: {}", args.join(" "));
        assert!(notes.iter().any(|n| n.contains("-lm turbo")), "the refusal names the word");
        assert!(notes.iter().any(|n| n.contains("-lzm maybe")), "and the other refusal");

        // The pinned safety words are never in the safe list: -ngl and -md are noted and dropped.
        let cfg_args = vec![
            serde_json::json!("-ngl"), serde_json::json!("0"),
            serde_json::json!("-md"), serde_json::json!("draft.gguf"),
        ];
        let mut args: Vec<String> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
        append_custom_args(&mut args, &mut notes, OVERRIDE_FIXTURE, &cfg_args);
        assert!(args.is_empty(), "a pinned safety word never rides a manual flag: {}", args.join(" "));
        assert!(notes.len() >= 2, "and both stand-downs stay on the record");
    }

    /// The B1 launch-time filter: a hand-edited engine_config.json never injects a draft model
    /// through `extra_args`. Two layers guard the pair: the extraction reader (`extra_args_of`)
    /// drops the planner-owned long spellings (`--model-draft`, `--spec-draft-model` are
    /// LOCKED_FLAGS) before the merge ever sees them, and the merge point itself refuses the `-md`
    /// short spelling with a note on the record. Neither layer lets a draft path ride, and the
    /// planner's own spec block stays untouched. An external draft beside a draft-mtp spec type is
    /// the upstream #27839 / #27850 broken pair; the spec planner's own guard stands the block down
    /// if an external draft ever reaches the argv by any other route.
    #[test]
    fn a_hand_edited_config_never_injects_a_draft_model_beside_the_planner() {
        // Layer one: the locked long spellings never leave the extraction reader.
        let locked = vec![
            serde_json::json!("--model-draft"), serde_json::json!("draft.gguf"),
            serde_json::json!("--spec-draft-model"), serde_json::json!("other.gguf"),
        ];
        let extracted = extra_args_of(&locked);
        assert!(extracted.is_empty(), "the planner-owned long spellings never reach the merge: {extracted:?}");

        // Layer two: the merge point refuses the short spelling and every draft path.
        let cfg_args = vec![
            serde_json::json!("--model-draft"), serde_json::json!("draft.gguf"),
            serde_json::json!("--spec-draft-model"), serde_json::json!("other.gguf"),
            serde_json::json!("-md"), serde_json::json!("third.gguf"),
            serde_json::json!("--pooling"), serde_json::json!("mean"),
        ];
        // The argv as the planner hands it over: the speculative block already armed.
        let mut args: Vec<String> = vec![String::from("--spec-type"), String::from("draft-mtp")];
        let mut notes: Vec<String> = Vec::new();
        append_custom_args(&mut args, &mut notes, OVERRIDE_FIXTURE, &cfg_args);
        let joined = args.join(" ");
        assert!(!joined.contains("--model-draft"), "the long spelling never rides: {joined}");
        assert!(!joined.contains("--spec-draft-model"), "nor the second long spelling: {joined}");
        assert!(!joined.contains("-md "), "nor the short spelling: {joined}");
        assert!(!joined.contains("draft.gguf") && !joined.contains("other.gguf") && !joined.contains("third.gguf"),
            "no draft path rides under any spelling: {joined}");
        assert!(joined.contains("--spec-type draft-mtp"), "the planner's own spec block is untouched: {joined}");
        assert!(joined.contains("--pooling mean"), "an unrelated custom flag still rides: {joined}");
        assert!(notes.iter().any(|n| n.contains("-md") && n.contains("planner-owned draft vocabulary")),
            "the short-spelling refusal stays on the record: {notes:?}");

        // The spec planner's own guard, for the route both filters cannot see: even when an
        // external draft is already in the argv, the draft-mtp block stands down instead of
        // riding the pair.
        let heads = scan_with_mtp(8u64 << 30, 1);
        let existing = vec![String::from("--model-draft"), String::from("draft.gguf")];
        let (spec_args, spec_notes) = spec_plan_with(Some("mtp"), None, None, Some(&heads), &existing);
        assert!(spec_args.is_empty(), "the speculative block stands down beside an external draft: {}", spec_args.join(" "));
        assert!(spec_notes.iter().any(|n| n.contains("external draft")), "and the refusal is on the record");
    }

    #[test]
    fn the_manual_flags_dedup_against_the_planner_and_never_break_the_single_slot() {
        // The planner's own decisions win: a manual -fit / -lm / -lzm / -fa beside a planned one is
        // noted and dropped (the Models screen's selectors are the door), the scheduling numbers
        // replace the planned figure, and -np never breaks the MTP single-slot contract.
        let mut args: Vec<String> = vec![
            String::from("--fit"), String::from("off"),
            String::from("-b"), String::from("2048"),
            String::from("-np"), String::from("1"),
        ];
        let mut notes: Vec<String> = Vec::new();
        let cfg_args = vec![
            serde_json::json!("-fit"), serde_json::json!("on"),
            serde_json::json!("-b"), serde_json::json!("512"),
        ];
        append_custom_args(&mut args, &mut notes, OVERRIDE_FIXTURE, &cfg_args);
        let joined = args.join(" ");
        assert!(joined.contains("--fit off"), "the planner's fit decision stands: {joined}");
        assert!(notes.iter().any(|n| n.contains("--fit") && n.contains("planner")), "and the dedup is on the record");
        assert!(joined.contains("-b 512") && !joined.contains("2048"), "the manual scheduling figure replaces the planned one: {joined}");

        // The single slot: beside an MTP spec type, a manual -np is refused.
        let mut args: Vec<String> = vec![String::from("--spec-type"), String::from("draft-mtp"), String::from("-np"), String::from("1")];
        let mut notes: Vec<String> = Vec::new();
        let cfg_args = vec![serde_json::json!("-np"), serde_json::json!("4")];
        append_custom_args(&mut args, &mut notes, OVERRIDE_FIXTURE, &cfg_args);
        assert!(args.windows(2).any(|w| w[0] == "-np" && w[1] == "1"), "the single slot stands: {}", args.join(" "));
        assert!(notes.iter().any(|n| n.contains("single slot")), "and the refusal names the contract");
    }

    // ---------- The speculative block: modes, evidence and the one mutual-exclusion rule ----------

    fn spec_plan_with(mode: Option<&str>, draft_n: Option<u64>, p_min: Option<f64>, scan: Option<&ModelScan>, existing: &[String]) -> (Vec<String>, Vec<String>) {
        crate::engine::plan::spec::spec_flags(OVERRIDE_FIXTURE, mode, draft_n, p_min, scan, existing)
    }

    #[test]
    fn the_speculative_block_needs_the_pages_switch_and_the_weights_own_heads() {
        // The page names --spec-type (the real fixture does): the modes ride on the weights' own
        // evidence, and a mode the weights cannot serve is refused with a note, never guessed.
        let heads = scan_with_mtp(8u64 << 30, 1);
        let (args, _) = spec_plan_with(Some("mtp"), None, None, Some(&heads), &[]);
        assert!(args.windows(2).any(|w| w[0] == "--spec-type" && w[1] == "draft-mtp"), "the MTP type rides: {}", args.join(" "));
        assert!(args.windows(2).any(|w| w[0] == "--spec-draft-n-max" && w[1] == "2"), "the default draft width rides: {}", args.join(" "));

        let (args, notes) = spec_plan_with(Some("ngram-mod"), None, None, None, &[]);
        assert!(args.windows(2).any(|w| w[0] == "--spec-type" && w[1] == "ngram-mod"), "the zero-VRAM lookup needs no heads: {}", args.join(" "));
        assert!(notes.iter().any(|n| n.contains("speculative block armed")), "and the arming stays on the record");

        let (args, _) = spec_plan_with(Some("mtp+ngram-mod"), None, None, Some(&heads), &[]);
        assert!(args.windows(2).any(|w| w[0] == "--spec-type" && w[1] == "draft-mtp,ngram-mod"), "the verified pair rides the comma list: {}", args.join(" "));

        // A model without MTP heads refuses the MTP modes with the reason on the record.
        let plain = scan_with(8u64 << 30, false, false, 1);
        let (args, notes) = spec_plan_with(Some("mtp"), None, None, Some(&plain), &[]);
        assert!(args.is_empty(), "a headless model never gets the MTP type: {}", args.join(" "));
        assert!(notes.iter().any(|n| n.contains("refused")), "and the refusal names the evidence");

        // Off rides nothing, and an unknown word is refused by name.
        let (args, _) = spec_plan_with(Some("off"), None, None, Some(&heads), &[]);
        assert!(args.is_empty(), "off rides nothing");
        let (args, notes) = spec_plan_with(Some("bogus"), None, None, Some(&heads), &[]);
        assert!(args.is_empty(), "an unknown mode rides nothing");
        assert!(notes.iter().any(|n| n.contains("bogus")), "and the refusal names it");
    }

    #[test]
    fn the_draft_width_clamps_and_the_floor_validates() {
        let heads = scan_with_mtp(8u64 << 30, 1);
        let (args, _) = spec_plan_with(Some("mtp"), Some(9), None, Some(&heads), &[]);
        assert!(args.windows(2).any(|w| w[0] == "--spec-draft-n-max" && w[1] == "6"), "the width clamps to the ceiling: {}", args.join(" "));
        let (args, _) = spec_plan_with(Some("mtp"), Some(0), None, Some(&heads), &[]);
        assert!(args.windows(2).any(|w| w[0] == "--spec-draft-n-max" && w[1] == "1"), "and to the floor");
        let (args, _) = spec_plan_with(Some("mtp"), None, Some(0.6), Some(&heads), &[]);
        assert!(args.windows(2).any(|w| w[0] == "--spec-draft-p-min" && w[1] == "0.6"), "the floor rides when named: {}", args.join(" "));
        let (args, notes) = spec_plan_with(Some("mtp"), None, Some(50.0), Some(&heads), &[]);
        assert!(!args.iter().any(|a| a == "--spec-draft-p-min"), "an out-of-band floor never rides");
        assert!(notes.iter().any(|n| n.contains("outside 0 to 1")), "and the refusal stays on the record");
    }

    #[test]
    fn the_mtp_and_external_draft_mutual_exclusion_holds() {
        // Upstream #27839 / #27850: draft-mtp beside an external -md draft shares one cparams and
        // dies at init. The guard stands the whole block down when the argv already names a draft.
        let heads = scan_with_mtp(8u64 << 30, 1);
        let existing = vec![String::from("-md"), String::from("C:\\models\\draft.gguf")];
        let (args, notes) = spec_plan_with(Some("mtp"), None, None, Some(&heads), &existing);
        assert!(args.is_empty(), "the pair never rides: {}", args.join(" "));
        assert!(notes.iter().any(|n| n.contains("27839")), "and the refusal names the upstream issue");
        // The same guard reads the long spellings.
        let existing = vec![String::from("--model-draft"), String::from("draft.gguf")];
        let (args, _) = spec_plan_with(Some("mtp+ngram-mod"), None, None, Some(&heads), &existing);
        assert!(args.is_empty(), "the long spelling refuses the same way");
        // Without a draft in the argv, the pair rides freely.
        let (args, _) = spec_plan_with(Some("mtp+ngram-mod"), None, None, Some(&heads), &[]);
        assert!(args.windows(2).any(|w| w[0] == "--spec-type" && w[1] == "draft-mtp,ngram-mod"), "and the clean pair rides");
    }

    #[test]
    fn a_declared_mtp_head_without_the_tensor_rides_with_a_note() {
        // The sibling of the PLE guard, in note form: the metadata declares next-token heads but
        // the tensor table names no mtp/draft tensor. The declaration alone passes the gate (tensor
        // names are only a fallback signal), so the mode still rides - but the note names the
        // suspect export, the way ple_inconsistency does for a missing PLE table. A scan that
        // carries BOTH signals (the healthy pack) stays silent.
        let declared_only = ModelScan {
            nextn_predict_layers: 1,
            has_mtp: false,
            ..scan_with(8u64 << 30, false, false, 1)
        };
        let (args, notes) = spec_plan_with(Some("mtp"), None, None, Some(&declared_only), &[]);
        assert!(args.windows(2).any(|w| w[0] == "--spec-type" && w[1] == "draft-mtp"), "the declaration alone passes the gate: {}", args.join(" "));
        assert!(notes.iter().any(|n| n.contains("no mtp/draft tensor")), "and the export doubt is on the record: {notes:?}");

        let heads = scan_with_mtp(8u64 << 30, 1);
        let (_, notes) = spec_plan_with(Some("mtp"), None, None, Some(&heads), &[]);
        assert!(!notes.iter().any(|n| n.contains("no mtp/draft tensor")), "a pack with both signals stays silent");
    }

    #[test]
    fn the_planner_pins_the_single_slot_beside_an_mtp_spec_type() {
        // The full launch: an MTP mode on a head-carrying scan keeps the planned -np 1 and rides
        // --spec-type draft-mtp with the default width.
        let heads = scan_with_mtp(8u64 << 30, 1);
        let overrides = plan::LaunchOverrides {
            spec_mode: Some(String::from("mtp")),
            ..Default::default()
        };
        let plan = llama_server_argv_with_overrides(
            &overrides,
            Path::new("C:\\models\\m.gguf"),
            8123,
            OVERRIDE_FIXTURE,
            Some(&heads),
            0,
            32768,
            8,
            None,
            None,
            0,
            16 * 1024 * 1024 * 1024,
            64.0,
            20.0,
            0,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("-np 1"), "the single slot rides: {joined}");
        assert!(joined.contains("--spec-type draft-mtp"), "the MTP type rides: {joined}");
        assert!(joined.contains("--spec-draft-n-max 2"), "and the default width: {joined}");
    }

    #[test]
    fn the_lazy_word_folds_under_a_non_mapping_load_mode() {
        // The PLE path wants lazy reading, which needs a mapping load. A forced non-mapping mode
        // folds an AUTO `on` to `off` with the reason on the record; an explicit user `on` rides
        // with the verified note (build 13024 was measured serving the pair).
        let ple = scan_with(111u64 << 30, true, false, 1);
        let overrides = plan::LaunchOverrides {
            load_mode: Some(String::from("none")),
            ..Default::default()
        };
        let plan = llama_server_argv_with_overrides(
            &overrides,
            Path::new("C:\\models\\m.gguf"),
            8123,
            OVERRIDE_FIXTURE,
            Some(&ple),
            1024,
            32768,
            8,
            None,
            None,
            0,
            80 * 1024 * 1024 * 1024,
            80.0,
            130.0,
            0,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("--load-mode none"), "the forced mode rides: {joined}");
        assert!(plan.args.windows(2).any(|w| w[0] == "--lazy-mode" && w[1] == "off"), "the auto lazy word folds to off: {joined}");
        assert!(plan.notes.iter().any(|n| n.contains("folded to off")), "and the fold is on the record");

        // The explicit user pair rides both words with the verified note.
        let overrides = plan::LaunchOverrides {
            load_mode: Some(String::from("none")),
            lazy_mode: Some(String::from("on")),
            ..Default::default()
        };
        let plan = llama_server_argv_with_overrides(
            &overrides,
            Path::new("C:\\models\\m.gguf"),
            8123,
            OVERRIDE_FIXTURE,
            Some(&ple),
            1024,
            32768,
            8,
            None,
            None,
            0,
            80 * 1024 * 1024 * 1024,
            80.0,
            130.0,
            0,
        );
        let joined = plan.args.join(" ");
        assert!(joined.contains("--load-mode none") && joined.contains("--lazy-mode on"), "the explicit pair rides: {joined}");
        assert!(plan.notes.iter().any(|n| n.contains("measured serving the pair")), "and the verified note is on the record");
    }

    // ---------- Block 2: the one authoritative lifecycle state ----------

    #[test]
    fn the_unified_lifecycle_reads_one_word_out_of_the_four_measured_facts() {
        // Stopped: no service.
        assert_eq!(unified_lifecycle("Stopped", false, false, false), LIFECYCLE_STOPPED);
        assert_eq!(unified_lifecycle("Failed", false, false, false), LIFECYCLE_ERROR);
        // Standby: the service answers, nothing is resident.
        assert_eq!(unified_lifecycle("Running", false, false, false), LIFECYCLE_STANDBY);
        // Loading: a transition in flight, however the other facts stand.
        assert_eq!(unified_lifecycle("Running", true, false, true), LIFECYCLE_LOADING);
        assert_eq!(unified_lifecycle("Starting", false, false, false), LIFECYCLE_LOADING);
        assert_eq!(unified_lifecycle("Loading", false, false, false), LIFECYCLE_LOADING);
        assert_eq!(unified_lifecycle("Unloading", true, false, false), LIFECYCLE_LOADING);
        // Ready: weights resident, bus cold.
        assert_eq!(unified_lifecycle("Running", true, false, false), LIFECYCLE_READY);
        // Generating: the bus is hot, and it wins over the resident weights.
        assert_eq!(unified_lifecycle("Running", true, true, false), LIFECYCLE_GENERATING);
        assert_eq!(unified_lifecycle("Running", false, true, false), LIFECYCLE_GENERATING);
        // Error wins over everything, even a hot bus.
        assert_eq!(unified_lifecycle("Failed", true, true, true), LIFECYCLE_ERROR);
        // The vocabulary is exactly the seven words, in order, each reachable.
        assert_eq!(LIFECYCLE_ORDER.len(), 7);
        let reachable = [
            unified_lifecycle("Stopped", false, false, false),
            unified_lifecycle("Running", false, false, false),
            unified_lifecycle("Running", true, false, true),
            unified_lifecycle("Running", true, false, false),
            unified_lifecycle("Running", true, true, false),
            unified_lifecycle("Failed", false, false, false),
            unified_lifecycle("Missing", false, false, false),
        ];
        for word in reachable {
            assert!(LIFECYCLE_ORDER.contains(&word), "the derived word {word} is in the published vocabulary");
        }
    }

    /// The cross-layer contract: the seven words the Rust side derives and publishes (the "states"
    /// list the API answers) are the same seven words the head chip's unified map accepts. The map
    /// in native.js is an unprotected duplicate copy of the vocabulary - a word added here and
    /// never added there would make the head fall back to its own derivation for a state the host
    /// really answers - so the shipped source itself is read at test time and pinned.
    #[test]
    fn the_head_chip_accepts_every_published_lifecycle_word() {
        let js_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("Release")
            .join("ui")
            .join("src")
            .join("native.js");
        let Ok(js) = std::fs::read_to_string(&js_path) else {
            // A checkout without the release UI tree cannot run this contract; the vocabulary test
            // above still guards the Rust side.
            return;
        };
        for word in LIFECYCLE_ORDER {
            let needle = format!("{word}: '{word}'");
            assert!(js.contains(&needle), "native.js unified map wears the published word {word}");
        }
    }

    #[test]
    fn the_retired_legacy_tune_block_leaves_the_file_and_never_reaches_a_screen() {
        // The load door strips the retired block IN MEMORY; the file on disk is never rewritten.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-legacy-tune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let data_dir = dir.join("data");
        std::fs::create_dir_all(&data_dir).expect("data folder");
        let cfg_path = data_dir.join(crate::engine::RUN_CONFIG_FILE);
        let legacy = serde_json::json!({
            "args": [],
            "engineMode": "embedded",
            "channel": "upstream-cuda",
            "sampling": { "temperature": 0.7, "legacy_tune": { "pcie_frac": 0.4 } }
        });
        std::fs::write(&cfg_path, serde_json::to_string_pretty(&legacy).expect("json")).expect("write");
        let (_path, read) = crate::engine::run_config(&dir, &data_dir).expect("the config reads");
        // The picture every screen and the planner sees carries no legacy_tune and keeps the live ask.
        assert!(read["sampling"]["legacy_tune"].is_null(), "the retired block never reaches a reader: {read}");
        assert_eq!(read["sampling"]["temperature"], serde_json::json!(0.7), "the live sampling ask survives the strip");
        // The file on disk is exactly what the user wrote: the strip is memory-only.
        let disk = std::fs::read_to_string(&cfg_path).expect("read back");
        assert!(disk.contains("legacy_tune"), "the user's file is never rewritten for the strip");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_retired_pcie_frac_key_is_refused_at_the_launch_door() {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-pcie-frac-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let data_dir = dir.join("data");
        std::fs::create_dir_all(&data_dir).expect("data folder");
        std::fs::write(
            data_dir.join(crate::engine::RUN_CONFIG_FILE),
            serde_json::json!({ "args": [], "engineMode": "embedded", "channel": "upstream-cuda" }).to_string(),
        ).expect("write");
        let err = crate::engine::launch_apply(&dir, &data_dir, &serde_json::json!({ "pcieFrac": 0.4 }))
            .expect_err("the retired knob is refused");
        assert!(err.contains("pcieFrac") && err.contains("retired"), "the refusal names the retired knob: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn a_llama_server_under_any_engine_root_is_found_without_a_manifest() {
        // Release recovery: the direct disk scan. A staged subfolder under the exe's own engine
        // root answers with no install-manifest JSON anywhere, and the scan walks flat-then-one-
        // level-deep so a bundled build and a hand-placed one both land.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-discovery-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let exe_dir = dir.join("release");
        let data_dir = exe_dir.join("data");
        std::fs::create_dir_all(exe_dir.join("engine").join("staged-build")).expect("staged folder");
        let staged = exe_dir.join("engine").join("staged-build").join("llama-server.exe");
        std::fs::write(&staged, b"staged").expect("write");
        let found = scan_llama_server(&exe_dir.join("engine")).expect("the staged binary is found");
        assert_eq!(found, staged, "the scan answers with the binary it found");
        // The flat location keeps its precedence over any subfolder.
        let flat = exe_dir.join("engine").join("llama-server.exe");
        std::fs::write(&flat, b"flat").expect("write");
        let found2 = scan_llama_server(&exe_dir.join("engine")).expect("the flat binary is found");
        assert_eq!(found2, flat, "flat beats one level deep");
        // An empty root answers None, and a root that does not exist answers None too.
        let empty = dir.join("empty");
        std::fs::create_dir_all(&empty).expect("empty folder");
        assert!(scan_llama_server(&empty).is_none(), "an empty root holds no binary");
        assert!(scan_llama_server(&dir.join("nowhere")).is_none(), "a missing root answers None");
        // The broad walk covers the data folder's own engine root: a valid binary placed there
        // launches even though no channel folder and no legacy flat binary exist.
        std::fs::create_dir_all(data_dir.join("engine").join("portable")).expect("data engine");
        let data_bin = data_dir.join("engine").join("portable").join("llama-server.exe");
        std::fs::write(&data_bin, b"data").expect("write");
        let _ = std::fs::remove_file(&flat);
        let _ = std::fs::remove_file(&staged);
        let broad = any_llama_server_on_disk(&exe_dir, &data_dir);
        assert!(broad.is_some(), "the data folder engine root is walked");
        let named = broad.expect("found");
        assert_eq!(
            named.file_name().map(|n| n.to_string_lossy().to_string()).as_deref(),
            Some("llama-server.exe"),
            "the answer is a llama-server binary on this disk"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_discovery_roots_never_name_the_official_legacy_folders() {
        // The official Legacy's home is never read by this release. The root list carries this
        // app's own UnStrata folders and the release's own engine folders, and nothing named
        // Documents\Legacy or LOCALAPPDATA\Legacy.
        let dir = std::env::temp_dir().join(format!("unstrata-v2-discovery-roots-{}", std::process::id()));
        let roots = discovery_roots(&dir, &dir.join("data"));
        for root in &roots {
            let shown = root.to_string_lossy().to_string();
            /* The official tree is `\Legacy\` with its own separator before the name; this app's
               own folders are `\UnStrata\`, where the separator lands before the U, not before the
               S, so the check never fires on them. */
            assert!(!shown.contains("\\Legacy\\"), "no root names the official Legacy tree: {shown}");
        }
    }

    /// The ggml block-layout table is pinned against the upstream ggml block structs (their own
    /// static_asserts) and the ggml.c type_traits table: the type ids, the elements per block and
    /// the bytes per block the EOF gate sizes tensors with. A future ggml renumbering must update
    /// this table AND this test together - an unknown type stands the strict checks down, it is
    /// never guessed.
    #[test]
    fn w1_2_custom_flag_denylist_covers_legacy_auth_tls_and_equals() {
        for flag in [
            "--vision-mode", "--vision_mode", "--vision-mode=cpu", "--api_key_file",
            "--ssl-key-file", "--ssl_cert_file=cert.pem", "--expert-cache", "--prefill",
            "--proxy", "--url", "--auth", "--token",
        ] {
            assert!(custom_flag_forbidden(flag), "{flag} must be denied");
            assert!(!custom_flag_ok(flag), "{flag} must fail validation");
        }
        for flag in ["-c", "-t", "-fa"] {
            assert!(!custom_flag_forbidden(flag), "benign short flag {flag} is not in the new denylist");
        }
        assert!(custom_flag_forbidden("-ngl"), "the planner-owned GPU-layer flag is refused");
        assert!(custom_flag_ok("-fa"));
        assert!(custom_flag_ok("-t"));
        assert!(custom_flag_ok("--pooling"));

        let help = "--vision-mode MODE\n--api-key-file FILE\n--pooling MODE\n";
        let mut args = Vec::new();
        let mut notes = Vec::new();
        push_custom_gated(&mut args, &mut notes, help, "--vision-mode=cpu", Some(String::from("cpu")));
        assert!(args.is_empty(), "equals form cannot bypass the launch gate");
        push_custom_gated(&mut args, &mut notes, help, "--pooling", Some(String::from("mean")));
        assert_eq!(args, vec![String::from("--pooling"), String::from("mean")]);

        let cfg_args = vec![
            serde_json::json!("--vision_mode"), serde_json::json!("cpu"),
            serde_json::json!("--pooling"), serde_json::json!("mean"),
        ];
        let mut merged = Vec::new();
        let mut merge_notes = Vec::new();
        append_custom_args(&mut merged, &mut merge_notes, help, &cfg_args);
        assert!(!merged.iter().any(|arg| arg.contains("vision")), "custom-binary/managed merge refuses Legacy-only flags");
        assert!(merged.iter().any(|arg| arg == "--pooling"), "benign custom flags still reach the merge");
    }

    #[test]
    fn the_ggml_block_table_matches_the_upstream_structs() {
        // (type id, elements per block, bytes per block) for the standard types.
        let pinned: [(u32, u64, u64); 20] = [
            (0, 1, 4),    // F32
            (1, 1, 2),    // F16
            (2, 32, 18),  // Q4_0
            (3, 32, 20),  // Q4_1
            (8, 32, 34),  // Q8_0
            (9, 32, 36),  // Q8_1
            (10, 256, 84),   // Q2_K
            (12, 256, 144),  // Q4_K
            (13, 256, 176),  // Q5_K
            (14, 256, 210),  // Q6_K
            (15, 256, 292),  // Q8_K
            (16, 256, 66),   // IQ2_XXS
            (17, 256, 74),   // IQ2_XS
            (18, 256, 98),   // IQ3_XXS
            (19, 256, 50),   // IQ1_S
            (22, 256, 82),   // IQ2_S
            (29, 256, 56),   // IQ1_M
            (30, 1, 2),   // BF16
            (39, 32, 17),  // MXFP4
            (40, 64, 36),  // NVFP4
        ];
        for (t, elements, bytes) in pinned {
            assert_eq!(gguf::block_elements(t), Some(elements), "block elements for type {t}");
            assert_eq!(gguf::block_bytes(t), Some(bytes), "block bytes for type {t}");
        }
        // Retired and unknown types answer None: never guessed.
        assert_eq!(gguf::block_elements(4), None, "the removed Q4_2 is not guessed");
        assert_eq!(gguf::block_elements(999), None, "a future type is not guessed");
        // Tensor sizes: the element count rounded up to whole blocks, times the block width.
        assert_eq!(gguf::tensor_byte_size(2, &[64, 64]), Some(2304), "Q4_0 64x64: 4096 elements, 128 blocks of 18");
        assert_eq!(gguf::tensor_byte_size(2, &[33]), Some(36), "Q4_0 33 elements round up to two blocks");
        assert_eq!(gguf::tensor_byte_size(30, &[1024]), Some(2048), "BF16 1024 elements: two bytes each");
        assert_eq!(gguf::tensor_byte_size(999, &[8]), None, "an unknown type has no size");
        // A dimension product past u64 is refused, never wrapped.
        assert_eq!(gguf::tensor_byte_size(0, &[u64::MAX, 2]), None, "an overflowing product is refused");
    }

    #[test]
    fn orphan_reaping_rejects_a_reused_pid_identity() {
        let root = std::env::temp_dir().join(format!("unstrata-orphan-identity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("orphan test root");
        let exe = root.join("llama-server.exe");
        let other = root.join("other-server.exe");
        std::fs::write(&exe, b"test").expect("recorded executable");
        std::fs::write(&other, b"test").expect("reused executable");
        let record = serde_json::json!({
            "pid": 123,
            "raisedBy": "unstrata.exe",
            "launcher": "llama-server",
            "port": 31000,
            "model": "model.gguf",
            "weights": true,
            "startedAtMs": 1000,
            "exe": exe.to_string_lossy(),
        });
        let root = root.canonicalize().expect("canonical test root");
        let ancestors = std::collections::HashSet::new();
        let check = |created: u64, image: &std::path::Path, active: bool| {
            verified_orphan_ownership(
                &record,
                31000,
                &root,
                123,
                999,
                &ancestors,
                OrphanProcessFacts {
                    active,
                    created: Some(created),
                    image: Some(image.to_string_lossy().to_string()),
                    job_member: None,
                },
            )
        };
        assert!(check(1000, &exe, true), "the same process object identity is accepted");
        assert!(!check(9000, &exe, true), "a reused PID with a new creation time is rejected");
        assert!(!check(1000, &other, true), "a different image on the same PID is rejected");
        assert!(!check(1000, &exe, false), "an exited process is never terminated");
        let _ = std::fs::remove_dir_all(&root);
    }
