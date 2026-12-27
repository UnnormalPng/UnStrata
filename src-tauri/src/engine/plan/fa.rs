//! Flash Attention value detection: the page decides the spelling and whether a value rides.
use crate::engine::moe_plan;

/// Flash Attention for launches whose page names it (Performance Package 2 pairs every KV preset
/// with `-fa on`). Newer llama.cpp pages show `--flash-attn` as a mode switch with an `on` value;
/// older ones take the bare switch. The value rides only when the page itself shows the word, so a
/// launch never hands a boolean parser a stray `on`. An argv that already named either spelling is
/// left exactly as written.
///
/// Stage 9.7b: `chosen` is the run config's own flash-attn word (on, off or auto). When it is set
/// it rides ahead of the auto arm - a mode page takes the word verbatim, and a bare switch can only
/// express `on`, so `off` or `auto` on a bare page stands down with a note instead of handing the
/// parser a stray neighbour. When it is None the auto arm decides exactly as before.
pub fn fa_plan(help: &str, argv: &[String], chosen: Option<&str>) -> (Vec<String>, String) {
    if argv.iter().any(|held| held == "--flash-attn" || held == "-fa") {
        return (Vec::new(), String::from("flash attention: the argv already named it"));
    }
    for flag in ["--flash-attn", "-fa"] {
        if moe_plan::help_supports(help.to_string(), flag.to_string()) {
            /* The value detection has to recognise EVERY spelling the real pages carry, because a
               bare `--flash-attn` swallows whatever flag follows it as its value - the live llama-server
               answered "unknown value for --flash-attn: '--jinja'" when the page printed the bracket
               list `[on|off|auto]` and this check only knew `[on]`, `(on)`, `on, off` and `on off auto`.
               The bracket-pipe form and the MODE word are added so no page shape can hand the parser a
               boolean switch with a stolen neighbour. */
            let wants_value = help.lines().any(|line| {
                line.contains(flag)
                    && (line.contains("[on]")
                        || line.contains("[on|")
                        || line.contains("(on)")
                        || line.contains("on, off")
                        || line.contains("on off auto")
                        || line.contains("MODE"))
            });
            if let Some(mode) = chosen {
                if !matches!(mode, "on" | "off" | "auto") {
                    return (Vec::new(), format!("flash attention: {mode} is not on, off or auto, so the switch is not passed"));
                }
                if wants_value {
                    let note = format!("flash attention: the run config chose {mode}");
                    return (vec![flag.to_string(), String::from(mode)], note);
                }
                if mode == "on" {
                    let note = String::from("flash attention armed: the run config chose on and the page names a bare switch");
                    return (vec![flag.to_string()], note);
                }
                let note = format!("flash attention: the page names only a bare switch, so {mode} cannot ride and the default stays");
                return (Vec::new(), note);
            }
            let mut args: Vec<String> = vec![flag.to_string()];
            if wants_value {
                args.push(String::from("on"));
            }
            let note = format!("flash attention armed: {}", args.join(" "));
            return (args, note);
        }
    }
    (Vec::new(), String::from("flash attention: this engine's page never named it"))
}

#[cfg(test)]
mod tests {
    use super::fa_plan;

    #[test]
    fn flash_attention_rides_with_a_value_only_when_the_page_shows_one() {
        // Performance Package 2: every KV preset pairs with flash attention, but the spelling comes
        // from the page - a mode switch gets `on`, a boolean switch gets nothing, and a written
        // choice is never touched.
        let mode_page = "  --flash-attn MODE   enable Flash Attention (default: auto) [on, off, auto]\n";
        let (args, _note) = fa_plan(mode_page, &[], None);
        assert_eq!(args, vec!["--flash-attn", "on"], "the mode switch is told which mode");
        let bare_page = "  --flash-attn   enable flash attention\n";
        let (args, _note) = fa_plan(bare_page, &[], None);
        assert_eq!(args, vec!["--flash-attn"], "a boolean switch gets no stray value");
        let argv = vec![String::from("--flash-attn"), String::from("off")];
        let (args, note) = fa_plan(mode_page, &argv, None);
        assert!(args.is_empty(), "a written choice is left exactly as written");
        assert!(note.contains("already named"), "and the note says why: {note}");
        let (args, _note) = fa_plan("usage: nothing here", &[], None);
        assert!(args.is_empty(), "a page that never named it gets no flag");
    }

    #[test]
    fn the_real_flash_attn_page_shape_gets_its_value() {
        // The live llama.cpp help prints the switch as `-fa, --flash-attn [on|off|auto]`. The old
        // detection knew `[on]`, `(on)`, `on, off` and `on off auto` but NOT the bracket-pipe list, so
        // it emitted a bare `--flash-attn` and the next flag (--jinja) was swallowed as its value -
        // the server answered "unknown value for --flash-attn: '--jinja'" and died before loading.
        let real_page = "  -fa,   --flash-attn [on|off|auto]       set Flash Attention use ('on', 'off', or 'auto', default: 'auto')\n";
        let (args, _note) = fa_plan(real_page, &[], None);
        assert_eq!(args, vec!["--flash-attn", "on"], "the bracket-pipe page is a mode switch and gets its value");
        let (args, _note) = fa_plan(real_page, &[String::from("--jinja")], None);
        assert_eq!(args, vec!["--flash-attn", "on"], "the value never collides with a neighbouring flag");
    }

    #[test]
    fn the_run_configs_own_choice_rides_ahead_of_the_auto_arm() {
        // Stage 9.7b: the config's flash-attn word is the person's own decision and outranks the
        // auto arm. A mode page takes the word verbatim; a bare switch can only express `on`; a word
        // outside the page's list never rides.
        let real_page = "  -fa,   --flash-attn [on|off|auto]       set Flash Attention use ('on', 'off', or 'auto', default: 'auto')\n";
        let (args, _note) = fa_plan(real_page, &[], Some("off"));
        assert_eq!(args, vec!["--flash-attn", "off"], "the config's off rides the mode switch");
        let (args, _note) = fa_plan(real_page, &[], Some("auto"));
        assert_eq!(args, vec!["--flash-attn", "auto"], "and so does auto");
        let bare_page = "  --flash-attn   enable flash attention\n";
        let (args, _note) = fa_plan(bare_page, &[], Some("on"));
        assert_eq!(args, vec!["--flash-attn"], "a bare switch still takes on");
        let (args, note) = fa_plan(bare_page, &[], Some("off"));
        assert!(args.is_empty(), "a bare switch cannot express off, so nothing rides");
        assert!(note.contains("bare switch"), "and the note says why: {note}");
        let (args, note) = fa_plan(real_page, &[], Some("sometimes"));
        assert!(args.is_empty(), "a word outside the page's list is never passed");
        assert!(note.contains("not on, off or auto"), "the note names the fault: {note}");
        let argv = vec![String::from("--flash-attn"), String::from("off")];
        let (args, note) = fa_plan(real_page, &argv, Some("on"));
        assert!(args.is_empty(), "a written choice is still left exactly as written");
        assert!(note.contains("already named"), "and the note says why: {note}");
    }
}