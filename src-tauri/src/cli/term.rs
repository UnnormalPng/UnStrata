use std::io::{self, IsTerminal, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorDepth {
    None,
    Ansi16,
    Ansi256,
    TrueColor,
}

#[derive(Clone, Copy, Debug)]
pub enum Role {
    Steel,
    Accent,
    Plan,
    Edit,
    Think,
    Ok,
    Err,
}

#[derive(Clone, Copy, Debug)]
pub struct Theme {
    pub depth: ColorDepth,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnsiState {
    Normal,
    Esc,
    EscIntermediate,
    Csi,
    OscString,
    OscEsc,
}

pub struct AnsiStripper {
    state: AnsiState,
    seq_len: usize,
}

impl AnsiStripper {
    pub fn new() -> Self {
        Self { state: AnsiState::Normal, seq_len: 0 }
    }

    pub fn push(&mut self, text: &str) -> String {
        let mut out = String::new();
        for ch in text.chars() {
            self.push_char(ch, &mut out);
        }
        out
    }

    fn enter(&mut self, state: AnsiState) {
        self.state = state;
        self.seq_len = 0;
    }

    fn bump_seq(&mut self) {
        self.seq_len = self.seq_len.saturating_add(1);
        if self.seq_len >= 4096 {
            self.state = AnsiState::Normal;
        }
    }

    fn normal_c1(&mut self, ch: char) {
        match ch {
            '\u{009B}' => self.enter(AnsiState::Csi),
            '\u{009D}' | '\u{0090}' | '\u{0098}' | '\u{009E}' | '\u{009F}' => {
                self.enter(AnsiState::OscString)
            }
            _ => self.enter(AnsiState::Normal),
        }
    }

    fn push_char(&mut self, ch: char, out: &mut String) {
        let is_c1 = ('\u{0080}'..='\u{009F}').contains(&ch);
        let is_bidi = ('\u{202A}'..='\u{202E}').contains(&ch)
            || ('\u{2066}'..='\u{2069}').contains(&ch)
            || ch == '\u{061C}';
        let printable_nonascii = ch > '\u{009F}' && !is_bidi;
        match self.state {
            AnsiState::Normal => match ch {
                '\n' | '\t' => out.push(ch),
                '\x1B' => self.enter(AnsiState::Esc),
                '\u{009B}' => self.enter(AnsiState::Csi),
                '\u{009D}' | '\u{0090}' | '\u{0098}' | '\u{009E}' | '\u{009F}' => {
                    self.enter(AnsiState::OscString)
                }
                _ if ch <= '\u{001F}' || ch == '\u{007F}' || is_c1 || is_bidi => {}
                _ => out.push(ch),
            },
            AnsiState::Esc => {
                if ch == '\x1B' {
                    return;
                }
                match ch {
                    '[' => {
                        self.enter(AnsiState::Csi);
                        return;
                    }
                    ']' | 'P' | 'X' | '^' | '_' => {
                        self.enter(AnsiState::OscString);
                        return;
                    }
                    '\x20'..='\x2F' => {
                        self.enter(AnsiState::EscIntermediate);
                        return;
                    }
                    '\x30'..='\x7E' => {
                        self.state = AnsiState::Normal;
                        return;
                    }
                    '\x18' | '\x1A' => {
                        self.state = AnsiState::Normal;
                        return;
                    }
                    '\n' | '\t' => {
                        self.state = AnsiState::Normal;
                        out.push(ch);
                        return;
                    }
                    _ if printable_nonascii => {
                        self.state = AnsiState::Normal;
                        out.push(ch);
                        return;
                    }
                    _ if is_c1 => {
                        self.normal_c1(ch);
                        return;
                    }
                    _ => {
                        self.state = AnsiState::Normal;
                        return;
                    }
                }
            }
            AnsiState::EscIntermediate | AnsiState::Csi => {
                let intermediate = matches!(self.state, AnsiState::EscIntermediate)
                    && ('\x20'..='\x2F').contains(&ch);
                let parameter = matches!(self.state, AnsiState::Csi)
                    && (('\x20'..='\x2F').contains(&ch) || ('\x30'..='\x3F').contains(&ch));
                if intermediate || parameter {
                    self.bump_seq();
                    return;
                }
                if matches!(self.state, AnsiState::Csi) && ('\x40'..='\x7E').contains(&ch) {
                    self.state = AnsiState::Normal;
                    return;
                }
                if matches!(self.state, AnsiState::EscIntermediate) && ('\x30'..='\x7E').contains(&ch) {
                    self.state = AnsiState::Normal;
                    return;
                }
                match ch {
                    '\x1B' => self.state = AnsiState::Esc,
                    '\x18' | '\x1A' => self.state = AnsiState::Normal,
                    '\n' | '\t' => {
                        self.state = AnsiState::Normal;
                        out.push(ch);
                    }
                    _ if printable_nonascii => {
                        self.state = AnsiState::Normal;
                        out.push(ch);
                    }
                    _ if is_c1 => self.normal_c1(ch),
                    _ => self.bump_seq(),
                }
            }
            AnsiState::OscString => {
                if ch == '\n' {
                    self.enter(AnsiState::Normal);
                    out.push('\n');
                } else if matches!(ch, '\x07' | '\u{009C}' | '\x18' | '\x1A') {
                    self.enter(AnsiState::Normal);
                } else if ch == '\x1B' {
                    self.state = AnsiState::OscEsc;
                } else {
                    self.bump_seq();
                }
            }
            AnsiState::OscEsc => match ch {
                '\\' => self.enter(AnsiState::Normal),
                '\x1B' => {}
                _ => {
                    self.state = AnsiState::Esc;
                    self.push_char(ch, out);
                }
            },
        }
    }
}

pub fn sanitize_terminal_text(s: &str) -> String {
    AnsiStripper::new().push(s)
}

const BANNER_W: usize = 56;
const BANNER_ROWS: [&str; 5] = [
    r#"   __  __         _____   __                 __         "#,
    r#"  / / / / ____   / ___/  / /_  ___  ____ _  / /_  ____ _"#,
    r#" / / / / / __ \  \__ \  / __/ / _/ / __ `/ / __/ / __ `/"#,
    r#"/ /_/ / / / / / ___/ / / /_  / /  / /_/ / / /_  / /_/ / "#,
    r#"\____/ /_/ /_/ /____/  \__/ /_/   \__,_/  \__/  \__,_/  "#,
];

impl Theme {
    pub fn detect() -> Self {
        if !io::stdout().is_terminal() {
            return Self { depth: ColorDepth::None };
        }
        // The line editor uses cursor controls even when color output is disabled.
        #[cfg(windows)]
        let vt_ok = enable_vt_mode();
        if std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()) {
            return Self { depth: ColorDepth::None };
        }
        let term_env = std::env::var("TERM").unwrap_or_default().to_ascii_lowercase();
        if term_env == "dumb" {
            return Self { depth: ColorDepth::None };
        }
        #[cfg(windows)]
        if !vt_ok {
            return Self { depth: ColorDepth::None };
        }
        let colorterm = std::env::var("COLORTERM").unwrap_or_default().to_ascii_lowercase();
        let term_prog = std::env::var("TERM_PROGRAM").unwrap_or_default().to_ascii_lowercase();
        let truecolor = colorterm.contains("truecolor")
            || colorterm.contains("24bit")
            || std::env::var_os("WT_SESSION").is_some()
            || matches!(
                term_prog.as_str(),
                "vscode" | "wezterm" | "iterm.app" | "alacritty" | "hyper"
            );
        let depth = if truecolor {
            ColorDepth::TrueColor
        } else if term_env.contains("256color") || colorterm.contains("256") {
            ColorDepth::Ansi256
        } else {
            ColorDepth::Ansi16
        };
        Self { depth }
    }

    pub fn unicode(&self) -> bool {
        self.depth != ColorDepth::None
    }

    fn fg(self, role: Role) -> &'static str {
        match (self.depth, role) {
            (ColorDepth::None, _) => "",
            (ColorDepth::TrueColor, Role::Steel) => "\x1b[38;2;130;130;138m",
            (ColorDepth::TrueColor, Role::Accent) => "\x1b[38;2;255;255;255m",
            (ColorDepth::TrueColor, Role::Plan) => "\x1b[38;2;222;222;228m",
            (ColorDepth::TrueColor, Role::Edit) => "\x1b[38;2;242;242;246m",
            (ColorDepth::TrueColor, Role::Think) => "\x1b[38;2;196;196;204m",
            (ColorDepth::TrueColor, Role::Ok) => "\x1b[38;2;245;245;248m",
            (ColorDepth::TrueColor, Role::Err) => "\x1b[38;2;212;212;216m",
            (ColorDepth::Ansi256, Role::Steel) => "\x1b[38;5;244m",
            (ColorDepth::Ansi256, Role::Accent) => "\x1b[38;5;255m",
            (ColorDepth::Ansi256, Role::Plan) => "\x1b[38;5;251m",
            (ColorDepth::Ansi256, Role::Edit) => "\x1b[38;5;254m",
            (ColorDepth::Ansi256, Role::Think) => "\x1b[38;5;250m",
            (ColorDepth::Ansi256, Role::Ok) => "\x1b[38;5;254m",
            (ColorDepth::Ansi256, Role::Err) => "\x1b[38;5;250m",
            (ColorDepth::Ansi16, Role::Steel) => "\x1b[90m",
            (ColorDepth::Ansi16, Role::Accent) => "\x1b[97m",
            (ColorDepth::Ansi16, Role::Plan) => "\x1b[37m",
            (ColorDepth::Ansi16, Role::Edit) => "\x1b[97m",
            (ColorDepth::Ansi16, Role::Think) => "\x1b[37m",
            (ColorDepth::Ansi16, Role::Ok) => "\x1b[97m",
            (ColorDepth::Ansi16, Role::Err) => "\x1b[37m",
        }
    }

    pub fn paint(self, role: Role, text: &str) -> String {
        if self.depth == ColorDepth::None {
            return String::from(text);
        }
        format!("{}{text}\x1b[0m", self.fg(role))
    }

    pub fn bold(self, role: Role, text: &str) -> String {
        if self.depth == ColorDepth::None {
            return String::from(text);
        }
        format!("\x1b[1m{}{text}\x1b[0m", self.fg(role))
    }

    pub fn think(self, text: &str) -> String {
        if self.depth == ColorDepth::None {
            return String::from(text);
        }
        let light_bg = detect_light_bg();
        let fg = match (self.depth, light_bg) {
            (ColorDepth::TrueColor, true) => "\x1b[38;2;82;82;88m",
            (ColorDepth::Ansi256, true) => "\x1b[38;5;240m",
            (ColorDepth::Ansi16, true) => "\x1b[90m",
            _ => self.fg(Role::Think),
        };
        format!("\x1b[3m{fg}{text}\x1b[0m")
    }

    pub fn think_header(self) -> String {
        let rail = if self.unicode() { "│" } else { "|" };
        format!("{} {}\n", self.paint(Role::Steel, rail), self.think("Thinking"))
    }

    pub fn think_prefix(self) -> String {
        self.paint(Role::Steel, if self.unicode() { "│ " } else { "| " })
    }

    pub fn think_rail(self) -> String {
        self.paint(Role::Steel, if self.unicode() { "│" } else { "|" })
    }

    pub fn assistant_bullet(self) -> String {
        format!("{} ", self.bold(Role::Accent, if self.unicode() { "•" } else { "*" }))
    }

    pub fn metrics_line(self, text: &str) -> String {
        self.paint(Role::Steel, &format!("  {text}"))
    }

    pub fn clear_screen(self) {
        if self.depth == ColorDepth::None {
            return;
        }
        use std::io::Write;
        print!("\x1b[2J\x1b[3J\x1b[H");
        let _ = std::io::stdout().flush();
    }

    pub fn set_title(self, title: &str) {
        if self.depth == ColorDepth::None {
            return;
        }
        let clean: String = sanitize_terminal_text(title)
            .chars()
            .map(|c| if c == '\n' || c == '\t' { ' ' } else { c })
            .take(96)
            .collect();
        use std::io::Write;
        print!("\x1b]0;{clean}\x07");
        let _ = std::io::stdout().flush();
    }

    /// Windows Terminal OSC 9;4 taskbar progress:
    /// 0=hidden, 1=normal(pct), 2=error(pct), 3=indeterminate, 4=paused(pct)
    pub fn set_progress(self, state: u8, pct: u8) {
        if self.depth == ColorDepth::None {
            return;
        }
        let p = pct.min(100);
        use std::io::Write;
        print!("\x1b]9;4;{state};{p}\x07");
        let _ = std::io::stdout().flush();
    }

    pub fn plan_badge(self) -> String {
        if self.depth == ColorDepth::None {
            return String::from("PLAN · READ-ONLY");
        }
        self.bold(Role::Plan, "PLAN · READ-ONLY")
    }

    pub fn warn_box(self, title: &str, lines: &[String]) -> String {
        let frame_w = term_width().saturating_sub(4).min(78).max(52);
        let inner_w = frame_w.saturating_sub(2);
        let content_w = inner_w.saturating_sub(2);
        let mut out = String::new();
        if !self.unicode() {
            let fill = inner_w.saturating_sub(title.chars().count() + 6);
            let left = fill / 2;
            let right = fill - left;
            out.push_str(&format!("+{}-[ ! {title} ]{}+\n", "-".repeat(left), "-".repeat(right)));
            for l in lines {
                let pad = content_w.saturating_sub(visible_len(l));
                out.push_str(&format!("| {l}{} |\n", " ".repeat(pad)));
            }
            out.push_str(&format!("+{}+\n", "-".repeat(inner_w)));
            return out;
        }
        let label = format!(" ! {title} ");
        let fill = inner_w.saturating_sub(visible_len(&label));
        let left = fill / 2;
        let right = fill - left;
        out.push_str(&format!(
            "{}{}{}\n",
            self.paint(Role::Plan, &format!("╭{}", "─".repeat(left))),
            self.bold(Role::Accent, &label),
            self.paint(Role::Plan, &format!("{}╮", "─".repeat(right))),
        ));
        for l in lines {
            let trimmed = if visible_len(l) > content_w {
                ellipsize_right(l, content_w)
            } else {
                l.clone()
            };
            let pad = content_w.saturating_sub(visible_len(&trimmed));
            out.push_str(&format!(
                "{} {trimmed}{} {}\n",
                self.paint(Role::Plan, "│"),
                " ".repeat(pad),
                self.paint(Role::Plan, "│"),
            ));
        }
        out.push_str(&self.paint(Role::Plan, &format!("╰{}╯\n", "─".repeat(inner_w))));
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn codex_header_ext(
        self,
        host: &str,
        attach_kind: &str,
        model: &str,
        dir: &str,
        backend: &str,
        mode: &str,
        loop_label: &str,
        thinking_label: &str,
        session_id: &str,
    ) -> String {
        let frame_w = term_width().saturating_sub(4).min(78).max(52);
        let max_inner = frame_w.saturating_sub(4);
        let max_val = max_inner.saturating_sub(11).max(16);
        let glyph = if self.unicode() { "›_" } else { ">_" };
        let dot = if self.unicode() { "·" } else { "-" };

        let short_host = host
            .strip_prefix("http://")
            .or_else(|| host.strip_prefix("https://"))
            .unwrap_or(host);
        let badge = if mode == "plan" {
            format!(" {dot} {}", self.plan_badge())
        } else {
            String::new()
        };
        let title_plain = format!("{glyph} UnStrata CLI ({attach_kind} {dot} {short_host})");
        let title_row = if visible_len(&title_plain) + visible_len(&badge) <= max_inner {
            format!(
                "{} {} {}{badge}",
                self.bold(Role::Accent, glyph),
                self.bold(Role::Accent, "UnStrata CLI"),
                self.paint(Role::Steel, &format!("({attach_kind} {dot} {short_host})")),
            )
        } else if mode == "plan" {
            format!(
                "{} {}{badge}",
                self.bold(Role::Accent, glyph),
                self.bold(Role::Accent, "UnStrata CLI"),
            )
        } else {
            format!(
                "{} {}",
                self.bold(Role::Accent, glyph),
                self.bold(Role::Accent, "UnStrata CLI"),
            )
        };

        let model_v = ellipsize_right(model, max_val);
        let dir_v = ellipsize_left(dir, max_val);
        let think_v = ellipsize_right(thinking_label, max_val);
        let sess_v = ellipsize_right(session_id, max_val);
        let runtime_plain = format!("{backend} {dot} {mode} {dot} {loop_label}");
        let runtime_row = if runtime_plain.chars().count() <= max_val {
            format!(
                "{}{}{}{}{}",
                self.paint(Role::Steel, "runtime:   "),
                self.bold(Role::Edit, backend),
                self.paint(Role::Steel, &format!(" {dot} ")),
                self.bold(Self::mode_role(mode), mode),
                self.paint(Role::Steel, &format!(" {dot} {loop_label}")),
            )
        } else {
            format!(
                "{}{}",
                self.paint(Role::Steel, "runtime:   "),
                ellipsize_right(&runtime_plain, max_val)
            )
        };

        let rows = vec![
            title_row,
            String::new(),
            format!("{}{}", self.paint(Role::Steel, "model:     "), self.paint(Role::Edit, &model_v)),
            format!("{}{}", self.paint(Role::Steel, "directory: "), self.paint(Role::Edit, &dir_v)),
            runtime_row,
            format!("{}{}", self.paint(Role::Steel, "thinking:  "), self.paint(Role::Plan, &think_v)),
            format!("{}{}", self.paint(Role::Steel, "session:   "), self.paint(Role::Steel, &sess_v)),
        ];

        let content_w = max_inner;
        let inner_w = content_w + 2;

        let border_role = if mode == "plan" { Role::Plan } else { Role::Steel };
        let mut out = String::new();
        if !self.unicode() {
            out.push_str(&format!("+{}+\n", "-".repeat(inner_w)));
            for (i, row) in rows.iter().enumerate() {
                let pad = content_w.saturating_sub(visible_len(row));
                let (pl, pr) = if i == 0 { (pad / 2, pad - pad / 2) } else { (0, pad) };
                out.push_str(&format!("| {}{row}{} |\n", " ".repeat(pl), " ".repeat(pr)));
            }
            out.push_str(&format!("+{}+\n", "-".repeat(inner_w)));
        } else {
            out.push_str(&self.paint(border_role, &format!("╭{}╮\n", "─".repeat(inner_w))));
            for (i, row) in rows.iter().enumerate() {
                let pad = content_w.saturating_sub(visible_len(row));
                let (pl, pr) = if i == 0 { (pad / 2, pad - pad / 2) } else { (0, pad) };
                out.push_str(&format!(
                    "{} {}{row}{} {}\n",
                    self.paint(border_role, "│"),
                    " ".repeat(pl),
                    " ".repeat(pr),
                    self.paint(border_role, "│")
                ));
            }
            out.push_str(&self.paint(border_role, &format!("╰{}╯\n", "─".repeat(inner_w))));
        }
        let hint = format!(
            "  /help {dot} /model {dot} /think {dot} /plan {dot} /manual {dot} /auto {dot} Ctrl+C stop"
        );
        out.push_str(&self.paint(Role::Steel, &hint));
        out.push('\n');
        out
    }

    pub fn user_bar(self, text: &str) -> String {
        if self.depth == ColorDepth::None {
            return format!("> {text}");
        }
        format!("{} {text}", self.bold(Role::Accent, "›"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn codex_header(
        self,
        host: &str,
        attach_kind: &str,
        model: &str,
        dir: &str,
        backend: &str,
        mode: &str,
        loop_label: &str,
        session_id: &str,
    ) -> String {
        let max_inner = term_width().saturating_sub(5).min(76).max(42);
        let max_val = max_inner.saturating_sub(11).max(16);
        let glyph = if self.unicode() { "›_" } else { ">_" };
        let dot = if self.unicode() { "·" } else { "-" };

        let short_host = host.strip_prefix("http://").or_else(|| host.strip_prefix("https://")).unwrap_or(host);
        let title_plain = format!("{glyph} UnStrata CLI  ({attach_kind} {dot} {short_host})");
        let title_row = if visible_len(&title_plain) <= max_inner {
            format!(
                "{} {} {}",
                self.bold(Role::Accent, glyph),
                self.bold(Role::Accent, "UnStrata CLI"),
                self.paint(Role::Steel, &format!(" ({attach_kind} {dot} {short_host})")),
            )
        } else {
            format!(
                "{} {}",
                self.bold(Role::Accent, glyph),
                self.bold(Role::Accent, "UnStrata CLI"),
            )
        };

        let model_v = ellipsize_right(model, max_val);
        let dir_v = ellipsize_left(dir, max_val);
        let sess_v = ellipsize_right(session_id, max_val);
        let runtime_plain = format!("{backend} {dot} {mode} {dot} {loop_label}");
        let runtime_row = if runtime_plain.chars().count() <= max_val {
            format!(
                "{}{}{}{}{}",
                self.paint(Role::Steel, "runtime:   "),
                self.bold(Role::Edit, backend),
                self.paint(Role::Steel, &format!(" {dot} ")),
                self.bold(Self::mode_role(mode), mode),
                self.paint(Role::Steel, &format!(" {dot} {loop_label}")),
            )
        } else {
            format!(
                "{}{}",
                self.paint(Role::Steel, "runtime:   "),
                ellipsize_right(&runtime_plain, max_val)
            )
        };

        let rows = vec![
            title_row,
            String::new(),
            format!("{}{}", self.paint(Role::Steel, "model:     "), self.paint(Role::Edit, &model_v)),
            format!("{}{}", self.paint(Role::Steel, "directory: "), self.paint(Role::Edit, &dir_v)),
            runtime_row,
            format!("{}{}", self.paint(Role::Steel, "session:   "), self.paint(Role::Steel, &sess_v)),
        ];

        let content_w = rows
            .iter()
            .map(|r| visible_len(r))
            .max()
            .unwrap_or(44)
            .max(46)
            .min(max_inner);
        let inner_w = content_w + 2;

        let mut out = String::new();
        if !self.unicode() {
            out.push_str(&format!("+{}+\n", "-".repeat(inner_w)));
            for row in &rows {
                let pad = content_w.saturating_sub(visible_len(row));
                out.push_str(&format!("| {row}{} |\n", " ".repeat(pad)));
            }
            out.push_str(&format!("+{}+\n", "-".repeat(inner_w)));
        } else {
            out.push_str(&self.paint(Role::Steel, &format!("╭{}╮\n", "─".repeat(inner_w))));
            for row in &rows {
                let pad = content_w.saturating_sub(visible_len(row));
                out.push_str(&format!(
                    "{} {row}{} {}\n",
                    self.paint(Role::Steel, "│"),
                    " ".repeat(pad),
                    self.paint(Role::Steel, "│")
                ));
            }
            out.push_str(&self.paint(Role::Steel, &format!("╰{}╯\n", "─".repeat(inner_w))));
        }
        let hint = format!("  /help {dot} @file {dot} @notes / @note: {dot} @skill:<name> {dot} Ctrl+C stop");
        out.push_str(&self.paint(Role::Steel, &hint));
        out.push('\n');
        out
    }

    pub fn mode_role(mode: &str) -> Role {
        match mode {
            "plan" => Role::Plan,
            "auto" => Role::Accent,
            "manual" => Role::Edit,
            _ => Role::Steel,
        }
    }

    pub fn banner(self) -> String {
        let width = term_width();
        let light_bg = detect_light_bg();

        if width < BANNER_W {
            let pad = " ".repeat(width.saturating_sub(8) / 2);
            let compact = match (self.depth, light_bg) {
                (ColorDepth::None, _) => String::from("UnStrata"),
                (ColorDepth::TrueColor, false) => String::from("\x1b[1;38;2;255;255;255mUnStrata\x1b[0m"),
                (ColorDepth::TrueColor, true) => String::from("\x1b[1;38;2;24;24;24mUnStrata\x1b[0m"),
                (ColorDepth::Ansi256, false) => String::from("\x1b[1;38;5;255mUnStrata\x1b[0m"),
                (ColorDepth::Ansi256, true) => String::from("\x1b[1;38;5;234mUnStrata\x1b[0m"),
                (ColorDepth::Ansi16, false) => String::from("\x1b[1;97mUnStrata\x1b[0m"),
                (ColorDepth::Ansi16, true) => String::from("\x1b[1;30mUnStrata\x1b[0m"),
            };
            return format!("{pad}{compact}\n");
        }

        let pad = " ".repeat(width.saturating_sub(BANNER_W) / 2);
        let mut out = String::new();
        for (i, row) in BANNER_ROWS.iter().enumerate() {
            match (self.depth, light_bg) {
                (ColorDepth::None, _) => {
                    out.push_str(&format!("{pad}{row}\n"));
                }
                (ColorDepth::TrueColor, false) => {
                    let ramp: [u8; 5] = [255, 238, 220, 200, 180];
                    let v = ramp[i];
                    out.push_str(&format!("{pad}\x1b[38;2;{v};{v};{v}m{row}\x1b[0m\n"));
                }
                (ColorDepth::TrueColor, true) => {
                    let ramp: [u8; 5] = [16, 36, 56, 78, 102];
                    let v = ramp[i];
                    out.push_str(&format!("{pad}\x1b[38;2;{v};{v};{v}m{row}\x1b[0m\n"));
                }
                (ColorDepth::Ansi256, false) => {
                    let ramp: [u8; 5] = [255, 253, 251, 249, 247];
                    out.push_str(&format!("{pad}\x1b[38;5;{}m{row}\x1b[0m\n", ramp[i]));
                }
                (ColorDepth::Ansi256, true) => {
                    let ramp: [u8; 5] = [232, 234, 237, 240, 243];
                    out.push_str(&format!("{pad}\x1b[38;5;{}m{row}\x1b[0m\n", ramp[i]));
                }
                (ColorDepth::Ansi16, false) => {
                    let ramp: [u8; 5] = [97, 97, 97, 37, 37];
                    out.push_str(&format!("{pad}\x1b[{}m{row}\x1b[0m\n", ramp[i]));
                }
                (ColorDepth::Ansi16, true) => {
                    let ramp: [u8; 5] = [30, 30, 30, 90, 90];
                    out.push_str(&format!("{pad}\x1b[{}m{row}\x1b[0m\n", ramp[i]));
                }
            }
        }
        out
    }

    pub fn center_block(self, block: &str) -> String {
        let lines: Vec<&str> = block.lines().collect();
        let max_w = lines.iter().map(|l| visible_len(l)).max().unwrap_or(0);
        let pad = " ".repeat(term_width().saturating_sub(max_w) / 2);
        let mut out = String::new();
        for line in lines {
            if line.is_empty() {
                out.push('\n');
            } else {
                out.push_str(&pad);
                out.push_str(line);
                out.push('\n');
            }
        }
        out
    }

    pub fn box_card(self, title: &str, rows: &[String]) -> String {
        let frame_w = term_width().saturating_sub(4).min(78).max(52);
        let inner_w = frame_w.saturating_sub(2);
        let content_w = inner_w.saturating_sub(2);
        let max_title_w = inner_w.saturating_sub(5).max(8);
        let title_v = clip_visible(title, max_title_w, self.unicode());
        let title_w = visible_len(&title_v);

        if !self.unicode() {
            let dashes = "-".repeat(inner_w.saturating_sub(title_w + 4));
            let mut out = format!("+-- {title_v} {dashes}+\n");
            for row in rows {
                for seg in wrap_visible_lines(row, content_w) {
                    let pad = content_w.saturating_sub(visible_len(&seg));
                    out.push_str(&format!("| {seg}{} |\n", " ".repeat(pad)));
                }
            }
            out.push_str(&format!("+{}+\n", "-".repeat(inner_w)));
            return out;
        }
        let top_dash = "─".repeat(inner_w.saturating_sub(title_w + 3));
        let mut out = format!(
            "{} {} {}\n",
            self.paint(Role::Steel, "╭─"),
            self.bold(Role::Accent, &title_v),
            self.paint(Role::Steel, &format!("{top_dash}╮"))
        );
        for row in rows {
            for seg in wrap_visible_lines(row, content_w) {
                let pad = content_w.saturating_sub(visible_len(&seg));
                out.push_str(&format!(
                    "{} {seg}{} {}\n",
                    self.paint(Role::Steel, "│"),
                    " ".repeat(pad),
                    self.paint(Role::Steel, "│")
                ));
            }
        }
        out.push_str(&self.paint(Role::Steel, &format!("╰{}╯\n", "─".repeat(inner_w))));
        out
    }

    pub fn box_card_centered(self, title: &str, rows: &[String]) -> String {
        let frame_w = term_width().saturating_sub(4).min(78).max(52);
        let inner_w = frame_w.saturating_sub(2);
        let content_w = inner_w.saturating_sub(2);
        let max_title_w = inner_w.saturating_sub(4).max(8);
        let title_v = clip_visible(title, max_title_w, self.unicode());
        let title_w = visible_len(&title_v);
        let rem = inner_w.saturating_sub(title_w + 2);
        let left_d = rem / 2;
        let right_d = rem - left_d;
        if !self.unicode() {
            let mut out = format!("+{} {title_v} {}+\n", "-".repeat(left_d), "-".repeat(right_d));
            for row in rows {
                for seg in wrap_visible_lines(row, content_w) {
                    let gap = content_w.saturating_sub(visible_len(&seg));
                    let lp = gap / 2;
                    let rp = gap - lp;
                    out.push_str(&format!("| {}{seg}{} |\n", " ".repeat(lp), " ".repeat(rp)));
                }
            }
            out.push_str(&format!("+{}+\n", "-".repeat(inner_w)));
            return out;
        }
        let mut out = format!(
            "{} {} {}\n",
            self.paint(Role::Steel, &format!("╭{}", "─".repeat(left_d))),
            self.bold(Role::Accent, &title_v),
            self.paint(Role::Steel, &format!("{}╮", "─".repeat(right_d)))
        );
        for row in rows {
            for seg in wrap_visible_lines(row, content_w) {
                let gap = content_w.saturating_sub(visible_len(&seg));
                let lp = gap / 2;
                let rp = gap - lp;
                out.push_str(&format!(
                    "{} {}{seg}{} {}\n",
                    self.paint(Role::Steel, "│"),
                    " ".repeat(lp),
                    " ".repeat(rp),
                    self.paint(Role::Steel, "│")
                ));
            }
        }
        out.push_str(&self.paint(Role::Steel, &format!("╰{}╯\n", "─".repeat(inner_w))));
        out
    }

    pub fn tool_line(self, name: &str, target: &str, ok: bool, summary: &str, ms: u128) -> String {
        let dot = self.bold(Role::Accent, if self.unicode() { "•" } else { "*" });
        let branch = self.paint(Role::Steel, if self.unicode() { "└" } else { "\\-" });
        let mark = if ok {
            self.bold(Role::Accent, if self.unicode() { "✓" } else { "OK" })
        } else {
            self.paint(Role::Steel, if self.unicode() { "✗" } else { "ERR" })
        };
        let head = if target.is_empty() || target == name {
            self.bold(Role::Edit, name)
        } else {
            format!("{} {}", self.bold(Role::Edit, name), self.paint(Role::Steel, target))
        };
        let mid = if self.unicode() { "·" } else { "|" };
        let meta = self.paint(Role::Steel, &format!("{summary} {mid} {ms} ms"));
        format!("{dot} {head}\n  {branch} {mark} {meta}")
    }

    pub fn diff_line(self, line: &str) -> String {
        if self.depth == ColorDepth::None {
            return String::from(line);
        }
        if line.starts_with('+') && !line.starts_with("+++") {
            self.bold(Role::Accent, line)
        } else if line.starts_with('-') && !line.starts_with("---") {
            self.paint(Role::Steel, line)
        } else if line.starts_with("@@") {
            self.paint(Role::Plan, line)
        } else {
            self.paint(Role::Steel, line)
        }
    }

    pub fn prompt(self, backend: &str, mode: &str) -> String {
        if self.depth == ColorDepth::None {
            if mode == "plan" {
                return format!("{backend}/[PLAN] > ");
            }
            return format!("{backend}/{mode} > ");
        }
        let w = term_width().saturating_sub(4).min(78).max(1);
        if mode == "plan" {
            let badge = self.plan_badge();
            let plain_label = format!(" {backend} · PLAN · READ-ONLY ");
            let styled_label = format!(
                " {} {} {badge} ",
                self.paint(Role::Steel, backend),
                self.paint(Role::Steel, "·"),
            );
            let fill = w.saturating_sub(visible_len(&plain_label));
            let left = fill / 2;
            let right = fill - left;
            let dash = if self.unicode() { "╌" } else { "-" };
            let glyph = if self.unicode() { "◇" } else { ">" };
            return format!(
                "{}{styled_label}{}\n{} ",
                self.paint(Role::Plan, &dash.repeat(left)),
                self.paint(Role::Plan, &dash.repeat(right)),
                self.bold(Role::Plan, glyph),
            );
        }
        let plain_label = format!(" {backend} · {mode} ");
        let styled_label = format!(
            " {} {} {} ",
            self.paint(Role::Steel, backend),
            self.paint(Role::Steel, "·"),
            self.bold(Self::mode_role(mode), mode),
        );
        let fill = w.saturating_sub(visible_len(&plain_label));
        let left = fill / 2;
        let right = fill - left;
        format!(
            "{}{styled_label}{}\n{} ",
            self.paint(Role::Steel, &"─".repeat(left)),
            self.paint(Role::Steel, &"─".repeat(right)),
            self.bold(Self::mode_role(mode), "›"),
        )
    }

    pub fn clear_status_line(self) {
        if self.depth != ColorDepth::None {
            print!("\r\x1b[2K");
            let _ = io::stdout().flush();
        }
    }
}

fn detect_light_bg() -> bool {
    std::env::var("COLORFGBG")
        .ok()
        .and_then(|v| v.rsplit(';').next().and_then(|s| s.trim().parse::<u8>().ok()))
        .is_some_and(|bg| bg == 7 || (9..=15).contains(&bg))
}

static QUIET_ENGINE_WATCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn set_engine_watch_quiet(quiet: bool) {
    QUIET_ENGINE_WATCH.store(quiet, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn engine_watch_quiet() -> bool {
    QUIET_ENGINE_WATCH.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn term_width_pub() -> usize {
    term_width()
}

pub(crate) fn visible_len_pub(s: &str) -> usize {
    visible_len(s)
}

pub(crate) fn clip_visible_pub(s: &str, max_w: usize, unicode: bool) -> String {
    clip_visible(s, max_w, unicode)
}

fn ellipsize_right(s: &str, max_cols: usize) -> String {
    if visible_len(s) <= max_cols {
        return s.to_string();
    }
    if max_cols <= 3 {
        return ".".repeat(max_cols);
    }
    let keep = max_cols - 3;
    let mut out = String::new();
    let mut w = 0usize;
    for ch in s.chars() {
        let cw = char_display_width(ch);
        if w + cw > keep {
            break;
        }
        out.push(ch);
        w += cw;
    }
    out.push_str("...");
    out
}

fn ellipsize_left(s: &str, max_cols: usize) -> String {
    if visible_len(s) <= max_cols {
        return s.to_string();
    }
    if max_cols <= 3 {
        return ".".repeat(max_cols);
    }
    let keep = max_cols - 3;
    let mut rev: Vec<char> = Vec::new();
    let mut w = 0usize;
    for ch in s.chars().rev() {
        let cw = char_display_width(ch);
        if w + cw > keep {
            break;
        }
        rev.push(ch);
        w += cw;
    }
    rev.reverse();
    let tail: String = rev.into_iter().collect();
    format!("...{tail}")
}

fn term_width() -> usize {
    #[cfg(windows)]
    if let Some(w) = win_console_width() {
        return w;
    }
    std::env::var("COLUMNS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(80)
}

fn char_display_width(ch: char) -> usize {
    if ch < ' ' || ch == '\x7f' || ('\u{0080}'..='\u{009F}').contains(&ch) {
        return 0;
    }
    if matches!(
        ch,
        '\u{0300}'..='\u{036F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{200B}'..='\u{200F}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FE20}'..='\u{FE2F}'
            | '\u{FEFF}'
    ) {
        return 0;
    }
    if matches!(
        ch,
        '\u{1100}'..='\u{115F}'
            | '\u{2329}'
            | '\u{232A}'
            | '\u{2E80}'..='\u{303E}'
            | '\u{3040}'..='\u{A4CF}'
            | '\u{AC00}'..='\u{D7A3}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{FE10}'..='\u{FE19}'
            | '\u{FE30}'..='\u{FE6F}'
            | '\u{FF00}'..='\u{FF60}'
            | '\u{FFE0}'..='\u{FFE6}'
            | '\u{1F300}'..='\u{1FAFF}'
            | '\u{20000}'..='\u{3FFFD}'
    ) {
        return 2;
    }
    1
}

fn visible_len(s: &str) -> usize {
    let mut count = 0usize;
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    let mut prev_esc = false;
                    for c in chars.by_ref() {
                        if c == '\x07' || (prev_esc && c == '\\') {
                            break;
                        }
                        prev_esc = c == '\x1b';
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
            continue;
        }
        count += char_display_width(ch);
    }
    count
}

fn clip_visible(s: &str, max_w: usize, unicode: bool) -> String {
    if max_w == 0 {
        return String::new();
    }
    if visible_len(s) <= max_w {
        return s.to_string();
    }
    let target = if max_w >= 2 { max_w - 1 } else { max_w };
    let mut out = String::new();
    let mut w = 0usize;
    let mut saw_ansi = false;
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            saw_ansi = true;
            out.push(ch);
            match chars.peek().copied() {
                Some('[') => {
                    if let Some(c) = chars.next() {
                        out.push(c);
                    }
                    for c in chars.by_ref() {
                        out.push(c);
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    if let Some(c) = chars.next() {
                        out.push(c);
                    }
                    let mut prev_esc = false;
                    for c in chars.by_ref() {
                        out.push(c);
                        if c == '\x07' || (prev_esc && c == '\\') {
                            break;
                        }
                        prev_esc = c == '\x1b';
                    }
                }
                Some(_) => {
                    if let Some(c) = chars.next() {
                        out.push(c);
                    }
                }
                None => {}
            }
            continue;
        }
        let cw = char_display_width(ch);
        if w + cw > target {
            break;
        }
        out.push(ch);
        w += cw;
    }
    if max_w >= 2 {
        out.push(if unicode { '…' } else { '.' });
    }
    if saw_ansi {
        out.push_str("\x1b[0m");
    }
    out
}

fn wrap_visible_lines(s: &str, max_w: usize) -> Vec<String> {
    if max_w == 0 {
        return vec![String::new()];
    }
    let clean = s.replace('\r', "").replace('\t', "  ");
    let mut out: Vec<String> = Vec::new();
    for raw_line in clean.split('\n') {
        if visible_len(raw_line) <= max_w {
            out.push(raw_line.to_string());
            continue;
        }
        let mut cur = String::new();
        let mut cur_w = 0usize;
        let mut last_sgr = String::new();
        let mut last_break: Option<(usize, usize, String)> = None;
        let mut w_after_break = 0usize;
        let mut seen_non_space = false;

        let mut chars = raw_line.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\x1b' {
                let mut seq = String::from('\x1b');
                match chars.peek().copied() {
                    Some('[') => {
                        if let Some(c) = chars.next() {
                            seq.push(c);
                        }
                        for c in chars.by_ref() {
                            seq.push(c);
                            if ('@'..='~').contains(&c) {
                                break;
                            }
                        }
                        if seq.ends_with('m') {
                            if seq == "\x1b[0m" || seq == "\x1b[m" {
                                last_sgr.clear();
                            } else {
                                last_sgr = seq.clone();
                            }
                        }
                    }
                    Some(']') => {
                        if let Some(c) = chars.next() {
                            seq.push(c);
                        }
                        let mut prev_esc = false;
                        for c in chars.by_ref() {
                            seq.push(c);
                            if c == '\x07' || (prev_esc && c == '\\') {
                                break;
                            }
                            prev_esc = c == '\x1b';
                        }
                    }
                    Some(_) => {
                        if let Some(c) = chars.next() {
                            seq.push(c);
                        }
                    }
                    None => {}
                }
                cur.push_str(&seq);
                continue;
            }

            let cw = char_display_width(ch);
            if cur_w + cw > max_w && cur_w > 0 {
                if let Some((b_start, b_end, sgr_at_break)) = last_break.take() {
                    if b_start > 0 {
                        let mut head = cur[..b_start].to_string();
                        if !sgr_at_break.is_empty() {
                            head.push_str("\x1b[0m");
                        }
                        out.push(head);
                        let tail = cur[b_end..].to_string();
                        cur = if sgr_at_break.is_empty() {
                            tail
                        } else {
                            format!("{sgr_at_break}{tail}")
                        };
                        cur_w = w_after_break;
                        w_after_break = 0;
                        seen_non_space = cur_w > 0;
                        if ch == ' ' {
                            continue;
                        }
                    }
                }
                if cur_w + cw > max_w && cur_w > 0 {
                    if !last_sgr.is_empty() {
                        cur.push_str("\x1b[0m");
                    }
                    out.push(cur);
                    cur = last_sgr.clone();
                    cur_w = 0;
                    last_break = None;
                    w_after_break = 0;
                    seen_non_space = false;
                    if ch == ' ' {
                        continue;
                    }
                }
            }

            if ch == ' ' && seen_non_space {
                let b_start = cur.len();
                cur.push(ch);
                let b_end = cur.len();
                cur_w += cw;
                last_break = Some((b_start, b_end, last_sgr.clone()));
                w_after_break = 0;
            } else {
                cur.push(ch);
                cur_w += cw;
                if ch != ' ' && cw > 0 {
                    seen_non_space = true;
                }
                if last_break.is_some() {
                    w_after_break += cw;
                }
            }
        }
        if cur_w > 0 {
            if !last_sgr.is_empty() && !cur.ends_with("\x1b[0m") {
                cur.push_str("\x1b[0m");
            }
            out.push(cur);
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

#[cfg(windows)]
fn win_console_width() -> Option<usize> {
    use std::ffi::c_void;
    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
    #[repr(C)]
    struct Coord {
        x: i16,
        y: i16,
    }
    #[repr(C)]
    struct SmallRect {
        left: i16,
        top: i16,
        right: i16,
        bottom: i16,
    }
    #[repr(C)]
    struct ConsoleScreenBufferInfo {
        dw_size: Coord,
        dw_cursor_position: Coord,
        w_attributes: u16,
        sr_window: SmallRect,
        dw_maximum_window_size: Coord,
    }
    extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> *mut c_void;
        fn GetConsoleScreenBufferInfo(
            h_console_output: *mut c_void,
            lp_console_screen_buffer_info: *mut ConsoleScreenBufferInfo,
        ) -> i32;
    }
    unsafe {
        let handle = GetStdHandle(STD_OUTPUT_HANDLE);
        if handle.is_null() || handle as isize == -1 {
            return None;
        }
        let mut info = ConsoleScreenBufferInfo {
            dw_size: Coord { x: 0, y: 0 },
            dw_cursor_position: Coord { x: 0, y: 0 },
            w_attributes: 0,
            sr_window: SmallRect { left: 0, top: 0, right: 0, bottom: 0 },
            dw_maximum_window_size: Coord { x: 0, y: 0 },
        };
        if GetConsoleScreenBufferInfo(handle, &mut info) == 0 {
            return None;
        }
        let w = (info.sr_window.right as i32) - (info.sr_window.left as i32) + 1;
        if w > 0 { Some(w as usize) } else { None }
    }
}

#[cfg(windows)]
pub(crate) fn enable_vt_mode() -> bool {
    use std::ffi::c_void;
    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
    const ENABLE_PROCESSED_OUTPUT: u32 = 0x0001;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
    extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> *mut c_void;
        fn GetConsoleMode(h_console_handle: *mut c_void, lp_mode: *mut u32) -> i32;
        fn SetConsoleMode(h_console_handle: *mut c_void, dw_mode: u32) -> i32;
    }
    unsafe {
        let handle = GetStdHandle(STD_OUTPUT_HANDLE);
        if handle.is_null() || handle as isize == -1 {
            return false;
        }
        let mut mode: u32 = 0;
        if GetConsoleMode(handle, &mut mode) == 0 {
            return false;
        }
        let required = ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
        if mode & required == required {
            return true;
        }
        SetConsoleMode(handle, mode | required) != 0
    }
}

#[cfg(test)]
mod ansi_tests {
    use super::*;

    fn chunks(values: &[&str]) -> String {
        let mut stripper = AnsiStripper::new();
        let mut out = String::new();
        for value in values {
            out.push_str(&stripper.push(value));
        }
        out
    }

    #[test]
    fn osc52_and_hyperlinks_are_removed_across_chunks() {
        assert_eq!(chunks(&["\x1b]52;c;aGVsbG8=", "\x07visible"]), "visible");
        assert_eq!(chunks(&["\x1b]52;c;", "aGVsbG8=", "\x07visible"]), "visible");
        assert_eq!(chunks(&["\x1b]8;;https://example.com\x1b", "\\label\x1b]8;;\x1b\\"]), "label");
    }

    #[test]
    fn st_and_double_escape_are_handled_across_chunks() {
        assert_eq!(chunks(&["\x1b]0;title\x1b", "\\visible"]), "visible");
        assert_eq!(sanitize_terminal_text("\x1b]0;title\x1b\x1b\\visible"), "visible");
    }

    #[test]
    fn osc_abort_and_bel_recovery_do_not_leak_csi() {
        assert_eq!(sanitize_terminal_text("\x1b]0;foo\x1b[31mhi"), "hi");
        assert_eq!(sanitize_terminal_text("\x1b]0;foo\x1b\x07bar"), "bar");
    }

    #[test]
    fn think_and_answer_strippers_are_independent() {
        let mut think = AnsiStripper::new();
        let mut answer = AnsiStripper::new();
        assert_eq!(think.push("\x1b]0;unclosed"), "");
        assert_eq!(answer.push("safe"), "safe");
        assert_eq!(think.push("\nnext"), "\nnext");
    }

    #[test]
    fn newline_and_sequence_cap_recover_osc_text() {
        assert_eq!(sanitize_terminal_text("\x1b]0;unclosed\nnext"), "\nnext");
        let input = format!("\x1b]0;{}trailing", "x".repeat(5000));
        let out = sanitize_terminal_text(&input);
        assert!(out.ends_with("trailing"));
        assert!(!out.contains('\x1b'));
    }

    #[test]
    fn csi_split_stray_controls_and_intermediates_are_safe() {
        assert_eq!(chunks(&["\x1b[", "31", "mred"]), "red");
        for stray in ["\x01", "\x7F", "\u{0080}"] {
            let input = format!("\x1b[{}", stray.repeat(5000));
            let out = sanitize_terminal_text(&(input + "mOK"));
            assert!(out.ends_with("OK"));
            assert!(!out.contains("\x1b"));
        }
        assert_eq!(sanitize_terminal_text("\x1b#8visible"), "visible");
        assert_eq!(sanitize_terminal_text("\x1b[31\x18mred"), "mred");
    }

    #[test]
    fn c1_bel_and_st_terminators_are_safe() {
        assert_eq!(sanitize_terminal_text("\u{009B}31mred"), "red");
        assert_eq!(sanitize_terminal_text("\u{009D}0;title\u{009C}ok"), "ok");
        assert_eq!(sanitize_terminal_text("\x1b]0;title\x07ok"), "ok");
        assert_eq!(sanitize_terminal_text("\x1b]0;title\u{009C}ok"), "ok");
    }

    #[test]
    fn unicode_cr_and_control_characters_are_filtered() {
        assert_eq!(chunks(&["a\r", "\nb"]), "a\nb");
        assert_eq!(sanitize_terminal_text("a\r\nb\x0B\x0C\x7F"), "a\nb");
        assert_eq!(sanitize_terminal_text("\x1bПривет"), "Привет");
        assert_eq!(sanitize_terminal_text("a\u{202E}b\u{1F600}\n\t"), "ab\u{1F600}\n\t");
    }
}
