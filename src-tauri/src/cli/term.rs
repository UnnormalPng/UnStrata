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
        if std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()) {
            return Self { depth: ColorDepth::None };
        }
        let term_env = std::env::var("TERM").unwrap_or_default().to_ascii_lowercase();
        if term_env == "dumb" {
            return Self { depth: ColorDepth::None };
        }
        #[cfg(windows)]
        if !enable_vt_mode() {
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
            (ColorDepth::TrueColor, Role::Steel) => "\x1b[38;2;142;142;142m",
            (ColorDepth::TrueColor, Role::Accent) => "\x1b[38;2;255;255;255m",
            (ColorDepth::TrueColor, Role::Plan) => "\x1b[38;2;220;220;220m",
            (ColorDepth::TrueColor, Role::Edit) => "\x1b[38;2;240;240;240m",
            (ColorDepth::TrueColor, Role::Think) => "\x1b[38;2;165;165;165m",
            (ColorDepth::TrueColor, Role::Ok) => "\x1b[38;2;245;245;245m",
            (ColorDepth::TrueColor, Role::Err) => "\x1b[38;2;195;195;195m",
            (ColorDepth::Ansi256, Role::Steel) => "\x1b[38;5;245m",
            (ColorDepth::Ansi256, Role::Accent) => "\x1b[38;5;255m",
            (ColorDepth::Ansi256, Role::Plan) => "\x1b[38;5;250m",
            (ColorDepth::Ansi256, Role::Edit) => "\x1b[38;5;253m",
            (ColorDepth::Ansi256, Role::Think) => "\x1b[38;5;247m",
            (ColorDepth::Ansi256, Role::Ok) => "\x1b[38;5;254m",
            (ColorDepth::Ansi256, Role::Err) => "\x1b[38;5;249m",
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
        format!("\x1b[2;3m{}{text}\x1b[0m", self.fg(Role::Think))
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
        let content_w = rows
            .iter()
            .map(|r| visible_len(r))
            .chain(std::iter::once(visible_len(title) + 4))
            .max()
            .unwrap_or(24)
            .max(48);
        let inner_w = content_w + 2;
        if !self.unicode() {
            let dashes = "-".repeat(inner_w.saturating_sub(visible_len(title) + 4));
            let mut out = format!("+-- {title} {dashes}+\n");
            for row in rows {
                let pad = content_w.saturating_sub(visible_len(row));
                out.push_str(&format!("| {row}{} |\n", " ".repeat(pad)));
            }
            out.push_str(&format!("+{}+\n", "-".repeat(inner_w)));
            return out;
        }
        let top_dash = "─".repeat(inner_w.saturating_sub(visible_len(title) + 3));
        let mut out = format!(
            "{} {} {}\n",
            self.paint(Role::Steel, "╭─"),
            self.bold(Role::Accent, title),
            self.paint(Role::Steel, &format!("{top_dash}╮"))
        );
        for row in rows {
            let pad = content_w.saturating_sub(visible_len(row));
            out.push_str(&format!(
                "{} {row}{} {}\n",
                self.paint(Role::Steel, "│"),
                " ".repeat(pad),
                self.paint(Role::Steel, "│")
            ));
        }
        out.push_str(&self.paint(Role::Steel, &format!("╰{}╯\n", "─".repeat(inner_w))));
        out
    }

    pub fn box_card_centered(self, title: &str, rows: &[String]) -> String {
        let title_w = visible_len(title);
        let content_w = rows
            .iter()
            .map(|r| visible_len(r))
            .chain(std::iter::once(title_w + 4))
            .max()
            .unwrap_or(24)
            .max(48);
        let inner_w = content_w + 2;
        let rem = inner_w.saturating_sub(title_w + 2);
        let left_d = rem / 2;
        let right_d = rem - left_d;
        if !self.unicode() {
            let mut out = format!("+{} {title} {}+\n", "-".repeat(left_d), "-".repeat(right_d));
            for row in rows {
                let gap = content_w.saturating_sub(visible_len(row));
                let lp = gap / 2;
                let rp = gap - lp;
                out.push_str(&format!("| {}{row}{} |\n", " ".repeat(lp), " ".repeat(rp)));
            }
            out.push_str(&format!("+{}+\n", "-".repeat(inner_w)));
            return out;
        }
        let mut out = format!(
            "{} {} {}\n",
            self.paint(Role::Steel, &format!("╭{}", "─".repeat(left_d))),
            self.bold(Role::Accent, title),
            self.paint(Role::Steel, &format!("{}╮", "─".repeat(right_d)))
        );
        for row in rows {
            let gap = content_w.saturating_sub(visible_len(row));
            let lp = gap / 2;
            let rp = gap - lp;
            out.push_str(&format!(
                "{} {}{row}{} {}\n",
                self.paint(Role::Steel, "│"),
                " ".repeat(lp),
                " ".repeat(rp),
                self.paint(Role::Steel, "│")
            ));
        }
        out.push_str(&self.paint(Role::Steel, &format!("╰{}╯\n", "─".repeat(inner_w))));
        out
    }

    pub fn tool_line(self, name: &str, target: &str, ok: bool, summary: &str, ms: u128) -> String {
        let arrow = if self.unicode() { "▸" } else { ">" };
        let mark = if ok {
            self.bold(Role::Accent, if self.unicode() { "✓" } else { "OK" })
        } else {
            self.paint(Role::Steel, if self.unicode() { "✗" } else { "ERR" })
        };
        let head = format!("{arrow} {name} {target}");
        let meta = self.paint(Role::Steel, &format!("{summary} ({ms} ms)"));
        format!("  {head:<42} {mark} {meta}")
    }

    pub fn diff_line(self, line: &str) -> String {
        if self.depth == ColorDepth::None {
            return String::from(line);
        }
        if line.starts_with('+') && !line.starts_with("+++") {
            self.bold(Role::Accent, line)
        } else if line.starts_with('-') && !line.starts_with("---") {
            format!("\x1b[2m{}{line}\x1b[0m", self.fg(Role::Steel))
        } else if line.starts_with("@@") {
            self.paint(Role::Plan, line)
        } else {
            self.paint(Role::Steel, line)
        }
    }

    pub fn prompt(self, backend: &str, mode: &str) -> String {
        let sep = if self.unicode() { "›" } else { ">" };
        format!(
            "{}{}{} {sep} ",
            self.paint(Role::Steel, backend),
            self.paint(Role::Steel, "/"),
            self.bold(Self::mode_role(mode), mode)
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

fn visible_len(s: &str) -> usize {
    let mut count = 0usize;
    let mut in_esc = false;
    for ch in s.chars() {
        if in_esc {
            if ch.is_ascii_alphabetic() {
                in_esc = false;
            }
            continue;
        }
        if ch == '\x1b' {
            in_esc = true;
        } else {
            count += 1;
        }
    }
    count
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
fn enable_vt_mode() -> bool {
    use std::ffi::c_void;
    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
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
        if mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING != 0 {
            return true;
        }
        SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
    }
}
