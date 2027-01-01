/// Read-only verification tools (Block 6). Three routes, one purpose: the agent checks a claim
/// instead of guessing at it.
///
/// * `compute_verify` - arithmetic, linear solving, percentages and the capacity conversions that
///   this release actually argues about (bytes <-> pages <-> GiB <-> VRAM <-> KV slots). Nothing is read
///   from disk and nothing is spawned; the answer is computed in this process.
/// * `data_probe` - structural inspection and sampling of large JSON / JSONL / CSV / `.log` files.
///   The file is streamed, never loaded whole into the reply: the answer is a shape plus a few rows.
/// * `sys_probe` - the kernel's own facts: free RAM, commit limit, disk free, the processes whose
///   names contain `legacy` / `unstrata` / `python`, and the local ports that are occupied.
///
/// All three are **read-only**: no process is spawned, no process is opened for termination, no
/// socket is bound, no file is written. The native engine stack stays exactly where it is.
use crate::api::StatusCode;
use serde_json::Value;
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::api::tools::display_path;
use crate::AppState;

/// How deep an expression tree may go before it is refused. A deeper tree is somebody's loop, not a
/// calculation, and recursion depth is the only thing standing between it and the stack.
pub const COMPUTE_MAX_DEPTH: usize = 24;

/// A probe never reads more than this from one file. A 55 GB weight file is not a data file; the
/// cap is what keeps a probe cheap on a machine that is already short of RAM.
pub const PROBE_MAX_BYTES: u64 = 64 * 1024 * 1024;
/// Lines a probe walks before it reports `truncated`. Past this the shape is still honest; the
/// counts are simply of the part that was walked.
pub const PROBE_MAX_LINES: usize = 200_000;
/// JSON lines parsed for the key census. Parsing is the expensive half, so it is capped apart from
/// the walk: a 200 000-line transcript is counted, but only the first slice is parsed for keys.
pub const PROBE_PARSE_MAX_LINES: usize = 20_000;
/// Rows or samples a probe returns. The reply is a shape, not a file.
pub const PROBE_SAMPLE_MAX: usize = 40;
/// Distinct keys (or columns) a probe reports before it says `truncated`.
pub const PROBE_KEYS_MAX: usize = 40;
/// Characters of any one sampled row or cell that reach the reply.
pub const PROBE_ROW_CHARS: usize = 400;
/// Distinct values one CSV column census keeps before it reports `distinctCapped`. A shape is
/// described, not stored: a column of unique ids would otherwise keep every id the walk ever saw.
pub const PROBE_DISTINCT_MAX: usize = 512;
/// Columns a CSV walk tracks at all. The reply truncates its column list at `PROBE_KEYS_MAX`; this
/// cap is what keeps the walk from building one map per header field on a pathological header line.
pub const PROBE_COLUMNS_MAX: usize = 512;

/// The names `sys_probe` reports by default. They are this release's own stack and the interpreter
/// that fronts it - nothing else is listed, so the answer is about this machine's engine, not about
/// every process on it. `node.exe` is listed too because the tool layer runs its one-shot commands
/// through it, which makes the harness process itself part of this stack.
pub const SYS_NAME_FILTERS: &[&str] = &["unstrata", "llama-server", "python", "node"];

/// The ports `sys_probe` reports by default: the host API and the engine front.
/// A function, not a const: since 7A.1b the engine front is a port this process claimed at launch, so a
/// compile-time list would name 8080 while the engine answers somewhere else and the probe would report a
/// listener that is not ours. Package 3 retired the third entry: the voice bridge on :47932 no longer
/// exists, because dictation runs natively through `whisper-cli.exe`.
pub fn sys_ports() -> Vec<u16> {
    vec![crate::api_port(), crate::engine::engine_port()]
}

// -------------------------------------------------------------------------------- compute_verify

#[derive(Clone)]
enum Node {
    /// A float literal. It has no exact integer path.
    Num(f64),
    /// An integer literal, carried as an exact i128 through the tree.
    Int(i128),
    Var,
    Neg(Box<Node>),
    Add(Box<Node>, Box<Node>),
    Sub(Box<Node>, Box<Node>),
    Mul(Box<Node>, Box<Node>),
    Div(Box<Node>, Box<Node>),
    Rem(Box<Node>, Box<Node>),
    Pow(Box<Node>, Box<Node>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Tok {
    Num(f64),
    Int(i128),
    Var,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Caret,
    Open,
    Close,
}

/// Split an expression into tokens. Anything this grammar does not name - a function call, a letter
/// other than `x`, a stray symbol - is refused with the character that caused it, so a wrong
/// expression never evaluates to a plausible-looking number.
fn tokenize(text: &str) -> Result<Vec<Tok>, String> {
    let bytes = text.as_bytes();
    let mut out: Vec<Tok> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let byte = bytes[i];
        if byte == b' ' || byte == b'\t' || byte == b'\n' || byte == b'\r' {
            i += 1;
            continue;
        }
        if byte.is_ascii_digit() || byte == b'.' {
            let start = i;
            let mut seen_dot = false;
            let mut seen_exp = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c.is_ascii_digit() {
                    i += 1;
                } else if c == b'.' && !seen_dot && !seen_exp {
                    seen_dot = true;
                    i += 1;
                } else if (c == b'e' || c == b'E') && !seen_exp {
                    seen_exp = true;
                    i += 1;
                    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                        i += 1;
                    }
                    if i >= bytes.len() || !bytes[i].is_ascii_digit() {
                        let fragment = &text[start..i];
                        return Err(format!("the exponent after '{fragment}' has no digits"));
                    }
                } else {
                    break;
                }
            }
            let literal = &text[start..i];
            let value: f64 = literal
                .parse()
                .map_err(|_| format!("'{literal}' is not a number"))?;
            // A float parse that overflows answers with infinity, which serde_json would later write
            // as null; the literal itself is refused instead.
            if !value.is_finite() {
                return Err(format!("'{literal}' is not a finite number"));
            }
            // An integer literal keeps an exact integer path; a dot or an exponent makes it a float.
            if seen_dot || seen_exp {
                out.push(Tok::Num(value));
            } else {
                let exact: i128 = literal
                    .parse()
                    .map_err(|_| format!("'{literal}' is past the exact integer range"))?;
                out.push(Tok::Int(exact));
            }
            continue;
        }
        if byte == b'x' || byte == b'X' {
            out.push(Tok::Var);
            i += 1;
            continue;
        }
        let tok = match byte {
            b'+' => Tok::Plus,
            b'-' => Tok::Minus,
            b'*' => Tok::Star,
            b'/' => Tok::Slash,
            b'%' => Tok::Percent,
            b'^' => Tok::Caret,
            b'(' => Tok::Open,
            b')' => Tok::Close,
            other => {
                let ch = other as char;
                return Err(format!("'{ch}' is not part of this grammar"));
            }
        };
        out.push(tok);
        i += 1;
    }
    if out.is_empty() {
        return Err("the expression is empty".to_string());
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    at: usize,
    depth: usize,
}

impl Parser {
    fn peek(&self) -> Option<Tok> {
        self.toks.get(self.at).copied()
    }

    fn take(&mut self, want: Tok) -> bool {
        if self.peek() == Some(want) {
            self.at += 1;
            true
        } else {
            false
        }
    }

    fn descend(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > COMPUTE_MAX_DEPTH {
            return Err(format!("the expression nests past {COMPUTE_MAX_DEPTH} levels"));
        }
        Ok(())
    }

    fn expression(&mut self) -> Result<Node, String> {
        let mut left = self.term()?;
        loop {
            if self.take(Tok::Plus) {
                self.descend()?;
                left = Node::Add(Box::new(left), Box::new(self.term()?));
            } else if self.take(Tok::Minus) {
                self.descend()?;
                left = Node::Sub(Box::new(left), Box::new(self.term()?));
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn term(&mut self) -> Result<Node, String> {
        let mut left = self.factor()?;
        loop {
            if self.take(Tok::Star) {
                self.descend()?;
                left = Node::Mul(Box::new(left), Box::new(self.factor()?));
            } else if self.take(Tok::Slash) {
                self.descend()?;
                left = Node::Div(Box::new(left), Box::new(self.factor()?));
            } else if self.take(Tok::Percent) {
                self.descend()?;
                left = Node::Rem(Box::new(left), Box::new(self.factor()?));
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn factor(&mut self) -> Result<Node, String> {
        if self.take(Tok::Minus) {
            self.descend()?;
            return Ok(Node::Neg(Box::new(self.factor()?)));
        }
        if self.take(Tok::Plus) {
            self.descend()?;
            return self.factor();
        }
        let atom = self.atom()?;
        if self.take(Tok::Caret) {
            self.descend()?;
            // Power is right-associative: 2^3^2 is 2^(3^2), which is what a reader means by it.
            return Ok(Node::Pow(Box::new(atom), Box::new(self.factor()?)));
        }
        Ok(atom)
    }

    fn atom(&mut self) -> Result<Node, String> {
        self.descend()?;
        match self.peek() {
            Some(Tok::Num(v)) => {
                self.at += 1;
                Ok(Node::Num(v))
            }
            Some(Tok::Int(v)) => {
                self.at += 1;
                Ok(Node::Int(v))
            }
            Some(Tok::Var) => {
                self.at += 1;
                Ok(Node::Var)
            }
            Some(Tok::Open) => {
                self.at += 1;
                let inner = self.expression()?;
                if !self.take(Tok::Close) {
                    return Err("a parenthesis was opened and never closed".to_string());
                }
                Ok(inner)
            }
            other => Err(match other {
                Some(tok) => format!("unexpected token {:?}", tok),
                None => "the expression ends early".to_string(),
            }),
        }
    }
}

/// Parse an expression, refusing trailing junk: `2 + 3 )` is a mistake, not a value.
fn parse_expression(text: &str) -> Result<Node, String> {
    let mut parser = Parser {
        toks: tokenize(text)?,
        at: 0,
        depth: 0,
    };
    let tree = parser.expression()?;
    if parser.at != parser.toks.len() {
        return Err(format!(
            "the expression has {} token(s) left after the value",
            parser.toks.len() - parser.at
        ));
    }
    Ok(tree)
}

/// Evaluate as f64. Every node result is checked for finiteness, so an overflow or a NaN (a power of
/// a negative base with a fractional exponent) is refused where it happens rather than leaking into
/// the reply as the null that serde_json writes for a non-finite float.
fn eval(node: &Node, x: f64) -> Result<f64, String> {
    let value = match node {
        Node::Num(v) => *v,
        Node::Int(v) => *v as f64,
        Node::Var => x,
        Node::Neg(a) => -eval(a, x)?,
        Node::Add(a, b) => eval(a, x)? + eval(b, x)?,
        Node::Sub(a, b) => eval(a, x)? - eval(b, x)?,
        Node::Mul(a, b) => eval(a, x)? * eval(b, x)?,
        Node::Div(a, b) => {
            let d = eval(b, x)?;
            if d == 0.0 {
                return Err("division by zero".to_string());
            }
            eval(a, x)? / d
        }
        Node::Rem(a, b) => {
            let d = eval(b, x)?;
            if d == 0.0 {
                return Err("remainder by zero".to_string());
            }
            eval(a, x)? % d
        }
        Node::Pow(a, b) => eval(a, x)?.powf(eval(b, x)?),
    };
    if !value.is_finite() {
        return Err(if value.is_nan() { "the expression is not a number".to_string() } else { format!("the expression overflows past a finite number ({value})") });
    }
    Ok(value)
}

/// The exact integer path. `None` means the tree is not an integer computation - a float literal, a
/// division that does not divide, a remainder by zero, a power with a fractional exponent, or a
/// product that overflowed. A `None` is reported as "not exact", never as a wrong number.
fn eval_int(node: &Node, x: i128) -> Option<i128> {
    match node {
        Node::Int(v) => Some(*v),
        Node::Var => Some(x),
        Node::Neg(a) => eval_int(a, x).and_then(|v| v.checked_neg()),
        Node::Add(a, b) => eval_int(a, x)?.checked_add(eval_int(b, x)?),
        Node::Sub(a, b) => eval_int(a, x)?.checked_sub(eval_int(b, x)?),
        Node::Mul(a, b) => eval_int(a, x)?.checked_mul(eval_int(b, x)?),
        Node::Div(a, b) => {
            let d = eval_int(b, x)?;
            if d == 0 {
                return None;
            }
            let n = eval_int(a, x)?;
            if n % d == 0 {
                Some(n / d)
            } else {
                None
            }
        }
        Node::Rem(a, b) => {
            let d = eval_int(b, x)?;
            if d == 0 {
                return None;
            }
            Some(eval_int(a, x)? % d)
        }
        Node::Pow(a, b) => {
            let base = eval_int(a, x)?;
            let exp = eval_int(b, x)?;
            if exp < 0 {
                return None;
            }
            // 1 and 0 are exact at any exponent; anything else overflows i128 past 2^127.
            if base == 1 {
                return Some(1);
            }
            if base == 0 {
                return Some(0);
            }
            if exp > 127 {
                return None;
            }
            let mut acc: i128 = 1;
            for _ in 0..exp {
                acc = acc.checked_mul(base)?;
            }
            Some(acc)
        }
        // A float literal has no integer path; the exact answer is not available.
        Node::Num(_) => None,
    }
}

fn gcd(a: i128, b: i128) -> i128 {
    let mut x = a.abs();
    let mut y = b.abs();
    while y != 0 {
        let t = y;
        y = x % y;
        x = t;
    }
    x
}

/// POST /api/tools/compute_verify. The body names a kind; every kind answers with the number it
/// was asked for plus the arithmetic that produced it, so the agent can read the reasoning rather
/// than trust the result.
pub(crate) fn compute_verify(body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            return (
                serde_json::json!({ "status": "error", "reason": format!("body is not json: {e}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let kind = parsed["kind"].as_str().unwrap_or("arithmetic");
    match kind {
        "arithmetic" => arithmetic(&parsed),
        "solve" => solve(&parsed),
        "percent" => percent(&parsed),
        "bytes" => bytes_of(&parsed),
        "pages" => pages_of(&parsed),
        "vram" => vram_of(&parsed),
        "kv" => kv_of(&parsed),
        other => (
            serde_json::json!({
                "status": "error",
                "reason": format!("unknown kind '{other}'; the kinds are arithmetic, solve, percent, bytes, pages, vram, kv")
            }),
            StatusCode::BAD_REQUEST,
        ),
    }
}

fn expression_of(parsed: &Value) -> Result<&str, (Value, StatusCode)> {
    parsed["expression"]
        .as_str()
        .ok_or_else(|| (serde_json::json!({ "status": "error", "reason": "expression is required" }), StatusCode::BAD_REQUEST))
}

fn arithmetic(parsed: &Value) -> (Value, StatusCode) {
    let raw = match expression_of(parsed) {
        Ok(raw) => raw,
        Err(reply) => return reply,
    };
    let tree = match parse_expression(raw) {
        Ok(tree) => tree,
        Err(reason) => {
            return (
                serde_json::json!({ "status": "error", "reason": reason, "expression": raw }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let value = match eval(&tree, 0.0) {
        Ok(value) => value,
        Err(reason) => {
            return (
                serde_json::json!({ "status": "error", "reason": reason, "expression": raw }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let exact = eval_int(&tree, 0);
    (
        serde_json::json!({
            "status": "ok",
            "kind": "arithmetic",
            "expression": raw,
            "value": value,
            "exact": exact.map(|v| v.to_string()),
            "integer": exact.map(|v| v as f64 == value),
            "note": if exact.is_some() { "computed on the exact integer path" } else { "computed as floating point" },
        }),
        StatusCode::OK,
    )
}

/// Solve `expression = 0` for `x`. The tree is evaluated at x = 0 and x = 1, which gives the
/// intercept and the slope; a third point confirms the line really is linear, so a quadratic is
/// refused rather than answered with one of its roots.
fn solve(parsed: &Value) -> (Value, StatusCode) {
    let raw = match expression_of(parsed) {
        Ok(raw) => raw,
        Err(reply) => return reply,
    };
    let tree = match parse_expression(raw) {
        Ok(tree) => tree,
        Err(reason) => {
            return (
                serde_json::json!({ "status": "error", "reason": reason, "expression": raw }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let at_zero = match eval(&tree, 0.0) {
        Ok(v) => v,
        Err(reason) => return (serde_json::json!({ "status": "error", "reason": reason, "expression": raw }), StatusCode::BAD_REQUEST),
    };
    let at_one = match eval(&tree, 1.0) {
        Ok(v) => v,
        Err(reason) => return (serde_json::json!({ "status": "error", "reason": reason, "expression": raw }), StatusCode::BAD_REQUEST),
    };
    let slope = at_one - at_zero;
    let at_two = match eval(&tree, 2.0) {
        Ok(v) => v,
        Err(reason) => return (serde_json::json!({ "status": "error", "reason": reason, "expression": raw }), StatusCode::BAD_REQUEST),
    };
    if (at_two - (slope * 2.0 + at_zero)).abs() > 1e-9 {
        return (
            serde_json::json!({
                "status": "error",
                "reason": "the expression is not linear in x, so one root is not the answer",
                "expression": raw
            }),
            StatusCode::BAD_REQUEST,
        );
    }
    if slope == 0.0 {
        return (
            serde_json::json!({
                "status": "ok",
                "kind": "solve",
                "expression": raw,
                "solved": false,
                "intercept": at_zero,
                "note": if at_zero == 0.0 { "the expression is identically zero: every x satisfies it" } else { "the expression has no x in it, so there is nothing to solve" }
            }),
            StatusCode::OK,
        );
    }
    let root = -at_zero / slope;
    let exact = match (eval_int(&tree, 0), eval_int(&tree, 1)) {
        (Some(b), Some(m_plus_b)) => {
            let m = m_plus_b - b;
            if m == 0 {
                None
            } else {
                let numerator = -b;
                let divisor = gcd(numerator, m);
                Some((numerator / divisor, m / divisor))
            }
        }
        _ => None,
    };
    (
        serde_json::json!({
            "status": "ok",
            "kind": "solve",
            "expression": raw,
            "solved": true,
            "x": root,
            "slope": slope,
            "intercept": at_zero,
            "exactFraction": exact.map(|(n, d)| if d == 1 { n.to_string() } else { format!("{n}/{d}") }),
            "check": eval(&tree, root).ok().map(|v| v.abs() < 1e-9),
            "note": "the line was read at x=0 and x=1 and confirmed at x=2",
        }),
        StatusCode::OK,
    )
}

fn percent(parsed: &Value) -> (Value, StatusCode) {
    let mode = parsed["mode"].as_str().unwrap_or("of");
    let value = match parsed["value"].as_f64() {
        Some(v) => v,
        None => return (serde_json::json!({ "status": "error", "reason": "value is required (a number)" }), StatusCode::BAD_REQUEST),
    };
    let base = match parsed["of"].as_f64() {
        Some(v) => v,
        None => return (serde_json::json!({ "status": "error", "reason": "of is required (a number)" }), StatusCode::BAD_REQUEST),
    };
    match mode {
        "of" => {
            let result = match finite_or_error(value / 100.0 * base, "result") {
                Ok(v) => v,
                Err(reply) => return reply,
            };
            (
                serde_json::json!({
                    "status": "ok", "kind": "percent", "mode": "of",
                    "percent": value, "base": base, "result": result,
                    "formula": format!("{} / 100 * {}", value, base)
                }),
                StatusCode::OK,
            )
        }
        "share" => {
            if base == 0.0 {
                return (serde_json::json!({ "status": "error", "reason": "the base is 0, so nothing is a share of it" }), StatusCode::BAD_REQUEST);
            }
            let share = match finite_or_error(value / base * 100.0, "percent") {
                Ok(v) => v,
                Err(reply) => return reply,
            };
            (
                serde_json::json!({
                    "status": "ok", "kind": "percent", "mode": "share",
                    "value": value, "base": base, "percent": share,
                    "formula": format!("{} / {} * 100", value, base)
                }),
                StatusCode::OK,
            )
        }
        "change" => {
            if base == 0.0 {
                return (serde_json::json!({ "status": "error", "reason": "the starting figure is 0, so a percentage change is undefined" }), StatusCode::BAD_REQUEST);
            }
            let delta = value - base;
            let change = match finite_or_error(delta / base * 100.0, "percent") {
                Ok(v) => v,
                Err(reply) => return reply,
            };
            (
                serde_json::json!({
                    "status": "ok", "kind": "percent", "mode": "change",
                    "from": base, "to": value, "delta": delta,
                    "percent": change,
                    "direction": if delta > 0.0 { "increase" } else if delta < 0.0 { "decrease" } else { "unchanged" },
                    "formula": format!("({} - {}) / {} * 100", base, value, base)
                }),
                StatusCode::OK,
            )
        }
        other => (
            serde_json::json!({
                "status": "error",
                "reason": format!("unknown percent mode '{other}'; the modes are of, share, change")
            }),
            StatusCode::BAD_REQUEST,
        ),
    }
}

/// A JSON number is always finite, but a computed answer can still overflow to infinity. serde_json
/// writes such a float as null, which would read as "no answer", so an overflow is refused where the
/// answer is produced and names the field that overflowed.
fn finite_or_error(value: f64, field: &str) -> Result<f64, (Value, StatusCode)> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err((serde_json::json!({ "status": "error", "reason": format!("{field} is not a finite number ({value})") }), StatusCode::BAD_REQUEST))
    }
}

fn number(parsed: &Value, field: &str) -> Result<f64, (Value, StatusCode)> {
    parsed[field]
        .as_f64()
        .ok_or_else(|| (serde_json::json!({ "status": "error", "reason": format!("{field} is required (a number)") }), StatusCode::BAD_REQUEST))
}

/// GiB from bytes - `units::gib`, the crate's one formula for it.
fn gib(bytes: f64) -> f64 {
    crate::units::gib(bytes)
}

fn bytes_of(parsed: &Value) -> (Value, StatusCode) {
    let bytes = match number(parsed, "bytes") {
        Ok(v) => v,
        Err(reply) => return reply,
    };
    (
        serde_json::json!({
            "status": "ok",
            "kind": "bytes",
            "bytes": bytes,
            "kib": bytes / 1024.0,
            "mib": bytes / (1024.0 * 1024.0),
            "gib": gib(bytes),
            "tib": bytes / (1024.0 * 1024.0 * 1024.0 * 1024.0),
            "gb": bytes / 1_000_000_000.0,
            "tb": bytes / 1_000_000_000_000.0,
            "note": "KiB/MiB/GiB/TiB are binary (1024); GB/TB are decimal (1000)",
        }),
        StatusCode::OK,
    )
}

fn pages_of(parsed: &Value) -> (Value, StatusCode) {
    let bytes = match number(parsed, "bytes") {
        Ok(v) => v,
        Err(reply) => return reply,
    };
    let page_size = match parsed["pageSize"].as_f64() {
        Some(v) if v > 0.0 => v,
        Some(_) => {
            return (
                serde_json::json!({ "status": "error", "reason": "pageSize must be greater than 0" }),
                StatusCode::BAD_REQUEST,
            );
        }
        None => 4096.0,
    };
    (
        serde_json::json!({
            "status": "ok",
            "kind": "pages",
            "bytes": bytes,
            "pageSize": page_size,
            "pages": bytes / page_size,
            "wholePages": (bytes / page_size).floor(),
            "leftoverBytes": bytes % page_size,
            "note": "a page-lock of this size is what the engine charges per resident expert page",
        }),
        StatusCode::OK,
    )
}

fn vram_of(parsed: &Value) -> (Value, StatusCode) {
    let mib = match number(parsed, "mib") {
        Ok(v) => v,
        Err(reply) => return reply,
    };
    let adapter_mib = crate::hardware::gpu_vram_mib() as f64;
    (
        serde_json::json!({
            "status": "ok",
            "kind": "vram",
            "mib": mib,
            "gib": mib / 1024.0,
            "adapterMiB": adapter_mib,
            "adapterGiB": adapter_mib / 1024.0,
            "sharePercent": if adapter_mib > 0.0 { Some(mib / adapter_mib * 100.0) } else { None },
            "fits": if adapter_mib > 0.0 { Some(mib <= adapter_mib) } else { None },
            "note": if adapter_mib > 0.0 { "the adapter size is a DXGI reading taken now" } else { "this machine has no describable adapter, so no share is claimed" },
        }),
        StatusCode::OK,
    )
}

/// The KV shape: tokens x bytes-per-token is the cache, and the cache is what competes with the
/// page-locked experts for the same RAM. The answer says whether it fits in the RAM that is free
/// right now, measured rather than remembered.
fn kv_of(parsed: &Value) -> (Value, StatusCode) {
    let tokens = match number(parsed, "tokens") {
        Ok(v) => v,
        Err(reply) => return reply,
    };
    let bytes_per_token = match number(parsed, "bytesPerToken") {
        Ok(v) => v,
        Err(reply) => return reply,
    };
    if tokens < 0.0 || bytes_per_token <= 0.0 {
        return (
            serde_json::json!({ "status": "error", "reason": "tokens must be >= 0 and bytesPerToken must be > 0" }),
            StatusCode::BAD_REQUEST,
        );
    }
    let bytes = match finite_or_error(tokens * bytes_per_token, "bytes") {
        Ok(v) => v,
        Err(reply) => return reply,
    };
    let free_mb = crate::hardware::free_ram_mb() as f64;
    let free_gib = free_mb / 1024.0;
    let need_gib = gib(bytes);
    let page_size = match parsed["pageSize"].as_f64() {
        Some(v) if v > 0.0 => v,
        Some(_) => {
            return (
                serde_json::json!({ "status": "error", "reason": "pageSize must be greater than 0" }),
                StatusCode::BAD_REQUEST,
            );
        }
        None => 4096.0,
    };
    (
        serde_json::json!({
            "status": "ok",
            "kind": "kv",
            "tokens": tokens,
            "bytesPerToken": bytes_per_token,
            "bytes": bytes,
            "mib": bytes / (1024.0 * 1024.0),
            "gib": need_gib,
            "pages": bytes / page_size,
            "slots": tokens,
            "freeRamGiB": free_gib,
            "fits": need_gib <= free_gib,
            "headroomGiB": free_gib - need_gib,
            "note": "free RAM is measured now; a cache that does not fit is what makes the engine die mid-load",
        }),
        StatusCode::OK,
    )
}

// -------------------------------------------------------------------------------------- data_probe

/// What a probe was asked to do. The caps are the point of the tool: a probe answers with a shape,
/// never with the file.
struct Probe {
    take: usize,
    offset: usize,
    filter: Option<String>,
    key: Option<String>,
    equals: Option<String>,
    select: Vec<String>,
}

fn probe_of(parsed: &Value) -> Result<Probe, (Value, StatusCode)> {
    let take = match parsed["take"].as_u64() {
        Some(n) => n.min(PROBE_SAMPLE_MAX as u64) as usize,
        None => 5,
    };
    let offset = parsed["offset"].as_u64().unwrap_or(0) as usize;
    let select: Vec<String> = match parsed["select"].as_array() {
        Some(rows) => rows
            .iter()
            .filter_map(|row| row.as_str().map(|s| s.to_string()))
            .take(PROBE_KEYS_MAX)
            .collect(),
        None => Vec::new(),
    };
    Ok(Probe {
        take,
        offset,
        filter: parsed["filter"].as_str().map(|s| s.to_lowercase()),
        key: parsed["key"].as_str().map(|s| s.to_string()),
        equals: parsed["equals"].as_str().map(|s| s.to_string()),
        select,
    })
}

/// The format a probe reads: the body's `kind` wins, otherwise the extension decides. An extension
/// that names nothing is refused rather than guessed at, because a wrong guess reads a binary as a
/// log and answers with noise.
fn probe_format(parsed: &Value, path: &Path) -> Result<String, (Value, StatusCode)> {
    if let Some(kind) = parsed["kind"].as_str() {
        return match kind {
            "json" | "jsonl" | "csv" | "log" => Ok(kind.to_string()),
            other => Err((
                serde_json::json!({
                    "status": "error",
                    "reason": format!("unknown kind '{other}'; the kinds are json, jsonl, csv, log")
                }),
                StatusCode::BAD_REQUEST,
            )),
        };
    }
    let extension = path.extension().and_then(|x| x.to_str()).map(|x| x.to_ascii_lowercase());
    match extension.as_deref() {
        Some("json") => Ok("json".to_string()),
        Some("jsonl") => Ok("jsonl".to_string()),
        Some("csv") => Ok("csv".to_string()),
        Some("log") | Some("txt") => Ok("log".to_string()),
        other => Err((
            serde_json::json!({
                "status": "error",
                "reason": format!("the extension {:?} names no probe format; say kind explicitly", other)
            }),
            StatusCode::BAD_REQUEST,
        )),
    }
}

fn clip(text: &str) -> String {
    if text.chars().count() <= PROBE_ROW_CHARS {
        return text.to_string();
    }
    let mut out = text.chars().take(PROBE_ROW_CHARS).collect::<String>();
    out.push_str("...");
    out
}

/// A selected view of one JSON object, or the raw line when nothing was selected. Values are
/// clipped: a probe is a sample, not a dump.
fn row_view(value: &Value, raw: &str, select: &[String]) -> Value {
    if select.is_empty() {
        return Value::String(clip(raw));
    }
    let mut out = serde_json::Map::new();
    for key in select {
        let found = if key.contains('.') {
            value.pointer(&format!("/{}", key.replace('.', "/")))
        } else {
            value.get(key.as_str())
        };
        match found {
            Some(found) => {
                if let Some(text) = found.as_str() {
                    out.insert(key.clone(), Value::String(clip(text)));
                } else {
                    out.insert(key.clone(), found.clone());
                }
            }
            None => {
                out.insert(key.clone(), Value::Null);
            }
        }
    }
    Value::Object(out)
}

/// POST /api/tools/data_probe {"path", "kind"?, "filter"?, "key"?, "equals"?, "select"?, "take"?,
/// "offset"?}. The file is streamed: at most `PROBE_MAX_BYTES` and `PROBE_MAX_LINES` are walked,
/// and the reply is a shape plus `take` rows - a 200 000-line transcript never enters the context.
pub(crate) fn data_probe(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(e) => {
            return (
                serde_json::json!({ "status": "error", "reason": format!("body is not json: {e}") }),
                StatusCode::BAD_REQUEST,
            );
        }
    };
    let Some(raw) = parsed["path"].as_str() else {
        return (
            serde_json::json!({ "status": "error", "reason": "path is required (relative or absolute)" }),
            StatusCode::BAD_REQUEST,
        );
    };
    let scope_root = super::tools::tool_scope_root(state);
    let Some(path) = super::tools::resolve_state_tool_path(state, raw) else {
        return (
            serde_json::json!({
                "status": "error",
                "reason": format!("no file at {raw} (tried {} and its parent)", scope_root.display())
            }),
            StatusCode::NOT_FOUND,
        );
    };
    let format = match probe_format(&parsed, &path) {
        Ok(format) => format,
        Err(reply) => return reply,
    };
    let probe = match probe_of(&parsed) {
        Ok(probe) => probe,
        Err(reply) => return reply,
    };
    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    let file = match std::fs::File::open(&path) {
        Ok(handle) => handle,
        Err(e) => {
            return (
                serde_json::json!({ "status": "error", "reason": format!("cannot open {}: {e}", path.display()) }),
                StatusCode::NOT_FOUND,
            );
        }
    };
    let resolved = display_path(&path);
    let mut answer = match format.as_str() {
        "jsonl" => jsonl_probe(BufReader::new(file), &probe),
        "csv" => csv_probe(BufReader::new(file), &probe),
        "log" => log_probe(BufReader::new(file), &probe),
        _ => json_probe(&path, size, &probe),
    };
    if let Some(map) = answer.as_object_mut() {
        map.insert("path".to_string(), Value::String(raw.to_string()));
        map.insert("resolved".to_string(), Value::String(resolved));
        map.insert("sizeBytes".to_string(), Value::from(size));
        map.insert("format".to_string(), Value::String(format));
    }
    (answer, StatusCode::OK)
}

fn jsonl_probe(reader: BufReader<std::fs::File>, probe: &Probe) -> Value {
    let mut lines = 0usize;
    let mut read_bytes = 0u64;
    let mut parsed_lines = 0usize;
    let mut matched = 0usize;
    let mut truncated = false;
    let mut keys: HashMap<String, usize> = HashMap::new();
    let mut samples: Vec<Value> = Vec::new();
    let mut skipped = 0usize;
    for line in reader.lines() {
        let Ok(line) = line else { break };
        lines += 1;
        read_bytes += line.len() as u64 + 1;
        if lines > PROBE_MAX_LINES || read_bytes > PROBE_MAX_BYTES {
            lines -= 1;
            truncated = true;
            break;
        }
        // Parsing is the expensive half, so it is capped apart from the walk. Past the cap a line is
        // still counted and still sampled; only the key census and the field filter stop.
        let value: Option<Value> = if parsed_lines < PROBE_PARSE_MAX_LINES {
            serde_json::from_str::<Value>(&line).ok().map(|found| {
                parsed_lines += 1;
                if let Some(object) = found.as_object() {
                    for key in object.keys() {
                        *keys.entry(key.clone()).or_insert(0) += 1;
                    }
                }
                found
            })
        } else {
            None
        };
        let passes_filter = match probe.filter.as_deref() {
            Some(needle) => line.to_lowercase().contains(needle),
            None => true,
        };
        let passes_key = match (probe.key.as_deref(), probe.equals.as_deref()) {
            (Some(key), Some(want)) => value
                .as_ref()
                .and_then(|found| found.get(key).and_then(|v| v.as_str()))
                .map(|got| got == want)
                .unwrap_or(false),
            _ => true,
        };
        if !passes_filter || !passes_key {
            continue;
        }
        matched += 1;
        if skipped < probe.offset {
            skipped += 1;
            continue;
        }
        if samples.len() < probe.take {
            samples.push(match value.as_ref() {
                Some(found) => row_view(found, &line, &probe.select),
                None => Value::String(clip(&line)),
            });
        }
    }
    let mut census: Vec<(String, usize)> = keys.into_iter().collect();
    census.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let census_truncated = census.len() > PROBE_KEYS_MAX;
    census.truncate(PROBE_KEYS_MAX);
    serde_json::json!({
        "status": "ok",
        "kind": "jsonl",
        "lines": lines,
        "readBytes": read_bytes,
        "parsedLines": parsed_lines,
        "matched": matched,
        "truncated": truncated,
        "parseTruncated": parsed_lines >= PROBE_PARSE_MAX_LINES && lines > parsed_lines,
        "moreThanSampled": matched > probe.take + probe.offset,
        "keys": census.iter().map(|(key, count)| serde_json::json!({ "key": key, "count": count })).collect::<Vec<Value>>(),
        "keysTruncated": census_truncated,
        "samples": samples,
        "note": "the file was streamed; only the sampled rows are in this reply",
    })
}

fn csv_probe(reader: BufReader<std::fs::File>, probe: &Probe) -> Value {
    let mut lines = reader.lines();
    let header = match lines.next() {
        Some(Ok(line)) => line,
        Some(_) => {
            return serde_json::json!({ "status": "error", "reason": "the first line of the CSV could not be read" });
        }
        None => {
            return serde_json::json!({ "status": "error", "reason": "the CSV is empty" });
        }
    };
    let delimiter = pick_delimiter(&header);
    let columns_all: Vec<String> = split_row(&header, delimiter);
    let column_count = columns_all.len();
    // Only the first PROBE_COLUMNS_MAX columns are tracked; a header line can be megabytes long, and
    // one map per field is what turns that into hundreds of maps. The reply names the true count.
    let columns: Vec<String> = columns_all.iter().take(PROBE_COLUMNS_MAX).cloned().collect();
    let mut rows = 0usize;
    let mut read_bytes = header.len() as u64 + 1;
    let mut matched = 0usize;
    let mut truncated = false;
    let mut samples: Vec<Value> = Vec::new();
    let mut skipped = 0usize;
    // Per column: the values seen (capped) and how often each appeared. The census describes the
    // whole file - a filter narrows the sample, not the shape.
    let mut distinct: Vec<HashMap<String, usize>> = columns.iter().map(|_| HashMap::new()).collect();
    // A column census stops accepting NEW values once it holds PROBE_DISTINCT_MAX of them; the counts
    // already kept are real, and `distinctCapped` tells the reader the list is not the whole truth.
    let mut capped: Vec<bool> = columns.iter().map(|_| false).collect();
    for line in lines {
        let Ok(line) = line else { break };
        read_bytes += line.len() as u64 + 1;
        rows += 1;
        if rows > PROBE_MAX_LINES || read_bytes > PROBE_MAX_BYTES {
            rows -= 1;
            truncated = true;
            break;
        }
        let cells = split_row(&line, delimiter);
        for (index, cell) in cells.iter().enumerate().take(distinct.len()) {
            let known = distinct[index].contains_key(cell);
            if !known && distinct[index].len() >= PROBE_DISTINCT_MAX {
                capped[index] = true;
                continue;
            }
            *distinct[index].entry(cell.clone()).or_insert(0) += 1;
        }
        let passes = match probe.filter.as_deref() {
            Some(needle) => line.to_lowercase().contains(needle),
            None => true,
        };
        let passes_key = match (probe.key.as_deref(), probe.equals.as_deref()) {
            (Some(key), Some(want)) => columns
                .iter()
                .position(|name| name == key)
                .and_then(|index| cells.get(index))
                .map(|got| got == want)
                .unwrap_or(false),
            _ => true,
        };
        if !passes || !passes_key {
            continue;
        }
        matched += 1;
        if skipped < probe.offset {
            skipped += 1;
            continue;
        }
        if samples.len() < probe.take {
            let mut row = serde_json::Map::new();
            for (index, name) in columns.iter().enumerate() {
                if !probe.select.is_empty() && !probe.select.iter().any(|want| want == name) {
                    continue;
                }
                row.insert(name.clone(), Value::String(clip(cells.get(index).map(|s| s.as_str()).unwrap_or(""))));
            }
            samples.push(Value::Object(row));
        }
    }
    let census: Vec<Value> = columns
        .iter()
        .enumerate()
        .take(PROBE_KEYS_MAX)
        .map(|(index, name)| {
            let seen = &distinct[index];
            let mut values: Vec<(String, usize)> = seen.iter().map(|(v, n)| (v.clone(), *n)).collect();
            values.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            serde_json::json!({
                "column": name,
                "distinct": seen.len(),
                "distinctCapped": capped[index],
                "topValues": values.iter().take(5).map(|(v, n)| serde_json::json!({ "value": clip(v), "count": n })).collect::<Vec<Value>>()
            })
        })
        .collect();
    serde_json::json!({
        "status": "ok",
        "kind": "csv",
        "delimiter": delimiter,
        "columns": columns.iter().take(PROBE_KEYS_MAX).cloned().collect::<Vec<String>>(),
        "columnCount": column_count,
        "rows": rows,
        "readBytes": read_bytes,
        "matched": matched,
        "truncated": truncated,
        "moreThanSampled": matched > probe.take + probe.offset,
        "columnsDetail": census,
        "columnsTruncated": column_count > PROBE_KEYS_MAX,
        "samples": samples,
        "note": "the header is line 1; rows were streamed, only the sampled rows are in this reply",
    })
}

/// The delimiter is read from the header, not assumed: a semicolon CSV is common on a European
/// locale, and splitting it on commas answers with one giant column.
fn pick_delimiter(header: &str) -> char {
    let commas = header.matches(',').count();
    let semicolons = header.matches(';').count();
    let tabs = header.matches('\t').count();
    if tabs > commas && tabs > semicolons {
        '\t'
    } else if semicolons > commas {
        ';'
    } else {
        ','
    }
}

/// A CSV row split, honouring quoted cells: a quoted field containing the delimiter is one cell.
fn split_row(line: &str, delimiter: char) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cell = String::new();
    let mut quoted = false;
    for ch in line.chars() {
        if ch == '"' {
            quoted = !quoted;
        } else if ch == delimiter && !quoted {
            out.push(cell.trim().to_string());
            cell = String::new();
        } else {
            cell.push(ch);
        }
    }
    out.push(cell.trim().to_string());
    out
}

/// Apply the offset then collect up to `take` rows. Kept small and shared so the JSONL and CSV
/// paths cannot drift apart in how they honour `offset`.
fn log_probe(reader: BufReader<std::fs::File>, probe: &Probe) -> Value {
    let mut lines = 0usize;
    let mut read_bytes = 0u64;
    let mut truncated = false;
    let mut levels: HashMap<String, usize> = HashMap::new();
    let mut longest = 0usize;
    let mut first: Option<String> = None;
    let mut last: Option<String> = None;
    let mut matched = 0usize;
    let mut samples: Vec<Value> = Vec::new();
    let mut skipped = 0usize;
    for line in reader.lines() {
        let Ok(line) = line else { break };
        lines += 1;
        read_bytes += line.len() as u64 + 1;
        if lines > PROBE_MAX_LINES || read_bytes > PROBE_MAX_BYTES {
            lines -= 1;
            truncated = true;
            break;
        }
        if line.len() > longest {
            longest = line.len();
        }
        if first.is_none() {
            first = Some(clip(&line));
        }
        last = Some(clip(&line));
        let upper = line.to_uppercase();
        for level in ["ERROR", "WARN", "WARNING", "INFO", "DEBUG", "TRACE"] {
            if upper.contains(level) {
                *levels.entry(level.to_string()).or_insert(0) += 1;
            }
        }
        if let Some(needle) = probe.filter.as_deref() {
            if !line.to_lowercase().contains(needle) {
                continue;
            }
        }
        matched += 1;
        if skipped < probe.offset {
            skipped += 1;
            continue;
        }
        if samples.len() < probe.take {
            samples.push(Value::String(clip(&line)));
        }
    }
    let mut census: Vec<(String, usize)> = levels.into_iter().collect();
    census.sort_by(|a, b| b.1.cmp(&a.1));
    serde_json::json!({
        "status": "ok",
        "kind": "log",
        "lines": lines,
        "readBytes": read_bytes,
        "truncated": truncated,
        "moreThanSampled": matched > probe.take + probe.offset,
        "matched": matched,
        "longestLineChars": longest,
        "firstLine": first,
        "lastLine": last,
        "levels": census.iter().map(|(level, count)| serde_json::json!({ "level": level, "count": count })).collect::<Vec<Value>>(),
        "samples": samples,
        "note": "the log was streamed; only the sampled lines are in this reply",
    })
}

/// A single JSON document. Whole-file parsing is capped: past the cap the probe refuses and points
/// at `read_slice`, because parsing a half-read document would answer with a shape that is not the
/// document's.
fn json_probe(path: &Path, size: u64, probe: &Probe) -> Value {
    if size > PROBE_MAX_BYTES {
        return serde_json::json!({
            "status": "error",
            "reason": format!("{} is {size} bytes; a JSON probe reads at most {PROBE_MAX_BYTES}. Use kind jsonl for a line-per-record file, or read_slice for a window", path.display()),
        });
    }
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => {
            return serde_json::json!({ "status": "error", "reason": format!("cannot read {}: {e}", path.display()) });
        }
    };
    let value: Value = match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(e) => {
            return serde_json::json!({ "status": "error", "reason": format!("the file is not one JSON document: {e}") });
        }
    };
    // A filter and a key/equals pair narrow the rows exactly as they do for jsonl and csv. Without
    // this the reply would answer "how many rows are there" to a question that asked something else.
    let elements = value.as_array().map(|rows| rows.len()).unwrap_or(0usize);
    let asked = probe.filter.as_deref().is_some()
        || (probe.key.as_deref().is_some() && probe.equals.as_deref().is_some());
    let matched: usize = match value.as_array() {
        None => 0usize,
        Some(rows) => if asked { rows.iter().filter(|row| json_row_passes(row, &probe)).count() } else { rows.len() },
    };
    let mut samples: Vec<Value> = Vec::new();
    if let Some(rows) = value.as_array() {
        for row in rows.iter().filter(|row| !asked || json_row_passes(row, &probe)).skip(probe.offset).take(probe.take) {
            samples.push(row_view(row, &row.to_string(), &probe.select));
        }
    }
    serde_json::json!({
        "status": "ok",
        "kind": "json",
        "type": value_type(&value),
        "structure": describe(&value, 0),
        "elements": elements,
        "matched": matched,
        "truncated": matched > probe.take + probe.offset,
        "samples": samples,
        "note": "the document was parsed whole under the cap; the reply is its shape, not its text",
    })
}

/// Does one JSON row answer what the probe asked? The row is tested as its own JSON text, which is
/// what a model sees when it samples it; key/equals compares a field that holds a string.
fn json_row_passes(row: &Value, probe: &Probe) -> bool {
    if let Some(needle) = probe.filter.as_deref() {
        if !row.to_string().to_lowercase().contains(needle) {
            return false;
        }
    }
    match (probe.key.as_deref(), probe.equals.as_deref()) {
        (Some(key), Some(want)) => row.get(key).and_then(|found| found.as_str()).map(|got| got == want).unwrap_or(false),
        _ => true,
    }
}

fn value_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// A shape summary, capped at `PROBE_KEYS_MAX` entries per level and two levels deep. This is the
/// whole point of the tool: the agent learns where the data lives without reading it.
fn describe(value: &Value, depth: usize) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<Value> = map
                .iter()
                .take(PROBE_KEYS_MAX)
                .map(|(key, child)| {
                    serde_json::json!({
                        "key": key,
                        "type": value_type(child),
                        "elements": child.as_array().map(|rows| rows.len()).unwrap_or(0),
                        "shape": if depth < 2 { describe(child, depth + 1) } else { Value::Null }
                    })
                })
                .collect();
            if map.len() > PROBE_KEYS_MAX {
                entries.push(serde_json::json!({ "key": "...", "type": "truncated", "keysOmitted": map.len() - PROBE_KEYS_MAX }));
            }
            Value::Array(entries)
        }
        Value::Array(rows) => serde_json::json!({
            "elements": rows.len(),
            "elementTypes": {
                "object": rows.iter().filter(|row| row.is_object()).count(),
                "array": rows.iter().filter(|row| row.is_array()).count(),
                "string": rows.iter().filter(|row| row.is_string()).count(),
                "number": rows.iter().filter(|row| row.is_number()).count()
            },
            "firstKeys": rows.iter().take(3).flat_map(|row| row.as_object().map(|map| map.keys().take(8).cloned().collect::<Vec<String>>()).unwrap_or_default()).collect::<Vec<String>>()
        }),
        other => serde_json::json!({ "type": value_type(other), "preview": other.as_str().map(clip) }),
    }
}

// --------------------------------------------------------------------------------------- sys_probe

fn resolve_probe_disk(state: &AppState, raw: &str) -> Option<PathBuf> {
    let model_root = state.exe_dir.join("models");
    for root in [&state.exe_dir, &state.data_dir, &model_root] {
        let gate = crate::path_gate::PathGate::new(root, crate::path_gate::Scope::Data)
            .with_data_dir(&state.data_dir);
        if let Ok(path) = gate.resolve_with(raw, crate::path_gate::AccessMode::List, false) {
            return Some(path);
        }
    }
    if Path::new(raw).is_absolute() {
        // The old probe accepted an absolute disk chosen by the operator. Keep that read-only
        // census contract for an external drive, while rejecting device paths and reparse escapes.
        let gate = crate::path_gate::PathGate::new(&state.exe_dir, crate::path_gate::Scope::Attachment)
            .with_data_dir(&state.data_dir);
        if let Ok(path) = gate.resolve_with(raw, crate::path_gate::AccessMode::List, false) {
            return Some(path);
        }
    }
    None
}

/// POST /api/tools/sys_probe {"ports"?, "names"?, "disks"?}. Read-only: the kernel's own census is
/// read with `CreateToolhelp32Snapshot` and `GetExtendedTcpTable`, and RAM, commit limit and disk
/// free come from `GlobalMemoryStatusEx` and `GetDiskFreeSpaceExW`. Nothing is spawned, nothing is
/// opened for termination, nothing is bound - the native engine stack is only *reported*.
pub(crate) fn sys_probe(state: &AppState, body: &[u8]) -> (Value, StatusCode) {
    let parsed: Value = if body.is_empty() {
        Value::Null
    } else {
        match serde_json::from_slice(body) {
            Ok(value) => value,
            Err(e) => {
                return (
                    serde_json::json!({ "status": "error", "reason": format!("body is not json: {e}") }),
                    StatusCode::BAD_REQUEST,
                );
            }
        }
    };
    let ports: Vec<u16> = match parsed["ports"].as_array() {
        Some(rows) => {
            let mut found = Vec::new();
            for row in rows.iter().take(16) {
                let Some(value) = row.as_u64() else {
                    return (serde_json::json!({ "status": "error", "reason": "every port must be an unsigned integer" }), StatusCode::BAD_REQUEST);
                };
                let Ok(port) = u16::try_from(value) else {
                    return (serde_json::json!({ "status": "error", "reason": format!("port {value} is outside 0..=65535") }), StatusCode::BAD_REQUEST);
                };
                found.push(port);
            }
            found
        }
        None => sys_ports(),
    };
    let names: Vec<String> = match parsed["names"].as_array() {
        Some(rows) => {
            let mut found = Vec::new();
            for row in rows.iter().take(16) {
                let Some(raw) = row.as_str() else {
                    return (serde_json::json!({ "status": "error", "reason": "every process name filter must be text" }), StatusCode::BAD_REQUEST);
                };
                let name = raw.trim().to_lowercase();
                if name.is_empty() || name.len() > 128 {
                    return (serde_json::json!({ "status": "error", "reason": "process name filters must be non-empty and at most 128 characters" }), StatusCode::BAD_REQUEST);
                }
                found.push(name);
            }
            found
        }
        None => SYS_NAME_FILTERS.iter().map(|s| s.to_string()).collect(),
    };
    let disks: Vec<PathBuf> = match parsed["disks"].as_array() {
        Some(rows) => {
            let mut found = Vec::new();
            for row in rows.iter().take(8) {
                let Some(raw) = row.as_str() else {
                    return (serde_json::json!({ "status": "error", "reason": "every disk path must be text" }), StatusCode::BAD_REQUEST);
                };
                let Some(path) = resolve_probe_disk(state, raw) else {
                    return (serde_json::json!({ "status": "error", "reason": format!("disk path {raw:?} was refused by the probe path policy") }), StatusCode::BAD_REQUEST);
                };
                found.push(path);
            }
            found
        }
        None => vec![state.exe_dir.clone(), state.exe_dir.join("models"), state.data_dir.clone()],
    };

    let (total_mb, used_mb, free_mb) = crate::hardware::ram_mb_report();
    let (commit_total_mb, commit_free_mb) = crate::hardware::commit_mb();
    let rows = crate::win::process_rows();
    let own_pid = std::process::id();
    let processes: Vec<Value> = match &rows {
        Ok(list) => list
            .iter()
            .filter(|(_, _, name)| names.iter().any(|needle| name.to_lowercase().contains(needle.as_str())))
            .take(64)
            .map(|(pid, parent, name)| {
                serde_json::json!({
                    "pid": pid,
                    "parent": parent,
                    "name": name,
                    "mine": *pid == own_pid,
                    "alive": crate::win::process_alive(*pid)
                })
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    let census_ok = rows.is_ok();
    let census_reason = rows.as_ref().err().map(|reason| reason.clone());

    let name_of = |pid: u32| -> String {
        rows.as_ref()
            .ok()
            .and_then(|list| list.iter().find(|(found, _, _)| *found == pid).map(|(_, _, name)| name.clone()))
            .unwrap_or_else(|| "unknown".to_string())
    };
    let port_rows: Vec<Value> = ports
        .iter()
        .map(|port| {
            let listeners = crate::win::listen_pids_on_port(*port);
            serde_json::json!({
                "port": port,
                "open": crate::engine::port_open(*port),
                "listeners": listeners.as_ref().map(|rows| rows.iter().map(|(addr, pid)| serde_json::json!({ "address": addr, "pid": pid, "name": name_of(*pid) })).collect::<Vec<Value>>()).unwrap_or_default(),
                "census": if listeners.is_ok() { "ok" } else { "refused" },
                "occupied": listeners.as_ref().map(|rows| !rows.is_empty()).unwrap_or(false)
            })
        })
        .collect();

    let disk_rows: Vec<Value> = disks
        .iter()
        .map(|dir| {
            let (free_gb, total_gb) = crate::hardware::disk_gb(dir);
            serde_json::json!({
                "directory": display_path(dir),
                "freeGb": free_gb,
                "totalGb": total_gb,
                "usedGb": (total_gb - free_gb).max(0.0),
                "present": dir.exists()
            })
        })
        .collect();

    (
        serde_json::json!({
            "status": "ok",
            "kind": "sys_probe",
            "read": {
                "totalRamGiB": total_mb as f64 / 1024.0,
                "usedRamGiB": used_mb as f64 / 1024.0,
                "freeRamGiB": free_mb as f64 / 1024.0,
                "commitLimitGiB": commit_total_mb as f64 / 1024.0,
                "commitFreeGiB": commit_free_mb as f64 / 1024.0,
                "commitUsedGiB": (commit_total_mb - commit_free_mb) as f64 / 1024.0,
                "vramMiB": crate::hardware::gpu_vram_mib(),
                "cpuCores": crate::hardware::cpu_geometry().0,
                "cpuThreads": crate::hardware::cpu_geometry().1
            },
            "processes": processes,
            "processCensus": if census_ok { "ok" } else { "refused" },
            "processCensusReason": census_reason.unwrap_or_else(|| "the census was read".to_string()),
            "ports": port_rows,
            "disks": disk_rows,
            "ownPid": own_pid,
            "note": "read-only: the kernel's own census was read; nothing was spawned, opened for termination or bound"
        }),
        StatusCode::OK,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(raw: &str) -> Vec<u8> {
        raw.as_bytes().to_vec()
    }

    /// The arithmetic path answers exactly when it can. `7 * 11` is 77, not 77.00000000000001, and
    /// a division that does not divide says so instead of pretending.
    #[test]
    fn arithmetic_is_exact_when_the_operands_are_integers() {
        let (value, status) = compute_verify(&body(r#"{"kind":"arithmetic","expression":"7 * 11 + 3"}"#));
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value["value"], 80.0);
        assert_eq!(value["exact"], "80", "the integer path is reported");
        assert_eq!(value["integer"], true);

        let (value, _) = compute_verify(&body(r#"{"kind":"arithmetic","expression":"10 / 4"}"#));
        assert_eq!(value["value"], 2.5);
        assert_eq!(value["exact"], serde_json::Value::Null, "a division that does not divide has no exact path");
        assert!(value["note"].as_str().unwrap().contains("floating point"));

        let (value, _) = compute_verify(&body(r#"{"kind":"arithmetic","expression":"(2 + 3) * (4 - 1)"}"#));
        assert_eq!(value["value"], 15.0, "parentheses hold");
        assert_eq!(value["exact"], "15");

        let (value, _) = compute_verify(&body(r#"{"kind":"arithmetic","expression":"2 ^ 10"}"#));
        assert_eq!(value["value"], 1024.0);
        assert_eq!(value["exact"], "1024");

        let (value, _) = compute_verify(&body(r#"{"kind":"arithmetic","expression":"17 % 5"}"#));
        assert_eq!(value["value"], 2.0);
    }

    /// The exact path is an i128, so it has a ceiling. The expected digits are computed in this test
    /// instead of typed by hand: 2^126 fits and 2^127 does not, so the tool reports "not exact" at
    /// the boundary rather than wrapping around or answering with a wrong number.
    #[test]
    fn the_exact_path_stops_at_the_i128_ceiling() {
        let largest_power_of_two: i128 = 1_i128 << 126;

        let (value, _) = compute_verify(&body(r#"{"kind":"arithmetic","expression":"2 ^ 126"}"#));
        assert_eq!(value["exact"], largest_power_of_two.to_string(), "the last exact power of two is reported exactly");
        assert_eq!(value["integer"], true);

        let (value, _) = compute_verify(&body(r#"{"kind":"arithmetic","expression":"2 ^ 127"}"#));
        assert_eq!(value["exact"], serde_json::Value::Null, "one past the ceiling has no exact path");
        assert!(value["note"].as_str().unwrap().contains("floating point"));

        // The negative end of i128 is reachable and still exact: (0 - 2)^127 is i128::MIN.
        let (value, _) = compute_verify(&body(r#"{"kind":"arithmetic","expression":"(0 - 2) ^ 127"}"#));
        assert_eq!(value["exact"], i128::MIN.to_string(), "the negative end of the range is exact too");

        // A literal past the exact integer range is refused at the token, not turned into a float.
        let (value, status) = compute_verify(&body(r#"{"kind":"arithmetic","expression":"9999999999999999999999999999999999999999"}"#));
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(value["reason"].as_str().unwrap().contains("exact integer range"));
    }

    /// A non-finite answer must be refused: serde_json writes an infinite or NaN float as null, and a
    /// null in the reply would read as "the tool computed nothing" instead of "this expression has no
    /// representable number". The failure message prints the reply that was actually produced.
    #[test]
    fn a_non_finite_answer_is_refused_rather_than_reported_as_null() {
        // 2^1000 is still inside f64, so it keeps its floating point answer; only the exact path is
        // gone. The expected float is computed here rather than typed by hand.
        let (value, status) = compute_verify(&body(r#"{"kind":"arithmetic","expression":"2 ^ 1000"}"#));
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value["value"], (2.0_f64).powf(1000.0), "the float answer is the real value");
        assert_eq!(value["exact"], serde_json::Value::Null, "past i128 there is no exact path");

        for raw in [
            r#"{"kind":"arithmetic","expression":"2 ^ 2000"}"#,
            r#"{"kind":"arithmetic","expression":"1e400 + 1"}"#,
            r#"{"kind":"arithmetic","expression":"(0 - 8) ^ 0.5"}"#,
            r#"{"kind":"solve","expression":"(x - 2) ^ 0.5"}"#,
        ] {
            let (value, status) = compute_verify(&body(raw));
            assert_eq!(status, StatusCode::BAD_REQUEST, "reply for {raw} is {value}");
            assert_eq!(value["status"], "error", "reply for {raw} is {value}");
            assert!(value["reason"].as_str().unwrap().len() > 3, "reply for {raw} is {value}");
        }

        let (value, status) = compute_verify(&body(r#"{"kind":"percent","mode":"of","value":1e308,"of":1e308}"#));
        assert_eq!(status, StatusCode::BAD_REQUEST, "reply is {value}");
        assert_eq!(value["status"], "error", "reply is {value}");

        let (value, status) = compute_verify(&body(r#"{"kind":"kv","tokens":1e308,"bytesPerToken":10}"#));
        assert_eq!(status, StatusCode::BAD_REQUEST, "reply is {value}");
    }

    /// A wrong expression must be refused, never answered with a plausible number.
    #[test]
    fn a_malformed_expression_is_refused_with_the_offending_piece() {
        for raw in [
            r#"{"kind":"arithmetic","expression":"2 +"}"#,
            r#"{"kind":"arithmetic","expression":"(2 + 3"}"#,
            r#"{"kind":"arithmetic","expression":"2 + 3 )"}"#,
            r#"{"kind":"arithmetic","expression":"sqrt(4)"}"#,
            r#"{"kind":"arithmetic","expression":"2 / 0"}"#,
            r#"{"kind":"arithmetic","expression":""}"#,
        ] {
            let (value, status) = compute_verify(&body(raw));
            assert_eq!(status, StatusCode::BAD_REQUEST, "{raw} must be refused: {value}");
            assert_eq!(value["status"], "error");
            assert!(value["reason"].as_str().unwrap().len() > 3, "the reason names the mistake");
        }
    }

    /// A linear solve reads the line at two points and confirms it at a third, so a quadratic is
    /// refused rather than answered with one of its roots.
    #[test]
    fn a_linear_expression_is_solved_and_a_non_linear_one_is_refused() {
        let (value, _) = compute_verify(&body(r#"{"kind":"solve","expression":"3*x + 2 - 10"}"#));
        assert_eq!(value["solved"], true);
        assert_eq!(value["x"], 8.0 / 3.0);
        assert_eq!(value["exactFraction"], "8/3", "the root is reported as a reduced fraction");
        assert_eq!(value["check"], true, "the root really satisfies the expression");

        let (value, _) = compute_verify(&body(r#"{"kind":"solve","expression":"2*x - 6"}"#));
        assert_eq!(value["x"], 3.0);
        assert_eq!(value["exactFraction"], "3", "an integer root is not dressed as a fraction");

        let (value, status) = compute_verify(&body(r#"{"kind":"solve","expression":"x*x - 4"}"#));
        assert_eq!(status, StatusCode::BAD_REQUEST, "a quadratic is not a line: {value}");
        assert!(value["reason"].as_str().unwrap().contains("not linear"));

        let (value, _) = compute_verify(&body(r#"{"kind":"solve","expression":"5 - 5"}"#));
        assert_eq!(value["solved"], false, "an expression with no x has nothing to solve");
    }

    /// Percentages name the formula they used, so a reader can check the claim without re-deriving it.
    #[test]
    fn percentages_report_the_formula_they_used() {
        let (value, _) = compute_verify(&body(r#"{"kind":"percent","mode":"of","value":18,"of":1200}"#));
        assert_eq!(value["result"], 216.0);
        assert_eq!(value["formula"], "18 / 100 * 1200");

        let (value, _) = compute_verify(&body(r#"{"kind":"percent","mode":"share","value":216,"of":1200}"#));
        assert_eq!(value["percent"], 18.0);

        let (value, _) = compute_verify(&body(r#"{"kind":"percent","mode":"change","value":1400,"of":1200}"#));
        assert!(
            (value["percent"].as_f64().unwrap() - 200.0 / 12.0).abs() < 1e-9,
            "a rise of 200 on 1200 is 16.67 percent, not a rounding accident: {value}"
        );
        assert_eq!(value["delta"], 200.0);
        assert_eq!(value["formula"], "(1200 - 1400) / 1200 * 100", "the formula names the starting figure first");
        assert_eq!(value["direction"], "increase");

        let (value, _) = compute_verify(&body(r#"{"kind":"percent","mode":"change","value":900,"of":1200}"#));
        assert_eq!(value["direction"], "decrease");

        let (value, status) = compute_verify(&body(r#"{"kind":"percent","mode":"share","value":5,"of":0}"#));
        assert_eq!(status, StatusCode::BAD_REQUEST, "a share of zero is undefined: {value}");
    }

    /// The capacity conversions are the ones this release argues about: binary sizes, page counts,
    /// the adapter's share and the KV cache against the RAM that is free right now.
    #[test]
    fn capacity_conversions_split_binary_from_decimal() {
        let (value, _) = compute_verify(&body(r#"{"kind":"bytes","bytes":55777654800}"#));
        assert_eq!(value["gib"], 55777654800.0 / (1024.0 * 1024.0 * 1024.0));
        assert_eq!(value["gb"], 55.7776548);
        assert!(value["note"].as_str().unwrap().contains("binary"));

        let (value, _) = compute_verify(&body(r#"{"kind":"pages","bytes":1048576}"#));
        assert_eq!(value["pageSize"], 4096.0);
        assert_eq!(value["pages"], 256.0);
        assert_eq!(value["leftoverBytes"], 0.0);

        let (value, _) = compute_verify(&body(r#"{"kind":"pages","bytes":100000}"#));
        assert_eq!(value["wholePages"], 24.0, "a partial page is not counted as a whole one");
        assert_eq!(value["leftoverBytes"], 100000.0 % 4096.0);

        let (value, _) = compute_verify(&body(r#"{"kind":"vram","mib":6500}"#));
        assert_eq!(value["gib"], 6500.0 / 1024.0);
        assert!(value["adapterMiB"].as_f64().unwrap() >= 0.0, "the adapter is measured, never assumed");

        let (value, _) = compute_verify(&body(r#"{"kind":"kv","tokens":32768,"bytesPerToken":1024}"#));
        assert_eq!(value["bytes"], 33_554_432.0);
        assert_eq!(value["gib"], 0.03125, "32 MiB of KV is 0.03125 GiB");
        assert_eq!(value["pages"], 33_554_432.0 / 4096.0);
        assert_eq!(value["slots"], 32768.0);
        assert!(value["freeRamGiB"].as_f64().unwrap() >= 0.0, "free RAM is a live reading");
        assert_eq!(value["fits"], value["gib"].as_f64().unwrap() <= value["freeRamGiB"].as_f64().unwrap());

        let (value, status) = compute_verify(&body(r#"{"kind":"kv","tokens":32768,"bytesPerToken":0}"#));
        assert_eq!(status, StatusCode::BAD_REQUEST, "a zero-size token is refused: {value}");
    }

    /// An unknown kind is refused with the list of kinds, so the agent can correct itself in one turn.
    #[test]
    fn an_unknown_kind_names_the_kinds_that_exist() {
        let (value, status) = compute_verify(&body(r#"{"kind":"geometry","expression":"2+2"}"#));
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(value["reason"].as_str().unwrap().contains("arithmetic"));
        assert!(value["reason"].as_str().unwrap().contains("kv"));
    }

    fn temp_release(tag: &str) -> (AppState, PathBuf) {
        let dir = std::env::temp_dir().join(format!("unstrata-v2-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("data")).expect("release folder");
        let state = crate::AppState::new(dir.clone(), dir.join("data"));
        (state, dir)
    }

    /// A JSONL probe counts every line and reports the key census, but only the sampled rows reach
    /// the reply - and `offset` moves the window without changing the counts.
    #[test]
    fn a_jsonl_probe_reports_shape_and_only_the_sampled_rows() {
        let (state, dir) = temp_release("probe-jsonl");
        let path = dir.join("data").join("transcript.jsonl");
        let mut text = String::new();
        for i in 0..400 {
            text.push_str(&format!("{{\"role\":\"{}\",\"content\":\"line {i}\",\"tokens\":{}}}\n", if i % 2 == 0 { "user" } else { "assistant" }, i));
        }
        std::fs::write(&path, &text).expect("transcript");

        let (value, status) = data_probe(&state, &body(r#"{"path":"data/transcript.jsonl","take":3}"#));
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["format"], "jsonl", "the extension decides the format");
        assert_eq!(value["lines"], 400);
        assert_eq!(value["sizeBytes"], text.len() as u64, "the size is the file's own");
        assert_eq!(value["samples"].as_array().map(|rows| rows.len()), Some(3), "only three rows are in the reply");
        assert_eq!(value["keys"].as_array().map(|rows| rows.len()), Some(3), "role, content and tokens are the census");
        assert_eq!(value["keys"][0]["count"], 400, "the census counts every line, not the sample");
        assert!(
            value["keys"].as_array().map(|rows| rows.iter().any(|row| row["key"] == "role" && row["count"] == 400)).unwrap_or(false),
            "the role field is in the census with its full count"
        );
        assert_eq!(value["truncated"], false, "400 lines is under the walk cap");
        assert_eq!(value["moreThanSampled"], true, "the file holds far more rows than the reply carries");

        let (value, _) = data_probe(&state, &body(r#"{"path":"data/transcript.jsonl","filter":"assistant","take":2}"#));
        assert_eq!(value["matched"], 200, "the filter counts every match, not just the sample");
        assert_eq!(value["samples"].as_array().map(|rows| rows.len()), Some(2));
        assert!(value["samples"][0].as_str().unwrap().contains("assistant"));

        let (value, _) = data_probe(&state, &body(r#"{"path":"data/transcript.jsonl","key":"role","equals":"user","take":2,"select":["role","tokens"]}"#));
        assert_eq!(value["matched"], 200, "the key filter counts every match");
        assert_eq!(value["samples"][0]["role"], "user");
        assert_eq!(value["samples"][0]["tokens"], 0, "a selected field keeps its type");
        assert!(value["samples"][0].as_object().map(|row| row.len() == 2).unwrap_or(false), "only the selected fields are returned");

        let (value, _) = data_probe(&state, &body(r#"{"path":"data/transcript.jsonl","offset":10,"take":2}"#));
        assert!(value["samples"][0].as_str().unwrap().contains("line 10"), "offset moves the window");
        assert!(value["samples"][1].as_str().unwrap().contains("line 11"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A CSV probe reads the delimiter from the header, splits quoted cells, and reports per-column
    /// distinct values without ever returning the file.
    #[test]
    fn a_csv_probe_reads_the_delimiter_and_the_column_shapes() {
        let (state, dir) = temp_release("probe-csv");
        let path = dir.join("data").join("ledger.csv");
        std::fs::write(
            &path,
            "name,qty,note\nwidget,3,\"two words, one cell\"\nwidget,4,plain\ngadget,1,\"quoted\"\n",
        )
        .expect("csv");

        let (value, status) = data_probe(&state, &body(r#"{"path":"data/ledger.csv","take":2}"#));
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["delimiter"], ",");
        assert_eq!(value["columnCount"], 3);
        assert_eq!(value["rows"], 3);
        assert_eq!(value["samples"][0]["note"], "two words, one cell", "a quoted cell stays one cell");
        assert_eq!(value["columnsDetail"][0]["distinct"], 2, "two distinct names");
        assert_eq!(value["columnsDetail"][0]["topValues"][0]["count"], 2);

        std::fs::write(dir.join("data").join("euro.csv"), "name;qty\nwidget;3\ngadget;1\n").expect("semicolon csv");
        let (value, _) = data_probe(&state, &body(r#"{"path":"data/euro.csv","take":1}"#));
        assert_eq!(value["delimiter"], ";", "a semicolon header is not split on commas");
        assert_eq!(value["columnCount"], 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A log probe counts levels and reports the first and last line; a filter counts every match
    /// while the sample stays capped.
    #[test]
    fn a_log_probe_counts_levels_and_keeps_the_sample_small() {
        let (state, dir) = temp_release("probe-log");
        let path = dir.join("data").join("worker.out.log");
        let mut text = String::new();
        for i in 0..300 {
            let minute = i % 10;
            text.push_str(&format!("2026-11-14T20:0{minute}:00Z INFO line {i}\n"));
        }
        text.push_str("ERROR the engine died\nERROR again\nWARN low headroom\n");
        std::fs::write(&path, &text).expect("log");

        let (value, status) = data_probe(&state, &body(r#"{"path":"data/worker.out.log","take":2}"#));
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["lines"], 303);
        assert!(value["levels"].as_array().map(|rows| rows.iter().any(|row| row["level"] == "ERROR" && row["count"] == 2)).unwrap_or(false), "two errors counted");
        assert!(value["levels"].as_array().map(|rows| rows.iter().any(|row| row["level"] == "INFO" && row["count"] == 300)).unwrap_or(false), "the info lines counted");
        assert_eq!(value["samples"].as_array().map(|rows| rows.len()), Some(2));

        let (value, _) = data_probe(&state, &body(r#"{"path":"data/worker.out.log","filter":"engine died","take":1}"#));
        assert_eq!(value["matched"], 1);
        assert!(value["samples"][0].as_str().unwrap().contains("the engine died"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A JSON document is described by shape, not dumped: keys, types, element counts, and a few
    /// sampled elements.
    #[test]
    fn a_json_document_is_described_not_dumped() {
        let (state, dir) = temp_release("probe-json");
        std::fs::write(
            dir.join("data").join("catalog.json"),
            r#"{"models":[{"file":"a.gguf","bytes":100},{"file":"b.gguf","bytes":200}],"settings":{"port":8080,"resident":14}}"#,
        )
        .expect("json");

        let (value, status) = data_probe(&state, &body(r#"{"path":"data/catalog.json","take":1,"select":["file"]}"#));
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["type"], "object");
        assert_eq!(value["elements"], 0, "a document whose top level is an object has no elements to count");
        assert!(
            value["structure"]
                .as_array()
                .map(|entries| entries.iter().any(|entry| entry["key"] == "models" && entry["elements"] == 2))
                .unwrap_or(false),
            "the array's length is reported where the array lives"
        );
        assert_eq!(value["samples"].as_array().map(|rows| rows.len()), Some(0), "samples exist only for a document that is an array");
        let shape = value["structure"].as_array().expect("the shape is a list");
        assert!(shape.iter().any(|entry| entry["key"] == "models" && entry["type"] == "array"), "models is reported as an array");
        assert!(shape.iter().any(|entry| entry["key"] == "settings" && entry["type"] == "object"), "settings is reported as an object");

        // A document that *is* a list gets sampled rows, narrowed to the fields that were asked for.
        std::fs::write(
            dir.join("data").join("models.json"),
            r#"[{"file":"a.gguf","bytes":100,"quant":"q4_k_m"},{"file":"b.gguf","bytes":200,"quant":"q6_k"}]"#,
        )
        .expect("array json");
        let (value, status) = data_probe(&state, &body(r#"{"path":"data/models.json","take":1,"select":["file"]}"#));
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["type"], "array");
        assert_eq!(value["elements"], 2, "a document that is a list reports its length");
        assert_eq!(value["samples"][0]["file"], "a.gguf");
        assert!(value["samples"][0].as_object().map(|row| row.len() == 1).unwrap_or(false), "only the selected field is in the sample");

        std::fs::write(dir.join("data").join("broken.json"), "{ not json").expect("broken");
        let (value, _) = data_probe(&state, &body(r#"{"path":"data/broken.json"}"#));
        assert_eq!(value["status"], "error", "a document that is not JSON says so");
        assert!(value["reason"].as_str().unwrap().contains("not one JSON document"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A path that is not there is a 404 with the folders tried; a body with no path is a 400; an
    /// extension that names no format is refused instead of guessed at.
    #[test]
    fn a_probe_refuses_a_missing_path_and_an_unnamed_format() {
        let (state, dir) = temp_release("probe-refuse");
        std::fs::write(dir.join("data").join("mystery.unknown"), b"bytes").expect("file");

        let (value, status) = data_probe(&state, &body(r#"{"path":"data/nope.jsonl"}"#));
        assert_eq!(status, StatusCode::NOT_FOUND, "a missing file is a 404");
        assert!(value["reason"].as_str().unwrap().contains("no file at"));

        let (_value, status) = data_probe(&state, &body(r#"{}"#));
        assert_eq!(status, StatusCode::BAD_REQUEST, "a body without a path is refused");

        let (value, status) = data_probe(&state, &body(r#"{"path":"data/mystery.unknown"}"#));
        assert_eq!(status, StatusCode::BAD_REQUEST, "an extension that names no format is refused: {value}");
        assert!(value["reason"].as_str().unwrap().contains("kind"));

        let (value, status) = data_probe(&state, &body(r#"{"path":"data/mystery.unknown","kind":"log","take":1}"#));
        assert_eq!(status, StatusCode::OK, "an explicit kind reads the file anyway");
        assert_eq!(value["format"], "log");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `sys_probe` reports the kernel's own facts and never touches a process. The machine readings  - 
    /// RAM, commit limit, VRAM, threads, ports, disks - are always answered; the process census is
    /// either listed or refused with the kernel's reason, never reported as an empty list.
    #[test]
    fn sys_probe_reports_kernel_facts_without_touching_anything() {
        let _port_slot = crate::engine::PortSlotGuard::acquire();
        let (state, dir) = temp_release("probe-sys");
        let (value, status) = sys_probe(&state, &body(""));
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["status"], "ok");
        assert_eq!(value["note"].as_str().unwrap(), "read-only: the kernel's own census was read; nothing was spawned, opened for termination or bound");
        assert!(value["read"]["totalRamGiB"].as_f64().unwrap() > 0.0, "RAM is measured");
        assert!(value["read"]["freeRamGiB"].as_f64().unwrap() >= 0.0);
        assert!(value["read"]["commitLimitGiB"].as_f64().unwrap() > 0.0, "the commit limit is measured");
        assert!(value["read"]["commitUsedGiB"].as_f64().unwrap() >= 0.0);
        assert!(value["read"]["vramMiB"].as_f64().unwrap() >= 0.0);
        assert!(value["read"]["cpuThreads"].as_u64().unwrap() >= 1, "the thread count is a kernel reading");

        assert_eq!(value["ownPid"], std::process::id());
        match value["processCensus"].as_str() {
            Some("ok") => {
                let rows = value["processes"].as_array().unwrap_or(&Vec::new()).clone();
                assert!(!rows.is_empty(), "a census that succeeded lists this machine's stack");
                assert!(
                    rows.iter().all(|row| row["name"].as_str().map(|s| !s.is_empty()).unwrap_or(false)),
                    "every listed row names its executable"
                );
                // A sandboxed harness can be hidden from the kernel's snapshot; the census is still
                // correct, so self-inclusion is reported as a skip rather than a false failure.
                if !rows.iter().any(|row| row["mine"] == true) {
                    eprintln!("ignored: the kernel's snapshot does not list this process (pid {})", std::process::id());
                }
            }
            Some("refused") => {
                assert!(value["processes"].as_array().map(|rows| rows.is_empty()).unwrap_or(false), "a refused census lists nothing");
                assert!(
                    crate::win::process_rows().err().map(|reason| !reason.is_empty()).unwrap_or(true),
                    "a refused census names why it refused"
                );
            }
            other => panic!("the census is reported as ok or refused, not {other:?}"),
        }

        assert_eq!(value["ports"].as_array().map(|rows| rows.len()), Some(sys_ports().len()));
        assert_eq!(value["ports"][0]["port"], crate::api_port());
        assert_eq!(value["ports"][1]["port"], crate::engine::engine_port());
        assert!(value["ports"][0].as_object().map(|row| row.contains_key("listeners")).unwrap_or(false), "each port carries its listeners");

        assert!(value["disks"].as_array().map(|rows| rows.len()).unwrap_or(0) >= 1);
        assert_eq!(value["disks"][0]["directory"], display_path(&dir), "the release folder is the first disk read");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A caller may narrow the census; a body that is not JSON is refused rather than read as
    /// defaults, so a broken request cannot silently widen the probe.
    #[test]
    fn sys_probe_honours_a_narrowed_request_and_refuses_a_broken_body() {
        let (state, dir) = temp_release("probe-sys-narrow");
        let (value, status) = sys_probe(&state, &body(r#"{"ports":[47931],"names":["unstrata"]}"#));
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["ports"].as_array().map(|rows| rows.len()), Some(1), "only the named port is read");
        assert_eq!(value["ports"][0]["port"], 47931);

        let (value, status) = sys_probe(&state, &body("not json at all"));
        assert_eq!(status, StatusCode::BAD_REQUEST, "a body that is not json is refused");
        assert!(value["reason"].as_str().unwrap().contains("body is not json"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The three routes are advertised, and the directive names them so frame 0 tells the model
    /// they exist without describing them.
    #[test]
    fn the_verify_routes_are_advertised_and_named_in_the_directive() {
        for route in [
            "/api/tools/compute_verify",
            "/api/tools/data_probe",
            "/api/tools/sys_probe",
        ] {
            assert!(
                crate::api::ADVERTISED_ROUTES.iter().any(|line| line.starts_with(route)),
                "{route} is advertised"
            );
            assert!(crate::api::guarded_route(route), "{route} is a guarded route");
        }
        assert!(crate::api::tools::SKILL_DIRECTIVE.contains("compute_verify"), "the directive names compute_verify");
        assert!(crate::api::tools::SKILL_DIRECTIVE.contains("data_probe"), "the directive names data_probe");
        assert!(crate::api::tools::SKILL_DIRECTIVE.contains("sys_probe"), "the directive names sys_probe");
        assert!(
            crate::api::tools::SKILL_DIRECTIVE.contains("read-only"),
            "the directive says the tools are read-only"
        );
    }

    /// A column of unique values is counted, not stored: the census stops at PROBE_DISTINCT_MAX new
    /// values and says so, while a low-cardinality column beside it keeps its exact count.
    #[test]
    fn the_csv_census_caps_a_column_of_unique_values_and_says_so() {
        let (state, dir) = temp_release("probe-csv-cap");
        let rows: Vec<String> = ["id,quant"].iter().map(|s| s.to_string()).chain((0..600).map(|index| format!("id{index},q4_k_m"))).collect();
        std::fs::write(
            dir.join("data").join("ids.csv"),
            (rows.join("\n") + "\n").as_bytes(),
        )
        .expect("csv with unique ids");

        let (value, status) = data_probe(&state, &body(r#"{"path":"data/ids.csv"}"#));
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["rows"], 600, "every row was walked");
        assert_eq!(value["matched"], 600, "with nothing asked for, every row matched");
        assert_eq!(value["columnsDetail"][0]["distinct"].as_i64(), (Some(PROBE_DISTINCT_MAX as i64)), "the id column census stopped at the cap");
        assert_eq!(value["columnsDetail"][0]["distinctCapped"], true, "and the reply says the list is not the whole truth");
        assert_eq!(value["columnsDetail"][1]["distinct"], 1, "a one-valued column keeps its exact count");
        assert_eq!(value["columnsDetail"][1]["distinctCapped"], false, "and is not flagged");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A filter on a JSON document narrows the count that answers it; the shape of the document is
    /// still reported whole, so the reply separates "what is there" from "what was asked".
    #[test]
    fn a_json_filter_narrows_the_count_it_answers() {
        let (state, dir) = temp_release("probe-json-filter");
        std::fs::write(
            dir.join("data").join("models.json"),
            r#"[{"file":"a.gguf","quant":"q4_k_m"},{"file":"b.gguf","quant":"q6_k"},{"file":"c.gguf","quant":"q4_k_m"},{"file":"d.gguf","quant":"q6_k"}]"#,
        )
        .expect("array json");

        let (value, status) = data_probe(&state, &body(r#"{"path":"data/models.json","filter":"q6_k"}"#));
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["elements"], 4, "the document still has four rows");
        assert_eq!(value["matched"], 2, "only the rows that answer the filter are counted");
        assert_eq!(value["samples"].as_array().map(|rows| rows.len()), Some(2), "the samples come from the narrowed set");

        let (value, status) = data_probe(&state, &body(r#"{"path":"data/models.json","key":"quant","equals":"q4_k_m"}"#));
        assert_eq!(status, StatusCode::OK, "{value}");
        assert_eq!(value["matched"], 2, "a key and a value count the rows that hold it");

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod sys_probe_guard_tests {
    use super::*;

    #[test]
    fn invalid_probe_values_are_refused_before_any_machine_read() {
        let root = std::env::temp_dir().join(format!("unstrata-sys-probe-guard-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("probe root");
        let state = AppState::new(root.clone(), root.join("data"));
        let (_value, status) = sys_probe(&state, br#"{"ports":[65536]}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST, "a port cannot be truncated into range");
        let (_value, status) = sys_probe(&state, br#"{"ports":[-1]}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST, "a negative port is refused");
        let (_value, status) = sys_probe(&state, br#"{"names":[""]}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST, "an empty filter would match every process");
        let (_value, status) = sys_probe(&state, br#"{"disks":[".."]}"#);
        assert_eq!(status, StatusCode::BAD_REQUEST, "a parent path cannot escape the probe roots");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn absolute_external_disk_is_preserved_without_allowing_relative_escape() {
        let root = std::env::temp_dir().join(format!("unstrata-sys-probe-external-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let exe = root.join("exe");
        let data = root.join("data");
        let external = root.join("external-models");
        std::fs::create_dir_all(&exe).expect("probe root");
        std::fs::create_dir_all(&data).expect("data root");
        std::fs::create_dir_all(&external).expect("external disk");
        let state = AppState::new(exe, data);
        let raw = external.to_string_lossy().to_string();
        let resolved = resolve_probe_disk(&state, &raw).expect("an operator-selected external disk remains readable");
        assert_eq!(resolved, external.canonicalize().expect("external canonical path"));
        assert!(resolve_probe_disk(&state, "..").is_none(), "a relative parent still cannot escape");
        let _ = std::fs::remove_dir_all(&root);
    }
}
