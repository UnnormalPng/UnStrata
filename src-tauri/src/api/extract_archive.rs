//! Archives answer with their shape, not their payload: a folder-sized zip would otherwise dump ten
//! thousand names into the prompt, so this reader lists entries up to a ceiling and says how many it left
//! out. Noise is skipped where it carries no signal for the model: version-control data, installed
//! dependencies, build output, lockfiles and already-minified assets are dead weight in a question about a
//! project. The inflate step reuses flate2 next door (./extract.rs reads zips the same way), so nothing here
//! raises an external tool and nothing shells out to a system archiver.

use super::extract::{zip_entry_declared_size, zip_entry_name_ok, zip_names};

const ENTRY_CAP: usize = 500;
const BLOCK: usize = 512;

// A name that starts with one of these is not evidence about the project: it is plumbing. The check reads
// path segments so "src/vendor" is kept while "node_modules/react" is dropped, which a plain substring test
// would get wrong for a folder legitimately named after a vendor.
fn noise(name: &str) -> bool {
    for part in name.split("/") {
        if part == ".git" || part == "node_modules" || part == "target" || part == "__pycache__" || part == ".venv" {
            return true;
        }
    }
    if name.ends_with(".lock") || name.ends_with(".min.js") || name.ends_with(".min.css") { return true; }
    false
}

fn keep_names(names: &[String]) -> Vec<String> {
    let mut kept: Vec<String> = vec![];
    for at in 0..names.len() {
        if noise(&names[at]) { continue; }
        // A zip-slip entry is refused from the listing too, so a malicious name is never shown as a path
        // this app could write. The extraction guard (extract::zip_entry_name_ok) pins the same rule on
        // every reader that actually unpacks an entry.
        if !zip_entry_name_ok(&names[at]) { continue; }
        kept.push(names[at].to_string());
        if kept.len() >= ENTRY_CAP { break; }
    }
    kept
}

pub(crate) fn archive_listing(bytes: &[u8], ext: &str) -> Option<(String, String, String)> {
    let found = match ext {
        "zip" => zip_listing(bytes),
        "tar" => tar_listing(bytes),
        "gz" | "tgz" => gz_listing(bytes),
        _ => None,
    };
    match found {
        Some((kind, body, note)) => Some((kind.to_string(), body, note)),
        None => None,
    }
}

fn zip_listing(zip: &[u8]) -> Option<(&str, String, String)> {
    let names = zip_names(zip);
    if names.len() == 0usize { return None; }
    let kept = keep_names(&names);
    if kept.len() == 0usize { return None; }
    let mut lines: Vec<String> = vec![];
    for at in 0..kept.len() {
        let size = zip_entry_declared_size(zip, &kept[at]).unwrap_or(0usize);
        lines.push(format!("{} | {} bytes", kept[at], size));
    }
    let body = lines.join("\n").to_string();
    Some(("zip", body, format!("{} entry(s) listed, {} skipped", names.len(), names.len() - kept.len())))
}

// A tar header is 512 bytes of fixed fields: the name runs first, then the size in ASCII octal and the type
// flag. ustar writers put a long-name spill into a prefix field, which is joined back so a deep path still
// reads as one path instead of two halves.
fn tar_listing(tar: &[u8]) -> Option<(&str, String, String)> {
    let mut names: Vec<String> = vec![];
    let mut sizes: Vec<usize> = vec![];
    let mut at = 0usize;
    while tar.len().saturating_sub(at) >= BLOCK {
        let header_end = match at.checked_add(BLOCK) {
            Some(end) => end,
            None => return None,
        };
        let block = &tar[at..header_end];
        if block.iter().all(|byte| *byte == 0) { break; }
        let name = read_field(&block, 0usize, 100usize);
        if name.len() == 0usize { at = header_end; continue; }
        let prefix = read_field(&block, 345usize, 155usize);
        let full = if prefix.len() > 0usize { format!("{prefix}/{name}") } else { name };
        let size = match octal_field_checked(&block, 124usize, 12usize) {
            Some(v) => v,
            None => return None,
        };
        let remaining = tar.len().saturating_sub(header_end);
        if size > remaining {
            return None;
        }
        // File data follows the header and rounds up to a block boundary; directories carry no data.
        let payload_blocks = match (size / BLOCK).checked_add(if size % BLOCK > 0usize { 1usize } else { 0usize }) {
            Some(v) => v,
            None => return None,
        };
        let payload_bytes = match payload_blocks.checked_mul(BLOCK) {
            Some(v) => v,
            None => return None,
        };
        let next = match header_end.checked_add(payload_bytes) {
            Some(v) if v > at => v,
            _ => return None,
        };
        names.push(full);
        sizes.push(size);
        at = next;
    }
    if names.len() == 0usize { return None; }
    let mut lines: Vec<String> = vec![];
    let mut shown = 0usize;
    for at_inner in 0..names.len() {
        if shown >= ENTRY_CAP { continue; }
        if noise(&names[at_inner]) { continue; }
        // A zip-slip / absolute entry name is never shown, matching the guard on every extraction reader.
        if !zip_entry_name_ok(&names[at_inner]) { continue; }
        lines.push(format!("{} | {} bytes", names[at_inner], sizes[at_inner]));
        shown = shown + 1;
    }
    let body = lines.join("\n").to_string();
    Some(("tar", body, format!("{} entry(s) listed, {} of {} skipped", shown, names.len() - shown, names.len())))
}

// A gzipped tar is the same archive behind one inflate: flate2 already ships next door, so this branch only
// peels the gzip wrapper and hands the bytes to the reader above. AUDIT3-009: the inflate is capped while
// it runs, not after - a wrapper of a few kilobytes can promise gigabytes of tar, and an uncapped
// `read_to_end` would spend this process's memory finding that out. One byte past the ceiling is asked
// for, which is what proves the archive was over it.
fn gz_listing(bytes: &[u8]) -> Option<(&str, String, String)> {
    if !bytes.starts_with(b"\x1f\x8b") { return None; }
    use std::io::Read;
    let mut out: Vec<u8> = vec![];
    let mut decoder = flate2::read::GzDecoder::new(bytes);
    let mut capped = (&mut decoder).take((super::extract::EXTRACT_MAX_ENTRY_BYTES + 1usize) as u64);
    match capped.read_to_end(&mut out).ok() {
        Some(_done) if out.len() <= super::extract::EXTRACT_MAX_ENTRY_BYTES => match tar_listing(&out) {
            Some((_kind, body, note)) => Some(("tar.gz", body, note)),
            None => None,
        },
        _ => None,
    }
}

fn read_field(block: &[u8], from: usize, width: usize) -> String {
    if from + width > block.len() { return "".to_string(); }
    let raw = &block[from..from + width];
    match raw.iter().position(|byte| *byte == 0) {
        Some(end) => String::from_utf8_lossy(&raw[..end]).to_string().trim().to_string(),
        None => String::from_utf8_lossy(raw).to_string().trim().to_string(),
    }
}

// The size field is ASCII octal, padded with NULs or spaces; a malformed one reads as zero rather than
// throwing, because the listing is only a map of the archive and must still answer.
fn octal_field_checked(block: &[u8], from: usize, width: usize) -> Option<usize> {
    let digits = read_field(block, from, width);
    let mut value = 0usize;
    for ch in digits.chars() {
        if ch < '0' || ch > '7' { continue; }
        let digit = (ch as u32 - 48u32) as usize;
        value = value.checked_mul(8usize)?.checked_add(digit)?;
    }
    Some(value)
}

#[cfg(test)]
fn octal_field(block: &[u8], from: usize, width: usize) -> usize {
    octal_field_checked(block, from, width).unwrap_or(0usize)
}

#[cfg(test)]
mod tar_overflow_tests {
    use super::*;

    #[test]
    fn huge_octal_tar_size_rejected_without_overflow_or_loop() {
        let mut block = vec![0u8; BLOCK * 2];
        let name = b"evil.txt";
        block[..name.len()].copy_from_slice(name);
        let huge = b"77777777777";
        block[124..124 + huge.len()].copy_from_slice(huge);
        assert!(tar_listing(&block).is_none());
    }

    #[test]
    fn octal_overflow_returns_none() {
        let mut block = vec![0u8; BLOCK];
        let digits = b"777777777777777777777777";
        block[..digits.len()].copy_from_slice(digits);
        assert_eq!(octal_field_checked(&block, 0, digits.len()), None);
    }
}

#[cfg(test)]
mod guards {
    use super::{archive_listing, noise, keep_names, ENTRY_CAP, BLOCK, octal_field};

    // A tar header is built here byte by byte so the guards test the same fixed-field reader the route uses.
    fn tar_entry(name: &str, payload: &[u8]) -> Vec<u8> {
        let mut block: Vec<u8> = vec![];
        for at in 0..100usize {
            let byte = if at < name.len() { name.as_bytes()[at] } else { 0u8 };
            block.push(byte);
        }
        for _pad in 0..(124usize - 100usize) { block.push(0u8); }
        let digits = format!("{:011o}", payload.len());
        for at in 0..11usize {
            let byte = if at < digits.len() { digits.as_bytes()[at] } else { 48u8 };
            block.push(byte);
        }
        block.push(0u8); // the size field ends with a NUL or a space in every writer.
        for _pad in 0..(156usize - 136usize) { block.push(0u8); }
        block.push(48u8); // typeflag '0' marks a regular file.
        for _pad in 0..(BLOCK - 157usize) { block.push(0u8); }
        block.extend_from_slice(payload);
        let tail = payload.len() % BLOCK;
        if tail > 0usize {
            for _pad in 0..(BLOCK - tail) { block.push(0u8); }
        }
        block
    }

    #[test]
    fn a_folder_archive_lists_its_names_and_skips_the_plumbing() {
        let mut archive = tar_entry("src/app.rs", b"fn main() {}");
        archive.extend_from_slice(&tar_entry("node_modules/react/index.js", b"x"));
        archive.extend_from_slice(&tar_entry("README.md", b"hi"));
        let Some((_kind, body, note)) = archive_listing(&archive, "tar") else {
            panic!("a tar this build can write must answer");
        };
        assert!(body.contains("src/app.rs | 12 bytes"), "the kept entry carries its size");
        assert!(!body.contains("node_modules"), "installed dependencies are not evidence about the project");
        assert_eq!(note, "2 entry(s) listed, 1 of 3 skipped", "the note counts what it dropped");
    }

    #[test]
    fn zip_listing_uses_declared_sizes_without_inflating_payloads() {
        let archive = crate::engine::updater::one_entry_zip("src/app.rs", b"fn main() {}");
        let Some((_kind, body, _note)) = archive_listing(&archive, "zip") else {
            panic!("a safe zip must answer");
        };
        assert!(body.contains("src/app.rs | 12 bytes"), "the declared entry size is reported without inflation");
    }

    #[test]
    fn a_lockfile_and_a_minified_asset_are_dead_weight() {
        let names = ["package-lock.json.lock".to_string(), "assets/app.min.js".to_string(), "src/main.rs".to_string()];
        let kept = keep_names(&names[..]);
        assert_eq!(kept.len(), 1usize, "only the source file survives the skip list");
        assert_eq!(kept[0], "src/main.rs", "and it is the one that carries signal");
    }

    #[test]
    fn a_zip_slip_name_is_never_shown_in_the_listing() {
        // Every traversal shape the guard knows about: a `..` segment, an absolute leading slash, a
        // Windows drive prefix, and a bare `..`. The listing must drop all of them and keep only the
        // safe relative entry, so a malicious archive cannot display a path this app could write.
        let names = [
            "src/app.rs".to_string(),
            "../etc/passwd".to_string(),
            "/etc/shadow".to_string(),
            "C:/Windows/system32.dll".to_string(),
            "a/../../b.txt".to_string(),
            "..".to_string(),
        ];
        let kept = keep_names(&names[..]);
        assert_eq!(kept.len(), 1usize, "only the safe relative entry survives");
        assert_eq!(kept[0], "src/app.rs", "and it is the one that carries signal");
    }

    #[test]
    fn a_vendor_folder_is_not_confused_with_the_plumbing() {
        let names = ["vendor/react/app.js".to_string(), "node_modules/react/app.js".to_string()];
        assert!(noise(&names[0]) == false, "a folder legitimately named vendor is kept");
        assert!(noise(&names[1]), "installed dependencies are dropped");
    }

    #[test]
    fn an_octal_size_that_carries_garbage_still_reads_as_a_number() {
        let block = b"0000017\0pad";
        assert_eq!(octal_field(&block[..], 0usize, 8usize), 15usize, "the octal digits are read and the padding is not");
    }

    #[test]
    fn a_name_that_is_not_an_archive_shape_answers_nothing() {
        let bytes = b"just words";
        assert_eq!(archive_listing(&bytes[..], "txt"), None, "a shape this reader does not own is passed along");
    }

    #[test]
    fn the_entry_ceiling_stops_a_bomb_from_filling_the_prompt() {
        let mut names: Vec<String> = vec![];
        for at in 0..1200usize {
            names.push(format!("src/file{}.rs", at));
        }
        let kept = keep_names(&names[..]);
        assert_eq!(kept.len(), ENTRY_CAP, "the ceiling holds even when the archive declares thousands");
    }

    #[test]
    fn a_gzipped_tar_is_peeled_then_read_as_a_tar() {
        use std::io::Write;
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        let archive = tar_entry("src/app.rs", b"fn main() {}");
        encoder.write_all(&archive).expect("gzip the archive");
        let payload = encoder.finish().expect("the gzip stream must close");
        let Some((_kind, body, _note)) = archive_listing(&payload, "gz") else {
            panic!("a gzipped tar this build can write must answer");
        };
        assert!(body.contains("src/app.rs"), "the inner tar is read after the inflate");
    }

    #[test]
    fn a_zeroed_tail_ends_the_tar_without_reading_past_it() {
        let mut archive = tar_entry("a.txt", b"x");
        archive.extend_from_slice(&[0u8; 1024usize]);
        let Some((_kind, body, note)) = archive_listing(&archive, "tar") else {
            panic!("a tar with a trailing zero block must still answer");
        };
        assert!(body.contains("a.txt"), "the entry before the tail is read");
        assert_eq!(note, "1 entry(s) listed, 0 of 1 skipped", "the tail is not counted as an entry");
    }

}
