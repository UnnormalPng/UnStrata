use super::*;
use std::path::PathBuf;
use std::time::Duration;

// Audio and video carry no words in their bytes, so a media attachment answers with what this disk can
// read out of them: whisper-cli transcribes speech, ffmpeg samples frames, and every frame is read
// by the Zero-LLM Visual X-Ray. Both tools are spawned directly, never through cmd /C, and every pipe is
// closed with Stdio::null() so a chatty tool cannot deadlock itself against a 4 KB buffer: whatever a run
// produces comes back as files we chose, not as bytes we would have to drain.

pub(crate) const MEDIA_FRAME_CAP: usize = 8;
pub(crate) const AUDIO_TIMEOUT_SECONDS: u64 = 90u64;
pub(crate) const FRAME_TIMEOUT_SECONDS: u64 = 30u64;
pub(crate) const MIN_VIDEO_FPS: f64 = 0.5;
pub(crate) const MAX_VIDEO_FPS: f64 = 5.0;

pub(crate) const AUDIO_EXT: &[&str] = &["wav", "mp3", "m4a", "ogg", "opus", "flac", "aac", "wma"];
pub(crate) const VIDEO_EXT: &[&str] = &["mp4", "mov", "avi", "mkv", "webm", "m4v", "mpeg", "wmv", "flv"];

/// Unusable status for a read that named the reason, so a missing tool is reported rather than answered
/// with an empty body the model would read as silence.
pub(crate) fn media_refused(reason: impl AsRef<str>) -> (Value, StatusCode) {
    (super::extract::extract_error(reason.as_ref()), StatusCode::from_u16(422).unwrap_or(StatusCode::BAD_REQUEST))
}

/// Which family a suffix belongs to. A name in neither list is not media and stays with the byte readers.
pub(crate) fn media_kind(ext: &str) -> Option<&str> {
    for name in AUDIO_EXT { if *name == ext { return Some("audio"); } }
    for name in VIDEO_EXT { if *name == ext { return Some("video"); } }
    None
}

/// The sampling rate ffmpeg is asked for, clamped to the range the settings screen offers. Reading more
/// than five frames a second buys nothing: the model sees a handful of stills either way.
pub(crate) fn sample_rate_for(video_fps: f64) -> String {
    let rate = if video_fps < MIN_VIDEO_FPS { MIN_VIDEO_FPS } else if video_fps > MAX_VIDEO_FPS { MAX_VIDEO_FPS } else { video_fps };
    format!("fps={rate}")
}

/// Keep only the frames one call may read, so a clip that wrote more cannot push an unbounded body into
/// the prompt. The names are sorted first, which is the order ffmpeg numbered them in.
pub(crate) fn keep_frames(names: &[PathBuf]) -> Vec<PathBuf> {
    let mut owned: Vec<PathBuf> = Vec::new();
    for name in names { owned.push(name.clone()); }
    owned.sort();
    if owned.len() > MEDIA_FRAME_CAP { owned.truncate(MEDIA_FRAME_CAP); }
    owned
}

/// ffmpeg and whisper both print a Windows path with the \\?\ prefix, which their argument parsers read
/// as a literal folder name. The prefix is dropped before either tool sees the path.
pub(crate) fn plain_path(path: &PathBuf) -> String {
    let shown = path.display().to_string();
    if shown.starts_with("\\\\?\\") { return shown[4..].to_string(); }
    shown
}

/// The last stretch of a displayed path, taken as text so no separator constant has to be guessed.
fn leaf_of(shown: &str) -> String {
    let mut start = 0usize;
    let marks = shown.as_bytes();
    for at in 0..marks.len() {
        if marks[at] == 92u8 || marks[at] == 47u8 { start = at + 1usize; }
    }
    if start >= shown.len() { return "clip".to_string(); }
    shown[start..].to_string()
}

/// A name safe for a folder this route owns: letters, digits and a few marks survive, everything else
/// becomes a dash, so a clip called "my video (1).mp4" still gets a folder it can be found again in.
fn safe_leaf(leaf: &str) -> String {
    let mut owned = "".to_string();
    for character in leaf.chars() {
        let keep = (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') || (character >= '0' && character <= '9') || character == '.' || character == '-' || character == '_';
        if keep { owned.push(character) } else { owned.push('-') }
    }
    owned
}

/// One number out of a PPM header, skipping whitespace and the hash comments ffmpeg may write.
fn next_number(data: &[u8], at: usize) -> (Option<usize>, usize) {
    let mut i = at;
    loop {
        if i >= data.len() { return (None, i); }
        let byte = data[i];
        if byte == 35u8 { while i < data.len() && data[i] != 10u8 { i += 1; } continue; }
        if byte <= 32u8 { i += 1; continue; }
        break;
    }
    let start = i;
    while i < data.len() && data[i] >= 48u8 && data[i] <= 57u8 { i += 1; }
    if start == i { return (None, i); }
    match String::from_utf8_lossy(&data[start..i]).to_string().parse::<usize>() {
        Ok(value) => (Some(value), i),
        Err(_reason) => (None, i),
    }
}

/// A binary PPM frame as the pixels the X-Ray reads. ffmpeg writes P6: three ASCII numbers then raw RGB
/// triples; alpha is added here because the X-Ray works on quads and a sampled frame has none.
pub(crate) fn ppm_pixels(bytes: &[u8]) -> Option<(i32, i32, Vec<u8>)> {
    if !bytes.starts_with(b"P6") { return None; }
    let (width, after_width) = next_number(&bytes[..], 2usize);
    let (height, after_height) = next_number(&bytes[..], after_width);
    let (ceiling, body_at) = next_number(&bytes[..], after_height);
    let wide = match width { Some(value) => value, None => return None };
    let tall = match height { Some(value) => value, None => return None };
    let top = match ceiling { Some(value) => value, None => return None };
    if top != 255usize { return None; }
    let want = wide * tall * 3usize;
    if body_at + want > bytes.len() { return None; }
    let mut rgba: Vec<u8> = Vec::new();
    for at in 0..(wide * tall) {
        let head = body_at + at * 3usize;
        rgba.push(bytes[head]);
        rgba.push(bytes[head + 1]);
        rgba.push(bytes[head + 2]);
        rgba.push(255u8);
    }
    Some((wide as i32, tall as i32, rgba))
}

/// A folder that deletes itself when the call ends. The frames of one extraction have no reason to stay
/// on disk, and a run that returns early still drops this guard, so an interrupted read leaves nothing
/// behind. Only folders this route made are ever touched.
pub(crate) struct FrameFolder {
    pub folder: PathBuf,
    owned: bool,
}

impl Drop for FrameFolder {
    fn drop(&mut self) {
        if !self.owned || crate::path_gate::path_has_reparse_point(&self.folder, false) {
            return;
        }
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

/// Make the per-call frame folder under Release\\data. The name carries the clip it came from plus a
/// nanosecond stamp, so two calls over the same file never write into each other's frames.
pub(crate) fn frame_folder(state: &AppState, path: &PathBuf) -> FrameFolder {
    static FRAME_MARK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let base = state.data_dir.join("media_frames");
    let shown = path.display().to_string();
    let leaf = safe_leaf(&leaf_of(&shown));
    if crate::path_gate::path_has_reparse_point(&base, true) {
        return FrameFolder { folder: base, owned: false };
    }
    if std::fs::create_dir_all(&base).is_err() || crate::path_gate::path_has_reparse_point(&base, false) {
        return FrameFolder { folder: base, owned: false };
    }
    for _ in 0..128 {
        let mark = FRAME_MARK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let folder = base.join(format!("{leaf}-{}-{mark}", std::process::id()));
        match std::fs::create_dir(&folder) {
            Ok(()) => {
                if crate::path_gate::path_has_reparse_point(&folder, false) {
                    let _ = std::fs::remove_dir(&folder);
                    return FrameFolder { folder, owned: false };
                }
                return FrameFolder { folder, owned: true };
            }
            Err(_) => continue,
        }
    }
    FrameFolder { folder: base.join(format!("{leaf}-unavailable")), owned: false }
}

/// The frame files this call wrote, in the order ffmpeg numbered them.
pub(crate) fn frame_names(folder: &PathBuf) -> Vec<PathBuf> {
    let mut names: Vec<PathBuf> = Vec::new();
    let Ok(entries) = std::fs::read_dir(folder) else { return names };
    for entry in entries.flatten() {
        let path = entry.path();
        if crate::path_gate::path_has_reparse_point(&path, false) {
            continue;
        }
        if let Ok(meta) = entry.metadata() {
            if meta.is_file() { names.push(path) }
        }
    }
    names
}

pub(crate) async fn media_reader(state: &AppState, path: PathBuf, ext: &str, video_fps: f64, max_bytes: usize) -> (Value, StatusCode) {
    let kind = match media_kind(ext) { Some(found) => found, None => return media_refused("this file is not audio or video; nothing was read") };
    let plain = PathBuf::from(plain_path(&path));
    if kind == "audio" { return transcribe_clip(state, &plain, max_bytes).await }
    sample_frames(state, &plain, video_fps, max_bytes).await
}

/// The argv the bundled whisper-cli runs with for one clip. Split out so a test can pin the two laws
/// of its output contract: `-otxt` is the flag that makes whisper write a file at all (without it the
/// transcript goes to stdout, which this call nulls), and `-of` names the path WITHOUT its extension -
/// whisper appends ".txt" itself, so a base handed over as "words.txt" would land as "words.txt.txt".
pub(crate) fn whisper_clip_argv(model: &Path, wav: &Path, out_base: &Path) -> Vec<String> {
    vec![
        String::from("-m"),
        model.to_string_lossy().to_string(),
        String::from("-f"),
        wav.to_string_lossy().to_string(),
        String::from("--language"),
        String::from("auto"),
        String::from("-nt"),
        String::from("-otxt"),
        String::from("-of"),
        out_base.to_string_lossy().to_string(),
    ]
}

/// The words of an audio attachment: whisper-cli reads the file on this disk and writes its transcript
/// into our folder, so nothing is piped back through a socket or a 4 KB buffer.
async fn transcribe_clip(state: &AppState, path: &PathBuf, max_bytes: usize) -> (Value, StatusCode) {
    let (cli, model) = voice_paths(state);
    if !cli.exists() || !model.exists() { return media_refused(voice_reason(cli.exists(), model.exists())) }
    let folder = frame_folder(state, path);
    // whisper-cli's `-of` names the output path WITHOUT its extension: it appends ".txt" itself, so a
    // base handed over as "words.txt" would land as "words.txt.txt". The base stays bare here and the
    // reader below opens the name whisper actually writes.
    let out_base = folder.folder.join("words");
    let out_file = folder.folder.join("words.txt");
    let cwd = match cli.parent() {
        Some(dir) => dir.to_path_buf(),
        None => return media_refused(String::from("whisper-cli has no working folder")),
    };
    let spec = crate::process_runner::ProcessSpec::new(&cli, &cwd, Duration::from_secs(AUDIO_TIMEOUT_SECONDS))
        .args(whisper_clip_argv(&model, path, &out_base))
        .output_caps(65_536, 65_536);
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let run = crate::process_runner::run_async(spec, cancel).await;
    let (words, trouble): (String, String) = match run {
        Err(err) => ("".to_string(), format!("whisper-cli could not start: {err}")),
        Ok(output) if output.timed_out => {
            ("".to_string(), format!("whisper ran past its {} s budget; nothing was returned", AUDIO_TIMEOUT_SECONDS))
        }
        Ok(output) if output.cancelled => ("".to_string(), String::from("whisper was cancelled")),
        Ok(output) if output.exit_code != 0 => (
            "".to_string(),
            format!("whisper-cli exited with code {}; nothing was returned", output.exit_code),
        ),
        Ok(output) => {
            if let Some(reason) = output.cleanup_error {
                ("".to_string(), format!("whisper-cli could not be waited on: {reason}"))
            } else {
                match std::fs::read(&out_file) {
                    Err(_) => ("".to_string(), "whisper wrote no transcript file for this recording".to_string()),
                    Ok(raw) => (String::from_utf8_lossy(&raw).trim().to_string(), "".to_string()),
                }
            }
        }
    };
    if !trouble.is_empty() { return media_refused(trouble) }
    let note = if words.is_empty() {
        "whisper answered no words for this recording".to_string()
    } else {
        format!("{} characters of speech transcribed by whisper-cli", words.chars().count())
    };
    let shown = path.display().to_string();
    super::extract::success_shape(&shown, &shown, "audio_whisper", &words, &note, max_bytes, 0usize)
}

/// The frames of a video attachment: ffmpeg samples the clip into our folder at the rate the user chose,
/// capped so a long clip cannot fill the prompt, and each still is read by the Zero-LLM Visual X-Ray.
async fn sample_frames(state: &AppState, path: &PathBuf, video_fps: f64, max_bytes: usize) -> (Value, StatusCode) {
    let ffmpeg = match super::extract_cache::ffmpeg_path(state) {
        Ok(path) => path,
        Err(reason) => {
            let (mut value, status) = media_refused(format!("capability_missing: {reason}"));
            value["status"] = Value::String(String::from("capability_missing"));
            value["capability"] = Value::String(String::from("ffmpeg"));
            return (value, status);
        }
    };
    let folder = frame_folder(state, path);
    let rate = sample_rate_for(video_fps);
    let pattern = folder.folder.join("frame_%03d.ppm");
    let cap_text = format!("{}", MEDIA_FRAME_CAP);
    let cwd = match ffmpeg.parent() {
        Some(dir) => dir.to_path_buf(),
        None => return media_refused(String::from("ffmpeg has no working folder")),
    };
    let spec = crate::process_runner::ProcessSpec::new(&ffmpeg, &cwd, Duration::from_secs(FRAME_TIMEOUT_SECONDS))
        .args(vec![
            String::from("-nostdin"),
            String::from("-y"),
            String::from("-i"),
            path.to_string_lossy().to_string(),
            String::from("-vf"),
            rate.clone(),
            String::from("-frames:v"),
            cap_text,
            pattern.display().to_string(),
        ])
        .output_caps(65_536, 65_536);
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let run = crate::process_runner::run_async(spec, cancel).await;
    match run {
        Err(err) => return media_refused(format!("ffmpeg could not start: {err}")),
        Ok(output) if output.timed_out => {
            return media_refused("ffmpeg could not sample this clip within its 30 s budget")
        }
        Ok(output) if output.cancelled => return media_refused("ffmpeg sampling was cancelled"),
        Ok(output) if output.exit_code != 0 => {
            return media_refused(format!("ffmpeg exited with code {}; no frames were returned", output.exit_code))
        }
        Ok(output) => {
            if let Some(reason) = output.cleanup_error {
                return media_refused(format!("ffmpeg could not be waited on: {reason}"));
            }
        }
    }
    let names = frame_names(&folder.folder);
    let kept = keep_frames(&names[..]);
    let mut lines: Vec<String> = Vec::new();
    for at in 0..kept.len() {
        match std::fs::read(kept[at].clone()) {
            Err(_) => continue,
            Ok(raw) => match ppm_pixels(&raw[..]) {
                None => continue,
                Some((wide, tall, rgba)) => {
                    let label = format!("{}", at + 1usize);
                    let report = crate::pixel::visual_x_ray(wide, tall, &rgba[..]);
                    lines.push(format!("frame {label}: {report}"));
                },
            },
        }
    }
    if lines.is_empty() { return media_refused("ffmpeg wrote no readable frame for this clip") }
    let body = lines.join("\n");
    let note = format!("{} frame(s) sampled at {}; each read by the Zero-LLM Visual X-Ray, no model was asked", lines.len(), rate);
    let shown = path.display().to_string();
    super::extract::success_shape(&shown, &shown, "video_frames", &body, &note, max_bytes, 0usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn media_suffixes_split_audio_from_video_and_reject_the_rest() {
        assert_eq!(media_kind("mp3"), Some("audio"), "a song answers as audio");
        assert_eq!(media_kind("mkv"), Some("video"), "a clip answers as video");
        assert_eq!(media_kind("txt"), None, "a text file is not media and stays with the byte readers");
    }

    #[test]
    fn a_sampling_rate_outside_the_settings_range_is_clamped() {
        assert_eq!(sample_rate_for(9.0), "fps=5", "a rate above the offered range is pulled back");
        assert_eq!(sample_rate_for(0.1), "fps=0.5", "and a rate below it is raised to the slowest offer");
        assert_eq!(sample_rate_for(2.0), "fps=2", "an offered rate passes through untouched");
    }

    #[test]
    fn only_the_capped_number_of_frames_survives_a_long_clip() {
        let mut names: Vec<PathBuf> = Vec::new();
        for at in 0..12usize { names.push(PathBuf::from(format!("frame_{at}.ppm"))); }
        assert_eq!(keep_frames(&names[..]).len(), MEDIA_FRAME_CAP, "a clip that wrote twelve frames still reads eight");
    }

    #[test]
    fn the_windows_prefix_is_stripped_before_a_tool_sees_the_path() {
        let odd = PathBuf::from("\\\\?\\C:\\media\\clip.mp4");
        assert_eq!(plain_path(&odd), "C:\\media\\clip.mp4", "the literal prefix never reaches ffmpeg");
    }

    #[test]
    fn a_ppm_frame_decodes_into_quads_and_a_truncated_one_is_refused() {
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend("P6\n2 1\n255\n".to_string().as_bytes());
        bytes.extend([0u8, 128u8, 255u8, 10u8, 20u8, 30u8]);
        let frame = ppm_pixels(&bytes[..]);
        match frame {
            Some((wide, tall, rgba)) => {
                assert_eq!(wide, 2i32, "the width is read from the header");
                assert_eq!(tall, 1i32, "and so is the height");
                assert_eq!(rgba.len(), 8usize, "both pixels became quads with an opaque alpha");
            },
            None => { assert!(false, "{}", "a well-formed frame must decode") },
        }
        let cut = ppm_pixels(b"P6\n9 9\n255\nshort");
        assert_eq!(cut, None, "a body shorter than the header promised is refused, not half read");
    }

    #[test]
    fn the_clip_argv_asks_for_a_file_and_hands_of_a_bare_base() {
        let argv = whisper_clip_argv(
            std::path::Path::new("C:\\models\\ggml-base.bin"),
            std::path::Path::new("C:\\frames\\clip.wav"),
            std::path::Path::new("C:\\frames\\words"),
        );
        assert!(argv.iter().any(|f| f == "-otxt"), "-otxt is the flag that makes whisper write a file at all");
        let of_at = argv.iter().position(|f| f == "-of").expect("-of rides the argv");
        let base = &argv[of_at + 1];
        assert!(!base.to_ascii_lowercase().ends_with(".txt"), "whisper appends the extension itself, so -of must carry a bare base or the file lands double-extended");
        assert_eq!(std::path::Path::new(base).extension(), None, "the base holds no extension at all");
    }

    #[test]
    fn a_folder_of_frames_is_gone_when_the_call_that_used_it_ends() {
        let dir = std::env::temp_dir().join("unstrata_frame_guard");
        if std::fs::create_dir_all(&dir).is_err() { assert!(false, "{}", "the guard could not make its folder") }
        run_once(dir.clone());
        match std::fs::read_dir(&dir) {
            Err(_) => {},
            Ok(_entries) => { assert!(false, "{}", "the frame folder survived the call that used it") },
        }
    }

    #[test]
    fn an_unowned_frame_folder_is_never_recursively_deleted() {
        let dir = std::env::temp_dir().join(format!("unstrata-frame-unowned-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("existing folder");
        std::fs::write(dir.join("keep.txt"), b"keep").expect("existing bytes");
        {
            let _holder = FrameFolder { folder: dir.clone(), owned: false };
        }
        assert!(dir.join("keep.txt").is_file(), "a failed creation does not own the existing folder");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn run_once(folder: PathBuf) {
        let _holder = FrameFolder { folder: folder, owned: true };
    }
}
